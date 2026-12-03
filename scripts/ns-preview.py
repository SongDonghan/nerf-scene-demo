"""训练中间产物渲染器：一边训练，一边把「当前 checkpoint」渲成几张固定视角的图，
并在同一个进程里算一组「实时评测指标」（PSNR / 低频 PSNR / 深度误差 / 点云精度），
同时给每个 checkpoint 存三份可直接看的证据：
  live/<step>_view.png   一个 unseen 视角的 GT | 预测并排图
  live/<step>_geo.png    2×2：GT 深度 | 预测深度 / GT 法线 | 深度误差热图
  live/<step>_cloud.bin  该 checkpoint 的高斯中心点云（带误差通道，给 WebGL 查看器）
写进 <run_dir>/preview/live.jsonl，GUI 的评测区按 step 一跳一跳地画出来。

为什么放在这个进程里：8 GB 显存只够一份模型，另起一个进程再 load 一次 pipeline 会直接爆。
所以预览帧和实时评测共用同一个 pipeline，每个新 checkpoint 各算一遍。

用法：
    .venv\Scripts\python.exe scripts/ns-preview.py ^
        --load-config outputs/ns/<exp>/splatfacto/<ts>/config.yml ^
        --out-dir outputs/_runs/<run>/preview --views 3 --res-scale 0.6
"""
from __future__ import annotations

import argparse
import atexit
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# 实时评测的固定视角：0/12/24... 是训练视角，3/63/... 落在两张训练图之间（unseen）。
LIVE_AZIMUTHS = (0.0, 3.0, 63.0, 123.0, 183.0, 243.0, 303.0, 333.0)
# 出图只用最中间那张（离两张训练图各 6°，最能暴露插值问题）
LIVE_SHOWCASE_AZ = 63.0
# 点云误差通道的归一化上限（米）；超过即饱和
LIVE_MAX_ERR = 4.0


def pack_cloud(pts: np.ndarray, cols: np.ndarray, errs: np.ndarray) -> bytes:
    """每点 20 字节，格式与 scripts/export-pointcloud.py 一致（WebGL1 要求 stride 是 4 的倍数）。"""
    n = int(pts.shape[0])
    buf = np.zeros((n, 20), dtype=np.uint8)
    p32 = np.ascontiguousarray(pts, dtype=np.float32)
    buf[:, 0:12] = np.frombuffer(p32.tobytes(), dtype=np.uint8).reshape(n, 12)
    buf[:, 12:15] = np.clip(cols, 0, 255).astype(np.uint8)
    e = (np.clip(errs, 0, LIVE_MAX_ERR) / LIVE_MAX_ERR * 65535.0).astype(np.uint16)
    buf[:, 16:18] = np.frombuffer(e.tobytes(), dtype=np.uint8).reshape(n, 2)
    return buf.tobytes()


def colorize(v: np.ndarray, cmap_name: str = "turbo") -> np.ndarray:
    """0..1 的标量图 -> uint8 RGB。"""
    import matplotlib
    try:
        cmap = matplotlib.colormaps[cmap_name]
    except Exception:
        from matplotlib import cm
        cmap = cm.get_cmap(cmap_name)
    rgba = cmap(np.clip(v, 0.0, 1.0))
    return (rgba[..., :3] * 255.0).astype(np.uint8)


def normals_rgb(n_cam: np.ndarray) -> np.ndarray:
    """相机系法线 -> RGB（n*0.5+0.5）。"""
    return ((np.clip(n_cam, -1.0, 1.0) * 0.5 + 0.5) * 255.0).astype(np.uint8)


def load_ns_run():
    spec = importlib.util.spec_from_file_location("ns_run", ROOT / "scripts" / "ns-run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def azimuth_deg(c2w: np.ndarray) -> float:
    return (math.degrees(math.atan2(float(c2w[2, 3]), float(c2w[0, 3]))) + 360.0) % 360.0


# 真值深度/法线只有合成场景有（解析光线投射生成），所以实时评测分两条路：
#   1) run 的数据集就是这些合成场景 -> 用 data/eval_grid_120 的固定方位角评测（含深度/法线/真值点云）；
#   2) 实拍数据（如 360_flowers）-> 用 run 自己的 eval 视角当 GT，只算颜色指标，不伪造深度与真值点云。
GRID_SCENES = ("data/synthetic_tex", "data/synthetic_tex_ns",
               "data/eval_grid_120", "data/eval_grid_smooth_120")


def norm_data(value) -> str:
    s = str(value or "").replace("\\", "/")
    root = str(ROOT).replace("\\", "/")
    if s.lower().startswith(root.lower()):
        s = s[len(root):].lstrip("/")
    k = s.lower().find("data/")
    return s[k:] if k >= 0 else s


def gt_matches(value) -> bool:
    d = norm_data(value)
    return any(d == g or d.startswith(g + "/") for g in GRID_SCENES)


def to_luma(img: np.ndarray) -> np.ndarray:
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def lowpass(img: np.ndarray, fc: float) -> np.ndarray:
    """频域高斯低通，fc 单位 cycles/pixel（口径同 scripts/research-spectral.py）。"""
    h, w = img.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    h_f = np.exp(-(fx ** 2 + fy ** 2) / (2.0 * fc ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * h_f))


def psnr_np(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def _pid_alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(pid)
    except Exception:
        return False


def claim_singleton(out_dir: Path) -> bool:
    """同一个 out-dir 只允许一个预览进程（GUI 重启后旧子进程会变成孤儿）。"""
    lock = out_dir / ".worker.pid"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                pid = int(lock.read_text(encoding="utf-8").strip() or 0)
            except Exception:
                pid = 0
            if pid and pid != os.getpid() and _pid_alive(pid):
                return False
            try:
                lock.unlink()
            except OSError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        atexit.register(lambda: lock.unlink(missing_ok=True) if lock.read_text(encoding="utf-8").strip() == str(os.getpid()) else None)
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True, help="ns-train 生成的 config.yml")
    ap.add_argument("--out-dir", required=True, help="预览帧输出目录")
    ap.add_argument("--views", type=int, default=3, help="每步渲染几个固定视角")
    ap.add_argument("--res-scale", type=float, default=0.6, help="预览分辨率缩放（省显存）")
    ap.add_argument("--poll", type=float, default=2.0, help="轮询新 checkpoint 的间隔（秒）")
    ap.add_argument("--keep", type=int, default=400, help="最多保留多少帧文件（超了删最旧的）")
    ap.add_argument("--once", action="store_true", help="只渲一次就退出（调试用）")
    ap.add_argument("--eval-data", default=str(ROOT / "data" / "eval_grid_120"))
    ap.add_argument("--eval-views", type=int, default=8, help="每个 checkpoint 评测几个固定视角（0=关闭）")
    ap.add_argument("--eval-scale", type=float, default=0.75, help="评测渲染分辨率缩放")
    ap.add_argument("--max-depth", type=float, default=20.0, help="深度误差的有效范围（米）")
    ap.add_argument("--pc-samples", type=int, default=40000, help="点云精度抽多少个高斯")
    ap.add_argument("--splat-points", type=int, default=200000,
                    help="每个检查点导出多少个高斯给网页漫游（0=不导）")
    args = ap.parse_args()

    mod = load_ns_run()
    mod.prepare_env()

    # 中文 Windows 上 rich 走 legacy 渲染，打印 ✅ 会 UnicodeEncodeError(gbk)；
    # 必须同时改标准输出编码和 rich 的 legacy 开关（见 docs/DEVELOPMENT.md 坑 15）。
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        from nerfstudio.utils import rich_utils
        rich_utils.CONSOLE.legacy_windows = False
    except Exception:
        pass

    import torch
    from nerfstudio.cameras.cameras import CameraType, Cameras
    from nerfstudio.utils.eval_utils import eval_setup
    from PIL import Image

    config_path = Path(args.load_config).resolve()
    out_dir = Path(args.out_dir).resolve()
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    if not claim_singleton(out_dir):
        print("[%s] 该 run 已有预览进程在跑，本次退出：%s" % (time.strftime("%H:%M:%S"), out_dir), flush=True)
        return 0
    ckpt_dir = config_path.parent / "nerfstudio_models"

    log_path = out_dir / "worker.log"

    def log(msg: str) -> None:
        line = time.strftime("[%H:%M:%S] ") + msg
        print(line, flush=True)
        try:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    log("加载 pipeline：%s" % config_path)
    try:
        config, pipeline, _ckpt, _step = eval_setup(config_path, test_mode="test")
    except Exception as exc:  # 显存不足最常见
        log("加载失败（%s）。实时预览需要额外显存，可先关掉浏览器或降低 --res-scale。" % exc)
        return 2

    dataset = getattr(pipeline.datamanager, "eval_dataset", None)
    if dataset is None or len(dataset) == 0:
        dataset = pipeline.datamanager.train_dataset
    n = len(dataset)
    idxs = [round(i * (n - 1) / max(args.views - 1, 1)) for i in range(args.views)] if args.views > 1 else [0]
    idxs = sorted(set(idxs))
    cams = []
    for i in idxs:
        cam = dataset.cameras[i : i + 1].to(pipeline.device)
        # 注意：Cameras.rescale_output_resolution 是原地修改、返回 None
        if abs(args.res_scale - 1.0) > 1e-6:
            cam.rescale_output_resolution(args.res_scale)
        cams.append((i, cam))
    log("固定视角 = %s（数据 %d 张），预览分辨率 x%.2f" % (idxs, n, args.res_scale))

    # ------------------------------------------------------------ 实时评测
    # 坐标系：评测相机要乘上 dataparser 的归一化（同 scripts/research-cross-eval.py）。
    tfr = config_path.parent / "dataparser_transforms.json"
    T = np.eye(4)
    nscale = 1.0
    if tfr.exists():
        j = json.loads(tfr.read_text(encoding="utf-8"))
        T[:3, :4] = np.array(j["transform"], dtype=np.float64)
        nscale = float(j.get("scale", 1.0))

    live_views = []  # [(camera, gt_rgb, gt_depth_m, azimuth)]
    gt_cloud = None
    gt_tree = None
    live_cloud_meta = {"center": [0.0, 0.0, 0.0], "radius": 4.0, "maxErr": LIVE_MAX_ERR}
    dm_cfg = getattr(config.pipeline.datamanager, "data", "")
    run_data = norm_data(dm_cfg)
    use_grid = gt_matches(run_data)
    if args.eval_views > 0 and not use_grid:
        log("数据集 %s 不是合成球场景，实时评测改用本次 run 自己的视角（只算 PSNR，不伪造深度/真值点云）" % run_data)
    if args.eval_views > 0 and use_grid:
        ev_dir = Path(args.eval_data).resolve()
        tf_file = ev_dir / "transforms.json"
        if not tf_file.exists():
            log("没有评测集 %s，跳过实时评测。" % ev_dir)
        else:
            try:
                meta = json.loads(tf_file.read_text(encoding="utf-8"))
                frames = meta["frames"]
                azs = [azimuth_deg(np.array(fr["transform_matrix"], dtype=np.float64)) for fr in frames]
                picked = []
                for target in LIVE_AZIMUTHS[: max(1, args.eval_views)]:
                    k = int(np.argmin([min(abs(a - target), 360 - abs(a - target)) for a in azs]))
                    if k not in picked:
                        picked.append(k)
                w0, h0 = int(meta["w"]), int(meta["h"])
                fx, fy = float(meta["fl_x"]), float(meta["fl_y"])
                cx, cy = float(meta["cx"]), float(meta["cy"])
                tw, th = max(2, round(w0 * args.eval_scale)), max(2, round(h0 * args.eval_scale))
                for k in picked:
                    fr = frames[k]
                    c2w = T @ np.array(fr["transform_matrix"], dtype=np.float64).reshape(4, 4)
                    c2w[:3, 3] *= nscale
                    cam = Cameras(
                        camera_to_worlds=torch.from_numpy(c2w[:3, :4]).float()[None],
                        fx=torch.full((1, 1), fx), fy=torch.full((1, 1), fy),
                        cx=torch.full((1, 1), cx), cy=torch.full((1, 1), cy),
                        width=w0, height=h0,
                        camera_type=torch.full((1, 1), CameraType.PERSPECTIVE.value, dtype=torch.long),
                    ).to(pipeline.device)
                    if abs(args.eval_scale - 1.0) > 1e-6:
                        cam.rescale_output_resolution(args.eval_scale)
                    img = Image.open(ev_dir / fr["file_path"]).convert("RGB")
                    if img.size != (tw, th):
                        img = img.resize((tw, th), Image.LANCZOS)
                    gt_rgb = np.asarray(img, dtype=np.float32) / 255.0
                    stem = Path(fr["file_path"]).stem
                    dpath = ev_dir / "depth" / (stem + ".npy")
                    gt_d = None
                    if dpath.exists():
                        d = np.load(dpath).astype(np.float32)
                        if d.shape != (th, tw):
                            d = np.asarray(Image.fromarray(d, mode="F").resize((tw, th), Image.BILINEAR), dtype=np.float32)
                        gt_d = d
                    npath = ev_dir / "normal" / (stem + ".npy")
                    gt_n = None
                    if npath.exists():
                        nn = np.load(npath).astype(np.float32)
                        if nn.shape[:2] != (th, tw):
                            t = torch.from_numpy(nn).permute(2, 0, 1)[None]
                            nn = torch.nn.functional.interpolate(t, size=(th, tw), mode="bilinear",
                                                                 align_corners=False)[0].permute(1, 2, 0).numpy()
                        gt_n = nn
                    live_views.append((cam, gt_rgb, gt_d, gt_n, azs[k]))
                log("实时评测视角 = %s（方位角），分辨率 %dx%d" % (
                    [round(v[4], 1) for v in live_views], tw, th))

                # 真值点云：只用这几个视角的深度图（够代表球与地面，建树也快）
                if live_views:
                    pts, cols = [], []
                    for k in picked:
                        fr = frames[k]
                        dpath = ev_dir / "depth" / (Path(fr["file_path"]).stem + ".npy")
                        if not dpath.exists():
                            continue
                        d = np.load(dpath).astype(np.float32)[::6, ::6]
                        vv, uu = np.meshgrid(np.arange(d.shape[0], dtype=np.float32) * 6,
                                             np.arange(d.shape[1], dtype=np.float32) * 6, indexing="ij")
                        z = d
                        ok = np.isfinite(z) & (z > 0) & (z < args.max_depth)
                        x = (uu - cx) / fx * z
                        y = (vv - cy) / fy * z
                        pc = np.stack([x, y, -z], -1)[ok]  # OpenGL：相机看 -z
                        c2w = np.array(fr["transform_matrix"], dtype=np.float64)
                        pts.append(pc @ c2w[:3, :3].T + c2w[:3, 3])
                        rgb_full = np.asarray(Image.open(ev_dir / fr["file_path"]).convert("RGB"))
                        cols.append(rgb_full[::6, ::6][ok])
                    if pts:
                        gt_cloud = np.concatenate(pts, 0)
                        gt_cols = np.concatenate(cols, 0)
                        from scipy.spatial import cKDTree
                        gt_tree = cKDTree(gt_cloud)
                        log("真值点云 %d 点（%d 视角深度的 1/6 抽样）" % (gt_cloud.shape[0], len(picked)))
                        # 取景：只用近处（球 + 附近地面），否则整片 18 m 地面会把球压成一个点
                        near = np.hypot(gt_cloud[:, 0], gt_cloud[:, 2]) < 4.0
                        if near.sum() > 100:
                            ctr = gt_cloud[near].mean(0)
                            rr = float(np.percentile(np.linalg.norm(gt_cloud[near] - ctr, axis=1), 90))
                            live_cloud_meta = {
                                "center": [round(float(v), 4) for v in ctr],
                                "radius": round(float(min(max(rr, 2.0), 4.0)), 4),
                                "maxErr": LIVE_MAX_ERR,
                            }
                        else:
                            live_cloud_meta = {"center": [0, 0, 0], "radius": 4.0, "maxErr": LIVE_MAX_ERR}
                        (out_dir / "live").mkdir(parents=True, exist_ok=True)
                        gt_bin = pack_cloud(gt_cloud, gt_cols, np.zeros(gt_cloud.shape[0], np.float32))
                        (out_dir / "live" / "gt.bin").write_bytes(gt_bin)
                        live_cloud_meta["gt"] = {"file": "live/gt.bin", "bytes": len(gt_bin),
                                                 "count": int(gt_cloud.shape[0])}
                        log("真值点云已写 live/gt.bin（%.1f MB）" % (len(gt_bin) / 1e6))
            except Exception as exc:
                log("实时评测初始化失败（%s），本轮只出预览帧。" % exc)
                live_views, gt_cloud = [], None
    elif args.eval_views > 0:
        # 实拍数据：GT 直接取 run 自己的 eval 视角（没有 eval 划分就用训练视角并注明）
        ds = getattr(pipeline.datamanager, "eval_dataset", None)
        split = "eval"
        if ds is None or len(ds) == 0:
            ds = pipeline.datamanager.train_dataset
            split = "train"
        n = len(ds)
        k = max(1, min(args.eval_views, n))
        idxs = sorted({round(i * (n - 1) / max(k - 1, 1)) for i in range(k)})
        try:
            for i in idxs:
                cam = ds.cameras[i:i + 1].to(pipeline.device)
                item = ds[i]
                img = item["image"].detach().float().cpu().numpy()
                if img.max() > 1.5:
                    img = img / 255.0
                gt_rgb = img[..., :3].copy()
                c2w = cam.camera_to_worlds[0].detach().cpu().numpy().astype(np.float64)
                live_views.append((cam, gt_rgb, None, None, azimuth_deg(c2w)))
            pos = np.stack([v[0].camera_to_worlds[0].detach().cpu().numpy()[:3, 3] for v in live_views])
            ctr = pos.mean(0)
            rad = float(np.percentile(np.linalg.norm(pos - ctr, axis=1), 90))
            live_cloud_meta = {"center": [round(float(x), 4) for x in ctr],
                               "radius": round(float(min(max(rad * 0.75, 1.0), 8.0)), 4),
                               "maxErr": LIVE_MAX_ERR}
            log("实时评测视角 = %s（%s 划分 %d 张里取 %d 张，没有深度/法线真值）" % (
                [round(v[4], 1) for v in live_views], split, n, len(live_views)))
        except Exception as exc:
            log("实时评测初始化失败（%s），本轮只出预览帧。" % exc)
            live_views, gt_cloud = [], None

    def model_points() -> tuple[np.ndarray, np.ndarray] | None:
        try:
            means = pipeline.model.gauss_params["means"].detach().float()
            opac = torch.sigmoid(pipeline.model.opacities.detach().float()).reshape(-1)
            idx = (opac > 0.15).nonzero(as_tuple=False).reshape(-1)
            if idx.numel() == 0:
                return None
            if idx.numel() > args.pc_samples:
                idx = idx[torch.randperm(idx.numel())[: args.pc_samples]]
            pn = means[idx].cpu().numpy().astype(np.float64)
            try:
                cn = pipeline.model.colors[idx].detach().float().cpu().numpy()
            except Exception:
                cn = np.full((pn.shape[0], 3), 160.0, np.float32)
            j = json.loads(tfr.read_text(encoding="utf-8")) if tfr.exists() else {"transform": np.eye(4).tolist(), "scale": 1.0}
            tr = np.array(j["transform"], dtype=np.float64)
            sc = float(j.get("scale", 1.0))
            # 归一化 -> 世界：p/scale 先去掉缩放，再减平移，最后乘 R 的转置（行向量写法）
            return (pn / sc - tr[:3, 3]) @ tr[:3, :3], np.clip(cn, 0, 1) * 255.0
        except Exception:
            return None

    def write_visuals(step: int, shots: list) -> dict:
        """把最中间那个视角（离两侧训练图各 6°）存成两张图：GT|预测 并排、2×2 几何面板。"""
        if not shots:
            return {}
        (out_dir / "live").mkdir(parents=True, exist_ok=True)
        best = min(shots, key=lambda s: min(abs(s["az"] - LIVE_SHOWCASE_AZ),
                                            360.0 - abs(s["az"] - LIVE_SHOWCASE_AZ)))
        u8 = lambda a: (np.clip(a, 0, 1) * 255.0).astype(np.uint8)
        pair = np.concatenate([u8(best["gt"]), u8(best["pred"])], axis=1)
        vname = "live/step_%06d_view.png" % step
        Image.fromarray(pair).save(out_dir / vname)
        out = {"view": vname, "view_az": round(float(best["az"]), 1)}
        gd, gn, dp = best["gt_d"], best["gt_n"], best["dp"]
        if gd is not None and dp is not None:
            inv = lambda d: 1.0 - np.clip(np.nan_to_num(d, nan=args.max_depth, posinf=args.max_depth) / args.max_depth, 0, 1)
            err = np.abs(np.nan_to_num(dp, nan=0.0, posinf=0.0) - np.nan_to_num(gd, nan=0.0, posinf=0.0))
            top = np.concatenate([colorize(inv(gd), "viridis"), colorize(inv(dp), "viridis")], axis=1)
            if gn is not None:
                c2w = best["c2w"]
                n_cam = np.tensordot(gn, c2w[:3, :3].T, axes=([-1], [0]))
                n_rgb = normals_rgb(n_cam)
            else:
                n_rgb = np.zeros((gd.shape[0], gd.shape[1], 3), np.uint8)
            scale = max(1.0, float(np.percentile(err, 95)))
            bot = np.concatenate([n_rgb, colorize(np.clip(err / scale, 0, 1), "magma")], axis=1)
            geo = np.concatenate([top, bot], axis=0)
            gname = "live/step_%06d_geo.png" % step
            Image.fromarray(geo).save(out_dir / gname)
            out["geo"] = gname
        return out

    def live_metrics(step: int) -> None:
        if not live_views:
            return
        psnrs, bls, ars = [], [], []
        shots = []
        try:
            with torch.no_grad():
                for cam, gt_rgb, gt_d, gt_n, az in live_views:
                    out = pipeline.model.get_outputs_for_camera(cam)
                    rgb = out["rgb"]
                    if rgb.ndim == 4:
                        rgb = rgb[0]
                    rgb = rgb.clamp(0, 1).cpu().numpy()
                    if rgb.shape[:2] != gt_rgb.shape[:2]:
                        continue
                    psnrs.append(psnr_np(gt_rgb, rgb))
                    bls.append(psnr_np(lowpass(to_luma(gt_rgb), 0.125), lowpass(to_luma(rgb), 0.125)))
                    depth = out.get("depth")
                    dp = None
                    if gt_d is not None and depth is not None:
                        if depth.ndim == 4:
                            depth = depth[0]
                        dp = depth[..., 0].cpu().numpy().astype(np.float32) * nscale
                        ok = np.isfinite(gt_d) & (gt_d > 0) & (gt_d < args.max_depth) & np.isfinite(dp) & (dp > 0)
                        if ok.sum() > 1000:
                            ars.append(float(np.mean(np.abs(dp[ok] - gt_d[ok]) / gt_d[ok])))
                    shots.append({
                        "az": float(az), "gt": gt_rgb, "pred": rgb,
                        "gt_d": gt_d, "gt_n": gt_n, "dp": dp,
                        "c2w": cam.camera_to_worlds[0].cpu().numpy().astype(np.float64),
                    })
            rec = {
                "step": int(step),
                "ts": round(time.time(), 1),
                "views": len(psnrs),
                "psnr": round(float(np.mean(psnrs)), 3) if psnrs else None,
                "bl_psnr": round(float(np.mean(bls)), 3) if bls else None,
                "abs_rel": round(float(np.mean(ars)), 4) if ars else None,
            }
            rec.update(write_visuals(step, shots))
            got = model_points()
            if got is not None:
                pts, cols = got
                if gt_tree is not None:
                    d, _ = gt_tree.query(pts, k=1, workers=-1)
                    rec["pc_acc"] = round(float(np.mean(d)), 3)
                    rec["pc_med"] = round(float(np.median(d)), 3)
                else:
                    # 没有真值点云：仍然导出高斯中心，前端只看形状，不给精度数字
                    d = np.zeros(pts.shape[0], dtype=np.float32)
                cname = "live/step_%06d_cloud.bin" % step
                blob = pack_cloud(pts, cols, d)
                (out_dir / cname).write_bytes(blob)
                meta = dict(live_cloud_meta)
                meta["pred"] = {"file": cname, "bytes": len(blob), "count": int(pts.shape[0])}
                rec["cloud"] = meta
            # 高斯的「完整参数」版本（不是中心点）：给网页查看器做实例化泼溅，能真的走进去。
            # 跟点云共用同一个 pipeline 和世界坐标，所以不额外占显存。
            if args.splat_points > 0:
                try:
                    from nsplat import export_step
                    from brush_splat import frame_from_cameras
                    # 取景框必须用跟高斯同一空间的训练相机算（高斯原样留在模型空间，
                    # 不搬回数据集坐标，见 DEVELOPMENT 坑 36）
                    frame = None
                    views = None
                    try:
                        tc = pipeline.datamanager.train_dataset.cameras
                        c2wn = tc.camera_to_worlds.detach().cpu().numpy().astype(np.float64)
                        frame = frame_from_cameras(c2wn[:, :3, 3], c2wn[:, :3, 1])
                        if frame is not None:
                            # camera_to_worlds 是 3x4，补一行 [0,0,0,1] 成 4x4 再交给查看器
                            views = [np.vstack([c2wn[i], [0.0, 0.0, 0.0, 1.0]]).tolist()
                                     for i in range(min(8, len(c2wn)))]
                    except Exception:
                        frame = None
                        views = None
                    ms = export_step(pipeline.model, out_dir, step, data_dir=dm_cfg or None,
                                     tfr_path=tfr, max_points=args.splat_points,
                                     frame=frame, views=views)
                    rec["splat"] = {"step": int(step), "count": ms["count"],
                                    "radius": ms["radius"], "ring": ms.get("ring"),
                                    "file": "splat/step_%06d/splat.bin" % int(step)}
                except Exception as exc:
                    log("step %d 高斯导出失败：%s" % (step, exc))
            with (out_dir / "live.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log("step %d 实时评测：PSNR %.2f / 低频 %.2f / abs_rel %s / 点云 %s / 出图 %s" % (
                step, rec["psnr"] or 0, rec["bl_psnr"] or 0, rec["abs_rel"], rec.get("pc_acc"),
                "view+geo" if rec.get("geo") else "view"))
        except Exception as exc:
            import traceback
            log("step %d 实时评测失败：%s\n%s" % (step, exc, traceback.format_exc(limit=4)))

    # 训练结束/被停止后自动退出，避免留下占着显存的孤儿 worker。
    status_path = ckpt_dir.parent / "status.json"

    def run_active() -> bool:
        try:
            st = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            return True  # 读不到就先继续等（训练可能还没写出状态）
        if st.get("state") not in ("running", "starting"):
            return False
        return time.time() - status_path.stat().st_mtime < 180

    index_path = out_dir / "index.json"
    try:
        entries = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        entries = []

    last_mtime = -1.0
    final_done = False
    while True:
        if not run_active():
            # 训练结束后再补渲最后一个 checkpoint 就退出：那通常是最好的一版，
            # 之前直接 return 会让实时预览停在倒数第二个（实测 2500 步的 run 停在第 2000 步）。
            tail = sorted(ckpt_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime) if ckpt_dir.exists() else []
            if tail and tail[-1].stat().st_mtime > last_mtime and not final_done:
                final_done = True
            else:
                log("训练已结束，worker 退出。")
                return 0
        # 自愈：status.json 里的 config 才代表「本次 run」的实验目录。GUI 的 watcher
        # 可能在 nerfstudio 写出 config.yml 之前就把上一轮实验的 config 传进来（实测
        # 发生在 19:03:42，新 config 19:03:52 才落盘），于是这里一直盯着旧目录的
        # nerfstudio_models，画面就永远停在上一轮的最后一个 checkpoint 上。
        try:
            st2 = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            st2 = {}
        other = str(st2.get("config") or "")
        if other and Path(other).exists():
            other_dir = Path(other).resolve().parent
            if other_dir != config_path.parent:
                log("status.json 指向另一个实验目录 %s（本进程盯的是 %s）：退出，等 GUI 用新 config 重启。"
                    % (other_dir.name, config_path.parent.name))
                return 0
        ckpts = sorted(ckpt_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime) if ckpt_dir.exists() else []
        if not ckpts:
            if args.once:
                log("还没有 checkpoint（训练刚起步），退出。")
                return 0
            time.sleep(args.poll)
            continue
        newest = ckpts[-1]
        mt = newest.stat().st_mtime
        if mt <= last_mtime and not (args.once and last_mtime < 0):
            if args.once:
                break
            time.sleep(args.poll)
            continue
        # 训练进程可能正在写这个 ckpt：文件大小还在变或刚写入不久就先等，否则 torch.load 会读到半个 zip
        try:
            s1 = newest.stat()
            time.sleep(0.2)
            s2 = newest.stat()
            if s1.st_size != s2.st_size or time.time() - s2.st_mtime < 1.0:
                time.sleep(args.poll)
                continue
        except OSError:
            time.sleep(args.poll)
            continue
        last_mtime = mt
        log("发现新 checkpoint %s（%.1f 秒前写入），开始渲染" % (newest.name, time.time() - mt))
        step = int(newest.stem.split("-")[-1])
        try:
            state = torch.load(newest, map_location="cpu")
            pipeline.load_state_dict(state["pipeline"])
            files = []
            for i, cam in cams:
                with torch.no_grad():
                    rgb = pipeline.model.get_outputs_for_camera(cam)["rgb"]
                img = (rgb.clamp(0, 1).cpu().numpy() * 255).astype("uint8")
                name = "frame_%06d_%d.png" % (step, i)
                Image.fromarray(img).save(out_dir / "frames" / name)
                Image.fromarray(img).save(out_dir / ("latest_%d.png" % i))
                files.append("frames/" + name)
            if entries and entries[-1].get("step") == step:  # 同一个 ckpt 被重写两次，别重复记账
                entries[-1] = {"step": step, "ts": time.time(), "files": files}
            else:
                entries.append({"step": step, "ts": time.time(), "files": files})
            entries = entries[-args.keep:]
            tmp = index_path.with_suffix(".tmp")
            # 同 write_status：GUI 可能在读 index.json，Windows 的 os.replace 会撞车
            for attempt in range(6):
                try:
                    tmp.write_text(json.dumps(entries, indent=1), encoding="utf-8")
                    os.replace(tmp, index_path)
                    break
                except OSError:
                    time.sleep(0.03 * (attempt + 1))
            log("step %d 已渲染 %d 帧" % (step, len(files)))
            if step:
                live_metrics(step)
        except Exception as exc:
            log("step %d 渲染失败：%s" % (step, exc))
        if args.once:
            break
        time.sleep(args.poll)

    log("退出")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
