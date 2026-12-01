"""几何评测：把 checkpoint 的渲染深度/法线与合成场景的精确真值对比。

为什么需要：跨视角 PSNR（以及频谱版）只能说明「像素像不像」，说不清「几何对不对」。
本场景是解析渲染出来的，深度与法线有闭式真值（make-synthetic-scene.py --passes），
所以可以在同一批评测视角上直接量几何误差。

坐标：真值是场景世界坐标，训练时 dataparser 做了 auto_orient_and_center_poses，
记下 dataparser_transforms.json 的 transform(R,t) 与 scale。
    深度（相机系 z）  : d_norm = d_world * scale      （旋转不改变沿光轴的距离）
    法线（世界系）     : n_norm = R @ n_world          （单位向量，均匀缩放无影响）
    法线（相机系）     : n_cam  = c2w[:3,:3].T @ n_norm

两条重要的口径（踩过坑）：
  1) 3DGS 的深度来自高斯中心的 alpha 加权，含有大量浮空高斯，逐像素法线（中心差分）
     几乎全是噪声，法线误差会虚高到 90 度。所以法线统一在「高斯平滑后的深度」上算。
  2) 地面是高频纹理、也是浮空高斯最密的地方，误差远大于球体。因此指标按区域拆分：
     ground（真值法线朝上）与 object（其余）。整体均值会被地面主导，只报整体会误导。

用法：
    .venv\Scripts\python.exe scripts/research-geometry-eval.py ^
        --load-config outputs\ns\synth-tex-30k-all\splatfacto\2026-11-29_173400\config.yml ^
        --eval-data data\eval_grid_120 --out results\geometry_30k_grid120.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def prepare_env() -> None:
    spec = importlib.util.spec_from_file_location("ns_run_env", str(ROOT / "scripts" / "ns-run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.prepare_env()


prepare_env()

import sys  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    import ctypes

    ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    ctypes.windll.kernel32.SetConsoleCP(65001)
except Exception:
    pass

import torch  # noqa: E402
from nerfstudio.cameras.cameras import CameraType, Cameras  # noqa: E402
from nerfstudio.utils.eval_utils import eval_setup  # noqa: E402

try:
    import nerfstudio.utils.rich_utils as _rich_utils

    _rich_utils.CONSOLE.legacy_windows = False
except Exception:
    pass

SKIP_KEYS = {"index", "azimuth", "seen", "pixels", "blocks"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def azimuth_deg(c2w: np.ndarray) -> float:
    return (math.degrees(math.atan2(float(c2w[2, 3]), float(c2w[0, 3]))) + 360.0) % 360.0


def angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def train_azimuths(train_data: Path, only_files) -> list:
    tf = train_data / "transforms.json"
    if not tf.exists():
        return []
    meta = read_json(tf)
    out = []
    for fr in meta.get("frames", []):
        if only_files and Path(fr["file_path"]).name not in only_files:
            continue
        out.append(azimuth_deg(np.array(fr["transform_matrix"], dtype=np.float64)))
    return out


def _blur1d(a: np.ndarray, kern: np.ndarray, axis: int) -> np.ndarray:
    pad = kern.size // 2
    pad_width = [(0, 0), (0, 0)]
    pad_width[axis] = (pad, pad)
    ap = np.pad(a, pad_width, mode="edge")
    out = np.zeros_like(a)
    for i, k in enumerate(kern):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + a.shape[axis])
        out = out + k * ap[tuple(sl)]
    return out


def blur_depth(depth: np.ndarray, sigma: float, fill: float = 0.0) -> np.ndarray:
    """可分离高斯模糊（PIL 的 GaussianBlur 不支持 F 模式，这里自己卷积）。"""
    if sigma <= 0:
        return depth
    d = np.where(np.isfinite(depth) & (depth > 0), depth, fill).astype(np.float32)
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kern = np.exp(-0.5 * (x / sigma) ** 2)
    kern = kern / kern.sum()
    d = _blur1d(d, kern, axis=1)
    d = _blur1d(d, kern, axis=0)
    return d.astype(np.float32)


def normals_from_depth(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """相机系法线：由深度反投影后做中心差分叉乘，朝向相机。

    注意 nerfstudio 用 OpenGL 相机约定：x 右、y 下、z 朝后（视线方向是 -z），
    所以深度要写成 pts_z = -depth。写成 +depth 会让法线在 z 上镜像，
    与真值的夹角稳定在 70 度上下（踩过）。
    """
    h, w = depth.shape
    ys, xs = np.mgrid[0:h, 0:w]
    x = (xs - cx) / fx * depth
    y = (ys - cy) / fy * depth
    pts = np.stack([x, y, -depth], -1)
    dx = np.zeros_like(pts)
    dy = np.zeros_like(pts)
    dx[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    dx[:, 0] = pts[:, 1] - pts[:, 0]
    dx[:, -1] = pts[:, -1] - pts[:, -2]
    dy[1:-1, :] = pts[2:, :] - pts[:-2, :]
    dy[0, :] = pts[1, :] - pts[0, :]
    dy[-1, :] = pts[-1, :] - pts[-2, :]
    n = np.cross(dy, dx)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / (ln + 1e-12)
    dot = (n * (-pts)).sum(-1, keepdims=True)
    n = np.where(dot < 0, -n, n)
    return n


def depth_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict:
    n = int(mask.sum())
    if n < 16:
        return {}
    d = gt[mask]
    p = pred[mask]
    ratio = np.maximum(p / d, d / p)
    return {
        "abs_rel": float(np.mean(np.abs(p - d) / d)),
        "rmse": float(np.sqrt(np.mean((p - d) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "pixels": n,
    }


def lowfreq_depth(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, block: int = 8) -> dict:
    """低通深度误差：把图分成 block×block 的小块，只在有效像素过半的块上比平均深度。"""
    h, w = pred.shape
    hb, wb = h // block * block, w // block * block
    p = pred[:hb, :wb].reshape(hb // block, block, wb // block, block)
    g = gt[:hb, :wb].reshape(hb // block, block, wb // block, block)
    v = valid[:hb, :wb].reshape(hb // block, block, wb // block, block).astype(np.float32)
    cnt = v.sum((1, 3))
    ok = cnt >= block * block * 0.5
    if ok.sum() < 4:
        return {}
    pg = (p * v).sum((1, 3)) / np.maximum(cnt, 1)
    gg = (g * v).sum((1, 3)) / np.maximum(cnt, 1)
    pg = pg[ok]
    gg = gg[ok]
    return {
        "abs_rel_low": float(np.mean(np.abs(pg - gg) / gg)),
        "blocks": int(ok.sum()),
    }


def colorize(x: np.ndarray, vmin=None, vmax=None) -> np.ndarray:
    vmin = float(np.nanmin(x)) if vmin is None else vmin
    vmax = float(np.nanmax(x)) if vmax is None else vmax
    t = np.clip((x - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    t = np.where(np.isfinite(x), t, 0.0)
    return (t * 255).astype(np.uint8)


def normal_rgb(n: np.ndarray) -> np.ndarray:
    return ((n * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)


def summarize(rows: list) -> dict:
    if not rows:
        return {}
    out = {"n": len(rows)}
    keys = [k for k in rows[0].keys() if k not in SKIP_KEYS]
    for key in keys:
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and r.get(key) is not None]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)
        out[key] = round(mean, 5)
        out[key + "_std"] = round(math.sqrt(var), 5)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True)
    ap.add_argument("--eval-data", default="data/eval_grid_120")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-data", default=None)
    ap.add_argument("--train-meta", default=None)
    ap.add_argument("--seen-tol", type=float, default=2.5)
    ap.add_argument("--max-depth", type=float, default=20.0, help="世界坐标下裁掉过远的命中（默认 20）")
    ap.add_argument("--normal-smooth", default="2,5,10",
                    help="法线用的深度高斯核半径（像素），可给逗号分隔多个值做对比")
    ap.add_argument("--low-block", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-vis", default=None)
    args = ap.parse_args()
    sigmas = [float(s) for s in str(args.normal_smooth).split(",") if s.strip()]

    cfg_path = Path(args.load_config).resolve()
    run_dir = cfg_path.parent
    tf_path = run_dir / "dataparser_transforms.json"
    if not tf_path.exists():
        raise SystemExit("[错误] 找不到 %s" % tf_path)
    tfj = read_json(tf_path)
    T = np.eye(4)
    T[:3, :4] = np.array(tfj["transform"], dtype=np.float64)
    R = T[:3, :3]
    scale = float(tfj.get("scale", 1.0))
    print("[坐标] scale=%.6f，旋转行列式=%.4f" % (scale, float(np.linalg.det(R))))

    eval_dir = Path(args.eval_data)
    meta = read_json(eval_dir / "transforms.json")
    if not (eval_dir / "depth").is_dir():
        raise SystemExit("[错误] %s 里没有 depth/，先生成带 --passes depth,normal 的评测集" % eval_dir)
    frames = meta["frames"]
    if args.limit:
        frames = frames[: args.limit]
    width, height = int(meta["w"]), int(meta["h"])
    fx, fy = float(meta["fl_x"]), float(meta["fl_y"])
    cx, cy = float(meta["cx"]), float(meta["cy"])

    c2ws, azimuths, files = [], [], []
    for fr in frames:
        c2w_world = np.array(fr["transform_matrix"], dtype=np.float64).reshape(4, 4)
        c2w = T @ c2w_world
        c2w[:3, 3] *= scale
        c2ws.append(c2w[:3, :4])
        azimuths.append(azimuth_deg(c2w_world))
        files.append(Path(fr["file_path"]).name)
    n = len(frames)

    config, pipeline, ckpt_path, step = eval_setup(cfg_path, test_mode="test")
    train_data = Path(args.train_data) if args.train_data else Path(
        getattr(config.pipeline.datamanager, "data", Path("data/synthetic_tex")))
    only_files = None
    if args.train_meta:
        only_files = set(read_json(Path(args.train_meta)).get("files", []))
    train_az = train_azimuths(train_data, only_files)
    print("[评测] step=%d，%d 视角 %dx%d，训练方位角 %d 个（tol %.1f deg）" % (
        step, n, width, height, len(train_az), args.seen_tol))

    pipeline.eval()
    model = pipeline.model
    device = pipeline.device

    cameras = Cameras(
        camera_to_worlds=torch.from_numpy(np.stack(c2ws)).float().to(device),
        fx=torch.full((n, 1), fx, dtype=torch.float32, device=device),
        fy=torch.full((n, 1), fy, dtype=torch.float32, device=device),
        cx=torch.full((n, 1), cx, dtype=torch.float32, device=device),
        cy=torch.full((n, 1), cy, dtype=torch.float32, device=device),
        width=int(width),
        height=int(height),
        camera_type=torch.full((n, 1), CameraType.PERSPECTIVE.value, dtype=torch.long, device=device),
    )

    vis_dir = Path(args.save_vis) if args.save_vis else None
    if vis_dir:
        vis_dir.mkdir(parents=True, exist_ok=True)

    views = []
    with torch.no_grad():
        for i in range(n):
            stem = Path(files[i]).stem
            gt_depth_world = np.load(eval_dir / "depth" / (stem + ".npy"))
            gt_normal_world = np.load(eval_dir / "normal" / (stem + ".npy"))
            gt_depth = gt_depth_world * scale

            outputs = model.get_outputs_for_camera(cameras[i : i + 1])
            if "depth" not in outputs or outputs["depth"] is None:
                raise SystemExit("[错误] 该模型没有输出 depth；splatfacto 需在 eval 模式（本脚本已是），"
                                 "其他模型请先加深度渲染")
            pred_depth = outputs["depth"].reshape(height, width).float().cpu().numpy()

            finite_gt = np.isfinite(gt_depth) & (gt_depth > 1e-6) & (gt_depth < args.max_depth * scale)
            valid = finite_gt & np.isfinite(pred_depth) & (pred_depth > 1e-6) & (pred_depth < args.max_depth * scale)
            if valid.sum() < 16:
                continue

            rec = {"index": i, "file": files[i], "azimuth": round(azimuths[i], 2)}
            rec.update(depth_metrics(pred_depth, gt_depth, valid))
            rec.update(lowfreq_depth(pred_depth, gt_depth, valid, args.low_block))

            gt_n = gt_normal_world.reshape(height, width, 3)
            ground = valid & (gt_n[..., 1] > 0.9)
            obj = valid & (gt_n[..., 1] <= 0.9) & (np.linalg.norm(gt_n, axis=-1) > 0.5)
            gm = depth_metrics(pred_depth, gt_depth, ground)
            om = depth_metrics(pred_depth, gt_depth, obj)
            if gm:
                rec["abs_rel_ground"] = gm["abs_rel"]
            if om:
                rec["abs_rel_object"] = om["abs_rel"]

            c2w = c2ws[i]
            Rc = c2w[:3, :3]
            gt_n_cam = (Rc.T @ (R @ gt_n.reshape(-1, 3).T)).T.reshape(height, width, 3)
            gt_len = np.linalg.norm(gt_n, axis=-1)
            nmask = valid & (gt_len > 0.5)
            ng = ground & nmask
            no = obj & nmask
            gt_fill = float(min(args.max_depth * scale, np.nanmax(gt_depth[np.isfinite(gt_depth)])))
            pred_fill = float(np.nanmedian(pred_depth))
            pred_n_cam = None
            for sigma in sigmas:
                tag = ("%g" % sigma)
                pred_s = blur_depth(pred_depth, sigma, fill=pred_fill)
                gt_s = blur_depth(gt_depth, sigma, fill=gt_fill)
                pred_n_cam = normals_from_depth(pred_s, fx, fy, cx, cy)
                gt_n_cam_s = normals_from_depth(gt_s, fx, fy, cx, cy)
                ang = np.degrees(np.arccos(np.clip((pred_n_cam * gt_n_cam_s).sum(-1), -1, 1)))
                if nmask.sum() > 16:
                    rec["normal_deg_s" + tag] = round(float(ang[nmask].mean()), 3)
                    # 基线：同样是「从模糊深度算法线」，但深度用 GT —— 这是这套算法自身的噪声底
                    base = np.degrees(np.arccos(np.clip((gt_n_cam_s * gt_n_cam).sum(-1), -1, 1)))
                    rec["normal_gt_baseline_s" + tag] = round(float(base[nmask].mean()), 3)
                if ng.sum() > 16:
                    rec["normal_deg_ground_s" + tag] = round(float(ang[ng].mean()), 3)
                if no.sum() > 16:
                    rec["normal_deg_object_s" + tag] = round(float(ang[no].mean()), 3)

            if train_az:
                rec["seen"] = min(angle_diff(azimuths[i], a) for a in train_az) <= args.seen_tol
            else:
                rec["seen"] = None
            views.append(rec)

            if vis_dir:
                gd = colorize(np.where(finite_gt, gt_depth_world, np.nan), 0, 8)
                pd = colorize(np.where(np.isfinite(pred_depth), pred_depth / scale, np.nan), 0, 8)
                top = np.concatenate([np.stack([gd] * 3, -1), np.stack([pd] * 3, -1)], 1)
                gn = normal_rgb(np.where((gt_len > 0.5)[..., None], gt_n, 0))
                pn = normal_rgb(pred_n_cam)
                bot = np.concatenate([gn, pn], 1)
                Image.fromarray(np.concatenate([top, bot], 0)).save(
                    vis_dir / ("geo_%03d_az%05.1f.png" % (i, azimuths[i])))

            if (i + 1) % 20 == 0 or i + 1 == n:
                print("  %3d/%d az=%6.1f  abs_rel %.3f  low %.3f  地面 %.3f  物体 %.3f  法线(s=%s) %.1f deg%s" % (
                    i + 1, n, azimuths[i], rec.get("abs_rel", float("nan")), rec.get("abs_rel_low", float("nan")),
                    rec.get("abs_rel_ground", float("nan")), rec.get("abs_rel_object", float("nan")),
                    sigmas[0], rec.get("normal_deg_s%g" % sigmas[0], float("nan")),
                    "" if not train_az else ("  seen" if rec["seen"] else "  UNSEEN")))

    result = {
        "load_config": str(cfg_path),
        "checkpoint_step": step,
        "eval_data": str(eval_dir.resolve()),
        "transform_scale": scale,
        "normal_smooth": args.normal_smooth,
        "low_block": args.low_block,
        "summary": summarize(views),
        "summary_seen": summarize([v for v in views if v["seen"]]),
        "summary_unseen": summarize([v for v in views if v["seen"] is False]),
        "views": views,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    def show(tag: str, d: dict) -> None:
        if not d:
            return
        parts = []
        for sigma in sigmas:
            g = "%g" % sigma
            parts.append("s=%s 法线 %.2f (地 %.2f / 物 %.2f, 基线 %.2f)" % (
                g, d.get("normal_deg_s" + g, float("nan")),
                d.get("normal_deg_ground_s" + g, float("nan")),
                d.get("normal_deg_object_s" + g, float("nan")),
                d.get("normal_gt_baseline_s" + g, float("nan"))))
        print("  %-6s %3d 视角 | abs_rel %.4f | low %.4f | 地面 %.4f | 物体 %.4f" % (
            tag, d["n"], d.get("abs_rel", float("nan")), d.get("abs_rel_low", float("nan")),
            d.get("abs_rel_ground", float("nan")), d.get("abs_rel_object", float("nan"))))
        for line in parts:
            print("         " + line)

    print("[汇总]")
    show("全部", result["summary"])
    show("seen", result["summary_seen"])
    show("unseen", result["summary_unseen"])
    print("[输出] %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
