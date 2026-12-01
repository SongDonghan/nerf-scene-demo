"""跨视角评测：把一个 checkpoint 放到任意评测数据集的所有视角上渲染并算指标。

为什么不直接用 ns-eval：ns-eval 只评测训练时 config 里那套 datamanager，子集训练时只剩
子集视角；研究「采集覆盖度 -> 重建质量」必须在**同一组全视角**（含模型没见过的方向）上比。

本脚本不替换 datamanager，而是：
  1. eval_setup 正常加载训练 config + checkpoint（模型/归一化全部取训练时的设置）；
  2. 读运行目录的 dataparser_transforms.json（transform 3x4 + scale），把评测数据集的
     transforms.json 位姿映射进**该次训练的归一化坐标系**；
  3. 自己构造 Cameras，逐视角 get_outputs_for_camera + 与 GT 算 PSNR/SSIM/(LPIPS)。

这样 eval_mode 是 all/fraction/子集都不影响：评测集合完全由 --eval-data 决定。

用法：
    .venv\Scripts\python.exe scripts\research-cross-eval.py ^
        --load-config outputs\ns\synth-tex-30k-all\splatfacto\<ts>\config.yml ^
        --eval-data data\eval_grid_120 --out results\cross_30k_grid120.json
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

# 进程启动时 stdout 的编码已经按控制台代码页（GBK）定下来了，os.environ 改不动，必须 reconfigure。
import sys  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# rich 在中文 Windows 上会用 legacy 控制台渲染，遇到 ✅ 这类字符按 GBK 编码直接崩，
# 所以先把控制台代码页切到 UTF-8（UTF-8 是 GBK 的超集，中文仍正常显示）。
try:
    import ctypes

    ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    ctypes.windll.kernel32.SetConsoleCP(65001)
except Exception:
    pass


import torch  # noqa: E402
from nerfstudio.cameras.cameras import CameraType, Cameras  # noqa: E402
from nerfstudio.utils.eval_utils import eval_setup  # noqa: E402

# rich 的 legacy Windows 渲染会按 GBK 写 emoji（✅）并崩溃；该实例属性在 Console.__init__ 里赋值，
# 所以只能对已创建的实例关掉它。
try:
    import nerfstudio.utils.rich_utils as _rich_utils

    _rich_utils.CONSOLE.legacy_windows = False
except Exception:
    pass
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure  # noqa: E402


def read_transforms(path: Path) -> dict:
    meta = json.loads(path.read_text(encoding="utf-8"))
    if "frames" not in meta:
        raise SystemExit("[错误] %s 里没有 frames，无法当数据集用" % path)
    return meta


def azimuth_deg(c2w: np.ndarray) -> float:
    return (math.degrees(math.atan2(float(c2w[2, 3]), float(c2w[0, 3]))) + 360.0) % 360.0


def angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def load_train_azimuths(train_data: Path, only_files) -> list:
    tf = train_data / "transforms.json"
    if not tf.exists():
        return []
    meta = read_transforms(tf)
    out = []
    for fr in meta["frames"]:
        name = Path(fr["file_path"]).name
        if only_files and name not in only_files:
            continue
        out.append(azimuth_deg(np.array(fr["transform_matrix"], dtype=np.float64)))
    return out


def load_train_views(train_data: Path, only_files) -> list:
    """返回 [(方位角, 图片路径)]，用于「最近训练视角」天花板基线。"""
    tf = train_data / "transforms.json"
    if not tf.exists():
        return []
    meta = read_transforms(tf)
    out = []
    for fr in meta["frames"]:
        name = Path(fr["file_path"]).name
        if only_files and name not in only_files:
            continue
        img = train_data / fr["file_path"]
        if not img.exists():
            continue
        out.append((azimuth_deg(np.array(fr["transform_matrix"], dtype=np.float64)), img))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True)
    ap.add_argument("--eval-data", default="data/eval_grid_120")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-meta", default=None, help="子集的 _coverage.json（只取其中的 files 限定训练视角方位角）")
    ap.add_argument("--train-data", default=None, help="训练用数据集；默认取 config 里 datamanager.data")
    ap.add_argument("--seen-tol", type=float, default=2.5, help="评测方位角与训练方位角的容差（度）内算 seen")
    ap.add_argument("--save-renders", default=None)
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="只评前 N 个视角（调试用）")
    ap.add_argument("--ceiling", action="store_true",
                    help="同时算「最近训练视角」基线：把离该评测视角最近的训练图当预测，PSNR 即该方向的天花板")
    args = ap.parse_args()

    cfg_path = Path(args.load_config).resolve()
    run_dir = cfg_path.parent
    tf_path = run_dir / "dataparser_transforms.json"
    if not tf_path.exists():
        raise SystemExit("[错误] 找不到 %s（训练被中断的目录通常没有）" % tf_path)
    tfj = json.loads(tf_path.read_text(encoding="utf-8"))
    T = np.eye(4)
    T[:3, :4] = np.array(tfj["transform"], dtype=np.float64)
    scale = float(tfj.get("scale", 1.0))
    print("[坐标] 训练归一化：scale=%.6f，transform 平移=%s" % (scale, np.round(T[:3, 3], 4).tolist()))

    eval_meta = read_transforms(Path(args.eval_data) / "transforms.json")
    frames = eval_meta["frames"]
    if args.limit:
        frames = frames[: args.limit]
    width, height = int(eval_meta["w"]), int(eval_meta["h"])
    fx, fy = float(eval_meta["fl_x"]), float(eval_meta["fl_y"])
    cx, cy = float(eval_meta["cx"]), float(eval_meta["cy"])
    grid_meta = eval_meta.get("eval_grid", [])

    c2ws, azimuths, files = [], [], []
    for i, fr in enumerate(frames):
        c2w_world = np.array(fr["transform_matrix"], dtype=np.float64).reshape(4, 4)
        c2w = T @ c2w_world
        c2w[:3, 3] *= scale
        c2ws.append(c2w[:3, :4])
        azimuths.append(azimuth_deg(c2w_world))
        files.append(Path(fr["file_path"]).name)
    c2ws_t = torch.from_numpy(np.stack(c2ws)).float()
    n = len(frames)

    # 训练视角方位角（用于 seen / unseen 分组）
    train_data = Path(args.train_data) if args.train_data else None
    only_files = None
    if args.train_meta:
        only_files = set(json.loads(Path(args.train_meta).read_text(encoding="utf-8")).get("files", []))
    config, pipeline, ckpt_path, step = eval_setup(cfg_path, test_mode="test")
    if train_data is None:
        train_data = Path(getattr(config.pipeline.datamanager, "data", Path("data/synthetic_tex")))
    train_az = load_train_azimuths(train_data, only_files)
    train_views = load_train_views(train_data, only_files) if args.ceiling else []
    print("[评测] step=%d，评测集 %s（%d 视角，%dx%d），训练视角方位角 %d 个（tol %.1f deg）" % (
          step, args.eval_data, n, width, height, len(train_az), args.seen_tol))

    pipeline.eval()
    model = pipeline.model
    device = pipeline.device

    cameras = Cameras(
        camera_to_worlds=c2ws_t.to(device),
        fx=torch.full((n, 1), fx, dtype=torch.float32, device=device),
        fy=torch.full((n, 1), fy, dtype=torch.float32, device=device),
        cx=torch.full((n, 1), cx, dtype=torch.float32, device=device),
        cy=torch.full((n, 1), cy, dtype=torch.float32, device=device),
        width=int(width),
        height=int(height),
        camera_type=torch.full((n, 1), CameraType.PERSPECTIVE.value, dtype=torch.long, device=device),
    )

    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = None
    if not args.no_lpips:
        try:
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
            lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(device)
        except Exception as exc:  # 权重下载/显存问题不应让整个评测失败
            print("[提示] LPIPS 不可用（%s），跳过该项" % exc)

    out_dir = Path(args.save_renders) if args.save_renders else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    views = []
    with torch.no_grad():
        for i in range(n):
            camera = cameras[i : i + 1]
            gt_np = np.asarray(Image.open(Path(args.eval_data) / frames[i]["file_path"]).convert("RGB"), dtype=np.float32) / 255.0
            gt = torch.from_numpy(gt_np).permute(2, 0, 1)[None].to(device).clamp(0, 1)
            pred = model.get_outputs_for_camera(camera)["rgb"]
            if pred.ndim == 4:
                pred = pred[0]
            pred = pred.permute(2, 0, 1)[None].float().clamp(0, 1)
            if pred.shape[-2:] != gt.shape[-2:]:
                pred = torch.nn.functional.interpolate(pred, size=gt.shape[-2:], mode="area")

            seen = bool(train_az) and min(angle_diff(azimuths[i], a) for a in train_az) <= args.seen_tol
            ceil_rec = {}
            if train_views:
                # 天花板基线：最近训练视角的图片直接当「预测」——像素级 PSNR 在这种高频纹理
                # 场景上受视角变化支配，没有这条基线就分不清「模型差」和「该方向本来就难」。
                az_c, path_c = min(train_views, key=lambda kv: angle_diff(azimuths[i], kv[0]))
                c_np = np.asarray(Image.open(path_c).convert("RGB"), dtype=np.float32) / 255.0
                c_t = torch.from_numpy(c_np).permute(2, 0, 1)[None].to(device).clamp(0, 1)
                if c_t.shape[-2:] != gt.shape[-2:]:
                    c_t = torch.nn.functional.interpolate(c_t, size=gt.shape[-2:], mode="area")
                ceil_rec = {"ceiling_psnr": round(float(psnr_fn(c_t, gt)), 3),
                            "ceiling_ssim": round(float(ssim_fn(c_t, gt)), 4),
                            "ceiling_from_az": round(az_c, 2)}
            rec = {
                "index": i,
                "file": files[i],
                "azimuth": round(azimuths[i], 2),
                "seen": seen if train_az else None,
                "psnr": round(float(psnr_fn(pred, gt)), 3),
                "ssim": round(float(ssim_fn(pred, gt)), 4),
            }
            rec.update(ceil_rec)
            if lpips_fn is not None:
                rec["lpips"] = round(float(lpips_fn(pred * 2 - 1, gt * 2 - 1)), 4)
            views.append(rec)
            if out_dir:
                side = torch.cat([gt, pred], dim=-1)
                img = (side[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                Image.fromarray(img).save(out_dir / ("view_%03d_az%05.1f.png" % (i, azimuths[i])))
            if (i + 1) % 10 == 0 or i + 1 == n:
                print("  %d/%d  az=%6.1f  PSNR %.2f%s" % (
                    i + 1, n, azimuths[i], rec["psnr"], "" if rec["seen"] is None else ("  seen" if rec["seen"] else "  UNSEEN")))

    def summarize(rows) -> dict:
        if not rows:
            return {}
        out = {"n": len(rows)}
        for k in ("psnr", "ssim", "lpips", "ceiling_psnr", "ceiling_ssim"):
            vals = [r[k] for r in rows if k in r]
            if vals:
                mean = sum(vals) / len(vals)
                var = sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)
                out[k] = round(mean, 4)
                out[k + "_std"] = round(math.sqrt(var), 4)
        return out

    result = {
        "load_config": str(cfg_path),
        "checkpoint_step": step,
        "eval_data": str(Path(args.eval_data).resolve()),
        "train_data": str(train_data),
        "train_meta": args.train_meta,
        "transform_scale": scale,
        "summary": summarize(views),
        "summary_seen": summarize([v for v in views if v["seen"]]),
        "summary_unseen": summarize([v for v in views if v["seen"] is False]),
        "views": views,
    }
    if grid_meta:
        result["eval_grid"] = grid_meta[:n]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    s = result["summary"]
    print("[汇总] 全部 %d 视角：PSNR %.2f ± %.2f | SSIM %.3f" % (
          s.get("n", 0), s.get("psnr", float("nan")), s.get("psnr_std", 0), s.get("ssim", float("nan"))))
    for tag, label in (("summary_seen", "seen"), ("summary_unseen", "unseen")):
        d = result[tag]
        if d:
            print("       %-6s %3d 视角：PSNR %.2f ± %.2f | SSIM %.3f" % (
                  label, d["n"], d["psnr"], d.get("psnr_std", 0), d["ssim"]))
    if args.ceiling and result["summary_unseen"].get("ceiling_psnr") is not None:
        print("[天花板] 最近训练视角基线：seen PSNR %.2f | unseen PSNR %.2f（模型 %.2f）" % (
              result["summary_seen"]["ceiling_psnr"], result["summary_unseen"]["ceiling_psnr"],
              result["summary_unseen"]["psnr"]))
    print("[输出] %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())