"""把 3DGS 的高斯中心与解析真值导成网页可直接渲染的点云。

给 GUI 的「点云」页签用（见 docs/PRESENTATION.md §1.8）。要点：

1. 预测点云 = splatfacto 的高斯中心（不是渲染表面），按 sigmoid(opacity) 过滤后降采样，
   颜色取 SH 直流项还原出的 rgb；
2. 真值点云 = data/eval_grid_120 的解析深度反投影到世界坐标，颜色从原图采样；
3. 每个预测点用 cKDTree 算到真值点云的最近距离，作为「误差」通道一起导出；
4. 二进制格式每点 18 字节：x,y,z float32 | rgb uint8 | err uint16（除以 meta 里的 max_err）。

用法：
    .venv\Scripts\python.exe scripts\export-pointcloud.py ^
        --load-config outputs\ns\synth-tex-30k-all\splatfacto\2026-11-29_173400\config.yml ^
        --eval-data data\eval_grid_120 --out results\pointcloud_scene
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

RECORD = 20  # bytes per point（20 是 4 的倍数，WebGL1 的 stride 必须按类型对齐）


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

import torch  # noqa: E402
from nerfstudio.utils.eval_utils import eval_setup  # noqa: E402

try:
    import nerfstudio.utils.rich_utils as _rich_utils

    _rich_utils.CONSOLE.legacy_windows = False
except Exception:
    pass


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def gt_cloud(eval_dir: Path, max_depth: float, stride: int):
    """解析深度 -> 世界坐标点云 + 从原图采样的颜色。"""
    from PIL import Image

    meta = read_json(eval_dir / "transforms.json")
    fx, fy, cx, cy = meta["fl_x"], meta["fl_y"], meta["cx"], meta["cy"]
    pts, cols = [], []
    for fr in meta["frames"]:
        stem = Path(fr["file_path"]).stem
        depth = np.load(eval_dir / "depth" / (stem + ".npy"))
        depth = np.where(np.isfinite(depth) & (depth > 0) & (depth < max_depth), depth, np.nan)
        depth = depth[::stride, ::stride]
        h, w = depth.shape
        ys, xs = np.mgrid[0:h, 0:w]
        d = depth
        x = (xs * stride - cx) / fx * d
        y = (ys * stride - cy) / fy * d
        p = np.stack([x, y, -d, np.ones_like(d)], -1).reshape(-1, 4)
        c2w = np.array(fr["transform_matrix"], dtype=np.float64).reshape(4, 4)
        world = (c2w @ p.T).T[:, :3]

        img = Image.open(eval_dir / "images" / (stem + ".png")).convert("RGB")
        rgb = np.asarray(img)[::stride, ::stride].reshape(-1, 3)

        ok = np.isfinite(d.reshape(-1))
        pts.append(world[ok])
        cols.append(rgb[ok])
    return np.concatenate(pts, 0).astype(np.float32), np.concatenate(cols, 0).astype(np.uint8)


def model_cloud(model, scale: float, T: np.ndarray, opacity_thr: float):
    params = getattr(model, "gauss_params", None)
    if not params or "means" not in params:
        raise SystemExit("[错误] 该 checkpoint 没有 gauss_params（只支持 3DGS 类模型）")
    means = params["means"].detach().float().cpu().numpy()
    keep = np.ones(len(means), dtype=bool)
    if "opacities" in params and opacity_thr > 0:
        op = torch.sigmoid(params["opacities"].detach().float()).cpu().numpy().reshape(-1)
        keep = op > opacity_thr
    means = means[keep]

    if hasattr(model, "colors"):
        rgb = model.colors.detach().float().cpu().numpy()[keep]
        rgb = np.clip(rgb, 0.0, 1.0)
    else:
        rgb = np.full((len(means), 3), 0.8, dtype=np.float32)

    R = T[:3, :3]
    t = T[:3, 3]
    world = (means / scale - t) @ R
    return world.astype(np.float32), (rgb * 255.0).astype(np.uint8)


def pack(pos: np.ndarray, rgb: np.ndarray, err: np.ndarray, max_err: float) -> bytes:
    n = len(pos)
    buf = np.zeros((n, RECORD), dtype=np.uint8)
    buf[:, 0:12] = pos.astype("<f4").view(np.uint8).reshape(n, 12)
    buf[:, 12:15] = rgb
    e = np.clip(err / max(max_err, 1e-6), 0.0, 1.0)
    buf[:, 16:18] = (e * 65535.0).astype("<u2").view(np.uint8).reshape(n, 2)
    return buf.tobytes()


def summarize(a: np.ndarray) -> dict:
    return {
        "count": int(len(a)),
        "mean": round(float(a.mean()), 4),
        "median": round(float(np.median(a)), 4),
        "p95": round(float(np.percentile(a, 95)), 4),
        "frac_gt_0_1": round(float((a <= 0.1).mean()), 4),
        "frac_gt_0_2": round(float((a <= 0.2).mean()), 4),
        "frac_gt_0_5": round(float((a <= 0.5).mean()), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True)
    ap.add_argument("--eval-data", default="data/eval_grid_120")
    ap.add_argument("--out", default="results/pointcloud_scene")
    ap.add_argument("--opacity", type=float, default=0.5)
    ap.add_argument("--max-points", type=int, default=300000)
    ap.add_argument("--gt-stride", type=int, default=12)
    ap.add_argument("--max-depth", type=float, default=20.0)
    ap.add_argument("--max-err", type=float, default=2.0, help="误差通道归一化上限（米）")
    args = ap.parse_args()

    from scipy.spatial import cKDTree

    cfg_path = Path(args.load_config).resolve()
    tfj = read_json(cfg_path.parent / "dataparser_transforms.json")
    T = np.eye(4)
    T[:3, :4] = np.array(tfj["transform"], dtype=np.float64)
    scale = float(tfj.get("scale", 1.0))

    eval_dir = Path(args.eval_data)
    print("[真值] 反投影 %s（stride=%d）…" % (eval_dir, args.gt_stride))
    gt_pos, gt_rgb = gt_cloud(eval_dir, args.max_depth, args.gt_stride)
    print("[真值] %d 点，bbox min %s max %s" % (
        len(gt_pos), np.round(gt_pos.min(0), 3), np.round(gt_pos.max(0), 3)))
    gt_tree = cKDTree(gt_pos)

    config, pipeline, ckpt_path, step = eval_setup(cfg_path, test_mode="test")
    pipeline.eval()

    pred_pos, pred_rgb = model_cloud(pipeline.model, scale, T, args.opacity)
    print("[预测] 不透明度>%.2f：%d 点（step %d）" % (args.opacity, len(pred_pos), step))

    rng = np.random.default_rng(0)
    if len(pred_pos) > args.max_points:
        pick = rng.choice(len(pred_pos), args.max_points, replace=False)
        pred_pos, pred_rgb = pred_pos[pick], pred_rgb[pick]
    if len(gt_pos) > args.max_points:
        pick = rng.choice(len(gt_pos), args.max_points, replace=False)
        gt_pos, gt_rgb = gt_pos[pick], gt_rgb[pick]
    print("[点数] 预测 %d / 真值 %d" % (len(pred_pos), len(gt_pos)))

    dist, _ = gt_tree.query(pred_pos, k=1, workers=-1)
    dist = dist.astype(np.float32)
    print("[误差] %s" % json.dumps(summarize(dist), ensure_ascii=False))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pred.bin").write_bytes(pack(pred_pos, pred_rgb, dist, args.max_err))
    (out / "gt.bin").write_bytes(pack(gt_pos, gt_rgb, np.zeros(len(gt_pos), np.float32), args.max_err))

    # 取景只看「场景附近」：真值地板一直铺到 18 m 外，按全局 bbox 取景会让球变成一个小点。
    near = np.hypot(gt_pos[:, 0], gt_pos[:, 2]) < 4.0
    focus = gt_pos[near] if near.any() else gt_pos
    center = focus.mean(0)
    radius = float(np.clip(np.percentile(np.linalg.norm(focus - center, axis=1), 90), 2.0, 4.0))
    print("[取景] 中心 %s 半径 %.2f m（%d 点参与）" % (np.round(center, 3), radius, len(focus)))
    meta = {
        "load_config": str(cfg_path),
        "checkpoint_step": step,
        "opacity_threshold": args.opacity,
        "record_bytes": RECORD,
        "max_err": args.max_err,
        "center": [round(float(v), 4) for v in center],
        "radius": round(radius, 4),
        "pred": {"file": "pred.bin", "count": int(len(pred_pos)), "error": summarize(dist)},
        "gt": {"file": "gt.bin", "count": int(len(gt_pos))},
        "bytes": {"pred": (out / "pred.bin").stat().st_size, "gt": (out / "gt.bin").stat().st_size},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[输出] %s（pred %.1f MB / gt %.1f MB）" % (
        out, meta["bytes"]["pred"] / 1e6, meta["bytes"]["gt"] / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
