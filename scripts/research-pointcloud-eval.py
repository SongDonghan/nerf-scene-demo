"""点云几何评测：把模型的「表面样本」与解析场景的真值点云对比。

为什么不用「渲染深度的逐像素法线」：3DGS 的深度是高斯中心沿光线的 alpha 加权，
浮空/拉长的高斯会让导数爆掉（实测逐像素法线误差 75 度，连 GT 自己平滑后做基线都有 1.8 度）。
点云指标不依赖导数，也是三维重建领域的标准做法（accuracy / completeness / chamfer）。

真值点云：用 120 个评测视角的解析深度图反投影到世界坐标（数据是精确的，不存在扫描噪声）。
预测点云：splatfacto 的高斯中心（opacity 阈值过滤掉几乎透明的高斯），
          从归一化坐标反变换回世界坐标：p_world = R^T (p_norm / scale - t)。

用法：
    .venv\Scripts\python.exe scripts/research-pointcloud-eval.py ^
        --load-config outputs\ns\synth-tex-30k-all\splatfacto\2026-11-29_173400\config.yml ^
        --eval-data data\eval_grid_120 --out results\pointcloud_30k.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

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

import torch  # noqa: E402
from nerfstudio.utils.eval_utils import eval_setup  # noqa: E402

try:
    import nerfstudio.utils.rich_utils as _rich_utils

    _rich_utils.CONSOLE.legacy_windows = False
except Exception:
    pass


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def backproject(depth: np.ndarray, c2w: np.ndarray, fx, fy, cx, cy) -> np.ndarray:
    """深度图 -> 世界坐标点云。nerfstudio 相机 z 轴朝后，p_cam = (x, y, -d)。"""
    h, w = depth.shape
    ys, xs = np.mgrid[0:h, 0:w]
    d = depth
    x = (xs - cx) / fx * d
    y = (ys - cy) / fy * d
    pts = np.stack([x, y, -d, np.ones_like(d)], -1).reshape(-1, 4)
    world = (c2w.reshape(4, 4) @ pts.T).T[:, :3]
    return world[np.isfinite(d).reshape(-1) & (d.reshape(-1) > 1e-6)]


def gt_cloud(eval_dir: Path, max_depth: float, stride: int) -> np.ndarray:
    meta = read_json(eval_dir / "transforms.json")
    fx, fy, cx, cy = meta["fl_x"], meta["fl_y"], meta["cx"], meta["cy"]
    pts = []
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
        ok = np.isfinite(d.reshape(-1))
        pts.append(world[ok])
    return np.concatenate(pts, 0).astype(np.float32)


def model_points(model, scale: float, T: np.ndarray, opacity_thr: float) -> np.ndarray:
    params = getattr(model, "gauss_params", None)
    if not params or "means" not in params:
        return np.zeros((0, 3), dtype=np.float32)
    means = params["means"].detach().float().cpu().numpy()
    keep = np.ones(len(means), dtype=bool)
    if "opacities" in params and opacity_thr > 0:
        op = torch.sigmoid(params["opacities"].detach().float()).cpu().numpy().reshape(-1)
        keep = op > opacity_thr
    means = means[keep]
    R = T[:3, :3]
    t = T[:3, 3]
    world = (means / scale - t) @ R  # R^T (p/scale - t)，写成行向量右乘 R
    return world.astype(np.float32)


def summarize_dist(d: np.ndarray) -> dict:
    if d.size == 0:
        return {}
    return {
        "mean": round(float(np.mean(d)), 4),
        "median": round(float(np.median(d)), 4),
        "p95": round(float(np.percentile(d, 95)), 4),
        "std": round(float(np.std(d)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True)
    ap.add_argument("--eval-data", default="data/eval_grid_120")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt-stride", type=int, default=8)
    ap.add_argument("--max-depth", type=float, default=20.0)
    ap.add_argument("--opacity", default="0.1,0.5,0.9",
                    help="只统计 sigmoid(opacity) 大于该值的高斯，可给逗号分隔多个阈值做对比")
    ap.add_argument("--max-points", type=int, default=400000)
    args = ap.parse_args()
    thresholds = [float(s) for s in str(args.opacity).split(",") if s.strip()]

    from scipy.spatial import cKDTree

    cfg_path = Path(args.load_config).resolve()
    run_dir = cfg_path.parent
    tfj = read_json(run_dir / "dataparser_transforms.json")
    T = np.eye(4)
    T[:3, :4] = np.array(tfj["transform"], dtype=np.float64)
    scale = float(tfj.get("scale", 1.0))

    eval_dir = Path(args.eval_data)
    print("[真值] 反投影 %s 的解析深度 …" % eval_dir)
    gt = gt_cloud(eval_dir, args.max_depth, args.gt_stride)
    print("[真值] %d 点（stride=%d）" % (len(gt), args.gt_stride))

    config, pipeline, ckpt_path, step = eval_setup(cfg_path, test_mode="test")
    pipeline.eval()

    print("[真值] bbox min %s max %s" % (np.round(gt.min(0), 3), np.round(gt.max(0), 3)))
    gt_tree = cKDTree(gt)
    rng = np.random.default_rng(0)
    runs = []
    for thr in thresholds:
        pred = model_points(pipeline.model, scale, T, thr)
        if len(pred) == 0:
            continue
        if len(pred) > args.max_points:
            pred = pred[rng.choice(len(pred), args.max_points, replace=False)]
        # 精度只在「真值观测到过的体积」里评：真值点云来自 120 张深度图，
        # 地板一直到 20 m 之外就没有真值了，把那里的高斯算成误差不公平。
        lo, hi = gt.min(0) - 0.5, gt.max(0) + 0.5
        inside = np.all((pred >= lo) & (pred <= hi), axis=1)
        pred_in = pred[inside]
        acc, _ = gt_tree.query(pred_in, k=1, workers=-1)
        pred_tree = cKDTree(pred)
        comp, _ = pred_tree.query(gt, k=1, workers=-1)
        print("[opacity>%.2f] %d 点（%d 在真值体积内，%.1f%%）| bbox min %s max %s" % (
            thr, len(pred), len(pred_in), 100.0 * len(pred_in) / max(len(pred), 1),
            np.round(pred.min(0), 3), np.round(pred.max(0), 3)))
        print("            精度 mean %.4f median %.4f p95 %.4f | 完整 mean %.4f median %.4f p95 %.4f" % (
            acc.mean(), np.median(acc), np.percentile(acc, 95),
            comp.mean(), np.median(comp), np.percentile(comp, 95)))
        print("            精度<=0.1m %.1f%% | <=0.2m %.1f%% | <=0.5m %.1f%%" % (
            100.0 * float((acc <= 0.1).mean()), 100.0 * float((acc <= 0.2).mean()), 100.0 * float((acc <= 0.5).mean())))
        runs.append({
            "opacity_threshold": thr,
            "pred_points": int(len(pred)),
            "evaluated_points": int(len(pred_in)),
            "accuracy": summarize_dist(acc),
            "completeness": summarize_dist(comp),
            "chamfer": round(float(acc.mean() + comp.mean()), 4),
        })

    if not runs:
        raise SystemExit("[错误] 该模型没有 gauss_params（只有 3DGS 类模型支持点云评测）")

    result = {
        "load_config": str(cfg_path),
        "checkpoint_step": step,
        "eval_data": str(eval_dir.resolve()),
        "transform_scale": scale,
        "gt_points": int(len(gt)),
        "runs": runs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("[输出] %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
