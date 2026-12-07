r"""从单个视角的 Depth Pro 2 深度反投影出一片种子点云，给 3D Gaussian Splatting 当初值。

为什么单独一个脚本：splatfacto / Brush 默认吃 COLMAP 稀疏点（sparse_pc.ply）做初始化。
如果单视角单目深度够准，理论上可以用「一张图 + 已知位姿 + DP2 深度」直接给初始点，
把 COLMAP 那一段（增量 SfM + 三角化）换掉。这个脚本只负责产出这样一片点云，
值不值得换由 A/B 对照实验（scripts/dp2-seed-ab.py）来判定。

坐标系（2026-12-07 实测，别凭直觉改）：
  data/synthetic_tex_ns/transforms.json 是 ns-process-data 的产物，带 applied_transform；
  实测它里面的 transform_matrix 直接就是 sparse_pc.ply 用的 world->camera（X_cam = R X + t，
  光轴 +z）。另外三种候选（先乘 / 除 applied_transform、把 z 取反）都试过，稀疏点深度比
  都散着；只有这一种能把「稀疏点深度 / DP2 深度」的比值收敛（本机 1.80 ± 0.10）。
  所以种子点写回 ply 时对这个矩阵求逆。

尺度：DP2 输出米制深度，与数据集世界尺度不同（本机实测 ≈1.80）。用该视角可见的稀疏点
拟合中位比（生产上这些稀疏点在位姿那一步本来就有）；没有稀疏点时按 1.0 并警告。

用法：
    .venv-dp2\Scripts\python.exe scripts\dp2-seed.py --data data/synthetic_tex_ns --view 0
    .venv-dp2\Scripts\python.exe scripts\dp2-seed.py --data data/synthetic_tex_ns --view 0 --stride 1 --out .tmp\ab\seed.ply
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from importlib import import_module

dp2 = import_module("dp2-eval")  # 复用 prepare_env / ensure_weights / load_model


def read_ply(path: Path) -> np.ndarray:
    """极简 PLY 读取：只取 x/y/z。nerfstudio 的 sparse_pc.ply 可能是 ascii，也可能是二进制。"""
    with path.open("rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError("不是 ply")
        fmt, n, props = None, 0, []
        while True:
            line = f.readline().strip()
            if not line:
                raise ValueError("ply header 没结束")
            word = line.split()
            if word[0] == b"format":
                fmt = word[1].decode()
            elif word[0] == b"element":
                n = int(word[2]) if word[1] == b"vertex" else -1
            elif word[0] == b"property" and n >= 0:
                props.append((word[-2].decode(), word[-1].decode()))  # (类型, 名字)
            elif word[0] == b"end_header":
                break
        if n <= 0:
            return np.zeros((0, 3), np.float32)
        if fmt == "ascii":
            rows = [[float(x) for x in f.readline().split()] for _ in range(n)]
            arr = np.asarray(rows, np.float32)
            names = [nm for _, nm in props]
            idx = [names.index(k) for k in ("x", "y", "z")]
            return arr[:, idx]
        types = {"float": "f", "float32": "f", "double": "d", "uchar": "B", "uint8": "B",
                 "int": "i", "int32": "i", "short": "h", "ushort": "H"}
        dtype = np.dtype([(nm, "<" + types[tp]) for tp, nm in props])
        raw = f.read(dtype.itemsize * n)
        arr = np.frombuffer(raw, dtype=dtype, count=n)
        return np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float32)


def load_transforms(data: Path) -> dict:
    for name in ("transforms.json", "transforms_train.json"):
        p = data / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"{data} 下没有 transforms.json")


def fit_scale(pts_ply: np.ndarray, world2cam: np.ndarray, K: np.ndarray, depth: np.ndarray) -> tuple[float, int, float]:
    """用稀疏点拟合尺度：median(z_稀疏 / z_DP2)，返回 (尺度, 参与点数, 绝对中位差)。"""
    pc = pts_ply @ world2cam[:3, :3].T + world2cam[:3, 3]
    z = pc[:, 2]
    ok = z > 1e-3
    pc, z = pc[ok], z[ok]
    if len(z) < 8:
        return 1.0, 0, 0.0
    uv = (pc[:, :2] / z[:, None]) * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    h, w = depth.shape
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    ui, vi, z = ui[inside], vi[inside], z[inside]
    if len(z) < 8:
        return 1.0, 0, 0.0
    pred = depth[vi, ui]
    ok = np.isfinite(pred) & (pred > 1e-3)
    ratio = z[ok] / pred[ok]
    ratio = ratio[(ratio > 0.2) & (ratio < 5.0)]
    if len(ratio) < 8:
        return 1.0, 0, 0.0
    s = float(np.median(ratio))
    return s, int(len(ratio)), float(np.median(np.abs(ratio - s)))


def write_ply(path: Path, pts: np.ndarray, colors: np.ndarray) -> None:
    """binary_little_endian x,y,z,red,green,blue —— nerfstudio 读得动的格式。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    head = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    rec = np.empty(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["red"], rec["green"], rec["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    with path.open("wb") as f:
        f.write(head.encode())
        f.write(rec.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description="单视角 DP2 深度 -> 种子点云")
    ap.add_argument("--data", default="data/synthetic_tex_ns", help="含 transforms.json 与 sparse_pc.ply 的目录")
    ap.add_argument("--view", type=int, default=0, help="用第几帧（transforms.json 的 frames 顺序）")
    ap.add_argument("--model", default="S", choices=["S", "B", "L", "H"])
    ap.add_argument("--stride", type=int, default=2, help="像素抽样步长（2 -> 1/4 点数）")
    ap.add_argument("--max-depth", type=float, default=0.0, help="超过这个深度（已缩放）的点丢掉，0 表示按 99.5 分位")
    ap.add_argument("--out", default="", help="输出 ply，默认 .tmp/ab/seed_view<N>.ply")
    ap.add_argument("--report", default="", help="输出 JSON 报告，默认与 ply 同名 .json")
    args = ap.parse_args()

    from PIL import Image

    data = Path(args.data) if Path(args.data).is_absolute() else (ROOT / args.data)
    meta = load_transforms(data)
    frames = meta["frames"]
    if not (0 <= args.view < len(frames)):
        raise SystemExit(f"--view 越界：数据集只有 {len(frames)} 帧")
    fr = frames[args.view]
    img_path = data / fr["file_path"]
    img_np = np.asarray(Image.open(img_path).convert("RGB"), np.uint8)
    fl_x, fl_y = float(meta["fl_x"]), float(meta.get("fl_y", meta["fl_x"]))
    cx, cy = float(meta["cx"]), float(meta["cy"])
    K = np.array([[fl_x, 0, cx], [0, fl_y, cy], [0, 0, 1]], np.float64)
    world2cam = np.asarray(fr["transform_matrix"], np.float64)
    cam2world = np.linalg.inv(world2cam)

    dp2.prepare_env()
    from depth_pro_2.model import to_normalized_tensor

    model, dev = dp2.load_model(dp2.ensure_weights(args.model))
    depth = model.infer(to_normalized_tensor(img_np, dev), f_px=fl_x)["depth"].squeeze().cpu().numpy().astype(np.float32)
    if depth.shape != img_np.shape[:2]:
        raise SystemExit(f"深度尺寸 {depth.shape} 与原图 {img_np.shape[:2]} 不一致")
    print(f"DP2-{args.model}: {img_path.name} 深度 {depth.shape} 中位 {np.median(depth):.3f} m", flush=True)

    scale, nfit, mad = 1.0, 0, 0.0
    ply = data / "sparse_pc.ply"
    if ply.exists():
        scale, nfit, mad = fit_scale(read_ply(ply), world2cam, K, depth)
    if nfit < 8:
        print("警告：没有可用的稀疏点，尺度退化为 1.0（世界尺度可能差几倍）", flush=True)
    print(f"尺度拟合：{scale:.4f}（{nfit} 个稀疏点，MAD {mad:.4f}）", flush=True)

    d = depth * scale
    finite = np.isfinite(d) & (d > 1e-3)
    limit = args.max_depth if args.max_depth > 0 else float(np.percentile(d[finite], 99.5))
    ys, xs = np.mgrid[0:d.shape[0]:args.stride, 0:d.shape[1]:args.stride]
    keep = finite[ys, xs] & (d[ys, xs] <= limit)
    ys, xs = ys[keep], xs[keep]
    zz = d[ys, xs]
    p_cam = np.stack([(xs - cx) / fl_x * zz, (ys - cy) / fl_y * zz, zz, np.ones_like(zz)], 1)
    pts_ply = (p_cam @ cam2world.T)[:, :3]
    cols = img_np[ys, xs]

    out = Path(args.out) if args.out else (ROOT / ".tmp" / "ab" / f"seed_view{args.view}.ply")
    if not out.is_absolute():
        out = ROOT / out
    write_ply(out, pts_ply.astype(np.float32), cols)
    r90 = float(np.percentile(np.linalg.norm(pts_ply - pts_ply.mean(0), axis=1), 90))
    print(f"写 {out}：{len(pts_ply)} 点，包围球 r90={r90:.2f}", flush=True)

    rep = Path(args.report) if args.report else out.with_suffix(".json")
    if not rep.is_absolute():
        rep = ROOT / rep
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps({
        "data": str(data.relative_to(ROOT)) if data.is_relative_to(ROOT) else str(data),
        "view": args.view, "image": fr["file_path"], "model": args.model,
        "points": int(len(pts_ply)), "stride": args.stride,
        "scale": scale, "scale_points": nfit, "scale_mad": mad,
        "depth_median_m": float(np.median(depth)), "radius90": r90,
        "ply": str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        prev = out.with_suffix(".png")
        fig, ax = plt.subplots(1, 3, figsize=(15, 4), dpi=110)
        ax[0].imshow(img_np); ax[0].set_title(f"view {args.view} · {img_path.name}"); ax[0].axis("off")
        im = ax[1].imshow(d, cmap="viridis"); ax[1].set_title("DP2 depth (m, scaled)"); ax[1].axis("off")
        plt.colorbar(im, ax=ax[1], fraction=0.046)
        ax[2].scatter(pts_ply[:, 0], pts_ply[:, 2], c=cols / 255.0, s=0.6, linewidths=0)
        ax[2].set_title(f"seed cloud top view · {len(pts_ply)} pts"); ax[2].set_aspect("equal")
        fig.tight_layout(); fig.savefig(prev); plt.close(fig)
        print(f"预览 {prev}", flush=True)
    except Exception as e:
        print(f"预览失败（不影响结果）：{e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
