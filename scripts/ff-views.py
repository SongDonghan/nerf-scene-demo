#!/usr/bin/env python
"""把单图前馈出来的高斯场景转成一个「能训练」的小数据集。

思路：TripoSR 只给了一个物体（规范空间、+Y 朝上、物体居中），没有多视角图；
但它给的 mesh 可以任意视角重渲染。于是：
  1) 把前馈的 splat.bin 按 FMT 3 解开成高斯参数；
  2) 环绕它渲 N 个视角（png），相机按 nerfstudio 的 transforms.json 写下来；
  3) 同一批高斯点导出成 sparse_pc.ply —— 这就是 splatfacto 的初始点。

产物目录能直接喂 scripts/ns-run.py --model splatfacto --data <dir>：
前馈点云当初始点、环绕视角当训练监督，出来的是一版「可继续优化」的高斯场景。

用法：
    .venv/Scripts/python.exe scripts/ff-views.py --set 20261203-211130_ff --views 16 --size 256
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

STRIDE = 32


def load_meta(set_dir: Path) -> dict:
    p = set_dir / "splat" / "meta.json"
    if not p.is_file():
        raise SystemExit("找不到 %s（前馈还没跑完？）" % p)
    return json.loads(p.read_text(encoding="utf-8"))


def read_splats(set_dir: Path, meta: dict) -> dict:
    """按 FMT 3 / STRIDE 32 解包：xyz f32x3 | scale f32x3 | quat int8x4 | rgb u8x3 | opacity u8。"""
    p = set_dir / "splat" / "splat.bin"
    buf = np.fromfile(str(p), dtype=np.uint8)
    n = int(meta["count"])
    if buf.size != n * STRIDE:
        raise SystemExit("splat.bin 大小 %d 与 meta.count(%d)*32 不一致" % (buf.size, n))
    buf = buf.reshape(n, STRIDE)
    xyz = buf[:, 0:12].copy().view("<f4").reshape(n, 3).astype(np.float32)
    scale = buf[:, 12:24].copy().view("<f4").reshape(n, 3).astype(np.float32)
    # 四元数存的是 int8 补码，必须按 int8 解释（按 uint8 读会把 -1 读成 255/127）
    quat = (buf[:, 24:28].copy().view(np.int8).astype(np.float32)) / 127.0
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-6)
    rgb = buf[:, 28:31].astype(np.float32) / 255.0
    opacity = buf[:, 31:32].astype(np.float32) / 255.0
    return {"xyz": xyz, "scale": scale, "quat": quat, "rgb": rgb,
            "opacity": opacity, "count": n}


def crop_core(s: dict, clip: float = 2.6) -> dict:
    """前馈点云也有极淡的浮空点；按不透明度核的半径裁一刀，镜头才不会退得太远。"""
    xyz, op = s["xyz"], s["opacity"][:, 0]
    core = op > 0.3
    ref = xyz[core] if core.sum() > 500 else xyz
    center = np.median(ref, axis=0)
    d = np.linalg.norm(xyz - center, axis=1)
    radius = float(np.percentile(d[core] if core.sum() > 500 else d, 85))
    keep = d <= max(radius * clip, 1e-6)
    if keep.sum() < 512:
        return dict(s, center=center, scene_radius=radius)
    out = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == s["count"] else v)
           for k, v in s.items()}
    out["count"] = int(keep.sum())
    out["center"] = center
    out["scene_radius"] = radius
    return out


def orbit_cameras(center, up, dist, n, elev_deg=12.0, fov_deg=50.0, size=256):
    """绕物体均匀摆 n 台相机。方位基用 up 正交化，保证物体一直在画面中心。"""
    up = np.asarray(up, np.float64)
    up = up / np.linalg.norm(up)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = np.cross(up, tmp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    f = 0.5 * size / math.tan(math.radians(fov_deg) * 0.5)
    intr = {"fx": f, "fy": f, "cx": 0.5 * size, "cy": 0.5 * size}
    cams = []
    elev = math.radians(elev_deg)
    for i in range(n):
        a = 2.0 * math.pi * i / n
        d = (math.cos(elev) * (math.cos(a) * e1 + math.sin(a) * e2)
             + math.sin(elev) * up)
        pos = center + dist * d
        fwd = center - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, up)
        if np.linalg.norm(right) < 1e-6:
            right = e1
        right /= np.linalg.norm(right)
        cam_up = np.cross(right, fwd)
        c2w = np.eye(4, dtype=np.float64)
        # nerfstudio 的 transforms.json 用 OpenGL 约定：+X 右、+Y 上、-Z 朝前
        c2w[:3, 0] = right
        c2w[:3, 1] = cam_up
        c2w[:3, 2] = -fwd
        c2w[:3, 3] = pos
        cams.append(c2w)
    return cams, intr


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    cols = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(xyz))
        fh.write("property float x\nproperty float y\nproperty float z\n")
        fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        fh.write("end_header\n")
        for p, c in zip(xyz, cols):
            fh.write("%.6f %.6f %.6f %d %d %d\n" % (p[0], p[1], p[2], c[0], c[1], c[2]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="outputs/_ff 下的目录名，或直接给目录")
    ap.add_argument("--out", default="", help="输出数据集目录，默认 data/ff/<set>")
    ap.add_argument("--views", type=int, default=16)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--elev", type=float, default=12.0)
    ap.add_argument("--fov", type=float, default=50.0)
    ap.add_argument("--dist", type=float, default=0.0, help="相机到中心距离；0 按包围球自动算")
    ap.add_argument("--points", type=int, default=60000, help="sparse_pc.ply 点数")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    set_dir = Path(args.set)
    if not set_dir.is_dir():
        set_dir = ROOT / "outputs" / "_ff" / args.set
    if not set_dir.is_dir():
        raise SystemExit("找不到前馈目录 %s" % set_dir)
    out = Path(args.out) if args.out else ROOT / "data" / "ff" / set_dir.name
    (out / "images").mkdir(parents=True, exist_ok=True)

    meta = load_meta(set_dir)
    # 前馈 meta 里的 radius 是「取景视距」：pack_splats 把包围球半径放大 3 倍
    bbox_r = float(meta.get("radius") or 1.0) / 3.0
    up = meta.get("up") or [0.0, 1.0, 0.0]
    s = crop_core(read_splats(set_dir, meta))
    center = np.asarray(meta.get("center") or s["center"], np.float64)
    dist = args.dist or max(bbox_r * 2.6, 0.2)

    # gsplat 会尝试现场 JIT 编译（往用户目录写 cache，本机被沙箱拒）；先借
    # brush-render-video 的预载逻辑命中仓库内 .torch-extensions/gsplat_cuda/gsplat_cuda.pyd
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("brv", str(ROOT / "scripts" / "brush-render-video.py"))
        brv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(brv)  # type: ignore[union-attr]
        brv._preload_gsplat_cuda()
    except Exception as exc:  # pragma: no cover
        print("[ff-views] 预载 gsplat CUDA 失败（会尝试现场编译）：%s" % exc)

    import torch
    from gsplat import rasterization

    dev = torch.device(args.device)
    cams, intr = orbit_cameras(center, up, dist, args.views, args.elev, args.fov, args.size)

    # 高斯参数是「单场景」形状 (N,·)，不要加 batch 维；只有 viewmats/K 是每视角一条
    p_xyz = torch.as_tensor(s["xyz"], device=dev)
    p_quat = torch.as_tensor(s["quat"], device=dev)
    p_scale = torch.as_tensor(s["scale"], device=dev)
    p_op = torch.as_tensor(s["opacity"].reshape(-1), device=dev)
    p_col = torch.as_tensor(np.clip(s["rgb"], 0, 1), device=dev)
    K = torch.tensor([[intr["fx"], 0.0, intr["cx"]],
                      [0.0, intr["fy"], intr["cy"]],
                      [0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)
    # 背景用深色：白底会让 splatfacto 长出大量白色大高斯铺满画面，漫游时你等于站进一团白雾里。
    # 深色底产出的「雾」跟查看器的深色背景几乎同色，走进去才看得清物体。
    bg = torch.tensor([[0.04, 0.04, 0.05]], device=dev, dtype=torch.float32)

    frames = []
    for i, c2w in enumerate(cams):
        # gsplat 的 viewmat 是 OpenCV 约定（+Y 朝下、+Z 朝前），而 transforms.json 要 OpenGL；
        # 两者只差 y/z 两个轴的符号：w2c_cv = diag(1,-1,-1,1) @ w2c_gl
        flip = np.diag([1.0, -1.0, -1.0, 1.0])
        w2c = (flip @ np.linalg.inv(c2w)).astype(np.float32)
        with torch.no_grad():
            img, _, _ = rasterization(
                p_xyz, p_quat, p_scale, p_op, p_col,
                torch.as_tensor(w2c, device=dev)[None], K[None],
                args.size, args.size, sh_degree=None, render_mode="RGB",
                rasterize_mode="classic", backgrounds=bg,
            )
        arr = (img[0].clamp(0, 1) * 255).byte().cpu().numpy()
        name = "images/%03d.png" % i
        from PIL import Image
        Image.fromarray(arr).save(out / name)
        frames.append({"file_path": name, "transform_matrix": c2w.tolist()})

    transforms = {
        "camera_model": "OPENCV",
        "fl_x": intr["fx"], "fl_y": intr["fy"],
        "cx": intr["cx"], "cy": intr["cy"],
        "w": args.size, "h": args.size,
        "frames": frames,
        "ply_file_path": "sparse_pc.ply",
    }
    (out / "transforms.json").write_text(json.dumps(transforms, indent=1), encoding="utf-8")

    n = min(args.points, s["count"])
    idx = np.random.default_rng(0).choice(s["count"], n, replace=False)
    write_ply(out / "sparse_pc.ply", s["xyz"][idx], s["rgb"][idx])

    info = {"set": set_dir.name, "out": str(out), "views": args.views, "size": args.size,
            "points": n, "count": s["count"], "center": center.tolist(),
            "dist": dist, "elev": args.elev, "fov": args.fov, "up": list(up)}
    (out / "ff_views.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("[ff-views] %s -> %s：%d 视角 %d²、初始点 %d（前馈共 %d 颗高斯）"
          % (set_dir.name, out, args.views, args.size, n, s["count"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
