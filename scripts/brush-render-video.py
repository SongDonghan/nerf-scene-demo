"""给 Brush 导出的 PLY 渲染环绕视频（不依赖 nerfstudio）。

Brush 只吐 `export_<step>.ply`（3DGS 高斯），没有 `config.yml`，所以 `ns-video.py`
那套 `get_outputs_for_camera` 用不了。这里用 torch 写一个最小的点光栅器：

    投影（透视）→ 9 个高斯采样点 → z-buffer 取最近深度 → 同深度带内按高斯权重混色

输出 PNG 序列后用 ffmpeg 编码 mp4。默认绕场景中心转一圈、抬高 12°，
视角/半径都来自 PLY 的鲁棒包围球（见 brush_splat.py 的长尾裁剪）。
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brush_splat import read_ply, filtered  # noqa: E402


def load_splats(ply: str, max_points: int = 400000, clip: float = 2.2):
    s = filtered(read_ply(ply))
    xyz = s["xyz"]
    # Brush 训练里留了大量浮空长尾（实测 360_garden 30k：整云 p90 距离 400+，而真正的花园半径只有 ~11）。
    # 中心用「高不透明度核」的中位数，半径用核的 p85，只保留 clip 倍半径内的点；否则镜头只能看到一片草皮。
    core = s["opacity"] > 0.3
    center = np.median(xyz[core] if core.sum() > 100 else xyz, axis=0)
    d = np.linalg.norm(xyz - center, axis=1)
    ref = core if core.sum() > 100 else np.ones(len(xyz), bool)
    radius = float(np.percentile(d[ref], 85))
    keep = d <= max(radius * clip, 1e-6)
    if keep.sum() >= 512:
        s = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == s["count"] else v)
             for k, v in s.items()}
        s["count"] = int(keep.sum())
    if s["count"] > max_points:
        rng = np.random.default_rng(0)
        idx = rng.choice(s["count"], max_points, replace=False)
        s = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == s["count"] else v)
             for k, v in s.items()}
        s["count"] = len(idx)
    s["center"] = center
    s["scene_radius"] = radius
    s["cam_radius"] = None
    return s


def look_at(pos, target, up=(0.0, 1.0, 0.0)):
    f = np.asarray(target, np.float64) - np.asarray(pos, np.float64)
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, np.float64))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return r, u, f


def render_frame(pos, target, splats, w, h, fov_deg, device, exposure=1.0, bg=(8, 8, 12),
                 splat_scale=1.6, up=(0.0, 1.0, 0.0)):
    r, u, f = look_at(pos, target, up=up)
    xyz = torch.as_tensor(splats["xyz"], device=device, dtype=torch.float32)
    rel = xyz - torch.as_tensor(pos, device=device, dtype=torch.float32)
    x = rel @ torch.as_tensor(r, device=device, dtype=torch.float32)
    y = rel @ torch.as_tensor(u, device=device, dtype=torch.float32)
    z = rel @ torch.as_tensor(f, device=device, dtype=torch.float32)
    fx = 0.5 * w / math.tan(math.radians(fov_deg) * 0.5)
    fy = fx
    ok = z > 0.15
    if not torch.any(ok):
        return np.zeros((h, w, 3), np.uint8)
    x, y, z = x[ok], y[ok], z[ok]
    rad = torch.as_tensor(splats["radius"], device=device, dtype=torch.float32)[ok]
    col = torch.as_tensor(splats["rgb"], device=device, dtype=torch.float32)[ok]
    opa = torch.as_tensor(splats["opacity"], device=device, dtype=torch.float32)[ok]

    uu = fx * x / z + w * 0.5
    vv = h * 0.5 - fy * y / z
    rp = torch.clamp(fx * rad / z * splat_scale, 1.2, 24.0)

    # 3x3 采样（偏移量按半径缩放），每个采样带高斯权重
    offs = torch.tensor([[-1.0, -1.0], [0.0, -1.0], [1.0, -1.0],
                         [-1.0, 0.0], [0.0, 0.0], [1.0, 0.0],
                         [-1.0, 1.0], [0.0, 1.0], [1.0, 1.0]], device=device)
    k = offs.shape[0]
    sx = uu[:, None] + offs[None, :, 0] * rp[:, None] * 0.8
    sy = vv[:, None] + offs[None, :, 1] * rp[:, None] * 0.8
    px = torch.round(sx).long().reshape(-1)
    py = torch.round(sy).long().reshape(-1)
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    weights = torch.exp(-2.0 * (offs[:, 0] ** 2 + offs[:, 1] ** 2))[None, :].expand_as(sx).reshape(-1)
    weights = weights * opa[:, None].expand(-1, k).reshape(-1)
    pix = torch.where(inside, py * w + px, torch.full_like(px, -1))
    zz = z[:, None].expand(-1, k).reshape(-1)

    depth = torch.full((h * w,), 1e30, device=device, dtype=torch.float32)
    valid = pix >= 0
    depth = depth.scatter_reduce(0, pix[valid], zz[valid], reduce="amin", include_self=True)
    near = depth[pix.clamp(min=0)]
    tol = zz * 0.02 + 0.05
    hit = valid & (zz <= near + tol)
    acc_w = torch.zeros((h * w,), device=device, dtype=torch.float32)
    acc_c = torch.zeros((h * w, 3), device=device, dtype=torch.float32)
    ww = torch.where(hit, weights, torch.zeros_like(weights))
    acc_w = acc_w.scatter_add(0, pix[hit], ww[hit])
    cc = col[:, None, :].expand(-1, k, -1).reshape(-1, 3)
    for ch in range(3):
        acc_c[:, ch] = acc_c[:, ch].scatter_add(0, pix[hit], ww[hit] * cc[hit, ch])
    img = torch.zeros((h * w, 3), device=device, dtype=torch.float32)
    m = acc_w > 1e-6
    img[m] = acc_c[m] / acc_w[m, None]
    img = img.clamp(0, 1) * float(exposure)
    img = img.reshape(h, w, 3).pow(1 / 2.2)  # 近似 sRGB
    bgc = torch.tensor([c / 255.0 for c in bg], device=device, dtype=torch.float32)
    img = torch.where((acc_w > 1e-6).reshape(h, w, 1), img, bgc)
    return (img.clamp(0, 1).mul(255).byte().cpu().numpy())


def main() -> int:
    ap = argparse.ArgumentParser(description="Brush PLY 环绕视频（torch 点光栅器）")
    ap.add_argument("--ply", required=True)
    ap.add_argument("--output-path", required=True)
    ap.add_argument("--num-frames", type=int, default=240)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--fov", type=float, default=50.0)
    ap.add_argument("--elev", type=float, default=30.0)
    ap.add_argument("--dist-scale", type=float, default=2.2)
    ap.add_argument("--clip", type=float, default=2.2, help="保留核心半径的多少倍（裁浮空长尾）")
    ap.add_argument("--exposure", type=float, default=1.0)
    ap.add_argument("--splat-scale", type=float, default=2.6)
    ap.add_argument("--ss", type=int, default=2, help="超采样倍数（渲染后缩回目标分辨率）")
    ap.add_argument("--preview", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    splats = load_splats(args.ply, clip=args.clip)
    center = splats["center"]
    base = splats["cam_radius"] or splats["scene_radius"]
    dist = base * args.dist_scale
    print("[brush-video] %d splats, center %s, radius %.2f, dist %.2f, device %s"
          % (splats["count"], np.round(center, 2), splats["scene_radius"], dist, device), flush=True)

    elev = math.radians(args.elev)
    # Brush 导出的 PLY 实际是 COLMAP 的 z-up（header 写 y，但实测绕 y 转会把草地转成隧道），
    # 所以环绕轴用 +z，相机在 x-y 平面绕、抬高 elev。
    def cam_pos(yaw):
        return center + dist * np.array([math.cos(yaw) * math.cos(elev),
                                         math.sin(yaw) * math.cos(elev),
                                         math.sin(elev)])

    frames_dir = Path(args.output_path).with_suffix("")
    frames_dir = frames_dir.parent / (frames_dir.name + "_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    if args.preview:
        img = render_frame(cam_pos(0.0), center, splats, args.width * args.ss, args.height * args.ss,
                           args.fov, device, args.exposure, splat_scale=args.splat_scale, up=(0, 0, 1))
        im = Image.fromarray(img).resize((args.width, args.height), Image.LANCZOS)
        im.save(args.preview)
        print("[brush-video] preview ->", args.preview, flush=True)
        return 0

    for i in range(args.num_frames):
        yaw = 2 * math.pi * i / args.num_frames
        img = render_frame(cam_pos(yaw), center, splats, args.width * args.ss, args.height * args.ss,
                           args.fov, device, args.exposure, splat_scale=args.splat_scale, up=(0, 0, 1))
        Image.fromarray(img).resize((args.width, args.height), Image.LANCZOS).save(
            frames_dir / ("frame_%04d.png" % i))
        if i % 20 == 0:
            print("[brush-video] frame %d/%d  %.1fs" % (i + 1, args.num_frames, time.time() - t0), flush=True)

    out = Path(args.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
           "-i", str(frames_dir / "frame_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "20", str(out)]
    subprocess.run(cmd, check=True)
    print("[brush-video] done %s (%.1fs)" % (out, time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
