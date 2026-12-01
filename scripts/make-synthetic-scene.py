"""Render a tiny analytic scene to a nerfstudio-format dataset.

Useful as a smoke test / demo: no photos, no COLMAP, no download.

    python scripts/make-synthetic-scene.py --out data/synthetic
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def look_at(position, target, up=(0.0, 1.0, 0.0)):
    pos = np.asarray(position, dtype=np.float64)
    forward = np.asarray(target, dtype=np.float64) - pos
    forward /= np.linalg.norm(forward) + 1e-12
    z_axis = -forward
    x_axis = np.cross(np.asarray(up, dtype=np.float64), z_axis)
    x_axis /= np.linalg.norm(x_axis) + 1e-12
    y_axis = np.cross(z_axis, x_axis)
    c2w = np.eye(4)
    c2w[:3, 0] = x_axis
    c2w[:3, 1] = y_axis
    c2w[:3, 2] = z_axis
    c2w[:3, 3] = pos
    return c2w


def speckle(p, freq=45.0):
    """Per-voxel pseudo-random albedo: corners everywhere, ideal for SIFT."""
    v = np.sin(np.floor(p[:, 0] * freq) * 12.9898 + np.floor(p[:, 1] * freq) * 78.233 + np.floor(p[:, 2] * freq) * 37.719)
    return v - np.floor(v)


# 纹理档位：rich = 原版 45/25 高频（SIFT 好用，但像素级 PSNR 对这种纹理会“失明”，
# 见 docs/RESEARCH.md §2.4「纹理混叠天花板」）；smooth = 低频纹理，跨视角 PSNR 才有区分度。
TEXTURES = {
    "rich": {"speckle": 45.0, "sphere_speckle": 25.0, "octaves": (3.0, 7.0, 15.0, 31.0)},
    "smooth": {"speckle": 6.0, "sphere_speckle": 5.0, "octaves": (1.5, 3.0, 6.0)},
}


def fbm(p, seed=0.0, octaves=(3.0, 7.0, 15.0, 31.0)):
    """Cheap multi-octave sine noise -> high-frequency texture SIFT can lock onto."""
    v = np.zeros(len(p))
    amp = 0.5
    for k, freq in enumerate(octaves):
        v += amp * np.sin(p[:, 0] * freq * 1.7 + p[:, 1] * freq * 1.1 + p[:, 2] * freq * 0.9 + seed + k)
        amp *= 0.5
    return v


def render(w, h, focal, c2w, light_dir, texture="rich"):
    """Ray cast a checker sphere on a checker floor with a gradient sky."""
    tex_profile = TEXTURES.get(texture, TEXTURES["rich"])
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    dirs_cam = np.stack([(xs - w / 2 + 0.5) / focal, (ys - h / 2 + 0.5) / focal, -np.ones_like(xs, dtype=np.float64)], -1)
    dirs = dirs_cam.reshape(-1, 3) @ c2w[:3, :3].T
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    origin = c2w[:3, 3]

    # sky
    sun = dirs @ np.asarray(light_dir, dtype=np.float64) / np.linalg.norm(light_dir)
    color = np.stack([0.55 + 0.35 * sun, 0.62 + 0.3 * sun, 0.85 + 0.12 * sun], -1).clip(0, 1)
    hit = np.zeros(len(dirs), dtype=bool)

    # floor plane y = -1
    denom = dirs[:, 1]
    t_plane = np.where(np.abs(denom) > 1e-6, (-1.0 - origin[1]) / np.where(np.abs(denom) > 1e-6, denom, 1.0), np.inf)
    valid = (t_plane > 0) & (t_plane < 60)
    point = origin + dirs * np.where(valid, t_plane, 0.0)[:, None]
    checker = ((np.floor(point[:, 0]) + np.floor(point[:, 2])) % 2)[:, None]
    floor_color = np.where(checker > 0, np.array([[0.72, 0.72, 0.74]]), np.array([[0.35, 0.36, 0.40]]))
    tex = fbm(point, 1.3, tex_profile["octaves"])[:, None]
    floor_color = floor_color * (0.55 + 0.9 * tex) * (0.5 + 0.9 * speckle(point, tex_profile["speckle"])[:, None])
    shade = 0.55 + 0.45 * np.clip(-dirs[:, 1], 0, 1)[:, None]
    color = np.where(valid[:, None], floor_color * shade, color)
    hit |= valid

    # sphere at origin r=1
    b = 2.0 * (dirs @ origin)
    c = float(origin @ origin) - 1.0
    disc = b * b - 4 * c
    t_sphere = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / 2.0, np.inf)
    ok = (t_sphere > 0) & (t_sphere < 60)
    normal = origin + dirs * np.where(ok, t_sphere, 0.0)[:, None]
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    lam = np.clip(normal @ (np.asarray(light_dir, dtype=np.float64) / np.linalg.norm(light_dir)), 0, 1)
    band = ((np.floor((np.arctan2(normal[:, 2], normal[:, 0]) / (2 * math.pi) + 0.5) * 12)) % 2)[:, None]
    base = np.where(band > 0, np.array([[0.95, 0.55, 0.25]]), np.array([[0.20, 0.55, 0.90]]))
    tex_s = fbm(normal * 2.0, 4.1, tex_profile["octaves"])[:, None] * (0.4 + 1.2 * speckle(normal * 6.0, tex_profile["sphere_speckle"])[:, None])
    sphere_color = base * (0.25 + 0.85 * lam[:, None]) * (0.7 + 0.7 * tex_s) + 0.12 * np.clip(normal[:, 1], 0, 1)[:, None]
    color = np.where(ok[:, None], sphere_color, color)
    return (color.reshape(h, w, 3).clip(0, 1) * 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--radius", type=float, default=3.2)
    p.add_argument("--elevation", type=float, default=0.45)
    p.add_argument("--texture", choices=sorted(TEXTURES), default="rich", help="rich=高频纹理（原版）；smooth=低频纹理（跨视角 PSNR 有区分度）")
    args = p.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    focal = 0.9 * args.width
    light = (0.6, 1.0, 0.4)
    frames = []
    for i in range(args.frames):
        angle = 2 * math.pi * i / args.frames
        pos = np.array([args.radius * math.cos(angle), args.radius * math.sin(args.elevation), args.radius * math.sin(angle)])
        c2w = look_at(pos, (0.0, -0.15, 0.0))
        img = render(args.width, args.height, focal, c2w, light, texture=args.texture)
        rel = "images/frame_" + str(i).zfill(3) + ".png"
        Image.fromarray(img).save(out / rel)
        frames.append({"file_path": rel, "transform_matrix": c2w.tolist()})
    meta = {
        "fl_x": focal,
        "fl_y": focal,
        "cx": args.width / 2.0,
        "cy": args.height / 2.0,
        "w": args.width,
        "h": args.height,
        "camera_model": "OPENCV",
        "frames": frames,
    }
    (out / "transforms.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("wrote", args.frames, "frames to", out)


if __name__ == "__main__":
    main()
