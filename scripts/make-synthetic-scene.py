"""Render a tiny analytic scene to a nerfstudio-format dataset.

Useful as a smoke test / demo: no photos, no COLMAP, no download.

Besides RGB, the scene can also emit *exact* geometry ground truth, because every
pixel is a closed-form ray hit:

    depth  -> camera-space z depth (distance along the optical axis), inf on sky
    normal -> world-space unit normal, zero on sky
    albedo -> unlit base color in 0..1, for relighting / material experiments

    python scripts/make-synthetic-scene.py --out data/synthetic
    python scripts/make-synthetic-scene.py --out data/synthetic_tex --passes rgb,depth,normal
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

# rich  = 高频散斑，SIFT/3DGS 都爱 (训练主场景)
# smooth = 低频纹理，用来区分「采样密度」与「纹理混叠」两个因素
TEXTURES = {
    "rich": {"speckle": 45.0, "sphere_speckle": 25.0, "octaves": (3.0, 7.0, 15.0, 31.0)},
    "smooth": {"speckle": 6.0, "sphere_speckle": 5.0, "octaves": (1.5, 3.0, 6.0)},
}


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


def fbm(p, seed=0.0, octaves=(3.0, 7.0, 15.0, 31.0)):
    """Cheap multi-octave sine noise -> high-frequency texture SIFT can lock onto."""
    v = np.zeros(len(p))
    amp = 0.5
    for k, freq in enumerate(octaves):
        v += amp * np.sin(p[:, 0] * freq * 1.7 + p[:, 1] * freq * 1.1 + p[:, 2] * freq * 0.9 + seed + k)
        amp *= 0.5
    return v


def render_pass(w, h, focal, c2w, light_dir, texture="rich", passes=("rgb",)):
    """Ray cast the analytic scene and return the requested passes.

    Returns dict with any of:
        rgb    (h, w, 3) uint8
        depth  (h, w)    float32  camera-space z, inf where the ray escapes
        normal (h, w, 3) float32  world-space unit normal, 0 on sky
        albedo (h, w, 3) float32  unlit base color, 0..1
    """
    cfg = TEXTURES[texture]
    ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    dirs_cam = np.stack([(xs - w / 2 + 0.5) / focal, (ys - h / 2 + 0.5) / focal, -np.ones_like(xs, dtype=np.float64)], -1)
    dirs = dirs_cam.reshape(-1, 3) @ c2w[:3, :3].T
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    origin = c2w[:3, 3]
    forward = -c2w[:3, 2]
    cos_axis = dirs @ forward  # 1.0 on the optical axis, so t*cos = z depth

    # sky
    sun = dirs @ np.asarray(light_dir, dtype=np.float64) / np.linalg.norm(light_dir)
    color = np.stack([0.55 + 0.35 * sun, 0.62 + 0.3 * sun, 0.85 + 0.12 * sun], -1).clip(0, 1)
    albedo = color.copy()
    normal = np.zeros_like(color)
    t_hit = np.full(len(dirs), np.inf)

    # floor plane y = -1
    denom = dirs[:, 1]
    t_plane = np.where(np.abs(denom) > 1e-6, (-1.0 - origin[1]) / np.where(np.abs(denom) > 1e-6, denom, 1.0), np.inf)
    valid = (t_plane > 0) & (t_plane < 60)
    point = origin + dirs * np.where(valid, t_plane, 0.0)[:, None]
    checker = ((np.floor(point[:, 0]) + np.floor(point[:, 2])) % 2)[:, None]
    floor_albedo = np.where(checker > 0, np.array([[0.72, 0.72, 0.74]]), np.array([[0.35, 0.36, 0.40]]))
    tex = fbm(point, 1.3, cfg["octaves"])[:, None]
    floor_albedo = floor_albedo * (0.55 + 0.9 * tex) * (0.5 + 0.9 * speckle(point, cfg["speckle"])[:, None])
    shade = 0.55 + 0.45 * np.clip(-dirs[:, 1], 0, 1)[:, None]
    color = np.where(valid[:, None], floor_albedo * shade, color)
    albedo = np.where(valid[:, None], floor_albedo, albedo)
    normal = np.where(valid[:, None], np.array([[0.0, 1.0, 0.0]]), normal)
    t_hit = np.where(valid, t_plane, t_hit)

    # sphere at origin r=1
    b = 2.0 * (dirs @ origin)
    c = float(origin @ origin) - 1.0
    disc = b * b - 4 * c
    t_sphere = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / 2.0, np.inf)
    ok = (t_sphere > 0) & (t_sphere < 60) & (t_sphere < t_hit)

    hit_p = origin + dirs * np.where(ok, t_sphere, 0.0)[:, None]
    n_sphere = hit_p / (np.linalg.norm(hit_p, axis=-1, keepdims=True) + 1e-12)
    lam = np.clip(n_sphere @ (np.asarray(light_dir, dtype=np.float64) / np.linalg.norm(light_dir)), 0, 1)
    band = ((np.floor((np.arctan2(n_sphere[:, 2], n_sphere[:, 0]) / (2 * math.pi) + 0.5) * 12)) % 2)[:, None]
    base = np.where(band > 0, np.array([[0.95, 0.55, 0.25]]), np.array([[0.20, 0.55, 0.90]]))
    tex_s = fbm(n_sphere * 2.0, 4.1, cfg["octaves"])[:, None] * (0.4 + 1.2 * speckle(n_sphere * 6.0, cfg["sphere_speckle"])[:, None])
    sphere_albedo = base * (0.7 + 0.7 * tex_s)
    sphere_color = base * (0.25 + 0.85 * lam[:, None]) * (0.7 + 0.7 * tex_s) + 0.12 * np.clip(n_sphere[:, 1], 0, 1)[:, None]
    color = np.where(ok[:, None], sphere_color, color)
    albedo = np.where(ok[:, None], sphere_albedo, albedo)
    normal = np.where(ok[:, None], n_sphere, normal)
    t_hit = np.where(ok, t_sphere, t_hit)

    out = {}
    if "rgb" in passes:
        out["rgb"] = (color.reshape(h, w, 3).clip(0, 1) * 255).astype(np.uint8)
    if "depth" in passes:
        out["depth"] = (t_hit * cos_axis).reshape(h, w).astype(np.float32)
    if "normal" in passes:
        out["normal"] = normal.reshape(h, w, 3).astype(np.float32)
    if "albedo" in passes:
        out["albedo"] = albedo.reshape(h, w, 3).clip(0, 1).astype(np.float32)
    return out


def render(w, h, focal, c2w, light_dir, texture="rich"):
    """Backwards-compatible RGB-only entry point."""
    return render_pass(w, h, focal, c2w, light_dir, texture=texture, passes=("rgb",))["rgb"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--radius", type=float, default=3.2)
    p.add_argument("--elevation", type=float, default=0.45)
    p.add_argument("--focal", type=float, default=0.0, help="默认 0.9*width（与训练集一致）")
    p.add_argument("--texture", choices=sorted(TEXTURES), default="rich")
    p.add_argument("--passes", default="rgb", help="逗号分隔：rgb,depth,normal,albedo")
    args = p.parse_args()

    passes = tuple(x.strip() for x in args.passes.split(",") if x.strip())
    unknown = [x for x in passes if x not in ("rgb", "depth", "normal", "albedo")]
    if unknown:
        raise SystemExit("[错误] 未知 pass：%s" % unknown)

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for name in ("depth", "normal", "albedo"):
        if name in passes:
            (out / name).mkdir(parents=True, exist_ok=True)
    focal = args.focal if args.focal > 0 else 0.9 * args.width
    light = (0.6, 1.0, 0.4)
    frames = []
    for i in range(args.frames):
        angle = 2 * math.pi * i / args.frames
        pos = np.array([args.radius * math.cos(angle), args.radius * math.sin(args.elevation), args.radius * math.sin(angle)])
        c2w = look_at(pos, (0.0, -0.15, 0.0))
        res = render_pass(args.width, args.height, focal, c2w, light, args.texture, passes)
        stem = "frame_" + str(i).zfill(3)
        rel = "images/" + stem + ".png"
        Image.fromarray(res["rgb"]).save(out / rel)
        if "depth" in passes:
            np.save(out / "depth" / (stem + ".npy"), res["depth"])
        if "normal" in passes:
            np.save(out / "normal" / (stem + ".npy"), res["normal"])
        if "albedo" in passes:
            np.save(out / "albedo" / (stem + ".npy"), res["albedo"])
        frames.append({"file_path": rel, "transform_matrix": c2w.tolist()})
    meta = {
        "fl_x": focal,
        "fl_y": focal,
        "cx": args.width / 2.0,
        "cy": args.height / 2.0,
        "w": args.width,
        "h": args.height,
        "camera_model": "OPENCV",
        "texture": args.texture,
        "passes": list(passes),
        "frames": frames,
    }
    (out / "transforms.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("wrote", args.frames, "frames to", out, "passes =", ",".join(passes), "texture =", args.texture)


if __name__ == "__main__":
    main()
