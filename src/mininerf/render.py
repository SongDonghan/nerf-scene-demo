"""Render novel views / a turntable video from a trained mininerf checkpoint.

    python -m mininerf.render --ckpt outputs/scene/checkpoint.pt --out renders/scene.mp4
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from .dataset import generate_rays, load_frames, sample_near_far
from .model import NeRFMLP, PositionalEncoding, render_rays, sample_pdf, stratified_t


def look_at(position, target, up=(0.0, 1.0, 0.0)):
    """Build a camera-to-world matrix (OpenGL convention) looking from position to target."""
    pos = np.asarray(position, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    forward = tgt - pos
    forward /= np.linalg.norm(forward) + 1e-12
    z_axis = -forward
    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 1e-6:
        x_axis = np.cross(np.array([0.0, 0.0, 1.0]), z_axis)
    x_axis /= np.linalg.norm(x_axis) + 1e-12
    y_axis = np.cross(z_axis, x_axis)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = x_axis
    c2w[:3, 1] = y_axis
    c2w[:3, 2] = z_axis
    c2w[:3, 3] = pos
    return torch.from_numpy(c2w).float()


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    args = ckpt["args"]
    pos_enc = PositionalEncoding(args["pos_freqs"]).to(device)
    dir_enc = PositionalEncoding(args["dir_freqs"]).to(device)
    model = NeRFMLP(pos_enc, dir_enc, hidden=args["hidden"], num_layers=args["layers"]).to(device)
    model.load_state_dict(ckpt["model"])
    pos_enc.load_state_dict(ckpt["pos_enc"])
    dir_enc.load_state_dict(ckpt["dir_enc"])
    model.eval()
    return model, pos_enc, dir_enc, ckpt


@torch.no_grad()
def render_view(model, pos_enc, dir_enc, c2w, focal, center, radius, h, w, n_coarse, n_fine, white_bg, chunk=4096):
    from .dataset import Frame
    frame = Frame(image=torch.zeros(h, w, 3), c2w=c2w.detach().cpu())
    origins, dirs = generate_rays(frame, focal)
    dev = next(model.parameters()).device
    origins, dirs = origins.to(dev), dirs.to(dev)
    near, far = sample_near_far(origins, dirs, center, radius)
    near = (near - 0.02 * radius).clamp_min(1e-3)
    out = []
    for start in range(0, origins.shape[0], chunk):
        sl = slice(start, start + chunk)
        o = (origins[sl] - center) / radius
        d = dirs[sl]
        t_coarse = stratified_t({"near": near[sl] / radius, "far": far[sl] / radius}, n_coarse, perturb=False)
        rgb, _, wts = render_rays(model, pos_enc, dir_enc, o, d, t_coarse, white_bg=white_bg)
        if n_fine:
            t_fine = sample_pdf(t_coarse, wts, n_fine, perturb=False)
            t_all, _ = torch.sort(torch.cat([t_coarse, t_fine], dim=-1), dim=-1)
            rgb, _, _ = render_rays(model, pos_enc, dir_enc, o, d, t_all, white_bg=white_bg)
        out.append(rgb)
    img = torch.cat(out)
    return (img.clamp(0, 1).reshape(h, w, 3).cpu().numpy() * 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", default=None, help="dataset dir, used for image size / focal estimate")
    p.add_argument("--out", default="renders/orbit.mp4")
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--elevation", type=float, default=0.35, help="camera elevation in radians")
    p.add_argument("--distance", type=float, default=1.9, help="orbit radius in scene-radii")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, pos_enc, dir_enc, ckpt = load_checkpoint(args.ckpt, device)
    center = ckpt["center"].float().to(device)
    radius = float(ckpt["radius"])
    focal = float(ckpt["focal"])
    targs = ckpt["args"]
    h = args.height or int(targs.get("height", 480))
    w = args.width or int(targs.get("width", 640))
    white_bg = bool(targs.get("white_bg", False))

    if args.data:
        frames, focal = load_frames(args.data, downscale=targs.get("downscale", 1), max_frames=1)
        h, w = frames[0].image.shape[0], frames[0].image.shape[1]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame_dir = out_path.with_suffix("")
    frame_dir.mkdir(parents=True, exist_ok=True)
    dist = args.distance * radius
    from PIL import Image
    for i in range(args.frames):
        angle = 2.0 * math.pi * i / args.frames
        pos = center.cpu().numpy() + dist * np.array([math.cos(angle), 0.0, math.sin(angle)]) + np.array([0.0, math.sin(args.elevation) * dist * 0.5, 0.0])
        c2w = look_at(pos, center.cpu().numpy())
        img = render_view(model, pos_enc, dir_enc, c2w, focal, center, radius, h, w, targs["coarse"], targs["fine"], white_bg)
        Image.fromarray(img).save(frame_dir / f"frame_{i:05d}.png")
        if (i + 1) % 10 == 0:
            print(f"frame {i + 1}/{args.frames}", flush=True)
    print("wrote", args.frames, "png frames to", frame_dir, flush=True)
    ffmpeg = find_ffmpeg()
    if ffmpeg and out_path.suffix.lower() in (".mp4", ".mov", ".webm"):
        import subprocess
        cmd = [ffmpeg, "-y", "-framerate", str(args.fps), "-i", str(frame_dir / "frame_%05d.png"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(out_path)]
        subprocess.run(cmd, check=False, capture_output=True)
        print("encoded", out_path, flush=True)

def find_ffmpeg():
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except Exception:
        return None


if __name__ == "__main__":
    main()
