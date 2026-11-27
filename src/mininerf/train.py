"""Train a minimal NeRF on a nerfstudio-format dataset.

    python -m mininerf.train --data D:/nerf-data/scene --out outputs/scene --iters 200000
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .dataset import RayBatch, load_frames, normalize_batch
from .model import NeRFMLP, PositionalEncoding, render_rays, sample_pdf, stratified_t


def build_parser():
    p = argparse.ArgumentParser(description="Minimal pure-PyTorch NeRF")
    p.add_argument("--data", required=True, help="dataset dir containing transforms.json")
    p.add_argument("--out", default="outputs/default", help="checkpoint / log output dir")
    p.add_argument("--iters", type=int, default=200_000)
    p.add_argument("--batch", type=int, default=2048, help="rays per step")
    p.add_argument("--downscale", type=int, default=2, help="image downscale factor")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--pos-freqs", type=int, default=10)
    p.add_argument("--dir-freqs", type=int, default=4)
    p.add_argument("--coarse", type=int, default=64)
    p.add_argument("--fine", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--bf16", action="store_true", help="bf16 autocast on GPU (~4x faster on Blackwell)")
    p.add_argument("--white-bg", action="store_true")
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--preview-frame", type=int, default=0, help="frame index rendered to preview.png")
    p.add_argument("--seed", type=int, default=0)
    return p


def psnr(mse):
    return float(-10.0 * math.log10(max(mse, 1e-10)))


def render_frame(model, pos_enc, dir_enc, batch, n_coarse, n_fine, chunk=2048, white_bg=False):
    """Render one capture frame from its cached rays (used for previews)."""
    outs = []
    for start in range(0, batch["origins"].shape[0], chunk):
        sl = slice(start, start + chunk)
        sub = {k: v[sl] for k, v in batch.items()}
        t_coarse = stratified_t(sub, n_coarse, perturb=False)
        rgb, _, w = render_rays(model, pos_enc, dir_enc, sub["origins"], sub["dirs"], t_coarse, white_bg=white_bg)
        if n_fine:
            t_fine = sample_pdf(t_coarse, w, n_fine, perturb=False)
            t_all, _ = torch.sort(torch.cat([t_coarse, t_fine], dim=-1), dim=-1)
            rgb, _, _ = render_rays(model, pos_enc, dir_enc, sub["origins"], sub["dirs"], t_all, white_bg=white_bg)
        outs.append(rgb)
    return torch.cat(outs)


def main():
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames, focal = load_frames(args.data, downscale=args.downscale, max_frames=args.max_frames)
    batch = RayBatch(frames, focal).to(device)
    center, radius = batch.center, batch.radius
    batch = normalize_batch(batch, center, radius)
    print(f"loaded {len(frames)} frames, {len(batch)} rays, focal={focal:.1f}, radius={radius:.3f}", flush=True)

    pos_enc = PositionalEncoding(args.pos_freqs).to(device)
    dir_enc = PositionalEncoding(args.dir_freqs).to(device)
    model = NeRFMLP(pos_enc, dir_enc, hidden=args.hidden, num_layers=args.layers).to(device)
    params = list(model.parameters()) + list(pos_enc.parameters()) + list(dir_enc.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.1 ** (1.0 / max(args.iters, 1)))

    preview = None
    if args.preview_frame < len(frames):
        from .dataset import generate_rays, sample_near_far
        o, d = generate_rays(frames[args.preview_frame], focal)
        o, d = o.to(device), d.to(device)
        near, far = sample_near_far(o, d, center, radius)
        preview = {
            "origins": (o - center) / radius,
            "dirs": d,
            "near": (near - 0.02 * radius).clamp_min(1e-3) / radius,
            "far": far / radius,
            "shape": frames[args.preview_frame].image.shape,
        }

    log_path = out_dir / "train_log.jsonl"
    start = time.time()
    running = None
    for step in range(1, args.iters + 1):
        sample = batch.sample(args.batch)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(args.bf16) and device.type == "cuda"):
            t_coarse = stratified_t(sample, args.coarse)
            rgb_c, _, w_c = render_rays(model, pos_enc, dir_enc, sample["origins"], sample["dirs"], t_coarse, white_bg=args.white_bg)
            loss = ((rgb_c - sample["rgbs"].float()) ** 2).mean()
            if args.fine:
                t_fine = sample_pdf(t_coarse, w_c, args.fine)
                t_all, _ = torch.sort(torch.cat([t_coarse, t_fine], dim=-1), dim=-1)
                rgb_f, _, _ = render_rays(model, pos_enc, dir_enc, sample["origins"], sample["dirs"], t_all, white_bg=args.white_bg)
                loss = loss + ((rgb_f - sample["rgbs"].float()) ** 2).mean()
                rgb = rgb_f
            else:
                rgb = rgb_c
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        mse = float(((rgb - sample["rgbs"]) ** 2).mean().detach())
        running = mse if running is None else 0.99 * running + 0.01 * mse
        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - start
            record = {"step": step, "loss": float(loss.detach()), "psnr": psnr(running), "elapsed_s": round(elapsed, 1)}
            print(json.dumps(record), flush=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")

        if step % args.save_every == 0 or step == args.iters:
            ckpt = {
                "model": model.state_dict(),
                "pos_enc": pos_enc.state_dict(),
                "dir_enc": dir_enc.state_dict(),
                "center": center.cpu(),
                "radius": float(radius),
                "focal": focal,
                "args": vars(args),
            }
            torch.save(ckpt, out_dir / "checkpoint.pt")
            if preview is not None:
                with torch.no_grad():
                    img = render_frame(model, pos_enc, dir_enc, preview, args.coarse, args.fine, white_bg=args.white_bg)
                h, w, _ = preview["shape"]
                arr = (img.clamp(0, 1).reshape(h, w, 3).cpu().numpy() * 255).astype(np.uint8)
                from PIL import Image
                Image.fromarray(arr).save(out_dir / "preview.png")
    print("done", flush=True)


if __name__ == "__main__":
    main()
