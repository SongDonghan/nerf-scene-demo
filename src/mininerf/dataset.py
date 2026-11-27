"""Dataset utilities: read a nerfstudio-format dataset and generate rays.

Layout produced by ns-process-data:

    <data-dir>/
      images/0001.jpg ...
      transforms.json   # frames[].file_path, fl_x, fl_y, cx, cy, w, h, transform_matrix

transform_matrix is a 4x4 camera-to-world matrix in the OpenGL convention
(camera looks down -Z, +Y up), the same convention nerfstudio uses.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _to_tensor(x):
    return torch.from_numpy(np.asarray(x, dtype=np.float32))


@dataclass
class Frame:
    image: torch.Tensor  # (H, W, 3) float32 in [0, 1]
    c2w: torch.Tensor    # (4, 4) float32 camera-to-world


def load_frames(data_dir, downscale=1, max_frames=None):
    """Load all frames plus the average focal length (pixels, after downscale)."""
    data_dir = Path(data_dir)
    meta_path = data_dir / "transforms.json"
    if not meta_path.exists():
        raise FileNotFoundError(str(meta_path) + " not found - run ns-process-data first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    frames = []
    focals = []
    for entry in meta["frames"]:
        rel = entry["file_path"]
        if not rel.lower().endswith((".png", ".jpg", ".jpeg")):
            rel = rel + ".jpg"
        candidates = [data_dir / rel, data_dir / "images" / Path(rel).name]
        img_path = next((p for p in candidates if p.exists()), None)
        if img_path is None:
            continue
        img = Image.open(img_path).convert("RGB")
        if downscale > 1:
            img = img.resize((img.width // downscale, img.height // downscale), Image.BILINEAR)
        frames.append(Frame(image=_to_tensor(np.asarray(img) / 255.0), c2w=_to_tensor(entry["transform_matrix"])))
        if "fl_x" in meta and "fl_y" in meta:
            focals.append(float(meta["fl_x"]) / downscale)
        elif "camera_angle_x" in meta:
            focals.append(0.5 * img.width / np.tan(0.5 * float(meta["camera_angle_x"])))
        else:
            raise KeyError("transforms.json has neither fl_x nor camera_angle_x")
        if max_frames and len(frames) >= max_frames:
            break

    if not frames:
        raise RuntimeError("no images found for " + str(data_dir))
    return frames, float(np.mean(focals))


def scene_bounds(frames):
    """Return the mean camera position and a radius that covers the whole capture."""
    centers = torch.stack([f.c2w[:3, 3] for f in frames])
    mean = centers.mean(dim=0)
    radius = float((centers - mean).norm(dim=-1).max())
    return mean, max(radius, 1e-3)


def generate_rays(frame, focal):
    """Return per-pixel ray origins (H*W,3) and normalised directions (H*W,3)."""
    h, w, _ = frame.image.shape
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    # Camera space: +X right, +Y down (image convention), -Z forward.
    dirs_cam = torch.stack(
        [(xs - w / 2.0 + 0.5) / focal, (ys - h / 2.0 + 0.5) / focal, -torch.ones_like(xs, dtype=torch.float32)],
        dim=-1,
    )
    rot = frame.c2w[:3, :3]
    dirs = dirs_cam.reshape(-1, 3) @ rot.t()
    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    origins = frame.c2w[:3, 3].expand_as(dirs).clone()
    return origins, dirs


def sample_near_far(origins, dirs, center, radius):
    """Slab-march each ray through a sphere around the capture and return (near, far)."""
    oc = origins - center
    b = 2.0 * (dirs * oc).sum(-1)
    c = (oc * oc).sum(-1) - radius ** 2
    disc = (b * b - 4 * c).clamp_min(1e-8)
    sq = disc.sqrt()
    near = (-b - sq) / 2.0
    far = (-b + sq) / 2.0
    near = near.clamp_min(1e-3)
    far = torch.where(far > near + 1e-3, far, near + max(2.0 * radius, 1.0))
    return near, far


class RayBatch:
    """All training rays of a capture, as flat tensors."""

    def __init__(self, frames, focal):
        origins, dirs, rgbs = [], [], []
        center, radius = scene_bounds(frames)
        self.center, self.radius = center, radius
        nears, fars = [], []
        for frame in frames:
            o, d = generate_rays(frame, focal)
            near, far = sample_near_far(o, d, center, radius)
            nears.append((near - 0.02 * radius).clamp_min(1e-3))
            fars.append(far)
            origins.append(o)
            dirs.append(d)
            rgbs.append(frame.image.reshape(-1, 3))
        self.origins = torch.cat(origins)
        self.dirs = torch.cat(dirs)
        self.rgbs = torch.cat(rgbs)
        self.near = torch.cat(nears)
        self.far = torch.cat(fars)

    def __len__(self):
        return self.origins.shape[0]

    def to(self, device):
        for name in ("origins", "dirs", "rgbs", "near", "far", "center"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def sample(self, batch_size):
        idx = torch.randint(0, len(self), (batch_size,), device=self.origins.device)
        return {
            "origins": self.origins[idx],
            "dirs": self.dirs[idx],
            "rgbs": self.rgbs[idx],
            "near": self.near[idx],
            "far": self.far[idx],
        }


def normalize_batch(batch, center, radius):
    """Shift/scale a RayBatch into the unit sphere the MLP is trained on."""
    batch.origins = (batch.origins - center) / radius
    batch.near = ((batch.near - 0.02 * radius).clamp_min(1e-3)) / radius
    batch.far = batch.far / radius
    batch.center = batch.center / radius
    batch.radius = float(radius)
    return batch
