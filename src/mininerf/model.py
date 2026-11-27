"""Minimal NeRF: positional encoding, MLP, and volume rendering (pure PyTorch).

Implements the core of "NeRF: Representing Scenes as Neural Radiance Fields for
View Synthesis" (Mildenhall et al., 2020) without custom CUDA kernels, so it runs
on any recent PyTorch install.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Map x to [x, sin(2^k pi x), cos(2^k pi x)] for k < n_freqs."""

    def __init__(self, n_freqs, include_input=True):
        super().__init__()
        self.n_freqs = n_freqs
        self.include_input = include_input
        self.register_buffer("freq_bands", 2.0 ** torch.arange(n_freqs, dtype=torch.float32), persistent=False)

    def dim(self, n_channels):
        out = n_channels * self.n_freqs * 2
        return out + (n_channels if self.include_input else 0)

    def forward(self, x):
        out = [x] if self.include_input else []
        for band in self.freq_bands:
            out.append(torch.sin(x * band * math.pi))
            out.append(torch.cos(x * band * math.pi))
        return torch.cat(out, dim=-1)


class NeRFMLP(nn.Module):
    """Density branch (view independent) + colour branch (view dependent)."""

    def __init__(self, pos_enc, dir_enc, hidden=256, num_layers=8, skip=(4,)):
        super().__init__()
        self.skip = set(skip)
        in_dim = pos_enc.dim(3)
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                layer_in = in_dim
            elif i in self.skip:
                layer_in = in_dim + hidden  # skip connection concatenates the input again
            else:
                layer_in = hidden
            self.layers.append(nn.Linear(layer_in, hidden))
        self.sigma_out = nn.Linear(hidden, 1)
        self.feature_out = nn.Linear(hidden, hidden)
        self.dir_out = nn.Sequential(nn.Linear(dir_enc.dim(3), 128), nn.ReLU(), nn.Linear(128, hidden // 2))
        self.color_out = nn.Sequential(nn.Linear(hidden + hidden // 2, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 3))

    def forward(self, pts_enc, view_enc):
        h = pts_enc
        for i, layer in enumerate(self.layers):
            if i in self.skip:
                h = torch.cat([pts_enc, h], dim=-1)
            h = F.relu(layer(h))
        sigma = F.softplus(self.sigma_out(h) - 1.0)
        feat = self.feature_out(h)
        view = self.dir_out(view_enc)
        rgb = torch.sigmoid(self.color_out(torch.cat([feat, view], dim=-1)))
        return rgb, sigma


def inverse_depth_samples(u, near, far):
    """Map uniform u in [0,1] to distance, denser near the camera."""
    return 1.0 / (1.0 / near + u * (1.0 / far - 1.0 / near))


def stratified_t(batch, n_samples, perturb=True):
    near = batch["near"].unsqueeze(-1)
    far = batch["far"].unsqueeze(-1)
    u = torch.linspace(0.0, 1.0, n_samples, device=near.device).expand(near.shape[0], n_samples)
    if perturb:
        mid = 0.5 * (u[:, 1:] + u[:, :-1])
        lower = torch.cat([u[:, :1], mid], dim=-1)
        upper = torch.cat([mid, u[:, -1:]], dim=-1)
        u = lower + (upper - lower) * torch.rand_like(u)
    return inverse_depth_samples(u, near, far)


def sample_pdf(bins, weights, n_samples, perturb=True):
    """Importance sampling: draw n_samples distances where the coarse weights are large."""
    device = bins.device
    weights = weights + 1e-5
    pdf = weights / weights.sum(dim=-1, keepdim=True)
    cdf = torch.cumsum(pdf, dim=-1)
    cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)
    if perturb:
        u = torch.rand(cdf.shape[0], n_samples, device=device)
    else:
        u = torch.linspace(0.0, 1.0, n_samples, device=device).expand(cdf.shape[0], n_samples)
    idx = torch.searchsorted(cdf.contiguous(), u.contiguous(), right=True).clamp(1, cdf.shape[-1] - 1)
    below = cdf.gather(-1, idx - 1)
    above = cdf.gather(-1, idx)
    frac = (u - below) / (above - below).clamp_min(1e-8)
    mids = torch.cat([bins[:, :1], 0.5 * (bins[:, 1:] + bins[:, :-1]), bins[:, -1:]], dim=-1)
    return mids.gather(-1, idx - 1) * (1 - frac) + mids.gather(-1, idx) * frac


def integrate(rgb, sigma, t_vals, white_bg=False):
    """Alpha-composite the samples. Shapes: rgb (B,N,3), sigma (B,N), t_vals (B,N)."""
    deltas = torch.empty_like(t_vals)
    deltas[:, :-1] = t_vals[:, 1:] - t_vals[:, :-1]
    deltas[:, -1] = 1e10

    alpha = 1.0 - torch.exp(-sigma * deltas)
    transmittance = torch.cumprod(
        torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-10], dim=-1), dim=-1
    )[:, :-1]
    weights = alpha * transmittance
    acc = (weights.unsqueeze(-1) * rgb).sum(dim=1)
    depth = (weights * t_vals).sum(dim=1)
    if white_bg:
        acc = acc + (1.0 - weights.sum(dim=1, keepdim=True))
    return acc, depth, weights


def render_rays(model, pos_enc, dir_enc, origins, dirs, t_vals, white_bg=False):
    """Evaluate the field along t_vals and integrate. Returns (rgb, depth, weights)."""
    pts = origins.unsqueeze(1) + dirs.unsqueeze(1) * t_vals.unsqueeze(-1)  # (B,N,3)
    view_enc = dir_enc(dirs).unsqueeze(1).expand(-1, t_vals.shape[1], -1)
    rgb, sigma = model(pos_enc(pts), view_enc)
    return integrate(rgb, sigma.squeeze(-1), t_vals, white_bg=white_bg)
