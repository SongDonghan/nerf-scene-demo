#!/usr/bin/env python3
"""把一次静态对位（composite.json）的场景点云打成查看器用的高斯二进制。

查看器 scripts/gui/comp-view.js 按 32 字节一条读（和 brush_splat.py 的 fmt 2/3 一致）：

    xyz f32(12) | scale f32 x3(12) | quat i8 x4(4, w,x,y,z) | rgb u8 x3 | opacity u8

场景稀疏点云没有协方差，这里统一给一个「米制半径」（默认 1.8 cm）转成单位，
看上去是一粒粒的点 —— 阶段 2 只用它验遮挡，不追求高斯质感。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STRIDE = 32


def _scene_meta():
    spec = importlib.util.spec_from_file_location("scene_meta", ROOT / "scripts" / "scene-meta.py")
    mod = importlib.util.module_from_spec(spec)          # type: ignore[union-attr]
    spec.loader.exec_module(mod)                          # type: ignore[union-attr]
    return mod


def voxel_keep(pts: np.ndarray, vox: float, min_count: int) -> np.ndarray:
    """丢掉稀疏散点：按 vox 大小的格子统计，只留「格子里至少 min_count 个点」的位置。

    COLMAP 稀疏点云里有一批飞点/噪点，单独拿来当遮挡板会在人身上打出一个个洞；
    稠密表面（地板、钢琴、植物）的格子里点更多，过滤后遮挡就成片了。
    """
    if min_count <= 1 or vox <= 0:
        return np.ones(len(pts), dtype=bool)
    k = np.floor(np.asarray(pts, dtype=np.float64) / float(vox)).astype(np.int64)
    keys = (k[:, 0] * 73856093) ^ (k[:, 1] * 19349663) ^ (k[:, 2] * 83492791)
    _u, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    return cnt[inv] >= int(min_count)


def pack(composite: Path, out_dir: Path, point_m: float = 0.018, max_points: int = 600000,
         max_dist_m: float = 12.0, min_voxel: int = 2, voxel_m: float = 0.05) -> dict:
    comp = json.loads(composite.read_text(encoding="utf-8"))
    pts_rel = comp["scene"].get("points")
    if not pts_rel:
        raise SystemExit("composite.json 里没有 scene.points（点云路径）")
    ply = Path(pts_rel)
    if not ply.is_absolute():
        ply = ROOT / ply
    mpu = float(comp["scale"]["meters_per_unit"])          # 1 单位 = mpu 米
    pts, rgb = _scene_meta().read_ply(ply)
    pts = np.asarray(pts, dtype=np.float64)
    if rgb is None:
        rgb = np.full((len(pts), 3), 170, dtype=np.uint8)
    rgb = np.asarray(rgb, dtype=np.uint8)
    if max_dist_m > 0:
        cam_c = np.asarray((comp.get("camera") or {}).get("center_unit") or [0, 0, 0], dtype=np.float64)
        keep = np.linalg.norm(pts - cam_c, axis=1) <= float(max_dist_m) / max(mpu, 1e-9)
        if keep.any():
            pts, rgb = pts[keep], rgb[keep]
    if min_voxel > 1 and len(pts):
        keep = voxel_keep(pts, float(voxel_m) / max(mpu, 1e-9), int(min_voxel))
        if keep.any():
            pts, rgb = pts[keep], rgb[keep]
    if len(pts) > max_points:
        idx = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        idx.sort()
        pts, rgb = pts[idx], rgb[idx]
    n = len(pts)
    if not n:
        raise SystemExit("点云是空的：%s" % ply)

    rad_unit = float(point_m) / max(mpu, 1e-9)
    buf = np.zeros((n, STRIDE), dtype=np.uint8)
    xyzb = np.ascontiguousarray(pts.astype("<f4")).view(np.uint8).reshape(n, 12)
    buf[:, 0:12] = xyzb
    sc = np.ascontiguousarray(np.full((n, 3), rad_unit, dtype="<f4"))
    buf[:, 12:24] = sc.view(np.uint8).reshape(n, 12)
    buf[:, 24] = 127                                       # quat w=1，其余 0
    buf[:, 28:31] = rgb
    buf[:, 31] = 235                                       # opacity ≈ 0.92

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splat.bin").write_bytes(buf.tobytes())

    lo = pts.min(0)
    hi = pts.max(0)
    center = (lo + hi) * 0.5
    radius = float(np.linalg.norm(pts - center, axis=1).max())
    up = (comp.get("ground") or {}).get("normal") or [0.0, 1.0, 0.0]
    meta = {
        "count": int(n),
        "bytes": int(buf.nbytes),
        "fmt": 3,
        "source": "scene-points",
        "point_m": float(point_m),
        "radius_unit": rad_unit,
        "meters_per_unit": mpu,
        "center": [float(v) for v in center],
        "radius": radius,
        "up": [float(v) for v in up],
        "bounds": {"min": [float(v) for v in lo], "max": [float(v) for v in hi]},
        "composite": str(composite),
        "points": str(ply),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="静态对位场景点云 → 高斯二进制（32 字节/点）")
    ap.add_argument("--composite", required=True, help="results/align-*/composite.json")
    ap.add_argument("--out", required=True, help="输出目录（写 splat.bin + meta.json）")
    ap.add_argument("--point-m", type=float, default=0.018, help="每个点的世界半径（米），默认 0.018")
    ap.add_argument("--max-points", type=int, default=600000, help="超过就随机降采样，默认 60 万")
    ap.add_argument("--max-dist-m", type=float, default=12.0, help="只保留机位 12 m 内的点（0=不过滤）")
    ap.add_argument("--min-voxel", type=int, default=2, help="格子内至少几个点才留下（1=不过滤，默认 2）")
    ap.add_argument("--voxel-m", type=float, default=0.05, help="统计格子边长（米），默认 0.05")
    args = ap.parse_args()

    meta = pack(Path(args.composite), Path(args.out), args.point_m, args.max_points, args.max_dist_m,
                args.min_voxel, args.voxel_m)
    print("[pack] %d 点 · %.2f MB · 半径 %.1f mm · %.4f m/单位"
          % (meta["count"], meta["bytes"] / 1e6, meta["point_m"] * 1000.0, meta["meters_per_unit"]))
    print("[pack] out: %s" % (Path(args.out) / "splat.bin"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
