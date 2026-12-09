#!/usr/bin/env python
"""Turn a nerfstudio dataset into a metric *scene* description (scene.json).

Why this exists: COLMAP / nerfstudio reconstructions are only defined up to an
arbitrary similarity transform. Rendering a person into such a scene needs a
metric scale and a ground plane, otherwise the person floats or sinks.

The trick used here is the one every phone-scan pipeline uses:

    the phone was held by a human -> the cameras are ~--camera-height above the
    floor -> median(camera distance to floor plane) gives meters-per-unit.

So:
    1. read sparse_pc.ply (ASCII or binary)
    2. RANSAC the dominant planes, score them by "cameras above, at a consistent
       height" (a floor, not a wall or a ceiling)
    3. refine the winner by least squares on its inliers
    4. emit scene.json with the metric scale, the plane, the camera heights and
       the metric bounding box

    python scripts/scene-meta.py --data data/ns/360_kitchen --out results/scene-360_kitchen.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

TYPES = {
    "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
    "short": "i2", "ushort": "u2", "int16": "i2", "uint16": "u2",
    "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


def read_ply(path):
    """Return (points Nx3 float64, colors Nx3 uint8 or None) from a PLY file."""
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header")
    if end < 0:
        raise ValueError(f"{path}: no end_header, not a PLY file")
    head = raw[:end].decode("ascii", "replace").splitlines()
    body = raw[end + len(b"end_header"):].lstrip(b"\r\n")

    fmt, count, props = "ascii", 0, []
    for line in head:
        tok = line.split()
        if not tok:
            continue
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "element" and len(tok) >= 3 and tok[1] == "vertex":
            count = int(tok[2])
        elif tok[0] == "property" and len(tok) >= 3:
            props.append((tok[1], tok[2]))

    idx = {name: i for i, (_, name) in enumerate(props)}
    for axis in ("x", "y", "z"):
        if axis not in idx:
            raise ValueError(f"{path}: PLY has no {axis} property")

    if fmt == "ascii":
        lines = [ln for ln in body.decode("ascii", "replace").splitlines() if ln.strip()][:count]
        vals = np.array([[float(v) for v in ln.split()] for ln in lines], dtype=np.float64)
        pts = vals[:, [idx["x"], idx["y"], idx["z"]]]
        rgb = None
        if all(k in idx for k in ("red", "green", "blue")):
            rgb = vals[:, [idx["red"], idx["green"], idx["blue"]]].astype(np.uint8)
        return pts, rgb

    if fmt not in ("binary_little_endian", "binary_big_endian"):
        raise ValueError(f"{path}: unsupported PLY format {fmt!r}")
    order = "<" if fmt == "binary_little_endian" else ">"
    dtype = np.dtype([(name, order + TYPES[typ]) for typ, name in props])
    stride = dtype.itemsize
    arr = np.frombuffer(body[: count * stride], dtype=dtype, count=count)
    pts = np.stack([arr["x"], arr["y"], arr["z"]], -1).astype(np.float64)
    rgb = None
    if all(k in dtype.names for k in ("red", "green", "blue")):
        rgb = np.stack([arr["red"], arr["green"], arr["blue"]], -1).astype(np.uint8)
    return pts, rgb


def depth_points(tf, data, frames_wanted, pixel_stride=6, max_depth=12.0):
    """Back-project depth frames into one world point cloud (metric, if depth is)."""
    frames = tf["frames"]
    step = max(1, len(frames) // max(1, frames_wanted))
    chunks = []
    for f in frames[::step][:frames_wanted]:
        depth_path = data / "depth" / (Path(f["file_path"]).stem + ".npy")
        if not depth_path.exists():
            continue
        depth = np.load(depth_path)
        h, w = depth.shape[:2]
        ys, xs = np.mgrid[0:h:pixel_stride, 0:w:pixel_stride]
        z = depth[ys, xs]
        keep = np.isfinite(z) & (z > 0) & (z < max_depth)
        if not keep.any():
            continue
        z = z[keep]
        x = (xs[keep] - tf["cx"]) / tf["fl_x"] * z
        y = (ys[keep] - tf["cy"]) / tf["fl_y"] * z
        # nerfstudio / OpenCV cameras look down -Z, and the depth pass stores
        # +Z distance along the optical axis
        cam_pts = np.stack([x, y, -z, np.ones_like(z)], -1)
        c2w = np.asarray(f["transform_matrix"], dtype=np.float64)
        chunks.append((cam_pts @ c2w.T)[:, :3])
    if not chunks:
        raise SystemExit("[err] no depth frames could be read")
    return np.concatenate(chunks, 0)


def subsample(pts, max_points, seed=0):
    if max_points <= 0 or len(pts) <= max_points:
        return pts
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(pts), size=max_points, replace=False)
    keep.sort()
    return pts[keep]


def plane_fit_lsq(points):
    c = points.mean(0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    n = vt[-1]
    return n, float(-n @ c)


def plane_candidates(points, iters=1500, thr_frac=0.006, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = np.percentile(points, 2, axis=0), np.percentile(points, 98, axis=0)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    thr = thr_frac * diag
    found = []
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = float(np.linalg.norm(n))
        if norm < 1e-12:
            continue
        n = n / norm
        d = float(-n @ a)
        inl = int(np.count_nonzero(np.abs(points @ n + d) < thr))
        if inl < 64:
            continue
        found.append((inl, n, d))
    found.sort(key=lambda t: -t[0])
    kept = []
    for inl, n, d in found:
        if any(abs(float(n @ m)) > 0.98 for _, m, _ in kept):
            continue
        kept.append((inl, n, d))
        if len(kept) >= 12:
            break
    return kept, thr


def score_plane(n, d, points, cams, thr):
    """A floor scores high: cameras above it, at a consistent height."""
    h_cam = cams @ n + d
    if float(np.sum(h_cam)) < 0:
        n, d, h_cam = -n, -d, -h_cam
    med = float(np.median(h_cam))
    if med <= 0:
        return None
    above = float(np.mean(h_cam > 0))
    spread = float(np.median(np.abs(h_cam - med)) / max(med, 1e-9))
    inl_frac = float(np.mean(np.abs(points @ n + d) < thr))
    return {
        "score": above * inl_frac / (1.0 + 4.0 * spread),
        "normal": n, "d": d, "above": above, "med": med,
        "spread": spread, "inlier_frac": inl_frac,
    }


def axis_name(vec):
    best = max(range(3), key=lambda i: abs(float(vec[i])))
    if abs(float(vec[best])) < 0.9:
        return "oblique"
    return ("+" if vec[best] > 0 else "-") + "xyz"[best]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset dir with transforms.json")
    ap.add_argument("--out", default="", help="scene.json (default <data>/scene.json)")
    ap.add_argument("--points", default="", help="override point cloud path")
    ap.add_argument("--camera-height", type=float, default=1.5,
                    help="assumed metric camera height above the floor (m)")
    ap.add_argument("--scale", type=float, default=0.0,
                    help="meters per dataset unit; overrides the camera-height estimate")
    ap.add_argument("--max-points", type=int, default=120000)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--thr-frac", type=float, default=0.006)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--from-depth", type=int, default=0,
                    help="if the PLY is missing, rebuild points from this many depth frames")
    args = ap.parse_args()

    data = Path(args.data)
    tf_path = data / "transforms.json"
    if not tf_path.exists():
        print(f"[err] no transforms.json under {data}", file=sys.stderr)
        return 2
    tf = json.loads(tf_path.read_text(encoding="utf-8"))
    frames = tf.get("frames", [])
    if not frames:
        print(f"[err] {tf_path} has no frames", file=sys.stderr)
        return 2
    c2w = np.array([np.asarray(f["transform_matrix"], dtype=np.float64) for f in frames])
    cams = c2w[:, :3, 3]

    ply = Path(args.points) if args.points else data / tf.get("ply_file_path", "sparse_pc.ply")
    if not ply.exists() and args.from_depth > 0:
        pts = depth_points(tf, data, args.from_depth)
        print(f"[scene] rebuilt {len(pts)} points from {args.from_depth} depth frames")
    else:
        if not ply.exists():
            print(f"[err] no point cloud at {ply} (try --from-depth)", file=sys.stderr)
            return 2
        pts, _rgb = read_ply(ply)
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 128:
        print(f"[err] only {len(pts)} usable points in {ply}", file=sys.stderr)
        return 2

    # COLMAP leaves far-away outliers that dominate the bbox and make any
    # absolute RANSAC threshold meaningless -> keep the capture volume only
    center = cams.mean(0)
    cam_diag = float(np.linalg.norm(cams.max(0) - cams.min(0)))
    near = pts[np.linalg.norm(pts - center, axis=1) < max(4.0 * cam_diag, 1e-6)]
    if len(near) >= 256:
        pts = near

    work = subsample(pts, args.max_points, args.seed)
    cands, thr = plane_candidates(work, args.iters, args.thr_frac, args.seed)
    if not cands:
        print("[err] no plane candidates found", file=sys.stderr)
        return 3
    # prior: a floor is roughly perpendicular to where the cameras were looking.
    # camera column 1 is the camera's local +Y, i.e. its up direction in world
    up_prior = c2w[:, :3, 1].mean(0)
    up_prior /= max(float(np.linalg.norm(up_prior)), 1e-9)

    scored = []
    for inl, n, d in cands:
        s = score_plane(n, d, work, cams, thr)
        if s is None:
            continue
        align = abs(float(s["normal"] @ up_prior))
        if align < 0.8:  # a wall, a ceiling or a slanted tabletop, not the floor
            continue
        s["up_alignment"] = align
        s["ransac_inliers"] = inl
        scored.append(s)
    if not scored:
        print("[err] every candidate plane was rejected (no camera above it)", file=sys.stderr)
        return 3
    scored.sort(key=lambda s: -s["score"])
    pick = scored[0]

    n, d = pick["normal"], pick["d"]
    inl_mask = np.abs(work @ n + d) < thr
    if int(inl_mask.sum()) >= 32:
        n2, d2 = plane_fit_lsq(work[inl_mask])
        if float(n2 @ n) < 0:
            n2, d2 = -n2, -d2
        n, d = n2, d2

    h_cam = cams @ n + d
    if float(np.sum(h_cam)) < 0:
        n, d, h_cam = -n, -d, -h_cam
    med_h = float(np.median(h_cam))
    if med_h <= 1e-9:
        print("[err] median camera height is zero, cannot infer scale", file=sys.stderr)
        return 3
    scale = args.camera_height / med_h  # metres per dataset unit
    scale_source = "camera_height"
    if args.scale > 0:
        scale = float(args.scale)
        scale_source = "explicit"

    proj = work - np.outer(work @ n + d, n)
    lo_u, hi_u = np.percentile(proj, 1, axis=0), np.percentile(proj, 99, axis=0)
    extent_u = hi_u - lo_u
    rms = float(np.sqrt(np.mean((work[inl_mask] @ n + d) ** 2))) if inl_mask.any() else 0.0

    u = np.array([1.0, 0.0, 0.0])
    if abs(float(u @ n)) > 0.9:
        u = np.array([0.0, 0.0, 1.0])
    e1 = u - float(u @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    cam_diag_u = float(np.linalg.norm(cams.max(0) - cams.min(0))) or 1e-9
    point_to_cam = float(np.linalg.norm(extent_u) / cam_diag_u)
    spread = pick["spread"]
    warnings = []
    if spread > 0.18:
        warnings.append("camera heights are inconsistent: the plane may be a table/wall")
    if rms * scale > 0.15:
        warnings.append("floor is rough: rms above 15 cm after scaling")
    if point_to_cam > 2.5:
        warnings.append("point cloud is much larger than the camera orbit: "
                        "the PLY may be in different units than the poses")
    if float(np.mean(h_cam > 0)) < 0.9:
        warnings.append("some cameras are below the fitted floor")
    if args.scale <= 0:
        confidence = "high" if not warnings else ("medium" if len(warnings) == 1 else "low")
    else:
        confidence = "explicit"

    out = {
        "version": 1,
        "dataset": str(data.as_posix()),
        "source": {
            "transforms": str(tf_path.as_posix()),
            "points": str(ply.as_posix()),
            "point_count": int(len(pts)),
            "point_count_used": int(len(work)),
            "seed": args.seed,
        },
        "intrinsics": {
            "width": tf.get("w"), "height": tf.get("h"),
            "fl_x": tf.get("fl_x"), "fl_y": tf.get("fl_y"),
            "cx": tf.get("cx"), "cy": tf.get("cy"),
            "camera_model": tf.get("camera_model"),
        },
        "cameras": {
            "count": int(len(cams)),
            "centers_unit": [[float(v) for v in c] for c in cams],
            "bbox_unit": [[float(a) for a in cams.min(0)], [float(a) for a in cams.max(0)]],
            "height_unit": {"min": float(h_cam.min()), "median": med_h,
                            "max": float(h_cam.max())},
            "height_m": {"min": float(h_cam.min() * scale), "median": args.camera_height,
                         "max": float(h_cam.max() * scale)},
            "above_plane_fraction": float(np.mean(h_cam > 0)),
            "up": [float(v) for v in n],
            "right": [float(v) for v in e1],
            "forward": [float(v) for v in e2],
            "up_axis": axis_name(n),
        },
        "plane": {
            "normal": [float(v) for v in n],
            "offset_unit": float(d),
            "offset_m": float(d * scale),
            "inliers": int(inl_mask.sum()),
            "rms_unit": rms,
            "rms_m": float(rms * scale),
            "ransac_threshold_unit": float(thr),
            "ransac_candidates": len(cands),
        },
        "scale": {
            "meters_per_unit": float(scale),
            "source": scale_source,
            "confidence": confidence,
            "point_to_camera_orbit_ratio": point_to_cam,
            "warnings": warnings,
            "assumed_camera_height_m": float(args.camera_height),
            "median_camera_height_unit": med_h,
            "note": "metric scale from the median distance between camera centres "
                    "and the fitted floor plane",
        },
        "bounds": {
            "extent_unit": [float(v) for v in extent_u],
            "extent_m": [float(v) for v in extent_u * scale],
            "corner_unit": [float(v) for v in lo_u],
            "corner_m": [float(v) for v in lo_u * scale],
            "plane_axes": {"right": [float(v) for v in e1],
                           "forward": [float(v) for v in e2]},
        },
        "diagnostics": {
            "camera_height_spread": pick["spread"],
            "up_alignment": float(pick.get("up_alignment", 0.0)),
            "camera_up_prior": [float(v) for v in up_prior],
            "camera_above_fraction_score": pick["above"],
            "inlier_fraction": pick["inlier_frac"],
            "score": pick["score"],
            "runners_up": [
                {"score": s["score"], "normal": [float(v) for v in s["normal"]],
                 "median_height_unit": s["med"], "above": s["above"],
                 "spread": s["spread"]}
                for s in scored[1:4]
            ],
        },
    }

    out_path = Path(args.out) if args.out else data / "scene.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[scene] {data.name}: {len(work)} pts, floor normal {np.round(n, 3).tolist()} "
          f"({out['cameras']['up_axis']})")
    print(f"[scene] camera height {med_h:.3f} u -> scale {scale:.4f} m/u "
          f"(assumed {args.camera_height} m)")
    print(f"[scene] floor rms {rms * scale:.3f} m, cameras above "
          f"{out['cameras']['above_plane_fraction'] * 100:.1f}%")
    print(f"[scene] extent {np.round(extent_u * scale, 2).tolist()} m -> {out_path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
