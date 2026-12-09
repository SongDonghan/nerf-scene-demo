#!/usr/bin/env python
"""Compose a person into a scanned scene: composite.json + one aligned still.

Stage-1 deliverable of the ROADMAP: *the first image in which the person visibly
stands on the floor*. Hard alignment, no learned model:

    scene.json   floor plane + metres-per-unit + cameras
    person.json  height, foot contact, facing
    this script  camera choice, placement, yaw -> composite.json + PNG

Rendering is a z-buffered point splat in numpy/PIL: the dataset photo is the
background, the scene's sparse points supply occlusion, the person is splatted
from sampled mesh surface points with a Lambert shade. No renderer, no GPU.

    python scripts/studio-align.py \
        --scene .tmp/scene-360_room.json \
        --person .tmp/person1.json \
        --out results/align-360_room
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# scene-meta.py has a dash in its name: load it as a module to reuse read_ply
_spec = importlib.util.spec_from_file_location(
    "scene_meta", Path(__file__).resolve().with_name("scene-meta.py"))
_scene_meta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_scene_meta)
read_ply = _scene_meta.read_ply

SKIN = np.array([233.0, 198.0, 177.0], dtype=np.float32)


def load_scene_points(scene, data_dir):
    src = scene["source"].get("points")
    ply = Path(src) if src else data_dir / "sparse_pc.ply"
    if not ply.exists():
        return np.zeros((0, 3)), None, None
    pts, rgb = read_ply(ply)
    keep = np.isfinite(pts).all(1)
    pts = pts[keep]
    rgb = rgb[keep].astype(np.float32) if rgb is not None else None
    return pts, rgb, ply


def project(points, c2w, K, size):
    """World points -> pixel uv + depth, OpenGL-style camera (looks down -Z)."""
    R = c2w[:3, :3]
    cam = (points - c2w[:3, 3]) @ R
    depth = -cam[:, 2]
    ok = depth > 1e-6
    d = np.where(ok, depth, 1e-6)
    u = K[0, 0] * cam[:, 0] / d + K[0, 2]
    v = -K[1, 1] * cam[:, 1] / d + K[1, 2]
    if size is not None:
        w, h = size
        ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, d, ok


def splat(color_buf, depth_buf, u, v, depth, colors, radius=1):
    h, w = depth_buf.shape[:2]
    ui = np.round(u).astype(np.int64)
    vi = np.round(v).astype(np.int64)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x = ui + dx
            y = vi + dy
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            x, y = x[ok], y[ok]
            d = depth[ok]
            better = d < depth_buf[y, x]
            x, y, d = x[better], y[better], d[better]
            if len(x):
                depth_buf[y, x] = d
                if color_buf is not None:
                    color_buf[y, x] = colors[ok][better]


def min_pool(depth, radius=1):
    out = depth.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx or dy:
                out = np.minimum(out, np.roll(np.roll(depth, dy, 0), dx, 1))
    return out


def density(depth, radius=2):
    """How many pixels in the window hold a scene point."""
    acc = np.zeros(depth.shape, dtype=np.float32)
    solid = np.isfinite(depth).astype(np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            acc += np.roll(np.roll(solid, dy, 0), dx, 1)
    return acc


def scene_depth_buffer(pts, c2w, K, size):
    depth = np.full((size[1], size[0]), np.inf, dtype=np.float32)
    if len(pts) == 0:
        return depth
    u, v, d, ok = project(pts, c2w, K, size)
    splat(None, depth, u[ok], v[ok], d[ok], None, radius=0)
    return depth


def load_person_geometry(person, samples, seed):
    """Sample the bind-pose surface: local points, normals, texture colours.

    GLB parts (body, head) carry separate textures/UVs, so each geometry is
    sampled in its own space then transformed into the file frame; merging them
    first would scramble the UV atlas.
    """
    import trimesh
    from trimesh.transformations import transform_points

    scene = trimesh.load(person["source"]["glb"], process=False, force="scene")
    names = list(scene.geometry.keys())
    weights = np.array([max(len(scene.geometry[n].faces), 1) for n in names], dtype=np.float64)
    weights /= weights.sum()
    counts = np.maximum((weights * samples).astype(int), 1)
    counts[-1] = max(samples - counts[:-1].sum(), 1)

    P, N, C = [], [], []
    for name, cnt in zip(names, counts):
        mesh = scene.geometry[name]
        if mesh.faces is None or len(mesh.faces) == 0:
            continue
        try:
            T, _ = scene.graph.get(name)
        except Exception:
            T = np.eye(4)
        pts, fidx = trimesh.sample.sample_surface(mesh, int(cnt), seed=seed)
        fidx = np.asarray(fidx)
        nrm = np.asarray(mesh.face_normals, dtype=np.float64)[fidx]
        pts = np.asarray(pts, dtype=np.float64)
        uv = getattr(mesh.visual, "uv", None)
        img = getattr(getattr(mesh.visual, "material", None), "image", None)
        if uv is not None and img is not None:
            tri = np.asarray(mesh.faces)[fidx]
            fuv = np.asarray(uv, dtype=np.float64)[tri].mean(1)
            tex = np.asarray(img.convert("RGB"), dtype=np.float32)
            th, tw = tex.shape[:2]
            px = np.clip((fuv[:, 0] % 1.0) * (tw - 1), 0, tw - 1).astype(int)
            py = np.clip((1.0 - (fuv[:, 1] % 1.0)) * (th - 1), 0, th - 1).astype(int)
            cols = tex[py, px]
        else:
            cols = np.broadcast_to(SKIN, (len(pts), 3)).astype(np.float32).copy()
        pts = transform_points(pts, T)
        nrm = nrm @ T[:3, :3].T
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        P.append(pts); N.append(nrm); C.append(cols)

    pts_all = np.concatenate(P, 0)
    nrm_all = np.concatenate(N, 0)
    col_all = np.concatenate(C, 0)
    pts_all[:, 1] -= float(person["ground"]["y"])
    return pts_all, nrm_all, col_all

def rotation(up, forward):
    up = up / np.linalg.norm(up)
    fwd = forward - float(forward @ up) * up
    n = float(np.linalg.norm(fwd))
    if n < 1e-9:
        fwd = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        fwd = fwd - float(fwd @ up) * up
        n = float(np.linalg.norm(fwd))
    fwd = fwd / n
    left = np.cross(up, fwd)
    return np.stack([left, up, fwd], axis=1)


def place(c2w, K, size, height_m, up, plane_d, scale, fill, yaw_deg, dist_override, axes):
    """Where the person stands and how they are turned."""
    cam = c2w[:3, 3]
    fwd = -c2w[:3, 2]
    gdir = fwd - float(fwd @ up) * up
    g = float(np.linalg.norm(gdir))
    if g < 1e-6:
        return None
    gdir /= g
    if dist_override > 0:
        dist_m = dist_override
    else:
        dist_m = K[0, 0] * height_m / max(fill * size[1], 1.0)
    target = cam + gdir * (dist_m / scale)
    target = target - (float(target @ up) + plane_d) * up
    if yaw_deg is None:
        face = cam - target
    else:
        y = np.radians(yaw_deg)
        e1 = np.array(axes["right"], dtype=np.float64)
        e2 = np.array(axes["forward"], dtype=np.float64)
        face = np.cos(y) * e2 + np.sin(y) * e1
    face = face - float(face @ up) * up
    face /= max(float(np.linalg.norm(face)), 1e-9)
    R = rotation(up, face)
    return dict(target=target, R=R, face=face, dist_m=dist_m)


def shade_normals(nrm_local, R, up):
    """Lambert with a key light above and slightly behind the subject."""
    nw = nrm_local @ R.T
    light = -0.35 * R[:, 2] + 0.95 * up
    light /= np.linalg.norm(light)
    lam = np.clip(nw @ light, 0.0, 1.0)
    return np.clip(0.66 + 0.40 * lam, 0.55, 1.10)


def contact_shadow(color_buf, sdepth, c2w, K, size, target, R, scale,
                   rx=0.30, rz=0.46, strength=0.55, n=6000):
    """Soft elliptical AO patch on the floor under the feet: sells the contact."""
    rng = np.random.default_rng(7)
    th = rng.uniform(0.0, 2.0 * np.pi, n)
    rr = np.sqrt(rng.uniform(0.0, 1.0, n))
    lx, lz = np.cos(th) * rr * rx, np.sin(th) * rr * rz
    world = target + (np.stack([lx, np.zeros(n), lz], 1) @ R.T) / scale
    u, v, d, ok = project(world, c2w, K, size)
    ui = np.clip(np.round(u).astype(np.int64), 0, size[0] - 1)
    vi = np.clip(np.round(v).astype(np.int64), 0, size[1] - 1)
    on_floor = np.isfinite(sdepth[vi, ui]) & (np.abs(sdepth[vi, ui] - d) < 0.15 / scale)
    alpha = np.clip(strength * (1.0 - rr) ** 1.3, 0.0, 1.0)
    keep = ok & on_floor
    a = alpha[keep][:, None]
    color_buf[vi[keep], ui[keep]] *= (1.0 - a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--person", required=True)
    ap.add_argument("--out", default="results/align")
    ap.add_argument("--frame", type=int, default=-1, help="camera index (-1 = search)")
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--fill", type=float, default=0.55)
    ap.add_argument("--distance", type=float, default=0.0, help="standing distance in metres")
    ap.add_argument("--yaw", type=float, default=None, help="facing yaw in degrees")
    ap.add_argument("--samples", type=int, default=260000)
    ap.add_argument("--search-stride", type=int, default=4)
    ap.add_argument("--show-points", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    scene = json.loads(Path(args.scene).read_text(encoding="utf-8"))
    person = json.loads(Path(args.person).read_text(encoding="utf-8"))
    data_dir = Path(scene["dataset"])
    tf = json.loads((data_dir / "transforms.json").read_text(encoding="utf-8"))
    frames = tf["frames"]

    up = np.array(scene["plane"]["normal"], dtype=np.float64)
    up /= np.linalg.norm(up)
    plane_d = float(scene["plane"]["offset_unit"])
    scale = float(scene["scale"]["meters_per_unit"])
    axes = scene["bounds"]["plane_axes"]
    H = float(person["height_m"])

    scene_pts, scene_rgb, ply = load_scene_points(scene, data_dir)
    pts_local, nrm_local, col_local = load_person_geometry(person, args.samples, args.seed)
    pts_small, _, _ = load_person_geometry(person, 30000, args.seed)

    probe_w = 336
    s_probe = probe_w / tf["w"]
    probe_size = (probe_w, max(1, int(round(tf["h"] * s_probe))))
    K0 = np.array([[tf["fl_x"], 0.0, tf["cx"]],
                   [0.0, tf["fl_y"], tf["cy"]],
                   [0.0, 0.0, 1.0]], dtype=np.float64)
    Kp = K0 * s_probe

    cands = []
    if args.frame >= 0:
        ds = [args.distance] if args.distance > 0 else [0.0, 2.5, 3.2, 4.2, 5.4]
        cands = [(args.frame, d) for d in ds]
    else:
        step = max(1, args.search_stride)
        for i in range(0, len(frames), step):
            c2w_i = np.asarray(frames[i]["transform_matrix"], dtype=np.float64)
            if float(-c2w_i[:3, 2] @ up) > -0.12:
                continue  # camera not looking down at the floor
            ds = [0.0, 2.6, 3.4, 4.4, 5.6] if args.distance <= 0 else [args.distance]
            for d in ds:
                cands.append((i, d))

    best = None
    cache = {}
    for i, dist in cands:
        c2w_i = np.asarray(frames[i]["transform_matrix"], dtype=np.float64)
        if i not in cache:
            cache[i] = scene_depth_buffer(scene_pts, c2w_i, Kp, probe_size)
        sdepth = cache[i]
        p = place(c2w_i, Kp, probe_size, H, up, plane_d, scale, args.fill,
                  args.yaw, dist, axes)
        if p is None:
            continue
        world = p["target"] + (pts_small @ p["R"].T) / scale
        u, v, d, ok = project(world, c2w_i, Kp, None)  # raw: measure real framing
        if ok.sum() < 0.25 * len(world):
            continue
        inb = (u >= 0) & (u < probe_size[0]) & (v >= 0) & (v < probe_size[1])
        out_frac = 1.0 - float(inb[ok].mean())
        occ = min_pool(sdepth, 1)
        den = density(sdepth, 2)
        ui = np.clip(np.round(u[ok]).astype(np.int64), 0, probe_size[0] - 1)
        vi = np.clip(np.round(v[ok]).astype(np.int64), 0, probe_size[1] - 1)
        tol = 0.10 / scale
        hidden = (occ[vi, ui] < d[ok] - tol) & (den[vi, ui] >= 4)
        occ_frac = float(hidden.mean())
        fu, fv, fd, fok = project(p["target"][None], c2w_i, Kp, probe_size)
        fy = float(fv[0]) / probe_size[1] if fok[0] else 1.5
        score = (2.0 * occ_frac + 1.2 * abs(fy - 0.88)
                 + 5.0 * max(0.0, occ_frac - 0.10) + 2.0 * out_frac)
        if best is None or score < best[0]:
            best = (score, i, dist, occ_frac)
    if best is None:
        raise SystemExit("[err] no usable camera: nothing looks down at the floor")
    _, idx, dist_sel, occ_frac_probe = best

    c2w = np.asarray(frames[idx]["transform_matrix"], dtype=np.float64)
    img_path = data_dir / frames[idx]["file_path"]
    if not img_path.exists():
        alt = sorted((data_dir / "images").glob("*"))
        if not alt:
            raise SystemExit(f"[err] no images under {data_dir / 'images'}")
        img_path = alt[0]
    img = Image.open(img_path).convert("RGB")
    s = args.width / img.width
    out_w, out_h = int(round(img.width * s)), int(round(img.height * s))
    img = img.resize((out_w, out_h), Image.LANCZOS)
    Ks = K0 * s
    size = (out_w, out_h)

    p = place(c2w, Ks, size, H, up, plane_d, scale, args.fill, args.yaw, dist_sel, axes)
    target, R, face, dist_m = p["target"], p["R"], p["face"], p["dist_m"]
    world = target + (pts_local @ R.T) / scale

    color_buf = np.asarray(img).astype(np.float32)
    depth_buf = np.full((out_h, out_w), np.inf, dtype=np.float32)
    sdepth = scene_depth_buffer(scene_pts, c2w, Ks, size)
    if args.show_points and len(scene_pts):
        su, sv, sd, sok = project(scene_pts, c2w, Ks, size)
        cols = scene_rgb[sok] if scene_rgb is not None else np.full((int(sok.sum()), 3), 170.0)
        splat(color_buf, depth_buf, su[sok], sv[sok], sd[sok], cols, radius=0)

    contact_shadow(color_buf, sdepth, c2w, Ks, size, target, R, scale)

    u, v, d, ok = project(world, c2w, Ks, size)
    occ = min_pool(sdepth, 1)
    den = density(sdepth, 2)
    ui = np.clip(np.round(u).astype(np.int64), 0, out_w - 1)
    vi = np.clip(np.round(v).astype(np.int64), 0, out_h - 1)
    tol = 0.08 / scale
    hidden = (occ[vi, ui] < d - tol) & (den[vi, ui] >= 6)
    visible = ok & ~hidden
    shade = shade_normals(nrm_local, R, up)
    cols = np.clip(col_local * shade[:, None], 0.0, 255.0)
    splat(color_buf, depth_buf, u[visible], v[visible], d[visible],
          cols[visible], radius=1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "align.png"
    Image.fromarray(np.clip(color_buf, 0, 255).astype(np.uint8)).save(png)

    composite = {
        "version": 1,
        "scene": {"dataset": scene["dataset"],
                  "scene_json": str(Path(args.scene).as_posix()),
                  "points": str(ply.as_posix()) if ply else None,
                  "point_count": int(len(scene_pts))},
        "person": {"glb": person["source"]["glb"],
                   "person_json": str(Path(args.person).as_posix()),
                   "height_m": H, "pose": "bind"},
        "scale": {"meters_per_unit": scale, "units_per_meter": 1.0 / scale,
                  "source": scene["scale"]["source"],
                  "confidence": scene["scale"].get("confidence")},
        "ground": {"normal": [float(x) for x in up], "offset_unit": plane_d,
                   "up": scene["cameras"]["up"], "rms_m": scene["plane"]["rms_m"],
                   "person_foot_unit": [float(x) for x in target],
                   "person_foot_m": [float(x) for x in target * scale]},
        "camera": {"frame_index": idx, "image": str(img_path.as_posix()),
                   "width": tf["w"], "height": tf["h"],
                   "fl_x": tf["fl_x"], "fl_y": tf["fl_y"],
                   "cx": tf["cx"], "cy": tf["cy"],
                   "c2w": [[float(x) for x in row] for row in c2w],
                   "center_unit": [float(x) for x in c2w[:3, 3]],
                   "height_m": float((c2w[:3, 3] @ up + plane_d) * scale),
                   "distance_to_person_m": float(dist_m),
                   "render_size": [out_w, out_h],
                   "search": {"occlusion_fraction_probe": occ_frac_probe,
                              "candidates": len(cands)}},
        "placement": {"origin_unit": [float(x) for x in target],
                      "rotation": [[float(x) for x in row] for row in R],
                      "facing": [float(x) for x in face],
                      "yaw_deg": float(np.degrees(np.arctan2(face[0], face[2]))),
                      "distance_m": float(dist_m), "fill_target": args.fill},
        "lighting": {"key": {"direction": [float(x) for x in (0.95 * up - 0.35 * R[:, 2])],
                             "color": [1.0, 0.97, 0.92], "intensity": 1.0},
                     "sky": {"color": [0.55, 0.62, 0.80], "intensity": 0.35},
                     "note": "placeholder key/sky, replaced by studio-render relighting"},
        "timeline": {"fps": 30.0,
                     "duration_s": float(person["clips"][0]["duration_s"]) if person.get("clips") else 0.0,
                     "t0_s": 0.0,
                     "clip": person["clips"][0]["name"] if person.get("clips") else None,
                     "actions": [c["name"] for c in person.get("clips", [])]},
        "render": {"image": str(png.as_posix()), "samples": args.samples,
                   "visible_points": int(visible.sum()),
                   "occluded_points": int(hidden.sum())},
    }
    (out_dir / "composite.json").write_text(
        json.dumps(composite, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[align] camera #{idx} {frames[idx]['file_path']} "
          f"(h {composite['camera']['height_m']:.2f} m, probe occ {occ_frac_probe:.2f})")
    print(f"[align] person {H:.3f} m at {dist_m:.2f} m, yaw "
          f"{composite['placement']['yaw_deg']:.1f} deg, "
          f"foot {np.round(target * scale, 2).tolist()} m")
    print(f"[align] splat {int(visible.sum())} visible / {int(hidden.sum())} hidden "
          f"-> {png.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
