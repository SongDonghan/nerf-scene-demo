#!/usr/bin/env python
"""Describe a rigged person GLB as *metric* metadata (person.json).

The stage-2 compositor needs to know, without opening Blender:

  * how tall the person is (metres) and where the foot contact plane is
  * which way the person faces (yaw) so it can be turned toward the camera
  * where the skeleton's key joints sit, and which Anny bone name each
    Mixamo bone maps to (scripts/mixamo-retarget.py already depends on that map)

Everything is read straight from the GLB: node hierarchy for joints, mesh
accessor min/max for the metric bounding box, animation samplers for clip
durations. No trimesh, no Blender.

    python scripts/person-meta.py --glb data/anny/person1/walk_fit_tex.glb \
        --out results/person1.json
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

# Mixamo bone (prefix dropped) -> Anny bone. Same table as scripts/mixamo-retarget.py
# minus the finger entries: fingers stay on the base rig by design (see docs).
BONE_MAP = {
    "Hips": "root", "Spine": "spine05", "Spine1": "spine03", "Spine2": "spine01",
    "Neck": "neck01", "Head": "head",
    "LeftShoulder": "shoulder.L", "LeftArm": "upperarm.L", "LeftForeArm": "lowerarm.L",
    "LeftHand": "hand.L",
    "RightShoulder": "shoulder.R", "RightArm": "upperarm.R", "RightForeArm": "lowerarm.R",
    "RightHand": "hand.R",
    "LeftUpLeg": "upperleg.L", "LeftLeg": "lowerleg.L", "LeftFoot": "foot.L",
    "LeftToeBase": "toe1-1.L",
    "RightUpLeg": "upperleg.R", "RightLeg": "lowerleg.R", "RightFoot": "foot.R",
    "RightToeBase": "toe1-1.R",
}

# key joints we care about downstream, in Mixamo naming
KEY_JOINTS = ["Hips", "Spine2", "Neck", "Head",
              "LeftShoulder", "RightShoulder", "LeftArm", "RightArm",
              "LeftHand", "RightHand",
              "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg",
              "LeftFoot", "RightFoot"]

# scene.json / person.json use the same canonical side spelling
JOINT_LOOKUP = {
    "Hips": ["root", "hips"], "Spine2": ["spine01", "spine02"],
    "Neck": ["neck01"], "Head": ["head"],
    "LeftShoulder": ["clavicle.L", "shoulder01.L"], "RightShoulder": ["clavicle.R", "shoulder01.R"],
    "LeftArm": ["upperarm01.L"], "RightArm": ["upperarm01.R"],
    "LeftHand": ["wrist.L", "hand.L"], "RightHand": ["wrist.R", "hand.R"],
    "LeftUpLeg": ["upperleg01.L"], "RightUpLeg": ["upperleg01.R"],
    "LeftLeg": ["lowerleg01.L"], "RightLeg": ["lowerleg01.R"],
    "LeftFoot": ["foot.L"], "RightFoot": ["foot.R"],
}
TOE_NAMES = ["toe1-1.L", "toe2-1.L", "toe3-1.L", "toe4-1.L", "toe5-1.L",
             "toe1-1.R", "toe2-1.R", "toe3-1.R", "toe4-1.R", "toe5-1.R"]


def read_glb(path):
    raw = Path(path).read_bytes()
    if raw[:4] != b"glTF":
        raise SystemExit(f"[err] {path} is not a GLB")
    off, gltf = 12, None
    while off + 8 <= len(raw):
        ln, kind = struct.unpack_from("<II", raw, off)
        body = raw[off + 8: off + 8 + ln]
        if kind == 0x4E4F534A:  # JSON
            gltf = json.loads(body.decode("utf-8"))
        off += 8 + ln
    if gltf is None:
        raise SystemExit(f"[err] {path} has no JSON chunk")
    return raw, gltf


def node_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
    r = node.get("rotation", [0, 0, 0, 1])
    x, y, z, w = r
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = rot * s
    m[:3, 3] = t
    return m


def joint_world(gltf):
    """Return {joint name: world position} for the skin bind pose."""
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    if not skins:
        return {}
    joint_ids = set(skins[0].get("joints", []))
    # parent map over the whole node tree
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i
    world = {}

    def world_matrix(i, cache={}):
        if i in cache:
            return cache[i]
        m = node_matrix(nodes[i])
        m = world_matrix(parent[i], cache) @ m if i in parent else m
        cache[i] = m
        return m

    for i in joint_ids:
        m = world_matrix(i)
        world[nodes[i].get("name", f"joint{i}")] = m[:3, 3]
    return world


def mesh_bounds(gltf):
    """Bounding box of every mesh POSITION accessor (bind pose, node-local min/max)."""
    acc = gltf.get("accessors", [])
    lo = np.array([np.inf] * 3)
    hi = -lo.copy()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            a = prim.get("attributes", {}).get("POSITION")
            if a is None:
                continue
            mn, mx = acc[a].get("min"), acc[a].get("max")
            if mn is None or mx is None:
                continue
            lo = np.minimum(lo, np.asarray(mn, dtype=np.float64))
            hi = np.maximum(hi, np.asarray(mx, dtype=np.float64))
    if not np.isfinite(lo).all():
        raise SystemExit("[err] GLB meshes have no POSITION bounds")
    return lo, hi


def clip_info(gltf):
    acc = gltf.get("accessors", [])
    rows = []
    for anim in gltf.get("animations", []):
        dur = 0.0
        for s in anim.get("samplers", []):
            a = acc[s["input"]]
            if a.get("max"):
                dur = max(dur, float(a["max"][0]))
        rows.append({"name": anim.get("name", "clip"), "duration_s": round(dur, 3),
                     "channels": len(anim.get("channels", []))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--height", type=float, default=0.0,
                    help="override the measured height (m)")
    args = ap.parse_args()

    glb = Path(args.glb)
    raw, g = read_glb(glb)
    lo, hi = mesh_bounds(g)
    joints = joint_world(g)
    clips = clip_info(g)

    size = hi - lo
    height = args.height if args.height > 0 else float(size[1])
    up = np.array([0.0, 1.0, 0.0])
    if int(np.argmax(size)) != 1:
        # a lying-down rest pose: report it instead of silently guessing
        print(f"[warn] tallest axis is not Y (extent {np.round(size, 3).tolist()})",
              file=sys.stderr)

    def jpos(mixamo):
        for cand in JOINT_LOOKUP.get(mixamo, []):
            if cand in joints:
                return joints[cand]
        return None

    key = {}
    missing = []
    for name in KEY_JOINTS:
        p = jpos(name)
        if p is None:
            missing.append(name)
        else:
            key[name] = [round(float(v), 5) for v in p]

    shoulders = None
    if "LeftShoulder" in key and "RightShoulder" in key:
        shoulders = np.array(key["RightShoulder"]) - np.array(key["LeftShoulder"])
    toes = [joints[n] for n in TOE_NAMES if n in joints]
    feet = [p for p in (jpos("LeftFoot"), jpos("RightFoot")) if p is not None]
    forward = None
    if toes and feet:
        forward = np.mean(toes, 0) - np.mean(feet, 0)
        forward[1] = 0.0
        norm = float(np.linalg.norm(forward))
        forward = forward / norm if norm > 1e-9 else None
    facing_source = "toe_minus_ankle"
    if forward is None and shoulders is not None:
        forward = np.cross(shoulders, up)
        n = float(np.linalg.norm(forward))
        forward = forward / n if n > 1e-9 else None
        facing_source = "shoulder_axis_cross_up"
    if forward is None:
        forward = np.array([0.0, 0.0, 1.0])
        facing_source = "fallback_plus_z"

    yaw = float(np.degrees(np.arctan2(float(forward[0]), float(forward[2]))))
    # right-handed, Y-up, facing +Z: right = forward x up = -X (Anny/Mixamo put
    # .L on +X, which is the character's left, i.e. -right)
    right = np.cross(forward, up)

    ground_y = float(lo[1])
    foot_center = None
    if feet:
        fc = np.mean(feet, 0)
        foot_center = [round(float(fc[0]), 5), round(ground_y, 5), round(float(fc[2]), 5)]

    warnings = []
    if height < 1.2 or height > 2.2:
        warnings.append(f"height {height:.3f} m is outside the plausible human range")
    if abs(float(np.linalg.norm(size[0:3:2]) / max(size[1], 1e-9))) > 1.2:
        warnings.append("rest pose looks wider than tall: check the up axis")
    if not clips:
        warnings.append("no animation clips in this GLB (static pose)")

    out = {
        "version": 1,
        "name": args.name or glb.parent.name,
        "source": {
            "glb": str(glb.as_posix()),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        },
        "units": {
            "source": "gltf_metres",
            "meters_per_unit": 1.0,
            "note": "the Anny build pipeline writes glTF in metres",
        },
        "bbox": {
            "min": [round(float(v), 5) for v in lo],
            "max": [round(float(v), 5) for v in hi],
            "size": [round(float(v), 5) for v in size],
        },
        "height_m": round(float(height), 4),
        "ground": {
            "y": round(ground_y, 5),
            "plane": "y = ground.y, up = +Y",
            "foot_contact": foot_center,
        },
        "facing": {
            "forward": [round(float(v), 5) for v in forward],
            "right": [round(float(v), 5) for v in right],
            "up": [0.0, 1.0, 0.0],
            "yaw_deg": round(yaw, 2),
            "yaw_convention": "rotation about +Y, 0 deg looks toward +Z",
            "source": facing_source,
        },
        "skeleton": {
            "bones": len(g.get("skins", [{}])[0].get("joints", [])),
            "joints": key,
            "missing_joints": missing,
            "bone_map": BONE_MAP,
        },
        "clips": clips,
        "warnings": warnings,
    }

    out_path = Path(args.out) if args.out else glb.with_name("person.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[person] {out['name']}: {height:.3f} m, ground y {ground_y:.3f}, "
          f"yaw {yaw:.1f} deg ({facing_source})")
    print(f"[person] {out['skeleton']['bones']} bones, {len(clips)} clip(s), "
          f"missing joints: {missing or 'none'}")
    if warnings:
        print("[person] warnings: " + "; ".join(warnings))
    print(f"[person] -> {out_path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
