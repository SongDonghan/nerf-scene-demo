"""在 Blender 里按 data/anny/rig-rest.npz 重建 Anny 的骨架 + 蒙皮网格，导出 GLB。

用法：
    blender -b --factory-startup --python scripts/anny-build-rig.py -- \
        --npz data/anny/rig-rest.npz --out data/anny/anny-rest.glb
"""
import argparse
import os
import sys

import bpy
import numpy as np


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/anny/rig-rest.npz")
    ap.add_argument("--out", default="data/anny/anny-rest.glb")
    return ap.parse_args(argv)


def build(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    labels = [str(x) for x in data["labels"]]
    parents = data["parents"].astype(int).tolist()
    heads = data["heads"].astype(np.float64)
    tails = data["tails"].astype(np.float64)
    verts = data["vertices"].astype(np.float64)
    faces = data["faces"].astype(int)
    bone_idx = data["bone_indices"].astype(int)
    bone_w = data["bone_weights"].astype(np.float64)

    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1) 骨架
    arm_data = bpy.data.armatures.new("AnnyArmature")
    arm_obj = bpy.data.objects.new("AnnyRig", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = []
    for i, name in enumerate(labels):
        eb = arm_data.edit_bones.new(name)
        eb.head = heads[i]
        eb.tail = tails[i]
        eb.roll = 0.0
        edit_bones.append(eb)
    for i, parent in enumerate(parents):
        if parent >= 0:
            edit_bones[i].parent = edit_bones[parent]
            # 只有 tail 正好接上子骨 head 时才 connect，避免拉伸骨骼
            if np.linalg.norm(np.array(edit_bones[parent].tail) - np.array(edit_bones[i].head)) < 1e-5:
                edit_bones[i].use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")

    # 2) 网格
    mesh = bpy.data.meshes.new("AnnyBody")
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    mesh.validate()
    body = bpy.data.objects.new("AnnyBody", mesh)
    bpy.context.collection.objects.link(body)

    # 3) 蒙皮权重
    groups = [body.vertex_groups.new(name=name) for name in labels]
    unweighted = 0
    for vi in range(len(verts)):
        total = 0.0
        for k in range(bone_idx.shape[1]):
            w = float(bone_w[vi, k])
            bi = int(bone_idx[vi, k])
            if w > 0.0 and bi >= 0:
                groups[bi].add([vi], w, "REPLACE")
                total += w
        if total <= 0.0:
            unweighted += 1

    body.parent = arm_obj
    mod = body.modifiers.new("Armature", "ARMATURE")
    mod.object = arm_obj
    return arm_obj, body, labels, unweighted, verts


def main():
    args = parse_args()
    arm_obj, body, labels, unweighted, verts = build(args.npz)
    print("BONES", len(labels), "VERTS", len(verts), "UNWEIGHTED", unweighted)
    print("ARMATURE_HEIGHT", round(float(verts[:, 2].max() - verts[:, 2].min()), 4))
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=out,
        export_format="GLB",
        use_selection=True,
        export_animations=False,
        export_skins=True,
        export_apply=False,
        export_yup=True,
    )
    print("EXPORTED", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
