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


def drop_body_head(body, arm_obj, labels, z_cut):
    """删掉 Anny 自带的头（head 骨主导、且在 z_cut 以上），给扫描头让位。"""
    gi = labels.index("head")
    vg = body.vertex_groups[gi]
    mesh = body.data
    # 纯按高度切：只按 head 骨权重切会漏掉眼睛/下颌这些别的骨控制的部件，
    # 切完会在脸中间留一对「黑眼窝」。脖子整体在 z_cut 以下，切的都是要替换的部分。
    drop_set = set()
    for poly in mesh.polygons:
        if all(mesh.vertices[vi].co.z > z_cut for vi in poly.vertices):
            drop_set.add(poly.index)
    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    for poly in mesh.polygons:
        poly.select = poly.index in drop_set
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="FACE")
    bpy.ops.object.mode_set(mode="OBJECT")
    print("DROP_BODY_HEAD dropped", len(drop_set), "faces_left", len(body.data.polygons))


def attach_extra_head(glb_path, arm_obj, bone_name="head"):
    """把扫描头作为一个独立物体挂到同一根骨架上（整块刚性绑定到 head 骨）。"""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    out = []
    for ob in new:
        vg = ob.vertex_groups.new(name=bone_name)
        vg.add([v.index for v in ob.data.vertices], 1.0, "REPLACE")
        ob.parent = arm_obj
        mod = ob.modifiers.new("Armature", "ARMATURE")
        mod.object = arm_obj
        # 扫描网格的三角形朝向局部不一致，关掉背面剔除（glTF 里就是 doubleSided）
        if ob.data.materials:
            for mat in ob.data.materials:
                if mat is not None:
                    mat.use_backface_culling = False
                    mat.use_nodes = True
        out.append(ob)
    # 【已弃用】试过用包围盒 0.82 倍的实心椭球当内芯堵「看穿头部」的洞：
    # 扫描壳比包围盒薄得多（后脑本来就没扫到），椭球会直接从脸上顶出来，见 .tmp/head1/ds4-front.png。
    # 结论：这层壳只能靠修重建本身（多圈几圈视频/补拍后脑），塞内芯这条路不通。
    print("EXTRA_HEAD", [o.name for o in out], "verts", sum(len(o.data.vertices) for o in out))
    return out


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/anny/rig-rest.npz")
    ap.add_argument("--out", default="data/anny/anny-rest.glb")
    ap.add_argument("--uv", default="", help="face-uv.npz：逐顶点 UV（与 npz 顶点同序）")
    ap.add_argument("--tex", default="", help="贴图 png（face-atlas.png）")
    ap.add_argument("--extra-head", default="", help="额外的扫描头 GLB（整个物体刚性绑到 --extra-bone）")
    ap.add_argument("--extra-bone", default="head", help="扫描头绑定的骨骼名")
    ap.add_argument("--cut-z", default=None, help="删掉身体自带头的 z 高度阈值（米）；不传则不删")
    return ap.parse_args(argv)



def add_hair_material(mesh_obj, data):
    """头发单独一个材质：几何边界代替贴图上的锯齿发际线，顺手把耳周的贴图拉伸藏掉。"""
    if "hair" not in data:
        return 0
    hm = data["hair"].astype(bool)
    col = data.get("hair_bgr")
    if col is None:
        col = np.array([58.0, 54.0, 52.0])
    b, g, r = [float(x) / 255.0 for x in col]
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    mat = bpy.data.materials.new("AnnyHair")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (lin(r), lin(g), lin(b), 1.0)
    bsdf.inputs["Roughness"].default_value = 0.72
    bsdf.inputs["Metallic"].default_value = 0.0
    mesh = mesh_obj.data
    mesh.materials.append(mat)
    hidx = len(mesh.materials) - 1
    n = 0
    for poly in mesh.polygons:
        if all(hm[v] for v in poly.vertices):
            poly.material_index = hidx
            n += 1
    print("HAIR_FACES", n, "of", len(mesh.polygons))
    return n

def apply_uv_texture(body, uv_npz, tex_png):
    """把逐顶点 UV 写进网格并挂一张贴图：导出 GLB 后才有脸。"""
    data = np.load(uv_npz, allow_pickle=True)
    uv = data["uv"].astype(np.float64)
    mesh = body.data
    layer = mesh.uv_layers.new(name="UVMap")
    # uv 是按顶点存的，UV 层是按 loop（面角）存的，必须过一层 vertex_index
    for loop in mesh.loops:
        layer.data[loop.index].uv = (float(uv[loop.vertex_index, 0]), float(uv[loop.vertex_index, 1]))
    mat = bpy.data.materials.new("AnnySkin")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(os.path.abspath(tex_png))
    tex.interpolation = "Linear"
    nt.links.new(bsdf.inputs["Base Color"], tex.outputs["Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Metallic"].default_value = 0.0
    mesh.materials.append(mat)
    add_hair_material(body, data)
    print("UV_LAYER", len(uv), "TEXTURE", tex_png)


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
    if args.uv and args.tex:
        apply_uv_texture(body, args.uv, args.tex)
    if args.extra_head:
        if args.cut_z is not None:
            drop_body_head(body, arm_obj, labels, float(args.cut_z))
        attach_extra_head(os.path.abspath(args.extra_head), arm_obj)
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