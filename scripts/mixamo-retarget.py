"""把 Mixamo 的 FBX 动作重定向到 Anny 骨架上，导出带动画的 GLB。

重定向用「旋转增量」而不是直接复制世界朝向：
    delta(b, f) = R_mix_pose(b, f) * R_mix_rest(b)^-1
    R_anny_pose(b, f) = delta(b, f) * R_anny_rest(b)
没被映射的 Anny 骨（每段多出来的那根）按父骨已算出的姿态 + 静止相对旋转跟随，不参与混合。

用法：
    blender -b --factory-startup --python scripts/mixamo-retarget.py -- \
        --npz data/anny/rig-rest.npz \
        --fbx data/mixamo/dance_hiphop_noskin.fbx \
        --out data/anny/dance_hiphop.glb
"""
import argparse
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

MIXAMO_PREFIX = "mixamorig:"

# Mixamo 骨（去掉前缀）-> Anny 骨
BONE_MAP = {
    "Hips": "root",
    "Spine": "spine05",
    "Spine1": "spine03",
    "Spine2": "spine01",
    "Neck": "neck01",
    "Head": "head",
    "LeftShoulder": "clavicle.L",
    "LeftArm": "upperarm01.L",
    "LeftForeArm": "lowerarm01.L",
    "LeftHand": "wrist.L",
    "RightShoulder": "clavicle.R",
    "RightArm": "upperarm01.R",
    "RightForeArm": "lowerarm01.R",
    "RightHand": "wrist.R",
    "LeftUpLeg": "upperleg01.L",
    "LeftLeg": "lowerleg01.L",
    "LeftFoot": "foot.L",
    "LeftToeBase": "toe2-1.L",
    "RightUpLeg": "upperleg01.R",
    "RightLeg": "lowerleg01.R",
    "RightFoot": "foot.R",
    "RightToeBase": "toe2-1.R",
}


# 躯干链条：Anny 与 Mixamo 的静止朝向都是竖直的，直接对齐世界朝向即可（不会带 A-pose 偏移）
SPINE_BONES = {"root", "spine05", "spine03", "spine01", "neck01", "head"}


def add_fingers():
    for m_side, a_side in (("LeftHand", "L"), ("RightHand", "R")):
        BONE_MAP[f"{m_side}Thumb1"] = f"finger1-1.{a_side}"
        BONE_MAP[f"{m_side}Thumb2"] = f"finger1-2.{a_side}"
        BONE_MAP[f"{m_side}Thumb3"] = f"finger1-3.{a_side}"
        for a_idx, m_name, meta in ((2, "Index", "metacarpal2"), (3, "Middle", "metacarpal3"), (4, "Ring", "metacarpal4")):
            BONE_MAP[f"{m_side}{m_name}1"] = f"{meta}.{a_side}"
            BONE_MAP[f"{m_side}{m_name}2"] = f"finger{a_idx}-1.{a_side}"
            BONE_MAP[f"{m_side}{m_name}3"] = f"finger{a_idx}-2.{a_side}"
            BONE_MAP[f"{m_side}{m_name}4"] = f"finger{a_idx}-3.{a_side}"
        for j in (1, 2, 3):
            BONE_MAP[f"{m_side}Pinky{j}"] = f"finger5-{j}.{a_side}"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data/anny/rig-rest.npz")
    ap.add_argument("--fbx", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--no-fingers", action="store_true")
    ap.add_argument("--render", default="", help="渲染前缀，例如 .tmp/gif/anny-baked")
    ap.add_argument("--joints", action="store_true", help="打印两副骨架的关节位置对照")
    ap.add_argument("--uv", default="", help="face-uv.npz：逐顶点 UV")
    ap.add_argument("--tex", default="", help="贴图 png")
    ap.add_argument("--extra-head", default="", help="额外的扫描头 GLB（整个物体刚性绑到 head 骨）")
    ap.add_argument("--cut-z", default=None, help="删掉身体自带头的 z 高度阈值（米）")
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "aim", "absolute", "delta"],
                    help="aim=只对齐骨头指向（A-pose 与 T-pose 混用最稳，默认）；"
                         "absolute=直接对齐世界朝向（两副骨架骨骼轴向一致时才准）；"
                         "delta=只搬旋转增量（静止姿势一致时用）")
    return ap.parse_args(argv)


def render_frames(prefix, frames, yaw_deg=25.0, res="512x640"):
    """把当前场景里的角色按几帧渲染出来做目视对照。"""
    import math
    from mathutils import Vector

    scene = bpy.context.scene
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_viewport]
    scene.frame_set(frames[0])
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    lo = Vector((1e9,) * 3)
    hi = Vector((-1e9,) * 3)
    for m in meshes:
        ev = m.evaluated_get(dg)
        for c in ev.bound_box:
            w = ev.matrix_world @ Vector(c)
            lo = Vector((min(lo[i], w[i]) for i in range(3)))
            hi = Vector((max(hi[i], w[i]) for i in range(3)))
    center = (lo + hi) / 2
    size = max((hi - lo)[i] for i in range(3))
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = size * 1.25
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    yaw = math.radians(yaw_deg)
    dist = size * 3
    cam.location = center + Vector((math.sin(yaw) * dist, -math.cos(yaw) * dist, size * 0.05))
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    ld = bpy.data.lights.new("Key", type="SUN")
    ld.energy = 3.0
    lo_obj = bpy.data.objects.new("Key", ld)
    bpy.context.collection.objects.link(lo_obj)
    lo_obj.rotation_euler = (math.radians(55), 0, math.radians(30))
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.62, 0.66, 0.72)
    scene.display.shading.show_shadows = True
    scene.render.resolution_x, scene.render.resolution_y = (int(x) for x in res.split("x"))
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        scene.render.filepath = os.path.abspath(f"{prefix}-{f:03d}.png")
        os.makedirs(os.path.dirname(scene.render.filepath), exist_ok=True)
        bpy.ops.render.render(write_still=True)
        print("RENDERED", scene.render.filepath)


def build_anny(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    labels = [str(x) for x in data["labels"]]
    parents = data["parents"].astype(int).tolist()
    heads = data["heads"].astype(np.float64)
    tails = data["tails"].astype(np.float64)
    verts = data["vertices"].astype(np.float64)
    faces = data["faces"].astype(int)
    bone_idx = data["bone_indices"].astype(int)
    bone_w = data["bone_weights"].astype(np.float64)

    arm_data = bpy.data.armatures.new("AnnyArmature")
    arm_obj = bpy.data.objects.new("AnnyRig", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = []
    for i, name in enumerate(labels):
        eb = arm_data.edit_bones.new(name)
        eb.head = heads[i]
        eb.tail = tails[i]
        ebs.append(eb)
    for i, parent in enumerate(parents):
        if parent >= 0:
            ebs[i].parent = ebs[parent]
            if np.linalg.norm(np.array(ebs[parent].tail) - np.array(ebs[i].head)) < 1e-5:
                ebs[i].use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")

    mesh = bpy.data.meshes.new("AnnyBody")
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    body = bpy.data.objects.new("AnnyBody", mesh)
    bpy.context.collection.objects.link(body)
    groups = [body.vertex_groups.new(name=name) for name in labels]
    for vi in range(len(verts)):
        for k in range(bone_idx.shape[1]):
            w = float(bone_w[vi, k])
            if w > 0.0:
                groups[int(bone_idx[vi, k])].add([vi], w, "REPLACE")
    body.parent = arm_obj
    body.modifiers.new("Armature", "ARMATURE").object = arm_obj
    return arm_obj, body, labels, parents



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
    """逐顶点 UV + 贴图，重定向导出的 GLB 才有脸。"""
    data = np.load(uv_npz, allow_pickle=True)
    uv = data["uv"].astype(np.float64)
    layer = body.data.uv_layers.new(name="UVMap")
    # uv 按顶点存、UV 层按 loop 存，必须过 vertex_index
    for loop in body.data.loops:
        layer.data[loop.index].uv = (float(uv[loop.vertex_index, 0]), float(uv[loop.vertex_index, 1]))
    mat = bpy.data.materials.new("AnnySkin")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(os.path.abspath(tex_png))
    nt.links.new(bsdf.inputs["Base Color"], tex.outputs["Color"])
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Metallic"].default_value = 0.0
    body.data.materials.append(mat)
    add_hair_material(body, data)


def main():
    args = parse_args()
    if not args.no_fingers:
        add_fingers()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.render.fps_base = 1.0

    arm_obj, body, labels, parents = build_anny(args.npz)
    if args.uv and args.tex:
        apply_uv_texture(body, args.uv, args.tex)
    extra = []
    if args.extra_head:
        # 复用 anny-build-rig.py 里的两个助手（文件带连字符，用 importlib 载入）
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "abr", os.path.join(os.path.dirname(os.path.abspath(__file__)), "anny-build-rig.py"))
        abr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(abr)
        if args.cut_z is not None:
            abr.drop_body_head(body, arm_obj, labels, float(args.cut_z))
        extra = abr.attach_extra_head(os.path.abspath(args.extra_head), arm_obj)

    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=args.fbx)
    new_objs = [o for o in bpy.data.objects if o not in before]
    mix = next(o for o in new_objs if o.type == "ARMATURE")
    clean = {b.name.replace(MIXAMO_PREFIX, ""): b.name for b in mix.pose.bones}
    print("MIXAMO", mix.name, "bones", len(mix.data.bones), "prefixed", MIXAMO_PREFIX in list(clean.keys())[0])

    action = mix.animation_data.action if mix.animation_data else bpy.data.actions[0]
    fstart, fend = (int(round(v)) for v in action.frame_range)
    print("ACTION", action.name, fstart, fend, "frames")

    mapped = {a: clean[m] for m, a in BONE_MAP.items() if m in clean and a in arm_obj.pose.bones}
    missing = [f"{m}->{a}" for m, a in BONE_MAP.items() if m not in clean or a not in arm_obj.pose.bones]
    print("MAPPED", len(mapped), "MISSING", len(missing), missing[:6])

    # 静止朝向（世界空间）；两副骨架都在世界原点，object 矩阵只影响位置/缩放
    mix_obj_q = mix.matrix_world.to_quaternion()
    anny_obj_q = arm_obj.matrix_world.to_quaternion()
    mix_rest = {b.name: (mix_obj_q @ b.matrix_local.to_quaternion()) for b in mix.data.bones}
    anny_rest = {b: (anny_obj_q @ arm_obj.data.bones[b].matrix_local.to_quaternion()) for b in labels}
    # 骨骼指向（世界空间的 Y 轴），aim 模式拿它和目标方向做最短旋转
    anny_dir = {b: (arm_obj.matrix_world.to_3x3() @ arm_obj.data.bones[b].matrix_local.col[1].to_3d()).normalized() for b in labels}

    order = list(range(len(labels)))  # npz 里本来就是父在前
    for pb in arm_obj.pose.bones:
        pb.rotation_mode = "QUATERNION"

    deltas = {}
    for frame in range(fstart, fend + 1):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        deltas.clear()
        for m_name in mapped.values():
            pb = mix.pose.bones[m_name]
            pose_q = (mix.matrix_world @ pb.matrix).to_quaternion()
            deltas[m_name] = pose_q @ mix_rest[m_name].inverted()

        achieved = {}
        for i in order:
            name = labels[i]
            parent = parents[i]
            if name in mapped:
                m_name = mapped[name]
                if args.mode == "absolute":
                    world_q = (mix.matrix_world @ mix.pose.bones[m_name].matrix).to_quaternion()
                elif args.mode == "hybrid" and name in SPINE_BONES:
                    # 躯干/脖颈/头：骨头指向在两根骨架里不一样（Anny 的头骨指向斜前上方），
                    # 只能搬「相对静止姿势的旋转增量」；这几个部位的静止绑定朝向两副骨架基本一致，所以是对的
                    world_q = deltas[m_name] @ anny_rest[name]
                elif args.mode in ("aim", "hybrid"):
                    # 只对齐骨头指向：Anny 的 A-pose 偏移和两根骨架的 roll 差异都被吃掉
                    v_mix = (mix.matrix_world @ mix.pose.bones[m_name].matrix).col[1].to_3d().normalized()
                    q_swing = anny_dir[name].rotation_difference(v_mix)
                    world_q = q_swing @ anny_rest[name]
                else:
                    world_q = deltas[m_name] @ anny_rest[name]
            elif parent >= 0:
                rel = anny_rest[labels[parent]].inverted() @ anny_rest[name]
                world_q = achieved[labels[parent]] @ rel
            else:
                world_q = anny_rest[name]
            if parent >= 0:
                rel = anny_rest[labels[parent]].inverted() @ anny_rest[name]
                basis = (achieved[labels[parent]] @ rel).inverted() @ world_q
            else:
                basis = anny_rest[name].inverted() @ world_q
            arm_obj.pose.bones[name].rotation_quaternion = basis
            achieved[name] = world_q
        for name in labels:
            arm_obj.pose.bones[name].keyframe_insert("rotation_quaternion", frame=frame)

    baked = arm_obj.animation_data.action
    # 清掉 Mixamo 自带的 Action，否则 glTF 会把它也导成一模一样的第二条动画
    for act in list(bpy.data.actions):
        if act is not baked:
            bpy.data.actions.remove(act)
    baked.use_fake_user = True
    print("BAKED", baked.name, "frames", fstart, fend, "actions_left", len(bpy.data.actions))

    # 验证：任取几帧，把 Anny 的「增量」还原出来，应当与 Mixamo 的增量一致
    checks = [("upperarm01.L", "LeftArm"), ("lowerleg01.R", "RightLeg"), ("spine01", "Spine2"), ("head", "Head")]
    for frame in (fstart, (fstart + fend) // 2, fend):
        scene.frame_set(frame)
        bpy.context.view_layer.update()
        for a_bone, m_bone in checks:
            m_name = clean.get(m_bone)
            if not m_name:
                continue
            a_world = (arm_obj.matrix_world @ arm_obj.pose.bones[a_bone].matrix).to_quaternion()
            m_world = (mix.matrix_world @ mix.pose.bones[m_name].matrix).to_quaternion()
            if args.mode == "absolute":
                ref, got = m_world, a_world
            elif args.mode == "aim":
                ref = (mix.matrix_world @ mix.pose.bones[m_name].matrix).col[1].to_3d().normalized()
                got = (arm_obj.matrix_world @ arm_obj.pose.bones[a_bone].matrix).col[1].to_3d().normalized()
                print(f"CHK f{frame:3d} {a_bone:12s} aim_err_deg={np.degrees(ref.angle(got)):.2f}")
                continue
            else:
                ref = m_world @ mix_rest[m_name].inverted()
                got = a_world @ anny_rest[a_bone].inverted()
            # 四元数 double cover：q 与 -q 是同一旋转，角度取 min(theta, 2pi-theta)
            theta = got.rotation_difference(ref).angle
            err = min(theta, 2.0 * np.pi - theta)
            print(f"CHK f{frame:3d} {a_bone:12s} err_deg={np.degrees(err):.2f}")

    if args.joints:
        pairs = [("head", "Head"), ("wrist.L", "LeftHand"), ("wrist.R", "RightHand"),
                 ("foot.L", "LeftFoot"), ("foot.R", "RightFoot"), ("lowerleg01.L", "LeftLeg")]
        for frame in (fstart, (fstart + fend) // 2, fend):
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            hips_a = (arm_obj.matrix_world @ arm_obj.pose.bones["root"].matrix).translation
            hips_m = (mix.matrix_world @ mix.pose.bones[clean["Hips"]].matrix).translation
            print(f"JOINT f{frame}")
            for a_bone, m_bone in pairs:
                pa = (arm_obj.matrix_world @ arm_obj.pose.bones[a_bone].matrix).translation - hips_a
                pm = (mix.matrix_world @ mix.pose.bones[clean[m_bone]].matrix).translation - hips_m
                print(f"  {a_bone:12s} anny=({pa.x: .3f},{pa.y: .3f},{pa.z: .3f})  mix=({pm.x: .3f},{pm.y: .3f},{pm.z: .3f})  d={ (pa-pm).length:.3f}")

    if args.render:
        render_frames(args.render, [fstart, (fstart + fend) // 2, fend])

    if args.out:
        out = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        for obj in [arm_obj, body] + list(extra):
            obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.export_scene.gltf(
            filepath=out,
            export_format="GLB",
            use_selection=True,
            export_animations=True,
            export_animation_mode="ACTIVE_ACTIONS",
            export_skins=True,
            export_yup=True,
            export_apply=False,
            export_frame_range=True,
        )
        print("EXPORTED", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()