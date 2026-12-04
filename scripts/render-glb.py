"""把一个带蒙皮动画的 GLB 导进来，抽几帧渲染成 PNG 做目视检查。

用法：
    blender -b --factory-startup --python scripts/render-glb.py -- \
        --glb data/anny/dance_hiphop.glb --out .tmp/gif/dance --frames 1,45,90,135
"""
import argparse
import os
import sys

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="1")
    ap.add_argument("--res", default="512x640")
    ap.add_argument("--yaw", type=float, default=25.0)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=os.path.abspath(args.glb))
    scene = bpy.context.scene

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    print("IMPORTED meshes", [m.name for m in meshes], "armatures", [(a.name, len(a.data.bones)) for a in arms])
    if arms and arms[0].animation_data and arms[0].animation_data.action:
        act = arms[0].animation_data.action
        print("ACTION", act.name, tuple(round(v, 1) for v in act.frame_range))

    frames = []
    for part in args.frames.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            frames.extend(range(int(a), int(b) + 1))
        else:
            frames.append(int(part))
    scene.frame_set(frames[0])
    bpy.context.view_layer.update()

    # 用求值后的网格算包围盒
    dg = bpy.context.evaluated_depsgraph_get()
    lo = Vector((1e9, 1e9, 1e9))
    hi = Vector((-1e9, -1e9, -1e9))
    for m in meshes:
        ev = m.evaluated_get(dg)
        for corner in ev.bound_box:
            world = ev.matrix_world @ Vector(corner)
            lo = Vector((min(lo[i], world[i]) for i in range(3)))
            hi = Vector((max(hi[i], world[i]) for i in range(3)))
    center = (lo + hi) / 2
    size = max((hi - lo)[i] for i in range(3))
    print("BBOX", [round(v, 3) for v in lo], [round(v, 3) for v in hi], "size", round(size, 3))

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = size * 1.25
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    import math
    yaw = math.radians(args.yaw)
    dist = size * 3
    cam.location = center + Vector((math.sin(yaw) * dist, -math.cos(yaw) * dist, size * 0.05))
    direction = center - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam

    light_data = bpy.data.lights.new("Key", type="SUN")
    light_data.energy = 3.0
    light = bpy.data.objects.new("Key", light_data)
    bpy.context.collection.objects.link(light)
    light.rotation_euler = (math.radians(55), 0, math.radians(30))

    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.62, 0.66, 0.72)
    scene.display.shading.show_shadows = True
    w, h = (int(x) for x in args.res.split("x"))
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.world = bpy.data.worlds.new("W")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        scene.render.filepath = os.path.abspath(f"{args.out}-{f:03d}.png")
        bpy.ops.render.render(write_still=True)
        print("RENDERED", scene.render.filepath, os.path.getsize(scene.render.filepath))


if __name__ == "__main__":
    main()
