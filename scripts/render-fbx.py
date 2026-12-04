"""渲染 Mixamo 原始 FBX 的若干帧，作为重定向的对照。"""
import argparse, math, os, sys
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--fbx", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--frames", default="1")
ap.add_argument("--yaw", type=float, default=25.0)
args = ap.parse_args(argv)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
bpy.ops.import_scene.fbx(filepath=os.path.abspath(args.fbx))
arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
print("IMPORTED", [(a.name, len(a.data.bones)) for a in arms], [m.name for m in meshes])
act = arms[0].animation_data.action
print("ACTION", act.name, tuple(round(v, 1) for v in act.frame_range))

frames = [int(x) for x in args.frames.split(",")]
scene.frame_set(frames[0])
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
lo = Vector((1e9,)*3); hi = Vector((-1e9,)*3)
for m in meshes:
    ev = m.evaluated_get(dg)
    for c in ev.bound_box:
        w = ev.matrix_world @ Vector(c)
        lo = Vector((min(lo[i], w[i]) for i in range(3)))
        hi = Vector((max(hi[i], w[i]) for i in range(3)))
center = (lo + hi) / 2
size = max((hi - lo)[i] for i in range(3))
print("BBOX", [round(v,3) for v in lo], [round(v,3) for v in hi], "size", round(size,3))

cam_data = bpy.data.cameras.new("Cam"); cam_data.type = "ORTHO"; cam_data.ortho_scale = size * 1.25
cam = bpy.data.objects.new("Cam", cam_data); bpy.context.collection.objects.link(cam)
yaw = math.radians(args.yaw); dist = size * 3
cam.location = center + Vector((math.sin(yaw)*dist, -math.cos(yaw)*dist, size*0.05))
cam.rotation_euler = (center - cam.location).to_track_quat("-Z","Y").to_euler()
scene.camera = cam
ld = bpy.data.lights.new("Key", type="SUN"); ld.energy = 3.0
lo_obj = bpy.data.objects.new("Key", ld); bpy.context.collection.objects.link(lo_obj)
lo_obj.rotation_euler = (math.radians(55), 0, math.radians(30))
scene.render.engine = "BLENDER_WORKBENCH"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "SINGLE"
scene.display.shading.single_color = (0.62, 0.66, 0.72)
scene.display.shading.show_shadows = True
scene.render.resolution_x = 512; scene.render.resolution_y = 640
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
for f in frames:
    scene.frame_set(f); bpy.context.view_layer.update()
    scene.render.filepath = os.path.abspath(f"{args.out}-{f:03d}.png")
    bpy.ops.render.render(write_still=True)
    print("RENDERED", scene.render.filepath)
