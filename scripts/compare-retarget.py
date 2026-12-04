"""用完全相同的相机把 Anny 重定向结果与 Mixamo 原始动作并排渲染，做目视对照。"""
import math, os, sys
import bpy
from mathutils import Vector

HERE = os.path.abspath(os.getcwd())
OUT = os.path.join(HERE, ".tmp", "cmp")
os.makedirs(OUT, exist_ok=True)
FRAMES = (1, 34, 68, 101, 135)
CENTER = Vector((0.0, 0.0, 0.87))
ORTHO = 2.05
YAW = math.radians(20.0)


def setup_camera(scene):
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = ORTHO
    cam = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam)
    dist = 5.0
    cam.location = CENTER + Vector((math.sin(YAW) * dist, -math.cos(YAW) * dist, 0.0))
    cam.rotation_euler = (CENTER - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    ld = bpy.data.lights.new("Key", type="SUN")
    ld.energy = 3.0
    obj = bpy.data.objects.new("Key", ld)
    bpy.context.collection.objects.link(obj)
    obj.rotation_euler = (math.radians(55), 0, math.radians(30))
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.62, 0.66, 0.72)
    scene.display.shading.show_shadows = True
    scene.render.resolution_x = 420
    scene.render.resolution_y = 560
    scene.render.film_transparent = False


def render(frames, prefix):
    scene = bpy.context.scene
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        scene.render.filepath = os.path.join(OUT, f"{prefix}-{f:03d}.png")
        bpy.ops.render.render(write_still=True)
        print("RENDERED", scene.render.filepath)


# 1) Anny 结果
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
bpy.ops.import_scene.gltf(filepath=os.path.join(HERE, "data", "anny", "dance_hiphop.glb"))
print("ANNY objects", [(o.name, o.type) for o in bpy.data.objects if o.type in {"MESH", "ARMATURE"}])
setup_camera(scene)
render(FRAMES, "a")

# 2) Mixamo 原始
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
bpy.ops.import_scene.fbx(filepath=os.path.join(HERE, "data", "mixamo", "dance_hiphop_skin.fbx"))
for o in bpy.data.objects:
    if o.name == "Beta_Joints":
        o.hide_render = True
setup_camera(scene)
render(FRAMES, "m")
print("DONE")
