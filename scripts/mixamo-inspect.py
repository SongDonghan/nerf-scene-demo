import bpy, sys, os, json

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def count_fcurves(act):
    """Blender 5.x 用 layered action（layers/strips/channelbags），4.x 的 act.fcurves 已不存在。"""
    n = 0
    try:
        for layer in act.layers:
            for strip in layer.strips:
                for bag in getattr(strip, "channelbags", []):
                    n += len(bag.fcurves)
    except Exception:
        pass
    if n == 0 and hasattr(act, "fcurves"):
        n = len(act.fcurves)
    return n


for path in argv:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.render.fps_base = 1.0
    try:
        bpy.ops.import_scene.fbx(filepath=path)
    except Exception as exc:
        print("IMPORT_FAIL", os.path.basename(path), repr(exc))
        continue

    print("=== FILE", os.path.basename(path), os.path.getsize(path), "bytes")
    objs = list(bpy.data.objects)
    print("OBJECTS", [(o.name, o.type) for o in objs])

    for arm in [o for o in objs if o.type == "ARMATURE"]:
        bones = arm.data.bones
        print("ARMATURE", arm.name, "bones", len(bones), "scale", tuple(round(v, 4) for v in arm.scale))
        print("ARM_DIMS", tuple(round(v, 3) for v in arm.dimensions))

    for act in bpy.data.actions:
        fr = act.frame_range
        n = count_fcurves(act)
        print("ACTION", act.name, "frames", round(fr[0], 1), "->", round(fr[1], 1),
              "fcurves", n, "seconds", round((fr[1] - fr[0]) / 30.0, 2))

    for mesh in [o for o in objs if o.type == "MESH"]:
        print("MESH", mesh.name, "verts", len(mesh.data.vertices), "polys", len(mesh.data.polygons),
              "vgroups", len(mesh.vertex_groups), "dims", tuple(round(v, 3) for v in mesh.dimensions),
              "mats", [m.name for m in mesh.data.materials])
