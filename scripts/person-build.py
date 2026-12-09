#!/usr/bin/env python
"""一条命令把一个人从照片拍到能跳舞的 GLB：A5 的入口。

输入 data/ns/<name>/（images/ + transforms.json），输出 data/anny/<name>/。
每一步都先看产物在不在，在就跳过（--force 全量重跑），所以中途挂了重跑只补缺的。

步骤：
  1 masks         person-mask.py        （rembg 人像分割）
  2 keypoints     person-keypoints.py   （mediapipe 17 个 COCO 关节）
  3 joints3d      person-triangulate.py （多视角三角化 + 米制化）
  4 fit           anny-fit.py           （骨段长拟合 Anny phenotype）
  5 rig           anny-dump-rig.py      （体型 + 骨架 + 蒙皮 → npz）
  6 face          person-face-tex.py    （照片投影 → 头部 UV + 图集）
  7 glb           Blender：anny-build-rig.py / mixamo-retarget.py

用法：
  .venv/Scripts/python.exe scripts/person-build.py --name person2
  .venv/Scripts/python.exe scripts/person-build.py --name zhangsan --clips walk,idle_fight
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# 打进日志时按 utf-8 写：默认控制台是 GBK，GUI 那边按 utf-8 读会整片乱码。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = sys.executable
BLENDER = os.environ.get("BLENDER_EXE", r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, step):
    """跑一条外部命令，失败就带着命令回显抛出去。"""
    say(f"{step}: " + " ".join(str(c) for c in cmd[:3]) + " ...")
    t0 = time.time()
    p = subprocess.run([str(c) for c in cmd], cwd=str(ROOT), env=ENV, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        tail = (p.stderr or p.stdout or "").strip().splitlines()[-6:]
        raise SystemExit(f"{step} 失败（exit {p.returncode}）：\n" + "\n".join(tail))
    say(f"{step}: 完成，{time.time() - t0:.1f}s")
    return p


def need(path: Path, force: bool) -> bool:
    return force or not path.exists()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="数据集名，data/ns/<name>/")
    ap.add_argument("--data", default="", help="覆盖数据集路径")
    ap.add_argument("--out", default="", help="覆盖输出目录，默认 data/anny/<name>/")
    ap.add_argument("--clips", default="dance_hiphop,walk,idle_fight", help="要重定向的动作片段")
    ap.add_argument("--frame", default="0001.jpg", help="贴图用哪一帧")
    ap.add_argument("--head-scale", default="1.03,1.06",
                    help="头部形状（sx,sz），空字符串＝不动头；A6 定的默认值是目视核过的")
    ap.add_argument("--no-tex", action="store_true", help="只出无贴图的 GLB")
    ap.add_argument("--no-bake", action="store_true", help="跳过 6.5 多视角烘焙（默认开，正面保留照片、侧面用其它帧）")
    ap.add_argument("--bake-views", type=int, default=30, help="烘焙用多少帧")
    ap.add_argument("--scan-head", default="", help="扫描头 GLB（head-build.py 产物）；给了就替换 Anny 自带的头")
    ap.add_argument("--scan-cut", type=float, default=0.72,
                    help="切掉身体自带头的 z 阈值（米）；0.75 会把脖子留在扫描头外面，"
                         "在下颌下面翘出一圈撕开的边，0.72 让扫描头的脖子盖住接缝")
    ap.add_argument("--gender-max", default="", help="透传给 anny-fit.py：性别概率上限，越小越男性")
    ap.add_argument("--fingers", action="store_true",
                    help="重定向手指骨。默认关：Mixamo 的握拳/张开动作套到 Anny 的手指骨上指节会翻，"
                         "「细枝末节」的手指标定不值得动，手指保持 Anny 标准基模的静止姿势")
    ap.add_argument("--skip-masks", action="store_true", help="数据里已经有 masks/，别重跑分割")
    ap.add_argument("--force", action="store_true", help="所有步骤重跑，不看已有产物")
    args = ap.parse_args()

    name = args.name
    data = Path(args.data) if args.data else ROOT / "data" / "ns" / name
    out = Path(args.out) if args.out else ROOT / "data" / "anny" / name
    out.mkdir(parents=True, exist_ok=True)
    if not (data / "images").is_dir():
        raise SystemExit(f"找不到 {data}/images")
    if not (data / "transforms.json").is_file():
        raise SystemExit(f"找不到 {data}/transforms.json（三角化要用 COLMAP 相机）")

    say(f"人物 {name}：{data.relative_to(ROOT)} -> {out.relative_to(ROOT)}")
    py = lambda s: str(ROOT / "scripts" / s)

    # 1 masks
    if args.skip_masks or (data / "masks" / "index.json").is_file():
        say("masks: 已有，跳过")
    else:
        run([PY, py("person-mask.py"), "--data", data], "masks")

    # 2 keypoints
    if need(data / "keypoints.json", args.force):
        run([PY, py("person-keypoints.py"), "--data", data], "keypoints")
    else:
        say("keypoints: 已有，跳过")

    # 3 joints3d
    if need(data / "joints3d.json", args.force):
        run([PY, py("person-triangulate.py"), "--data", data], "joints3d")
    else:
        say("joints3d: 已有，跳过")

    # 4 phenotype
    fit = out / "fit.json"
    if need(fit, args.force):
        cmd = [PY, py("anny-fit.py"), "--joints", data / "joints3d.json", "--out", fit]
        if args.gender_max:
            cmd += ["--gender-max", str(args.gender_max)]
        run(cmd, "fit")
    else:
        say("fit: 已有，跳过")

    # 5 rig npz
    rig = out / "rig.npz"
    if need(rig, args.force):
        run([PY, py("anny-dump-rig.py"), "--fit", fit, "--out", rig], "rig")
    else:
        say("rig: 已有，跳过")

    # 5.5 head：Anny 的头比本人短一截，纯形状缩放（不转不移，转/移会让烘进 UV 的照片脸歪掉）
    rig_tex = rig
    if args.head_scale:
        rig_head = out / "rig-head.npz"
        rig_tex = rig_head
        if need(rig_head, args.force):
            run([PY, py("person-head-morph.py"), "--data", data, "--rig", rig, "--scale", args.head_scale,
                 "--out-rig", rig_head, "--out", out / "head-morph.json"], "head")
        else:
            say("head: 已有，跳过")
    else:
        say("head: --head-scale 为空，不动头")

    # 6 face uv + atlas（顺带出一份「带头发体积」的 rig，贴图版 GLB 用它）
    uv = out / "face-uv.npz"
    atlas = out / "face-atlas.png"
    rig_hair = out / "rig-hair.npz"
    if args.no_tex:
        say("face: --no-tex，跳过")
    elif need(uv, args.force) or need(atlas, args.force) or need(rig_hair, args.force):
        run([PY, py("person-face-tex.py"), "--data", data, "--rig", rig_tex, "--frame", args.frame,
             "--out", uv, "--atlas", atlas, "--preview", out / "preview.glb",
             "--rig-out", rig_hair], "face")
    else:
        say("face: 已有，跳过")

    # 6.5 多视角烘焙：正面保留照片，侧面/耳朵/后脑用其它帧里真实看到的颜色
    atlas_tex = atlas
    atlas_mv = out / "face-atlas-mv.png"
    if args.no_tex:
        pass
    elif args.no_bake:
        say("bake: --no-bake，直接用单帧图集")
    elif need(atlas_mv, args.force) and rig_hair.is_file():
        run([PY, py("person-face-multiview.py"), "--data", data, "--rig", rig_hair, "--uv", uv,
             "--atlas", atlas, "--out", atlas_mv, "--out-json", out / "face-mv.json",
             "--iou", out.parent / f"iou-{name}.json", "--views", str(args.bake_views)], "bake")
    if atlas_mv.is_file():
        atlas_tex = atlas_mv

    # 6.7 扫描头：手机绕头视频重建的头，对齐后作为独立物体绑到 head 骨
    scan_head = out / "scan-head.glb"
    if args.scan_head:
        src = ROOT / args.scan_head if not Path(args.scan_head).is_absolute() else Path(args.scan_head)
        if src.is_file():
            run([PY, py("head-fit.py"), "--head", str(src), "--rig", str(rig),
                 "--out", str(scan_head)], "scan-head")
        else:
            say(f"scan-head: 缺 {src}，跳过")

    # 7 GLB
    blends = [[BLENDER, "-b", "--factory-startup", "--python", py("anny-build-rig.py"), "--"]]
    clips = [c.strip() for c in args.clips.split(",") if c.strip()]
    jobs = []
    for body, suffix in (("std", ""), ("fit", "_fit"), ("tex", "_fit_tex")):
        if body == "tex" and args.no_tex:
            continue
        jobs.append((f"anny-fit{suffix}.glb", None, body))
        for clip in clips:
            jobs.append((f"{clip}{suffix}.glb", clip, body))
    for fname, clip, body in jobs:
        target = out / fname
        if not need(target, args.force):
            continue
        if clip is None:
            cmd = list(blends[0]) + ["--npz", rig, "--out", target]
        else:
            fbx = ROOT / "data" / "mixamo" / f"{clip}_noskin.fbx"
            if not fbx.is_file():
                say(f"glb {fname}: 缺 {fbx.name}，跳过")
                continue
            cmd = [BLENDER, "-b", "--factory-startup", "--python", py("mixamo-retarget.py"), "--",
                   "--npz", rig, "--fbx", fbx, "--out", target]
            if not args.fingers:
                cmd.append("--no-fingers")
        if body != "std":
            cmd += ["--uv", uv, "--tex", atlas_tex]
        if body == "tex" and scan_head.is_file():
            cmd += ["--extra-head", scan_head, "--cut-z", str(args.scan_cut)]
        if body == "tex" and rig_hair.is_file():
            # 贴图版用「捏过的头 + 头发外扩」的那份 rig：头发体积是几何，不是贴图，
            # 所以必须在建面之前就改顶点；没生成成功就退回 rig-head
            cmd[cmd.index("--npz") + 1] = rig_hair
        run(cmd, f"glb {fname}")

    # 登记，页面靠它找文件
    people = ROOT / "data" / "anny" / "people.json"
    reg = {}
    if people.is_file():
        try:
            reg = json.loads(people.read_text(encoding="utf-8"))
        except Exception:
            reg = {}
    reg[name] = {
        "dir": out.relative_to(ROOT).as_posix(),
        "clips": clips,
        "tex": not args.no_tex,
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    people.write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    say("登记到 data/anny/people.json")
    say("完成：" + ", ".join(p.name for p in sorted(out.glob("*.glb"))))


if __name__ == "__main__":
    main()
