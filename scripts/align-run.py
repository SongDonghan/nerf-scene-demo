#!/usr/bin/env python3
"""阶段1「对齐」一键流水线：场景元数据 → 人物元数据 → 单帧硬对位。

三步都是现成脚本，这里只负责按顺序跑、透传参数、把输出原样流给调用方
（GUI 的「运行」页直接读这份 stdout）。任何一步非 0 退出就停。

用法：
  python scripts/align-run.py --dataset data/ns/360_room \
      --person data/anny/person1/walk_fit_tex.glb \
      --out results/align-runs/360_room-20261210-014500 --camera-height 1.6
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(step, cmd):
    print("", flush=True)
    print("== %s ==" % step, flush=True)
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    t0 = time.time()
    proc = subprocess.Popen([str(c) for c in cmd], cwd=str(ROOT))
    rc = proc.wait()
    print("-- %s exit %d · %.1f s" % (step, rc, time.time() - t0), flush=True)
    if rc != 0:
        raise SystemExit(rc)


def main():
    ap = argparse.ArgumentParser(description="阶段1 对齐：场景 → 人物 → 硬对位")
    ap.add_argument("--dataset", required=True, help="data/ns/<name> 或绝对路径")
    ap.add_argument("--person", required=True, help="人物 glb（*_fit_tex.glb）")
    ap.add_argument("--out", required=True, help="输出目录（放 scene.json / person.json / align.png）")
    ap.add_argument("--camera-height", type=float, default=1.6)
    ap.add_argument("--fill", type=float, default=0.55)
    ap.add_argument("--distance", type=float, default=0.0)
    ap.add_argument("--yaw", type=float, default=None)
    ap.add_argument("--frame", type=int, default=-1)
    ap.add_argument("--width", type=int, default=896)
    ap.add_argument("--samples", type=int, default=260000)
    args = ap.parse_args()

    ds = Path(args.dataset)
    if not ds.is_absolute():
        ds = ROOT / ds
    if not (ds / "transforms.json").exists():
        raise SystemExit("场景缺 transforms.json：%s" % ds)
    person = Path(args.person)
    if not person.is_absolute():
        person = ROOT / person
    if not person.exists():
        raise SystemExit("人物 glb 不存在：%s" % person)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    scene_json = out / "scene.json"
    person_json = out / "person.json"

    print("场景   %s" % ds, flush=True)
    print("人物   %s" % person, flush=True)
    print("输出   %s" % out, flush=True)

    run("场景元数据", [PY, "scripts/scene-meta.py", "--data", str(ds),
                    "--out", str(scene_json), "--camera-height", "%.3f" % args.camera_height])
    run("人物元数据", [PY, "scripts/person-meta.py", "--glb", str(person), "--out", str(person_json)])

    cmd = [PY, "scripts/studio-align.py", "--scene", str(scene_json), "--person", str(person_json),
           "--out", str(out), "--width", str(args.width), "--fill", "%.3f" % args.fill,
           "--samples", str(args.samples)]
    if args.frame is not None and args.frame >= 0:
        cmd += ["--frame", str(args.frame)]
    if args.distance and args.distance > 0:
        cmd += ["--distance", "%.3f" % args.distance]
    if args.yaw is not None:
        cmd += ["--yaw", "%.3f" % args.yaw]
    run("单帧硬对位", cmd)

    print("", flush=True)
    print("完成：%s" % (out / "align.png"), flush=True)


if __name__ == "__main__":
    main()