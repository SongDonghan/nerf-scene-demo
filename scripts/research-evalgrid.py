"""生成评测专用视角网格（用于跨视角评测）。

为什么需要：data/synthetic_tex 只有 30 台相机（方位角步长 12 deg），
拿它当评测集既稀疏、又无法区分「训练视角附近」与「真正新视角」。本脚本用同一套解析渲染器
（scripts/make-synthetic-scene.py 的 render/look_at）在 0~360 deg 上以更小的步长采样，
半径与相机高度**与训练集完全一致**（radius=3.2, y=1.3919, target=(0,-0.15,0)），
所以唯一的变量是方位角：每隔 12 deg 的视角与训练视角重合（seen），其余是新视角（unseen）。

    python scripts/research-evalgrid.py --out data/eval_grid_120 --views 120
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def load_generator():
    spec = importlib.util.spec_from_file_location("synth", str(ROOT / "scripts" / "make-synthetic-scene.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/eval_grid_120")
    ap.add_argument("--views", type=int, default=120)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--focal", type=float, default=576.0, help="与 data/synthetic_tex 一致")
    # 与训练集同一半径（make-synthetic-scene.py 默认 radius=3.2）——半径一变球在画面里的
    # 占比就变，跨视角对比会掺进「距离」这个混淆变量。
    ap.add_argument("--radius-min", type=float, default=3.2)
    ap.add_argument("--radius-max", type=float, default=3.2)
    ap.add_argument("--elevation", type=float, default=0.45, help="与训练集同仰角（make-synthetic-scene.py 默认 0.45 rad），y = radius*sin(elevation)")
    ap.add_argument("--camera-y", type=float, default=0.0, help=">0 时覆盖由 elevation 推出的高度")
    ap.add_argument("--y-jitter", type=float, default=0.0, help="相机高度抖动，默认 0：只让方位角成为新变量")
    ap.add_argument("--cycles", type=float, default=2.0, help="半径起伏周期数")
    ap.add_argument("--texture", choices=["rich", "smooth"], default="rich", help="必须与训练集一致，否则 GT 与模型看到的纹理不是一回事")
    ap.add_argument("--passes", default="rgb", help="逗号分隔：rgb,depth,normal,albedo（深度/法线存 .npy，供几何评测）")
    args = ap.parse_args()

    passes = tuple(x.strip() for x in args.passes.split(",") if x.strip())
    bad = [x for x in passes if x not in ("rgb", "depth", "normal", "albedo")]
    if bad:
        raise SystemExit("[错误] 未知 pass：%s" % bad)

    gen = load_generator()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for name in ("depth", "normal", "albedo"):
        if name in passes:
            (out / name).mkdir(parents=True, exist_ok=True)
    target = (0.0, -0.15, 0.0)
    light = (0.6, 1.0, 0.4)

    frames = []
    grid = []
    for i in range(args.views):
        az_deg = 360.0 * i / args.views
        az = math.radians(az_deg)
        phase = 0.5 - 0.5 * math.cos(args.cycles * az)
        radius = args.radius_min + (args.radius_max - args.radius_min) * phase
        base_y = args.camera_y if args.camera_y > 0 else radius * math.sin(args.elevation)
        y = base_y + args.y_jitter * math.sin(3.0 * az)
        pos = np.array([radius * math.cos(az), y, radius * math.sin(az)])
        c2w = gen.look_at(pos, target)
        res = gen.render_pass(args.width, args.height, args.focal, c2w, light, args.texture, passes)
        stem = "eval_" + str(i).zfill(4)
        rel = "images/" + stem + ".png"
        Image.fromarray(res["rgb"]).save(out / rel)
        if "depth" in passes:
            np.save(out / "depth" / (stem + ".npy"), res["depth"])
        if "normal" in passes:
            np.save(out / "normal" / (stem + ".npy"), res["normal"])
        if "albedo" in passes:
            np.save(out / "albedo" / (stem + ".npy"), res["albedo"])
        frames.append({"file_path": rel, "transform_matrix": c2w.tolist()})
        grid.append({"index": i, "file": rel, "azimuth_deg": round(az_deg, 3),
                     "radius": round(radius, 4), "camera_y": round(y, 4)})

    meta = {
        "fl_x": args.focal, "fl_y": args.focal,
        "cx": args.width / 2.0, "cy": args.height / 2.0,
        "w": args.width, "h": args.height,
        "camera_model": "OPENCV",
        "texture": args.texture,
        "passes": list(passes),
        "frames": frames,
        "eval_grid": grid,
    }
    (out / "transforms.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("[evalgrid] %d 个视角 -> %s（passes=%s）" % (args.views, out, ",".join(passes)))
    print("[evalgrid] 方位角 0~360 步长 %.2f deg，半径 %.2f~%.2f，仰角 %.3f rad（y = radius*sin(elev)），抖动 %.2f" % (
        360.0 / args.views, args.radius_min, args.radius_max, args.elevation, args.y_jitter))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())