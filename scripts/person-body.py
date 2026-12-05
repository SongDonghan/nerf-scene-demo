#!/usr/bin/env python
"""A4：把衣服厚度当成未知量解出来，再解一次围度。

前面 anny-girth.py 的做法是「固定一层壳（躯干 20 / 手臂 40 / 腿 20 / 头 50 mm），
在 muscle × weight 网格里挑和剪影最像的点」。问题在于剪影是穿羽绒服的：壳薄了，
就只能把体重（weight）顶到 1.0 去填衣服的体积，于是解出来的是「这身羽绒服的围度」，
不是本人的围度（fit-person2-girth.json 自己也写了这句）。

这里把它反过来：让厚度也成为参数。两轮坐标下降——
  1. 固定体型，逐个部位扫厚度，取剪影最像的那个值；
  2. 固定厚度，在 muscle × weight 网格里重解体型（这次壳对了，体重不该再被顶到边界）；
再做一轮，收敛。

输出 data/anny/body-person2.json：
  - thickness_m：照片里这身衣服四段的厚度（米）
  - body：剥掉衣服后的 muscle / weight
  - girth_m：这具裸模的胸 / 腰 / 臀 / 颈 / 大腿 / 小腿 / 上臂围（米）
  - prev：旧口径（壳写死 + weight=1.0）的体型与围度，用来对照

用法
  .venv/Scripts/python.exe scripts/person-body.py --frames 8
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("ANNY_CACHE_DIR", str(Path(".tools/anny-cache").resolve()))
os.environ.setdefault("WARP_CACHE_PATH", str(Path(".tools/warp-cache").resolve()))

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


piou = load_module("person_iou", "person-iou.py")
ppf = load_module("person_posefit", "person-posefit.py")
pgirth = load_module("anny_girth", "anny-girth.py")

REGIONS = ("torso", "arm", "leg", "head")
THICK_STEPS = (0.0, 0.015, 0.03, 0.045, 0.06)
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def mean_proxy(rig, vp, anchor, frames, thickness) -> float:
    """8 帧上的打点代理 IoU。搜索阶段用：比逐面上色快两个数量级，排序够用。"""
    off = ppf.vertex_offsets(rig, thickness) if any(thickness.values()) else np.zeros_like(vp)
    scores = []
    for f in frames:
        v = vp + off
        v = piou.align_to_mask(v, anchor, f["c2w"], f["K"], f["bbox"], iters=3)
        uv, _ = piou.project(f["P"], v)
        scores.append(ppf.proxy_iou(uv, f["mask"], f["h"], f["w"]))
    return float(np.mean(scores))


def mean_full(rig, vp, anchor, frames, thickness, iters=6) -> float:
    """全分辨率剪影 IoU（和评测页那 120 帧同一个口径）。搜索阶段 iters=3 省时间。"""
    off = ppf.vertex_offsets(rig, thickness) if any(thickness.values()) else np.zeros_like(vp)
    scores = []
    for f in frames:
        v = piou.align_to_mask(vp + off, anchor, f["c2w"], f["K"], f["bbox"], iters=iters)
        sil = piou.silhouette(f["P"], v, rig["faces"], f["w"], f["h"])
        scores.append(piou._iou(sil, f["mask"]))
    return float(np.mean(scores))


def sections(mesh, heads, labels):
    idx = {n: i for i, n in enumerate(labels)}

    def loop(z, normal=(0.0, 0.0, 1.0), origin=None, nearest=False):
        """切一平面，取最长闭合环的周长。

        nearest=True 时取「环心离切点最近」的那条——上臂贴着躯干切下去，
        一次会切出「手臂环 + 躯干环」，取最长会拿到 1.2 m 的躯干外沿。
        """
        o = np.asarray(origin if origin is not None else (0.0, 0.0, float(z)), dtype=np.float64)
        sec = mesh.section(plane_origin=o, plane_normal=normal)
        if sec is None:
            return 0.0
        best = 0.0
        best_d = None
        for poly in sec.discrete:
            p = np.asarray(poly)
            if len(p) <= 2:
                continue
            length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            if nearest:
                d = float(np.linalg.norm(p.mean(axis=0) - o))
                if best_d is None or d < best_d:
                    best_d, best = d, length
            else:
                best = max(best, length)
        return best

    z_hip = (heads[idx["upperleg01.L"]][2] + heads[idx["upperleg01.R"]][2]) / 2.0
    z_sho = (heads[idx["upperarm01.L"]][2] + heads[idx["upperarm01.R"]][2]) / 2.0
    z_knee = (heads[idx["lowerleg01.L"]][2] + heads[idx["lowerleg01.R"]][2]) / 2.0
    z_ank = (heads[idx["foot.L"]][2] + heads[idx["foot.R"]][2]) / 2.0

    out = {
        "chest": loop(z_hip + (z_sho - z_hip) * 0.62),
        "waist": loop(z_hip + (z_sho - z_hip) * 0.32),
        "hip": loop(z_hip + 0.02),
        "neck": loop(z_sho + 0.09),
        "thigh": loop((z_hip + z_knee) / 2.0),
        "shin": loop((z_knee + z_ank) / 2.0),
    }
    # 上臂是横着的（静止姿态近 T pose）：切面法线要用骨方向，不能用竖直轴。
    a = heads[idx["upperarm01.L"]]
    b = heads[idx["lowerarm01.L"]]
    d = b - a
    n = float(np.linalg.norm(d))
    if n > 1e-6:
        out["upperarm"] = loop(None, tuple(d / n), tuple((a + b) / 2.0), nearest=True)
    return {k: round(v, 4) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="data/anny/fit-person2.json")
    ap.add_argument("--girth", default="data/anny/fit-person2-girth.json")
    ap.add_argument("--iou", default="data/anny/iou-person2.json")
    ap.add_argument("--data", default="data/ns/person2")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--weight", type=float, default=None,
                    help="已知体重（0–1 的 phenotype 值）时锁死，只解厚度；不给就放开解")
    ap.add_argument("--out", default="data/anny/body-person2.json")
    args = ap.parse_args()

    import cv2
    import torch
    import anny
    import trimesh

    data = ROOT / args.data
    jd = json.loads((data / "joints3d.json").read_text(encoding="utf-8"))
    joints = {k: np.asarray(v, dtype=np.float64) for k, v in jd["joints"].items()}
    cam = piou.load_cameras(data / "transforms.json")

    # 只用没被画框切到的帧：截断帧的 bbox 高度会系统性错标度。
    trunc = set()
    iou_path = ROOT / args.iou
    if iou_path.is_file():
        info = json.loads(iou_path.read_text(encoding="utf-8"))
        # truncated 存的是文件名（"0018.jpg"），不是帧号
        for t in info.get("truncated", []):
            stem = t.get("file") if isinstance(t, dict) else t
            try:
                trunc.add(int(Path(str(stem)).stem))
            except ValueError:
                pass
    names = [n for n in sorted(cam["cams"]) if int(Path(n).stem) not in trunc]
    step = max(1, len(names) // args.frames)
    names = names[::step][: args.frames]

    frames = []
    for name in names:
        mpath = data / "masks" / Path(name).with_suffix(".png").name
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask = (mask > 127).astype(np.uint8) * 255
        bbox = piou.bbox_of(mask)
        if bbox is None:
            continue
        frames.append({
            "name": name,
            "mask": mask,
            "bbox": bbox,
            "P": piou.proj_matrix(cam["cams"][name], cam["K"]),
            "c2w": cam["cams"][name],
            "K": cam["K"],
            "h": cam["h"],
            "w": cam["w"],
        })
    print(f"frames: {len(frames)} ({names[0]} … {names[-1]})")

    report = json.loads((ROOT / args.fit).read_text(encoding="utf-8"))
    base = {k: float(v) for k, v in report["phenotypes"].items()}

    model = anny.Anny(rig="anny", topology="anny", local_changes="none", facial_actions="none")
    model.eval()
    cache = {}

    def rig_for(muscle: float, weight: float) -> dict:
        key = (round(muscle, 3), round(weight, 3))
        if key not in cache:
            kw = dict(base)
            kw["muscle"] = float(muscle)
            kw["weight"] = float(weight)
            cache[key] = pgirth.build_rig(model, kw)
        return cache[key]

    def posed(rig):
        vp, _, diag = piou.pose_mesh(rig, joints)
        anchor = (diag["posed_heads"][diag["idx"]["upperleg01.L"]]
                  + diag["posed_heads"][diag["idx"]["upperleg01.R"]]) / 2.0
        return vp, anchor

    # 起点沿用旧口径（fit-person2-girth.json 挑的点，壳写死那一套）。
    old_choice = {"muscle": 0.2, "weight": 1.0}
    gp = ROOT / args.girth
    if gp.is_file():
        g = json.loads(gp.read_text(encoding="utf-8")).get("chosen") or {}
        old_choice = {"muscle": float(g.get("muscle", 0.2)), "weight": float(g.get("weight", 1.0))}
    old_thick = dict(ppf.DEFAULT_THICKNESS)

    curr = {"muscle": old_choice["muscle"],
            "weight": args.weight if args.weight is not None else old_choice["weight"]}
    thick = {k: old_thick[k] for k in REGIONS}

    for rnd in range(1, args.rounds + 1):
        print(f"round {rnd}: thickness")
        for region in REGIONS:
            best = None
            for t in THICK_STEPS:
                trial = dict(thick)
                trial[region] = t
                rig = rig_for(curr["muscle"], curr["weight"])
                vp, anchor = posed(rig)
                # 打点代理对「往外扩一点」这件事偏保守（点一多漏到 mask 外就掉分），
                # 厚度这种小量必须用真剪影排，否则永远选最薄的 0 mm。
                s = mean_full(rig, vp, anchor, frames, trial, iters=3)
                if best is None or s > best[0]:
                    best = (s, t)
            thick[region] = best[1]
            print(f"  {region}: {best[1]*1000:.0f} mm (proxy IoU {best[0]:.4f})")

        print(f"round {rnd}: muscle × weight")
        best = None
        weights = [float(args.weight)] if args.weight is not None else list(GRID)
        for muscle, weight in itertools.product(GRID, weights):
            rig = rig_for(muscle, weight)
            vp, anchor = posed(rig)
            s = mean_full(rig, vp, anchor, frames, thick, iters=3)
            if best is None or s > best[0]:
                best = (s, muscle, weight)
        curr = {"muscle": best[1], "weight": best[2]}
        print(f"  muscle={best[1]} weight={best[2]} (proxy IoU {best[0]:.4f})")

    rig = rig_for(curr["muscle"], curr["weight"])
    vp, anchor = posed(rig)
    full = mean_full(rig, vp, anchor, frames, thick)
    print(f"final full-res IoU {full:.4f}  thickness {thick}")

    prev_rig = rig_for(old_choice["muscle"], old_choice["weight"])
    prev_vp, prev_anchor = posed(prev_rig)
    prev_iou = mean_full(prev_rig, prev_vp, prev_anchor, frames, old_thick)
    print(f"prev (shell 20/40/20/50, weight 1.0) full-res IoU on same frames: {prev_iou:.4f}")
    # 可辨识性：剪影 IoU 对「壳有多厚」和「人有多壮」分别有多敏感。
    # 上一轮的结果已经露了底——躯干厚度被解成 0 mm、weight 顶在 1.0，
    # 说明这两件事在剪影里是互相替代的：壳厚一点 ≈ 人壮一点。
    # 所以这里不去假装解出唯一答案，而是量出敏感度、再给出噪声带内的围度区间。
    def iou_at(thick_t, weight_w, iters=3):
        rig_t = rig_for(curr["muscle"], weight_w)
        vp_t, anchor_t = posed(rig_t)
        return mean_full(rig_t, vp_t, anchor_t, frames, {k: thick_t for k in REGIONS}, iters=iters)

    sens_t = [(t, round(iou_at(t, curr["weight"]), 4)) for t in THICK_STEPS]
    sens_w = [(w, round(iou_at(thick["torso"], w), 4)) for w in GRID]
    print("sensitivity thickness:", sens_t)
    print("sensitivity weight:", sens_w)

    band = []
    for t, w in itertools.product((0.0, 0.02, 0.04, 0.06), (0.5, 0.75, 1.0)):
        s = iou_at(t, w)
        rig_t = rig_for(curr["muscle"], w)
        g = sections(trimesh.Trimesh(rig_t["verts"], rig_t["faces"], process=False),
                     rig_t["heads"], rig_t["labels"])
        band.append({"thickness": t, "weight": w, "iou": round(s, 4), "girth": g})
        print(f"  band t={t*1000:.0f}mm w={w}: {s:.4f}")
    band.sort(key=lambda x: -x["iou"])
    cut = band[0]["iou"] - 0.01  # 剪影 IoU 的帧间噪声量级
    keep = [b for b in band if b["iou"] >= cut]
    girth_band = {}
    for part in band[0]["girth"]:
        vals = [b["girth"][part] for b in keep if part in b["girth"]]
        girth_band[part] = [round(min(vals), 4), round(max(vals), 4)] if vals else None

    out = {
        "source_fit": args.fit,
        "weight_locked": args.weight,
        "sensitivity": {"thickness": sens_t, "weight": sens_w},
        "band": band,
        "girth_band": girth_band,
        "frames": len(frames),
        "chosen": {
            "muscle": curr["muscle"],
            "weight": curr["weight"],
            "thickness_m": {k: round(v, 4) for k, v in thick.items()},
            "iou": round(full, 4),
        },
        "prev": {
            "muscle": old_choice["muscle"],
            "weight": old_choice["weight"],
            "thickness_m": {k: round(v, 4) for k, v in old_thick.items()},
            "iou": round(prev_iou, 4),
            "girth_m": sections(trimesh.Trimesh(prev_rig["verts"], prev_rig["faces"], process=False),
                                prev_rig["heads"], prev_rig["labels"]),
        },
        "girth_m": sections(trimesh.Trimesh(rig["verts"], rig["faces"], process=False),
                            rig["heads"], rig["labels"]),
        "note": ("壳（衣服厚度）和体型一起解：厚度按部位逐个扫、muscle/weight 用剪影重解。"
                 "girth_m 是这具裸模的实测围长，不带衣服。"
                 "sensitivity/girth_band 是诚实性检查：剪影对体型的敏感度远大于对厚度的，"
                 "放开解会把衣服厚度算进身体（躯干壳 0 mm、weight 顶到 1.0）；"
                 "--weight 把体型钉住后才解得出羽绒服量级的厚度与本人围度。"),
    }
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", path)


if __name__ == "__main__":
    main()
