"""按 person2 的量测把人捏出来：用骨段长拟合 Anny 的 phenotype 参数。

输入
  data/ns/person2/joints3d.json  —— person-triangulate.py 的米制同侧骨段长 + 身高

为什么只拟合骨段：段长与姿态无关（Anny 的静止姿势是 A-pose、人是站着），
所以「三角化出来的段长」和「Anny 默认体型回推进同一套 COCO 关键点的段长」可以直接比。
轮廓 IoU 是给人看的验收指标，不进目标函数（静止姿势不同，轮廓天然对不上）。

输出
  data/anny/fit-person2.json —— phenotypes（anny 骨架 6 个，各 0–1）+ 段长对照 + 身高

用法
  TMP=/工作区/.tmp/tmp .venv/Scripts/python.exe scripts/anny-fit.py
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

# 实际可用的标签以 model.phenotype_labels 为准：anny 骨架上只有这 6 个
# （cupsize/firmness/african/asian/caucasian 是 soma 才有的）。
PHENOTYPES = ["gender", "age", "muscle", "weight", "height", "proportions"]

# 与 person-triangulate.py 完全同一套定义（顶点对 → 段名）
SEGMENTS = {
    "shoulder_width": ("left_shoulder", "right_shoulder"),
    "hip_width": ("left_hip", "right_hip"),
    "thigh_L": ("left_hip", "left_knee"),
    "thigh_R": ("right_hip", "right_knee"),
    "shin_L": ("left_knee", "left_ankle"),
    "shin_R": ("right_knee", "right_ankle"),
    "upperarm_L": ("left_shoulder", "left_elbow"),
    "upperarm_R": ("right_shoulder", "right_elbow"),
    "forearm_L": ("left_elbow", "left_wrist"),
    "forearm_R": ("right_elbow", "right_wrist"),
}
WEIGHTS = {
    "shoulder_width": 1.0, "hip_width": 0.5, "thigh_L": 1.0, "thigh_R": 1.0,
    "shin_L": 1.0, "shin_R": 1.0, "upperarm_L": 1.0, "upperarm_R": 1.0,
    "forearm_L": 1.0, "forearm_R": 1.0,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--joints", default="data/ns/person2/joints3d.json")
    ap.add_argument("--out", default="data/anny/fit-person2.json")
    ap.add_argument("--height-weight", type=float, default=0.5)
    ap.add_argument("--prior", type=float, default=0.04, help="把参数往 0.5 拉的强度")
    ap.add_argument("--max-nfev", type=int, default=400)
    ap.add_argument("--gender-max", type=float, default=0.4,
                    help="性别参数上限。照片是男性；MediaPipe 的肩/髋点落在关节中心，"
                         "量出来的肩宽偏窄会把 gender 往女性方向推，所以卡一个上界。")
    args = ap.parse_args()

    os.environ.setdefault("ANNY_CACHE_DIR", str(Path(".tools/anny-cache").resolve()))
    os.environ.setdefault("WARP_CACHE_PATH", str(Path(".tools/warp-cache").resolve()))

    import torch
    from scipy.optimize import least_squares

    import anny

    j = json.loads(Path(args.joints).read_text(encoding="utf-8"))
    seg_t = {k: float(v) for k, v in j["segments_m"].items() if v}
    height_t = float(j.get("height_m") or 0.0)
    torso_t = j["segments_m"].get("torso")
    if torso_t:
        seg_t["torso"] = float(torso_t)

    model = anny.Anny(rig="anny", topology="anny", local_changes="none", facial_actions="none")
    model.eval()
    reg = anny.KeypointsRegressor.coco(model)
    anthro = anny.Anthropometry(model)

    labels_ph = list(model.phenotype_labels)
    # muscle/weight 只管围度（骨段长几乎不动），只靠长度拟合会把它们顶到边界，
    # 反而把人捏胖。围度要靠轮廓量，所以这里先钉在 0.5，等 mask 那一版再放开。
    pinned = {"muscle": 0.5, "weight": 0.5}
    active = [n for n in labels_ph if n not in pinned]
    fixed = {n: v for n, v in pinned.items() if n in labels_ph}
    print("pinned:", fixed, "| optimising:", active)

    def measure(theta: np.ndarray) -> tuple[dict, float]:
        kw = dict(fixed)
        kw.update({name: float(v) for name, v in zip(active, theta)})
        with torch.no_grad():
            out = model(phenotype_kwargs=kw)
            kp = reg.forward(out)[0].detach().cpu().numpy()
            labels = list(reg.labels)
            pts = {name: kp[i] for i, name in enumerate(labels)}
            seg = {}
            for name, (a, b) in SEGMENTS.items():
                seg[name] = float(np.linalg.norm(pts[a] - pts[b]))
            s = (pts["left_shoulder"] + pts["right_shoulder"]) / 2
            h = (pts["left_hip"] + pts["right_hip"]) / 2
            seg["torso"] = float(np.linalg.norm(s - h))
            hgt = float(anthro.height(out["rest_vertices"]))
        return seg, hgt

    names = [n for n in SEGMENTS if n in seg_t] + (["torso"] if "torso" in seg_t else [])

    def residual(theta: np.ndarray) -> np.ndarray:
        seg, hgt = measure(theta)
        r = [WEIGHTS.get(n, 1.0) * (seg[n] - seg_t[n]) / seg_t[n] for n in names]
        if height_t:
            r.append(args.height_weight * (hgt - height_t) / height_t)
        r.extend(args.prior * (np.asarray(theta) - 0.5))
        return np.asarray(r)

    ub = np.ones(len(active))
    if "gender" in active:
        ub[active.index("gender")] = args.gender_max
    theta0 = np.minimum(np.full(len(active), 0.5), ub * 0.999)
    res = least_squares(
        residual, theta0, bounds=(np.zeros(len(active)), ub),
        xtol=1e-4, ftol=1e-4, max_nfev=args.max_nfev, diff_step=1e-3,
    )
    theta = np.clip(res.x, 0.0, ub)
    seg_m, height_m = measure(theta)

    rms = float(np.sqrt(np.mean([((seg_m[n] - seg_t[n]) / seg_t[n]) ** 2 for n in names])))
    full = dict(fixed)
    full.update({name: float(v) for name, v in zip(active, theta)})
    report = {
        "source": args.joints,
        "phenotypes": {name: round(float(full[name]), 4) for name in labels_ph},
        "pinned": fixed,
        "segments_target_m": {n: round(seg_t[n], 4) for n in names},
        "segments_model_m": {n: round(seg_m[n], 4) for n in names},
        "height_target_m": round(height_t, 4),
        "height_model_m": round(height_m, 4),
        "rel_rms": round(rms, 4),
        "rel_error": {n: round((seg_m[n] - seg_t[n]) / seg_t[n], 4) for n in names},
        "opt": {"cost": float(res.cost), "nfev": int(res.nfev), "status": int(res.status)},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print("phenotypes:", report["phenotypes"])
    print("rel rms:", report["rel_rms"], " height:", round(height_m, 3), "vs", round(height_t, 3))
    for n in names:
        print(f"  {n:15s} {seg_t[n]:.3f} -> {seg_m[n]:.3f}  ({(seg_m[n]-seg_t[n])/seg_t[n]*100:+.1f}%)")
    print("->", out)


if __name__ == "__main__":
    main()
