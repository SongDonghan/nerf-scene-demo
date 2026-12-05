#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""人脸比例表：照片 vs 渲染，用同一套 FaceMesh 特征点算无量纲比值。

    .venv/Scripts/python.exe scripts/person-face-metrics.py \
        --photo data/ns/person2/face-landmarks.json \
        --render .tmp/head-render/front.png \
        --yaw data/anny/iou-person2.json --yaw-max 10 \
        --out data/anny/face-proportions.json

为什么要「照片和渲染各算一次」：直接量照片只能得到本人的比例，量渲染只能得到模型的
比例，单看任何一边都不知道差多少；两边用同一个检测器 + 同一组点，差才是几何的差。
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

# FaceMesh 478 点里的语义下标（与 mediapipe canonical 拓扑一致）
IDX = {
    "eye_L_out": 33, "eye_L_in": 133, "eye_R_in": 362, "eye_R_out": 263,
    "nose_tip": 1, "nose_bot": 2, "alar_L": 129, "alar_R": 358,
    "mouth_L": 61, "mouth_R": 291, "lip_up": 13, "lip_low": 14,
    "chin": 152, "forehead": 10, "cheek_L": 234, "cheek_R": 454,
}


def d(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def mid(a, b):
    return (np.asarray(a) + np.asarray(b)) / 2.0


def ratios(pts):
    p = {k: np.asarray(pts[i], np.float64) for k, i in IDX.items()}
    face_w = d(p["cheek_L"], p["cheek_R"])
    face_h = d(p["forehead"], p["chin"])
    eye_mid = mid(p["eye_L_out"], p["eye_R_out"])
    return {
        # 五官之间的相对位置（与尺度、焦距无关）
        "eye_span/face_w": d(p["eye_L_out"], p["eye_R_out"]) / face_w,
        "eye_line/face_h": (p["eye_L_out"][1] + p["eye_R_out"][1]) / 2.0,
        "eye_to_chin/face_h": d(eye_mid, p["chin"]) / face_h,
        "nose_len/face_h": d(p["nose_tip"], p["nose_bot"]) / face_h,
        "nose_w/face_w": d(p["alar_L"], p["alar_R"]) / face_w,
        "mouth_w/face_w": d(p["mouth_L"], p["mouth_R"]) / face_w,
        "mouth_to_chin/face_h": d(mid(p["mouth_L"], p["mouth_R"]), p["chin"]) / face_h,
        "face_wh": face_w / face_h,
    }


def mean_ratios(sets):
    keys = sets[0].keys()
    return {k: float(np.median([s[k] for s in sets])) for k in keys}


def detect_render(path):
    """渲染图直接检一遍，返回 ratios。"""
    tmp = os.path.join(os.path.dirname(os.path.abspath(path)), "_lm.json")
    cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "person-face-landmarks.py"),
           "--image", path, "--out", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise SystemExit("渲染图检不到人脸：%s\n%s" % (path, r.stdout[-800:] + r.stderr[-800:]))
    data = json.loads(open(tmp, encoding="utf-8").read())
    return ratios(data["frames"][0]["landmarks"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", required=True, help="数据集的特征点 json（多帧）")
    ap.add_argument("--render", required=True, help="渲染图 png")
    ap.add_argument("--yaw", help="iou json，用它的 yaw_deg 筛正脸帧")
    ap.add_argument("--yaw-max", type=float, default=10.0)
    ap.add_argument("--out")
    args = ap.parse_args()

    photo = json.loads(open(args.photo, encoding="utf-8").read())
    yaws = []
    if args.yaw and os.path.isfile(args.yaw):
        y = json.loads(open(args.yaw, encoding="utf-8").read())
        yaws = [float(a) for a in y.get("yaw_deg", [])]

    sets = []
    used = []
    for fr in photo["frames"]:
        if yaws:
            idx = fr.get("index")
            if idx is None or idx - 1 >= len(yaws) or abs(yaws[idx - 1]) > args.yaw_max:
                continue
        sets.append(ratios(fr["landmarks"]))
        used.append(fr["file"])
    if not sets:
        # 没有 yaw 数据就退化成全用
        sets = [ratios(fr["landmarks"]) for fr in photo["frames"]]
        used = [fr["file"] for fr in photo["frames"]]
    ph = mean_ratios(sets)
    rd = detect_render(args.render)

    keys = list(ph.keys())
    print("%-22s %10s %10s %9s" % ("指标", "照片", "渲染", "差"))
    rows = []
    for k in keys:
        diff = rd[k] - ph[k]
        print("%-22s %10.4f %10.4f %+9.4f" % (k, ph[k], rd[k], diff))
        rows.append({"metric": k, "photo": ph[k], "render": rd[k], "diff": diff})

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"photo_json": args.photo, "render": args.render,
                       "frames_used": len(sets), "files": used[:20],
                       "yaw_max": args.yaw_max if yaws else None,
                       "rows": rows}, f, ensure_ascii=False, indent=1)
        print("→", args.out)


if __name__ == "__main__":
    main()
