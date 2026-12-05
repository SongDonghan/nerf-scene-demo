#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用 MediaPipe FaceMesh 抽人脸特征点（468 点 + 虹膜）。

照片里脸只有 ~116 px 宽，直接丢整帧给 FaceMesh 检不稳，所以先用
keypoints.json 里的眼/耳/鼻做一次裁剪（3 倍眼距的框），在裁剪图上检，
再映射回整帧像素坐标。

    # 单图
    .venv/Scripts/python.exe scripts/person-face-landmarks.py --image a.jpg --out l.json
    # 整个数据集（多帧，用于三角化）
    .venv/Scripts/python.exe scripts/person-face-landmarks.py --data data/ns/person2 \
        --out data/ns/person2/face-landmarks.json --frames 1,6,11
"""
import argparse
import json
import os
import sys

import numpy as np
import cv2

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
except Exception as e:  # pragma: no cover
    raise SystemExit("需要 mediapipe：uv pip install --no-deps mediapipe flatbuffers（%s）" % e)

sys.stdout.reconfigure(encoding="utf-8")

MODEL = str(__import__("pathlib").Path(__file__).resolve().parent.parent /
            "data" / "models" / "face_landmarker.task")


def face_mesh():
    """mediapipe 1.x 只有 Tasks API（没有 solutions.face_mesh），要一个 .task 模型。"""
    if not os.path.isfile(MODEL):
        raise SystemExit("缺模型：%s（从 mediapipe-models 下 face_landmarker.task）" % MODEL)
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.2,
        min_face_presence_confidence=0.2,
    )
    return vision.FaceLandmarker.create_from_options(opts)


def crop_box(eyes, nose, ears, w, h, k=3.2):
    pts = np.array([eyes[0], eyes[1], nose, ears[0], ears[1]], np.float64)
    c = pts.mean(0)
    iod = np.linalg.norm(np.array(eyes[0]) - np.array(eyes[1]))
    half = max(iod * k, 40.0)
    x0 = int(max(0, c[0] - half))
    x1 = int(min(w - 1, c[0] + half))
    y0 = int(max(0, c[1] - half * 1.2))
    y1 = int(min(h - 1, c[1] + half * 1.4))
    return x0, y0, x1, y1


def detect(img, box=None, mesh=None):
    h, w = img.shape[:2]
    if box is None:
        box = (0, 0, w - 1, h - 1)
    x0, y0, x1, y1 = box
    crop = img[y0:y1 + 1, x0:x1 + 1]
    if crop.size == 0:
        return None, box
    rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    res = mesh.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return None, box
    lm = res.face_landmarks[0]
    pts = np.array([[p.x * crop.shape[1] + x0, p.y * crop.shape[0] + y0] for p in lm], np.float64)
    return pts, box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="", help="逗号分隔的帧号（1 起）；空=全部")
    ap.add_argument("--k", type=float, default=3.2, help="裁剪框半径 = k × 眼距")
    args = ap.parse_args()

    mesh = face_mesh()
    out = {"engine": "mediapipe-facemesh-478", "frames": []}

    if args.image:
        img = cv2.imread(args.image)
        pts, box = detect(img, None, mesh)
        if pts is None:
            raise SystemExit("没检出人脸: %s" % args.image)
        out["frames"].append({"file": os.path.basename(args.image), "box": list(box),
                               "landmarks": pts.tolist()})
    else:
        kp = json.loads(open(os.path.join(args.data, "keypoints.json"), encoding="utf-8").read())
        w, h = kp["w"], kp["h"]
        want = {int(x) for x in args.frames.split(",") if x.strip()}
        for i, fr in enumerate(kp["frames"], 1):
            if want and i not in want:
                continue
            lm = fr.get("landmarks") or {}
            need = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
            if not all(k in lm for k in need):
                continue
            box = crop_box([lm["left_eye"][:2], lm["right_eye"][:2]], lm["nose"][:2],
                           [lm["left_ear"][:2], lm["right_ear"][:2]], w, h, args.k)
            path = os.path.join(args.data, "images", fr["file"])
            img = cv2.imread(path)
            if img is None:
                continue
            pts, used = detect(img, box, mesh)
            if pts is None:
                continue
            out["frames"].append({"file": fr["file"], "index": i, "box": list(used),
                                  "landmarks": pts.tolist()})
            if len(out["frames"]) % 10 == 0:
                print("  %d 帧" % len(out["frames"]), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("检出 %d 帧 → %s" % (len(out["frames"]), args.out))


if __name__ == "__main__":
    main()
