"""2D 关键点：用 MediaPipe Pose 从每张照片里取 17 个 COCO 关节点。

产物 <data>/keypoints.json：
  { "w":1079, "h":1920, "frames":[ {"file":"0001.jpg", "landmarks":{"nose":[x,y,conf], ...}} ] }
x/y 是**像素坐标**（不是归一化），下游三角化只认像素。

COCO 17 点里 MediaPipe 只直接给 14 个（缺左右耳、脚踝附近的 toe），耳用 7/8 号点近似，
其余缺失的键直接不写——三角化脚本按「两边都有才用」处理。

用法（在 .venv-cv 里跑）：
  .venv-cv/Scripts/python.exe scripts/person-keypoints.py --data data/ns/person2 --limit 8
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# MediaPipe Pose 33 点里的下标 → COCO 17 点名字
MP_TO_COCO = {
    0: "nose",
    2: "left_eye",
    5: "right_eye",
    7: "left_ear",
    8: "right_ear",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None, help="默认 <data>/keypoints.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=".tools/mp/pose_landmarker_heavy.task",
                    help="MediaPipe PoseLandmarker .task 权重（heavy 最准）")
    ap.add_argument("--min-vis", type=float, default=0.5)
    args = ap.parse_args()

    import cv2
    import mediapipe as mp

    data = Path(args.data)
    images = sorted((data / "images").glob("*.jpg")) + sorted((data / "images").glob("*.png"))
    if args.limit:
        images = images[: args.limit]
    out = Path(args.out) if args.out else data / "keypoints.json"

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"找不到模型 {model_path}；先下载 pose_landmarker_heavy.task")
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
    pose = vision.PoseLandmarker.create_from_options(opts)
    frames = []
    meta = None
    for i, path in enumerate(images, 1):
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"[{i}] 读不了 {path.name}")
            continue
        h, w = bgr.shape[:2]
        if meta is None:
            meta = {"w": w, "h": h}
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        lms: dict[str, list[float]] = {}
        if res.pose_landmarks:
            pts = res.pose_landmarks[0]
            for idx, name in MP_TO_COCO.items():
                p = pts[idx]
                if p.visibility < args.min_vis:
                    continue
                lms[name] = [round(p.x * w, 2), round(p.y * h, 2), round(float(p.visibility), 3)]
        frames.append({"file": path.name, "landmarks": lms})
        print(f"[{i}/{len(images)}] {path.name} {len(lms)}/17", flush=True)

    pose.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"w": meta["w"], "h": meta["h"], "frames": frames}, ensure_ascii=False),
        encoding="utf-8",
    )
    hit = sum(1 for f in frames if len(f["landmarks"]) >= 12)
    print(f"done: {len(frames)} frames, {hit} 张拿到 >=12 点 -> {out}")


if __name__ == "__main__":
    main()
