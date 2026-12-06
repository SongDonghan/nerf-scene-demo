"""从一段「绕头旋转」的视频里抽帧，并按人脸框生成头部椭圆 mask。

为什么需要：人脸只占整帧一小块，直接丢给 COLMAP，教室背景（桌椅、门、灯）会抢走
大部分特征点；把人脸周围一块椭圆留住、其余抹掉，稀疏重建才会集中到头上。

用法：
  .venv/Scripts/python.exe scripts/head-frames.py --video x.mp4 --out data/ns/head1 --every 5 --limit 8
产物：
  <out>/images/NNNN.jpg     抽出来的帧（原分辨率）
  <out>/masks/NNNN.png      头部椭圆 mask（255 = 头）
  <out>/faces.json          每帧的人脸框与 mask 参数（调试、复核用）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=5, help="每 N 帧取一张")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mask-inflate", type=float, default=1.72, help="椭圆半轴 = 人脸框半高 × 该倍数")
    ap.add_argument("--min-confidence", type=float, default=0.5)
    ap.add_argument("--max-miss", type=int, default=12, help="连续检测不到人脸时最多沿用旧框几帧")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parent.parent
    yunet = root / "data" / "models" / "yunet.onnx"
    if not yunet.exists():
        raise SystemExit("找不到人脸模型：%s" % yunet)
    detector = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), 0.6, 0.3, 5000)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit("打不开视频：%s" % args.video)
    idx = 0
    kept = 0
    last = None
    miss = 0
    meta = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.every == 0:
            h, w = frame.shape[:2]
            detector.setInputSize((w, h))
            ok2, faces = detector.detect(frame)
            # 转到后脑时检测不到人脸：沿用上一个已知框（镜头是连续绕行，头的位置变化很小），
            # 否则后脑那一段会整段丢帧，重建就只覆盖了正面
            if ok2 and faces is not None and len(faces):
                faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                fx, fy, fw, fh = [float(v) for v in faces[0][:4]]
                last = (fx + fw * 0.5, fy + fh * 0.38, fw, fh)
                miss = 0
            else:
                if last is None or miss > args.max_miss:
                    idx += 1
                    continue
                miss += 1
            cx, cy, fw, fh = last
            # 椭圆中心略上移：头发往上长，脖子底下少留一点
            cy = fy + fh * 0.38
            # 椭圆：横向稍微宽一点，纵向多留头发与脖子
            rx = fh * args.mask_inflate * 1.15
            ry = fh * args.mask_inflate
            m = np.zeros((h, w), np.uint8)
            cv2.ellipse(m, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, 255, -1)
            name = "%04d" % kept
            cv2.imwrite(str(out / "images" / (name + ".jpg")), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / "masks" / (name + ".png")), m)
            meta.append({"name": name, "frame": idx, "face": [round(cx, 1), round(cy, 1), round(fw, 1), round(fh, 1)]})
            kept += 1
            if args.limit and kept >= args.limit:
                break
        idx += 1
    cap.release()
    (out / "faces.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("抽帧 %d 张 -> %s" % (kept, out))
    if meta:
        fh = np.mean([m["face"][3] for m in meta])
        print("人脸框高均值 %.0f px（原图宽 %d）" % (fh, w))


main()
