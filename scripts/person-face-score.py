#!/usr/bin/env python
"""A3：给「像不像」一个数。照片正脸 vs three.js 渲染出来的贴图头，各取一次人脸嵌入算余弦。

为什么不是 insightface/ArcFace：本机 .venv 没有 pip、也没有 onnxruntime，装 insightface 要拉 280 MB
的 buffalo 包还得编译；OpenCV 自带的 SFace（face_recognition_sface_2021dec.onnx，37 MB）是同一个
思路（CNN 人脸嵌入 + 余弦），阈值也是官方给的，所以用它先把口径立起来。
"""
import argparse
import io
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

YUNET = os.path.join(ROOT, 'data', 'models', 'yunet.onnx')
SFACE = os.path.join(ROOT, 'data', 'models', 'sface.onnx')
# OpenCV 官方口径：同一人阈值 0.363，不同人典型 0.0~0.3
SAME_PERSON = 0.363


def read_img(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit('读不到图片: ' + path)
    return img


def detect(detector, img):
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(img)
    if faces is None or len(faces) == 0:
        return None
    # 取最大的那张脸
    areas = faces[:, 2] * faces[:, 3]
    return faces[int(np.argmax(areas))]


def embed(detector, rec, img):
    """检最大脸 -> 对齐 -> 128 维嵌入；检不到返回 None。"""
    face = detect(detector, img)
    if face is None:
        return None
    return rec.feature(rec.alignCrop(img, face))


def cosine(rec, a, b):
    return round(float(rec.match(a, b, cv2.FaceRecognizerSF_FR_COSINE)), 4)


def texture_bound(detector, rec, photo, atlas_path, strip=48):
    """贴图自身的天花板：把图集里那块脸缩回照片尺寸，再和照片比。

    这一项说明「贴图管线」本身有没有把本人弄丢；如果它高而渲染低，
    掉分就全在网格头形上，不在贴图分辨率或对齐。
    """
    if not os.path.exists(atlas_path):
        return None
    atlas = cv2.imread(atlas_path, cv2.IMREAD_COLOR)
    if atlas is None or atlas.shape[1] <= strip:
        return None
    region = cv2.resize(atlas[:, strip:], (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_AREA)
    a, b = embed(detector, rec, photo), embed(detector, rec, region)
    return None if a is None or b is None else cosine(rec, a, b)


def calibration(detector, rec, photo):
    """指标灵敏度：把照片自己折腾一遍再自比，看降到多少。

    用来判断 0.25 到底多差 —— 缩成 120 px 的脸还有 0.60，0.25 就远在它下面。
    """
    base = embed(detector, rec, photo)
    if base is None:
        return {}
    h, w = photo.shape[:2]
    small = cv2.resize(cv2.resize(photo, (120, int(round(120 * h / float(w)))), interpolation=cv2.INTER_AREA),
                       (w, h), interpolation=cv2.INTER_LINEAR)
    blur = cv2.GaussianBlur(photo, (0, 0), 2.0)
    gamma = np.clip(((photo / 255.0) ** 0.7) * 255.0, 0, 255).astype(np.uint8)
    out = {}
    for key, img in (('thumb_120px', small), ('blur_sigma2', blur), ('gamma_0.7', gamma)):
        f = embed(detector, rec, img)
        if f is not None:
            out[key] = cosine(rec, base, f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--photo', default=os.path.join(ROOT, 'data', 'ns', 'person2', 'images', '0001.jpg'))
    ap.add_argument('--render', default=os.path.join(ROOT, '.tmp', 'head-render.png'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data', 'anny', 'face-score.json'))
    ap.add_argument('--atlas', default=os.path.join(ROOT, 'data', 'anny', 'face-atlas.png'))
    ap.add_argument('--save-crops', default=os.path.join(ROOT, 'data', 'anny', 'face-crops'))
    args = ap.parse_args()

    for p in (YUNET, SFACE):
        if not os.path.exists(p):
            raise SystemExit('缺模型: ' + p + '（跑 .tmp/dl_models.py 下载）')

    det = cv2.FaceDetectorYN.create(YUNET, '', (320, 320), 0.6, 0.3, 5000)
    rec = cv2.FaceRecognizerSF.create(SFACE, '')

    out = {'same_person_threshold': SAME_PERSON, 'engine': 'opencv-sface-2021dec'}
    feats = {}
    for key, path in (('photo', args.photo), ('render', args.render)):
        img = read_img(path)
        face = detect(det, img)
        if face is None:
            out[key] = {'face': None, 'error': '没检到人脸'}
            continue
        aligned = rec.alignCrop(img, face)
        feat = rec.feature(aligned)
        feats[key] = feat
        x, y, w, h = [int(round(v)) for v in face[:4]]
        out[key] = {
            'file': os.path.relpath(path, ROOT).replace('\\', '/'),
            'face_px': [x, y, w, h],
            'face_h_ratio': round(h / float(img.shape[0]), 4),
            'detect_score': round(float(face[14]), 4),
            'landmarks': [[round(float(face[4 + 2 * i]), 1), round(float(face[5 + 2 * i]), 1)] for i in range(5)],
        }
        if args.save_crops:
            os.makedirs(args.save_crops, exist_ok=True)
            crop = img[max(0, y):y + h, max(0, x):x + w]
            cv2.imwrite(os.path.join(args.save_crops, key + '-face.png'), crop)
            cv2.imwrite(os.path.join(args.save_crops, key + '-aligned.png'), aligned)

    # 口径对齐：把渲染图缩放到「脸宽 = 照片脸宽」再比。
    # 同一张渲染图，脸宽 85~430 px 时余弦会从 0.31 摆到 0.38（见 .tmp/scale_score.py），
    # 不锁脸宽就没法跨版本比。
    if 'photo' in feats and 'render' in feats:
        pw = float(out['photo']['face_px'][2])
        rw = float(out['render']['face_px'][2])
        rf = read_img(args.render)
        h0, w0 = rf.shape[:2]
        sc = pw / max(rw, 1e-6)
        big = cv2.resize(rf, (max(1, int(round(w0 * sc))), max(1, int(round(h0 * sc)))),
                         interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        fbig = detect(det, big)
        if fbig is not None:
            out['matched'] = {
                'face_px': [int(round(v)) for v in fbig[:4]],
                'scale': round(sc, 4),
                'cosine': cosine(rec, feats['photo'], rec.feature(rec.alignCrop(big, fbig))),
            }
            if args.save_crops:
                x, y, w, h = [int(round(v)) for v in fbig[:4]]
                cv2.imwrite(os.path.join(args.save_crops, 'render-matched-face.png'),
                            big[max(0, y):y + h, max(0, x):x + w])

    if 'photo' in feats and 'render' in feats:
        cos = float(rec.match(feats['photo'], feats['render'], cv2.FaceRecognizerSF_FR_COSINE))
        out['cosine'] = round(cos, 4)
        out['verdict'] = '同一人' if cos >= SAME_PERSON else '不像同一人'
        # 辅助口径：5 点相对位置（以两眼间距归一）的平均偏差，单位是眼距
        lp = np.array(out['photo']['landmarks'], dtype=np.float64)
        lr = np.array(out['render']['landmarks'], dtype=np.float64)
        iod_p = np.linalg.norm(lp[0] - lp[1])
        iod_r = np.linalg.norm(lr[0] - lr[1])
        if iod_p > 1e-6 and iod_r > 1e-6:
            shape_p = (lp - lp[0]) / iod_p
            shape_r = (lr - lr[0]) / iod_r
            out['landmark_rmse_iod'] = round(float(np.sqrt(((shape_p - shape_r) ** 2).sum(axis=1).mean())), 4)
    else:
        out['cosine'] = None

    # 把「天花板」和「灵敏度」一起写进去，读 JSON 的人不用再跑一遍脚本
    photo_img = read_img(args.photo)
    out['texture_bound'] = texture_bound(det, rec, photo_img, args.atlas)
    out['calib'] = calibration(det, rec, photo_img)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with io.open(args.out, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
