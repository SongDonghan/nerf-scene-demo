#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把一个带贴图的头部网格渲染成 PNG（正交、头灯），给特征点比对用。

    .venv/Scripts/python.exe scripts/render-head.py \
        --rig data/anny/person2/rig-hair.npz \
        --uv  data/anny/person2/face-uv.npz \
        --atlas data/anny/person2/face-atlas.png \
        --out .tmp/head-render/front.png --yaw 0 --size 512x640

为什么不用浏览器：CDP 截 WebGL 会超时，three.js 一帧的取景不可复现；
这里只用 numpy 做 z-buffer + 双线性采样图集，同一份输入永远出同一张图。
"""
import argparse
import numpy as np
import cv2


def load_rest(rig_path):
    d = np.load(rig_path)
    v = d["vertices"] if "vertices" in d else d["verts"]
    return v.astype(np.float64)


def rasterize(v2, depth, uv2, faces, w, h, atlas, flat_tri=None, flat_col=None):
    img = np.zeros((h, w, 3), np.float64)
    zbuf = np.full((h, w), 1e9)
    ah, aw = atlas.shape[:2]
    for fi, tri in enumerate(faces):
        p = v2[tri]
        x0, y0 = p.min(0)
        x1, y1 = p.max(0)
        if x1 < 0 or y1 < 0 or x0 > w - 1 or y0 > h - 1:
            continue
        xs = np.arange(max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), w - 1) + 1)
        ys = np.arange(max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), h - 1) + 1)
        if xs.size == 0 or ys.size == 0:
            continue
        X, Y = np.meshgrid(xs, ys)
        ax, ay = p[0]
        bx, by = p[1]
        cx, cy = p[2]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        l1 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / den
        l2 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / den
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        if not inside.any():
            continue
        z = l1 * depth[tri[0]] + l2 * depth[tri[1]] + l3 * depth[tri[2]]
        yy, xx = np.nonzero(inside)
        zz = z[yy, xx]
        keep = zz < zbuf[ys[yy], xs[xx]]
        if not keep.any():
            continue
        yy, xx, zz = yy[keep], xx[keep], zz[keep]
        zbuf[ys[yy], xs[xx]] = zz
        u = l1[yy, xx] * uv2[tri[0], 0] + l2[yy, xx] * uv2[tri[1], 0] + l3[yy, xx] * uv2[tri[2], 0]
        v = l1[yy, xx] * uv2[tri[0], 1] + l2[yy, xx] * uv2[tri[1], 1] + l3[yy, xx] * uv2[tri[2], 1]
        # atlas 采样（最近邻足够：图集是逐 texel 烘焙的）
        tx = np.clip((u * aw).astype(int), 0, aw - 1)
        ty = np.clip(((1 - v) * ah).astype(int), 0, ah - 1)
        img[ys[yy], xs[xx]] = atlas[ty, tx]
        if flat_tri is not None and flat_tri[fi]:
            img[ys[yy], xs[xx]] = flat_col
    return img, zbuf


def shade(img, zbuf, mask):
    # 用 z 梯度做一个假法线的头灯，避免整张脸是同一亮度
    gx = cv2.Sobel(zbuf * mask, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(zbuf * mask, cv2.CV_64F, 0, 1, ksize=3)
    n = np.stack([-gx, -gy, np.full_like(gx, 0.02)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    lam = np.clip(n[..., 0] * 0.25 + n[..., 1] * -0.35 + n[..., 2] * 0.9, 0.55, 1.0)
    out = img * lam[..., None]
    out[mask == 0] = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", required=True)
    ap.add_argument("--uv", required=True)
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yaw", type=float, default=0.0, help="绕竖直轴转，度；正数把脸转向右边")
    ap.add_argument("--pitch", type=float, default=0.0)
    ap.add_argument("--size", default="512x640")
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--bg", type=float, default=0.0)
    ap.add_argument("--flat", action="store_true", help="不贴图，只用肤色 + 假法线，用来看几何")
    ap.add_argument("--hair-flat", action="store_true", help="头发三角面用纯色（替代贴图），验证「头发独立材质」的效果")
    args = ap.parse_args()

    w, h = [int(x) for x in args.size.lower().split("x")]
    verts = load_rest(args.rig)
    d = np.load(args.uv)
    uv = d["uv"].astype(np.float64)
    faces = d["faces"].astype(np.int32)
    atlas = cv2.imread(args.atlas).astype(np.float64)
    if atlas is None:
        raise SystemExit("读不到 atlas: %s" % args.atlas)

    # 只渲染头附近，取 head/hair 顶点包围盒
    sel = np.zeros(len(verts), bool)
    if "head" in d:
        sel |= d["head"].astype(bool)
    if "hair" in d:
        sel |= d["hair"].astype(bool)
    if sel.sum() < 100:
        sel[:] = True
    c = verts[sel].mean(0)
    r = np.abs(verts[sel] - c).max()

    # 网格坐标：x 左右、y 前后（脸朝 -y）、z 朝上
    t = np.radians(args.yaw)
    Rz = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    p = np.radians(args.pitch)
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    v = (verts - c) @ Rz.T @ Rx.T

    # 实测网格是「脸朝 +y」（渲染出来是后脑就说明反了）：相机在 +y 侧看 -y，
    # 屏幕 x 取 -世界 x（保持右手系，脸不会被镜像），屏幕 y = 世界 z，深度 = 世界 y
    scale = (min(w, h) * 0.5 * args.zoom) / r
    v2 = np.stack([w * 0.5 - v[:, 0] * scale, h * 0.5 - v[:, 2] * scale], -1)
    depth = v[:, 1]

    flat_tri = None
    flat_col = None
    if args.hair_flat and "hair" in d:
        hm = d["hair"].astype(bool)
        flat_tri = hm[faces].all(axis=1)
        strip = 48
        hairband = atlas[:, strip + 768:strip + 768 + strip] if atlas.shape[1] > strip + 768 + 8 else None
        flat_col = hairband.reshape(-1, 3).mean(axis=0) if hairband is not None else np.array([80.0, 74.0, 56.0])
    img, zbuf = rasterize(v2, depth, uv, faces, w, h, atlas, flat_tri, flat_col)
    if args.flat:
        img[:] = np.array([158.0, 173.0, 198.0])
    mask = (zbuf < 1e8).astype(np.float64)
    out = shade(img, zbuf, mask)
    out[mask == 0] = args.bg * 255
    out = np.clip(out, 0, 255).astype(np.uint8)
    import os
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out, out)
    print("wrote", args.out, "coverage %.3f" % mask.mean())


if __name__ == "__main__":
    main()
