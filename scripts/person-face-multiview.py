# -*- coding: utf-8 -*-
"""把头部贴图升级成「多视角烘焙」：正面仍用照片，侧面/耳朵/后脑用多帧里可见到的真实颜色。

UV 布局完全不变（沿用 person-face-tex.py 的逐顶点 UV），只重写图集里头部三角形覆盖到的像素，
所以 GUI / Blender / three.js 那条链路一行都不用改。
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, fn):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / fn)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


piou = load_module("piou", "person-iou.py")
pf = load_module("pf", "person-posefit.py")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ns/person2")
    ap.add_argument("--rig", default="data/anny/person2/rig-hair.npz")
    ap.add_argument("--uv", default="data/anny/person2/face-uv.npz")
    ap.add_argument("--atlas", default="data/anny/person2/face-atlas.png")
    ap.add_argument("--out", default="data/anny/person2/face-atlas-mv.png")
    ap.add_argument("--strip", type=int, default=48)
    ap.add_argument("--tex-width", type=int, default=768)
    ap.add_argument("--views", type=int, default=30, help="抽多少帧参与烘焙")
    ap.add_argument("--photo-cut", type=float, default=0.55,
                    help="照片法向前景度高于它的纹素保留照片，其余用多视角烘焙")
    ap.add_argument("--iou", default="", help="逐帧 yaw 的来源（person-posefit 的 iou-<name>.json）")
    ap.add_argument("--out-json", default="data/anny/person2/face-mv.json")
    return ap.parse_args()


def rest_normals(verts, faces):
    v = np.zeros_like(verts)
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for k in range(3):
        np.add.at(v, faces[:, k], n)
    ln = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(ln, 1e-12)


def rasterize(uv_px, faces, head, W, H):
    tri_map = np.full((H, W), -1, np.int32)
    bary_map = np.zeros((H, W, 3), np.float32)
    sel = faces[np.all(head[faces], axis=1)]
    for fi, f in enumerate(sel):
        p = uv_px[f]
        x0, x1 = int(np.floor(p[:, 0].min())), int(np.ceil(p[:, 0].max()))
        y0, y1 = int(np.floor(p[:, 1].min())), int(np.ceil(p[:, 1].max()))
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1) + 0.5
        ys = np.arange(y0, y1 + 1) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        ax, ay = p[0]
        bx, by = p[1]
        cx, cy = p[2]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-9:
            continue
        w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
        w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if not inside.any():
            continue
        ys_i, xs_i = np.nonzero(inside)
        tri_map[ys_i + y0, xs_i + x0] = fi
        bary_map[ys_i + y0, xs_i + x0, 0] = w0[inside]
        bary_map[ys_i + y0, xs_i + x0, 1] = w1[inside]
        bary_map[ys_i + y0, xs_i + x0, 2] = w2[inside]
    return sel, tri_map, bary_map


def main():
    args = parse_args()
    data = ROOT / args.data
    rig = piou.load_rig(ROOT / args.rig)
    cam = piou.load_cameras(data / "transforms.json")
    uvz = np.load(ROOT / args.uv)
    uv = np.asarray(uvz["uv"], np.float64)
    head = np.asarray(uvz["head"], bool)
    faces = np.asarray(uvz["faces"], np.int32)
    atlas = cv2.imread(str(ROOT / args.atlas))
    H, W = atlas.shape[:2]
    tex_w = args.tex_width
    ph_sx = cam["w"] / float(tex_w)
    ph_sy = cam["h"] / float(H)

    uv_px = np.stack([args.strip + uv[:, 0] * tex_w, uv[:, 1] * H], axis=1)
    sel, tri_map, bary_map = rasterize(uv_px, faces, head, W, H)
    cover = tri_map >= 0
    print("head faces", len(sel), "texels", int(cover.sum()))

    normals = rest_normals(np.asarray(uvz["vertices"], np.float64), faces)
    tri_of = tri_map[cover]
    bary = bary_map[cover]
    fverts = sel[tri_of]
    nrm = np.einsum("nk,nkc->nc", bary, normals[fverts])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)

    # 照片那一帧的前景度：决定哪些纹素继续用照片
    order, kps = pf.load_keypoints(data / "keypoints.json")
    kp_of = dict(zip(order, kps))
    jd = json.loads((data / "joints3d.json").read_text(encoding="utf-8"))
    s = float(jd["scale"])
    joints_static = {k: np.asarray(v, dtype=np.float64) / s for k, v in jd["joints"].items()}
    iou_path = Path(args.iou) if args.iou else (ROOT / "data" / "anny" / "iou-person2.json")
    if not iou_path.is_absolute():
        iou_path = ROOT / iou_path
    yaw_of = {}
    if iou_path.is_file():
        iouj = json.loads(iou_path.read_text(encoding="utf-8"))
        yaw_of = dict(zip(order, iouj.get("yaw_deg", [])))
    if not yaw_of:
        print("WARN 没有 %s，逐帧 yaw 按 0 处理" % iou_path)

    rig["_offset"] = pf.vertex_offsets(rig, dict(pf.DEFAULT_THICKNESS))

    def posed_of(name):
        mask = cv2.imread(str(data / "masks" / Path(name).with_suffix(".png").name), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8) * 255
        P = piou.proj_matrix(cam["cams"][name], cam["K"])
        _, depth_static = piou.project(P, np.array(list(joints_static.values())))
        joints = {}
        for i, (jn, pt) in enumerate(joints_static.items()):
            kp = kp_of[name]
            joints[jn] = (pf.unproject(P, np.asarray(kp[jn][:2], float), float(depth_static[i]))
                          if jn in kp else pt)
        vp, _, dg = piou.pose_mesh(rig, joints)
        rig["_idx"] = dg["idx"]
        vp = vp + pf.joint_offsets(rig, dg["posed_heads"], joints, s, pf.JOINTFIX_STRENGTH)
        axis, origin = pf.body_axis(dg["posed_heads"], dg["idx"])
        vp = pf.rotate_about(vp, axis, origin, float(np.deg2rad(yaw_of.get(name, 0.0))))
        vp = vp + rig["_offset"]
        mb = piou.bbox_of(mask)
        vpa = piou.align_to_mask(vp, origin, cam["cams"][name], cam["K"], mb, iters=3)
        return vpa, mask, P, cam["cams"][name]

    # 照片帧的前景度
    vpa0, mask0, P0, c2w0 = posed_of("0001.jpg")
    pos0 = np.einsum("nk,nkc->nc", bary, vpa0[fverts])
    view0 = pos0 - c2w0[:3, 3]
    view0 /= np.linalg.norm(view0, axis=1, keepdims=True)
    cos0 = -(nrm * view0).sum(axis=1)
    keep_photo = cos0 > args.photo_cut

    acc = np.zeros((int(cover.sum()), 3), np.float64)
    wsum = np.zeros(int(cover.sum()), np.float64)
    step = max(len(order) // args.views, 1)
    used = 0
    for name in order[::step][: args.views]:
        vpa, mask, P, c2w = posed_of(name)
        pos = np.einsum("nk,nkc->nc", bary, vpa[fverts])
        uv2, _ = piou.project(P, pos)
        xi = np.round(uv2[:, 0]).astype(int)
        yi = np.round(uv2[:, 1]).astype(int)
        ok = (xi >= 1) & (xi < cam["w"] - 1) & (yi >= 1) & (yi < cam["h"] - 1)
        ok &= mask[np.clip(yi, 0, cam["h"] - 1), np.clip(xi, 0, cam["w"] - 1)] > 127
        view = pos - c2w[:3, 3]
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        cos = -(nrm * view).sum(axis=1)
        w = np.clip(cos, 0.0, 1.0) ** 2 * ok
        if w.sum() <= 0:
            continue
        photo = cv2.imread(str(data / "images" / name))
        col = photo[np.clip(yi, 0, cam["h"] - 1), np.clip(xi, 0, cam["w"] - 1)].astype(np.float64)
        acc += col * w[:, None]
        wsum += w
        used += 1
    print("views used", used)

    baked = atlas.copy()
    have = wsum > 1e-6
    col_b = np.zeros_like(baked, dtype=np.float64)
    col_b[cover] = atlas[cover].astype(np.float64)
    col_b[cover] = np.where(have[:, None], acc / np.maximum(wsum, 1e-9)[:, None],
                            atlas[cover].astype(np.float64))
    # 没有被任何一帧看到的纹素：用最近的已覆盖纹素颜色补（而不是退化成肤色）
    hole = np.zeros((H, W), bool)
    hole[cover] = ~have
    if hole.any():
        img = np.zeros((H, W, 3), np.uint8)
        img[cover] = np.clip(col_b[cover], 0, 255).astype(np.uint8)
        filled = cv2.inpaint(img, hole.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        col_b[hole] = filled[hole].astype(np.float64)
    print("uncovered texels", int(hole.sum()))
    # 前景纹素仍然保留照片（清晰），其余换成烘焙；过渡带线性混合
    t = np.clip((args.photo_cut - cos0) / 0.20, 0.0, 1.0)
    mixed = col_b.copy()
    mixed[cover] = (atlas[cover] * (1 - t[:, None]) + col_b[cover] * t[:, None])
    baked[cover] = np.clip(mixed[cover], 0, 255).astype(np.uint8)

    cv2.imwrite(str(ROOT / args.out), baked)
    stats = {
        "atlas": args.out,
        "texels": int(cover.sum()),
        "photo_kept": int((t < 0.5).sum()),
        "baked": int((t >= 0.5).sum()),
        "views_used": used,
        "photo_cut": args.photo_cut,
    }
    Path(ROOT / args.out_json).write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
