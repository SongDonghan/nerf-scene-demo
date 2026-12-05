#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用三角化出来的 3D 人脸特征点，把 Anny 的通用头「捏」成本人的比例。

思路（和 A1 的 jointfix 同源）：现在的拟合只看得见剪影，看不见五官在哪；
三角化给出的 454 个 3D 点里，眼睛/鼻尖/嘴角/下巴这些位置是硬的。
把「这些点应该在哪」当成逐顶点的位移约束，用高斯 RBF 摊到头上，
脖子和颅底锁住，免得接缝裂开。

    .venv/Scripts/python.exe scripts/person-head-fit.py \
        --data data/ns/person2 --rig data/anny/person2/rig-head.npz \
        --landmarks data/anny/face-landmarks3d.json \
        --out data/anny/person2/rig-lm.npz --json data/anny/person2/head-lm.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import importlib.util


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


piou = load_module("piou", ROOT / "scripts" / "person-iou.py")
ppf = load_module("ppf", ROOT / "scripts" / "person-posefit.py")
psh = load_module("psh", ROOT / "scripts" / "person-shell.py")

HEAD_PREFIX = ("head", "eye.", "jaw", "ear")


def head_verts(rig):
    lab = np.asarray(rig["labels"], dtype=object)
    bone = lab[rig["bone_idx"][:, 0]]
    def dec(b):
        return b.decode("utf-8", "ignore") if isinstance(b, (bytes, np.bytes_)) else str(b)
    names = [dec(b) for b in bone]
    m = np.array([any(n.startswith(pre) for pre in HEAD_PREFIX) for n in names], bool)
    return m


def umeyama(src, dst, with_scale=True):
    """相似变换：dst ≈ s R src + t。返回 (s, R, t)。"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S = src - mu_s
    D = dst - mu_d
    cov = D.T @ S / len(src)
    U, d, Vt = np.linalg.svd(cov)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    s = float(np.trace(np.diag(d)) / ((S ** 2).sum() / len(S))) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def normals_of(verts, faces):
    n = np.zeros_like(verts)
    a = verts[faces[:, 0]]
    b = verts[faces[:, 1]]
    c = verts[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    for i in range(3):
        np.add.at(n, faces[:, i], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return n


def correspondences(data, rig, frames, cams, kp_of, joints_static, scale, yaw_of,
                    lm3d, lm2d, head, rest, cam_centers, max_px=10.0):
    """逐帧投影 → 每个 2D 特征点找最近的正面头顶点，投票。"""
    from collections import Counter, defaultdict
    faces = rig["faces"]
    nrm = normals_of(rest, faces)
    votes = defaultdict(Counter)
    rest_targets = defaultdict(list)
    for name in frames:
        args = argparse.Namespace(yaw=float(yaw_of.get(name, 0.0)), jointfix=ppf.JOINTFIX_STRENGTH)
        P, mask, w, h, anchor, base = psh.frame_setup(data, cams, joints_static, kp_of, name, rig, args, scale)
        bbox = piou.bbox_of(mask)
        vpa = piou.align_to_mask(base, anchor, cams["cams"][name], cams["K"], bbox, iters=3)
        # 头部相似变换（静止 → 本帧世界）
        s, R, t = umeyama(rest[head], vpa[head])
        uv, dep = piou.project(P, vpa[head])
        # 正面判据：法线朝向相机
        cam = cam_centers[name]
        view = cam[None, :] - vpa[head]
        view /= np.linalg.norm(view, axis=1, keepdims=True) + 1e-12
        front = (nrm[head] @ R.T * view).sum(1) > 0.1
        idx_head = np.nonzero(head)[0]
        lm = lm2d.get(name)
        if lm is None:
            continue
        for k, pt in lm.items():
            if not np.isfinite(pt[0]):
                continue
            dd = np.linalg.norm(uv - np.asarray(pt), axis=1)
            dd[~front] = 1e9
            j = int(np.argmin(dd))
            if dd[j] > max_px:
                continue
            v = int(idx_head[j])
            votes[v][k] += 1
            # 该顶点在静止空间里应该去哪
            k3 = np.asarray(lm3d["points"][k], np.float64)
            rest_targets[(v, k)].append(np.linalg.inv(R) @ ((k3 - t) / s))
    return votes, rest_targets


def rbf_fit(anchors, values, verts, head, sigma=0.045, lam=0.05):
    """高斯 RBF：anchors 处的位移 → 全头位移。"""
    d2 = ((anchors[:, None, :] - anchors[None, :, :]) ** 2).sum(-1)
    K = np.exp(-d2 / (2 * sigma ** 2))
    W = np.linalg.solve(K + lam * np.eye(len(anchors)), values)
    d2v = ((verts[:, None, :] - anchors[None, :, :]) ** 2).sum(-1)
    Phi = np.exp(-d2v / (2 * sigma ** 2))
    disp = Phi @ W
    # 核宽 45 mm、锚点又密，线性解会外推出尖刺；单点位移超过半颗头就没意义了
    mag = np.linalg.norm(disp, axis=1, keepdims=True)
    disp = disp * np.minimum(1.0, 0.045 / (mag + 1e-12))
    # 只让头动；脖子/身体按到头顶点的距离淡出
    w = np.zeros(len(verts))
    w[head] = 1.0
    # 头顶点最近的邻点也在头里，边界靠头的包围盒往下衰减
    zc = verts[head][:, 2]
    zmin = zc.min()
    depth = np.clip((verts[:, 2] - (zmin - 0.05)) / 0.05, 0, 1)
    w = np.maximum(w, depth * 0.35)
    w[~head] = np.minimum(w[~head], depth[~head] * 0.6)
    return disp * w[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "ns" / "person2"))
    ap.add_argument("--rig", default=str(ROOT / "data" / "anny" / "person2" / "rig-head.npz"))
    ap.add_argument("--landmarks", default=str(ROOT / "data" / "anny" / "face-landmarks3d.json"))
    ap.add_argument("--photo-landmarks", default=str(ROOT / "data" / "ns" / "person2" / "face-landmarks.json"))
    ap.add_argument("--iou-json", default=str(ROOT / "data" / "anny" / "iou-person2.json"))
    ap.add_argument("--yaw-max", type=float, default=12.0)
    ap.add_argument("--frames", type=int, default=16, help="最多用几帧（正脸优先）")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--sigma", type=float, default=0.045)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    data = Path(args.data)
    rig = piou.load_rig(Path(args.rig))
    head = head_verts(rig)
    rest = rig["verts"].copy()
    print("头顶点 %d / %d" % (head.sum(), len(rest)))

    cams = piou.load_cameras(data / "transforms.json")
    jd = json.loads((data / "joints3d.json").read_text(encoding="utf-8"))
    scale = float(jd["scale"])
    joints_static = {k: np.asarray(v, np.float64) / scale for k, v in jd["joints"].items()}
    order, kps = ppf.load_keypoints(data / "keypoints.json")
    kp_of = dict(zip(order, kps))
    prev = json.loads(Path(args.iou_json).read_text(encoding="utf-8"))
    yaw_of = dict(zip(order, prev.get("yaw_deg") or [0.0] * len(order)))

    lm3d = json.loads(Path(args.landmarks).read_text(encoding="utf-8"))
    pl = json.loads(Path(args.photo_landmarks).read_text(encoding="utf-8"))
    by_file = {f["file"]: np.asarray(f["landmarks"], np.float64) for f in pl["frames"]}

    # 挑正脸帧：|yaw| 小且 2D 特征点齐全
    cands = []
    for i, name in enumerate(order, 1):
        if abs(float(yaw_of.get(name, 0.0))) > args.yaw_max:
            continue
        if name not in by_file:
            continue
        cands.append(name)
    cands = cands[: args.frames]
    print("用帧：%d（%s…）" % (len(cands), ",".join(cands[:5])))

    cam_centers = {n: cams["cams"][n][:3, 3] for n in cands}

    verts = rest.copy()
    report = {"frames": cands, "rounds": []}
    for rnd in range(1, args.rounds + 1):
        # 这一轮用当前顶点当静止网格摆姿态（骨架不变）
        rig_r = dict(rig)
        rig_r["verts"] = verts
        landmarks2d = {n: {k: v for k, v in enumerate(by_file[n])} for n in cands}
        lm_map = {}
        for n in cands:
            d = {}
            for k, pt in landmarks2d[n].items():
                if k < len(lm3d["points"]) and lm3d["ok"][k]:
                    d[k] = pt
            lm_map[n] = d
        votes, targets = correspondences(data, rig_r, cands, cams, kp_of, joints_static,
                                         scale, yaw_of, lm3d, lm_map, head, verts, cam_centers)
        anchors, values = [], []
        for v, cnt in votes.items():
            k, c = cnt.most_common(1)[0]
            if c < 2:
                continue
            pts = targets.get((v, k), [])
            if len(pts) < 2:
                continue
            anchors.append(v)
            values.append(np.median(np.asarray(pts), axis=0) - verts[v])
        if len(anchors) < 12:
            print("第 %d 轮：匹配到的顶点太少（%d），停" % (rnd, len(anchors)))
            break
        anchors = np.asarray(anchors, np.int64)
        values = np.asarray(values)
        # 稳健性：大于 6 cm 的残差几乎都是「耳朵点被匹配到头发/颈部」这类错配，
        # 留着会把整个头拉变形
        mag = np.linalg.norm(values, axis=1)
        keep = mag < 0.06
        if keep.sum() >= 12:
            anchors, values = anchors[keep], values[keep]
        print("  锚点残差：中位 %.1f mm，剔除 %d 个超过 60 mm 的"
              % (np.median(np.linalg.norm(values, axis=1)) * 1000, int((~keep).sum())))
        disp = rbf_fit(verts[anchors], values, verts, head, sigma=args.sigma)
        step = np.linalg.norm(disp[head], axis=1)
        print("第 %d 轮：锚点 %d，位移中位 %.1f mm / 最大 %.1f mm"
              % (rnd, len(anchors), np.median(step) * 1000, step.max() * 1000))
        report["rounds"].append({"anchors": int(len(anchors)),
                                 "median_mm": float(np.median(step) * 1000),
                                 "max_mm": float(step.max() * 1000)})
        verts = verts + disp

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(Path(args.rig), allow_pickle=True))
    d["vertices"] = verts.astype(np.float32)
    np.savez_compressed(args.out, **d)

    # 评估：把形变后的网格重新摆姿态，量特征点重投影误差（按眼距归一）
    rig_e = piou.load_rig(Path(args.out))
    err, iod = [], []
    for name in cands[:8]:
        args_f = argparse.Namespace(yaw=float(yaw_of.get(name, 0.0)), jointfix=ppf.JOINTFIX_STRENGTH)
        P, mask, w, h, anchor, base = psh.frame_setup(data, cams, joints_static, kp_of, name, rig_e, args_f, scale)
        bbox = piou.bbox_of(mask)
        vpa = piou.align_to_mask(base, anchor, cams["cams"][name], cams["K"], bbox, iters=3)
        uv, _ = piou.project(P, vpa[head])
        idx_head = np.nonzero(head)[0]
        pts = by_file[name]
        e = []
        for k, pt in enumerate(pts):
            if k >= len(lm3d["points"]) or not lm3d["ok"][k]:
                continue
            j = int(np.argmin(np.linalg.norm(uv - pt, axis=1)))
            e.append(np.linalg.norm(uv[j] - pt))
        if not e:
            continue
        d_eyes = np.linalg.norm(pts[33] - pts[263])
        err.append(np.median(e))
        iod.append(d_eyes)
    report["reproj_px"] = float(np.median(err)) if err else None
    report["reproj_iod"] = float(np.median(np.asarray(err) / np.asarray(iod))) if err else None
    report["note"] = "特征点重投影误差：最近头顶点的 2D 距离（像素 / 眼距归一）"
    print("重投影误差中位 %.2f px（%.4f × 眼距）" % (report["reproj_px"] or -1, report["reproj_iod"] or -1))
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("→", args.out, args.json)


if __name__ == "__main__":
    main()
