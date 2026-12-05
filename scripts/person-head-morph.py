#!/usr/bin/env python
"""A6 头部形状拟合：把 Anny 的通用头按照片里的五官位置捏一遍。

为什么不用网格整体缩放解决：A3 已经证明贴图本身没丢人（图集那块脸和照片比 0.974），
掉分全在「通用头形」——眼距、鼻深、脸宽与本人不一致。这里只动头组顶点（head/eye 主导
的那些），用 COCO 的鼻/双眼/双耳做 2D 残差，加上头部剪影 IoU 作为形状约束。

用法：
  .venv/Scripts/python.exe scripts/person-head-morph.py --diag        # 只报当前误差
  .venv/Scripts/python.exe scripts/person-head-morph.py               # 拟合并存 rig-fit-head.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "ns" / "person2"
HEAD_GROUP = ("head", "eye.", "jaw", "ear")
LANDMARK_KP = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")


def load_module(name: str, filename: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


piou = load_module("person_iou", "person-iou.py")
pf = load_module("person_posefit", "person-posefit.py")


def load_rig(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    rig = {k: d[k] for k in d.files}
    rig["labels"] = [str(x) for x in rig["labels"]]
    rig["_idx"] = {n: i for i, n in enumerate(rig["labels"])}
    # person-iou / person-posefit 里用的是 verts/bone_idx/bone_w 这套别名
    rig["verts"] = rig["vertices"]
    rig["bone_idx"] = rig["bone_indices"]
    rig["bone_w"] = rig["bone_weights"]
    return rig


def head_mask(rig: dict) -> np.ndarray:
    L = rig["labels"]
    bi = rig["bone_indices"]
    bw = rig["bone_weights"]
    dom = bi[np.arange(len(rig["vertices"])), np.argmax(bw, axis=1)]
    return np.array([L[i].startswith(HEAD_GROUP) for i in dom])


def landmark_index(rig: dict, hd: np.ndarray) -> dict:
    """在静止网格上挑 5 个对应 COCO 关键点的位置：鼻子用最前顶点，耳朵用左右最远顶点。"""
    V = rig["vertices"].astype(np.float64)
    idx = rig["_idx"]
    HC = rig["heads"].astype(np.float64)
    c = HC[idx["head"]]
    eye_mid = (HC[idx["eye.L"]] + HC[idx["eye.R"]]) / 2.0
    z_eye = eye_mid[2]
    sel = np.where(hd)[0]
    front = sel[V[sel, 1] < V[sel, 1].min() + 0.02]
    nose = int(front[np.argmin(np.abs(V[front, 2] - (z_eye - 0.035)))])
    z_ear = z_eye - 0.01
    band = sel[np.abs(V[sel, 2] - z_ear) < 0.03]
    left = int(band[np.argmax(V[band, 0])])
    right = int(band[np.argmin(V[band, 0])])
    return {"nose": nose, "noise": nose, "left_ear": left, "right_ear": right,
            "eyeL": idx["eye.L"], "eyeR": idx["eye.R"], "_c": c}


def rot_xyz(a, b, g):
    ca, sa = np.cos(a), np.sin(a)
    cb, sb = np.cos(b), np.sin(b)
    cg, sg = np.cos(g), np.sin(g)
    Rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rz = np.array([[cg, -sg, 0], [sg, cg, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def deform(rig: dict, hd: np.ndarray, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按 3 轴缩放 + 脸前伸 + 头部微转（yaw/pitch/roll）捏头；脖子附近线性过渡到 0。"""
    sx, sy, sz, fwd, yaw, pitch, roll, tx, ty, tz = params
    V = rig["vertices"].astype(np.float64).copy()
    H = rig["heads"].astype(np.float64).copy()
    idx = rig["_idx"]
    c = H[idx["head"]].copy()
    if not hd.any():
        return V, H
    zc = c[2]
    zmin = V[hd, 2].min()
    w = np.clip((V[:, 2] - zmin) / max(zc - zmin, 1e-6), 0.0, 1.0)
    w = np.where(hd, w, 0.0)
    if fwd:
        # 前伸只作用于脸那一侧（y 比眼平面靠前的部分），后脑不动
        eye_y = (H[idx["eye.L"]][1] + H[idx["eye.R"]][1]) / 2.0
        fw = np.clip((eye_y - V[:, 1]) / 0.12, 0.0, 1.0)
        V[:, 1] = V[:, 1] - w * fw * fwd * 0.10
    S = np.array([sx, sy, sz])
    Rr = rot_xyz(float(yaw), float(pitch), float(roll))
    tv = np.array([tx, ty, tz])
    V[hd] = (V[hd] - c) * S @ Rr.T + c + tv
    H[:] = (H - c) * S @ Rr.T + c + tv
    return V, H


def frames_to_use(order, frames, kp_json_meta, mask_dir, limit: int):
    out = []
    for i, name in enumerate(order):
        kp = frames[i]
        if any(n not in kp for n in LANDMARK_KP):
            continue
        if min(kp[n][2] for n in LANDMARK_KP) < 0.45:
            continue
        m = cv2.imread(str(mask_dir / (Path(name).stem + ".png")), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if m.max() <= 1:
            m = (m * 255).astype(np.uint8)
        bb = piou.bbox_of(m)
        if bb[1] <= 3:  # 头顶被画框裁掉，头部剪影不可用
            continue
        out.append((name, kp, m, bb))
        if limit and len(out) >= limit:
            break
    return out


def posed_with_align(rig, name, kp, mask, joints_static, cam, thickness):
    P = piou.proj_matrix(cam["cams"][name], cam["K"])
    _, depth_static = piou.project(P, np.array(list(joints_static.values())))
    joints = {}
    for i, (jn, pt) in enumerate(joints_static.items()):
        joints[jn] = pf.unproject(P, kp[jn][:2], float(depth_static[i])) if jn in kp else pt
    vp, _, dg = piou.pose_mesh(rig, joints)
    rig["_idx"] = dg["idx"]
    if 0:
        pass
    axis, origin = pf.body_axis(dg["posed_heads"], dg["idx"])
    bbox = piou.bbox_of(mask)
    vpa = piou.align_to_mask(vp, origin, cam["cams"][name], cam["K"], bbox)
    off = pf.vertex_offsets(rig, thickness)
    return vpa + off, dg, P, origin


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--rig", default=str(ROOT / "data" / "anny" / "rig-fit.npz"))
    ap.add_argument("--out-rig", default=str(ROOT / "data" / "anny" / "rig-fit-head.npz"))
    ap.add_argument("--out", default=str(ROOT / "data" / "anny" / "head-morph.json"))
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--lambda-iou", type=float, default=1.0)
    ap.add_argument("--lambda-lm", type=float, default=3.0)
    ap.add_argument("--scale", default="",
                    help="纯形状快路：\"sx,sz\" 直接缩放头组顶点，不拟合（A6 定稿走这条）")
    args = ap.parse_args()

    data = Path(args.data)
    rig = load_rig(Path(args.rig))
    hd = head_mask(rig)
    lm = landmark_index(rig, hd)
    thr = dict(pf.DEFAULT_THICKNESS)

    if args.scale:
        # 只动形状、不动朝向/位置：静止头一旦被旋转或平移，照片是按当时姿态烘进 UV 的，
        # 摆正之后脸就在头上歪掉（见 DEVELOPMENT §31）。所以定稿只保留 sx/sz 两个缩放。
        sx, sz = [float(v) for v in args.scale.replace(",", " ").split()]
        V2, H2 = deform(rig, hd, np.array([sx, 1.0, sz, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        out_rig = dict(rig)
        out_rig["vertices"] = V2.astype(np.float32)
        out_rig["heads"] = H2.astype(np.float32)
        for n in ("head", "eye.L", "eye.R"):
            i = rig["_idx"][n]
            out_rig["tails"][i] = (rig["heads"][i] + (rig["tails"][i] - rig["heads"][i])
                                   * np.array([sx, 1.0, sz])).astype(np.float32)
        for k in ("verts", "bone_idx", "bone_w", "_idx"):
            out_rig.pop(k, None)
        np.savez_compressed(Path(args.out_rig), **out_rig)
        Path(args.out).write_text(json.dumps({
            "source_rig": str(Path(args.rig).relative_to(ROOT)).replace("\\", "/"),
            "out_rig": str(Path(args.out_rig).relative_to(ROOT)).replace("\\", "/"),
            "params": {"sx": sx, "sy": 1.0, "sz": sz, "forward": 0.0,
                       "yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0,
                       "t_m": [0.0, 0.0, 0.0]},
            "mode": "shape-only",
            "note": "只缩放 head 组顶点（脖子处线性过渡），不转不移 —— 转/移会让烘进 UV 的照片脸在头上歪掉",
            "how_chosen": "sz 0.98~1.24 × sx 0.97~1.06 网格，逐个重建贴图 GLB 渲染，取「余弦最高且目视头形/贴图不破」的点",
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print("->", args.out_rig, "|", args.out)
        return

    order, frames = pf.load_keypoints(data / "keypoints.json")
    j3d = json.loads((data / "joints3d.json").read_text(encoding="utf-8"))
    joints_static = {k: np.array(v, float) / float(j3d["scale"]) for k, v in j3d["joints"].items()}
    cam = piou.load_cameras(data / "transforms.json")
    use = frames_to_use(order, frames, j3d, data / "masks", args.frames)
    print("帧数", len(use), [u[0] for u in use][:6])

    cache = []
    for name, kp, mask, bb in use:
        vpa, dg, P, origin = posed_with_align(rig, name, kp, mask, joints_static, cam, thr)
        cache.append({"name": name, "kp": kp, "mask": mask, "vpa": vpa, "dg": dg, "P": P,
                      "bb": bb, "h": cam["h"], "w": cam["w"]})

    head_faces = rig["faces"][hd[rig["faces"]].all(axis=1)]
    rest_v = rig["vertices"].astype(np.float64)
    rest_h = rig["heads"].astype(np.float64)

    def evaluate(params, detail=False):
        V2, H2 = deform(rig, hd, params)
        errs = []
        per_lm = {}
        ious = []
        marks = []
        for c in cache:
            src = V2[hd]
            dst = c["vpa"][hd]
            mu_s, mu_d = src.mean(0), dst.mean(0)
            a, b = src - mu_s, dst - mu_d
            # 头是刚体：用带尺度的 Umeyama 从静止头对到摆好的头（网格米制 → COLMAP 单位差 4.5 倍）
            U, S, Vt = np.linalg.svd(a.T @ b)
            R = U @ Vt
            if np.linalg.det(R) < 0:
                U[:, -1] *= -1
                R = U @ Vt
            s = float(S.sum() / max((a ** 2).sum(), 1e-12))
            Ap = s * (V2 - mu_s) @ R + mu_d
            Hp = s * (H2 - mu_s) @ R + mu_d
            uv, _ = piou.project(c["P"], Ap)
            w, h = c["w"], c["h"]
            sil = np.zeros((h, w), np.uint8)
            pts = np.round(uv[head_faces]).astype(np.int32)
            pts[:, :, 0] = np.clip(pts[:, :, 0], -1, w)
            pts[:, :, 1] = np.clip(pts[:, :, 1], -1, h)
            cv2.fillPoly(sil, [p for p in pts.astype(np.int32)], 255)
            # 头部区域 mask：肩线以上（肩点用摆好的骨点投影，比按 bbox 百分比稳）
            # 肩线用关键点（posed_heads 只保骨方向、位置不可靠，见 DEVELOPMENT §30）
            if "left_shoulder" in c["kp"] and "right_shoulder" in c["kp"]:
                sh_y = float(min(c["kp"]["left_shoulder"][1], c["kp"]["right_shoulder"][1])) - 8
            else:
                sh_y = float(c["bb"][1] + (c["bb"][3] - c["bb"][1]) * 0.24)
            region = c["mask"].copy()
            region[int(sh_y):, :] = 0
            inter = np.logical_and(sil > 0, region > 0).sum()
            union = np.logical_or(sil > 0, region > 0).sum()
            ious.append(inter / max(union, 1))
            if args.diag and c.get("_printed") is None:
                c["_printed"] = True
                print("  dbg", c["name"], "sh_y", int(sh_y), "region", int((region > 0).sum()),
                      "sil", int((sil > 0).sum()), "inter", int(inter), "iou", round(inter / max(union, 1), 3))
            # 5 点残差（像素，按头宽归一）
            uvh, _ = piou.project(c["P"], Hp)
            pred = {"nose": uv[lm["nose"]], "left_ear": uv[lm["left_ear"]], "right_ear": uv[lm["right_ear"]],
                    "left_eye": uvh[lm["eyeL"]], "right_eye": uvh[lm["eyeR"]]}
            head_w = abs(pred["left_ear"][0] - pred["right_ear"][0]) + 1e-6
            e = [np.linalg.norm(pred[n] - np.array(c["kp"][n][:2])) / head_w for n in LANDMARK_KP]
            errs.extend(e)
            for n, ei in zip(LANDMARK_KP, e):
                per_lm.setdefault(n, []).append(ei)
            marks.append({n: (round(float(pred[n][0]), 1), round(float(pred[n][1]), 1)) for n in pred})
        err = float(np.mean(errs))
        iou = float(np.mean(ious))
        cost = args.lambda_lm * err + args.lambda_iou * (1.0 - iou)
        if detail:
            print("  per-landmark", {k: round(float(np.mean(v)), 3) for k, v in per_lm.items()})
            return cost, err, iou, marks
        return cost

    if args.debug:
        dbg_dir = ROOT / ".tmp" / "headmorph"
        dbg_dir.mkdir(parents=True, exist_ok=True)
        for c in cache[:4]:
            src, dst = rest_v[hd], c["vpa"][hd]
            mu_s, mu_d = src.mean(0), dst.mean(0)
            a, b = src - mu_s, dst - mu_d
            U, S, Vt = np.linalg.svd(a.T @ b)
            R = U @ Vt
            if np.linalg.det(R) < 0:
                U[:, -1] *= -1
                R = U @ Vt
            s = float(S.sum() / max((a ** 2).sum(), 1e-12))
            Ap = s * (rest_v - mu_s) @ R + mu_d
            Hp = s * (rest_h - mu_s) @ R + mu_d
            uv, _ = piou.project(c["P"], Ap)
            img = cv2.cvtColor(c["mask"], cv2.COLOR_GRAY2BGR)
            polys = [p for p in np.round(uv[head_faces]).astype(np.int32)]
            cv2.polylines(img, polys, True, (0, 255, 255), 1)
            uvh, _ = piou.project(c["P"], Hp)
            for n in ("left_eye", "right_eye"):
                p = uvh[lm["eyeL"] if n == "left_eye" else lm["eyeR"]]
                cv2.circle(img, (int(p[0]), int(p[1])), 5, (0, 255, 0), -1)
            for n, vi in (("nose", lm["nose"]), ("left_ear", lm["left_ear"]), ("right_ear", lm["right_ear"])):
                p = uv[vi]
                cv2.circle(img, (int(p[0]), int(p[1])), 4, (255, 128, 0), -1)
            for n in LANDMARK_KP:
                p = c["kp"][n]
                cv2.drawMarker(img, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
            cv2.imwrite(str(dbg_dir / (Path(c["name"]).stem + ".png")), img)
        print("debug ->", dbg_dir)

    p0 = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cost0, err0, iou0, _ = evaluate(p0, detail=True)
    print("baseline  landmark_err %.4f  head_iou %.4f  cost %.4f" % (err0, iou0, cost0))
    if args.diag:
        return

    # 显式初单纯形：旋转/平移的初值是 0，Nelder-Mead 默认按 5% 缩放给出的步子太小（0.014°）根本探不动
    steps = np.array([0.06, 0.06, 0.06, 0.05, 0.06, 0.06, 0.06, 0.006, 0.006, 0.006])
    simplex = np.vstack([p0] + [p0 + np.eye(10)[i] * steps[i] for i in range(10)])
    res = minimize(lambda p: evaluate(p), p0, method="Nelder-Mead",
                   options={"maxiter": 900, "maxfev": 1600, "xatol": 5e-4, "fatol": 1e-4,
                            "initial_simplex": simplex})
    p1 = res.x
    cost1, err1, iou1, marks = evaluate(p1, detail=True)
    print("fitted   sx %.3f sy %.3f sz %.3f fwd %.3f yaw %.1f° pitch %.1f° roll %.1f° t %.1f/%.1f/%.1f mm" % (
        p1[0], p1[1], p1[2], p1[3], np.rad2deg(p1[4]), np.rad2deg(p1[5]), np.rad2deg(p1[6]),
        p1[7] * 1000, p1[8] * 1000, p1[9] * 1000))
    print("after     landmark_err %.4f  head_iou %.4f  cost %.4f" % (err1, iou1, cost1))

    V2, H2 = deform(rig, hd, p1)
    out_rig = dict(rig)
    out_rig["vertices"] = V2.astype(np.float32)
    out_rig["heads"] = H2.astype(np.float32)
    # 骨长（tails）跟着头骨缩放，尾巴都在头部时才有意义
    for n in ("head", "eye.L", "eye.R"):
        i = rig["_idx"][n]
        t = rest_h[i] + (rig["tails"][i] - rest_h[i]) * np.array([p1[0], p1[1], p1[2]])
        out_rig["tails"][i] = t.astype(np.float32)
    np.savez_compressed(Path(args.out_rig), **out_rig)

    P_ = ROOT / args.out
    P_.write_text(json.dumps({
        "source_rig": str(Path(args.rig).relative_to(ROOT)).replace("\\", "/"),
        "out_rig": str(Path(args.out_rig).relative_to(ROOT)).replace("\\", "/"),
        "frames": [c["name"] for c in cache],
        "params": {"sx": round(float(p1[0]), 4), "sy": round(float(p1[1]), 4),
                   "sz": round(float(p1[2]), 4), "forward": round(float(p1[3]), 4),
                   "yaw_deg": round(float(np.rad2deg(p1[4])), 2),
                   "pitch_deg": round(float(np.rad2deg(p1[5])), 2),
                   "roll_deg": round(float(np.rad2deg(p1[6])), 2),
                   "t_m": [round(float(v), 5) for v in p1[7:10]]},
        "before": {"landmark_err": round(err0, 4), "head_iou": round(iou0, 4)},
        "after": {"landmark_err": round(err1, 4), "head_iou": round(iou1, 4)},
        "landmarks": {"nose": int(lm["nose"]), "left_ear": int(lm["left_ear"]),
                      "right_ear": int(lm["right_ear"])},
        "note": "只缩放 head 组顶点，脖子处线性过渡；前伸只作用于脸侧（y 比眼平面靠前）",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", args.out_rig, "|", args.out)


if __name__ == "__main__":
    main()
