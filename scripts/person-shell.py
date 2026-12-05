#!/usr/bin/env python
"""A7 非等厚衣壳：把「衣服厚多少」从 4 个数变成一条随身高变化的厚度场。

A1/A4 用的是等厚壳（躯干一个数、手臂一个数、腿一个数、头一个数）。羽绒服不是等厚的：
躯干中段鼓得最厉害、肩部贴、大腿比小腿厚。这里把躯干按高度切成 3 带、腿切成大腿/小腿，
共 7 个参数，逐个坐标下降，用**全分辨率剪影 IoU** 排序（A4 已经证明打点代理对厚度不敏感）。

逐帧 yaw 直接沿用 data/anny/iou-person2.json 里那一版的结果：壳只改外轮廓，
不重新搜朝向，这样前后两版的差就是「壳」的差。

用法：
  .venv/Scripts/python.exe scripts/person-shell.py                 # 搜索并存 data/anny/shell-person2.npz
  .venv/Scripts/python.exe scripts/person-shell.py --frames 1,7,13,57,66,72 --rounds 2
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data" / "ns" / "person2"


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


piou = load_module("person_iou", "person-iou.py")
ppf = load_module("person_posefit", "person-posefit.py")

BANDS = ("torso_lo", "torso_mid", "torso_hi", "arm", "thigh", "shin", "head")
STEPS = (0.0, 0.02, 0.04, 0.06)


def load_rig(path: Path):
    """piou.load_rig 给的是 verts/bone_idx/bone_w 别名；这里把 npz 原名也补齐。"""
    rig = piou.load_rig(path)
    d = np.load(path, allow_pickle=True)
    rig["vertices"] = np.asarray(d["vertices"], dtype=np.float64)
    rig["heads"] = np.asarray(d["heads"], dtype=np.float64)
    rig["bone_indices"] = np.asarray(d["bone_indices"])
    rig["bone_weights"] = np.asarray(d["bone_weights"])
    rig["labels"] = [str(x) for x in d["labels"]]
    rig["faces"] = np.asarray(d["faces"])
    return rig


def normals_of(rig) -> np.ndarray:
    import trimesh
    mesh = trimesh.Trimesh(rig["vertices"], rig["faces"], process=False)
    return np.asarray(mesh.vertex_normals, dtype=np.float64)


def band_weights(rig) -> np.ndarray:
    """(n_vert, 7)：躯干按 z 三个结点做分段线性插值，其余部位按主导骨取 0/1。

    结点取躯干 z 的 15/50/85 分位，两端 clamp —— 腰以下、胸以上不会掉成 0 厚。
    """
    labels = rig["labels"]
    V = rig["vertices"]
    dom = rig["bone_indices"][:, 0]
    group = np.array([ppf.group_of(labels[i]) for i in dom])
    idx = {n: i for i, n in enumerate(labels)}
    W = np.zeros((len(V), len(BANDS)))

    tm = group == "torso"
    if tm.any():
        z = V[tm, 2]
        knots = np.quantile(z, (0.15, 0.5, 0.85))
        zn = V[:, 2]
        # 分段线性：结点之间两个权重线性过渡，两端各 clamp 成一个
        for k in range(3):
            if k == 0:
                w = np.clip((knots[1] - zn) / max(knots[1] - knots[0], 1e-6), 0, 1)
            elif k == 2:
                w = np.clip((zn - knots[1]) / max(knots[2] - knots[1], 1e-6), 0, 1)
            else:
                w = 1.0 - np.clip(np.abs(zn - knots[1]) / max(knots[1] - knots[0], 1e-6), 0, 1)
                w = np.where(zn > knots[1],
                             1.0 - np.clip((zn - knots[1]) / max(knots[2] - knots[1], 1e-6), 0, 1), w)
            W[:, k] = np.where(tm, w, 0.0)
        W[tm] /= np.maximum(W[tm].sum(1, keepdims=True), 1e-6)

    W[group == "arm", 3] = 1.0
    knee_z = float(min(rig["heads"][idx["lowerleg01.L"]][2], rig["heads"][idx["lowerleg01.R"]][2]))
    leg = group == "leg"
    W[leg & (V[:, 2] > knee_z), 4] = 1.0
    W[leg & (V[:, 2] <= knee_z), 5] = 1.0
    W[group == "head", 6] = 1.0
    return W


def ppf_group_idx(labels):
    return {n: i for i, n in enumerate(labels)}


def offsets_of(W, normals, p) -> np.ndarray:
    return normals * (W @ np.asarray(p, dtype=np.float64))[:, None]


def frame_setup(data: Path, cam, joints_static, kp_of, name, rig, args, scale):
    """按已有 yaw 摆好一帧，返回 (P, mask, w, h, anchor, base_verts)。"""
    from pathlib import Path as P2
    mask = cv2.imread(str(data / "masks" / P2(name).with_suffix(".png").name), cv2.IMREAD_GRAYSCALE)
    mask = (mask > 127).astype(np.uint8) * 255
    P = piou.proj_matrix(cam["cams"][name], cam["K"])
    kp = kp_of[name]
    _, depth_static = piou.project(P, np.array(list(joints_static.values())))
    joints = {}
    for i, (jn, pt) in enumerate(joints_static.items()):
        joints[jn] = ppf.unproject(P, kp[jn][:2], float(depth_static[i])) if jn in kp else pt
    vp, _, dg = piou.pose_mesh(rig, joints)
    rig["_idx"] = dg["idx"]
    if args.jointfix > 0:
        vp = vp + ppf.joint_offsets(rig, dg["posed_heads"], joints, scale, args.jointfix)
    axis, origin = ppf.body_axis(dg["posed_heads"], dg["idx"])
    v = ppf.rotate_about(vp, axis, origin, np.deg2rad(args.yaw))
    return P, mask, mask.shape[1], mask.shape[0], origin, v


def iou_of(W, normals, p, frames) -> float:
    off = offsets_of(W, normals, p)
    scores = []
    for f in frames:
        v = f["base"] + off
        bbox = piou.bbox_of(f["mask"])
        v = piou.align_to_mask(v, f["anchor"], f["c2w"], f["K"], bbox, iters=3)
        sil = piou.silhouette(f["P"], v, f["rig_faces"], f["w"], f["h"])
        scores.append(piou._iou(sil, f["mask"]))
    return float(np.mean(scores))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--rig", default=str(ROOT / "data" / "anny" / "rig-fit.npz"))
    ap.add_argument("--iou-json", default=str(ROOT / "data" / "anny" / "iou-person2.json"),
                    help="沿用这里逐帧的 yaw，壳只改外轮廓")
    ap.add_argument("--frames", default="1,7,13,57,66,72", help="搜索用哪几帧（1 起）")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "data" / "anny" / "shell-person2.npz"))
    ap.add_argument("--json", default=str(ROOT / "data" / "anny" / "shell-person2.json"))
    ap.add_argument("--jointfix", type=float, default=ppf.JOINTFIX_STRENGTH)
    args = ap.parse_args()

    data = Path(args.data)
    rig = load_rig(Path(args.rig))
    normals = normals_of(rig)
    W = band_weights(rig)
    faces = rig["faces"]

    cam = piou.load_cameras(data / "transforms.json")
    jd = json.loads((data / "joints3d.json").read_text(encoding="utf-8"))
    scale = float(jd["scale"])
    joints_static = {k: np.asarray(v, dtype=np.float64) / scale for k, v in jd["joints"].items()}
    order, kps = ppf.load_keypoints(data / "keypoints.json")
    kp_of = dict(zip(order, kps))
    prev = json.loads(Path(args.iou_json).read_text(encoding="utf-8"))
    yaw_of = dict(zip(order, prev.get("yaw_deg") or [0.0] * len(order)))

    pick = {int(v) for v in args.frames.split(",")}
    names = [f for i, f in enumerate(order, 1) if i in pick]
    frames = []
    for name in names:
        args.yaw = float(yaw_of.get(name, 0.0))
        P, mask, w, h, anchor, base = frame_setup(data, cam, joints_static, kp_of, name, rig, args, scale)
        frames.append({"name": name, "P": P, "mask": mask, "w": w, "h": h, "anchor": anchor,
                       "base": base, "c2w": cam["cams"][name], "K": cam["K"], "rig_faces": faces})
        print("setup", name, "yaw", args.yaw)

    uniform = dict(ppf.DEFAULT_THICKNESS)
    p_u = np.array([uniform["torso"], uniform["torso"], uniform["torso"], uniform["arm"],
                    uniform["leg"], uniform["leg"], uniform["head"]])
    base_score = iou_of(W, normals, p_u, frames)
    print("uniform %.4f (torso %d / arm %d / leg %d / head %d mm)" % (
        base_score, uniform["torso"] * 1000, uniform["arm"] * 1000, uniform["leg"] * 1000, uniform["head"] * 1000))

    p = p_u.copy()
    best = base_score
    for rnd in range(1, args.rounds + 1):
        for k, band in enumerate(BANDS):
            for v in STEPS:
                trial = p.copy()
                trial[k] = v
                s = iou_of(W, normals, trial, frames)
                if s > best + 1e-5:
                    best, p = s, trial
            print("r%d %-9s -> %5.1f mm  iou %.4f" % (rnd, band, p[k] * 1000, best), flush=True)

    off = offsets_of(W, normals, p)
    np.savez_compressed(args.out, thickness=(W @ p).astype(np.float32), normals=normals.astype(np.float32),
                        params=p.astype(np.float32), bands=np.array(BANDS))
    Path(args.json).write_text(json.dumps({
        "frames": names,
        "params_m": {b: round(float(v), 4) for b, v in zip(BANDS, p)},
        "iou_field": round(best, 4),
        "iou_uniform": round(base_score, 4),
        "uniform_m": {k: round(float(v), 4) for k, v in uniform.items()},
        "how": "逐帧沿用 iou-person2.json 的 yaw；壳只改外轮廓；全分辨率剪影 iters=3 排序",
        "note": "厚度场按主导骨分区：躯干 3 带（z 分位 15/50/85，hat 插值）、臂 1、腿分大腿/小腿（膝高切）、头 1",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", args.out, "|", args.json)


if __name__ == "__main__":
    main()
