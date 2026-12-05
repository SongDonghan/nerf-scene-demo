#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把多帧的人脸特征点三角化成 3D（COLMAP 单位）。

    .venv/Scripts/python.exe scripts/person-face-triangulate.py \
        --data data/ns/person2 --landmarks data/ns/person2/face-landmarks.json \
        --out data/anny/face-landmarks3d.json

同一个特征点在 120 帧里（人是在转的）被同一台标定相机看到，理论上每个点都有
一束射线，三角化就能拿到深度——这正是单张正面照做不到的那一维。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import importlib.util


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


piou = load_module("piou", ROOT / "scripts" / "person-iou.py")


def triangulate(Ps, uvs, min_views=4, thr=4.0):
    """DLT + 两轮外点剔除，返回 (X, inlier 掩码, rms)。"""
    A = []
    for P, uv in zip(Ps, uvs):
        A.append(uv[0] * P[2] - P[0])
        A.append(uv[1] * P[2] - P[1])
    A = np.asarray(A, np.float64)
    _, _, vt = np.linalg.svd(A)
    X = vt[-1]
    X = X[:3] / (X[3] + 1e-12)

    def reproj(X):
        errs = []
        for P, uv in zip(Ps, uvs):
            p, dep = piou.project(P, X[None, :])
            errs.append(np.linalg.norm(p[0] - uv) if dep[0] > 0 else 1e9)
        return np.asarray(errs)

    errs = reproj(X)
    for _ in range(2):
        keep = errs < thr
        if keep.sum() < min_views:
            return None, keep, float("inf")
        A = []
        for P, uv in zip([p for p, k in zip(Ps, keep) if k], [u for u, k in zip(uvs, keep) if k]):
            A.append(uv[0] * P[2] - P[0])
            A.append(uv[1] * P[2] - P[1])
        _, _, vt = np.linalg.svd(np.asarray(A))
        X = vt[-1]
        X = X[:3] / (X[3] + 1e-12)
        errs = reproj(X)
    keep = errs < thr
    rms = float(np.sqrt(np.mean(errs[keep] ** 2))) if keep.any() else float("inf")
    return X, keep, rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--landmarks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-views", type=int, default=4)
    ap.add_argument("--thr", type=float, default=4.0)
    args = ap.parse_args()

    data = Path(args.data)
    cams = piou.load_cameras(data / "transforms.json")
    lm = json.loads(Path(args.landmarks).read_text(encoding="utf-8"))

    views = []
    for fr in lm["frames"]:
        name = fr["file"]
        if name not in cams["cams"]:
            continue
        P = piou.proj_matrix(cams["cams"][name], cams["K"])
        views.append((P, np.asarray(fr["landmarks"], np.float64)))
    print("可用视角：%d 帧" % len(views))
    if len(views) < args.min_views:
        raise SystemExit("视角太少")

    n = min(v[1].shape[0] for v in views)
    pts, info = [], []
    for k in range(n):
        Ps = [v[0] for v in views]
        uvs = [v[1][k] for v in views]
        X, keep, rms = triangulate(Ps, uvs, args.min_views, args.thr)
        if X is None:
            pts.append([np.nan] * 3)
            info.append({"i": k, "n": int(keep.sum()), "rms": None})
            continue
        pts.append(X.tolist())
        info.append({"i": k, "n": int(keep.sum()), "rms": rms})
    pts = np.asarray(pts, np.float64)
    ok = np.isfinite(pts[:, 0])
    rms = np.array([i["rms"] if i["rms"] is not None else np.nan for i in info], np.float64)
    nv = np.array([i["n"] for i in info], np.int32)
    print("三角化成功 %d/%d 点，中位 rms %.2f px，中位视角数 %d"
          % (ok.sum(), n, np.nanmedian(rms[ok]) if ok.any() else -1, int(np.median(nv))))

    out = {
        "points": np.where(ok[:, None], pts, np.nan).tolist(),
        "ok": ok.tolist(),
        "rms_px": np.where(np.isfinite(rms), rms, None).tolist(),
        "views": nv.tolist(),
        "n_cams": len(views),
        "note": "COLMAP 单位；rms_px 是参与三角化各帧的重投影误差中位",
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out), encoding="utf-8")
    print("→", args.out)


if __name__ == "__main__":
    main()
