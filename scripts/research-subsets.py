"""按方位角从数据集里抽子集，用于「采集覆盖度 → 重建质量」研究。

用法：
    .venv\Scripts\python.exe scripts\research-subsets.py --src data\synthetic_tex --out data\subsets --counts 6,10,15,20,25,30

两种抽法：
    --mode sweep  （默认）按方位角排序后取前 k 张 —— 模拟「只扫了一小段」
    --mode spread 按方位角均匀取 k 张 —— 模拟「均匀但稀疏」

输出 data/subsets/<mode>_<k>/：transforms.json + images/（硬链接，不占额外空间）+ 一份 _coverage.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np


def azimuths(frames):
    pos = np.array([np.array(f["transform_matrix"], dtype=float)[:3, 3] for f in frames])
    az = (np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) + 360.0) % 360.0
    return pos, az


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/synthetic_tex")
    ap.add_argument("--out", default="data/subsets")
    ap.add_argument("--counts", default="6,10,15,20,25,30")
    ap.add_argument("--mode", default="sweep", choices=["sweep", "spread"])
    args = ap.parse_args()

    src = Path(args.src)
    meta = json.loads((src / "transforms.json").read_text(encoding="utf-8"))
    frames = meta["frames"]
    pos, az = azimuths(frames)
    order = np.argsort(az)

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    for k in [int(x) for x in args.counts.split(",") if x.strip()]:
        k = min(k, len(frames))
        if args.mode == "sweep":
            idx = order[:k]
        else:
            step = (len(frames) - 1) / max(k - 1, 1)
            idx = order[np.round(np.arange(k) * step).astype(int)]
        idx = sorted(int(i) for i in idx)

        dst = out_root / ("%s_%02d" % (args.mode, k))
        if dst.exists():
            shutil.rmtree(dst)
        (dst / "images").mkdir(parents=True)

        new_meta = dict(meta)
        new_frames = []
        for i in idx:
            f = frames[i]
            rel = f["file_path"]
            name = Path(rel).name
            src_file = src / rel
            link = dst / "images" / name
            try:
                os.link(src_file, link)
            except OSError:
                shutil.copy2(src_file, link)
            nf = dict(f)
            nf["file_path"] = "images/" + name
            new_frames.append(nf)
        new_meta["frames"] = new_frames
        (dst / "transforms.json").write_text(json.dumps(new_meta, indent=2), encoding="utf-8")

        az_sel = np.sort(az[idx])
        covered = float(az_sel[-1] - az_sel[0])
        cov = {
            "mode": args.mode, "k": len(idx), "src": str(src),
            "az_min": round(float(az_sel[0]), 2), "az_max": round(float(az_sel[-1]), 2),
            "coverage_deg": round(covered, 2),
            "radius": [round(float(np.linalg.norm(pos[idx][:, :2], axis=1).min()), 3),
                       round(float(np.linalg.norm(pos[idx][:, :2], axis=1).max()), 3)],
            "indices": idx,
            "files": [Path(frames[i]["file_path"]).name for i in idx],
        }
        (dst / "_coverage.json").write_text(json.dumps(cov, indent=2), encoding="utf-8")
        print("[ok] %-14s k=%2d 方位角 %.1f~%.1f（覆盖 %.1f deg）" % (
            dst.name, len(idx), az_sel[0], az_sel[-1], covered))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
