"""放开围度：muscle / weight 这两个 phenotype 用轮廓 IoU 直接搜。

为什么要单独一个脚本：骨段长对 muscle / weight 几乎不敏感（它们主要改围度），
把它们塞进 anny-fit.py 的段长残差里只会被顶到边界。围度只能靠轮廓量，
所以这里换目标函数——把解码出来的网格摆成照片的姿势、投影成剪影、和 mask 算 IoU，
在 muscle × weight 的粗网格上搜最像的那个点。

坐标与姿态化复用 scripts/person-iou.py（模块名带连字符，只能用 importlib 加载）。

已知偏差：mask 是穿羽绒服的剪影，围度会被衣服撑大；这里选的是「和这身衣服最像」，
不代表裸模围度等于本人围度。要贴身穿着的期望，得拿贴身照或者把衣服厚度扣掉再拟合。

用法
  .venv/Scripts/python.exe scripts/anny-girth.py --fit data/anny/fit-person2.json --frames 8
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("ANNY_CACHE_DIR", str(Path(".tools/anny-cache").resolve()))
os.environ.setdefault("WARP_CACHE_PATH", str(Path(".tools/warp-cache").resolve()))


def load_iou_module():
    here = Path(__file__).with_name("person-iou.py")
    spec = importlib.util.spec_from_file_location("person_iou", here)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def build_rig(model, kw: dict) -> dict:
    """按给定 phenotype 解出一套静止姿态的蒙皮数据，字段和 anny-dump-rig.py 的 npz 一致。"""
    import torch

    with torch.no_grad():
        out = model(phenotype_kwargs=kw)
    heads = out["rest_bone_heads"][0].detach().cpu().numpy()
    verts = out["rest_vertices"][0].detach().cpu().numpy()
    labels = [str(x) for x in model.bone_labels]
    parents = np.asarray([int(p) for p in model.bone_parents], dtype=np.int64)
    children = {p: [i for i, q in enumerate(parents) if q == p] for p in set(parents.tolist())}
    tails = np.zeros_like(heads)
    for i in range(len(labels)):
        kids = children.get(i, [])
        if kids:
            tails[i] = heads[kids].mean(axis=0)
        else:
            d = heads[i] - heads[parents[i]] if parents[i] >= 0 else np.array([0.0, 0.0, 1.0])
            n = float(np.linalg.norm(d))
            tails[i] = heads[i] + (d / n * 0.03 if n > 1e-6 else np.array([0.0, 0.0, 0.03]))
    return {
        "labels": labels,
        "parents": parents,
        "heads": heads.astype(np.float64),
        "tails": tails.astype(np.float64),
        "verts": verts.astype(np.float64),
        "faces": model.faces.detach().cpu().numpy().astype(np.int32),
        "bone_idx": model.vertex_bone_indices.detach().cpu().numpy().astype(np.int64),
        "bone_w": model.vertex_bone_weights.detach().cpu().numpy().astype(np.float64),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="data/anny/fit-person2.json")
    ap.add_argument("--data", default="data/ns/person2")
    ap.add_argument("--frames", type=int, default=8, help="每个组合评几帧（均匀抽）")
    ap.add_argument("--grid", default="0.2,0.4,0.6,0.8", help="muscle 与 weight 各搜这些格子")
    ap.add_argument("--out", default="data/anny/fit-person2-girth.json")
    args = ap.parse_args()

    import cv2  # noqa: F401  (person-iou 里用到，先确认存在)
    import torch
    import anny

    piou = load_iou_module()
    data = Path(args.data)
    jd = json.loads((data / "joints3d.json").read_text(encoding="utf-8"))
    joints = {k: np.asarray(v, dtype=np.float64) for k, v in jd["joints"].items()}
    cam = piou.load_cameras(data / "transforms.json")

    files = sorted(cam["cams"])
    step = max(1, len(files) // args.frames)
    files = files[::step][: args.frames]

    report = json.loads(Path(args.fit).read_text(encoding="utf-8"))
    base = {k: float(v) for k, v in report["phenotypes"].items()}

    model = anny.Anny(rig="anny", topology="anny", local_changes="none", facial_actions="none")
    model.eval()
    grid = [float(x) for x in args.grid.split(",")]

    results = []
    best = None
    for muscle, weight in itertools.product(grid, grid):
        kw = dict(base)
        kw["muscle"] = muscle
        kw["weight"] = weight
        rig = build_rig(model, kw)
        vp, _, diag = piou.pose_mesh(rig, joints)
        idx = diag["idx"]
        anchor = (diag["posed_heads"][idx["upperleg01.L"]] + diag["posed_heads"][idx["upperleg01.R"]]) / 2.0
        ious = []
        for name in files:
            mpath = data / "masks" / Path(name).with_suffix(".png").name
            if not mpath.is_file():
                continue
            mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
            mask = (mask > 127).astype(np.uint8) * 255
            mb = piou.bbox_of(mask)
            if mb is None:
                continue
            P = piou.proj_matrix(cam["cams"][name], cam["K"])
            vpa = piou.align_to_mask(vp, anchor, cam["cams"][name], cam["K"], mb)
            sil = piou.silhouette(P, vpa, rig["faces"], cam["w"], cam["h"])
            ious.append(piou._iou(sil, mask))
        mean = float(np.mean(ious)) if ious else 0.0
        results.append({"muscle": muscle, "weight": weight, "iou_mean": round(mean, 4), "frames": len(ious)})
        print(f"muscle={muscle:.1f} weight={weight:.1f}  IoU={mean:.4f}  ({len(ious)} frames)")
        if best is None or mean > best["iou_mean"]:
            best = {"muscle": muscle, "weight": weight, "iou_mean": mean}
        del rig, vp

    out = {
        "source_fit": str(args.fit),
        "base_phenotypes": base,
        "chosen": {"muscle": best["muscle"], "weight": best["weight"], "iou_mean": round(best["iou_mean"], 4)},
        "grid": results,
        "frames": len(files),
        "note": "mask 是穿羽绒服的剪影；这里挑的是「和这身衣服最像」的围度，不等于裸模围度。",
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("best:", out["chosen"])
    print("->", path)


if __name__ == "__main__":
    main()
