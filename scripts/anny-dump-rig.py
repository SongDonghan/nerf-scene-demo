"""把 Anny 的静止姿态（网格 + 104 骨 + 蒙皮权重）导出成 .npz，供 Blender 端建骨架用。

用法：
    .venv/Scripts/python.exe scripts/anny-dump-rig.py --out data/anny/rig-rest.npz
"""
import argparse
import os

os.environ.setdefault("ANNY_CACHE_DIR", os.path.join(os.path.dirname(__file__), "..", ".tools", "anny-cache"))
os.environ.setdefault("WARP_CACHE_PATH", os.path.join(os.path.dirname(__file__), "..", ".tools", "warp-cache"))

import numpy as np
import torch

import anny


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/anny/rig-rest.npz")
    ap.add_argument("--rig", default="anny")
    ap.add_argument("--topology", default="anny")
    ap.add_argument("--fit", default="", help="anny-fit.py 给的 phenotypes JSON；空则用默认体型")
    args = ap.parse_args()

    model = anny.Anny(rig=args.rig, topology=args.topology)
    model = model.cpu()

    labels = list(model.bone_labels)
    parents = [int(p) for p in model.bone_parents]  # list，不是 tensor
    fit = {}
    if args.fit:
        import json
        report = json.loads(open(args.fit, encoding="utf-8").read())
        fit = {k: float(v) for k, v in report["phenotypes"].items() if k in model.phenotype_labels}
        print("phenotypes:", fit)
        with torch.no_grad():
            out = model(phenotype_kwargs=fit)
        heads = out["rest_bone_heads"][0].detach().cpu().numpy().astype(np.float32)
        verts = out["rest_vertices"][0].detach().cpu().numpy().astype(np.float32)
    else:
        heads = model.template_bone_heads.detach().cpu().numpy().astype(np.float32)
        verts = model.template_vertices.detach().cpu().numpy().astype(np.float32)
    # anny 没有 template_bone_tails：用子骨的 head 当 tail，叶子骨给 3 cm 残端
    tails = np.zeros_like(heads)
    children = {p: [i for i, q in enumerate(parents) if q == p] for p in set(parents)}
    for i in range(len(labels)):
        kids = children.get(i, [])
        if kids:
            tails[i] = heads[kids].mean(axis=0)
        else:
            direction = heads[i] - heads[parents[i]] if parents[i] >= 0 else np.array([0, 0, 1], np.float32)
            norm = np.linalg.norm(direction)
            tails[i] = heads[i] + (direction / norm * 0.03 if norm > 1e-6 else np.array([0, 0, 0.03], np.float32))
    faces = model.faces.detach().cpu().numpy().astype(np.int32)
    v_idx = model.vertex_bone_indices.detach().cpu().numpy().astype(np.int32)
    v_w = model.vertex_bone_weights.detach().cpu().numpy().astype(np.float32)

    order = np.argsort(heads[:, 1])
    print("bones", len(labels))
    print("spine/collar chain (sorted by height):")
    for i in order:
        name = labels[i]
        if name.startswith(("spine", "neck", "clavicle", "shoulder01", "head", "pelvis")):
            p = parents[i]
            print(f"  {i:3d} {name:14s} head={np.round(heads[i], 3)} parent={labels[p] if p >= 0 else '-'}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        labels=np.array(labels, dtype=object),
        parents=np.array(parents, dtype=np.int32),
        heads=heads,
        tails=tails,
        vertices=verts,
        faces=faces,
        bone_indices=v_idx,
        bone_weights=v_w,
    )
    print("saved", args.out, os.path.getsize(args.out), "bytes")
    print("verts", verts.shape, "faces", faces.shape, "influences", v_idx.shape[1])


if __name__ == "__main__":
    main()
