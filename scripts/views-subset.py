"""按「等角度抽帧」把一份 nerfstudio 数据集裁成少图子集。

为什么需要它：少图实验（3 / 6 / 30 张）每次都要一份独立数据集，手改 transforms.json 容易把
`frames` 顺序、`ply_file_path`、点云可见性搞错。这里一次性做三件事——抽帧、复制图、按「至少
被 N 个保留视角看到」过滤稀疏点云——产物直接能被 splatfacto 吃。

用法：

    .venv\\Scripts\\python.exe scripts/views-subset.py --data data/ns/person2 --out data/subsets/person2_06 --views 6

注意：只按帧序等间隔取样，不按方位角排序（实拍数据集帧序就是绕场一周，等间隔即可；若数据集的
帧序有回跳，先用 ns-video.py 的 choose_up / 方位角排序思路，别指望这个脚本）。
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def read_ply(path: Path):
    """读带颜色的点云 PLY。

    nerfstudio 的 `sparse_pc.ply` 可能是 ascii 也可能是 binary，字段名有 uchar/uint8 两种写法，
    所以这里交给 trimesh 解析，不自己抠字节（第一版按 binary 硬解，遇到 ascii 直接 reshape 报错）。
    """
    import trimesh

    loaded = trimesh.load(str(path), process=False)
    xyz = np.asarray(loaded.vertices, dtype=np.float64)
    colors = getattr(loaded.visual, "vertex_colors", None)
    if colors is None or len(colors) != len(xyz):
        rgb = np.full((len(xyz), 3), 128, dtype=np.uint8)
    else:
        rgb = np.asarray(colors)[:, :3].astype(np.uint8)
    return xyz, rgb


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    import trimesh

    cloud = trimesh.PointCloud(np.asarray(xyz, dtype=np.float64), colors=np.asarray(rgb, dtype=np.uint8))
    cloud.export(str(path), file_type="ply")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="源数据集目录（含 transforms.json）")
    ap.add_argument("--out", required=True, help="输出子集目录")
    ap.add_argument("--views", type=int, default=6, help="保留几张图（等间隔取样）")
    ap.add_argument("--index", default="", help="显式指定帧号，逗号分隔（例如 0,40,80）；给了就不看 --views")
    ap.add_argument("--min-seen", type=int, default=2, help="稀疏点至少被几个保留视角看到才留")
    args = ap.parse_args()

    src = Path(args.data).resolve()
    out = Path(args.out).resolve()
    tj = json.loads((src / "transforms.json").read_text(encoding="utf-8"))
    frames = tj["frames"]
    count = len(frames)
    if args.index.strip():
        idx = sorted({int(x) for x in args.index.replace(" ", "").split(",") if x != ""})
        bad = [i for i in idx if i < 0 or i >= count]
        if bad:
            raise SystemExit(f"帧号越界 {bad}，源数据集只有 {count} 帧（0~{count - 1}）")
        if not idx:
            raise SystemExit("--index 是空的")
    else:
        keep = int(args.views)
        if keep >= count:
            raise SystemExit(f"--views {keep} 不小于源帧数 {count}，没必要抽子集")
        idx = [round(i * count / keep) for i in range(keep)]
        idx = sorted({min(i, count - 1) for i in idx})

    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    picked = []
    for i in idx:
        fr = frames[i]
        name = Path(fr["file_path"]).name
        shutil.copyfile(src / "images" / name, out / "images" / name)
        picked.append({"file_path": f"images/{name}",
                       "transform_matrix": fr["transform_matrix"]})

    sub = dict(tj)
    sub["frames"] = picked
    sub["ply_file_path"] = "sparse_pc.ply"
    (out / "transforms.json").write_text(json.dumps(sub, indent=2), encoding="utf-8")

    ply_src = src / (tj.get("ply_file_path") or "sparse_pc.ply")
    kept_pts = 0
    if ply_src.exists():
        xyz, rgb = read_ply(ply_src)
        seen = np.zeros(len(xyz), dtype=np.int32)
        for fr in picked:
            m = np.asarray(fr["transform_matrix"], dtype=np.float64)  # c2w，OpenGL 约定
            w2c = np.linalg.inv(m)
            cam = xyz @ w2c[:3, :3].T + w2c[:3, 3]   # 到相机系
            z = -cam[:, 2]                            # OpenGL：相机看向 -z
            fwd = (z > 1e-6) & (np.abs(cam[:, 0]) / np.maximum(z, 1e-6) < 1.0) \
                & (np.abs(cam[:, 1]) / np.maximum(z, 1e-6) < 1.0)
            seen += fwd.astype(np.int32)
        mask = seen >= int(args.min_seen)
        kept_pts = int(mask.sum())
        write_ply(out / "sparse_pc.ply", xyz[mask], rgb[mask])

    print(f"[views-subset] {src.name}: {count} 帧 -> {len(picked)} 帧 {idx}")
    print(f"[views-subset] 点云 {kept_pts} 点 -> {out / 'sparse_pc.ply'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())