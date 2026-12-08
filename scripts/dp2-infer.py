"""Depth Pro 2 单图出深度：把 README 里那一步做成一张能看的图。

产物（全部写进 --out 目录）：
  <stem>-depth.png    彩色深度图，近处红、远处蓝（README 的配色）
  <stem>-depth16.png  16 位反深度灰度，近处白、远处黑（配合三方工具用）
  <stem>-depth.npy    float32 米制深度，相机 z 方向
  <stem>-cloud.ply    由深度反投影出来的彩色点云，3D 里能转着看
  <stem>-meta.json    这次跑的参数与统计，GUI 只读这个文件

用法（在仓库根目录）：
    .venv-dp2/Scripts/python.exe scripts/dp2-infer.py --image a.jpg --out results/dp2-infer/x
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / ".tools" / "ml-depth-pro-2" / "src"
WEIGHTS = ROOT / ".tools" / "ml-depth-pro-2" / "weights"
MAX_POINTS = 300_000


def prepare_env() -> None:
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def load_model(model: str):
    """和一个已经下好的权重目录对上，没下过就报清楚要下哪个。"""
    import torch
    from depth_pro_2.model import DepthPro2
    from safetensors.torch import load_file

    wdir = WEIGHTS / ("DepthPro2-" + model.upper())
    cfg_path = wdir / "config.json"
    w_path = wdir / "model.safetensors"
    if not cfg_path.exists() or not w_path.exists():
        raise SystemExit("权重不在 " + str(wdir) + "，先跑一次 scripts/dp2-eval.py --model " + model + " 让它下载")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    net = DepthPro2(**cfg, precision=torch.float32)
    net.load_state_dict(load_file(str(w_path)), strict=True)
    return net.eval(), torch.device("cpu")


def colorize(depth, lo, hi):
    """近处红、远处蓝：turbo 在 1 处是红，所以取 1-normalized。"""
    import matplotlib
    import numpy as np

    norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    cmap = matplotlib.colormaps["turbo"]
    rgb = cmap(1.0 - norm)[..., :3]
    return (rgb * 255.0 + 0.5).astype(np.uint8)


def write_ply(path: Path, xyz, rgb) -> None:
    """二进制 PLY，xyz float32 + rgb uchar，MeshLab/CloudCompare 直接开。"""
    import numpy as np

    n = xyz.shape[0]
    head = (
        "ply\nformat binary_little_endian 1.0\n"
        "element vertex " + str(n) + "\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["red"], rec["green"], rec["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with path.open("wb") as f:
        f.write(head.encode("ascii"))
        f.write(rec.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description="Depth Pro 2 单图深度图")
    ap.add_argument("--image", required=True, help="输入图片路径")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--model", default="S", choices=["S", "B", "L", "H"])
    ap.add_argument("--focal", type=float, default=0.0, help="已知焦距（像素），0 表示让模型自己估")
    args = ap.parse_args()

    prepare_env()
    import numpy as np
    import torch
    from PIL import Image
    from depth_pro_2.model import to_normalized_tensor
    from depth_pro_2.utils import load_rgb

    src = Path(args.image)
    if not src.exists():
        print("图片不存在：" + str(src), file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    net, device = load_model(args.model)
    img, f_exif = load_rgb(src)
    h, w = img.shape[:2]
    Image.fromarray(img).save(out / "input.png")
    # 模型自带的 FOV 头这次没随权重下发（net.fov 是 None），焦距只能从 EXIF 拿；
    # 没有 EXIF 就按 60 度水平视场假设一个：颜色图不受影响，米制深度按比例缩。
    if args.focal:
        f_px, f_src = float(args.focal), "手动输入"
    elif f_exif:
        f_px, f_src = float(f_exif), "EXIF"
    else:
        f_px, f_src = float(w) * 0.866, "按 60 度视场假设"
    with torch.no_grad():
        pred = net.infer(to_normalized_tensor(img, device), f_px=f_px)
    depth = pred["depth"].detach().cpu().numpy().astype(np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    seconds = time.time() - t0

    finite = depth[np.isfinite(depth) & (depth > 0)]
    if finite.size < 100:
        print("几乎没有有效深度像素", file=sys.stderr)
        return 2
    lo = float(np.percentile(finite, 2))
    hi = float(np.percentile(finite, 98))
    color = colorize(depth, lo, hi)
    stem = src.stem
    p_color = out / (stem + "-depth.png")
    Image.fromarray(color).save(p_color)

    # 16 位反深度：近处白、远处黑，按住 lo/hi 拉伸
    inv = np.zeros_like(depth)
    m = np.isfinite(depth) & (depth > 0)
    inv[m] = np.clip((hi - depth[m]) / max(hi - lo, 1e-6), 0.0, 1.0)
    p16 = out / (stem + "-depth16.png")
    Image.fromarray((inv * 65535.0 + 0.5).astype(np.uint16)).save(p16)

    p_npy = out / (stem + "-depth.npy")
    np.save(p_npy, depth)

    # 反投影成点云：相机 z 朝前，图像 y 朝下（和 3DGS 的相机约定一致）
    step = max(1, int(np.ceil(np.sqrt(m.sum() / MAX_POINTS))))
    vs, us = np.mgrid[0:h:step, 0:w:step]
    d = depth[vs, us]
    ok = np.isfinite(d) & (d > 0) & (d < hi * 4.0)
    us, vs, d = us[ok].astype(np.float32), vs[ok].astype(np.float32), d[ok]
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    xyz = np.stack([(us - cx) * d / f_px, (vs - cy) * d / f_px, d], axis=1)
    p_ply = out / (stem + "-cloud.ply")
    write_ply(p_ply, xyz, color[vs.astype(int), us.astype(int)])

    meta = {
        "model": "DepthPro2-" + args.model.upper(),
        "image": src.name,
        "width": w,
        "height": h,
        "seconds": round(seconds, 2),
        "f_px": round(f_px, 1),
        "focal_source": f_src,
        "depth_min": round(float(finite.min()), 3),
        "depth_max": round(float(np.percentile(finite, 99.9)), 3),
        "clip": [round(lo, 3), round(hi, 3)],
        "points": int(xyz.shape[0]),
        "files": {
            "input": "input.png",
            "color": p_color.name,
            "depth16": p16.name,
            "npy": p_npy.name,
            "ply": p_ply.name,
        },
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out / (stem + "-meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
