"""E8：把 Depth Pro 2（单目米制深度）在带真值的评测集上量一遍，看值不值得接线。

为什么单独一个脚本：模型要 python>=3.11 + torch>=2.7，主环境（.venv 3.10）装不进去，
所以跑在独立解释器里（.venv-dp2），GUI 只读它写出来的 JSON，不碰模型。

四种尺度口径（别混着报，混了就没有结论）：
  raw              模型原生米制输出，不做任何尺度修正
  global-median    整场一个尺度，取「全区 GT 中位 / 预测中位」
  global-lsq       整场一个尺度，最小二乘（对远景/天空敏感，通常更差）
  per-frame-median 每帧各自对齐，近似「每帧用 COLMAP 稀疏点拟合一次尺度」的上界
判据：abs_rel < 0.15 才值得接线（对照：本机 splatfacto 0.5005）。

用法：
    .venv-dp2\\Scripts\\python.exe scripts\\dp2-eval.py --model S --frames 120
    .venv-dp2\\Scripts\\python.exe scripts\\dp2-eval.py --model B --frames 40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / ".tools" / "ml-depth-pro-2" / "src"
WEIGHTS = ROOT / ".tools" / "ml-depth-pro-2" / "weights"
MIRROR = "https://hf-mirror.com/apple/{name}/resolve/main/{file}"
DEFAULT_DATA = ROOT / "data" / "eval_grid_120"
THRESHOLD = 0.15
SPLATFACTO_REF = 0.5005


def prepare_env() -> None:
    """先让内置 src 与离线模式生效，再 import 重依赖。"""
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def ensure_weights(model: str) -> Path:
    """权重按需从 HF 镜像拉，已存在就跳过（S 97MB / B 386MB / L 1.3GB / H 3.5GB）。"""
    name = "DepthPro2-" + model.upper()
    dst = WEIGHTS / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "model.safetensors"):
        p = dst / f
        if p.exists() and p.stat().st_size > 0:
            continue
        url = MIRROR.format(name=name, file=f)
        print(f"下载 {f} <- {url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, p.open("wb") as o:
            while True:
                b = r.read(1024 * 512)
                if not b:
                    break
                o.write(b)
        print(f"  完成 {p.stat().st_size} 字节", flush=True)
    return dst


def load_model(weights: Path):
    import torch
    from depth_pro_2.model import DepthPro2
    from safetensors.torch import load_file

    cfg = json.loads((weights / "config.json").read_text(encoding="utf-8"))
    model = DepthPro2(**cfg, precision=torch.float32)
    model.load_state_dict(load_file(str(weights / "model.safetensors")), strict=True)
    return model.eval(), torch.device("cpu")


def errors(pred, gt):
    """返回 (abs_rel, delta1)，都用绝对误差/相对误差的常规定义。"""
    import numpy as np

    rel = np.abs(pred - gt) / gt
    ratio = np.maximum(pred / gt, gt / pred)
    return float(rel.mean()), float((ratio < 1.25).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description="Depth Pro 2 深度量化（E8）")
    ap.add_argument("--model", default="S", choices=["S", "B", "L", "H"], help="S 最快最小，H 最强最大")
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="评测集目录，需含 transforms.json / images / depth")
    ap.add_argument("--frames", type=int, default=0, help="最多量多少帧，0 表示全部")
    ap.add_argument("--out", default="", help="结果 JSON，默认 results/dp2-<model>.json")
    args = ap.parse_args()

    prepare_env()
    import numpy as np
    import torch
    from PIL import Image
    from depth_pro_2.model import to_normalized_tensor

    data = Path(args.data)
    transforms = json.loads((data / "transforms.json").read_text(encoding="utf-8"))
    f_px = float(transforms.get("fl_x") or transforms.get("fl_y") or 0) or None
    images = sorted((data / "images").glob("*.png"))
    if args.frames:
        images = images[: args.frames]
    if not images:
        print(f"没有找到图像：{data / 'images'}", file=sys.stderr)
        return 2

    weights = ensure_weights(args.model)
    model, device = load_model(weights)
    print(f"{weights.name} | f_px={f_px} | {len(images)} 帧", flush=True)

    pairs = []
    t0 = time.time()
    for i, p in enumerate(images, 1):
        img = np.array(Image.open(p).convert("RGB"))
        with torch.no_grad():
            out = model.infer(to_normalized_tensor(img, device), f_px=f_px)
        pred = out["depth"].numpy().astype(np.float64)
        gt = np.load(data / "depth" / (p.stem + ".npy"))
        if gt.ndim == 3:
            gt = gt[..., 0]
        gt = gt.astype(np.float64)
        m = np.isfinite(gt) & np.isfinite(pred) & (gt > 1e-3) & (gt < 1e4) & (pred > 0)
        if m.sum() >= 100:
            pairs.append((p.stem, gt[m], pred[m]))
        if i % 20 == 0 or i == len(images):
            print(f"  {i}/{len(images)}", flush=True)
    elapsed = time.time() - t0
    if not pairs:
        print("没有有效像素，检查 GT 路径", file=sys.stderr)
        return 2

    raw = np.mean([errors(q, g)[0] for (_, g, q) in pairs])
    raw_d1 = np.mean([errors(q, g)[1] for (_, g, q) in pairs])
    per_abs, per_d1, per_scale = [], [], []
    for (_, g, q) in pairs:
        s = float(np.median(g) / np.median(q))
        per_abs.append(errors(q * s, g)[0])
        per_d1.append(errors(q * s, g)[1])
        per_scale.append(s)
    all_g = np.concatenate([g for (_, g, _) in pairs])
    all_q = np.concatenate([q for (_, _, q) in pairs])
    s_lsq = float((all_q * all_g).sum() / (all_q * all_q).sum())
    s_med = float(np.median(all_g) / np.median(all_q))
    glob_lsq = np.mean([errors(q * s_lsq, g)[0] for (_, g, q) in pairs])
    glob_lsq_d1 = np.mean([errors(q * s_lsq, g)[1] for (_, g, q) in pairs])
    glob_med = np.mean([errors(q * s_med, g)[0] for (_, g, q) in pairs])
    glob_med_d1 = np.mean([errors(q * s_med, g)[1] for (_, g, q) in pairs])

    # 部署口径：整场只有一个相似变换（COLMAP 给出的就是一整场尺度），
    # 所以判据看 global_median；per-frame 只是「每帧单独拟合」的诊断上界，多视角融合时用不了。
    deploy = float(glob_med)
    summary = {
        "model": "DepthPro2-" + args.model.upper(),
        "data": str(data),
        "frames": len(pairs),
        "seconds_per_frame": round(elapsed / len(pairs), 3),
        "f_px": f_px,
        "threshold_abs_rel": THRESHOLD,
        "reference": {"splatfacto_abs_rel": SPLATFACTO_REF},
        "metrics": {
            "raw": {"abs_rel": round(raw, 4), "delta1": round(raw_d1, 4)},
            "global_median": {"scale": round(s_med, 3), "abs_rel": round(glob_med, 4), "delta1": round(glob_med_d1, 4)},
            "global_lsq": {"scale": round(s_lsq, 3), "abs_rel": round(glob_lsq, 4), "delta1": round(glob_lsq_d1, 4)},
            "per_frame_median": {
                "abs_rel": round(float(np.mean(per_abs)), 4),
                "delta1": round(float(np.mean(per_d1)), 4),
                "scale_min": round(float(min(per_scale)), 3),
                "scale_max": round(float(max(per_scale)), 3),
            },
        },
        "deploy_abs_rel": round(deploy, 4),
        "verdict": "wire" if deploy < THRESHOLD else "skip",
        "verdict_note": (
            "部署口径（整场一个尺度）abs_rel=%.4f，%s阈值 %.2f；每帧单独拟合的上界 %.4f（多视角用不了）；对照 splatfacto %.4f"
            % (deploy, "低于" if deploy < THRESHOLD else "高于", THRESHOLD, float(np.mean(per_abs)), SPLATFACTO_REF)
        ),
    }
    print(json.dumps(summary["metrics"], ensure_ascii=False, indent=2))
    print(summary["verdict_note"])

    out = Path(args.out) if args.out else ROOT / "results" / f"dp2-{args.model.lower()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "per_frame": [{"frame": n, "median_scale": round(float(np.median(g) / np.median(q)), 4)} for (n, g, q) in pairs]},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
