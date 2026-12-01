"""主动采集规划器（创新点 B）：给定已有视角，选下一张图拍哪儿。

三个打分器（见 docs/INNOVATION.md §2.2）：

  gap     几何空隙：候选方位角到最近已有视角的角距离，越大越有信息
  random  随机（基线）
  oracle  上界：候选视角的 GT 与「已有视角里最像的那张 GT」差得越多越有信息（只有合成场景能算）

候选池是评测网格（3° 一个视角）的图像，与评测同源 —— 所以「选中的视角」= 「会被评测的视角」，
闭环实验里可以直接观察到收益。

用法：
    # 从 6 张 seed 出发，规划 4 张，写成可直接训练的数据集
    python scripts/research-active-capture.py --seed-dir data/subsets/sweep_06 ^
        --candidates data/eval_grid_120 --budget 4 --strategy gap --out-data data/active/gap

    # 只打印计划（不复制图片）
    python scripts/research-active-capture.py --seed-dir data/subsets/sweep_06 --budget 4 --dry-run
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def azimuth_deg(matrix) -> float:
    m = np.asarray(matrix, dtype=float)
    x, z = m[0, 3], m[2, 3]
    # 与 research-cross-eval.py 一致：atan2(z, x)，即生成器里的 θ
    return (math.degrees(math.atan2(z, x)) + 360.0) % 360.0


def ang_dist(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def load_frames(dataset: Path) -> list:
    meta = json.loads((dataset / "transforms.json").read_text(encoding="utf-8"))
    out = []
    for fr in meta["frames"]:
        img = dataset / fr["file_path"]
        if not img.exists():
            continue
        out.append({"az": azimuth_deg(fr["transform_matrix"]), "path": img,
                    "frame": fr, "name": Path(fr["file_path"]).name})
    return out


def psnr_gray(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def structure(img: np.ndarray, scale: int) -> np.ndarray:
    """降采样到「结构层」：高频散斑在不同视角间本就不可比，直接比像素会让 oracle 失效。"""
    h, w = img.shape
    h2, w2 = (h // scale) * scale, (w // scale) * scale
    return img[:h2, :w2].reshape(h2 // scale, scale, w2 // scale, scale).mean(axis=(1, 3))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-dir", required=True, help="已有视角的数据集目录（含 transforms.json）")
    ap.add_argument("--candidates", default="data/eval_grid_120", help="候选视角的数据集目录")
    ap.add_argument("--budget", type=int, default=4, help="要新增几张")
    ap.add_argument("--strategy", choices=["gap", "random", "oracle"], default="gap")
    ap.add_argument("--lambda-diverse", type=float, default=0.25, help="已选视角附近的候选降权强度")
    ap.add_argument("--out", default=None, help="计划 json 输出路径")
    ap.add_argument("--out-data", default=None, help="把 seed + 选中视角写成新数据集目录")
    ap.add_argument("--oracle-scale", type=int, default=8, help="oracle 打分前降采样倍数（只看结构层）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    seeds = load_frames(Path(args.seed_dir))
    cands = load_frames(Path(args.candidates))
    if not seeds or not cands:
        raise SystemExit("[错误] seed 或 candidates 里没有可用帧")

    seed_az = [s["az"] for s in seeds]
    # 候选里排除与 seed 重合的（同一方位角 ±0.5°）
    cands = [c for c in cands if min(ang_dist(c["az"], a) for a in seed_az) > 0.5]

    # oracle 需要候选 GT 与 seed GT 的像素差异，先把图读成灰度
    if args.strategy == "oracle":
        seed_imgs = [structure(np.asarray(Image.open(s["path"]).convert("L"), dtype=np.float32) / 255.0, args.oracle_scale) for s in seeds]
        cand_imgs = [structure(np.asarray(Image.open(c["path"]).convert("L"), dtype=np.float32) / 255.0, args.oracle_scale) for c in cands]
        if len(cand_imgs[0].shape) and cand_imgs[0].shape != seed_imgs[0].shape:
            raise SystemExit("[错误] 候选图与 seed 图尺寸不一致，oracle 打分不可用")

    chosen = []
    chosen_az = list(seed_az)
    remaining = list(range(len(cands)))
    for step in range(args.budget):
        best_i, best_s, best_detail = None, -1e9, {}
        for i in remaining:
            c = cands[i]
            gap = min(ang_dist(c["az"], a) for a in chosen_az)
            if args.strategy == "random":
                score = random.random()
                detail = {"gap": round(gap, 2)}
            elif args.strategy == "gap":
                score = gap
                detail = {"gap": round(gap, 2)}
            else:  # oracle：与已选 GT 的最大差异（PSNR 越低信息越多）
                dmin = min(psnr_gray(cand_imgs[i], seed_imgs[j]) for j in range(len(seed_imgs)))
                score = -dmin
                detail = {"gap": round(gap, 2), "min_psnr_to_seed": round(dmin, 2)}
            # 多样性惩罚：离已选视角越近扣分越多
            penalty = args.lambda_diverse * (1.0 / max(gap, 1.0)) * 100.0
            total = score - penalty
            if total > best_s:
                best_s, best_i, best_detail = total, i, detail
        if best_i is None:
            break
        chosen.append({**cands[best_i], "score": round(best_s, 3), **best_detail})
        chosen_az.append(cands[best_i]["az"])
        remaining.remove(best_i)

    plan = {
        "strategy": args.strategy,
        "seed_dir": str(args.seed_dir),
        "candidates": str(args.candidates),
        "seed_azimuths": [round(a, 2) for a in sorted(seed_az)],
        "added": [{"azimuth": round(c["az"], 2), "file": c["name"],
                   "score": c["score"], **{k: v for k, v in c.items() if k in ("gap", "min_psnr_to_seed")}} for c in chosen],
    }
    print("[规划] 策略 %s，已有 %d 张 → 新增 %d 张" % (args.strategy, len(seeds), len(chosen)))
    print("  已有方位角: %s" % ", ".join("%.1f" % a for a in sorted(seed_az)))
    for c in chosen:
        extra = "  gap=%.1f" % c["gap"] if "gap" in c else ""
        if "min_psnr_to_seed" in c:
            extra += "  与已有最像的一张=%.1f dB" % c["min_psnr_to_seed"]
        print("  + az=%6.1f   %s%s" % (c["az"], c["name"], extra))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print("[计划] %s" % args.out)

    if args.out_data and not args.dry_run:
        out = Path(args.out_data)
        (out / "images").mkdir(parents=True, exist_ok=True)
        frames = []
        for s in seeds:
            dst = out / "images" / s["name"]
            shutil.copy2(s["path"], dst)
            frames.append({"file_path": "images/" + s["name"], "transform_matrix": s["frame"]["transform_matrix"]})
        for k, c in enumerate(chosen):
            name = "added_%02d_az%03d.png" % (k, int(round(c["az"])))
            shutil.copy2(c["path"], out / "images" / name)
            frames.append({"file_path": "images/" + name, "transform_matrix": c["frame"]["transform_matrix"]})
        src_meta = json.loads((Path(args.candidates) / "transforms.json").read_text(encoding="utf-8"))
        meta = {k: src_meta[k] for k in ("fl_x", "fl_y", "cx", "cy", "w", "h", "camera_model") if k in src_meta}
        meta["frames"] = frames
        meta["active_capture"] = plan
        (out / "transforms.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print("[数据集] %s（%d 张）" % (out, len(frames)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
