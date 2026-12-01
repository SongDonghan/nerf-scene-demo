"""频谱感知评测（创新点 A）：把跨视角 PSNR 拆成「结构（低频）」与「细节（高频）」。

为什么需要：见 docs/RESEARCH.md §2.4 —— 这套合成场景换 3° 两�� GT 自己就只剩 15.38 dB，
单值 PSNR 分不清「模型崩了」和「高频细节本来就不可能复现」。本脚本对 GT 与渲染图做
频域高斯低通，逐八度带算 PSNR，输出：

  PSNR_f        截止频率 f 下的带限 PSNR（只看到 f 以下频率时还原得多准）
  PSNR_band_k   第 k 个八度带的 PSNR（该频段自身还原得怎样）
  BL-PSNR       按 GT 频带能量加权的总分
  f_eff20/30    PSNR_f >= 20/30 dB 的最大 f（单位 cycles/pixel）——「能分辨多细的纹理」

输入是 cross-eval 的 --save-renders 产物（左 GT | 右 pred 的拼接图），
所以不需要重训、不需要 GPU，几秒跑完 120 个视角。

用法：
    python scripts/research-spectral.py ^
        --renders-dir results/renders/grid120_30k ^
        --json results/cross_30k_grid120.json ^
        --out results/spectral_30k.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def to_luma(img: np.ndarray) -> np.ndarray:
    """RGB [0,1] -> Y 通道 [0,1]（BT.601）。"""
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def lowpass(img: np.ndarray, fc: float) -> np.ndarray:
    """频域高斯低通；fc 单位 cycles/pixel（0.5 = Nyquist，几乎不滤波）。"""
    h, w = img.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r2 = fx ** 2 + fy ** 2
    H = np.exp(-r2 / (2.0 * fc ** 2))
    F = np.fft.fft2(img)
    return np.real(np.fft.ifft2(F * H))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def band_freqs(bands: int) -> list:
    """八度频率网格：0.5, 0.25, ... ，长度 bands。"""
    return [0.5 / (2 ** k) for k in range(bands)]


def spectrum_metrics(gt: np.ndarray, pred: np.ndarray, fcs: list, taus: list) -> dict:
    lp_gt = [lowpass(gt, f) for f in fcs]
    lp_pred = [lowpass(pred, f) for f in fcs]

    psnr_f = [psnr(g, p) for g, p in zip(lp_gt, lp_pred)]
    # 第 k 带 = 两个相邻低通之差（最后一个带用最低频低通本身）
    band_psnr, weights = [], []
    for k in range(len(fcs)):
        if k + 1 < len(fcs):
            bg = lp_gt[k] - lp_gt[k + 1]
            bp = lp_pred[k] - lp_pred[k + 1]
        else:
            bg, bp = lp_gt[k], lp_pred[k]
        # 带内 PSNR 必须按该带自身能量归一（否则高频带幅度小、MSE 小，PSNR 反而虚高）
        e_ref = float(np.mean(bg ** 2))
        e_err = float(np.mean((bg - bp) ** 2))
        band_psnr.append(10.0 * math.log10(e_ref / max(e_err, 1e-12)))
        weights.append(e_ref)
    wsum = sum(weights) or 1.0
    bl = sum(w * p for w, p in zip(weights, band_psnr)) / wsum

    # f_eff：PSNR_f 随 f 减小而升高；找最大的 f 使 PSNR_f >= tau（对数频率上线性插值）
    def eff(tau: float) -> float:
        logs = [math.log2(f) for f in fcs]
        vals = psnr_f
        if vals[0] >= tau:
            return fcs[0]
        for i in range(len(vals) - 1):
            if vals[i] < tau <= vals[i + 1]:
                t = (tau - vals[i]) / max(vals[i + 1] - vals[i], 1e-9)
                return float(2 ** (logs[i] + t * (logs[i + 1] - logs[i])))
        return 0.0

    return {
        "psnr_f": [round(v, 3) for v in psnr_f],
        "psnr_band": [round(v, 3) for v in band_psnr],
        "band_weight": [round(w / wsum, 5) for w in weights],
        "bl_psnr": round(bl, 3),
        **{"f_eff%d" % int(t): round(eff(t), 5) for t in taus},
    }


def mean_std(vals: list) -> dict:
    if not vals:
        return {}
    a = np.asarray(vals, dtype=float)
    return {"mean": round(float(a.mean()), 3), "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--renders-dir", required=True, help="cross-eval --save-renders 目录（左 GT | 右 pred）")
    ap.add_argument("--json", default=None, help="cross-eval 结果 json（取 seen / 方位角）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-dir", default=None,
                    help="训练集目录；给了就按 cross-eval 的 ceiling_from_az 取最近训练图当预测，算同口径的 ceiling 曲线")
    ap.add_argument("--bands", type=int, default=6, help="八度带数，默认 6（0.5 → 0.015625 cycles/px）")
    ap.add_argument("--tau", type=float, nargs="+", default=[20.0, 30.0], help="f_eff 的 PSNR 阈值")
    args = ap.parse_args()

    fcs = band_freqs(args.bands)
    meta = {}
    if args.json and Path(args.json).exists():
        j = json.loads(Path(args.json).read_text(encoding="utf-8"))
        # cross-eval 的渲染文件名是 view_000_az000.0.png，按序号对上 views[i]
        for i, v in enumerate(j.get("views", [])):
            meta[i] = v

    files = sorted(Path(args.renders_dir).glob("*.png"))
    if not files:
        raise SystemExit("[错误] %s 下没有 png" % args.renders_dir)

    # ceiling：用「最近训练视角的 GT」代替 pred，看这套指标的天花板在哪
    train_by_az = {}
    if args.train_dir:
        tdir = Path(args.train_dir)
        tmeta = json.loads((tdir / "transforms.json").read_text(encoding="utf-8"))
        for fr in tmeta["frames"]:
            m = fr["transform_matrix"]
            az = (math.degrees(math.atan2(float(m[2][3]), float(m[0][3]))) + 360.0) % 360.0
            train_by_az[round(az, 1)] = tdir / fr["file_path"]
        print("[ceiling] 训练视角 %d 张（%s）" % (len(train_by_az), args.train_dir))

    views = []
    for f in files:
        img = np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255.0
        w = img.shape[1]
        if w % 2 != 0:
            raise SystemExit("[错误] %s 宽度不是偶数，无法按 左GT|右pred 切分" % f.name)
        gt, pred = img[:, : w // 2], img[:, w // 2:]
        rec = {"file": f.name, **spectrum_metrics(to_luma(gt), to_luma(pred), fcs, args.tau)}
        idx = int(f.name.split("_")[1]) if f.name.startswith("view_") else -1
        m = meta.get(idx)
        if m:
            rec["azimuth"] = m.get("azimuth")
            rec["seen"] = m.get("seen")
            rec["full_psnr"] = m.get("psnr")
            az_c = m.get("ceiling_from_az")
            if train_by_az and az_c is not None:
                path = train_by_az.get(round(float(az_c), 1))
                if path and path.exists():
                    timg = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
                    if timg.shape == gt.shape:
                        cel = spectrum_metrics(to_luma(gt), to_luma(timg), fcs, args.tau)
                        rec["ceiling"] = cel
        views.append(rec)

    def agg(rows):
        if not rows:
            return {}
        out = {"n": len(rows)}
        for key in ["bl_psnr", "f_eff20", "f_eff30", "full_psnr"]:
            vals = [r[key] for r in rows if key in r]
            if vals:
                out[key] = mean_std(vals)
        for k in range(len(fcs)):
            vals = [r["psnr_f"][k] for r in rows]
            out["psnr_f_%.4f" % fcs[k]] = mean_std(vals)
            vals = [r["psnr_band"][k] for r in rows]
            out["psnr_band_%d" % k] = mean_std(vals)
        return out

    result = {
        "renders_dir": str(Path(args.renders_dir).resolve()),
        "cross_eval_json": str(args.json),
        "band_freqs": fcs,
        "tau": args.tau,
        "summary": agg(views),
        "summary_seen": agg([v for v in views if v.get("seen")]),
        "summary_unseen": agg([v for v in views if v.get("seen") is False]),
        "ceiling": {tag: agg([v["ceiling"] for v in views if v.get("ceiling") and (
            tag == "summary" or v.get("seen") == (tag == "summary_seen"))])
            for tag in ("summary", "summary_seen", "summary_unseen")},
        "views": views,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("[频带] f =", ", ".join("%.4f" % f for f in fcs), "cycles/px")
    for tag, label in (("summary", "全部"), ("summary_seen", "seen"), ("summary_unseen", "unseen")):
        d = result[tag]
        if not d:
            continue
        print("[%s] n=%d  BL-PSNR %.2f  f_eff20 %.4f  f_eff30 %.4f  全频 PSNR %.2f" % (
            label, d["n"], d["bl_psnr"]["mean"], d.get("f_eff20", {}).get("mean", 0),
            d.get("f_eff30", {}).get("mean", 0), d.get("full_psnr", {}).get("mean", float("nan"))))
        for k in range(len(fcs)):
            print("        f<=%.4f  PSNR %.2f | band%d %.2f" % (
                fcs[k], d["psnr_f_%.4f" % fcs[k]]["mean"], k, d["psnr_band_%d" % k]["mean"]))
    if any(d for d in result["ceiling"].values()):
        for tag, label in (("summary", "全部"), ("summary_seen", "seen"), ("summary_unseen", "unseen")):
            d = result["ceiling"].get(tag) or {}
            if not d:
                continue
            print("[ceiling %s] n=%d  BL-PSNR %.2f  f_eff20 %.4f  全频 PSNR %.2f" % (
                label, d["n"], d["bl_psnr"]["mean"], d.get("f_eff20", {}).get("mean", 0),
                d.get("full_psnr", {}).get("mean", float("nan"))))
            for k in range(len(fcs)):
                print("        f<=%.4f  PSNR %.2f | band%d %.2f" % (
                    fcs[k], d["psnr_f_%.4f" % fcs[k]]["mean"], k, d["psnr_band_%d" % k]["mean"]))
    print("[输出] %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
