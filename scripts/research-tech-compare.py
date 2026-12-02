"""把三条技术路线的评测结果汇总成一张对比表（results/tech_compare.json）。

不同技术的评测协议并不相同（splatfacto 有 seen/unseen 两套；Brush 只能评
它自己留出的 eval 视角；mininerf 没有留出视角评测），所以表里必须带
protocol 字段，禁止把数字直接横向比。

数据来源（全部是已有产物，不重算）：
    outputs/eval-synth-tex-30k.json       splatfacto 官方 ns-eval，30 个训练视角
    results/cross_30k_grid120.json        splatfacto 跨视角评测，120 视角（seen 30 / unseen 90）
    results/spectral_30k.json             splatfacto 频域分解（BL-PSNR）
    results/brush_eval.json               Brush 留出视角评测
    outputs/demo/train_log.jsonl          mininerf 训练光线 PSNR（仅作参考，不可比）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(rel: str):
    p = ROOT / rel
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def last_jsonl(rel: str):
    p = ROOT / rel
    try:
        lines = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        return json.loads(lines[-1]) if lines else None
    except Exception:
        return None


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    rows = []

    official = load("outputs/eval-synth-tex-30k.json")
    if official:
        r = official.get("results") or {}
        rows.append({
            "tech": "splatfacto",
            "protocol": "训练视角 30（全部帧参与训练）",
            "views": 30,
            "psnr": round(float(r.get("psnr") or 0), 2),
            "ssim": round(float(r.get("ssim") or 0), 3),
            "lpips": round(float(r.get("lpips") or 0), 3),
            "bl_psnr": None,
            "source": "outputs/eval-synth-tex-30k.json",
        })

    cross = load("results/cross_30k_grid120.json")
    spectral = load("results/spectral_30k.json")
    if cross:
        s = cross.get("summary") or {}
        rows.append({
            "tech": "splatfacto",
            "protocol": "跨视角 120（训练视角之间 3°）",
            "views": s.get("n") or 120,
            "psnr": round(float(s.get("psnr") or 0), 2),
            "ssim": round(float(s.get("ssim") or 0), 3),
            "lpips": None,
            "bl_psnr": (round(float(((spectral or {}).get("summary") or {}).get("bl_psnr", {}).get("mean") or 0), 2)
                        if spectral else None),
            "source": "results/cross_30k_grid120.json",
        })
        u = cross.get("summary_unseen") or {}
        rows.append({
            "tech": "splatfacto",
            "protocol": "中间视角 90（unseen）",
            "views": u.get("n") or 90,
            "psnr": round(float(u.get("psnr") or 0), 2),
            "ssim": round(float(u.get("ssim") or 0), 3),
            "lpips": None,
            "bl_psnr": (round(float(((spectral or {}).get("summary_unseen") or {}).get("bl_psnr", {}).get("mean") or 0), 2)
                        if spectral else None),
            "source": "results/cross_30k_grid120.json",
        })

    brush = load("results/brush_eval.json")
    if brush:
        s = brush.get("summary") or {}
        rows.append({
            "tech": "brush",
            "protocol": brush.get("protocol") or "留出视角",
            "views": (s.get("psnr") or {}).get("n"),
            "psnr": (s.get("psnr") or {}).get("mean"),
            "ssim": (s.get("ssim") or {}).get("mean"),
            "lpips": (s.get("lpips") or {}).get("mean"),
            "bl_psnr": (s.get("bl_psnr") or {}).get("mean"),
            "source": "results/brush_eval.json",
        })

    mini = last_jsonl("outputs/demo/train_log.jsonl")
    if mini and mini.get("psnr"):
        rows.append({
            "tech": "mininerf",
            "protocol": "训练光线 PSNR（滑动平均，不可比）",
            "views": None,
            "psnr": round(float(mini["psnr"]), 2),
            "ssim": None,
            "lpips": None,
            "bl_psnr": None,
            "source": "outputs/demo/train_log.jsonl",
        })

    payload = {
        "note": "协议不同，数字不可直接横向比较；splatfacto 的两行分别对应训练视角与中间视角。",
        "rows": rows,
    }
    out = RESULTS / "tech_compare.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("技术对比：%d 行 → %s" % (len(rows), out.relative_to(ROOT)))
    for r in rows:
        print("  %-11s %-34s PSNR %s" % (r["tech"], r["protocol"],
                                          "--" if r["psnr"] is None else "%.2f" % r["psnr"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
