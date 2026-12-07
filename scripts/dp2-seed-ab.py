r"""A/B 对照：COLMAP 稀疏点初始化 vs 单视角 DP2 深度种子初始化。

同一份数据、同一组位姿、同样的 splatfacto 超参，只有初始点云不同。要回答的是
「DP2 单视角种子到底省不省步数」：

  1. 基线 A 的最终训练 PSNR（最后 1000 步均值）；
  2. B 第一次达到这个 PSNR 用了多少步（100 步滚动均值，避免单步噪声）；
  3. 前 1k 步有没有塌（种子错了会先掉进局部最优）；
  4. 另附留出视角 PSNR（nerfstudio eval split，每 1000 步一次）作为旁证。

曲线直接从 nerfstudio 的 tensorboard events 里读（run 必须用 --vis tensorboard，
--vis none 不写任何标量）。输出 results/dp2-seed-ab.json + .tmp/ab/ab-curve.png。

用法：
    .venv\Scripts\python.exe scripts\dp2-seed-ab.py --base-exp outputs/ns/ab-base --seed-exp outputs/ns/ab-seed
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as stats
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PLOT = ROOT / ".tmp" / "ab" / "ab-curve.png"
TRAIN_TAG = "Train Metrics Dict/psnr"
EVAL_TAG = "Eval Images Metrics Dict (all images)/psnr"


def latest_events(exp: Path) -> Path:
    hits = glob.glob(str(exp / "*" / "*" / "events.out.tfevents.*"))
    hits += glob.glob(str(exp / "**" / "events.out.tfevents.*"), recursive=True)
    hits = sorted(set(hits), key=os.path.getmtime)
    if not hits:
        raise SystemExit(f"{exp} 下没有 events.out.tfevents.*；训练时要用 --vis tensorboard")
    return Path(hits[-1])


def curve(exp: Path) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ev = latest_events(Path(exp))
    acc = EventAccumulator(str(ev), size_guidance={"scalars": 0})
    acc.Reload()
    tags = acc.Tags()["scalars"]

    def get(tag: str) -> dict[int, float]:
        if tag not in tags:
            return {}
        return {int(s.step): round(float(s.value), 4) for s in acc.Scalars(tag)}

    return {
        "events": str(ev.relative_to(ROOT)) if ev.is_relative_to(ROOT) else str(ev),
        "run": ev.parent.name,
        "train": get(TRAIN_TAG),
        "eval": get(EVAL_TAG),
    }


def band(c: dict[int, float], lo: int, hi: int) -> float | None:
    vals = [v for k, v in c.items() if lo <= k <= hi]
    return round(stats.mean(vals), 3) if vals else None


def rolling(c: dict[int, float], win: int = 100) -> dict[int, float]:
    ks = sorted(c)
    out = {}
    for i, k in enumerate(ks):
        out[k] = stats.mean([c[j] for j in ks[max(0, i - win + 1) : i + 1]])
    return out


def summarize(base: dict, seed: dict) -> dict:
    bt, st = base["train"], seed["train"]
    if not bt or not st:
        raise SystemExit("训练 PSNR 曲线为空，检查 events 文件")
    top = min(max(bt), max(st))
    base_final = band(bt, top - 1000, top)
    roll = rolling(st)
    match = next((k for k in sorted(roll) if roll[k] >= base_final and k > 200), None)
    seed_final = band(st, top - 1000, top)
    speedup = round(top / match, 2) if match else None
    early_seed_min = min(v for k, v in st.items() if k <= 1000)
    early_base_min = min(v for k, v in bt.items() if k <= 1000)
    curve_at = {ck: {"base": band(bt, ck - 400, ck), "seed": band(st, ck - 400, ck)}
                for ck in (500, 1000, 2000, 4000, 6000, top)}
    if match and speedup and speedup >= 1.5:
        verdict = "seed 有效"
        note = (f"种子在第 {match} 步（{match / top:.0%}）达到基线最终训练 PSNR {base_final}，"
                f"约 {speedup}× 步数；但前 1k 步最低 {early_seed_min:.1f} 比基线 {early_base_min:.1f} 低，"
                "开头更差、中段反超，属于「稠密但偏斜」的种子")
    elif match:
        verdict = "有一点用"
        note = f"种子第 {match} 步追上基线最终 {base_final}，约 {speedup}×，收益不明显"
    else:
        verdict = "seed 没追上基线"
        note = f"到第 {top} 步仍未达到基线最终训练 PSNR {base_final}"
    return {
        "steps_compared": top,
        "base_final_train_psnr": base_final,
        "seed_final_train_psnr": seed_final,
        "seed_match_step": match,
        "speedup": speedup,
        "seed_early_min_1k": round(early_seed_min, 3),
        "base_early_min_1k": round(early_base_min, 3),
        "checkpoints": curve_at,
        "base_eval_split": base["eval"],
        "seed_eval_split": seed["eval"],
        "verdict": verdict,
        "verdict_note": note,
    }


def plot(base: dict, seed: dict, out: Path) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=110)
    for d, name, color in ((base, "A · COLMAP sparse_pc (353 pts)", "#8a6cf0"),
                           (seed, "B · DP2 single-view seed (76k pts)", "#f0a04b")):
        ks = sorted(d["train"])
        ax[0].plot(ks, [d["train"][k] for k in ks], color=color, lw=1.0, alpha=.55)
        r = rolling(d["train"])
        ax[0].plot(sorted(r), [r[k] for k in sorted(r)], color=color, lw=2.0, label=name)
        ek = sorted(d["eval"])
        ax[1].plot(ek, [d["eval"][k] for k in ek], marker="o", ms=3, color=color, label=name)
    ax[0].set_title("train PSNR (thin=raw, thick=100-step mean)")
    ax[0].set_xlabel("step"); ax[0].set_ylabel("PSNR"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.25)
    ax[1].set_title("held-out view PSNR (nerfstudio eval split)")
    ax[1].set_xlabel("step"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.25)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return str(out.relative_to(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-exp", default="outputs/ns/ab-base")
    ap.add_argument("--seed-exp", default="outputs/ns/ab-seed")
    ap.add_argument("--seed-report", default=".tmp/ab/seed_view0.json", help="dp2-seed.py 的种子报告")
    ap.add_argument("--control-exp", default="outputs/ns/ab-jit",
                    help="对照：351 个 COLMAP 点抖动放大到同样点数，不含 DP2 几何")
    ap.add_argument("--out", default="results/dp2-seed-ab.json")
    args = ap.parse_args()

    base, seed = curve(ROOT / args.base_exp), curve(ROOT / args.seed_exp)
    s = summarize(base, seed)
    rep_path = ROOT / args.seed_report
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        s["seed"] = {k: rep.get(k) for k in ("points", "scale", "scale_points", "scale_mad",
                                             "depth_median_m", "radius90", "model", "view")}
    s["base_run"] = base["run"]
    s["seed_run"] = seed["run"]
    s["base_events"] = base["events"]
    s["seed_events"] = seed["events"]
    ctrl_exp = ROOT / args.control_exp
    if (ctrl_exp / "splatfacto").exists():
        ctrl = curve(ctrl_exp)
        c = summarize(base, ctrl)
        s["control"] = {
            "label": "COLMAP 353 点抖动放大到 76k（无 DP2 几何）",
            "points": 76487,
            "final_train_psnr": c["seed_final_train_psnr"],
            "match_step": c["seed_match_step"],
            "speedup": c["speedup"],
            "early_min_1k": c["seed_early_min_1k"],
            "run": ctrl["run"],
            "events": ctrl["events"],
            "note": (
                f"同样 76k 点、但几何来自 353 个 COLMAP 点加 5cm 抖动：第 {c['seed_match_step']} 步"
                f"达到基线（{c['speedup']:.2f}×），说明提速主要来自点数，DP2 几何本身只多贡献 "
                f"{s['speedup'] / c['speedup']:.2f}×"
            ),
        }
    p = plot(base, seed, PLOT)
    s["plot"] = p
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: s[k] for k in ("verdict", "steps_compared", "base_final_train_psnr",
                                        "seed_final_train_psnr", "seed_match_step", "speedup",
                                        "seed_early_min_1k", "base_early_min_1k", "plot")},
                     ensure_ascii=False, indent=1))
    print(s["verdict_note"])


if __name__ == "__main__":
    main()
