"""跨视角评测：把一个 checkpoint 放到「完整数据集」的所有视角上渲染并算指标。

为什么需要它：`ns-eval` 只评测训练时 config 里那套 datamanager（子集训练时只剩子集视角），
而研究「采集覆盖度 → 重建质量」时，必须在**同一组全视角**（包括模型从没见过的方向）上比较。
本脚本用 eval_setup 的 update_config_callback 把 datamanager 的数据路径换成完整数据集，
其余超参（含 dataparser 的归一化开关）保持训练时的取值，因此子集与全集处在同一坐标系。

用法：
    .venv\Scripts\python.exe scripts\research-cross-eval.py ^
        --load-config outputs\ns\cover15\splatfacto\<ts>\config.yml ^
        --eval-data data\synthetic_tex ^
        --train-meta data\subsets\sweep_15\_coverage.json ^
        --out results\cover15.json --save-renders results\renders\cover15
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def prepare_env() -> None:
    spec = importlib.util.spec_from_file_location("ns_run_env", str(ROOT / "scripts" / "ns-run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.prepare_env()


prepare_env()

import torch  # noqa: E402
import torchvision  # noqa: E402
from nerfstudio.utils.eval_utils import eval_setup  # noqa: E402
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True)
    ap.add_argument("--eval-data", default="data/synthetic_tex")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-meta", default=None, help="子集的 _coverage.json，用来区分 seen / unseen 视角")
    ap.add_argument("--save-renders", default=None)
    ap.add_argument("--no-lpips", action="store_true")
    args = ap.parse_args()

    seen_files = set()
    if args.train_meta:
        cov = json.loads(Path(args.train_meta).read_text(encoding="utf-8"))
        seen_files = set(cov.get("files", []))
        print("[子集] %s：%d 张，覆盖 %.1f deg" % (
            Path(args.train_meta).parent.name, cov.get("k", -1), cov.get("coverage_deg", -1)))

    def patch(config):
        config.pipeline.datamanager.data = Path(args.eval_data).resolve()
        config.vis = "none"
        return config

    config, pipeline, ckpt_path, step = eval_setup(
        Path(args.load_config), test_mode="test", update_config_callback=patch)
    pipeline.eval()
    dm = pipeline.datamanager
    device = pipeline.device
    for name in ("eval_dataset", "train_dataset"):
        ds = getattr(dm, name, None)
        if ds is not None and getattr(ds, "cameras", None) is not None and len(ds.cameras) > 0:
            dataset_name = name
            break
    else:
        raise SystemExit("[错误] datamanager 里没有可用数据集")
    print("[评测] checkpoint step=%d，数据集 %s，共 %d 个视角" % (step, dataset_name, len(ds.cameras)))

    psnr_fn = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = None
    if not args.no_lpips:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(device)

    out_dir = Path(args.save_renders) if args.save_renders else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    views = []
    with torch.no_grad():
        for i in range(len(ds.cameras)):
            camera = ds.cameras[i : i + 1].to(device)
            item = ds[i]
            gt = item["image"].to(device).permute(2, 0, 1)[None].float().clamp(0, 1)
            pred = pipeline.model.get_outputs_for_camera(camera)["rgb"]
            pred = pred.permute(2, 0, 1)[None].float().clamp(0, 1)
            if pred.shape[-2:] != gt.shape[-2:]:
                pred = torch.nn.functional.interpolate(pred, size=gt.shape[-2:], mode="area")

            cam_pos = camera.camera_to_worlds[0, :3, 3]
            az = (math.degrees(math.atan2(float(cam_pos[1]), float(cam_pos[0]))) + 360.0) % 360.0
            rel = Path(ds.image_filenames[i]).name if hasattr(ds, "image_filenames") else "view_%03d" % i
            rec = {
                "index": i,
                "file": rel,
                "azimuth": round(az, 2),
                "seen": (rel in seen_files) if seen_files else None,
                "psnr": round(float(psnr_fn(pred, gt)), 3),
                "ssim": round(float(ssim_fn(pred, gt)), 4),
            }
            if lpips_fn is not None:
                rec["lpips"] = round(float(lpips_fn(pred * 2 - 1, gt * 2 - 1)), 4)
            views.append(rec)
            if out_dir:
                torchvision.utils.save_image(
                    torch.cat([gt, pred], dim=-1), str(out_dir / ("view_%03d_az%05.1f.png" % (i, az))))
            if (i + 1) % 5 == 0 or i + 1 == len(ds.cameras):
                print("  %d/%d  PSNR %.2f" % (i + 1, len(ds.cameras), rec["psnr"]))

    def summarize(rows):
        if not rows:
            return {}
        keys = ["psnr", "ssim", "lpips"]
        out = {"n": len(rows)}
        for k in keys:
            vals = [r[k] for r in rows if k in r]
            if vals:
                mean = sum(vals) / len(vals)
                var = sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1)
                out[k] = round(mean, 4)
                out[k + "_std"] = round(math.sqrt(var), 4)
        return out

    result = {
        "load_config": str(Path(args.load_config).resolve()),
        "checkpoint_step": step,
        "eval_data": str(Path(args.eval_data).resolve()),
        "train_meta": args.train_meta,
        "split": dataset_name,
        "summary": summarize(views),
        "summary_seen": summarize([v for v in views if v["seen"]]),
        "summary_unseen": summarize([v for v in views if v["seen"] is False]),
        "views": views,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")

    s = result["summary"]
    print("[汇总] 全部 %d 视角：PSNR %.2f ± %.2f / SSIM %.3f" % (
        s["n"], s["psnr"], s.get("psnr_std", 0), s["ssim"]))
    for tag in ("summary_seen", "summary_unseen"):
        d = result[tag]
        if d:
            print("       %-14s %2d 视角：PSNR %.2f ± %.2f / SSIM %.3f" % (
                tag.replace("summary_", ""), d["n"], d["psnr"], d.get("psnr_std", 0), d["ssim"]))
    print("[输出] %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
