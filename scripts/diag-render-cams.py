"""诊断：渲染训练相机与 eval 相机的画面，判断 splatfacto 重建质量本身是否有问题。

    python scripts/diag-render-cams.py --load-config outputs/ns/x/splatfacto/stamp/config.yml --out .tmp/diag
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def prepare_env() -> None:
    spec = importlib.util.spec_from_file_location("ns_run", ROOT / "scripts" / "ns-run.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.prepare_env()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True)
    ap.add_argument("--out", default=str(ROOT / ".tmp" / "diag"))
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()

    prepare_env()
    import torch
    from PIL import Image
    from nerfstudio.utils.eval_utils import eval_setup

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    cfg, pipeline, _ckpt, step = eval_setup(Path(args.load_config).resolve(), test_mode="test")
    print("[info] step =", step, flush=True)
    dm = pipeline.datamanager
    for split in ("train_dataset", "eval_dataset"):
        ds = getattr(dm, split, None)
        if ds is not None and getattr(ds, "cameras", None) is not None:
            cams = ds.cameras
            print("[info] %s: %d cams, %dx%d, fx=%.2f" % (split, len(cams), cams.width[0].item(), cams.height[0].item(), cams.fx[0].item()), flush=True)

    for split in ("train_dataset", "eval_dataset"):
        ds = getattr(dm, split, None)
        if ds is None or getattr(ds, "cameras", None) is None:
            continue
        cams = ds.cameras.to(dm.device)
        n = min(args.n, len(cams))
        for i in range(n):
            with torch.no_grad():
                rgb = pipeline.model.get_outputs_for_camera(cams[i:i + 1])["rgb"]
            arr = (rgb.clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            p = out / ("%s_%02d.png" % (split, i))
            Image.fromarray(arr).save(p)
            print("[save]", p, flush=True)

    # 训练时记录的 PSNR
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = sorted((Path(args.load_config).resolve().parent).rglob("events.out.tfevents.*"))
        if events:
            acc = EventAccumulator(str(events[-1]), size_guidance={"scalars": 0})
            acc.Reload()
            for tag in acc.Tags()["scalars"]:
                if "psnr" in tag.lower() or "ssim" in tag.lower():
                    vals = acc.Scalars(tag)
                    if vals:
                        print("[tb] %s: last step=%d value=%.4f (n=%d)" % (tag, vals[-1].step, vals[-1].value, len(vals)), flush=True)
    except Exception as exc:  # noqa: BLE001
        print("[warn] tfevents 读取失败:", exc, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
