"""快速指标（子集）：在固定张数上比 nerfacto / splatfacto，避免官方整图 eval 在 8GB 卡上跑 30 分钟。

与 ns-eval-vanilla.py 的区别：官方 ComputePSNR 会把全部 eval 图整图渲染 + 算 LPIPS，
nerfacto 在 640x480 上单次 eval 实测 >35 分钟（显存 7.6GB 打满、WDDM 分页）。
本脚本只取前 K 张 eval 图，逐张 pipeline.model.get_outputs_for_camera 后算 PSNR/SSIM，
两种方法用完全相同的图与分辨率，适合做本机对比。

用法：python scripts/ns-eval-quick.py --load-config <cfg> --num-images 8 --output-path outputs/quick-xxx.json
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_ns_run():
    spec = importlib.util.spec_from_file_location("ns_run_env", str(ROOT / "scripts" / "ns-run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-config", required=True)
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--res-scale", type=float, default=1.0, help="渲染分辨率缩放（nerfacto 在 640x480 上很慢，0.5 可用）")
    parser.add_argument("--output-path", default=None)
    args = parser.parse_args(argv)

    load_ns_run().prepare_env()

    import torch
    import yaml
    from nerfstudio.configs.method_configs import all_methods
    from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager

    cfg_path = Path(args.load_config)
    cfg = yaml.load(cfg_path.read_text(encoding="utf-8"), Loader=yaml.Loader)
    if cfg.pipeline.datamanager._target is VanillaDataManager:
        all_methods[cfg.method_name].pipeline.datamanager._target = VanillaDataManager

    # 用自己的循环，避免 eval_setup 里按方法名重置 datamanager
    from nerfstudio.utils.eval_utils import eval_load_checkpoint

    cfg.load_dir = cfg.get_checkpoint_dir()
    pipeline = cfg.pipeline.setup(device=torch.device("cuda"), test_mode="test")
    pipeline.eval()
    ckpt, step = eval_load_checkpoint(cfg, pipeline)
    print(f"[eval] {cfg.method_name} / {cfg.experiment_name} / step {step}")

    dm = pipeline.datamanager
    cameras = dm.eval_dataset.cameras
    n = min(args.num_images, len(cameras))
    psnrs, ssims = [], []
    with torch.no_grad():
        for i in range(n):
            cam = cameras[i : i + 1].to(dm.device)
            if args.res_scale != 1.0:
                cam.rescale_output_resolution(args.res_scale)  # 原地修改，返回 None
            out = pipeline.model.get_outputs_for_camera(cam)
            pred = out["rgb"].permute(2, 0, 1).unsqueeze(0).clamp(0, 1)
            gt = dm.eval_dataset[i]["image"].to(dm.device).permute(2, 0, 1).unsqueeze(0)
            if gt.shape[-2:] != pred.shape[-2:]:
                gt = torch.nn.functional.interpolate(gt, size=pred.shape[-2:], mode="area")
            mse = torch.mean((pred - gt) ** 2).item()
            psnrs.append(10.0 * torch.log10(torch.tensor(1.0 / max(mse, 1e-10))).item())
            from torchmetrics.functional import structural_similarity_index_measure as ssim_fn
            ssims.append(ssim_fn(pred, gt).item())
    res = {
        "method_name": cfg.method_name,
        "experiment_name": cfg.experiment_name,
        "checkpoint": str(ckpt),
        "step": step,
        "num_images": n,
        "images": [str(p) for p in dm.eval_dataset.image_filenames[:n]],
        "results": {"psnr": sum(psnrs) / n, "ssim": sum(ssims) / n},
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.output_path:
        Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_path).write_text(json.dumps(res, indent=2), "utf8")
    return 0


if __name__ == "__main__":
    sys.exit(main())