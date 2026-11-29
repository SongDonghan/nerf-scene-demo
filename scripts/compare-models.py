"""同一批相机视角下并排对比 nerfacto / splatfacto，输出一张对照图。

用法：
    python scripts/compare-models.py --config-a <nerfacto config.yml> --config-b <splatfacto config.yml> \
        --num-views 4 --res-scale 0.5 --output docs/images/compare-nerfacto-splatfacto.png
"""
import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_ns_run():
    spec = importlib.util.spec_from_file_location("ns_run_env", str(ROOT / "scripts" / "ns-run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_views(cfg_path, num_views, res_scale, label):
    """加载一个 checkpoint，渲染前 num_views 张 eval 图视角，返回 numpy 列表。"""
    import numpy as np
    import torch
    import yaml
    from nerfstudio.configs.method_configs import all_methods
    from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager
    from nerfstudio.utils.eval_utils import eval_load_checkpoint

    cfg = yaml.load(Path(cfg_path).read_text(encoding="utf-8"), Loader=yaml.Loader)
    if cfg.pipeline.datamanager._target is VanillaDataManager:
        all_methods[cfg.method_name].pipeline.datamanager._target = VanillaDataManager
    cfg.load_dir = cfg.get_checkpoint_dir()
    pipeline = cfg.pipeline.setup(device=torch.device("cuda"), test_mode="test")
    pipeline.eval()
    eval_load_checkpoint(cfg, pipeline)
    dm = pipeline.datamanager
    cams = dm.eval_dataset.cameras
    imgs = []
    with torch.no_grad():
        for i in range(min(num_views, len(cams))):
            cam = cams[i : i + 1].to(dm.device)
            if res_scale != 1.0:
                cam.rescale_output_resolution(res_scale)
            rgb = pipeline.model.get_outputs_for_camera(cam)["rgb"].clamp(0, 1)
            imgs.append((rgb.cpu().numpy() * 255).astype(np.uint8))
    print(f"[render] {label}: {len(imgs)} 张")
    del pipeline
    torch.cuda.empty_cache()
    return imgs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-a", required=True, help="左列（如 nerfacto）")
    parser.add_argument("--config-b", required=True, help="右列（如 splatfacto）")
    parser.add_argument("--label-a", default="nerfacto")
    parser.add_argument("--label-b", default="splatfacto")
    parser.add_argument("--num-views", type=int, default=4)
    parser.add_argument("--res-scale", type=float, default=0.5)
    parser.add_argument("--output", default="docs/images/compare-nerfacto-splatfacto.png")
    args = parser.parse_args(argv)

    load_ns_run().prepare_env()
    from PIL import Image, ImageDraw

    a = render_views(args.config_a, args.num_views, args.res_scale, args.label_a)
    b = render_views(args.config_b, args.num_views, args.res_scale, args.label_b)

    n = min(len(a), len(b))
    h, w = a[0].shape[:2]
    pad, top = 8, 28
    sheet = Image.new("RGB", (w * n + pad * (n + 1), h * 2 + top + pad * 3), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 6), f"top: {args.label_a}    bottom: {args.label_b}  (same cameras, {w}x{h})", fill=(0, 0, 0))
    for i in range(n):
        x = pad + i * (w + pad)
        sheet.paste(Image.fromarray(a[i]), (x, top))
        sheet.paste(Image.fromarray(b[i]), (x, top + h + pad))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"[完成] {out} ({out.stat().st_size} 字节, {sheet.width}x{sheet.height})")
    return 0


if __name__ == "__main__":
    sys.exit(main())