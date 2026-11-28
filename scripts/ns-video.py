"""环绕视频渲染：绕开 ns-render spiral 的限制（它不支持 splatfacto 的 FullImageDatamanager）。

用法：
    .venv\Scripts\python.exe scripts\ns-video.py --load-config outputs\ns\<exp>\splatfacto\<stamp>\config.yml --output-path renders\demo.mp4
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare_env() -> None:
    """复用 ns-run.py 的环境准备（CUDA/缓存/编码）。"""
    spec = importlib.util.spec_from_file_location("ns_run", ROOT / "scripts" / "ns-run.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.prepare_env()


def first_camera(datamanager):
    """splatfacto 走 eval_dataset，nerfacto 走 eval_dataloader。"""
    dataset = getattr(datamanager, "eval_dataset", None)
    cameras = getattr(dataset, "cameras", None)
    if cameras is not None and len(cameras) > 0:
        return cameras[0:1].to(datamanager.device)
    camera, _ = datamanager.eval_dataloader.get_camera(image_idx=0)
    return camera


def find_ffmpeg() -> str:
    for name in ("ffmpeg", "ffmpeg.exe"):
        found = shutil.which(name)
        if found:
            return found
    for cand in (
        Path(r"D:\Program File\ffmpeg-9.0.2-essentials_build\bin\ffmpeg.exe"),
        Path(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"),
    ):
        if cand.exists():
            return str(cand)
    raise SystemExit("[错误] 找不到 ffmpeg")


def main() -> int:
    parser = argparse.ArgumentParser(description="渲染环绕视频（支持 splatfacto）")
    parser.add_argument("--load-config", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--num-frames", type=int, default=120)
    parser.add_argument("--radius", type=float, default=0.35)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--keep-frames", action="store_true")
    args = parser.parse_args()

    prepare_env()

    import numpy as np
    import torch
    from PIL import Image
    from nerfstudio.cameras.camera_paths import get_spiral_path
    from nerfstudio.utils.eval_utils import eval_setup

    config_path = Path(args.load_config).resolve()
    out_path = Path(args.output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = out_path.with_suffix("")
    frames_dir = frames_dir.parent / (frames_dir.name + "_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] 加载 checkpoint：" + str(config_path), flush=True)
    _config, pipeline, _ckpt, _step = eval_setup(config_path, test_mode="test")

    start = first_camera(pipeline.datamanager)
    path = get_spiral_path(start, steps=args.num_frames, radius=args.radius)
    print("[2/3] 渲染 %d 帧（%dx%d）" % (len(path), start.width.item(), start.height.item()), flush=True)

    with torch.no_grad():
        for i in range(len(path)):
            camera = path[i:i + 1]
            rgb = pipeline.model.get_outputs_for_camera(camera)["rgb"]
            arr = (rgb.clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(arr).save(frames_dir / ("frame_%05d.png" % i))
            if (i + 1) % 20 == 0 or i + 1 == len(path):
                sys.stdout.write("\r  已渲染 %d/%d" % (i + 1, len(path)))
                sys.stdout.flush()
    print("", flush=True)

    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps),
        "-i", str(frames_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(out_path),
    ]
    print("[3/3] 编码 mp4：" + str(out_path), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
        raise SystemExit("[错误] ffmpeg 编码失败")
    if not args.keep_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)
    print("[完成] %s (%.1f MB)" % (out_path, out_path.stat().st_size / 1048576), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
