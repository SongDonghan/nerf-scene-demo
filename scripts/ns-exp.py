"""M3 对比实验：用 VanillaDataManager 跑 nerfacto（绕开 ParallelDataManager 的命名管道）。

nerfstudio 的 nerfacto 默认用 ParallelDataManager，它要开 multiprocessing.Queue（Windows 命名管道）。
某些受限终端（含 DSH 沙箱）里 CreateFile 会被拒：parallel_datamanager.py:244 PermissionError WinError 5。
VanillaDataManager 是单进程版本，除吞吐外逻辑一致，适合做本机对比实验。

用法：
    python scripts/ns-exp.py --model nerfacto --data data/synthetic_tex --iters 1000 --rays 4096
"""
import argparse
import importlib.util
import sys
import time
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_ns_run():
    spec = importlib.util.spec_from_file_location("ns_run_env", str(ROOT / "scripts" / "ns-run.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_vanilla(parallel_cfg):
    """把 ParallelDataManagerConfig 降级为字段同名的 VanillaDataManagerConfig。"""
    from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManager, VanillaDataManagerConfig

    allowed = {f.name for f in fields(VanillaDataManagerConfig)}
    kwargs = {k: getattr(parallel_cfg, k) for k in allowed if hasattr(parallel_cfg, k)}
    kwargs["_target"] = VanillaDataManager
    return VanillaDataManagerConfig(**kwargs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="nerfacto")
    parser.add_argument("--data", required=True)
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--rays", type=int, default=None)
    parser.add_argument("--res-scale", type=float, default=1.0)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--output-dir", default="outputs/ns")
    args = parser.parse_args(argv)

    load_ns_run().prepare_env()

    import torch
    from nerfstudio.configs.method_configs import method_configs

    data = (ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    name = args.experiment_name or f"exp-{args.model}-{args.iters}"
    cfg = method_configs[args.model]
    cfg.experiment_name = name
    cfg.method_name = args.model
    cfg.output_dir = Path(args.output_dir)
    cfg.max_num_iterations = args.iters
    cfg.vis = "tensorboard"
    cfg.logging.local_writer.max_log_size = 0
    cfg.timestamp = time.strftime("%Y-%m-%d_%H%M%S")
    # 训练中途的整图 eval 太贵：默认 steps_per_eval_image=500 会在第 500 步对全部 eval 图
    # 逐张整图渲染（30 张 640x480 ≈ 12 分钟且吃满显存），看起来像卡死。指标改用 ns-eval 单独算。
    cfg.steps_per_eval_batch = 10 ** 9
    cfg.steps_per_eval_image = 10 ** 9
    cfg.steps_per_eval_all_images = 10 ** 9

    dm = cfg.pipeline.datamanager
    if type(dm).__name__.startswith("Parallel"):
        dm = to_vanilla(dm)
        cfg.pipeline.datamanager = dm
        print("[提示] 已把 ParallelDataManager 换成 VanillaDataManager（单进程，无命名管道）")
    dm.camera_res_scale_factor = args.res_scale
    has_rays = hasattr(dm, "train_num_rays_per_batch")
    if args.rays and has_rays:
        dm.train_num_rays_per_batch = args.rays
    dm.dataparser.data = data
    dm.dataparser.eval_mode = "all"
    if args.model.startswith("nerfacto"):
        cfg.pipeline.model.implementation = "torch"
        print("[提示] nerfacto 使用 torch MLP（tiny-cuda-nn 只有编码器）")

    rays_desc = dm.train_num_rays_per_batch if has_rays else "整图（FullImage）"
    print(f"[准备] {args.model} / {data.name} / {args.iters} 迭代 / rays={rays_desc} / res={args.res_scale}")
    t0 = time.time()
    trainer = cfg.setup(local_rank=0, world_size=1)
    trainer.setup()
    cfg.save_config()  # launch() 才会自动存，这里手动补（save_config 内部写到 base_dir/config.yml）
    trainer.train()
    dt = time.time() - t0
    print(f"[完成] 总耗时 {dt/60:.2f} 分钟，{dt/args.iters:.3f} s/iter")
    if torch.cuda.is_available():
        print(f"[显存] 峰值 allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GB / reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GB")
    print(f"[产物] {trainer.base_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())