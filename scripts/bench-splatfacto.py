
"""在同一进程里跑 splatfacto 训练，结束后打印 torch 自报的显存峰值（nvidia-smi 的 total 受桌面占用干扰，不可用）。"""
import argparse, json, os, sys, time

def env():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for k, v in [("TORCH_HOME", "tools/cache/torch"), ("HF_HOME", "tools/cache/hf"),
                 ("MPLCONFIGDIR", "tools/cache/mpl"), ("XDG_CACHE_HOME", "tools/cache/xdg"),
                 ("TORCH_CUDA_ARCHITECTURES", "120"), ("PYTHONUTF8", "1"),
                 ("TORCH_EXTENSIONS_DIR", ".torch-extensions")]:
        os.environ.setdefault(k, os.path.join(root, v))
    tmp = os.path.join(root, ".tmp")
    os.makedirs(tmp, exist_ok=True)
    for k in ("TEMP", "TMP", "TMPDIR"):
        os.environ[k] = tmp
    cuda = os.path.join(root, "tools", "cuda-12.8")
    if os.path.isdir(cuda):
        os.environ["CUDA_HOME"] = cuda
        os.environ["CUDA_PATH"] = cuda
    parts = [os.path.join(root, ".venv", "Scripts"),
             os.path.join(cuda, "bin"), os.path.join(cuda, "nvvm", "bin"),
             os.environ.get("PATH", "")]
    os.environ["PATH"] = os.pathsep.join([p for p in parts if p])
    # 编译器环境（vcvars64 的 INCLUDE/LIB/PATH）复用 ns-run.py 的实现，避免两份逻辑漂移
    import importlib.util
    spec = importlib.util.spec_from_file_location("nsrun_mod", os.path.join(root, "scripts", "ns-run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.prepare_env()

env()
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic_tex_ns")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--res-scale", type=float, default=1.0)
    ap.add_argument("--model", default="splatfacto")
    a = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "outputs", "ns")
    argv = ["ns-train", a.model,
            "--data", os.path.join(root, a.data),
            "--output-dir", out,
            "--experiment-name", "bench-%s-%s" % (a.model, a.res_scale),
            "--max-num-iterations", str(a.iters),
            "--vis", "tensorboard",
            "--pipeline.datamanager.camera-res-scale-factor", str(a.res_scale),
            "--steps-per-save", "100000",
            "--logging.local-writer.max-log-size", "0"]
    if a.model.startswith("splatfacto"):
        argv += ["--pipeline.model.num-downscales", "0"]
    sys.argv = argv

    from nerfstudio.scripts.train import entrypoint
    t0 = time.time()
    try:
        entrypoint()
    except SystemExit:
        pass
    except Exception as exc:
        import traceback
        print("[warn] training raised: %r" % (exc,))
        traceback.print_exc()
    dt = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30
    free_b, total_b = torch.cuda.mem_get_info()
    info = {"model": a.model, "res_scale": a.res_scale, "iters": a.iters,
            "wall_s": round(dt, 1), "s_per_iter": round(dt / a.iters, 4),
            "peak_allocated_gb": round(peak_alloc, 2), "peak_reserved_gb": round(peak_res, 2),
            "free_after_gb": round(free_b / 2**30, 2), "total_gb": round(total_b / 2**30, 2)}
    print("VRAM_JSON " + json.dumps(info, ensure_ascii=False))

if __name__ == "__main__":
    main()
