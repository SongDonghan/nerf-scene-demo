# -*- coding: utf-8 -*-
"""八项环境自检（对应 docs/DEVELOPMENT.md 3.3）。用法：
    cmd /c "...\\scripts\\run-env-python.bat" scripts/check-env8.py
任何一项 FAIL 都会在末行汇总里列出。
"""
import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results = []


def add(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("[ OK ] " if ok else "[FAIL] ") + name + ("  --  " + detail if detail else ""))


def run(cmd, timeout=180):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except Exception as e:  # noqa: BLE001
        return -1, repr(e)


# 1) GPU 可见
rc, out = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
               "--format=csv,noheader"])
add("1 GPU nvidia-smi", rc == 0 and "NVIDIA" in out, out.strip().splitlines()[0] if out.strip() else "")

# 2) MSVC cl.exe（不在 PATH 时回落到自装的 tools/VS2022）
cl = shutil.which("cl")
detail = cl or ""
if not cl:
    found = sorted(glob.glob(os.path.join(
        ROOT, "tools", "VS2022", "VC", "Tools", "MSVC", "*", "bin", "HostX64", "x64", "cl.exe")))
    if found:
        cl = found[-1]
        detail = cl + "（未在 PATH；scripts/ns-run.py 会自动 call vcvars64.bat）"
    else:
        detail = "未找到 cl.exe（需安装 VS Build Tools 或 call vcvars64.bat）"
add("2 MSVC cl.exe", bool(cl), detail)

# 3) CUDA 12.8 nvcc（自组装 tools/cuda-12.8）
nvcc = os.path.join(ROOT, "tools", "cuda-12.8", "bin", "nvcc.exe")
rc, out = run([nvcc, "-V"])
line = [x for x in out.splitlines() if "release" in x]
add("3 nvcc 12.8", rc == 0 and "release 12.8" in out,
    line[0].strip() if line else (out.strip().splitlines()[0] if out.strip() else ""))

# 4) torch + GPU
try:
    import torch
    ok = torch.cuda.is_available()
    cap = torch.cuda.get_device_capability(0) if ok else None
    add("4 torch CUDA", ok,
        "torch %s / cuda %s / cap %s / %s" % (
            torch.__version__, torch.version.cuda, cap,
            torch.cuda.get_device_name(0) if ok else "-"))
except Exception as e:  # noqa: BLE001
    add("4 torch CUDA", False, repr(e))

# 5) tiny-cuda-nn
try:
    import tinycudann as tcnn
    add("5 tinycudann", True, "version %s" % getattr(tcnn, "__version__", "?"))
except Exception as e:  # noqa: BLE001
    add("5 tinycudann", False, ("%s: %s" % (type(e).__name__, e))[:200])

# 6) ns-train 可用
ns_train = os.path.join(ROOT, ".venv", "Scripts", "ns-train.exe")
rc, out = run([ns_train, "--help"], timeout=300)
models = [m for m in ("nerfacto", "splatfacto", "tetra-nerf", "zipnerf") if m in out]
# tyro 在「有必填位置子命令 + --help」时会打印完整帮助但退出码是 1，所以只看帮助内容
add("6 ns-train --help", len(models) == 4,
    "models: " + ",".join(models) + "（rc=%s，--help 打印完整即为可用）" % rc)

# 7) COLMAP（含参数垫片）
shim = os.path.join(ROOT, "tools", "colmap-shim")
env_path = shim + os.pathsep + os.environ.get("PATH", "")
rc, out = run([os.path.join(shim, "colmap.cmd"), "-h"], timeout=120)
add("7 COLMAP 4.2.1", rc == 0 and "COLMAP" in out,
    out.strip().splitlines()[0] if out.strip() else "colmap-shim 不可用")

# 8) ffmpeg
ff = shutil.which("ffmpeg")
rc, out = run([ff, "-version"]) if ff else (-1, "")
add("8 ffmpeg", rc == 0, out.strip().splitlines()[0] if out.strip() else "未找到")

bad = [n for n, ok, _ in results if not ok]
print("")
print("汇总：%d/%d 通过" % (len(results) - len(bad), len(results)))
if bad:
    print("未通过：" + "；".join(bad))
sys.exit(0 if not bad else 1)
