
"""运行任意命令并轮询 nvidia-smi，统计显存占用峰值/均值。用法：python scripts/measure-vram.py -- <命令...>"""
import json, subprocess, sys, time

def gpu_used_mb():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
        return [int(x) for x in out]
    except Exception:
        return []

def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        print("usage: measure-vram.py -- <cmd...>")
        return 2
    base = gpu_used_mb()
    t0 = time.time()
    proc = subprocess.Popen(argv)
    samples = []
    while proc.poll() is None:
        u = gpu_used_mb()
        if u:
            samples.append(u[0])
        time.sleep(0.5)
    rc = proc.wait()
    elapsed = time.time() - t0
    if samples:
        info = {"rc": rc, "elapsed_s": round(elapsed, 1),
                "base_mb": base[0] if base else None,
                "peak_mb": max(samples), "samples": len(samples)}
    else:
        info = {"rc": rc, "elapsed_s": round(elapsed, 1)}
    print(json.dumps(info, ensure_ascii=False))
    return rc

if __name__ == "__main__":
    sys.exit(main())
