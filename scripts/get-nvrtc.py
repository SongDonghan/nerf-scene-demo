# -*- coding: utf-8 -*-
"""Download the CUDA 12.8 nvrtc redist archive and graft headers/libs/DLLs.

tiny-cuda-nn 2.0 的 setup.py 里是 libraries=["cuda", "nvrtc"]，且 rtc_kernel.cu 直接
#include <nvrtc.h>。我们自组装的 tools/cuda-12.8 里没有 nvrtc，故补上。
"""
import os
import shutil
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUDA_HOME = os.path.join(ROOT, "tools", "cuda-12.8")
ZIP = os.path.join(ROOT, "tools", "wheels", "cuda_nvrtc-12.8.93-archive.zip")
BASE = "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvrtc/windows-x86_64"
CANDS = [
    "cuda_nvrtc-windows-x86_64-12.8.93-archive.zip",
    "cuda_nvrtc-windows-x86_64-12.8.90-archive.zip",
    "cuda_nvrtc-windows-x86_64-12.8.88-archive.zip",
]


def download():
    os.makedirs(os.path.dirname(ZIP), exist_ok=True)
    for name in CANDS:
        url = BASE + "/" + name
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/3.10"})
            with urllib.request.urlopen(req, timeout=60) as r:
                total = int(r.headers.get("Content-Length") or 0)
                print("[get] %s (%.1f MiB)" % (name, total / 1048576.0))
                tmp = ZIP + ".part"
                done = 0
                with open(tmp, "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                os.replace(tmp, ZIP)
                print("[ok] %d bytes -> %s" % (done, ZIP))
                return ZIP
        except Exception as e:  # noqa: BLE001
            print("[miss] %s: %s" % (name, e))
    raise SystemExit("no nvrtc archive could be downloaded")


def graft(zip_path):
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            parts = info.filename.split("/")
            parts = parts[1:] if len(parts) > 1 else parts
            rel = "/".join(parts)
            low = rel.lower()
            if not (low.endswith(".h") or low.endswith(".lib") or low.endswith(".dll")):
                continue
            dst = os.path.join(CUDA_HOME, *parts)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(info) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
            n += 1
            print("[put] %s (%d bytes)" % (rel, info.file_size))
            if low.endswith(".dll"):
                scen = os.path.join(ROOT, ".venv", "Scripts", os.path.basename(dst))
                shutil.copyfile(dst, scen)
                print("[dll] copied to .venv/Scripts/" + os.path.basename(dst))
    print("[done] %d files grafted into %s" % (n, CUDA_HOME))


if __name__ == "__main__":
    graft(ZIP if os.path.exists(ZIP) else download())
