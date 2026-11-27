import io, os, sys, tarfile, urllib.request, zipfile, time

ROOT = r"D:\Document\Github\nerf-scene-demo\tools\src\tiny-cuda-nn\dependencies"
ITEMS = [
    ("cutlass", "https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v3.9.2"),
    ("fmt", "https://codeload.github.com/fmtlib/fmt/tar.gz/refs/tags/10.2.1"),
]

def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 100000:
        print("[cached]", os.path.basename(dest), os.path.getsize(dest), flush=True)
        return
    req = urllib.request.Request(url, headers={"User-Agent": "py"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        n = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            n += len(chunk)
    print("[dl] %s %.1f MiB in %.0fs" % (os.path.basename(dest), n / 1048576, time.time() - t0), flush=True)

def extract(tgz, dest, strip=1):
    buf = io.BytesIO(open(tgz, "rb").read())
    with tarfile.open(fileobj=buf, mode="r:gz") as tf:
        members = tf.getmembers()
        top = members[0].name.split("/")[0]
        os.makedirs(dest, exist_ok=True)
        kept = 0
        for m in members:
            parts = m.name.split("/")[strip:]
            if not parts or parts[0] == "":
                continue
            m.name = "/".join(parts)
            if m.isdir():
                continue
            tf.extract(m, dest)
            kept += 1
    print("[extract] %s -> %s (%d files)" % (os.path.basename(tgz), dest, kept), flush=True)

tmp = os.path.join(ROOT, "_dl")
os.makedirs(tmp, exist_ok=True)
for name, url in ITEMS:
    tgz = os.path.join(tmp, name + ".tar.gz")
    fetch(url, tgz)
    dest = os.path.join(ROOT, name)
    if os.path.isdir(dest):
        sub = os.listdir(dest)
        print("[skip] exists", name, len(sub), flush=True)
        continue
    extract(tgz, dest)

for name in ("cutlass", "fmt"):
    d = os.path.join(ROOT, name)
    ok = os.path.isdir(d)
    print(name, "ok=", ok, "entries=", len(os.listdir(d)) if ok else 0, flush=True)
    if name == "cutlass":
        print("  cutlass version.h:", os.path.exists(os.path.join(d, "include", "cutlass", "version.h")), flush=True)
    if name == "fmt":
        print("  fmt format.cc:", os.path.exists(os.path.join(d, "src", "format.cc")), flush=True)
print("[DONE]", flush=True)
