#!/usr/bin/env python
"""Fetch a HuggingFace dataset from a mirror with N workers and resume."""
import argparse, json, os, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

def api(repo, endpoint):
    url = f"{endpoint}/api/datasets/{repo}?blobs=true"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(10 * (attempt + 1)); continue
            raise
    raise SystemExit("api failed")

def size_of(p):
    try: return os.path.getsize(p)
    except OSError: return 0

def fetch(repo, rel, dest, endpoint, total, done_bytes, lock):
    dst = dest / rel
    if dst.exists() and dst.stat().st_size == total:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    have = size_of(part)
    if have >= total and total > 0:
        os.replace(part, dst); return 0
    req = urllib.request.Request(f"{endpoint}/datasets/{repo}/resolve/main/{rel}")
    if have: req.add_header("Range", f"bytes={have}-")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            mode = "ab" if have and r.status == 206 else "wb"
            if mode == "wb": have = 0
            with open(part, mode) as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk: break
                    f.write(chunk); have += len(chunk)
    except Exception as e:
        print(f"[err] {rel}: {e}", flush=True); return -1
    if total and have != total:
        print(f"[short] {rel}: {have}/{total}", flush=True); return -1
    os.replace(part, dst)
    return have

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--prefix", action="append", default=[])
    ap.add_argument("--endpoint", default="https://hf-mirror.com")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    dest = Path(args.dest)
    meta = api(args.repo, args.endpoint)
    files = [(s["rfilename"], s.get("size", 0) or 0) for s in meta["siblings"]]
    if args.prefix:
        files = [f for f in files if any(f[0].startswith(p) for p in args.prefix)]
    files = [f for f in files if f[0] not in (".gitattributes", "README.md")]
    total = sum(s for _, s in files)
    print(f"[plan] {args.repo}: {len(files)} files, {total/1e9:.2f} GB", flush=True)
    got = 0; t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch, args.repo, rel, dest, args.endpoint, size, 0, None) for rel, size in files]
        for i, f in enumerate(as_completed(futs), 1):
            got += max(f.result(), 0)
            if i % 50 == 0 or i == len(futs):
                el = time.time() - t0
                print(f"[{i}/{len(futs)}] {got/1e9:.2f} GB  {got/1e6/max(el,1):.1f} MB/s", flush=True)
    print("[done]", flush=True)

if __name__ == "__main__":
    main()
