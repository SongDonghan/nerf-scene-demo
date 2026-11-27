import urllib.request, os, time, re, sys
OUT = 'D:/Document/Github/nerf-scene-demo/tools/wheels'
os.makedirs(OUT, exist_ok=True)
base = 'https://developer.download.nvidia.com/compute/cuda/redist/'
files = [
  'cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.8.90-archive.zip',
  'cuda_nvcc/windows-x86_64/cuda_nvcc-windows-x86_64-12.8.93-archive.zip',
]
for rel in files:
    url = base + rel
    fn = rel.split('/')[-1]
    dest = os.path.join(OUT, fn)
    if os.path.exists(dest):
        print('[HAVE]', fn, os.path.getsize(dest)); continue
    print('[GET ]', fn, flush=True)
    t0 = time.time(); last = t0
    try:
        req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=300) as r, open(dest+'.part','wb') as f:
            total = int(r.headers.get('Content-Length') or 0)
            got = 0
            while True:
                c = r.read(1048576)
                if not c: break
                f.write(c); got += len(c)
                if time.time()-last > 8:
                    print('   %.0f%% %.1f/%.1f MiB %.0f KB/s' % (100.0*got/max(total,1), got/1048576.0, total/1048576.0, got/1024.0/(time.time()-t0)), flush=True)
                    last = time.time()
        os.replace(dest+'.part', dest)
        print('   OK %.1f MiB %.1fs' % (os.path.getsize(dest)/1048576.0, time.time()-t0), flush=True)
    except Exception as e:
        print('   ERR', type(e).__name__, e, flush=True)
print('done')