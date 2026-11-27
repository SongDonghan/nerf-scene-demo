import urllib.request, time, os, re

OUT = 'D:/Document/Github/nerf-scene-demo/tools/wheels'
os.makedirs(OUT, exist_ok=True)
BASE = 'https://pypi.tuna.tsinghua.edu.cn/simple/%s/'
pkgs = [('nvidia-cuda-nvcc-cu12','12.8.93'),('nvidia-cuda-runtime-cu12','12.8.90'),('nvidia-cuda-cccl-cu12','12.8.90')]

def fetch(url, timeout=60):
    req = urllib.request.Request(url, headers={'User-Agent': 'pip/26.0'})
    return urllib.request.urlopen(req, timeout=timeout)

for pkg, ver in pkgs:
    idx = fetch(BASE % pkg).read().decode('utf-8','replace')
    hrefs = re.findall(r'href="([^"]+)"', idx)
    cand = []
    for h in hrefs:
        url = h.split('#')[0]
        name = url.split('/')[-1]
        if 'win_amd64' in name and ver in name and name.endswith('.whl'):
            cand.append(url)
    if not cand:
        print('[MISS]', pkg, ver, 'hrefs=', len(hrefs))
        for h in hrefs[:3]: print('   sample:', h[:120])
        continue
    url = cand[0]
    if url.startswith('/'):
        url = 'https://pypi.tuna.tsinghua.edu.cn' + url
    elif not url.startswith('http'):
        url = 'https://pypi.tuna.tsinghua.edu.cn/simple/' + pkg + '/' + url
    fn = url.split('/')[-1]
    dest = os.path.join(OUT, fn)
    if os.path.exists(dest) and os.path.getsize(dest) > 500000:
        print('[HAVE]', fn, '%.1f MiB' % (os.path.getsize(dest)/1048576.0)); continue
    print('[GET ]', fn)
    t0 = time.time()
    try:
        with fetch(url, 180) as r, open(dest,'wb') as f:
            total = int(r.headers.get('Content-Length') or 0)
            got = 0; last = time.time()
            while True:
                c = r.read(262144)
                if not c: break
                f.write(c); got += len(c)
                if time.time()-last > 5:
                    print('   %.0f%% %d/%d %.0f KB/s' % (100.0*got/max(total,1), got, total, got/1024.0/(time.time()-t0))); last=time.time()
        sz = os.path.getsize(dest)
        print('   OK %.1f MiB %.1fs %.0f KB/s' % (sz/1048576.0, time.time()-t0, sz/1024.0/max(time.time()-t0,0.001)))
    except Exception as e:
        print('   ERR', type(e).__name__, e)
print('done')