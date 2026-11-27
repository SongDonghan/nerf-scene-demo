import urllib.request, re, os, zipfile, io, shutil
OUT = 'D:/Document/Github/nerf-scene-demo/tools/wheels'
HOME = 'D:/Document/Github/nerf-scene-demo/tools/cuda-12.8'
os.makedirs(OUT, exist_ok=True)

def fetch(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'pip/26.0'}), timeout=timeout).read()

def pick(pkg):
    html = fetch('https://pypi.tuna.tsinghua.edu.cn/simple/%s/' % pkg).decode('utf-8','replace')
    hrefs = [h.split('#')[0] for h in re.findall(r'href="([^"]+)"', html)]
    cands = []
    for h in hrefs:
        name = h.split('/')[-1]
        m = re.match(r'%s-(12\.8\.[0-9.]+)-py3-none-win_amd64\.whl$' % pkg.replace('-', '_'), name)
        if m:
            cands.append((tuple(int(x) for x in m.group(1).split('.')), h, name))
    cands.sort()
    return cands[-1] if cands else None

for pkg in ['nvidia-cublas-cu12', 'nvidia-curand-cu12']:
    got = pick(pkg)
    if not got:
        print('[MISS]', pkg); continue
    ver, href, name = got
    print('[PICK]', name)
    if href.startswith('/'):
        href = 'https://pypi.tuna.tsinghua.edu.cn' + href
    elif not href.startswith('http'):
        href = 'https://pypi.tuna.tsinghua.edu.cn/simple/%s/' % pkg + href
    whl = os.path.join(OUT, name)
    if not (os.path.exists(whl) and os.path.getsize(whl) > 100000):
        data = fetch(href, 300)
        open(whl, 'wb').write(data)
        print('   downloaded %.1f MiB' % (len(data)/1048576.0))
    z = zipfile.ZipFile(whl)
    n_inc = n_lib = 0
    for info in z.infolist():
        if info.is_dir(): continue
        parts = info.filename.split('/')
        # pattern: nvidia/<comp>/include/... or nvidia/<comp>/lib/... or bin/...
        if len(parts) < 4 or parts[0] != 'nvidia': continue
        kind = parts[2]
        if kind not in ('include', 'lib'): continue
        rel = '/'.join(parts[2:])
        target = os.path.join(HOME, rel.replace('/', os.sep))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with z.open(info) as s, open(target, 'wb') as f:
            shutil.copyfileobj(s, f)
        if kind == 'include': n_inc += 1
        else: n_lib += 1
    print('   grafted: %d headers, %d libs' % (n_inc, n_lib))

print('--- check ---')
for rel in ['include/cublas_v2.h', 'include/cublasLt.h', 'include/curand.h', 'include/curand_kernel.h', 'lib/x64/cublas.lib', 'lib/x64/curand.lib']:
    p = os.path.join(HOME, rel.replace('/', os.sep))
    print('  %-26s %s' % (rel, ('OK %d' % os.path.getsize(p)) if os.path.exists(p) else 'MISSING'))