import urllib.request, re, os, zipfile, shutil
OUT = 'D:/Document/Github/nerf-scene-demo/tools/wheels'
HOME = 'D:/Document/Github/nerf-scene-demo/tools/cuda-12.8'
def fetch(url, timeout=600):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'pip/26.0'}), timeout=timeout).read()

for pkg in ['nvidia-cusparse-cu12', 'nvidia-cusolver-cu12']:
    html = fetch('https://pypi.tuna.tsinghua.edu.cn/simple/%s/' % pkg, 120).decode('utf-8','replace')
    hrefs = [h.split('#')[0] for h in re.findall(r'href="([^"]+)"', html)]
    pkg_u = pkg.replace('-', '_')
    cands = []
    for h in hrefs:
        name = h.split('/')[-1]
        m = re.match(r'%s-([0-9.]+)-py3-none-win_amd64\.whl$' % pkg_u, name)
        if m:
            cands.append((tuple(int(x) for x in m.group(1).split('.')), h, name))
    cands.sort()
    if not cands:
        print('[MISS]', pkg); continue
    ver, href, name = cands[-1]
    print('[PICK]', name, flush=True)
    if href.startswith('/'): href = 'https://pypi.tuna.tsinghua.edu.cn' + href
    elif not href.startswith('http'): href = 'https://pypi.tuna.tsinghua.edu.cn/simple/%s/' % pkg + href
    whl = os.path.join(OUT, name)
    if not (os.path.exists(whl) and os.path.getsize(whl) > 100000):
        data = fetch(href)
        open(whl, 'wb').write(data)
        print('   downloaded %.1f MiB' % (len(data)/1048576.0), flush=True)
    z = zipfile.ZipFile(whl)
    n = 0
    for info in z.infolist():
        if info.is_dir(): continue
        parts = info.filename.split('/')
        if len(parts) < 4 or parts[0] != 'nvidia': continue
        if parts[2] not in ('include', 'lib'): continue
        rel = '/'.join(parts[2:])
        target = os.path.join(HOME, rel.replace('/', os.sep))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with z.open(info) as s, open(target, 'wb') as f:
            shutil.copyfileobj(s, f)
        n += 1
    print('   grafted', n, 'files', flush=True)

print('--- check ---')
for rel in ['include/cusparse.h', 'include/cusolverDn.h', 'include/cusolver_common.h', 'include/cublas_v2.h', 'include/curand.h']:
    p = os.path.join(HOME, rel.replace('/', os.sep))
    print('  %-30s %s' % (rel, ('OK %d' % os.path.getsize(p)) if os.path.exists(p) else 'MISSING'))
