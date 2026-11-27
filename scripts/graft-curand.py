import urllib.request, re, os, zipfile, shutil
OUT = 'D:/Document/Github/nerf-scene-demo/tools/wheels'
HOME = 'D:/Document/Github/nerf-scene-demo/tools/cuda-12.8'
def fetch(url, timeout=300):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'pip/26.0'}), timeout=timeout).read()
pkg = 'nvidia-curand-cu12'
html = fetch('https://pypi.tuna.tsinghua.edu.cn/simple/%s/' % pkg).decode('utf-8','replace')
hrefs = [h.split('#')[0] for h in re.findall(r'href="([^"]+)"', html)]
cands = []
for h in hrefs:
    name = h.split('/')[-1]
    m = re.match(r'nvidia_curand_cu12-([0-9.]+)-py3-none-win_amd64\.whl$', name)
    if m:
        cands.append((tuple(int(x) for x in m.group(1).split('.')), h, name))
cands.sort()
print('versions found:', [c[2] for c in cands][-3:])
if not cands:
    print('NO CURAND WHEEL')
else:
    ver, href, name = cands[-1]
    print('[PICK]', name)
    if href.startswith('/'): href = 'https://pypi.tuna.tsinghua.edu.cn' + href
    elif not href.startswith('http'): href = 'https://pypi.tuna.tsinghua.edu.cn/simple/%s/' % pkg + href
    whl = os.path.join(OUT, name)
    if not (os.path.exists(whl) and os.path.getsize(whl) > 100000):
        data = fetch(href)
        open(whl, 'wb').write(data)
        print('   downloaded %.1f MiB' % (len(data)/1048576.0))
    z = zipfile.ZipFile(whl)
    n = 0
    for info in z.infolist():
        if info.is_dir(): continue
        parts = info.filename.split('/')
        if len(parts) < 4 or parts[0] != 'nvidia': continue
        kind = parts[2]
        if kind not in ('include', 'lib'): continue
        rel = '/'.join(parts[2:])
        target = os.path.join(HOME, rel.replace('/', os.sep))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with z.open(info) as s, open(target, 'wb') as f:
            shutil.copyfileobj(s, f)
        n += 1
    print('   grafted', n, 'files')
print('--- check ---')
for rel in ['include/cublas_v2.h', 'include/curand.h', 'include/curand_kernel.h']:
    p = os.path.join(HOME, rel.replace('/', os.sep))
    print('  %-26s %s' % (rel, ('OK %d' % os.path.getsize(p)) if os.path.exists(p) else 'MISSING'))