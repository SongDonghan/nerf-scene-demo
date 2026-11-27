import zipfile, os, shutil
ROOT = 'D:/Document/Github/nerf-scene-demo'
HOME = os.path.join(ROOT, 'tools', 'cuda-12.8')
NVCC = os.path.join(ROOT, 'tools/wheels/cuda_nvcc-windows-x86_64-12.8.93-archive.zip')
CUDART = os.path.join(ROOT, 'tools/wheels/cuda_cudart-windows-x86_64-12.8.90-archive.zip')
CCCL_INC = os.path.join(ROOT, '.venv/Lib/site-packages/nvidia/cuda_cccl/include')

os.makedirs(HOME, exist_ok=True)

def extract_strip(zp, dest):
    z = zipfile.ZipFile(zp)
    n = 0
    for info in z.infolist():
        parts = info.filename.split('/')
        if len(parts) < 2:
            continue
        rel = '/'.join(parts[1:])
        if not rel or info.is_dir():
            continue
        target = os.path.join(dest, rel.replace('/', os.sep))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with z.open(info) as src, open(target, 'wb') as dst:
            shutil.copyfileobj(src, dst)
        n += 1
    return n

n1 = extract_strip(NVCC, HOME)
print('nvcc files extracted:', n1)
n2 = extract_strip(CUDART, HOME)
print('cudart files extracted:', n2)

# cccl headers
if os.path.isdir(CCCL_INC):
    cnt = 0
    for sub in ['cub', 'thrust', 'cuda', 'nv']:
        s = os.path.join(CCCL_INC, sub)
        d = os.path.join(HOME, 'include', sub)
        if os.path.isdir(s) and not os.path.isdir(d):
            shutil.copytree(s, d)
            cnt += 1
    print('cccl dirs copied:', cnt)

print()
print('=== CUDA_HOME layout ===')
for sub in ['bin', 'lib/x64', 'nvvm/bin', 'include']:
    p = os.path.join(HOME, sub.replace('/', os.sep))
    if os.path.isdir(p):
        items = sorted(os.listdir(p))
        print('%-12s %d items: %s' % (sub, len(items), ', '.join(items[:12])))
    else:
        print('%-12s MISSING' % sub)

print()
print('=== critical files ===')
for rel in ['bin/nvcc.exe', 'bin/cicc.exe', 'bin/nvcc.profile', 'nvvm/bin/cicc.exe', 'include/cuda_runtime.h', 'include/crt/host_config.h', 'lib/x64/cudart.lib', 'lib/x64/cudart_static.lib']:
    p = os.path.join(HOME, rel.replace('/', os.sep))
    print('  %-28s %s' % (rel, ('OK %d bytes' % os.path.getsize(p)) if os.path.exists(p) else 'MISSING'))