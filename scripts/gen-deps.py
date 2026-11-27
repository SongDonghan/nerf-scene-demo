import json, urllib.request, re

d = json.load(urllib.request.urlopen("https://pypi.org/pypi/nerfstudio/1.1.5/json", timeout=60))
reqs = d["info"]["requires_dist"] or []
keep = []
for r in reqs:
    if "extra ==" in r:
        continue
    # skip non-win32 markers
    if re.search(r'sys_platform\s*!=\s*"win32"', r):
        continue
    if re.search(r'sys_platform\s*==\s*"(linux|darwin)"', r):
        continue
    if "platform_machine" in r:
        continue
    keep.append(r.split(";")[0].strip())
skip = {"nerfacc==0.5.2", "gsplat==1.4.0", "fpsample"}
out = [k for k in keep if k not in skip]
for k in out:
    print(k)
print("#COUNT", len(out))
