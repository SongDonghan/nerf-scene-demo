import glob, os, site, torch
sp = site.getsitepackages()[-1]
pyds = glob.glob(os.path.join(sp, "**", "*.pyd"), recursive=True)
print("pyd files:", [p for p in pyds if "gsplat" in p.lower() or "nerfacc" in p.lower()])
try:
    from gsplat.strategy import DefaultStrategy
    print("[ok] gsplat.strategy.DefaultStrategy imported")
except Exception as e:
    print("[ERR] strategy:", type(e).__name__, e)
try:
    import gsplat.csrc as c
    print("[ok] gsplat.csrc:", c, getattr(c, "__file__", "?"))
except Exception as e:
    print("[ERR] gsplat.csrc:", type(e).__name__, e)

from nerfacc import OccGridEstimator
roi = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], device="cuda")
occ = OccGridEstimator(roi_aabb=roi, resolution=64).to("cuda")
def occ_eval_fn(x):
    return torch.ones(x.shape[0], 1, device=x.device)
occ._update(step=0, occ_eval_fn=occ_eval_fn)
torch.cuda.synchronize()
print("[ok] nerfacc _update on GPU, occs:", tuple(occ.occs.shape))
