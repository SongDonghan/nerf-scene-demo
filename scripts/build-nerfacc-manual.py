import torch, time
from nerfacc.cuda import _backend
print("[ok] _C:", getattr(_backend._C, "__file__", "?"), flush=True)
from nerfacc import OccGridEstimator
roi = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], device="cuda")
occ = OccGridEstimator(roi_aabb=roi, resolution=64)
def occ_eval_fn(x):
    return torch.ones(x.shape[0], 1, device=x.device)
t0 = time.time()
occ._update(step=0, occ_eval_fn=occ_eval_fn)
torch.cuda.synchronize()
print("[ok] OccGridEstimator._update on GPU in %.2fs" % (time.time() - t0), flush=True)
print("[ok] occs:", tuple(occ.occs.shape), flush=True)
print("[DONE] nerfacc CUDA kernels working", flush=True)
