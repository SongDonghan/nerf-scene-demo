import sys, time, torch
sys.path.insert(0, "src")
torch.set_float32_matmul_precision("high")
from mininerf.dataset import RayBatch, load_frames, normalize_batch
from mininerf.model import NeRFMLP, PositionalEncoding, render_rays, stratified_t, sample_pdf

dev = "cuda"
frames, focal = load_frames("data/synthetic", downscale=2)
batch = normalize_batch(RayBatch(frames, focal).to(dev), *(lambda b: (b.center, b.radius))(RayBatch(frames, focal).to(dev)))

def bench(hidden, layers, ncoarse, nfine, bs, use_bf16, iters=15):
    pe = PositionalEncoding(10).to(dev); de = PositionalEncoding(4).to(dev)
    m = NeRFMLP(pe, de, hidden=hidden, num_layers=layers).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=5e-4)
    s = batch.sample(bs)
    o, d, gt, near, far = s["origins"], s["dirs"], s["rgbs"], s["near"], s["far"]
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(iters):
        tc = stratified_t({"near": near, "far": far}, ncoarse, perturb=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            rgb, _, w = render_rays(m, pe, de, o, d, tc.to(dev), white_bg=True)
            if nfine:
                tf = sample_pdf(tc.to(dev), w, nfine, perturb=True)
                tall, _ = torch.sort(torch.cat([tc.to(dev), tf], -1), -1)
                rgb, _, _ = render_rays(m, pe, de, o, d, tall, white_bg=True)
            loss = ((rgb - gt) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); dt = (time.time() - t0) / iters
    print(f"hidden={hidden} L={layers} n={ncoarse}+{nfine} bs={bs} bf16={use_bf16}: {dt*1000:.0f} ms/iter {bs/dt:.0f} rays/s", flush=True)

bench(256, 8, 64, 128, 1024, False)
bench(256, 8, 64, 128, 1024, True)
bench(128, 6, 48, 96, 2048, True)
bench(128, 6, 48, 96, 4096, True)
