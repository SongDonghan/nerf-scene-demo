
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep + "src")

def env():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.environ.setdefault("TORCH_HOME", os.path.join(root, "tools", "cache", "torch"))
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(root, "tools", "cache", "mpl"))
    os.environ.setdefault("TORCH_CUDA_ARCHITECTURES", "120")

env()
import torch
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.cameras.rays import RayBundle
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.cameras.camera_optimizers import CameraOptimizerConfig
from nerfstudio.model_components.losses import distortion_loss, interlevel_loss
from nerfstudio.models.nerfacto import NerfactoModel, NerfactoModelConfig

def make_raybundle(n_rays, device):
    """直接造一维 RayBundle：Cameras.generate_rays 会返回 (h, w, ...) 的二维 batch，模型只吃 (N, ...)。"""
    w = 64
    h = max(1, n_rays // w)
    n = w * h
    fx = fy = 100.0
    cx, cy = w / 2.0, h / 2.0
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    dirs_cam = torch.stack([(xs.reshape(-1) + 0.5 - cx) / fx,
                            (ys.reshape(-1) + 0.5 - cy) / fy,
                            -torch.ones(n, device=device)], dim=-1)
    dirs_cam = dirs_cam / dirs_cam.norm(dim=-1, keepdim=True)
    c2w = torch.eye(4, device=device)
    c2w[2, 3] = 4.0
    dirs = dirs_cam @ c2w[:3, :3].T
    origins = c2w[:3, 3].expand(n, 3).contiguous()
    rb = RayBundle(
        origins=origins,
        directions=dirs,
        pixel_area=torch.full((n, 1), 1.0 / (fx * fy), device=device),
        camera_indices=torch.zeros((n, 1), dtype=torch.long, device=device),
        nears=torch.zeros((n, 1), device=device),
        fars=torch.full((n, 1), 10.0, device=device),
    )
    return rb, w, h

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rays", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--num-images", type=int, default=18)
    ap.add_argument("--implementation", default="torch")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(0)
    model = NerfactoModel(
        config=NerfactoModelConfig(implementation=a.implementation,
                                camera_optimizer=CameraOptimizerConfig(mode="off")),
        scene_box=SceneBox(aabb=torch.tensor([[-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]], device=dev)),
        num_train_data=a.num_images,
        metadata={"depth_filenames": None, "depth_unit_scale_factor": 1e-3},
        device=dev,
    ).to(dev)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    rb, w, h = make_raybundle(a.rays, dev)
    n = int(rb.origins.shape[0])

    def step():
        outputs = model.get_outputs(rb)
        target = torch.rand_like(outputs["rgb"])
        # 与 nerfstudio 训练等价的三种损失（不调用 get_loss_dict，它要求 batch 里是整幅图）
        loss = ((outputs["rgb"] - target) ** 2).mean()
        loss = loss + interlevel_loss(outputs["weights_list"], outputs["ray_samples_list"])
        loss = loss + distortion_loss(outputs["weights_list"], outputs["ray_samples_list"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss

    for _ in range(a.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    for _ in range(a.steps):
        step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / a.steps

    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30
    free_b, total_b = torch.cuda.mem_get_info()
    info = {
        "rays": n, "img": [w, h], "steps": a.steps,
        "s_per_iter": round(dt, 4),
        "iters_per_s": round(1.0 / dt, 3),
        "peak_allocated_gb": round(peak_alloc, 2),
        "peak_reserved_gb": round(peak_res, 2),
        "free_after_gb": round(free_b / 2**30, 2),
        "total_gb": round(total_b / 2**30, 2),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "implementation": a.implementation,
    }
    print(json.dumps(info, ensure_ascii=False))
    if a.json_out:
        with open(a.json_out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(info, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
