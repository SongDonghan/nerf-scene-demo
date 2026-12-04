"""scripts/ff-init.py — 单图 → 3D 前馈初始化（TripoSR）：一张图出网格，再转成可直接漫游的高斯点。

为什么要这一步：docs/NEXT.md 主线是「前馈给初始化 + 3DGS 精修」。前馈模型自己训练要几万组
多视图监督和多卡，本机不可能；所以复用开源 TripoSR（MIT，单图 → 三平面 → 网格），把它的
输出当作 3DGS 的初始几何，训练侧零改动。

用法（在 .venv-ff 里跑，不要把 torch 装进主 .venv）：
  .venv-ff/Scripts/python.exe scripts/ff-init.py --image data/x.jpg --out outputs/_ff/demo

流程：
  1. 注入 torchmcubes 兼容层（用 scikit-image 的 marching cubes 实现），免得为 MSVC/CUDA
     去编译 tatsy/torchmcubes —— 本机没有 cl.exe，编译必失败；
  2. TripoSR 单图前向得到 scene code，按三平面密度场做 marching cubes 出带顶点色的网格；
  3. 在网格表面按面积均匀采样，每点带面法线：法线方向压扁成各向异性高斯（片状贴面），
     颜色取面顶点色平均；
  4. 复用 scripts/brush_splat.py 的 pack_splats 写 32 字节/点、fmt 3 的 splat.bin，
     scripts/gui/splat-view.js 的 WebGL2 查看器可直接读。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "vendor" / "triposr"))

# TripoSR 的图像编码器是 facebook/dino-vitb16：HF 直连被墙、hf-mirror 的 LFS 大文件也常
# 卡死，所以权重走 ModelScope 落在仓库里，缓存目录也钉在仓库内（默认 ~/.cache 在沙箱外）。
os.environ.setdefault("HF_HOME", str(ROOT / ".tmp" / "hf-cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")


def patch_hf_local_config() -> None:
    """tsr/models/tokenizers/image.py 用 hf_hub_download(repo_id, 'config.json') 拿 DINO 结构，
    repo_id 写成仓库内本地目录时 huggingface_hub 会校验失败。这里把「本地目录」拦下来直接
    返回文件；权重本身随后从 model.ckpt 载入，所以只用得到 config.json。"""
    import huggingface_hub as hub

    orig = hub.hf_hub_download

    def _download(repo_id, filename=None, **kw):
        p = Path(str(repo_id))
        if p.is_dir():
            f = p / (filename or "config.json")
            if f.exists():
                return str(f)
        return orig(repo_id=repo_id, filename=filename, **kw)

    hub.hf_hub_download = _download


def ensure_rembg_stub() -> None:
    """tsr/utils.py 在模块级 import rembg；本机没装（要 onnxruntime + u2net 权重），
    我们自己在 load_image 里做背景处理，所以缺它时注入一个占位模块。"""
    try:
        import rembg  # noqa: F401

        return
    except Exception:
        pass
    mod = types.ModuleType("rembg")

    def remove(img, *a, **kw):
        raise RuntimeError("rembg unavailable; pass --no-remove-bg")

    mod.remove = remove
    sys.modules["rembg"] = mod


def install_mc_shim() -> str:
    """让 tsr.models.isosurface 能 import torchmcubes。返回 "real" 或 "shim"。"""
    try:
        import torchmcubes  # noqa: F401

        return "real"
    except Exception:
        pass

    import torch
    from skimage import measure

    mod = types.ModuleType("torchmcubes")
    mod.__doc__ = "scikit-image 实现的 torchmcubes 兼容层（本机免编译）"

    def marching_cubes(vol, thresh):
        """vol: (D,H,W) 密度体；返回 (verts (N,3) 索引坐标 float32, faces (F,3) int64)。"""
        v = vol.detach().cpu().numpy().astype(np.float32)
        lo = float(v.min())
        hi = float(v.max())
        level = float(thresh)
        if not (lo < level < hi):
            # 密度场整体在阈值一侧：抬/压一点点，避免 skimage 直接抛 ValueError
            level = lo + (hi - lo) * 0.5 if hi > lo else lo
        if hi - lo < 1e-6:
            return torch.zeros((0, 3), dtype=torch.float32), torch.zeros((0, 3), dtype=torch.int64)
        verts, faces, _normals, _values = measure.marching_cubes(v, level=level)
        return (
            torch.from_numpy(verts.astype(np.float32)),
            torch.from_numpy(faces.astype(np.int64)),
        )

    def marching_cubes_with_grad(*args, **kwargs):
        raise RuntimeError("这个兼容层不支持梯度版 marching cubes（前馈推理不需要）")

    mod.marching_cubes = marching_cubes
    mod.marching_cubes_with_grad = marching_cubes_with_grad
    sys.modules["torchmcubes"] = mod
    return "shim"


def bg_cutout(rgb: np.ndarray):
    """原图没有透明通道时，用边框颜色当背景色抠一张遮罩出来。

    截图 / 商品图的背景往往是一整块纯色（白底、黑底、灰底），TripoSR 却按
    「主体居中 + 背景灰色」训练；整张方图直接喂进去，它会把画面边框也当成物体，
    重建出一块薄板（这就是「椅子变成一个黑盒子」的来历）。边框颜色方差很小的时候，
    就按颜色距离取主体、只留最大连通块、填洞、羽化，再走和 alpha 一样的灰底合成。
    """
    h, w = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    spread = float(np.abs(border - bg).mean())
    if spread > 0.12:
        print(f"[ff-init] 背景不匀（边框偏差 {spread:.3f}），跳过自动抠图，按原图继续")
        return None
    mask = np.abs(rgb - bg).max(axis=2) > 0.12
    try:
        from scipy import ndimage

        lab, n = ndimage.label(mask)
        if n > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            mask = lab == int(np.argmax(sizes))
        mask = ndimage.binary_closing(mask, iterations=2)
        mask = ndimage.binary_fill_holes(mask)
        mask = ndimage.binary_dilation(mask, iterations=1)
    except Exception as e:  # scipy 不在就退化成原始颜色掩膜
        print(f"[ff-init] 连通域清理不可用（{type(e).__name__}: {e}），用原始掩膜")
    frac = float(mask.mean())
    if frac < 0.02 or frac > 0.92:
        print(f"[ff-init] 自动抠图前景占 {frac:.1%}，不像一个物体，跳过")
        return None
    from PIL import Image as _Image, ImageFilter

    soft = _Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    alpha = np.asarray(soft).astype(np.float32)[..., None] / 255.0
    print(f"[ff-init] 原图没有透明通道，按边框颜色（{np.round(bg, 2)}）抠背景，前景占 {frac:.1%}")
    return alpha


def load_image(path: Path, remove_bg: bool, fg_ratio: float):
    """读图并按 TripoSR 的约定整理：抠背景（可选）→ 主体缩放到画面 fg_ratio → 灰底 0.5。"""
    from PIL import Image

    img = Image.open(path).convert("RGBA")
    if remove_bg:
        try:
            from rembg import remove

            img = remove(img)
        except Exception as e:  # rembg 或 u2net 权重缺失时不要整条流程挂掉
            print(f"[ff-init] 抠背景不可用（{type(e).__name__}: {e}），按原图继续")
    arr = np.array(img).astype(np.float32) / 255.0
    rgb = arr[..., :3]
    alpha = arr[..., 3:4] if arr.shape[-1] == 4 and arr[..., 3].min() < 0.999 else None
    if alpha is None and remove_bg:
        alpha = bg_cutout(rgb)  # 没有 alpha：用边框颜色当背景自己抠
    if alpha is not None:
        rgb = rgb * alpha + 0.5 * (1.0 - alpha)  # 灰底 0.5，跟 TripoSR 训练一致

        # resize_foreground：裁到不透明区域再等比缩放到 fg_ratio，居中补 0.5
        ys, xs = np.where(alpha[..., 0] > 0.5)
        if len(xs) > 0:
            x0, x1 = xs.min(), xs.max() + 1
            y0, y1 = ys.min(), ys.max() + 1
            rgb = rgb[y0:y1, x0:x1]
    h, w = rgb.shape[:2]
    side = max(h, w)
    square = np.full((side, side, 3), 0.5, dtype=np.float32)
    square[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = rgb
    if fg_ratio < 1.0:
        target = max(1, int(round(side * fg_ratio)))
        pil = Image.fromarray((np.clip(square, 0, 1) * 255).astype(np.uint8))
        pil = pil.resize((target, target), Image.LANCZOS)
        canvas = Image.new("RGB", (side, side), (128, 128, 128))
        canvas.paste(pil, ((side - target) // 2, (side - target) // 2))
        square = np.array(canvas).astype(np.float32) / 255.0
    return np.clip(square, 0, 1)


def quat_from_z(normals: np.ndarray) -> np.ndarray:
    """把 +Z 转到每个面法线的四元数（w, x, y, z）。"""
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n = normals.astype(np.float64)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    dot = n @ z
    axis = np.cross(np.broadcast_to(z, n.shape), n)
    alen = np.linalg.norm(axis, axis=1, keepdims=True)
    w = 1.0 + dot
    quat = np.concatenate([w[:, None], axis], axis=1)
    flip = dot < -0.999  # 180°：绕任意垂直轴转
    if flip.any():
        quat[flip] = np.array([0.0, 1.0, 0.0, 0.0])
    quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-9)
    return quat.astype(np.float32)


def mesh_to_splats(mesh, count: int, thickness: float = 0.22):
    """网格表面均匀采样 → 片状各向异性高斯。"""
    import trimesh

    mesh = mesh.copy()
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    area = float(mesh.area)
    if area <= 0 or len(mesh.faces) == 0:
        raise SystemExit("[ff-init] 网格没有面积，前馈可能失败：检查输入图是否有主体")

    # 按面积随机采样（sample_surface_even 依赖 scipy，这里不引）
    pts, fidx = trimesh.sample.sample_surface(mesh, count)
    fidx = np.asarray(fidx, dtype=np.int64)
    pts = np.asarray(pts, dtype=np.float32)

    vc = getattr(mesh.visual, "vertex_colors", None)
    if vc is None or len(vc) == 0:
        colors = np.full((len(mesh.faces), 3), 0.7, dtype=np.float32)
    else:
        colors = np.asarray(vc, dtype=np.float32)[:, :3] / 255.0
        colors = colors[mesh.faces].mean(axis=1)

    spacing = float(np.sqrt(area / max(count, 1)))  # 平均每点占的面积
    s_in = spacing * 1.6  # 面内半径，略大于间距保证不留缝
    s_out = spacing * thickness
    scale = np.stack([np.full(count, s_out), np.full(count, s_in), np.full(count, s_in)], axis=1).astype(np.float32)
    quat = quat_from_z(mesh.face_normals[fidx])
    rgb = np.clip(colors[fidx], 0.0, 1.0).astype(np.float32)
    opacity = np.full(count, 0.99, dtype=np.float32)
    radius = np.linalg.norm(scale, axis=1)

    return {
        "count": int(count),
        "xyz": pts,
        "scale": scale,
        "quat": quat,
        "rgb": rgb,
        "opacity": opacity,
        "radius": radius,
        "area": area,
        "spacing": spacing,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="单图 → 3D 前馈初始化（TripoSR）→ 可漫游高斯点")
    ap.add_argument("--image", required=True, help="输入图（物体居中、背景干净的图效果最好）")
    ap.add_argument("--out", default="", help="输出目录，默认 outputs/_ff/<时间戳>_<图名>")
    ap.add_argument("--weights", default=str(ROOT / "models" / "triposr"), help="config.yaml + model.ckpt 所在目录")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resolution", type=int, default=192, help="marching cubes 分辨率（256 更细但更吃显存）")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--threshold", type=float, default=25.0)
    ap.add_argument("--points", type=int, default=200000, help="采样成多少颗高斯")
    ap.add_argument("--fg-ratio", type=float, default=0.85)
    ap.add_argument("--no-remove-bg", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    image_path = Path(args.image)
    if not image_path.is_absolute():
        image_path = (ROOT / image_path).resolve()
    if not image_path.exists():
        raise SystemExit(f"[ff-init] 找不到输入图：{image_path}")

    out = Path(args.out) if args.out else ROOT / "outputs" / "_ff" / f"{time.strftime('%Y%m%d-%H%M%S')}_{image_path.stem}"
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # 把输入图留在产物目录里，/ff 的历史列表拿它当缩略图（GUI 上传的本来就叫 input.png）
    thumb = out / ("input" + (image_path.suffix.lower() or ".png"))
    if thumb != image_path:
        try:
            import shutil
            shutil.copyfile(image_path, thumb)
        except Exception as exc:
            print(f"[ff-init] 输入图没复制进产物目录：{exc}")

    t0 = time.time()
    kind = install_mc_shim()
    ensure_rembg_stub()
    patch_hf_local_config()
    import torch
    from tsr.system import TSR
    import trimesh

    print(f"[ff-init] torch {torch.__version__} / cuda {torch.cuda.is_available()} / marching cubes: {kind}")

    weights = Path(args.weights)
    if not (weights / "model.ckpt").exists():
        raise SystemExit(f"[ff-init] 缺权重：{weights / 'model.ckpt'}（.tmp/dlweights.py 会下到 models/triposr）")

    # 图像编码器改指仓库内的 dino 权重（config.yaml 里原本写的是 HF repo id，联网会被墙）
    config_name = "config.yaml"
    dino = ROOT / "models" / "dino-vitb16"
    if (dino / "config.json").exists():
        import re

        text = (weights / "config.yaml").read_text(encoding="utf-8")
        text = re.sub(
            r'pretrained_model_name_or_path:\s*"[^"]*"',
            'pretrained_model_name_or_path: "%s"' % dino.as_posix(),
            text,
            count=1,
        )
        (weights / "config.local.yaml").write_text(text, encoding="utf-8")
        config_name = "config.local.yaml"
        print(f"[ff-init] 图像编码器用本地权重 {dino}")

    model = TSR.from_pretrained(str(weights), config_name=config_name, weight_name="model.ckpt")
    model.renderer.set_chunk_size(int(args.chunk))
    model.to(args.device)
    model.eval()
    print(f"[ff-init] 模型加载完成 {time.time() - t0:.1f}s")

    image = load_image(image_path, remove_bg=not args.no_remove_bg, fg_ratio=float(args.fg_ratio))
    t1 = time.time()
    with torch.no_grad():
        scene_codes = model([image], device=args.device)
    print(f"[ff-init] 前向完成 {time.time() - t1:.1f}s scene_codes {tuple(scene_codes.shape)}")

    t2 = time.time()
    meshes = model.extract_mesh(scene_codes, True, resolution=int(args.resolution), threshold=float(args.threshold))
    mesh = meshes[0]
    # TripoSR 的规范空间里物体"上"是 +X（实测椅子包围盒 X 最长），而查看器把 +Y 当上：
    # 绕 Z 转 90°（+X→+Y，det=+1），旋转后再采样，法线方向一并跟上
    rot = np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    mesh.apply_transform(rot)
    print(f"[ff-init] 网格 {len(mesh.vertices)} 顶点 / {len(mesh.faces)} 面 {time.time() - t2:.1f}s")

    mesh_p = out / "mesh.ply"
    mesh.export(str(mesh_p))

    t3 = time.time()
    splats = mesh_to_splats(mesh, int(args.points))
    info = {k: (float(v) if isinstance(v, (int, float, np.floating)) else None) for k, v in splats.items() if k in ("area", "spacing")}
    print(f"[ff-init] 采样 {splats['count']} 颗高斯，面积 {info['area']:.4f}，间距 {info['spacing']:.5f} {time.time() - t3:.1f}s")

    bbox_center = np.asarray(mesh.bounds, dtype=np.float64).mean(axis=0)
    bbox_radius = float(np.linalg.norm(np.asarray(mesh.bounds, dtype=np.float64)[1] - np.asarray(mesh.bounds, dtype=np.float64)[0]) * 0.5)
    from brush_splat import pack_splats  # 复用 32 字节/点、fmt 3 的写盘逻辑

    frame = {
        "center": [float(v) for v in bbox_center],
        "radius": bbox_radius * 2.4,  # pack_splats 内部再 ×1.25 → 镜头落在 3 倍包围球处，整件物体能进画面
        "up": [0.0, 1.0, 0.0],  # TripoSR 输出 y 轴向上
        "n": 0,
    }
    meta = pack_splats(splats, out / "splat", max_points=int(args.points), seed=int(args.seed), source=image_path.name, frame=frame)

    # 给后续 3DGS 精修留一份带色点云（可以直接替换 nerfstudio 数据集的 sparse_pc.ply）
    cloud = trimesh.PointCloud(splats["xyz"], colors=(splats["rgb"] * 255).astype(np.uint8))
    cloud.export(str(out / "sparse_pc.ply"))

    summary = {
        "image": image_path.name,
        "out": str(out),
        "mesh": str(mesh_p),
        "verts": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "splats": int(splats["count"]),
        "splat_bin": str(out / "splat" / "splat.bin"),
        "meta": meta,
        "device": args.device,
        "resolution": int(args.resolution),
        "mc": kind,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "ff.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ff-init] 完成 → {out}（{summary['seconds']}s，splat.bin {meta['bytes']} 字节）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
