"""把 nerfstudio 的 splatfacto / splatfacto-w 检查点导成网页查看器格式。

跟 Brush 的 export_bin 输出完全一样（32 字节/点 + meta.json，fmt 3），前端
scripts/gui/splat-view.js 一份代码看两种后端；区别只在「高斯参数从哪来」：

    Brush      从 export_*.ply 的 f_dc / f_rest / scale / rot / opacity 读
    splatfacto 从 model.gauss_params 直接读，再做一次 dataparser 逆变换回世界坐标

nerfstudio 训练时把相机和高斯都搬到「归一化空间」（dataparser_transforms.json 里的
transform / scale），检查点里的 means 在这个空间里。要跟点云/预览图对齐，必须按
base_dataparser.transform_poses_to_original_space 的公式搬回来：

    world = (mean / scale - t) @ R        # 行向量写法，R = transform[:3,:3]
    scale_world = exp(scale_log) / scale
    quat_world  = quat(R^T) ⊗ quat        # 朝向随坐标系一起转，漏了高斯会歪

用法：
    .venv\Scripts\python.exe scripts/nsplat.py ^
        --load-config outputs/ns/<exp>/splatfacto/<ts>/config.yml ^
        --out outputs/_runs/<run>/preview --step 30000

    会写 <out>/splat/step_030000/{splat.bin,meta.json}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from brush_splat import (  # noqa: E402
    camera_frame, camera_up, crop_tail, frame_from_cameras, pack_splats,
)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(N,4) wxyz -> (N,3,3)。首列/次列/末列分别是 R 的三列。"""
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3), np.float64)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    """(3,3) 旋转矩阵 -> 单个 wxyz 四元数（Shepperd 分支，数值稳）。"""
    t = float(np.trace(R))
    if t > 0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-9)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton 积，a 支持广播到 b 的形状。"""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def find_dataparser_transform(start: str | Path) -> Path:
    """往上找 dataparser_transforms.json。

    nerfstudio 把它写在**实验目录**（config.yml 旁边），检查点却在
    nerfstudio_models/ 子目录里。旧代码只查 ckpt.parent，于是永远找不到、静默退回
    单位阵——高斯还留在归一化空间（尺度缩了 4.7 倍），相机却在原坐标，画面就成了
    「一层灰雾」。这里从检查点目录往上最多找 4 层。
    """
    d = Path(start)
    if d.is_file():
        d = d.parent
    for cand in [d, *list(d.parents)[:4]]:
        f = cand / "dataparser_transforms.json"
        if f.is_file():
            return f
    return d / "dataparser_transforms.json"


def read_dataparser_transform(path: str | Path) -> tuple[np.ndarray, float]:
    p = Path(path)
    if not p.is_file():
        # 没有这个文件说明 dataparser 没做变换，世界坐标就是模型坐标
        return np.eye(4), 1.0
    j = json.loads(p.read_text(encoding="utf-8"))
    return np.asarray(j.get("transform", np.eye(4)[:3, :].tolist()), np.float64), float(j.get("scale", 1.0))


def model_splats(model, tr: np.ndarray, nscale: float) -> dict:
    """splatfacto 的高斯参数 -> 世界坐标下的 splats 字典（与 brush_splat.read_ply 同键）。"""
    import torch

    g = model.gauss_params
    means = g["means"].detach().float().cpu().numpy().astype(np.float64)
    scales = np.exp(g["scales"].detach().float().cpu().numpy().astype(np.float64))
    quats = g["quats"].detach().float().cpu().numpy().astype(np.float64)
    opacity = torch.sigmoid(model.opacities.detach().float()).reshape(-1).cpu().numpy().astype(np.float64)
    colors = model.colors.detach().float().cpu().numpy().astype(np.float64)
    colors = np.clip(colors, 0.0, 1.0)

    # 归一化空间 -> 世界坐标，照 nerfstudio 的
    # transform_poses_to_original_space()：先把平移除以 scale，再乘 inv(M)，即
    #     x_world = (x_norm / scale - t) @ R      scale_world = scale_norm / scale
    # 真正的坑不在这里，而是 dataparser_transforms.json 找不到时静默退回单位阵，
    # 高斯留在归一化空间（小了 4.7 倍）、相机却在原坐标 —— 画面就是一团灰绿雾。
    R = tr[:3, :3]
    xyz = (means / nscale - tr[:3, 3]) @ R
    scale = scales / nscale
    q_rt = _mat_to_quat(R.T)
    quat = _quat_mul(q_rt, quats)
    quat = quat / np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-9)
    # 查看器里 scale 是「各向异性半径」，Brush 的 PLY 是 3 个 scale，这里同样给 3 个
    return {
        "xyz": xyz,
        "scale": scale,
        "quat": quat,
        "rgb": colors,
        "opacity": opacity,
        "radius": scale.mean(axis=1),
        "count": int(xyz.shape[0]),
    }


def export_step(model, out_dir: str | Path, step: int, data_dir=None,
                tfr_path=None, max_points: int = 250000, source: str = "",
                frame: dict | None = None, views=None) -> dict:
    """把一个检查点的高斯写成 <out_dir>/splat/step_XXXXXX/{splat.bin,meta.json}。

    高斯参数**原样导出**（不搬回数据集坐标），取景框用跟它同一空间的训练相机算，
    见 frame_from_cameras() 的注释。
    """
    splats = model_splats(model, np.eye(4), 1.0)
    splats = crop_tail(splats, data_dir, cam=frame, cam_crop=False)
    d = Path(out_dir) / "splat" / ("step_%06d" % int(step))
    meta = pack_splats(splats, d, max_points, 0, data_dir,
                       source or "checkpoint %d" % int(step), frame=frame)
    meta["step"] = int(step)
    meta["space"] = "model" if frame else "world"
    # 真实训练相机的 c2w（OpenGL 约定，行主序 16 个数）：查看器拿它当初始机位。
    # 少图（3~6 张）时高斯会为了补洞长出很长的薄片，从「随便挑一个方位」进去会满屏拖影，
    # 从相机自己的位置看则干净得多。
    if views is not None and len(views):
        vs = []
        for m in list(views)[:8]:
            a = np.asarray(m, dtype=np.float64).reshape(-1)[:16]
            vs.append([round(float(v), 5) for v in a])
        meta["views"] = vs
    # pack_splats 已经把 meta.json 落盘了，这两个键是之后才加的，得再写一次
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="splatfacto 检查点 -> 网页高斯查看器")
    ap.add_argument("--load-config", required=True, help="config.yml")
    ap.add_argument("--out", required=True, help="输出目录（一般是 <run>/preview）")
    ap.add_argument("--data", default="", help="数据集目录（有 transforms.json 时拿来定相机环和 up）")
    ap.add_argument("--max-points", type=int, default=250000)
    ap.add_argument("--step", type=int, default=0, help="0 = 用检查点自己的步数")
    args = ap.parse_args()

    import torch
    from nerfstudio.utils.eval_utils import eval_setup

    cfg_path = Path(args.load_config).resolve()
    config, pipeline, ckpt, step = eval_setup(cfg_path, test_mode="test")
    pipeline.eval()
    step = int(args.step or step or 0)
    data = args.data or getattr(config.pipeline.datamanager, "data", "")
    tfr = find_dataparser_transform(Path(ckpt).parent)
    frame = None
    try:
        cams = pipeline.datamanager.train_dataset.cameras
        c2w = cams.camera_to_worlds.cpu().numpy().astype(np.float64)
        frame = frame_from_cameras(c2w[:, :3, 3], c2w[:, :3, 1])
    except Exception as exc:  # 没有相机就退回 transforms.json 的取景框
        print("[nsplat] 拿不到训练相机（%s），取景框退回 %s" % (exc, data), flush=True)
    meta = export_step(pipeline.model, args.out, step, data, tfr, args.max_points,
                       "checkpoint %06d" % step, frame=frame)
    print(json.dumps({"out": str(Path(args.out) / "splat" / ("step_%06d" % step)),
                      "space": meta.get("space"), "cameras": meta.get("cameras"),
                      "count": meta["count"], "bytes": meta["bytes"],
                      "center": meta["center"], "radius": meta["radius"],
                      "ring": meta.get("ring")}, ensure_ascii=False))
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
