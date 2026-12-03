"""环绕视频渲染（支持 splatfacto 与 nerfacto）。

为什么不用 ns-render spiral / get_spiral_path：
1. ns-render spiral 断言 datamanager 必须是 Vanilla/Parallel/RandomCameras，splatfacto 用
   FullImageDatamanager 直接 AssertionError（nerfstudio/scripts/render.py:673）。
2. nerfstudio 的 get_spiral_path(radius=...) 有两个坑：半径是**相机局部坐标系**下的绝对量（默认
   0.1~0.35 对归一化后的场景太小，相机会钻进模型里）；而且它把 camera_to_worlds 的第 3 列
   （相机 +z，实际是朝后）当作 up 轴，轨迹平面未必水平。

本脚本用「环绕轨迹」：
  1) 目标点 = 所有训练相机朝向射线的最小二乘交点（相机到底在看哪儿）；
  2) 轨迹平面 = 相机中心点云的拟合平面（对环形采集天然成立，不依赖 up 约定）；
  3) 半径/高度 = 相机中心在平面内的平均半径、平均高度（跟随原始采集）；
  4) 逐帧 look-at 目标点。
这样渲染出来的镜头始终落在训练视角包围的范围内。

用法：
    .venv\Scripts\python.exe scripts\ns-video.py ^
        --load-config outputs\ns\<exp>\splatfacto\<stamp>\config.yml ^
        --output-path renders\demo.mp4 --num-frames 240 --turns 1
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare_env() -> None:
    """复用 ns-run.py 的环境准备（CUDA/缓存/编码）。"""
    spec = importlib.util.spec_from_file_location("ns_run", ROOT / "scripts" / "ns-run.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.prepare_env()


def first_camera(datamanager):
    """splatfacto 走 eval_dataset，nerfacto 走 eval_dataloader。"""
    dataset = getattr(datamanager, "eval_dataset", None)
    cameras = getattr(dataset, "cameras", None)
    if cameras is not None and len(cameras) > 0:
        return cameras[0:1].to(datamanager.device)
    camera, _ = datamanager.eval_dataloader.get_camera(image_idx=0)
    return camera


def all_cameras(datamanager):
    """训练相机（用来估计场景中心与环绕半径），取不到则退到 eval。"""
    for name in ("train_dataset", "eval_dataset"):
        dataset = getattr(datamanager, name, None)
        cameras = getattr(dataset, "cameras", None)
        if cameras is not None and len(cameras) > 0:
            return cameras.to(datamanager.device)
    camera, _ = datamanager.eval_dataloader.get_camera(image_idx=0)
    return camera


def estimate_target(cameras, torch):
    """所有相机朝向射线的最小二乘交点 = 相机大致在看哪儿。"""
    c2w = cameras.camera_to_worlds[..., :3, :4].float()
    pos = c2w[..., 3]
    fwd = -c2w[..., 2]
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    eye = torch.eye(3, device=pos.device, dtype=pos.dtype)
    a = torch.zeros(3, 3, device=pos.device, dtype=pos.dtype)
    b = torch.zeros(3, device=pos.device, dtype=pos.dtype)
    for p, d in zip(pos, fwd):
        proj = eye - torch.outer(d, d)
        a += proj
        b += proj @ p
    return torch.linalg.solve(a + 1e-4 * eye, b)


def look_at_pose(pos, target, up, torch):
    """OpenGL 相机：z 轴指向后方，x = up × z，y = z × x。"""
    z = pos - target
    z = z / z.norm().clamp_min(1e-8)
    x = torch.cross(up, z, dim=0)
    if float(x.norm()) < 1e-6:  # 视线与法线平行时换参考轴
        helper = torch.tensor([0.0, 1.0, 0.0], device=pos.device, dtype=pos.dtype)
        if float(torch.cross(helper, z, dim=0).norm()) < 1e-6:
            helper = torch.tensor([1.0, 0.0, 0.0], device=pos.device, dtype=pos.dtype)
        x = torch.cross(helper, z, dim=0)
    x = x / x.norm().clamp_min(1e-8)
    y = torch.cross(z, x, dim=0)
    m = torch.zeros(3, 4, device=pos.device, dtype=pos.dtype)
    m[:, 0], m[:, 1], m[:, 2], m[:, 3] = x, y, z, pos
    return m


def make_orbit(start, cameras, steps, turns, radius, height, torch):
    """绕场景中心一圈：轨迹平面取相机中心点云的拟合平面。"""
    from nerfstudio.cameras.cameras import Cameras

    c2w = cameras.camera_to_worlds[..., :3, :4].float()
    pos = c2w[..., 3]
    centroid = pos.mean(dim=0)
    target = estimate_target(cameras, torch)

    # 相机中心点云的最小方差方向 = 轨道平面法线
    centred = pos - centroid
    cov = centred.T @ centred / max(len(centred) - 1, 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    normal = eigvecs[:, 0]
    # 方向符号：与相机自身 up（第 2 列）一致
    cam_up = c2w[..., 1].mean(dim=0)
    if float(normal @ cam_up) < 0:
        normal = -normal
    normal = normal / normal.norm().clamp_min(1e-8)
    # 拟合平面法线只有在接近竖直时才是可靠的上方向；实拍手持数据会歪十几度，
    # 拿它当 up，整段视频的地平线就是斜的（360_flowers 实测 17.35°）。
    normal, tilt = choose_up(normal, torch)

    rel = pos - target
    along = rel @ normal
    rel_in_plane = rel - along[:, None] * normal
    dists = rel_in_plane.norm(dim=-1)

    auto_radius = float(dists.mean())
    auto_height = float(along.mean())
    r = auto_radius if (radius is None or radius <= 0) else float(radius)
    h = auto_height if (height is None) else float(height)

    # 平面内基向量：从第一台相机指向中心的方向开始
    e1 = rel_in_plane[0] - (rel_in_plane[0] @ normal) * normal
    e1 = e1 / e1.norm().clamp_min(1e-8)
    e2 = torch.cross(normal, e1, dim=0)
    centre = target + normal * h

    print(
        "[轨迹] 目标点 = (%.3f, %.3f, %.3f)，轨道 up = (%.3f, %.3f, %.3f)（与相机平面法线差 %.1f°）"
        % (*[float(v) for v in target], *[float(v) for v in normal], tilt),
        flush=True,
    )
    print(
        "[轨迹] 训练相机 %d 台：平均半径 %.3f，平均高度 %.3f（自动估计）"
        % (len(pos), auto_radius, auto_height),
        flush=True,
    )
    print("[轨迹] 本次半径 %.3f、高度 %.3f、圈数 %.2f、帧数 %d" % (r, h, turns, steps), flush=True)

    poses = []
    for i in range(steps):
        theta = 2.0 * math.pi * turns * i / steps
        p = centre + r * (math.cos(theta) * e1 + math.sin(theta) * e2)
        poses.append(look_at_pose(p, target, normal, torch))
    new_c2ws = torch.stack(poses, dim=0)

    # 覆盖检查：轨迹从「没有训练视角的扇区」中间穿过时，3DGS 会渲出大片噪声（见 README 第 13 条）
    dirs_train = rel_in_plane / dists[:, None].clamp_min(1e-8)
    dirs_path = (new_c2ws[:, :3, 3] - (target + normal * h))
    dirs_path = dirs_path / dirs_path.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cosang = (dirs_path @ dirs_train.T).clamp(-1.0, 1.0)
    nearest = torch.rad2deg(torch.acos(cosang.max(dim=1).values))
    med = float(nearest.median())
    worst = float(nearest.max())
    limit = max(1.8 * med, 8.0)
    if worst > limit:
        n_bad = int((nearest > limit).sum())
        print(
            "[警告] 有 %d/%d 帧离最近的训练相机超过 %.1f°（中位数 %.1f°、最差 %.1f°）："
            "这些方向没有被训练视角覆盖，渲染结果会是噪声/拖影。"
            % (n_bad, steps, limit, med, worst),
            flush=True,
        )
        print(
            "[警告] 常见原因是 dataparser 把一部分图留作 eval（本机默认 eval_mode=fraction, 0.9 → 30 帧里挖掉 3 帧）。"
            "重训时把 dataparser 子命令放在最后并加 --eval-mode all（如 ns-train splatfacto --data ... nerfstudio-data --eval-mode all），"
            "让所有图都参与训练；或把 --turns 缩到只走覆盖完整的弧段。",
            flush=True,
        )
    else:
        print("[轨迹] 覆盖检查通过：最差 %.1f°、中位 %.1f°" % (worst, med), flush=True)

    return Cameras(
        camera_to_worlds=new_c2ws,
        fx=start.fx[0].expand(steps).float(),
        fy=start.fy[0].expand(steps).float(),
        cx=start.cx[0].expand(steps).float(),
        cy=start.cy[0].expand(steps).float(),
        width=start.width[0].expand(steps).long(),
        height=start.height[0].expand(steps).long(),
    )



def choose_up(normal, torch):
    """轨道平面的 up：地面环绕时「相机高度随手起伏」不该让画面跟着倾斜。

    173 张手持照片拟合出的平面法线可能离世界 Z 差十几度（360_flowers 实测 17.35°），
    直接拿它当 up，整段视频地平线就是歪的。所以法线接近世界 Z 时一律用世界 Z；
    只有真的竖着拍（例如桌面转台）才用拟合法线。
    """
    z = torch.tensor([0.0, 0.0, 1.0], device=normal.device, dtype=normal.dtype)
    tilt = math.degrees(math.acos(min(1.0, abs(float(normal @ z)))))
    if tilt <= 25.0:
        return z, tilt
    return normal, tilt


def smooth_ring(values, kernel=5):
    """环形滑动平均：抹掉逐张照片的半径/高度抖动，免得镜头一路轻微点头。"""
    import numpy as np

    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < kernel or kernel < 3:
        return v
    pad = kernel // 2
    ext = np.concatenate([v[-pad:], v, v[:pad]])
    w = np.ones(kernel) / kernel
    return np.convolve(ext, w, mode="valid")


def plane_basis(cameras, target, torch):
    """由相机中心点云拟合轨道平面，返回 (normal, e1, e2, along, rel_in_plane)。

    为什么需要它：make_path 原来按 transforms.json 里的文件顺序插值，而实拍数据集
    （如 360_flowers 的 _DSC9040...）的相机顺序就是拍摄顺序，中途会回头、跳机位，
    Catmull-Rom 就会在相邻两个机位之间直线穿场景 —— 渲出来就是「视角乱晃」。
    先按绕目标的方位角排序，再插值，轨迹才是绕着场景转的。
    """
    c2w = cameras.camera_to_worlds[..., :3, :4].float()
    pos = c2w[..., 3]
    centroid = pos.mean(dim=0)
    centred = pos - centroid
    cov = centred.T @ centred / max(len(centred) - 1, 1)
    _vals, vecs = torch.linalg.eigh(cov)
    normal = vecs[:, 0]
    cam_up = c2w[..., 1].mean(dim=0)
    if float(normal @ cam_up) < 0:
        normal = -normal
    normal = normal / normal.norm().clamp_min(1e-8)

    rel = pos - target
    along = rel @ normal
    rel_in_plane = rel - along[:, None] * normal
    ref = rel_in_plane[0]
    if float(ref.norm()) < 1e-6:
        ref = torch.tensor([1.0, 0.0, 0.0], device=pos.device, dtype=pos.dtype)
    e1 = ref - (ref @ normal) * normal
    e1 = e1 / e1.norm().clamp_min(1e-8)
    e2 = torch.cross(normal, e1, dim=0)
    return normal, e1, e2, along, rel_in_plane


def make_path(start, cameras, steps, turns, torch):
    """绕场景一圈的轨迹：按方位角重采样成「匀速 + 水平」的环。

    三个条件缺一不可（每一个都单独踩过）：
    1) 顺序：实拍数据集的 transforms.json 是拍摄顺序，中途会回跳，先按绕目标的方位角排序；
    2) 水平：手持拍摄时每台相机的 up 都在抖（360_flowers 173 帧实测 up 与 Z 夹角
       2°~38°、均值 20°，因为镜头在俯拍花朵），逐帧沿用相机 up 并插值就会让地平线
       一边走一边翻，所以轨迹的 up 固定成世界 Z —— 相机再俯，画面里的地平线也不转；
    3) 匀速：训练相机沿方位角并不均匀（360_flowers 平均 2.1°、最大间隔 15.5°），
       按相机序号插值会让镜头忽快忽慢，改成按方位角均匀采样，半径/高度插值上来。
    """
    import numpy as np
    from nerfstudio.cameras.cameras import Cameras

    target = estimate_target(cameras, torch)
    plane_normal, _e1, _e2, _along, _rel = plane_basis(cameras, target, torch)
    up, tilt = choose_up(plane_normal, torch)

    c2w = cameras.camera_to_worlds[..., :3, :4].float()
    pos = c2w[..., 3]
    n = len(pos)
    if n < 2:
        raise SystemExit("[错误] 训练相机少于 2 台，无法插值轨迹")

    rel = pos - target
    vert = rel @ up
    horiz = rel - vert[:, None] * up
    radius = horiz.norm(dim=-1)
    ref = horiz[0]
    if float(ref.norm()) < 1e-6:
        ref = torch.tensor([1.0, 0.0, 0.0], device=pos.device, dtype=pos.dtype)
    e1 = ref / ref.norm().clamp_min(1e-8)
    e2 = torch.cross(up, e1, dim=0)
    ang = torch.atan2(horiz @ e2, horiz @ e1)
    order = torch.argsort(ang)

    deg = torch.rad2deg(ang[order])
    gaps = (deg[1:] - deg[:-1]) % 360.0
    gap = float(gaps.max()) if len(gaps) else 0.0

    # 覆盖角度必须看「展开后」的方位角跨度：atan2 回到 -180..180，
    # 直接拿首尾相减会得到 359.6° 这种「看起来绕满」的假象（也踩过）。
    th = np.unwrap(ang[order].cpu().numpy().astype(np.float64))
    rr = radius[order].cpu().numpy().astype(np.float64)
    hh = vert[order].cpu().numpy().astype(np.float64)
    th = th - th[0]
    if th[-1] < 0.5 * math.pi:          # 围绕方向与 e1×e2 相反
        th = th + 2.0 * math.pi
    span = math.degrees(float(th[-1]))
    full_loop = n > 8 and span >= 315.0
    print("[轨迹] 按方位角排序 %d 台相机：覆盖 %.1f°，相邻最大间隔 %.1f°"
          % (n, span, gap), flush=True)
    print("[轨迹] up = %s（相机平面法线与世界 Z 相差 %.1f°）"
          % ("世界 Z (0,0,1)" if float(up[2]) > 0.999 else "轨道平面法线", tilt), flush=True)
    if gap > 45.0:
        print("[警告] 相邻相机最大间隔 %.1f°：轨迹会跨过这段没有视角的区域，渲出来可能是噪声。"
              "可改用 --mode orbit（只绕有覆盖的弧段）或补拍。" % gap, flush=True)

    if full_loop:
        th_ext = np.concatenate([th, [th[0] + 2.0 * math.pi]])
        rr_s = smooth_ring(np.concatenate([rr, rr[:1]])[:-1])
        hh_s = smooth_ring(np.concatenate([hh, hh[:1]])[:-1])
        rr_ext = np.concatenate([rr_s, rr_s[:1]])
        hh_ext = np.concatenate([hh_s, hh_s[:1]])
        total = 2.0 * math.pi * max(turns, 1e-6)
    else:
        th_ext, rr_ext, hh_ext = th, rr, hh
        total = float(th[-1])
        print("[警告] 相机只覆盖 %.1f°：这一圈绕不满，视频会在这段弧上来回扫。"
              % math.degrees(th[-1]), flush=True)

    u = np.linspace(0.0, total, steps)
    thetas = th[0] + u
    radii = np.interp(thetas, th_ext, rr_ext)
    heights = np.interp(thetas, th_ext, hh_ext)
    print("[轨迹] 匀速绕行 %d 帧：每帧 %.2f°、半径 %.2f~%.2f m、高度起伏 %.2f m"
          % (steps, math.degrees(total) / max(steps - 1, 1),
             float(radii.min()), float(radii.max()), float(heights.max() - heights.min())), flush=True)

    poses = []
    for i in range(steps):
        a = float(thetas[i])
        p = target + up * float(heights[i]) + float(radii[i]) * (
            math.cos(a) * e1 + math.sin(a) * e2)
        poses.append(look_at_pose(p, target, up, torch))
    new_c2ws = torch.stack(poses, dim=0)

    nearest = torch.cdist(new_c2ws[:, :3, 3], pos).min(dim=1).values
    print("[轨迹] 到最近训练相机的位置偏差：中位 %.3f、最差 %.3f"
          % (float(nearest.median()), float(nearest.max())), flush=True)
    print("[轨迹] 目标点 = (%.3f, %.3f, %.3f)" % (*[float(v) for v in target],), flush=True)

    return Cameras(
        camera_to_worlds=new_c2ws,
        fx=start.fx[0].expand(steps).float(),
        fy=start.fy[0].expand(steps).float(),
        cx=start.cx[0].expand(steps).float(),
        cy=start.cy[0].expand(steps).float(),
        width=start.width[0].expand(steps).long(),
        height=start.height[0].expand(steps).long(),
    )

def find_ffmpeg() -> str:
    for name in ("ffmpeg", "ffmpeg.exe"):
        found = shutil.which(name)
        if found:
            return found
    for cand in (
        Path(r"D:\Program File\ffmpeg-9.0.2-essentials_build\bin\ffmpeg.exe"),
        Path(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"),
    ):
        if cand.exists():
            return str(cand)
    raise SystemExit("[错误] 找不到 ffmpeg")


def main() -> int:
    parser = argparse.ArgumentParser(description="渲染环绕视频（支持 splatfacto）")
    parser.add_argument("--load-config", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--num-frames", type=int, default=240, help="总帧数，30fps 下 240 帧 = 8 秒")
    parser.add_argument("--turns", type=float, default=1.0, help="绕圈圈数")
    parser.add_argument("--radius", type=float, default=0.0, help="环绕半径；<=0 表示按训练相机自动估计")
    parser.add_argument("--height", type=float, default=None, help="环绕高度（沿轨道法线）；默认自动")
    parser.add_argument("--mode", choices=["path", "orbit", "spiral"], default="path",
                        help="path=沿训练相机序列插值（默认，扫掠式采集用这个）；orbit=绕场景中心一圈；spiral=nerfstudio 原版")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=10.0,
                        help="视频时长（秒）；>0 时用 seconds*fps 覆盖 --num-frames。"
                             "一圈的角度固定，时长决定镜头速度：想慢就加时长，不要硬加帧数")
    parser.add_argument("--keep-frames", action="store_true")
    args = parser.parse_args()

    prepare_env()

    if args.seconds and args.seconds > 0:
        args.num_frames = max(2, int(round(args.seconds * args.fps)))
        print("[轨迹] 时长 %.1f s × %d fps → %d 帧" % (args.seconds, args.fps, args.num_frames), flush=True)

    import numpy as np
    import torch
    from PIL import Image
    from nerfstudio.utils.eval_utils import eval_setup

    config_path = Path(args.load_config).resolve()
    out_path = Path(args.output_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = out_path.with_suffix("")
    frames_dir = frames_dir.parent / (frames_dir.name + "_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] 加载 checkpoint：" + str(config_path), flush=True)
    _config, pipeline, _ckpt, _step = eval_setup(config_path, test_mode="test")

    start = first_camera(pipeline.datamanager)
    if args.mode == "path":
        cameras = all_cameras(pipeline.datamanager)
        path = make_path(start, cameras, args.num_frames, args.turns, torch)
    elif args.mode == "spiral":
        from nerfstudio.cameras.camera_paths import get_spiral_path

        radius = args.radius if args.radius > 0 else 0.35
        print("[轨迹] nerfstudio get_spiral_path, radius=%.3f（相机局部坐标下的绝对量）" % radius, flush=True)
        path = get_spiral_path(start, steps=args.num_frames, radius=radius)
    else:
        cameras = all_cameras(pipeline.datamanager)
        path = make_orbit(start, cameras, args.num_frames, args.turns, args.radius, args.height, torch)

    print("[2/3] 渲染 %d 帧（%dx%d）" % (len(path), path.width[0].item(), path.height[0].item()), flush=True)

    with torch.no_grad():
        for i in range(len(path)):
            camera = path[i:i + 1]
            rgb = pipeline.model.get_outputs_for_camera(camera)["rgb"]
            arr = (rgb.clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            Image.fromarray(arr).save(frames_dir / ("frame_%05d.png" % i))
            if (i + 1) % 20 == 0 or i + 1 == len(path):
                sys.stdout.write("\r  已渲染 %d/%d" % (i + 1, len(path)))
                sys.stdout.flush()
    print("", flush=True)

    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps),
        "-i", str(frames_dir / "frame_%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(out_path),
    ]
    print("[3/3] 编码 mp4：" + str(out_path), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        print(proc.stdout[-2000:])
        print(proc.stderr[-2000:])
        raise SystemExit("[错误] ffmpeg 编码失败")
    if not args.keep_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)
    print("[完成] %s (%.1f MB)" % (out_path, out_path.stat().st_size / 1048576), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
