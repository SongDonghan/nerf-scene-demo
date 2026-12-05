"""轮廓 IoU 验收：把量测版网格摆成照片里的站姿，逐视角投影，与 rembg 的 mask 比 IoU。

为什么需要这一层：S3 只用了「骨段长度」做残差，长度对了不代表轮廓对——围度、肩峰形状、
外套厚度都没进目标函数。这里用 M2 的判据（多视角轮廓 IoU ≥0.85）给一个真实数字。

做法（全 numpy，不依赖 smpl 一类库）：
  1. 从 joints3d.json 取 17 个关节（米制、COLMAP 世界系），构出「髋轴 / 脊柱轴 / 左右髋中点」这个躯干坐标系
  2. 网格静止姿态用同样的三根轴建坐标系，Kabsch 解出全局 R、t
  3. 四肢按「静止骨向 → 目标骨向」逐根求旋转，沿父骨链累乘；其余骨跟随父骨（不做 twisting）
  4. 线性混合蒙皮（ANK 的 9 个影响/顶点）得到姿态化顶点，按相机投影、三角面填充出剪影
  5. 与 data/ns/person2/masks 的 mask 算 IoU，顺带报关键点重投影误差

已知偏差（结论要按这个读）：
  - 网格是裸模，mask 是人穿羽绒服 + 长裤，外套把轮廓撑粗了一圈 → IoU 天花板不在 0.9
  - 手指、头发、鞋不在蒙皮目标里，边缘几像素的差异算作噪声
  - 站姿的躯干前倾由脊柱轴带出来，但脊柱不做逐段弯曲，弯腰的帧会偏

用法
  .venv/Scripts/python.exe scripts/person-iou.py --data data/ns/person2 --rig data/anny/rig-fit.npz --limit 12
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_rig(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    return {
        "labels": [str(x) for x in d["labels"].tolist()],
        "parents": d["parents"].astype(np.int64),
        "heads": d["heads"].astype(np.float64),
        "tails": d["tails"].astype(np.float64),
        "verts": d["vertices"].astype(np.float64),
        "faces": d["faces"].astype(np.int32),
        "bone_idx": d["bone_indices"].astype(np.int64),
        "bone_w": d["bone_weights"].astype(np.float64),
    }


def _load_posefit():
    """按路径加载 scripts/person-posefit.py（文件名带连字符，不能直接 import）。"""
    import importlib.util
    p = Path(__file__).with_name("person-posefit.py")
    spec = importlib.util.spec_from_file_location("person_posefit", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def shell_offsets(rig: dict, thickness: dict) -> np.ndarray:
    """沿顶点法线外扩出「衣服壳」的位移量（按主导骨分组给不同厚度）。"""
    if not any(v for v in thickness.values()):
        return np.zeros_like(rig["verts"])
    return _load_posefit().vertex_offsets(rig, thickness)


def load_cameras(path: Path) -> dict:
    meta = json.loads(path.read_text(encoding="utf-8"))
    K = np.array([[meta["fl_x"], 0.0, meta["cx"]],
                  [0.0, meta["fl_y"], meta["cy"]],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    cams = {Path(f["file_path"]).name: np.array(f["transform_matrix"], dtype=np.float64).reshape(4, 4)
            for f in meta["frames"]}
    return {"K": K, "cams": cams, "w": int(meta["w"]), "h": int(meta["h"])}


def proj_matrix(c2w: np.ndarray, K: np.ndarray) -> np.ndarray:
    """世界 → 像素。COLMAP 的 c2w 是 OpenGL 约定，像素是 OpenCV，必须翻 y 与 z。"""
    w2c = np.linalg.inv(c2w)
    return K @ np.diag([1.0, -1.0, -1.0]) @ w2c[:3, :]


def project(P: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ P.T
    depth = h[:, 2]
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    return h[:, :2] / safe[:, None], depth


def frame_from(origin: np.ndarray, up: np.ndarray, right: np.ndarray) -> np.ndarray:
    """三根轴正交化成 3x3，列 = (right, forward, up)。"""
    u = up / np.linalg.norm(up)
    r = right - u * float(u @ right)
    r /= np.linalg.norm(r)
    f = np.cross(u, r)
    return np.stack([r, f, u], axis=1)


def rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """把向量 a 转到 b 的最小旋转。"""
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        # 反向：绕任意垂直轴转 180°
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return cv2.Rodrigues(axis * np.pi)[0]
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def pose_mesh(rig: dict, joints: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """按目标关节姿态化网格，返回 (顶点, 骨世界旋转, 诊断)。"""
    heads, tails, labels, parents = rig["heads"], rig["tails"], rig["labels"], rig["parents"]
    idx = {n: i for i, n in enumerate(labels)}

    def j(name: str) -> np.ndarray:
        return np.asarray(joints[name], dtype=np.float64)

    mid_hip_t = (j("left_hip") + j("right_hip")) / 2.0
    mid_sho_t = (j("left_shoulder") + j("right_shoulder")) / 2.0
    hip_axis_t = j("left_hip") - j("right_hip")

    # 网格静止姿态：左右大腿根中点当原点，髋轴 / 脊柱轴同定义
    mid_hip_s = (heads[idx["upperleg01.L"]] + heads[idx["upperleg01.R"]]) / 2.0
    mid_sho_s = (heads[idx["upperarm01.L"]] + heads[idx["upperarm01.R"]]) / 2.0
    hip_axis_s = heads[idx["upperleg01.L"]] - heads[idx["upperleg01.R"]]

    Rs = frame_from(mid_hip_s, mid_sho_s - mid_hip_s, hip_axis_s)
    Rt = frame_from(mid_hip_t, mid_sho_t - mid_hip_t, hip_axis_t)
    Rg = Rt @ Rs.T
    tg = mid_hip_t - Rg @ mid_hip_s

    # 骨向映射：Anny 骨 -> (起点关节, 终点关节)
    seg = {
        "upperarm01.L": ("left_shoulder", "left_elbow"),
        "upperarm01.R": ("right_shoulder", "right_elbow"),
        "lowerarm01.L": ("left_elbow", "left_wrist"),
        "lowerarm01.R": ("right_elbow", "right_wrist"),
        "upperleg01.L": ("left_hip", "left_knee"),
        "upperleg01.R": ("right_hip", "right_knee"),
        "lowerleg01.L": ("left_knee", "left_ankle"),
        "lowerleg01.R": ("right_knee", "right_ankle"),
        "foot.L": ("left_ankle", "left_big_toe"),
        "foot.R": ("right_ankle", "right_big_toe"),
    }
    want = {}
    for bone, (a, b) in seg.items():
        if a in joints and b in joints and bone in idx:
            want[idx[bone]] = j(b) - j(a)

    # 先沿父链把每根骨的世界旋转累乘出来（骨索引保证父在子前），
    # 再走一遍把骨点摆到父骨变换后的位置。
    n = len(labels)
    Rw = np.zeros((n, 3, 3))
    for b in range(n):
        p = int(parents[b])
        Rp = Rg if p < 0 else Rw[p]
        Rb = Rp
        if b in want:
            d_rest = tails[b] - heads[b]
            d_cur = Rp @ d_rest
            Rb = rot_between(d_cur, want[b]) @ Rp
        Rw[b] = Rb
    ph = np.zeros((n, 3))
    for b in range(n):
        p = int(parents[b])
        Rp = Rg if p < 0 else Rw[p]
        if p < 0:
            ph[b] = Rg @ heads[b] + tg
        else:
            ph[b] = Rp @ (heads[b] - heads[p]) + ph[p]

    v = rig["verts"]
    vp = np.zeros_like(v)
    for k in range(rig["bone_idx"].shape[1]):
        bi = rig["bone_idx"][:, k]
        w = rig["bone_w"][:, k][:, None]
        rel = v - heads[bi]
        vp += w * (np.einsum("nij,nj->ni", Rw[bi], rel) + ph[bi])
    diag = {"Rg": Rg, "tg": tg, "posed_heads": ph, "idx": idx, "Rw": Rw}
    return vp, Rw, diag


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero((a > 0) & (b > 0)))
    union = int(np.count_nonzero((a > 0) | (b > 0)))
    return inter / union if union else 0.0


def bbox_of(img: np.ndarray):
    ys, xs = np.nonzero(img > 0)
    if len(xs) == 0:
        return None
    return xs.min(), xs.max(), ys.min(), ys.max()


def align_to_mask(vp: np.ndarray, anchor: np.ndarray, c2w: np.ndarray, K: np.ndarray,
                  mask_bbox, iters: int = 12) -> np.ndarray:
    """把网格整体缩放/平移，让它的投影包围盒贴住 mask 的包围盒（沿着相机三轴做）。

    为什么需要这一步：关节三角化只解决「骨架怎么摆」，解决不了「COLMAP 单位 vs 米制」
    和几个百分点的系统性误差（重投影 20–32 px 时网格会偏出半米）。这里只比「形状」，
    位置与整体尺度交给 mask 归一化，等价于先套一个相似变换再算交并。
    """
    cam_pos = c2w[:3, 3]
    right = c2w[:3, 0]
    up = c2w[:3, 1]
    fwd = -c2w[:3, 2]
    P = proj_matrix(c2w, K)
    vp = vp.copy()
    for _ in range(iters):
        uv, _ = project(P, vp)
        xs, ys = uv[:, 0], uv[:, 1]
        sil_h = ys.max() - ys.min()
        sil_w = xs.max() - xs.min()
        mh = mask_bbox[3] - mask_bbox[2]
        mw = mask_bbox[1] - mask_bbox[0]
        if sil_h < 1 or sil_w < 1:
            break
        # 只按高度归一：外罩把横向撑宽了一圈，按宽度归一会把网格压瘦
        k = mh / sil_h
        # 允许大范围的尺度修正：COLMAP 世界是任意单位（本例 1 单位 ≈0.26 m），
        # 网格是米制，两者本来就差 3–4 倍，第一次迭代会把它一步吃掉。
        k = float(np.clip(k, 0.25, 5.0))
        vp = anchor + (vp - anchor) * k
        uv, _ = project(P, vp)
        dx = (mask_bbox[0] + mask_bbox[1]) / 2.0 - (uv[:, 0].max() + uv[:, 0].min()) / 2.0
        dy = (mask_bbox[2] + mask_bbox[3]) / 2.0 - (uv[:, 1].max() + uv[:, 1].min()) / 2.0
        depth = float(np.linalg.norm(anchor - cam_pos))
        vp = vp + right * (dx * depth / K[0, 0]) + up * (-dy * depth / K[1, 1])
    return vp


def silhouette(P: np.ndarray, vp: np.ndarray, faces: np.ndarray, w: int, h: int) -> np.ndarray:
    uv, depth = project(P, vp)
    img = np.zeros((h, w), dtype=np.uint8)
    ok = depth > 1e-6
    if not ok.any():
        return img
    tri = faces[np.all(ok[faces], axis=1)]
    if len(tri) == 0:
        return img
    # 必须一个三角面一次 fillPoly：把 2.7 万个多边形一次塞进同一个调用时，
    # OpenCV 对重叠区域按奇偶规则处理，叠出来的剪影会丢掉近一半面积（实测 13.8 万 → 25.7 万像素，
    # IoU 白掉 0.14）。循环调用只多 0.07 s，换的是正确性。
    # shift=4 是 1/16 像素定点，避免相邻面在共享边各自取整留缝。
    for t in tri:
        cv2.fillPoly(img, [np.round(uv[t] * 16.0).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    img = cv2.dilate(img, np.ones((2, 2), np.uint8))
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ns/person2")
    ap.add_argument("--rig", default="data/anny/rig-fit.npz")
    ap.add_argument("--limit", type=int, default=12, help="抽几帧算（0 = 全部 120 帧）")
    ap.add_argument("--out", default="")
    ap.add_argument("--overlay", default="", help="把剪影外缘画到 mask 上存这个目录，肉眼核验用")
    ap.add_argument("--thickness", default="0,0,0,0",
                    help="衣服壳厚度 躯干,臂,腿,头（毫米），裸模就传 0,0,0,0")
    ap.add_argument("--thick-from", default="",
                    help="从 body-*.json 读厚度（可选 chosen 或 alt）")
    args = ap.parse_args()

    data = Path(args.data)
    rig = load_rig(Path(args.rig))
    cam = load_cameras(data / "transforms.json")
    jd = json.loads((data / "joints3d.json").read_text(encoding="utf-8"))
    # joints3d.json 里的关节已经乘过 scale 换成米；相机在 COLMAP 单位里，
    # 网格也只有放在 COLMAP 单位下才能和 P 对上，所以这里除回去。
    s = float(jd["scale"])
    joints = {k: np.asarray(v, dtype=np.float64) / s for k, v in jd["joints"].items()}

    need = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
            "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee",
            "left_ankle", "right_ankle"]
    if any(k not in joints for k in need):
        missing = [k for k in need if k not in joints]
        raise SystemExit("joints3d 缺关节：" + ", ".join(missing))

    vp, Rw, diag = pose_mesh(rig, joints)
    idx = diag["idx"]
    ph = diag["posed_heads"]

    thick = dict(zip(("torso", "arm", "leg", "head"),
                     [float(x) / 1000.0 for x in args.thickness.split(",")]))
    if args.thick_from:
        src = json.loads(Path(args.thick_from).read_text(encoding="utf-8"))
        pick = src.get("chosen") or {}
        thick = {k: float(v) for k, v in (pick.get("thickness_m") or {}).items()}
    off = shell_offsets(rig, thick)
    vp = vp + off

    files = sorted(cam["cams"])
    if args.limit and args.limit < len(files):
        step = len(files) / args.limit
        files = [files[int(i * step)] for i in range(args.limit)]

    ious, ious_raw = [], []
    anchor = (diag["posed_heads"][idx["upperleg01.L"]] + diag["posed_heads"][idx["upperleg01.R"]]) / 2.0
    for name in files:
        mpath = data / "masks" / Path(name).with_suffix(".png").name
        if not mpath.is_file():
            continue
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8) * 255
        P = proj_matrix(cam["cams"][name], cam["K"])
        mb = bbox_of(mask)
        if mb is None:
            continue
        sil_raw = silhouette(P, vp, rig["faces"], cam["w"], cam["h"])
        raw = _iou(sil_raw, mask)
        vpa = align_to_mask(vp, anchor, cam["cams"][name], cam["K"], mb)
        sil = silhouette(P, vpa, rig["faces"], cam["w"], cam["h"])
        ious.append(_iou(sil, mask))
        ious_raw.append(raw)
        if args.overlay:
            ov = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            edge = cv2.morphologyEx(sil, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            ov[edge > 0] = (60, 220, 255)
            op = Path(args.overlay) / Path(name).with_suffix(".png").name
            op.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(op), ov)

    out = {
        "rig": str(args.rig),
        "frames": len(ious),
        "iou_mean": float(np.mean(ious)) if ious else None,
        "iou_min": float(np.min(ious)) if ious else None,
        "iou_max": float(np.max(ious)) if ious else None,
        "iou": [round(x, 4) for x in ious],
        "iou_raw_mean": float(np.mean(ious_raw)) if ious_raw else None,

    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("->", args.out)


if __name__ == "__main__":
    main()
