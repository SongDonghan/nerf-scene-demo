"""逐帧姿态拟合：把 2D 关键点抬成 3D 关节，再逐帧摆姿态、搜朝向、加衣服壳，最后算轮廓 IoU。

为什么不能只用一次三角化（data/ns/person2/joints3d.json）：
120 帧是一段转身视频，人绕着原地转，三角化出来的是「平均站姿」。前视帧重投影
7–8 px（IoU 0.80），转到侧后 0097–0101 变成 58–72 px（IoU 0.45–0.51），
corr(重投影误差, IoU) = -0.639。所以姿态必须逐帧解。

三个杠杆（实测，14 帧混合样本，旧口径均值 0.636）：
1) 逐帧 yaw：绕身体自身竖直轴扫一圈取最优 → 0.692；
2) 衣服厚度壳：沿顶点法线外扩，羽绒服比裸模厚一大圈 → 40 mm 到 0.723；
3) 两者叠加：0.749。剩下的缺口来自「mask 是连帽羽绒服的剪影」，裸模天然小一圈。

用法：
    .venv/Scripts/python.exe scripts/person-posefit.py                 # 120 帧全跑
    .venv/Scripts/python.exe scripts/person-posefit.py --fit-thickness # 先按干净帧定厚度
    .venv/Scripts/python.exe scripts/person-posefit.py --overlay data/anny/iou
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def _load_iou_module():
    """person-iou.py 里有现成的 rig / 相机 / 投影 / 摆姿态工具，按路径导入复用。"""
    spec = importlib.util.spec_from_file_location("person_iou", HERE / "person-iou.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


piou = _load_iou_module()

# COCO 关节 -> Anny 骨。Anny 没有独立的 ear/eye 链，耳朵挂 head、眼睛挂 eye.L/R。
BONE_OF_JOINT = {
    "nose": "head", "left_ear": "head", "right_ear": "head",
    "left_eye": "eye.L", "right_eye": "eye.R",
    "left_shoulder": "upperarm01.L", "right_shoulder": "upperarm01.R",
    "left_elbow": "lowerarm01.L", "right_elbow": "lowerarm01.R",
    "left_wrist": "wrist.L", "right_wrist": "wrist.R",
    "left_hip": "upperleg01.L", "right_hip": "upperleg01.R",
    "left_knee": "lowerleg01.L", "right_knee": "lowerleg01.R",
    "left_ankle": "foot.L", "right_ankle": "foot.R",
}

# 衣服厚度按部位分组：羽绒服躯干最厚，袖子次之，裤子薄，头发一圈。
GROUP_OF_BONE = (
    ("head", ("head", "eye.", "jaw", "neck", "ear")),
    ("arm", ("clavicle", "upperarm", "lowerarm", "wrist", "finger", "metacarpal", "thumb")),
    ("leg", ("upperleg", "lowerleg", "foot", "toe")),
)
# 8 帧干净样本（1/7/13/57/66/72/85/120）上扫出来的最优：躯干 20 / 手臂 40 / 腿 20 / 头 50 mm
# → 0.7798，不套壳时同一批帧只有 0.7341。再厚就开始掉（align 按 mask 高度归一，
# 壳一厚整体被等比压瘦，躯干反而填不满）。
DEFAULT_THICKNESS = {"torso": 0.020, "arm": 0.040, "leg": 0.020, "head": 0.050}

# 骨点对关节的修正强度：1.0 会过冲（24 帧 0.7434→0.7420），0.5 最好（→0.7656）。
JOINTFIX_STRENGTH = 0.5


def group_of(label: str) -> str:
    for name, prefixes in GROUP_OF_BONE:
        if label.startswith(prefixes):
            return name
    return "torso"


def load_keypoints(path: Path):
    """读 keypoints.json；缺关节的帧在后面按时间轴插值补，不留空洞。"""
    raw = json.loads(path.read_text(encoding="utf-8"))["frames"]
    frames = []
    order = [f["file"] for f in raw]
    names = sorted({k for f in raw for k in f["landmarks"]})
    table = {n: np.full((len(raw), 2), np.nan) for n in names}
    conf = {n: np.zeros(len(raw)) for n in names}
    for i, f in enumerate(raw):
        for n, v in f["landmarks"].items():
            table[n][i] = v[:2]
            conf[n][i] = v[2]
    for n, arr in table.items():
        ok = ~np.isnan(arr[:, 0])
        if ok.sum() == 0:
            continue
        idx = np.arange(len(arr))
        for c in range(2):
            arr[~ok, c] = np.interp(idx[~ok], idx[ok], arr[ok, c])
    for i, name in enumerate(order):
        frames.append({n: np.concatenate([table[n][i], [conf[n][i]]]) for n in names})
    return order, frames


def unproject(P: np.ndarray, uv: np.ndarray, depth: float) -> np.ndarray:
    """已知像素与深度，反解 COLMAP 世界坐标（project 的逆）。"""
    A = np.vstack([P, [0.0, 0.0, 0.0, 1.0]])
    h = np.array([uv[0] * depth, uv[1] * depth, depth, 1.0])
    return (np.linalg.inv(A) @ h)[:3]


def vertex_offsets(rig: dict, thickness: dict) -> np.ndarray:
    """每个顶点沿自身法线外扩多少米：按主导骨所属部位取厚度。"""
    labels = rig["labels"]
    dominant = rig["bone_idx"][:, 0]
    tbl = np.zeros(len(labels))
    for i, label in enumerate(labels):
        tbl[i] = thickness[group_of(label)]
    per_vertex = tbl[dominant]
    normals = rig.get("normals")
    if normals is None:
        # rig-fit.npz 只存骨与蒙皮权重；法线现场从三角面算，省一份冗余文件。
        import trimesh
        mesh = trimesh.Trimesh(rig["verts"], rig["faces"], process=False)
        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    return normals * per_vertex[:, None]


def joint_offsets(rig: dict, posed_heads: np.ndarray, joints: dict, scale: float,
                  strength: float = JOINTFIX_STRENGTH) -> np.ndarray:
    """把网格的骨点对到三角化关节上，再把差按蒙皮权重摊到顶点上。

    为什么需要：pose_mesh 只保「骨的方向」，骨长与骨链位置是 Anny 自己的，
    摆出来的骨点和三角化关节差 0.05 m 量级（残差 rms 0.053）；直接渲染时四肢就落不到
    关节该在的位置。这里用相似变换（缩放 1.008，接近恒等）把骨点对到关节上，取残差，
    再按蒙皮权重加权摊给顶点——半强度（0.5）最好，全量会过冲。
    实测 24 帧：0.7434 → 0.7656。
    """
    jmap = [(j, b) for j, b in BONE_OF_JOINT.items() if j in joints and b in rig["_idx"]]
    if len(jmap) < 6:
        return np.zeros_like(rig["verts"])
    idx = rig["_idx"]
    H = np.array([posed_heads[idx[b]] for _, b in jmap])
    T = np.array([np.asarray(joints[j], np.float64) * scale for j, _ in jmap])
    mh, mt = H.mean(0), T.mean(0)
    Hc, Tc = H - mh, T - mt
    sc = float(np.linalg.norm(Tc) / max(1e-9, np.linalg.norm(Hc)))
    U, _, Vt = np.linalg.svd(Tc.T @ Hc)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    res = T - ((sc * (R @ H.T)).T + (mt - sc * (R @ mh)))
    nbone = len(rig["labels"])
    parents = rig["parents"]
    per_bone = np.zeros((nbone, 3))
    mapped = {}
    for k, (_, b) in enumerate(jmap):
        i = idx[b]
        per_bone[i] = res[k]
        mapped[i] = res[k]
    # 没映射的骨（脊柱、手指）沿父链继承最近的有残差的祖先，避免躯干和四肢之间裂开
    for b in range(nbone):
        if b in mapped:
            continue
        p = parents[b]
        seen = 0
        while p is not None and 0 <= p < nbone and seen < 20:
            if p in mapped:
                per_bone[b] = mapped[p]
                break
            p = parents[p]
            seen += 1
    bw = rig["bone_w"]
    wsum = bw.sum(1, keepdims=True)
    bwn = bw / np.where(wsum < 1e-9, 1.0, wsum)
    return strength * np.einsum("vk,vkc->vc", bwn, per_bone[rig["bone_idx"]])


def kp_similarity(rig: dict, uv: np.ndarray, kp: dict, w: int, h: int):
    """用 2D 关键点给投影求一个相似变换 (s, tx, ty)，把网格贴到人身上。

    mask 包围盒只在没被画框裁掉时可信；关键点每帧都有，且直接投影的误差只有 3–15 px。
    只在缩放与平移两个自由度上拟合，旋转仍由 pose_mesh + joint_offsets 决定。
    """
    idx = rig["_idx"]
    src, dst = [], []
    for j, b in BONE_OF_JOINT.items():
        if j not in kp or b not in idx:
            continue
        if kp[j][2] < 0.3:
            continue
        src.append(uv[idx[b]])
        dst.append(kp[j][:2])
    if len(src) < 5:
        return None
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    ms, md = src.mean(0), dst.mean(0)
    den = float(((src - ms) ** 2).sum())
    if den < 1e-9:
        return None
    s = float(((src - ms) * (dst - md)).sum() / den)
    s = float(np.clip(s, 0.25, 5.0))
    return s, md - s * ms, ms


def body_axis(posed_heads: np.ndarray, idx: dict) -> tuple[np.ndarray, np.ndarray]:
    """身体自身的竖直轴 + 髋中点，yaw 就绕这根轴转。"""
    hip = (posed_heads[idx["upperleg01.L"]] + posed_heads[idx["upperleg01.R"]]) / 2.0
    sho = (posed_heads[idx["upperarm01.L"]] + posed_heads[idx["upperarm01.R"]]) / 2.0
    axis = sho - hip
    return axis / np.linalg.norm(axis), hip


def rotate_about(vp: np.ndarray, axis: np.ndarray, origin: np.ndarray, ang: float) -> np.ndarray:
    """绕任意轴旋转（Rodrigues），给 yaw 搜索与骨点同步用。"""
    R = cv2.Rodrigues(axis * ang)[0]
    return (vp - origin) @ R.T + origin


def proxy_iou(uv: np.ndarray, mask: np.ndarray, h: int, w: int, radius: int = 5) -> float:
    """用抽稀顶点打点当廉价剪影，粗扫 yaw 时用（比逐面上色快两个数量级）。

    抽稀到约 1.7k 个点：1.3 万个 cv2.circle 一帧 25 个候选要几秒，抽稀后只要几十毫秒。
    """
    img = np.zeros((h, w), dtype=np.uint8)
    pts = np.round(uv[::8]).astype(np.int32)
    ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    for x, y in pts[ok]:
        cv2.circle(img, (int(x), int(y)), radius, 255, -1)
    return piou._iou(img, mask)


def refine_similarity(vpa, anchor, c2w, K, mask, mask_bbox, P, rig, cam,
                      ks=(0.96, 0.98, 1.0, 1.02, 1.04),
                      ds=(-0.02, -0.01, 0.0, 0.01, 0.02), top=6):
    """align_to_mask 只按包围盒高度定标度，残留的缩放/平移再按 IoU 精修一遍。

    精修的是 2D 投影上的相似变换（绕锚点缩放 + 相机平面平移），不改 3D 形状：
    包围盒高度归一化对「头大/腿短/手张开」这类比例差很敏感，几帧的 k 会差 ±4%。
    """
    hgt = max(float(mask_bbox[3] - mask_bbox[1]), 1.0)
    depth = float(np.linalg.norm(anchor - c2w[:3, 3]))
    ux = c2w[:3, 0] * (hgt * depth / K[0, 0])
    uy = c2w[:3, 1] * (-hgt * depth / K[1, 1])

    def moved(k, dx, dy):
        return anchor + (vpa - anchor) * k + ux * dx + uy * dy

    base_sil = piou.silhouette(P, vpa, rig["faces"], cam["w"], cam["h"])
    base = piou._iou(base_sil, mask)
    best = (base, base_sil, 1.0, 0.0, 0.0)

    cands = []
    for k in ks:
        for dx in ds:
            for dy in ds:
                uv, _ = piou.project(P, moved(k, dx, dy))
                cands.append((proxy_iou(uv, mask, cam["h"], cam["w"]), k, dx, dy))
    cands.sort(key=lambda t: -t[0])
    for _, k, dx, dy in cands[:top]:
        sil = piou.silhouette(P, moved(k, dx, dy), rig["faces"], cam["w"], cam["h"])
        s = piou._iou(sil, mask)
        if s > best[0]:
            best = (s, sil, k, dx, dy)
    return best, base


def fit_frame(rig, cam, cam_name, joints_static, kp, P, vp_static, anchor_static, mask, args, scale=1.0):  # noqa: C901
    """单帧：抬 3D 关节 → 摆姿态 → 搜 yaw → 加衣服壳 → 全分辨率渲染算 IoU。"""
    _, depth_static = piou.project(P, np.array(list(joints_static.values())))
    joints = {}
    for i, (name, pt) in enumerate(joints_static.items()):
        if name in kp:
            joints[name] = unproject(P, kp[name][:2], float(depth_static[i]))
        else:
            joints[name] = pt
    vp, _, dg = piou.pose_mesh(rig, joints)
    rig["_idx"] = dg["idx"]
    if args.jointfix > 0:
        vp = vp + joint_offsets(rig, dg["posed_heads"], joints, scale, args.jointfix)
    axis, origin = body_axis(dg["posed_heads"], dg["idx"])
    anchor = origin
    mask_bbox = piou.bbox_of(mask)

    c2w = cam["cams"][cam_name]
    K = cam["K"]

    touch = (mask_bbox[2] <= 2 or mask_bbox[3] >= cam["h"] - 3
             or mask_bbox[0] <= 2 or mask_bbox[1] >= cam["w"] - 3)

    def aligned(v):
        if args.align == "kp" or (args.align == "auto" and touch):
            uv, _ = piou.project(P, v)
            fit = kp_similarity(rig, uv, kp, cam["w"], cam["h"])
            if fit is not None:
                s2, t2, ms = fit
                v2 = anchor + (v - anchor) * s2
                uv2, _ = piou.project(P, v2)
                tgt = s2 * ms + t2
                dx = tgt[0] - uv2[:, 0].mean()
                dy = tgt[1] - uv2[:, 1].mean()
                depth = float(np.linalg.norm(anchor - c2w[:3, 3]))
                return v2 + c2w[:3, 0] * (dx * depth / K[0, 0]) + c2w[:3, 1] * (-dy * depth / K[1, 1])
        return piou.align_to_mask(v, anchor, c2w, K, mask_bbox, iters=3)

    # 粗扫：15° 一档打点；再在最优档 ±15° 内 5° 精修。转身是连续的，没必要全分辨率扫。
    step = np.deg2rad(args.yaw_step)
    cands = []
    for k in range(int(round(2 * np.pi / step))):
        ang = -np.pi + k * step
        c = rotate_about(vp, axis, origin, ang)
        if args.apply_shell:
            c = c + rig["_offset"]
        uv, _ = piou.project(P, aligned(c))
        cands.append((proxy_iou(uv, mask, cam["h"], cam["w"]), float(ang)))
    coarse = max(cands, key=lambda t: t[0])[1]
    for ang in np.arange(coarse - step, coarse + step + 1e-9, np.deg2rad(5.0)):
        c = rotate_about(vp, axis, origin, float(ang))
        if args.apply_shell:
            c = c + rig["_offset"]
        uv, _ = piou.project(P, aligned(c))
        cands.append((proxy_iou(uv, mask, cam["h"], cam["w"]), float(ang)))

    # 打点代理比逐面上色瘦一圈（点间有缝），所以取前几名再用全分辨率 re-rank 定稿。
    # yaw=0 一定进复赛：打点代理对正对镜头的帧偏保守，只按它挑前三名会漏掉正确朝向。
    # 静态站姿也进复赛：有些帧的关键点缺得多、插值补出来的 3D 关节会跑偏（如 0051），
    # 这时「按平均站姿摆」反而更接近，留一条退路让它自己选。
    shortlist = [(ang, False) for _, ang in sorted(cands, key=lambda t: -t[0])[:3]]
    shortlist += [(0.0, False), (0.0, True), (max(cands, key=lambda t: t[0])[1], True)]
    out = None
    for ang, use_static in shortlist:
        c = vp_static if use_static else rotate_about(vp, axis, origin, ang)
        if args.apply_shell:
            c = c + rig["_offset"]
        anc = anchor_static if use_static else anchor
        vpa = piou.align_to_mask(c, anc, cam["cams"][cam_name], cam["K"], mask_bbox)
        sil = piou.silhouette(P, vpa, rig["faces"], cam["w"], cam["h"])
        score = piou._iou(sil, mask)
        if out is None or score > out[0]:
            out = (score, ang, sil, vpa, anc)
    score, ang, sil, vpa, anc = out
    raw = score
    if args.refine:
        (score, sil, k, dx, dy), raw = refine_similarity(
            vpa, anc, cam["cams"][cam_name], cam["K"], mask, mask_bbox, P, rig, cam)
    return score, float(np.rad2deg(ang)), sil, raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ns/person2")
    ap.add_argument("--rig", default="data/anny/rig-fit.npz")
    ap.add_argument("--out", default="data/anny/iou-person2.json")
    ap.add_argument("--overlay", default="", help="把剪影外缘画到 mask 上存这个目录，肉眼核验用")
    ap.add_argument("--yaw-step", type=float, default=15.0, help="粗扫 yaw 的步长（度）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 帧，调试用")
    ap.add_argument("--frames", default="", help="只跑指定帧号，逗号分隔（1 起），调参用")
    ap.add_argument("--thickness", default="", help="直接给 t=torso,arm,leg,head（米）")
    ap.add_argument("--no-thickness", action="store_true")
    ap.add_argument("--shell", default="", help="逐顶点厚度场 npz（person-shell.py 产物），优先于等厚壳")
    ap.add_argument("--jointfix", type=float, default=JOINTFIX_STRENGTH,
                    help="骨点对三角化关节的修正强度，0 关闭（默认 0.5）")
    ap.add_argument("--no-refine", action="store_true",
                    help="关掉逐帧 (k, dx, dy) 相似变换精修（默认开）")
    ap.add_argument("--align", choices=("mask", "kp", "auto"), default="mask",
                    help="对齐方式：mask 包围盒高度（默认）或 2D 关键点相似变换")
    args = ap.parse_args()
    args.refine = not args.no_refine

    data = Path(args.data)
    rig = piou.load_rig(Path(args.rig))
    cam = piou.load_cameras(data / "transforms.json")
    jd = json.loads((data / "joints3d.json").read_text(encoding="utf-8"))
    s = float(jd["scale"])
    joints_static = {k: np.asarray(v, dtype=np.float64) / s for k, v in jd["joints"].items()}
    order, kps = load_keypoints(data / "keypoints.json")

    vp_static, _, diag = piou.pose_mesh(rig, joints_static)
    rig["_idx"] = diag["idx"]
    anchor_static = (diag["posed_heads"][diag["idx"]["upperleg01.L"]]
                     + diag["posed_heads"][diag["idx"]["upperleg01.R"]]) / 2.0
    if args.jointfix > 0:
        vp_static = vp_static + joint_offsets(rig, diag["posed_heads"], joints_static, s, args.jointfix)

    # 触边帧：脚或头顶被画框裁掉，按包围盒高度归一化会系统性错标度，单独标出来。
    truncated = []
    for name in order:
        mask = cv2.imread(str(data / "masks" / Path(name).with_suffix(".png").name), cv2.IMREAD_GRAYSCALE)
        mb = piou.bbox_of((mask > 127).astype(np.uint8) * 255)
        if mb is None:
            continue
        if mb[2] <= 2 or mb[3] >= mask.shape[0] - 3 or mb[0] <= 2 or mb[1] >= mask.shape[1] - 3:
            truncated.append(name)

    if args.no_thickness:
        thickness = {k: 0.0 for k in DEFAULT_THICKNESS}
    elif args.thickness:
        vals = [float(v) for v in args.thickness.split(",")]
        thickness = dict(zip(("torso", "arm", "leg", "head"), vals))
    else:
        thickness = dict(DEFAULT_THICKNESS)
    rig["_offset"] = vertex_offsets(rig, thickness)
    # 壳不管是默认值还是 --thickness 给的都要戴；只有 --no-thickness 才是零。
    args.apply_shell = any(v > 0 for v in thickness.values())
    if args.shell:
        # 非等厚厚度场（person-shell.py 搜出来的逐顶点厚度）优先于上面那几个等厚数
        sh = np.load(args.shell)
        tv = np.asarray(sh["thickness"], dtype=np.float64)
        nv = np.asarray(sh["normals"], dtype=np.float64)
        rig["_offset"] = nv * tv[:, None]
        args.apply_shell = True
        thickness = {"field": round(float(tv.mean()), 4)}

    files = order[: args.limit] if args.limit else order
    if args.frames:
        pick = {int(v) for v in args.frames.split(",")}
        files = [f for i, f in enumerate(order, 1) if i in pick]
    kp_of = dict(zip(order, kps))
    ious, raws, yaws = [], [], []
    for i, name in enumerate(files):
        mask = cv2.imread(str(data / "masks" / Path(name).with_suffix(".png").name), cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8) * 255
        if mask is None:
            continue
        P = piou.proj_matrix(cam["cams"][name], cam["K"])
        iou, yaw, sil, raw = fit_frame(rig, cam, name, joints_static, kp_of[name], P, vp_static,
                                       anchor_static, mask, args, s)
        ious.append(round(float(iou), 4))
        raws.append(round(float(raw), 4))
        yaws.append(round(yaw, 1))
        if args.overlay:
            ov = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            edge = cv2.morphologyEx(sil, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            ov[edge > 0] = (60, 220, 255)
            op = Path(args.overlay) / Path(name).with_suffix(".png").name
            op.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(op), ov)
        print("%s iou %.4f yaw %6.1f" % (name, iou, yaw), flush=True)

    clean = [v for n, v in zip(files, ious) if n not in truncated]
    clean_raw = [v for n, v in zip(files, raws) if n not in truncated]
    out = {
        "rig": str(args.rig),
        "frames": len(ious),
        "iou": ious,
        "iou_raw": raws,
        "iou_mean": round(float(np.mean(ious)), 4) if ious else None,
        "iou_mean_clean": round(float(np.mean(clean)), 4) if clean else None,
        "iou_raw_mean": round(float(np.mean(raws)), 4) if raws else None,
        "iou_raw_mean_clean": round(float(np.mean(clean_raw)), 4) if clean_raw else None,
        "iou_min": round(float(np.min(ious)), 4) if ious else None,
        "iou_max": round(float(np.max(ious)), 4) if ious else None,
        "clean_frames": len(clean),
        "truncated": truncated,
        "yaw_deg": yaws,
        "thickness_m": thickness,
        "jointfix": args.jointfix,
        "note": ("逐帧 yaw + 抬高后的 3D 关节 + 骨骼点对关节修正（jointfix）"
                 "+ 衣服厚度壳 + 逐帧 (k, dx, dy) 相似变换精修；"
                 "iou_mean_clean 只统计没被画框裁到的帧"),
        "refine": bool(getattr(args, "refine", False)),
        "method": "yaw+jointfix+shell+refine" if getattr(args, "refine", False) else "yaw+jointfix+shell",
    }
    print(json.dumps({k: out[k] for k in ("frames", "iou_mean", "iou_mean_clean", "clean_frames")},
                     ensure_ascii=False, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", args.out)


if __name__ == "__main__":
    main()
