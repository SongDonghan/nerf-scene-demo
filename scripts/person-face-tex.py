"""把照片里的脸投到 Anny 网格的头顶点上：算出逐顶点 UV + 一张图集，另存一个静态预览 GLB。

做法是**平面投影 UV**：先用三角化关节把网格摆成照片里那帧的站姿，按 mask 归一化位置，
再把这帧的相机套上去，头部的正面顶点就按「投到照片上的像素坐标」记 UV；
其余顶点全部指到图集左侧的肤色条，避免背面被贴成正面五官。

用法：
    .venv/Scripts/python.exe scripts/person-face-tex.py
    .venv/Scripts/python.exe scripts/person-face-tex.py --frame 0003.jpg --show
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def _load_module(name: str, filename: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


pf = _load_module("person_posefit", "person-posefit.py")
piou = pf.piou


def load_joints_static(path: Path, scale: float) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for k, v in d["joints"].items():
        out[k] = np.array(v, dtype=np.float64) / scale
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ns/person2")
    ap.add_argument("--rig", default="data/anny/rig-fit.npz")
    ap.add_argument("--frame", default="0001.jpg", help="用哪一帧的照片做纹理（默认第一帧正面）")
    ap.add_argument("--out", default="data/anny/face-uv.npz")
    ap.add_argument("--atlas", default="data/anny/face-atlas.png")
    ap.add_argument("--preview", default="data/anny/face-preview.glb")
    ap.add_argument("--tex-width", type=int, default=768, help="图集里照片部分的目标宽度")
    ap.add_argument("--strip", type=int, default=48, help="左侧肤色条宽度（像素）")
    ap.add_argument("--thickness", default="")
    ap.add_argument("--hair-mm", type=float, default=9.0, help="后脑/头顶沿法线外扩多少毫米（头发体积）")
    ap.add_argument("--no-hair", action="store_true", help="不上头发色、不外扩")
    ap.add_argument("--rig-out", default="", help="把外扩后的静止网格写成新 rig npz，供 Blender 用")
    ap.add_argument("--eye-align", choices=("full", "shift"), default="full",
                    help="贴图对齐方式：full=缩放+平移把双眼压到照片眼睛；shift=只平移/旋转，不缩放")
    args = ap.parse_args()

    data = Path(args.data)
    rig_path = Path(args.rig) if Path(args.rig).is_absolute() else HERE.parent / args.rig
    rig = piou.load_rig(rig_path)
    cam = piou.load_cameras(data / "transforms.json")
    keypoints = json.loads((data / "keypoints.json").read_text(encoding="utf-8"))
    order, frames = pf.load_keypoints(data / "keypoints.json")
    j3d = json.loads((data / "joints3d.json").read_text(encoding="utf-8"))
    joints_static = load_joints_static(data / "joints3d.json", float(j3d["scale"]))
    del keypoints

    name = args.frame
    if name not in order:
        raise SystemExit("找不到帧 " + name)
    kp = frames[order.index(name)]

    thickness = dict(pf.DEFAULT_THICKNESS)
    if args.thickness:
        vals = [float(v) for v in args.thickness.split(",")]
        thickness = dict(zip(("torso", "arm", "leg", "head"), vals))
    offset = pf.vertex_offsets(rig, thickness)
    args.apply_shell = any(v > 0 for v in thickness.values())

    P = piou.proj_matrix(cam["cams"][name], cam["K"])
    _, depth_static = piou.project(P, np.array(list(joints_static.values())))
    joints = {}
    for i, (jn, pt) in enumerate(joints_static.items()):
        joints[jn] = pf.unproject(P, kp[jn][:2], float(depth_static[i])) if jn in kp else pt

    vp, _, dg = piou.pose_mesh(rig, joints)
    axis, origin = pf.body_axis(dg["posed_heads"], dg["idx"])
    vp = pf.rotate_about(vp, axis, origin, 0.0)
    mask_path = data / "masks" / (Path(name).stem + ".png")
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise SystemExit("找不到 mask " + str(mask_path))
    if mask.max() <= 1:
        mask = (mask * 255).astype(np.uint8)
    bbox = piou.bbox_of(mask)
    vpa = piou.align_to_mask(vp, origin, cam["cams"][name], cam["K"], bbox)
    if args.apply_shell:
        vpa = vpa + offset

    w, h = cam["w"], cam["h"]
    uv_px, depth_v = piou.project(P, vpa)
    # 头部正反面的判据用「相机深度」而不是法线：鼻翼、眼眶这些凹处法线会被判成背面，
    # 贴图就出现一圈肤色空洞（看起来像亮斑）。深度只比头中心近的才算正面。

    # 头顶点：主导骨属于 head 组；且朝向相机（背面顶点投过去会落到正面五官上）
    import trimesh
    posed = trimesh.Trimesh(vpa, rig["faces"], process=False)
    normals = np.asarray(posed.vertex_normals, dtype=np.float64)
    view = cam["cams"][name][:3, 3][None, :] - vpa
    view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-9)
    head = np.zeros(len(vpa), dtype=bool)
    # 脖子不算：脖子的面在照片里落在衣领上，投过去会在胸口贴出一块深色
    tex_head_prefixes = ("head", "eye.", "jaw", "ear")
    for i in range(len(vpa)):
        bi = int(rig["bone_idx"][i, 0])
        head[i] = str(rig["labels"][bi]).startswith(tex_head_prefixes)

    # 头中心深度：正面顶点比它更近
    # 耳朵单独拎出来：耳朵在照片里也是耳朵，但网格的耳朵位置和照片对不上，
    # 按投影贴会把照片里的耳朵整个糊到脸颊上（侧视最刺眼）。耳朵直接给皮肤色。
    ear = np.zeros(len(vpa), dtype=bool)
    for i in range(len(vpa)):
        bi = int(rig["bone_idx"][i, 0])
        ear[i] = str(rig["labels"][bi]).startswith("ear")

    head_ids = np.where(head)[0]
    head_dz = float(np.median(depth_v[head_ids])) if len(head_ids) else 0.0
    head_scale = float(np.ptp(vpa[head_ids])) if len(head_ids) else 0.0
    facing = depth_v < (head_dz + 0.12 * head_scale)

    # ---- 图集：左边一条肤色，右边是去掉背景的照片 ----
    photo = cv2.imread(str(data / "images" / name), cv2.IMREAD_COLOR)
    if photo is None:
        raise SystemExit("找不到照片")
    photo = cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA)
    head_px = mask > 127
    # 肤色用固定值：这组照片是在暗教室里打的，直接取中位会把裸模也染成深灰
    skin = np.array([158, 173, 198], np.float64)  # BGR
    photo = np.clip(photo.astype(np.float64) * 1.35, 0, 255)
    bg = np.zeros_like(photo)
    bg[:, :] = skin.astype(np.uint8)
    # 头发色：照片里头顶那一段（眼睛以上）的暗像素中位。不能取全图暗像素——暗教室里衣服也是暗的。
    if "left_eye" in kp and "right_eye" in kp:
        eye_py = float((kp["left_eye"][1] + kp["right_eye"][1]) / 2.0)
    else:
        eye_py = float(np.median(uv_px[head, 1])) if head.any() else h * 0.2
    top_rows = (mask > 127) & (np.arange(h)[:, None] < eye_py)
    cand = photo[top_rows]
    if len(cand):
        cand = cand[cand.mean(axis=1) < 95]
    hair_col = np.median(cand, axis=0) if len(cand) >= 32 else np.array([52.0, 54.0, 58.0])
    hair_col = np.clip(hair_col * 1.15, 0, 255)
    print("hair color BGR", [round(float(v), 1) for v in hair_col])

    clean = np.where((mask > 127)[:, :, None], photo, bg)
    # 只有脸这一小片要照片细节；脸的四周（耳朵、发际线、脖子）照片和网格对不上，
    # 硬贴会在脸颊上糊出照片里的耳朵、在发际线处留一圈亮边。
    # 用一个以双眼为基准的椭圆把照片羽化进肤色，椭圆外一律肤色。
    if "left_eye" in kp and "right_eye" in kp:
        e1 = np.asarray(kp["left_eye"][:2], np.float64)
        e22 = np.asarray(kp["right_eye"][:2], np.float64)
        ec = (e1 + e22) / 2.0
        ed = float(np.linalg.norm(e22 - e1))
        yy, xx = np.mgrid[0:h, 0:w]
        rr = np.sqrt(((xx - ec[0]) / max(1.15 * ed, 1.0)) ** 2 +
                     ((yy - ec[1]) / max(1.9 * ed, 1.0)) ** 2)
        alpha = np.clip((1.0 - rr) / 0.30, 0.0, 1.0)[:, :, None]
        # 椭圆外的兜底色不是一律肤色：眼睛以上兜到头发色，否则网格比照片里
        # 的人头宽一点，脸外圈会露出一条浅色包边（发际线上一圈亮边）。
        s_hair = np.clip((eye_py - yy) / max(0.4 * ed, 1.0), 0.0, 1.0)[:, :, None]
        target = skin[None, None, :] * (1.0 - s_hair) + hair_col[None, None, :] * s_hair
        clean = clean * alpha + target * (1.0 - alpha)

    tex_w = int(args.tex_width)
    tex_h = int(round(h / w * tex_w))
    if tex_h % 2:
        tex_h += 1
    strip = int(args.strip)
    photo_small = cv2.resize(clean, (tex_w, tex_h), interpolation=cv2.INTER_AREA)

    # ---- UV：头正面按投影像素归一化，其余指到肤色条 ----
    u = (uv_px[:, 0] / w).astype(np.float64)
    # glTF/three 的 UV 原点在纹理左上，v 要按 y/h 直接给；但 trimesh 导出时会再翻一次，
    # 实测按 1-y/h 才对得上（贴到腿上=翻错的典型症状）
    v = (1.0 - uv_px[:, 1] / h).astype(np.float64)
    # ---- 头部再按双眼做一次 2D 相似变换 ----
    # align_to_mask 是整体（按 mask 高度）归一的，头的比例和照片里的头未必对得上；
    # 这里用「网格的眼睛中心 → 照片的眼睛关键点」求一次相似变换，只作用在头部顶点的采样坐标上。
    def _eye_centers(verts, bone_idx, rig_labels):
        out = []
        for nm in ('eye.L', 'eye.R'):
            bi = int(rig_labels.index(nm))
            sel = np.where(bone_idx[:, 0].astype(int) == bi)[0]
            out.append(verts[sel].mean(axis=0) if len(sel) else None)
        return out

    def _sim2d(src, dst):
        d = src[1] - src[0]
        e = dst[1] - dst[0]
        nd, ne = np.linalg.norm(d), np.linalg.norm(e)
        if nd < 1e-6 or ne < 1e-6:
            return None
        s = 1.0 if args.eye_align == "shift" else ne / nd
        th = np.arctan2(e[1], e[0]) - np.arctan2(d[1], d[0])
        c, si = np.cos(th), np.sin(th)
        R = np.array([[c, -si], [si, c]])
        def f(pts):
            pts = np.atleast_2d(pts)
            return ((pts - src[0]) @ R.T) * s + dst[0]
        return f

    labels = [str(x) for x in rig['labels']]
    eyes3d = _eye_centers(vpa, rig['bone_idx'], labels)
    apply_sim = None
    if all(e is not None for e in eyes3d) and 'left_eye' in kp and 'right_eye' in kp:
        eyes2d = piou.project(P, np.stack(eyes3d))[0]
        photo_eyes = np.stack([kp['left_eye'][:2], kp['right_eye'][:2]]).astype(np.float64)
        best = None
        for swap in (False, True):
            dst = photo_eyes[::-1] if swap else photo_eyes
            f = _sim2d(eyes2d, dst)
            if f is None:
                continue
            cand = f(uv_px)
            xi = np.clip(np.round(cand[:, 0]).astype(int), 0, w - 1)
            yi = np.clip(np.round(cand[:, 1]).astype(int), 0, h - 1)
            lum = float(photo[yi[head], xi[head]].mean()) if head.any() else -1.0
            # 正着贴时采样到的多是皮肤，翻 180° 会采到头发/背景，亮度明显更低
            if best is None or lum > best[0]:
                best = (lum, f)
        if best is not None:
            apply_sim = best[1]
            uv_px = apply_sim(uv_px)
            s_eye = np.linalg.norm(photo_eyes[1] - photo_eyes[0]) / max(np.linalg.norm(eyes2d[1] - eyes2d[0]), 1e-6)
            print('head eye-similarity applied, scale %.3f' % s_eye)
    use = head & facing & np.isfinite(u) & np.isfinite(v) & (~ear)

    # ---- 头发：照片没盖到的头顶点 = 后脑与头顶。给头发色，并沿法线外扩出体积 ----
    axis_b, hip_b = pf.body_axis(dg["posed_heads"], dg["idx"])
    hv = (vpa - hip_b) @ axis_b
    # 注意单位：vpa 已经被 align_to_mask 缩放到 COLMAP 尺度，posed_heads 还是米制，
    # 直接比会把整个头都判成「在发际线以上」。眼睛高度要用 vpa 上的眼球顶点算。
    _eye_ids = []
    for _n in ("eye.L", "eye.R"):
        if _n in dg["idx"]:
            _sel = np.where(rig["bone_idx"][:, 0].astype(int) == int(dg["idx"][_n]))[0]
            _eye_ids.extend(_sel.tolist())
    eye_h = float(np.mean(hv[_eye_ids])) if _eye_ids else float(np.percentile(hv[head], 55))
    head_h = float(np.ptp(hv[head])) if head.any() else 0.0
    # 前后半球用身体朝向判，不用相机 facing：单帧相机下整个头侧都是「背面」，
    # 按 facing 分会把耳朵周围一圈判成头发，渲染出来就是一块贴在耳边的深色团。
    hip_c0 = (dg["posed_heads"][dg["idx"]["upperleg01.L"]] + dg["posed_heads"][dg["idx"]["upperleg01.R"]]) / 2.0
    head_c0 = dg["posed_heads"][dg["idx"]["head"]]
    up0 = head_c0 - hip_c0
    up0 /= max(np.linalg.norm(up0), 1e-9)
    side0 = dg["posed_heads"][dg["idx"]["upperleg01.L"]] - dg["posed_heads"][dg["idx"]["upperleg01.R"]]
    fwd0 = np.cross(up0, side0)
    fwd0 /= max(np.linalg.norm(fwd0), 1e-9)
    head_cv = vpa[head].mean(axis=0) if head.any() else vpa.mean(axis=0)
    head_r = float(np.percentile(np.linalg.norm(vpa[head] - head_cv, axis=1), 80)) if head.any() else 0.1
    frontness = (vpa - head_cv) @ fwd0 / max(head_r, 1e-6)
    # 朝向符号用「贴照片的那批顶点」定：它们必然在脸的正面
    if use.any() and float(np.median(frontness[use])) < 0:
        fwd0 = -fwd0
        frontness = -frontness
    hairline_h = eye_h + 0.14 * head_h
    # 耳朵按几何位置单独圈出来：它在头的侧面、眼高附近，按「背面 = 头发」会被涂成深色团
    zmin_head = float(hv[head].min()) if head.any() else 0.0
    hh = max(float(hv[head].max()) - zmin_head, 1e-6) if head.any() else 1.0
    ax = np.abs(vpa[:, 0] - head_cv[0])
    half_w = float(np.percentile(ax[head], 99)) if head.any() else 1.0
    ear_like = (head & (ax > 0.62 * half_w) & (hv > eye_h - 0.14 * hh)
                & (hv < eye_h + 0.10 * hh) & (frontness > -0.55))
    # 后脑要一直盖到脖子根，否则会露出大片「秃后脑」的肤色
    back_low = (frontness < -0.05) & (hv > zmin_head + 0.05 * hh)
    hair = head & (~ear) & (~ear_like) & ((frontness < -0.15) | (hv >= hairline_h) | back_low)
    print("DBG use", int(use.sum()), "head", int(head.sum()), "front>0 among use",
          int((frontness[use] > 0).sum()), "back-branch", int(((frontness < -0.15) & head & ~ear).sum()),
          "high-branch", int(((hv >= hairline_h) & head & ~ear).sum()),
          "hairline_h", round(float(hairline_h), 3), "hv head range",
          round(float(hv[head].min()), 3), round(float(hv[head].max()), 3))
    # 发际线外再吃一圈顶点：交界三角面原本采的是照片里的浅色皮肤，会在额头上拉出一条
    # 亮锯齿；把这一圈也算成头发，接缝就落进头发色里，看不见了。
    _f = np.asarray(rig["faces"])
    _e = np.concatenate([_f[:, [0, 1]], _f[:, [1, 2]], _f[:, [2, 0]]], axis=0)
    _near = np.zeros(len(vpa), bool)
    np.logical_or.at(_near, _e[:, 0], hair[_e[:, 1]])
    np.logical_or.at(_near, _e[:, 1], hair[_e[:, 0]])
    rim = use & head & (~hair) & (~ear_like) & _near & (frontness < 0.45)
    # 第二圈：交界三角形在屏幕上是拉宽的一整片，只做一圈盖不住，露出来的那块采到照片里
    # 额头最亮的像素，就成了一条浅色锯齿带
    _near2 = np.zeros(len(vpa), bool)
    np.logical_or.at(_near2, _e[:, 0], (hair | rim)[_e[:, 1]])
    np.logical_or.at(_near2, _e[:, 1], (hair | rim)[_e[:, 0]])
    rim2 = use & head & (~hair) & (~rim) & (~ear_like) & _near2 & (frontness < 0.45)
    rim = rim | rim2
    hair_tex = hair | rim
    print("DBG hair", int(hair.sum()), "rim", int(rim.sum()), "ear_like", int(ear_like.sum()))
    use = use & (~hair_tex)

    def _face_edges(faces):
        a = np.asarray(faces)
        return np.concatenate([a[:, [0, 1]], a[:, [1, 2]], a[:, [2, 0]]], axis=0)

    edges = _face_edges(rig["faces"])
    # 发际线羽化：头发区三圈按 0.35 / 0.7 / 1.0 给外扩权重，避免头顶出现一圈台阶
    hair_w = np.zeros(len(vpa), np.float64)
    hair_w[hair] = 1.0
    if hair.any():
        outside = ~hair
        for k, wv in enumerate((0.35, 0.70)):
            cnt = np.zeros(len(vpa), np.float64)
            np.add.at(cnt, edges[:, 0], outside[edges[:, 1]].astype(np.float64))
            np.add.at(cnt, edges[:, 1], outside[edges[:, 0]].astype(np.float64))
            layer = hair & (cnt > 0) & (hair_w >= 1.0) & ~(outside)
            hair_w[layer] = wv
            outside = outside | layer

    # ---- 边界环：照片只盖到脸这一圈，再往外一格如果直接跳到肤色条，
    # 交界三角形会拉成一条锯齿状的斜条（脸颊上最明显）。这里把「紧贴脸的那一圈」
    # 顶点各自在照片里采到的颜色单独排成一条环带，按绕头角度排序，让相邻顶点在
    # 图集里也相邻，交界处就只做一次颜色过渡而不是大跨度拉伸。
    a_f = np.asarray(rig["faces"])
    edges = np.concatenate([a_f[:, [0, 1]], a_f[:, [1, 2]], a_f[:, [2, 0]]], axis=0)
    near_use = np.zeros(len(vpa), bool)
    np.logical_or.at(near_use, edges[:, 0], use[edges[:, 1]])
    np.logical_or.at(near_use, edges[:, 1], use[edges[:, 0]])
    # 环带会把照片边缘的浅色像素画成一圈亮锯齿（实测比硬边更出戏），先关掉
    ring = np.zeros(len(vpa), bool)
    ring_ids = np.where(ring)[0]
    ring_cell = 4
    ring_cols = max(strip // ring_cell, 1)
    ring_rows = int(np.ceil(len(ring_ids) / ring_cols)) if len(ring_ids) else 0
    if ring_rows * ring_cell > tex_h:
        ring_cell = max(2, tex_h // max(ring_rows, 1))
    patch_w = ring_cols * ring_cell
    if ring_rows * ring_cell > tex_h:
        ring_ids = ring_ids[: ring_cols * (tex_h // ring_cell)]
        ring_rows = tex_h // ring_cell
    # 按绕头中心的方位角排序（投影到屏幕空间的极角），相邻顶点在图集里也相邻
    cxy = vpa[head][:, :2].mean(axis=0) if head.any() else np.zeros(2)
    ang = np.arctan2(uv_px[ring_ids, 1] - uv_px[head, 1].mean(),
                     uv_px[ring_ids, 0] - uv_px[head, 0].mean())
    order_ring = np.argsort(ang)
    ring_ids = ring_ids[order_ring]
    ring_col = np.zeros(len(vpa), np.int32)
    ring_row = np.zeros(len(vpa), np.int32)
    ring_slot = -np.ones(len(vpa), np.int32)
    for k, vid in enumerate(ring_ids):
        ring_slot[vid] = k
        ring_row[vid] = (k // ring_cols) * ring_cell + ring_cell // 2
        ring_col[vid] = (k % ring_cols) * ring_cell + ring_cell // 2
    # 环带颜色：各顶点在照片里的采样色（越界或撞到背景就用肤色）
    # 环带颜色不取照片像素，而是取「邻居里头发色和肤色的比例」做混合：
    # 取照片像素会在发际线上画出一条亮边（环上像素是背景/衣领），
    # 用邻居混合则天然从脸过渡到头发或皮肤，不会出现突兀的亮线。
    nb_hair = np.zeros(len(vpa), np.float64)
    nb_face = np.zeros(len(vpa), np.float64)
    np.add.at(nb_hair, edges[:, 0], hair[edges[:, 1]].astype(np.float64))
    np.add.at(nb_hair, edges[:, 1], hair[edges[:, 0]].astype(np.float64))
    np.add.at(nb_face, edges[:, 0], use[edges[:, 1]].astype(np.float64))
    np.add.at(nb_face, edges[:, 1], use[edges[:, 0]].astype(np.float64))
    ring_colors = np.zeros((len(ring_ids), 3), np.float64)
    for k, vid in enumerate(ring_ids):
        if hv[vid] <= hairline_h:
            ring_colors[k] = skin          # 眼睛以下（含耳周）一律并入肤色
            continue
        nh, nf = nb_hair[vid], nb_face[vid]
        if nh + nf <= 0:
            ring_colors[k] = hair_col
        else:
            ring_colors[k] = (nh * hair_col + nf * skin) / (nh + nf)
    # ---- 图集：左边肤色条 / 中间照片 / 右边头发色 / 最右边界环带 ----
    total = strip * 2 + tex_w + patch_w
    atlas = np.zeros((tex_h, total, 3), np.uint8)
    atlas[:, :] = skin.astype(np.uint8)
    atlas[:, strip:strip + tex_w] = photo_small
    # 头发条做成上下渐变：底部接肤色、往上 40% 到纯头发色。
    # 头发是按高度整顶点分类的，边界在网格上必然是锯齿；让它落在渐变里就看不出来。
    # 发条整条做成纯发色：glTF 导出时 v 会被翻转，带渐变的条子在任何一端都可能采到
    # 肤色端，反而描出一圈浅色亮边；素色条无论 v 怎么翻都是发色。
    atlas[:, strip + tex_w:strip + tex_w + strip] = np.clip(hair_col, 0, 255).astype(np.uint8)
    px0 = strip + tex_w + strip
    for k, vid in enumerate(ring_ids):
        cx = px0 + int(ring_col[vid])
        cy = int(ring_row[vid])
        col = np.clip(ring_colors[k], 0, 255).astype(np.uint8)
        atlas[max(0, cy - ring_cell // 2):cy + ring_cell // 2,
              max(px0, cx - ring_cell // 2):cx + ring_cell // 2] = col
    hair_mm = 0.0 if args.no_hair else float(args.hair_mm)
    vpa = vpa + normals * (hair_mm / 1000.0 * hair_w)[:, None]
    print("hair verts %d / head %d, expand %.1f mm" % (int(hair.sum()), int(head.sum()), hair_mm))

    uv = np.zeros((len(vpa), 2), np.float64)
    uv[:, 0] = 0.5 * strip / total
    uv[:, 1] = 0.5
    uv[use, 0] = strip / total + u[use] * tex_w / total
    uv[use, 1] = v[use]
    uv[hair_tex, 0] = (strip + tex_w + 0.5 * strip) / total
    # 头发条渐变按两个因素取大者：越高越「实」，越靠后脑越「实」。
    # 只用高度会让后脑下半截（低于发际线）退回肤色，看起来像剃了个平头。
    span = max(head_h * 0.15, 1e-6)
    t_h = np.clip((hv[hair_tex] - hairline_h) / span, 0.0, 1.0)
    t_b = np.clip(-frontness[hair_tex], 0.0, 1.0)
    uv[hair_tex, 1] = 1.0 - np.maximum(t_h, t_b) * 0.55
    # 交界那一圈直接给纯发色，否则它们会采到渐变的肤色端，反而描出一圈浅色亮边
    if rim.any():
        # 图集导出给 glTF 时 v 会被翻一次（trimesh 的约定），所以这里要取发色那一端
        uv[rim, 1] = 0.96
    if len(ring_ids):
        uv[ring_ids, 0] = (px0 + ring_col[ring_ids]) / total
        uv[ring_ids, 1] = 1.0 - ring_row[ring_ids] / tex_h
    np.clip(uv, 0.0, 1.0, out=uv)

    mt = float(j3d["scale"])
    tex_path = HERE.parent / args.atlas
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(tex_path), atlas)
    uv_path = HERE.parent / args.out
    np.savez_compressed(uv_path, uv=uv.astype(np.float32),
                        head=use.astype(np.uint8), hair=hair.astype(np.uint8),
                        hair_w=hair_w.astype(np.float32),
                        faces=rig["faces"].astype(np.int32),
                        vertices=vpa.astype(np.float32), scale=np.float64(mt),
                        hair_bgr=hair_col.astype(np.float32))
    print("head verts %d / %d, uv -> %s, atlas -> %s" % (int(use.sum()), len(uv), uv_path, tex_path))

    # ---- 带头发体积的静止网格：Blender 那边按 vertices 建面，所以改这一份就等于换模型 ----
    if args.rig_out:
        raw = np.load(rig_path, allow_pickle=True)
        rest = raw["vertices"].astype(np.float64)
        rest_faces = raw["faces"].astype(np.int32)
        rest_n = np.asarray(trimesh.Trimesh(rest, rest_faces, process=False).vertex_normals)
        moved = rest + rest_n * (hair_mm / 1000.0 * hair_w)[:, None]
        out_path = Path(args.rig_out)
        if not out_path.is_absolute():
            out_path = HERE.parent / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path,
                            labels=raw["labels"], parents=raw["parents"],
                            heads=raw["heads"], tails=raw["tails"],
                            vertices=moved.astype(np.float32),
                            faces=raw["faces"],
                            bone_indices=raw["bone_indices"], bone_weights=raw["bone_weights"],
                            hair=hair.astype(np.uint8), hair_mm=np.float64(hair_mm))
        dmax = float(np.linalg.norm(moved - rest, axis=1).max())
        print("rig -> %s (max move %.1f mm)" % (out_path, dmax * 1000.0))

    # ---- 静态预览 GLB（网格就是照片那帧的姿势，贴图直接能核） ----
    # COLMAP 世界是任意朝向、任意单位：把髋→头掰成 +Y、乘回米制、脚底落到 y=0
    hip_c = (dg["posed_heads"][dg["idx"]["upperleg01.L"]] + dg["posed_heads"][dg["idx"]["upperleg01.R"]]) / 2.0
    head_c = dg["posed_heads"][dg["idx"]["head"]]
    up = head_c - hip_c
    up /= np.linalg.norm(up)
    R = piou.rot_between(up, np.array([0.0, 1.0, 0.0]))
    # 再把朝向掰到 +Z：让预览相机一眼看到照片那面
    fwd = R @ (-cam["cams"][name][:3, 2])
    # 相机看的方向 fwd 的**反面**才是人脸超前 → 把 fwd 转到 -Z
    ang = float(np.pi - np.arctan2(fwd[0], fwd[2]))
    Ry = cv2.Rodrigues(np.array([0.0, 1.0, 0.0]) * ang)[0]
    vpa = (vpa @ R.T @ Ry.T) * mt
    vpa[:, 0] -= (vpa[:, 0].max() + vpa[:, 0].min()) / 2.0
    vpa[:, 2] -= (vpa[:, 2].max() + vpa[:, 2].min()) / 2.0
    vpa[:, 1] -= vpa[:, 1].min()
    from PIL import Image
    img = Image.fromarray(cv2.cvtColor(atlas, cv2.COLOR_BGR2RGB))
    from trimesh.visual.material import PBRMaterial
    mat = PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=0.85,
                      baseColorFactor=[255, 255, 255, 255])
    tm = trimesh.Trimesh(vpa, rig["faces"], process=False,
                         visual=trimesh.visual.TextureVisuals(uv=uv, material=mat))
    # glb 里没有 NORMAL 时 three 会按无光照渲染成黑块，显式塞一份
    tm.vertex_normals = np.asarray(
        trimesh.Trimesh(vpa, rig["faces"], process=False).vertex_normals, dtype=np.float64)
    out_glb = HERE.parent / args.preview
    tm.export(str(out_glb))
    print("preview -> %s (%.2f MB)" % (out_glb, out_glb.stat().st_size / 1e6))

    # ---- 调试图：把 UV 采到的颜色画回顶点，只看脸贴得准不准 ----
    dbg = np.zeros((h, w, 3), np.uint8)
    idx = np.round(np.stack([u * w, v * h], axis=1)).astype(np.int32)
    ok = use & (idx[:, 0] >= 0) & (idx[:, 0] < w) & (idx[:, 1] >= 0) & (idx[:, 1] < h)
    dbg[idx[ok, 1], idx[ok, 0]] = photo[idx[ok, 1], idx[ok, 0]]
    cv2.imwrite(str(HERE.parent / ".tmp" / "face-uv-check.png"), dbg)


if __name__ == "__main__":
    main()
