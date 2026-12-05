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
    clean = np.where((mask > 127)[:, :, None], photo, bg)

    tex_w = int(args.tex_width)
    tex_h = int(round(h / w * tex_w))
    if tex_h % 2:
        tex_h += 1
    strip = int(args.strip)
    photo_small = cv2.resize(clean, (tex_w, tex_h), interpolation=cv2.INTER_AREA)
    atlas = np.zeros((tex_h, tex_w + strip, 3), np.uint8)
    atlas[:, :] = skin.astype(np.uint8)
    atlas[:, strip:] = photo_small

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
        s = ne / nd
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
    use = head & facing & np.isfinite(u) & np.isfinite(v)
    uv = np.zeros((len(vpa), 2), np.float64)
    uv[:, 0] = 0.5 * strip / (tex_w + strip)
    uv[:, 1] = 0.5
    uv[use, 0] = strip / (tex_w + strip) + u[use] * tex_w / (tex_w + strip)
    uv[use, 1] = v[use]
    np.clip(uv, 0.0, 1.0, out=uv)

    mt = float(j3d["scale"])
    tex_path = HERE.parent / args.atlas
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(tex_path), atlas)
    uv_path = HERE.parent / args.out
    np.savez_compressed(uv_path, uv=uv.astype(np.float32),
                        head=use.astype(np.uint8), faces=rig["faces"].astype(np.int32),
                        vertices=vpa.astype(np.float32), scale=np.float64(mt))
    print("head verts %d / %d, uv -> %s, atlas -> %s" % (int(use.sum()), len(uv), uv_path, tex_path))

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
