#!/usr/bin/env python
"""把重建头（head.glb）对齐到 Anny 骨架：用「左右眼 + 鼻子 + 嘴角」五个特征点多视角三角化，
求一个相似变换（缩放 + 旋转 + 平移），把头的坐标系换成 Anny 的坐标系。

前五点是 YuNet 的输出顺序：右眼、左眼、鼻尖、右嘴角、左嘴角（都是被摄者的左右）。

用法：
  .venv/Scripts/python.exe scripts/head-fit.py \
      --head data/anny/head1/head.glb \
      --model data/ns/head1s/dense/model-txt --images data/ns/head1s/dense/images \
      --rig data/anny/person2/rig.npz \
      --out data/anny/head1/head-anat.glb --preview data/anny/head1/preview-fit.glb
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_head_build():
    spec = importlib.util.spec_from_file_location("head_build", HERE / "head-build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def detect_points(img_path: Path, detector, size):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    h, w = img.shape[:2]
    if (w, h) != size:
        img = cv2.resize(img, size)
    detector.setInputSize((size[0], size[1]))
    _, faces = detector.detect(img)
    if faces is None or len(faces) == 0:
        return None
    f = faces[np.argmax(faces[:, -1])]
    return f[4:14].reshape(5, 2).astype(np.float64)


def triangulate(obs):
    """obs: [(u, v, P 3x4), ...] -> 三维点（DLT）。"""
    A = []
    for u, v, P in obs:
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    A = np.asarray(A)
    _, _, vt = np.linalg.svd(A)
    X = vt[-1]
    X = X[:3] / X[3]
    return X



def umeyama(src, dst, with_scale=True):
    """最小二乘相似变换（s, R, t），src -> dst。"""
    mu_s = src.mean(0)
    mu_d = dst.mean(0)
    a = src - mu_s
    b = dst - mu_d
    cov = b.T @ a / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = (D * np.diag(S)).sum() / (a ** 2).sum(1).mean() if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def refine_icp(src, dst, s, R, t, iters=12, trim=0.7):
    """用最近邻对应 + Umeyama 迭代，把重建头贴到 Anny 头上（允许缩放）。"""
    from scipy.spatial import cKDTree
    tree = cKDTree(dst)
    for i in range(iters):
        cur = s * src @ R.T + t
        dist, idx = tree.query(cur)
        thr = np.quantile(dist, trim)
        m = dist <= thr
        s, R, t = umeyama(src[m], dst[idx[m]], with_scale=True)
    cur = s * src @ R.T + t
    print("icp: median dist %.4f m, inlier %.0f%%" % (float(np.median(tree.query(cur)[0])), 100 * trim))
    return s, R, t

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="data/anny/head1/head.glb")
    ap.add_argument("--model", default="data/ns/head1s/dense/model-txt")
    ap.add_argument("--images", default="data/ns/head1s/dense/images")
    ap.add_argument("--rig", default="data/anny/person2/rig.npz")
    ap.add_argument("--yunet", default="data/models/yunet.onnx")
    ap.add_argument("--out", default="data/anny/head1/head-anat.glb")
    ap.add_argument("--preview", default="data/anny/head1/preview-fit.glb")
    ap.add_argument("--report", default="data/anny/head1/head-fit.json")
    ap.add_argument("--inner", type=int, default=0,
                    help="1=用 Anny 头壳做内衬。大洞现在由圆顶封住（见补洞那段），内衬只剩兜底作用")
    ap.add_argument("--inner-scale", type=float, default=0.90, help="内衬相对扫描头包围盒的缩放（<1 保证在壳内）")
    args = ap.parse_args()
    args.inner = bool(args.inner)
    hb = load_head_build()
    cams, images = hb.read_model_txt(ROOT / args.model)
    detector = cv2.FaceDetectorYN.create(str(ROOT / args.yunet), "", (320, 320), 0.6, 0.3, 5000)

    # 每帧的相机矩阵 P = K [R|t]
    frames = []
    for name in sorted(images):
        p = ROOT / args.images / name
        if not p.is_file():
            continue
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        cam = dict(images[name])
        cam.update(cams[cam["cam"]])
        m = cam["params"]
        K = np.array([[m[0], 0, m[2]], [0, m[1], m[3]], [0, 0, 1]], np.float64)
        R = hb.qvec2rotmat(cam["q"])
        t = np.asarray(cam["t"], np.float64)
        P = K @ np.hstack([R, t[:, None]])
        frames.append((name, P, (w, h)))

    # 逐点三角化：先用全部帧，剔掉重投影误差大的，再解一次
    pts = np.zeros((5, 3))
    used = np.zeros(5, int)
    err = np.zeros(5)
    for k in range(5):
        obs = []
        for name, P, size in frames:
            xy = detect_points(ROOT / args.images / name, detector, size)
            if xy is None:
                continue
            obs.append((xy[k, 0], xy[k, 1], P))
        if len(obs) < 4:
            raise SystemExit(f"特征点 {k} 只有 {len(obs)} 个观测，没法三角化")
        X = triangulate(obs)
        for _ in range(3):
            e = []
            for u, v, P in obs:
                q = P @ np.append(X, 1.0)
                e.append(((q[0] / q[2] - u) ** 2 + (q[1] / q[2] - v) ** 2) ** 0.5)
            e = np.asarray(e)
            keep = e < max(np.percentile(e, 75), 2.0)
            if keep.sum() < 4:
                break
            X = triangulate([obs[i] for i in range(len(obs)) if keep[i]])
        pts[k] = X
        used[k] = len(obs)
        err[k] = float(np.median(e))
    print("landmarks", np.round(pts, 4).tolist())
    print("median reproj", np.round(err, 2).tolist(), "obs", used.tolist())

    # YuNet 顺序：右眼 左眼 鼻 右嘴角 左嘴角
    eR, eL, nose = pts[0], pts[1], pts[2]
    mR, mL = pts[3], pts[4]
    mouth = (mR + mL) / 2
    eye_mid = (eL + eR) / 2

    lf = eL - eR
    lf /= np.linalg.norm(lf)
    down = mouth - eye_mid
    down /= np.linalg.norm(down)
    front = np.cross(down, lf)
    front /= np.linalg.norm(front)
    up = np.cross(front, lf)
    up /= np.linalg.norm(up)
    R1 = np.stack([lf, up, front], axis=1)          # head1 的三个轴（列）

    # Anny：+x 是人物左侧，+z 朝上，脸朝 -y
    R2 = np.stack([np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, -1.0, 0])], axis=1)

    rig = np.load(ROOT / args.rig, allow_pickle=True)
    labels = [str(x) for x in rig["labels"]]
    heads = np.asarray(rig["heads"], np.float64)
    eL_a = heads[labels.index("eye.L")]
    eR_a = heads[labels.index("eye.R")]
    ipd_a = float(np.linalg.norm(eL_a - eR_a))
    ipd_h = float(np.linalg.norm(eL - eR))

    held = np.asarray(rig["vertices"], np.float64)
    bidx = np.asarray(rig["bone_indices"], np.int64)
    bwt = np.asarray(rig["bone_weights"], np.float64)
    head_i = labels.index("head")
    dom = bidx[np.arange(len(held)), np.argmax(bwt, axis=1)]
    crown_a = float(held[dom == head_i][:, 2].max())      # Anny 头顶 z
    eye_a_z = float((eL_a[2] + eR_a[2]) * 0.5)

    # 读重建头并换回 COLMAP 坐标系（head.glb 导出时做过 (v-c)*[1,-1,-1] 与 y 平移）
    import trimesh
    loaded = trimesh.load(ROOT / args.head, process=False)
    head = list(loaded.geometry.values())[0] if isinstance(loaded, trimesh.Scene) else loaded
    Vg = np.asarray(head.vertices, np.float64)
    meta = json.loads((ROOT / args.head).with_suffix(".json").read_text(encoding="utf-8"))
    c_c = np.asarray(meta["center"], np.float64)
    y_shift = float(meta["y_shift"])
    V = (Vg + np.array([0.0, y_shift, 0.0])) * np.array([1.0, -1.0, -1.0]) + c_c

    # head-build 用 trimesh.repair.fill_holes 把后脑那个几百条边的大洞糊成了一张平面扇形
    # （顶点度数几百的中心点 + 一圈射线），45° 看就是一把白折扇。这里把它删掉：
    # 度数异常高的顶点必然是这个扇形中心，删光它的面即可；洞由后面的 Anny 内衬顶住。
    _f0 = np.asarray(head.faces)
    _val = np.bincount(_f0.ravel(), minlength=len(V))
    _fan = np.where(_val > 120)[0]
    if len(_fan):
        _bad = np.isin(_f0, _fan).any(1)
        print("drop fan faces %d (center verts %s, valence %s)"
              % (int(_bad.sum()), _fan[:3].tolist(), _val[_fan[:3]].tolist()))
        head = trimesh.Trimesh(Vg, _f0[~_bad], process=False)

    # 缩放用「眼睛 → 头顶」的高度，而不是瞳距：五点的重投影误差 4–11 px，
    # 瞳距只有 0.67 个 COLMAP 单位，误差会被直接放大成整体大小偏差。
    up_h = float(np.max((V - eye_mid) @ up))
    s = (crown_a - eye_a_z) / up_h
    mid_a = (eL_a + eR_a) * 0.5
    R = R2 @ R1.T
    print("scale %.4f  (ipd %.4f -> %.4f, 参考)" % (s, ipd_h, ipd_a))
    print("check lf->", np.round(R @ np.stack([lf, up, front], 1), 3).tolist())

    # 先用特征点给一个初值，再用「重建头顶点 ↔ Anny 头顶点」的最近邻 + Umeyama 迭代精修：
    # 五个特征点的重投影误差 4–11 px，单靠它们定尺度会偏 30% 以上（头部宽高比明显不对）。
    src = V
    dst = held[dom == head_i] + 0.0
    s0, R0, t0 = s, R, mid_a - s * (R @ eye_mid)
    s, R, t = refine_icp(src, dst, s0, R0, t0)
    Vt = s * V @ R.T + t
    print("refined scale %.4f" % s)

    # 裁掉脖子以下（扫描时连肩膀、T 恤一起重建了）：留到眼睛下方 16 cm
    z_cut = eye_a_z - 0.16
    faces = np.asarray(head.faces)
    keep_v = Vt[:, 2] > z_cut
    keep_f = keep_v[faces].all(1)
    used_v = np.zeros(len(Vt), bool)
    used_v[faces[keep_f].ravel()] = True
    remap = np.full(len(Vt), -1, np.int64)
    remap[used_v] = np.arange(int(used_v.sum()))
    Vt = Vt[used_v]
    faces = remap[faces[keep_f]]
    print("crop: faces %d -> %d (z_cut %.3f)" % (int(keep_f.sum()), len(faces), z_cut))
    col_path = Path(str(ROOT / args.head).replace(".glb", ".colors.npy"))
    if col_path.exists():
        vcol = np.load(col_path)
    else:
        vis = head.visual
        try:
            vcol = np.asarray(vis.vertex_colors)
        except Exception:
            vcol = np.zeros((0, 4), np.uint8)
    if vcol.ndim != 2 or len(vcol) != len(V):
        print("warning: 顶点色数量对不上，退回灰模", vcol.shape, len(V))
        vcol = np.tile([200, 190, 180, 255], (len(V), 1)).astype(np.uint8)
    vcol = vcol[used_v]
    out = trimesh.Trimesh(Vt, faces, process=False, vertex_colors=vcol)

    import open3d as o3d
    _m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(out.vertices),
                                   o3d.utility.Vector3iVector(out.faces))
    _m = _m.filter_smooth_laplacian(12)
    out = trimesh.Trimesh(np.asarray(_m.vertices), np.asarray(_m.triangles), process=False,
                          vertex_colors=out.visual.vertex_colors)
    # 只留最大连通块，去掉扫描噪声留下的浮空碎块
    try:
        parts = out.split(only_watertight=False)
        if len(parts) > 1:
            parts.sort(key=lambda m: len(m.faces), reverse=True)
            print("碎块 %d 个，保留最大（%d 面），丢弃 %d 面"
                  % (len(parts), len(parts[0].faces), sum(len(p.faces) for p in parts[1:])))
            keep = parts[0]
            vmap = np.zeros(len(out.vertices), np.int64)
            used = np.unique(keep.faces)
            vmap[used] = np.arange(len(used))
            out = trimesh.Trimesh(out.vertices[used], vmap[keep.faces], process=False,
                                  vertex_colors=vcol[used])
    except Exception as ex:
        print("连通块拆分失败（忽略）", ex)

    # 三角形朝向交给 Blender 的 Recalculate Outside；用「离质心远近」投票在这颗头上
    # 会把后脑的头发壳翻成碎片（试过，更糟）。预览里靠 viewer 设 DoubleSide。
    # 不要给顶点色的网格挂 PBRMaterial：trimesh 会把它变成 TextureVisuals，
    # 导出时 COLOR_0 直接丢掉（渲出来一片灰）。双面性交给 Blender/three 的材质默认值处理。
    # 补洞：MVS 没数据的地方（头发背面、嘴缝）Poisson 会留边界环，
    # 这里把每条边界环用「扇形到环心」封上，代价是补出来的面是平的，但比透空好看。
    import collections
    from collections import defaultdict
    edges = np.vstack([out.faces[:, [0, 1]], out.faces[:, [1, 2]], out.faces[:, [2, 0]]])
    cnt = {}
    for a, b in edges:
        k = (int(a), int(b)) if a < b else (int(b), int(a))
        cnt[k] = cnt.get(k, 0) + 1
    nxt = defaultdict(list)
    for (a, b), c in cnt.items():
        if c == 1:
            nxt[a].append(b)
            nxt[b].append(a)
    V2 = [v for v in out.vertices]
    F2 = [list(f) for f in out.faces]
    _cols = np.asarray(out.visual.vertex_colors)
    C2 = [tuple(c) for c in _cols]
    _med_col = tuple(np.median(_cols, axis=0)) if len(_cols) else (200, 190, 180, 255)
    _centroid = np.mean(np.asarray(out.vertices, np.float64), axis=0)
    seen = set()
    loops = domes = 0
    for start in list(nxt.keys()):
        if start in seen or not nxt[start]:
            continue
        loop = [start]
        seen.add(start)
        cur = start
        while True:
            cand = [x for x in nxt[cur] if x not in seen]
            if not cand:
                break
            cur = cand[0]
            seen.add(cur)
            loop.append(cur)
        if len(loop) < 3:
            continue
        # 环平面法线 + 半径：足够判断这是「头顶/后脑的开口」还是「脖子裁切面」
        P = np.asarray([V2[i] for i in loop], np.float64)
        c = P.mean(axis=0)
        _u, _s, _vt = np.linalg.svd(P - c, full_matrices=False)
        n = _vt[-1]
        if float(np.dot(n, c - _centroid)) < 0:
            n = -n
        Rl = float(np.mean(np.linalg.norm(P - c, axis=1)))
        # 大洞（后脑/头顶整片，几百条边）以前是 skip 掉交给内衬，内衬只盖后脑，
        # 于是头顶露一个坑（用户报的「脑袋有个大坑」）。这里改成鼓一个圆顶：
        # 沿法线收三圈 0.78/0.52/0.24，抬高 h = H*sqrt(1-s^2)，H = 0.62R，
        # 收出来的是圆头后脑勺，不是白折扇。朝下的环（脖子裁切）仍然平面封。
        if len(loop) >= 24 and float(n[2]) > -0.35:
            domes += 1
            H = 0.52 * Rl
            _lcols = np.asarray([C2[i] for i in loop], np.float64)
            # 破口边缘一半是皮肤色、一半是头发色，直接沿用会在后脑铺出斑块；
            # 越靠近圆顶中心越往「头发色」（环上最暗的 40% 的中位色）过渡。
            _lum = _lcols[:, :3].mean(1)
            _hair = np.median(_lcols[_lum <= np.quantile(_lum, 0.4)], axis=0)
            # 破口边缘是锯齿状的扫描边界，按比例缩放会把这串锯齿复制到每一圈上，
            # 圆顶就成了一条条放射状褶皱（看起来像顶了个网状帽）。先沿环做两遍低通，
            # 拿到光滑的椭圆边界再把半径归一到原均值，圆顶才是顺的。
            n0 = len(loop)
            K = 6
            Ps = P.copy()
            for _pass in range(2):
                acc = np.zeros_like(Ps)
                for d in range(-K, K + 1):
                    acc += np.roll(Ps, d, axis=0)
                Ps = acc / float(2 * K + 1)
            Rs = float(np.mean(np.linalg.norm(Ps - c, axis=1)))
            if Rs > 1e-6:
                Ps = c + (Ps - c) * (Rl / Rs)
            rings = []
            for sc in (0.88, 0.74, 0.58, 0.42, 0.26, 0.10):
                ring = []
                w = min(1.0, 0.55 + (0.88 - sc) * 1.1)
                for k in range(n0):
                    V2.append(c + (Ps[k] - c) * sc + n * (H * np.sqrt(max(0.0, 1.0 - sc * sc))))
                    C2.append(tuple((_lcols[k] * (1 - w) + _hair * w).astype(np.uint8)))
                    ring.append(len(V2) - 1)
                rings.append(ring)
            top = len(V2)
            V2.append(c + n * H)
            C2.append(tuple(np.mean(np.asarray(_lcols, np.float64), axis=0).astype(np.uint8)))
            for i in range(n0):
                j = (i + 1) % n0
                F2.append([loop[i], loop[j], rings[0][j]])
                F2.append([loop[i], rings[0][j], rings[0][i]])
            for r in range(len(rings) - 1):
                for i in range(n0):
                    j = (i + 1) % n0
                    F2.append([rings[r][i], rings[r][j], rings[r + 1][j]])
                    F2.append([rings[r][i], rings[r + 1][j], rings[r + 1][i]])
            for i in range(n0):
                j = (i + 1) % n0
                F2.append([rings[-1][i], rings[-1][j], top])
            continue
        loops += 1
        c = np.mean([V2[i] for i in loop], axis=0)
        ci = len(V2)
        V2.append(c)
        C2.append(_med_col)
        for i in range(len(loop)):
            F2.append([loop[i], loop[(i + 1) % len(loop)], ci])
    print("boundary loops filled: %d (dome %d), verts %d -> %d, faces -> %d"
          % (loops, domes, len(out.vertices), len(V2), len(F2)))
    # 重建 Trimesh 时一定要带上顶点色：这一步之前会把 COLOR_0 丢掉，
    # 导出的头在 GUI 里变成灰色石膏像（皮肤、头发颜色全没）。
    out = trimesh.Trimesh(np.asarray(V2, np.float64), np.asarray(F2, np.int64), process=False,
                          vertex_colors=np.asarray(C2, np.uint8))

    # 补小洞：嘴缝、下巴底下这些地方 MVS 没数据，Poisson 出来的壳是漏的
    try:
        import trimesh.repair as _rep
        before = len(out.faces)
        _rep.fill_holes(out, length=0.03)  # noqa: 只补很小的洞
        print("补洞 faces %d -> %d" % (before, len(out.faces)))
    except Exception as ex:
        print("补洞失败（忽略）", ex)

    # 内衬：扫描头后脑是薄壳（Poisson 只看到一侧，背面没数据，补洞只能拿平面糊），
    # 45° 一看就是个洞。拿 Anny 自己的头壳缩一点塞进去顶住 —— 扫描壳完好的地方它在里面看不见，
    # 破洞的地方透出来就是一张圆头的后脑皮，比白折扇强得多。
    bV = np.asarray(rig["vertices"], np.float64)
    bF = np.asarray(rig["faces"], np.int64)
    is_head_v = dom == head_i
    inner = None
    if args.inner:
        hv = bV[is_head_v]
        # 面是全局顶点索引，取完子集必须重编号，否则后面按面掩码会越界
        hidx = np.full(len(bV), -1, np.int64)
        hidx[is_head_v] = np.arange(int(is_head_v.sum()))
        hf = hidx[bF[is_head_v[bF].all(1)]]
        # 单纯整体缩放不行：Anny 的头比扫描头圆，缩到 0.975 还会把脸包住。
        # 按扫描头的包围盒把内衬逐轴压到里面（留 7% 余量），再对齐中心。
        lo_a, hi_a = hv.min(0), hv.max(0)
        lo_s, hi_s = Vt.min(0), Vt.max(0)
        k = (hi_s - lo_s) / np.maximum(hi_a - lo_a, 1e-6) * args.inner_scale
        hv = (hv - (lo_a + hi_a) / 2) * k + (lo_s + hi_s) / 2
        # 只留后脑：内衬是给后脑的破洞兜底的，前脸必须完全用扫描头（Anny 的脸更凸，
        # 整颗塞进去会在额头上冒出来）。Anny 脸朝 -y，所以留 y > 中线的半边。
        y_mid = hv[:, 1].mean()
        fc = hv[hf].mean(1)
        # 按面法线挑：只留下朝后的面（n·+y > 0.15）。按 y 中位数切会在两耳留一圈阶梯，
        # 而且耳朵会被切一半；用法线挑干净得多。
        tri = hv[hf]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)
        keep_f = (fn[:, 1] > 0.15) & (fc[:, 1] > y_mid)
        # 只留头，不要脖子（脖子由扫描头和身体接）
        keep = hv[:, 2] > z_cut
        ff = keep_f & keep[hf].all(1)
        vv = np.zeros(len(hv), bool)
        vv[hf[ff].ravel()] = True
        rmap = np.full(len(hv), -1, np.int64)
        rmap[vv] = np.arange(int(vv.sum()))
        hv, hf = hv[vv], rmap[hf[ff]]
        # 颜色：发际线以上给扫描头自己的发色，以下给肤色（跟扫描头的观感对上）
        lum = np.asarray(vcol[:, :3], np.float64).mean(1)
        dark = lum < np.percentile(lum, 25)
        hair_c = np.median(np.asarray(vcol[dark, :3], np.float64), axis=0) if dark.any() else np.array([70, 66, 60])
        skin_c = np.median(np.asarray(vcol[~dark, :3], np.float64), axis=0)
        # 头发：扫描头那批暗像素的中位色再压暗一点，不然内衬在后脑显成一块亮肤色
        hair_c = np.clip(hair_c * 0.75, 0, 255)
        hair_z = eye_a_z - 0.01
        hc = np.where((hv[:, 2] > hair_z)[:, None], hair_c[None, :], skin_c[None, :])
        hc = np.hstack([np.clip(hc, 0, 255), np.full((len(hv), 1), 255)]).astype(np.uint8)
        inner = trimesh.Trimesh(hv, hf, process=False, vertex_colors=hc)
        print("inner head: verts %d faces %d scale %.3f" % (len(hv), len(hf), args.inner_scale))

    # glTF 约定 Y 上：写成 Y-up，Blender / three.js 各自导入后都会回到正确的 Z-up
    Ty = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], np.float64)
    out.apply_transform(Ty)
    o = ROOT / args.out
    o.parent.mkdir(parents=True, exist_ok=True)
    scene = trimesh.Scene()
    scene.add_geometry(out, node_name="head", geom_name="scan-head")
    if inner is not None:
        inner.apply_transform(Ty)
        scene.add_geometry(inner, node_name="inner", geom_name="anny-inner-head")
        scene.export(o)
    else:
        out.export(o)
    print("wrote", o)

    # 预览：Anny 身体 + 对齐后的头
    # 预览里要把 Anny 原来的头去掉，否则会和重建头叠在一起看不出对齐效果
    drop_f = is_head_v[bF].all(1)
    bF = bF[~drop_f]
    print("body faces %d -> %d (去掉 Anny 原头)" % (len(drop_f), len(bF)))
    body = trimesh.Trimesh(bV, bF, process=False)
    body.visual = trimesh.visual.ColorVisuals(body, vertex_colors=np.tile([200, 180, 170, 255], (len(body.vertices), 1)))
    # three.js 是 Y 上，Anny 的 rig 是 Z 上；预览时绕 X 转 -90°，正式 GLB 由 Blender 负责
    T = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], np.float64)
    pv = trimesh.Scene()
    pv.add_geometry(body, node_name="body", transform=T)
    pv.add_geometry(out, node_name="head", transform=T)
    pv.export(ROOT / args.preview)
    print("wrote", ROOT / args.preview)

    rep = {
        "scale": s, "ipd_head": ipd_h, "ipd_anny": ipd_a, "crown_anny": crown_a,
        "reproj": err.tolist(), "obs": used.tolist(),
        "landmarks_head": pts.tolist(),
        "head_bbox": (Vt.max(0) - Vt.min(0)).round(4).tolist(),
        "head_z": [float(Vt[:, 2].min()), float(Vt[:, 2].max())],
    }
    (ROOT / args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in rep.items()},
                     ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
