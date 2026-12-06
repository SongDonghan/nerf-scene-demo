"""从「绕头旋转」的视频重建一颗头：COLMAP 稠密点云 -> Poisson 网格 -> UV -> 多视角烘焙贴图。

前置（scripts/head-frames.py 抽帧后跑 COLMAP）：
  colmap feature_extractor / exhaustive_matcher / mapper  -> sparse
  colmap image_undistorter / patch_match_stereo / stereo_fusion -> dense/fused.ply

用法：
  .venv/Scripts/python.exe scripts/head-build.py --dense data/ns/head1/dense/fused.ply \
      --model data/ns/head1/colmap/model-txt --images data/ns/head1/dense/images \
      --out data/anny/head1/head.glb --atlas data/anny/head1/head.png

产物：带 UV 与贴图的 GLB（Y 轴朝上、单位米、居中落地），以及图集 PNG。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read_model_txt(model_dir: Path):
    """读 COLMAP 的 TXT 模型，返回 (cameras, images)。"""
    cameras = {}
    lines = (model_dir / "cameras.txt").read_text(encoding="utf-8").splitlines()
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        cid, model, w, h = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        params = [float(v) for v in parts[4:]]
        cameras[cid] = {"model": model, "w": w, "h": h, "params": params}

    images = {}
    lines = (model_dir / "images.txt").read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        i += 1
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        qw, qx, qy, qz = [float(v) for v in parts[1:5]]
        tx, ty, tz = [float(v) for v in parts[5:8]]
        cid = int(parts[8])
        name = parts[9]
        images[name] = {"q": (qw, qx, qy, qz), "t": (tx, ty, tz), "cam": cid}
        i += 1  # 下一行是 2D 观测，跳过
    return cameras, images


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ])


def make_mesh(pcd_path: Path, depth: int, target_tris: int, margin: float):
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    print("dense points", len(pcd.points))
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    print("after outlier removal", len(pcd.points))

    aabb = pcd.get_axis_aligned_bounding_box()
    lo, hi = aabb.get_min_bound(), aabb.get_max_bound()
    size = hi - lo
    print("bbox size (m)", np.round(size, 3))

    # 掩膜是「人脸椭圆」放大出来的，背景墙/天花板仍然留了一部分点，
    # Poisson 会把它们和头发连成一片片薄翅。这里用迭代球裁把背景剔掉：
    # 从全体中位数出发，反复「以当前中心取 90 分位半径」，最后收敛到头的包围球。
    P = np.asarray(pcd.points)
    c = np.median(P, 0)
    rad = 1.0
    for _ in range(6):
        d = np.linalg.norm(P - c, axis=1)
        sel = d < rad
        c = P[sel].mean(0)
        rad = float(np.percentile(d[sel], 90)) * 1.15
    d = np.linalg.norm(P - c, axis=1)
    keep_sphere = d < rad
    print("sphere crop: %d / %d points (r %.2f)" % (int(keep_sphere.sum()), len(P), rad))
    pcd = pcd.select_by_index(np.nonzero(keep_sphere)[0])
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=size.max() * 0.03, max_nn=60))
    pcd.orient_normals_consistent_tangent_plane(30)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth, scale=1.05)
    dens = np.asarray(densities)
    keep = dens > np.quantile(dens, 0.01)
    mesh.remove_vertices_by_mask(~keep)
    mesh = mesh.crop(aabb.scale(1.0 + margin, aabb.get_center()))
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()

    # 只留最大的连通块（背景/衣服的碎块常被 Poisson 连成小岛）
    tri = mesh.cluster_connected_triangles()
    labels = np.asarray(tri[0])
    if len(labels):
        counts = np.bincount(labels)
        keep_label = int(np.argmax(counts))
        mesh.remove_triangles_by_mask(labels != keep_label)
        mesh.remove_unreferenced_vertices()

    # 扫描点云噪声大，Taubin 平滑一下再抽面（否则表面全是小疙瘩）
    mesh = mesh.filter_smooth_taubin(15)
    mesh.compute_vertex_normals()

    tris = len(mesh.triangles)
    if tris > target_tris:
        mesh = mesh.simplify_quadric_decimation(int(target_tris))
    mesh.compute_vertex_normals()

    # Poisson 偶尔给出「法线朝内」的壳：这时用带符号余弦烘焙会把背面颜色灌到正面，
    # 导出的 GLB 也会被正面剔除。用「顶点相对质心的朝外程度」投票判一次朝向。
    v = np.asarray(mesh.vertices)
    n = np.asarray(mesh.vertex_normals)
    score = float((((v - v.mean(0)) * n).sum(1)).mean())
    if score < 0:
        tri = np.asarray(mesh.triangles)[:, ::-1]
        mesh.triangles = o3d.utility.Vector3iVector(tri)
        mesh.compute_vertex_normals()
        print("flipped inward normals, score was", round(score, 4))
    print("mesh tris", len(mesh.triangles), "verts", len(mesh.vertices))
    return mesh


def unwrap(mesh: o3d.geometry.TriangleMesh, res: int):
    """盒式投影拆 UV，返回 (vmapping, indices, uvs)，语义与 xatlas 一致。"""
    import xatlas

    V = np.asarray(mesh.vertices, np.float64)
    F = np.asarray(mesh.triangles, np.int64)
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    axis = np.argmax(np.abs(n), axis=1)
    sign = np.sign(n[np.arange(len(F)), axis])
    tile = axis * 2 + (sign < 0).astype(int)

    order = {0: (1, 2), 1: (2, 0), 2: (0, 1)}
    uv = np.zeros((len(F), 3, 2), np.float64)
    cols, rows = 3, 2
    cw, ch = 1.0 / cols, 1.0 / rows
    pad = 0.01
    for t in range(6):
        a = t // 2
        s = -1.0 if t % 2 else 1.0
        m = tile == t
        if not m.any():
            continue
        u_ax, v_ax = order[a]
        pu = V[F[m]][:, :, u_ax] * s
        pv = V[F[m]][:, :, v_ax]
        u0, u1 = pu.min(), pu.max()
        v0, v1 = pv.min(), pv.max()
        cu, cv = (t % cols) * cw, (t // cols) * ch
        uv[m, :, 0] = cu + pad * cw + (pu - u0) / max(u1 - u0, 1e-9) * cw * (1 - 2 * pad)
        uv[m, :, 1] = cv + pad * ch + (pv - v0) / max(v1 - v0, 1e-9) * ch * (1 - 2 * pad)

    indices = np.arange(len(F) * 3, dtype=np.int64).reshape(-1, 3)
    vmapping = F.reshape(-1).astype(np.int64)
    return vmapping, indices, uv.reshape(-1, 2).astype(np.float32)


def rasterize_uv(uv, faces, res):
    """把每个 UV 三角形光栅化，返回 (tri_id, bary) 两张 res×res 的图。"""
    tri_id = np.full((res, res), -1, np.int32)
    bary = np.zeros((res, res, 3), np.float32)
    px = uv * res
    for fi in range(len(faces)):
        a, b, c = px[faces[fi, 0]], px[faces[fi, 1]], px[faces[fi, 2]]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        minx = max(int(np.floor(min(a[0], b[0], c[0]))) - 1, 0)
        maxx = min(int(np.ceil(max(a[0], b[0], c[0]))) + 1, res - 1)
        miny = max(int(np.floor(min(a[1], b[1], c[1]))) - 1, 0)
        maxy = min(int(np.ceil(max(a[1], b[1], c[1]))) + 1, res - 1)
        if minx > maxx or miny > maxy:
            continue
        xs, ys = np.meshgrid(np.arange(minx, maxx + 1), np.arange(miny, maxy + 1))
        X = xs + 0.5
        Y = ys + 0.5
        l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
        l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
        if not inside.any():
            continue
        yy, xx = np.nonzero(inside)
        tri_id[ys[yy, xx], xs[yy, xx]] = fi
        bary[ys[yy, xx], xs[yy, xx]] = np.stack([l1[yy, xx], l2[yy, xx], l3[yy, xx]], 1)
    return tri_id, bary


def project(pts, cam, img_w, img_h):
    """COLMAP 相机：world -> pixel。返回 (uv, depth)。"""
    R = qvec2rotmat(cam["q"])
    t = np.asarray(cam["t"], np.float64)
    pc = pts @ R.T + t[None, :]
    depth = pc[:, 2]
    m = cam["params"]
    if cam["model"] in ("PINHOLE", "OPENCV"):
        fx, fy, cx, cy = m[0], m[1], m[2], m[3]
    elif cam["model"] == "SIMPLE_RADIAL":
        fx, fy, cx, cy = m[0], m[0], m[1], m[2]
    else:
        raise SystemExit("不支持的相机模型 %s" % cam["model"])
    ok = depth > 1e-6
    pu = np.zeros(len(pts))
    pv = np.zeros(len(pts))
    pu[ok] = fx * pc[ok, 0] / pc[ok, 2] + cx
    pv[ok] = fy * pc[ok, 1] / pc[ok, 2] + cy
    return np.stack([pu, pv], 1), depth



def bake_vertex_colors(verts, normals, cams, images, images_dir, max_views):
    """逐顶点烘焙颜色：不依赖 UV，不会有接缝/碎岛问题。返回 (n,3) 的 uint8 RGB 与覆盖计数。"""
    names = sorted(images.keys())
    if len(names) > max_views:
        step = len(names) / max_views
        names = [names[int(i * step)] for i in range(max_views)]
    acc = np.zeros((len(verts), 3), np.float64)
    wsum = np.zeros(len(verts), np.float64)
    for name in names:
        img_path = images_dir / name
        if not img_path.exists():
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        cam = dict(images[name])
        cam.update(cams[cam["cam"]])
        uv_px, depth = project(verts, cam, w, h)
        R = qvec2rotmat(cam["q"])
        center = -R.T @ np.asarray(cam["t"])
        view = center[None, :] - verts
        view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-9)
        cosang = (normals * view).sum(1)
        ok = (depth > 0) & (uv_px[:, 0] >= 1) & (uv_px[:, 0] < w - 2) & (uv_px[:, 1] >= 1) & (uv_px[:, 1] < h - 2) & (cosang > 0.2)
        if not ok.any():
            continue
        sel = np.nonzero(ok)[0]
        xs = uv_px[sel, 0].astype(np.int32)
        ys = uv_px[sel, 1].astype(np.int32)
        # 3x3 均值，压一下 MVS 噪声
        patch = np.zeros((len(sel), 3), np.float64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                patch += bgr[ys + dy, xs + dx].astype(np.float64)
        patch /= 9.0
        wt = cosang[sel] ** 3
        acc[sel] += patch * wt[:, None]
        wsum[sel] += wt
    out = np.full((len(verts), 3), 180, np.uint8)
    got = wsum > 0
    # cv2 读进来是 BGR，这里转成 RGB 再交给 trimesh（否则脸的蓝红通道互换，皮肤发青）
    out[got] = np.clip(acc[got] / wsum[got, None], 0, 255).astype(np.uint8)[:, ::-1]
    print("vertex colors: covered %d / %d" % (int(got.sum()), len(verts)))
    return out, got

def fill_boundaries(tm, max_loop=4000):
    """把每条边界环用扇形封到环心。扫描数据在头发背面/嘴缝处常留洞，透空比平面更难看出戏。"""
    import open3d as o3d
    from collections import defaultdict
    faces = np.asarray(tm.triangles, np.int64)
    verts0 = np.asarray(tm.vertices, np.float64)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    cnt = {}
    for a, b in edges:
        k = (int(a), int(b)) if a < b else (int(b), int(a))
        cnt[k] = cnt.get(k, 0) + 1
    adj = defaultdict(list)
    for (a, b), c in cnt.items():
        if c == 1:
            adj[a].append(b)
            adj[b].append(a)
    V = [v for v in verts0]
    F = [list(f) for f in faces]
    seen, loops = set(), 0
    for start in list(adj.keys()):
        if start in seen or not adj[start]:
            continue
        loop, cur = [start], start
        seen.add(start)
        while True:
            cand = [x for x in adj[cur] if x not in seen]
            if not cand:
                break
            cur = cand[0]
            seen.add(cur)
            loop.append(cur)
        if len(loop) < 3 or len(loop) > max_loop:
            continue
        loops += 1
        ci = len(V)
        V.append(np.mean([V[i] for i in loop], axis=0))
        for i in range(len(loop)):
            F.append([loop[i], loop[(i + 1) % len(loop)], ci])
    print("fill_boundaries: %d loops, verts %d -> %d" % (loops, len(tm.vertices), len(V)))
    out = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, np.float64)),
                                    o3d.utility.Vector3iVector(np.asarray(F, np.int32)))
    out.remove_degenerate_triangles()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="data/ns/head1/dense/fused.ply")
    ap.add_argument("--model", default="data/ns/head1/colmap/model-txt")
    ap.add_argument("--images", default="data/ns/head1/dense/images", help="已去畸变的图片目录")
    ap.add_argument("--masks", default="")
    ap.add_argument("--out", default="data/anny/head1/head.glb")
    ap.add_argument("--atlas", default="data/anny/head1/head.png")
    ap.add_argument("--poisson-depth", type=int, default=9)
    ap.add_argument("--target-tris", type=int, default=60000)
    ap.add_argument("--tex", type=int, default=2048)
    ap.add_argument("--margin", type=float, default=0.06)
    ap.add_argument("--max-views", type=int, default=48)
    ap.add_argument("--vertex-color", action="store_true", help="逐顶点烘焙颜色（默认），不做 UV 贴图")
    ap.add_argument("--texture", action="store_true", help="改用 UV 贴图模式")
    args = ap.parse_args()

    dense = ROOT / args.dense
    mesh = make_mesh(dense, args.poisson_depth, args.target_tris, args.margin)
    # 先补边界洞再烘焙：补出来的环心顶点也能拿到投影颜色
    mesh = fill_boundaries(mesh)
    mesh.compute_vertex_normals()

    # 烘焙必须用 COLMAP 原始坐标系（相机位姿在那一套里），导出时再翻成 Y 上
    verts_orig = np.asarray(mesh.vertices, np.float64)
    normals = np.asarray(mesh.vertex_normals, np.float64)

    cams, images = read_model_txt(ROOT / args.model)
    if not args.texture:
        # 逐顶点颜色：糙一点但没有接缝，扫描网格上比 UV 贴图稳
        rgb, got = bake_vertex_colors(verts_orig, normals, cams, images, ROOT / args.images, args.max_views)
        c = (verts_orig.max(0) + verts_orig.min(0)) * 0.5
        verts = (verts_orig - c) * np.array([1.0, -1.0, -1.0])
        y_shift = float(verts[:, 1].min())
        verts[:, 1] -= y_shift
        import trimesh
        vcol = np.hstack([rgb, np.full((len(rgb), 1), 255, np.uint8)])
        # 存一份顶点色 sidecar：从 GLB 反读时 trimesh 会走 TextureVisuals 分支，颜色拿不到
        np.save(str(ROOT / args.out).replace(".glb", ".colors.npy"), vcol)
        tm = trimesh.Trimesh(verts, np.asarray(mesh.triangles), process=False, vertex_colors=vcol)
        # 扫描网格的三角形朝向不保证一致，双面渲染避免侧面整块被剔除
        from trimesh.visual.material import PBRMaterial
        tm.visual.material = PBRMaterial(baseColorFactor=[255, 255, 255, 255],
                                         metallicFactor=0.0, roughnessFactor=0.9, doubleSided=True)
        out = ROOT / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        tm.export(out)
        print("wrote", out, "verts", len(tm.vertices), "faces", len(tm.faces))
        (ROOT / args.out).with_suffix(".json").write_text(
            json.dumps({"verts": int(len(tm.vertices)), "faces": int(len(tm.faces)),
                        "mode": "vertex-color", "covered": int(got.sum()),
                        "center": np.round(c, 6).tolist(), "y_shift": y_shift,
                        "bbox_m": np.round(verts.max(0) - verts.min(0), 3).tolist()},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        return

    vmapping, indices, uvs = unwrap(mesh, args.tex)
    v2 = verts_orig[vmapping]
    n2 = normals[vmapping]
    tri_id, bary = rasterize_uv(uvs.astype(np.float64), indices, args.tex)
    cover = tri_id >= 0
    print("uv texels", int(cover.sum()), "/", args.tex ** 2)

    # 导出用坐标：居中、Y 上、落地（COLMAP 的 y 轴朝下）
    c = (verts_orig.max(0) + verts_orig.min(0)) * 0.5
    verts = (verts_orig - c) * np.array([1.0, -1.0, -1.0])
    verts[:, 1] -= verts[:, 1].min() - 0.0

    # 每个纹素的三维位置与法线
    pos = np.zeros((args.tex, args.tex, 3))
    nrm = np.zeros((args.tex, args.tex, 3))
    flat_tri = tri_id[cover]
    flat_bary = bary[cover]
    tri_pts = v2[indices[flat_tri]]              # (n, 3, 3)
    tri_nrm = n2[indices[flat_tri]]
    pos[cover] = np.einsum("nk,nkc->nc", flat_bary, tri_pts)
    nrm[cover] = np.einsum("nk,nkc->nc", flat_bary, tri_nrm)
    pos_flat = pos[cover]
    nrm_flat = nrm[cover]

    names = sorted(images.keys())
    if len(names) > args.max_views:
        step = len(names) / args.max_views
        names = [names[int(i * step)] for i in range(args.max_views)]

    acc = np.zeros((len(pos_flat), 3), np.float64)
    wsum = np.zeros(len(pos_flat), np.float64)
    tried = 0
    for name in names:
        img_path = ROOT / args.images / name
        if not img_path.exists():
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        cam = dict(images[name])
        cam.update(cams[cam["cam"]])
        cam["w"], cam["h"] = w, h
        uv_px, depth = project(pos_flat, cam, w, h)
        # 朝相机才采（点法线与视线夹角 < 75°）
        R = qvec2rotmat(cam["q"])
        center = -R.T @ np.asarray(cam["t"])
        view = center[None, :] - pos_flat
        view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-9)
        # 必须带符号：绝对值会让「背对相机的点也参与平均」，把后脑的颜色灌到正脸
        cosang = (nrm_flat * view).sum(1)
        idx_ok = (depth > 0) & (uv_px[:, 0] >= 0) & (uv_px[:, 0] < w - 1) & (uv_px[:, 1] >= 0) & (uv_px[:, 1] < h - 1) & (cosang > 0.25)
        if not idx_ok.any():
            continue
        sel = np.nonzero(idx_ok)[0]
        xs = uv_px[sel, 0].astype(np.int32)
        ys = uv_px[sel, 1].astype(np.int32)
        col = bgr[ys, xs].astype(np.float64)
        wt = cosang[sel] ** 2
        acc[sel] += col * wt[:, None]
        wsum[sel] += wt
        tried += 1
        if len(sel):
            print("  view %s: %d texels" % (name, len(sel)))
    print("views used", tried)

    atlas = np.zeros((args.tex, args.tex, 3), np.uint8)
    okc = wsum > 0
    colimg = np.zeros((len(pos_flat), 3), np.uint8)
    colimg[okc] = np.clip(acc[okc] / wsum[okc, None], 0, 255).astype(np.uint8)
    tmp = np.zeros((args.tex, args.tex, 3), np.uint8)
    tmp[cover] = colimg
    atlas[:] = tmp
    if (~okc).any():
        holes = np.zeros((args.tex, args.tex), np.uint8)
        holes[cover] = (~okc).astype(np.uint8) * 255
        atlas = cv2.inpaint(atlas, holes, 5, cv2.INPAINT_TELEA)
    atlas_path = ROOT / args.atlas
    atlas_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(atlas_path), atlas)
    print("atlas ->", atlas_path, "uncovered", int((~okc).sum()))

    exp_verts = verts[vmapping]
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from PIL import Image
    # trimesh 传给 baseColorTexture 的必须是图像对象；给路径字符串不会被打进 GLB（导出后 images 为空）
    mat = PBRMaterial(baseColorTexture=Image.open(atlas_path), metallicFactor=0.0, roughnessFactor=0.85,
                      doubleSided=True)
    tm = trimesh.Trimesh(exp_verts, indices, process=False,
                         visual=trimesh.visual.TextureVisuals(uv=uvs, material=mat))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    tm.export(out)
    print("wrote", out, "verts", len(tm.vertices), "faces", len(tm.faces))
    (ROOT / args.out).with_suffix(".json").write_text(
        json.dumps({"verts": int(len(tm.vertices)), "faces": int(len(tm.faces)),
                    "texels": int(cover.sum()), "uncovered": int((~okc).sum()),
                    "views": tried, "bbox_m": np.round(verts.max(0) - verts.min(0), 3).tolist()},
                   ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
