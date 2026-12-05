#!/usr/bin/env python
"""第 1 步（改）：用 3D 特征点 + 拉普拉斯（保细节）形变 Anny 的头。

上一版（person-head-fit.py）用「逐帧 2D 最近顶点投票 + 高斯 RBF」，扁平面渲染
证明五官被抹平：RBF 本质是低通，sigma 45 mm 等于在脸上做一次大范围平滑。

这一版改两件事：
1. 对应关系：先在**静止空间**里把每个 3D 特征点反变换成目标点（逐帧中位），
   再在 3D 里找最近的头部顶点（一次性、全局），不再逐帧 2D 投票；
2. 变形：拉普拉斯编辑（保局部细节）+ 位置约束，解一个稀疏最小二乘。

用法：
  .venv/Scripts/python.exe scripts/person-head-deform.py --out data/anny/person2/rig-lap.npz --json data/anny/person2/head-lap.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, vstack as sp_vstack
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def load_module(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


phf = load_module("phf", ROOT / "scripts" / "person-head-fit.py")
piou, ppf, psh = phf.piou, phf.ppf, phf.psh


def laplacian(verts, faces):
    """均匀（umbrella）拉普拉斯：L x = x_i - mean(x_j)，返回稀疏 (n,n)。"""
    n = len(verts)
    rows, cols = [], []
    for a, b, c in faces:
        for i, j in ((a, b), (b, a), (a, c), (c, a), (b, c), (c, b)):
            rows.append(i)
            cols.append(j)
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    data = np.ones(len(rows))
    A = coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    L = coo_matrix((np.ones(n), (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
    L = L - coo_matrix((1.0 / deg[cols], (rows, cols)), shape=(n, n)).tocsr()
    return L.tocsr()


def similarity_apply(X, s, R, t):
    return s * X @ R.T + t


def cloud_targets(data, cams, joints_static, kp_of, frames, rig, head, scale, yaw_of, lm3d):
    """把三角化的 3D 特征点点云对到静止网格的坐标系里。

    不能拿「逐帧摆姿后的头」反变换：align_to_mask 是按整身剪影对齐的，头会偏
    5 cm 上下（实测鼻尖差 227 mm/4.7 ≈ 48 mm），逐帧反变换会把这套偏差当形状。
    改成：用某一帧的相似变换当初值，在 3D 里跑带裁剪的相似 ICP，把点云整体
    对到静止头上；点云保持自身形状，不会被吸到 Anny 表面。
    """
    from scipy.spatial import cKDTree
    rest = rig["verts"]
    hv = rest[head]
    keys = [k for k in range(len(lm3d["points"])) if lm3d["ok"][k]]
    cloud = np.asarray([lm3d["points"][k] for k in keys], np.float64)

    name = frames[0]
    args = argparse.Namespace(yaw=float(yaw_of.get(name, 0.0)), jointfix=ppf.JOINTFIX_STRENGTH)
    P, mask, w, h, anchor, base = psh.frame_setup(data, cams, joints_static, kp_of, name, rig, args, scale)
    bbox = piou.bbox_of(mask)
    vpa = piou.align_to_mask(base, anchor, cams["cams"][name], cams["K"], bbox, iters=3)
    s, R, t = phf.umeyama(rest[head], vpa[head])
    s0, R0, t0 = 1.0 / s, R.T, -R.T @ t / s

    Z = similarity_apply(cloud, s0, R0, t0)
    tree = cKDTree(hv)
    report = []
    for it in range(40):
        d, j = tree.query(Z)
        keep = d < np.percentile(d, 80) if it < 20 else d < np.percentile(d, 95)
        s2, R2, t2 = phf.umeyama(Z[keep], hv[j][keep])
        Z = similarity_apply(Z, s2, R2, t2)
        s0, R0 = s2 * s0, R2 @ R0
        t0 = s2 * (R2 @ t0) + t2
        report.append(float(np.median(d) * 1000))
    d, _ = tree.query(Z)
    print("点云 ICP：中位距离 %.1f mm（初值 %.1f mm），缩放 %.3f" %
          (np.median(d) * 1000, report[0], s0))
    return {k: Z[i] for i, k in enumerate(keys)}


def affine_fit(rest, head, faces, idx_head, T, args):
    """用 12 个自由度（仿射）拟合整头的形变。

    拉普拉斯逐点编辑在这套低面数头的脸上会出褶子：454 个特征点挤在几百个顶点上，
    相邻锚点拉不同方向就皱。仿射是全局线性场，只会把脸「拉宽/拉长/错切」，
    天然平滑，正好对应比例表里那几项偏差（脸宽比、眼距、鼻长）。
    """
    hv = rest[idx_head]
    keys = list(T.keys())
    P = np.asarray([T[k] for k in keys])
    d2 = ((hv[None, :, :] - P[:, None, :]) ** 2).sum(-1)
    order_by_d = np.argsort(d2.min(axis=1))
    used = np.zeros(len(idx_head), bool)
    src, dst = [], []
    for ki in order_by_d:
        j = int(np.argmin(np.where(used, 1e18, d2[ki])))
        if d2[ki, j] > (0.06 ** 2):
            break
        used[j] = True
        src.append(hv[j])
        dst.append(P[ki])
    src = np.asarray(src)
    dst = np.asarray(dst)
    n = len(src)
    X = np.hstack([src, np.ones((n, 1))])          # (n,4)
    lam = args.affine_lam
    A = np.linalg.solve(X.T @ X + lam * np.eye(4), X.T @ dst + lam * np.vstack([np.eye(3), np.zeros((1, 3))]))
    M, b = A[:3].T, A[3]                    # dst ≈ src @ M.T + b
    # 位移只在头内生效，靠近脖子的顶点线性淡出，避免和肩颈撕开
    from scipy.spatial import cKDTree
    border = rest[~head]
    dist, _ = cKDTree(border).query(rest[idx_head])
    wgt = np.clip(dist / 0.05, 0.0, 1.0)
    delta = (rest[idx_head] @ M.T + b) - rest[idx_head]
    out = rest.copy()
    out[idx_head] = rest[idx_head] + args.strength * wgt[:, None] * delta
    move = np.linalg.norm(out[idx_head] - rest[idx_head], axis=1)
    print("仿射：对应点 %d，位移中位 %.1f mm / 最大 %.1f mm" %
          (n, np.median(move) * 1000, move.max() * 1000))
    return {"verts": out, "M": M, "b": b,
            "move_median_mm": float(np.median(move) * 1000),
            "move_max_mm": float(move.max() * 1000)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "ns" / "person2"))
    ap.add_argument("--rig", default=str(ROOT / "data" / "anny" / "person2" / "rig-head.npz"))
    ap.add_argument("--landmarks", default=str(ROOT / "data" / "anny" / "face-landmarks3d.json"))
    ap.add_argument("--photo-landmarks", default=str(ROOT / "data" / "ns" / "person2" / "face-landmarks.json"))
    ap.add_argument("--iou-json", default=str(ROOT / "data" / "anny" / "iou-person2.json"))
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--yaw-max", type=float, default=12.0)
    ap.add_argument("--w-lap", type=float, default=1.0)
    ap.add_argument("--w-pos", type=float, default=6.0)
    ap.add_argument("--w-border", type=float, default=30.0)
    ap.add_argument("--w-pull", type=float, default=0.02, help="让所有头顶点轻微向目标靠的弱约束权重")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--max-step", type=float, default=0.012, help="每轮每个锚点最多移动多少米")
    ap.add_argument("--mode", choices=("lap", "affine"), default="lap")
    ap.add_argument("--affine-lam", type=float, default=0.15, help="affine 模式向恒等回归的阻尼")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    data = Path(args.data)
    rig = piou.load_rig(Path(args.rig))
    rest = rig["verts"].copy()
    faces = rig["faces"]
    head = phf.head_verts(rig)
    print("头顶点 %d / %d" % (head.sum(), len(rest)))

    cams = piou.load_cameras(data / "transforms.json")
    jd = json.loads((data / "joints3d.json").read_text(encoding="utf-8"))
    scale = float(jd["scale"])
    joints_static = {k: np.asarray(v, np.float64) / scale for k, v in jd["joints"].items()}
    order, kps = ppf.load_keypoints(data / "keypoints.json")
    kp_of = dict(zip(order, kps))
    prev = json.loads(Path(args.iou_json).read_text(encoding="utf-8"))
    yaw_of = dict(zip(order, prev.get("yaw_deg") or [0.0] * len(order)))
    lm3d = json.loads(Path(args.landmarks).read_text(encoding="utf-8"))
    pl = json.loads(Path(args.photo_landmarks).read_text(encoding="utf-8"))
    by_file = {f["file"]: np.asarray(f["landmarks"], np.float64) for f in pl["frames"]}

    cands = [n for n in order if abs(float(yaw_of.get(n, 0.0))) <= args.yaw_max and n in by_file][: args.frames]
    print("用帧：%d" % len(cands))
    lm2d = {n: {k: v for k, v in enumerate(by_file[n])} for n in cands}
    cam_centers = {n: cams["cams"][n][:3, 3] for n in cands}

    T = cloud_targets(data, cams, joints_static, kp_of, cands, rig, head, scale, yaw_of, lm3d)
    print("有静止目标点的特征点：%d" % len(T))

    idx_head = np.nonzero(head)[0]
    L = laplacian(rest, faces)
    # 边界：非头顶点全部钉住（含脖子与身体），保证只动头
    fixed = np.zeros(len(rest), bool)
    fixed[~head] = True

    if args.mode == "affine":
        verts = affine_fit(rest, head, faces, idx_head, T, args)
        report = {"frames": cands, "mode": "affine", "points": len(T),
                  "matrix": verts["M"].tolist(), "shift": verts["b"].tolist(),
                  "move_median_mm": verts["move_median_mm"], "move_max_mm": verts["move_max_mm"]}
        out_verts = verts["verts"]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        d = dict(np.load(Path(args.rig), allow_pickle=True))
        d["vertices"] = out_verts.astype(np.float32)
        np.savez_compressed(args.out, **d)
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("→", args.out, args.json)
        return

    report = {"frames": cands, "rounds": [], "points": len(T)}
    verts = rest.copy()
    for rnd in range(1, args.rounds + 1):
        # 1) 3D 最近顶点对应（一次性全局，一个顶点只接一个点）
        hv = verts[idx_head]
        keys = list(T.keys())
        P = np.asarray([T[k] for k in keys])
        d2 = ((hv[None, :, :] - P[:, None, :]) ** 2).sum(-1)
        order_by_d = np.argsort(d2.min(axis=1))
        used = np.zeros(len(idx_head), bool)
        anchors, targets = [], []
        for ki in order_by_d:
            j = int(np.argmin(np.where(used, 1e18, d2[ki])))
            if d2[ki, j] > (0.06 ** 2):
                break
            used[j] = True
            anchors.append(int(idx_head[j]))
            targets.append(P[ki])
        anchors = np.asarray(anchors)
        targets = np.asarray(targets)
        # 一步到位会把脸拉出折痕：改成「每次最多走 max_step，多走几轮」
        delta = targets - verts[anchors]
        mag = np.linalg.norm(delta, axis=1, keepdims=True)
        targets = verts[anchors] + delta * np.minimum(1.0, args.max_step / (mag + 1e-12))
        print("第 %d 轮：对应点 %d，初始残差中位 %.1f mm" %
              (rnd, len(anchors), np.median(np.linalg.norm(verts[anchors] - targets, axis=1)) * 1000))

        # 2) 稀疏最小二乘：w_lap * L(x) ≈ L(x0)，锚点 x_a ≈ T_a，边界 x = x0
        n = len(verts)
        Lf = L[~fixed]
        A1 = Lf * args.w_lap
        b1 = (Lf @ rest) * args.w_lap
        rows = np.arange(len(anchors))
        A2 = coo_matrix((np.full(len(anchors), args.w_pos), (rows, anchors)),
                        shape=(len(anchors), n)).tocsr()
        b2 = targets * args.w_pos
        nfix = int(fixed.sum())
        Af = coo_matrix((np.full(nfix, args.w_border), (np.arange(nfix), np.nonzero(fixed)[0])),
                        shape=(nfix, n)).tocsr()
        bf = rest[fixed] * args.w_border
        # 弱约束：所有头顶点往 0 位移靠一点，避免自由区域跑飞
        Ah = coo_matrix((np.full(int(head.sum()), args.w_pull), (np.arange(int(head.sum())), idx_head)),
                        shape=(int(head.sum()), n)).tocsr()
        bh = rest[head] * args.w_pull
        A = sp_vstack([A1, A2, Af, Ah]).tocsc()
        b = np.vstack([b1, b2, bf, bh])
        lu = splu(A.T @ A)
        verts = np.stack([lu.solve(A.T @ b[:, i]) for i in range(3)], axis=1)
        move = np.linalg.norm(verts[idx_head] - rest[idx_head], axis=1)
        res = np.linalg.norm(verts[anchors] - targets, axis=1)
        print("  位移中位 %.1f mm / 最大 %.1f mm；锚点残差中位 %.1f mm" %
              (np.median(move) * 1000, move.max() * 1000, np.median(res) * 1000))
        report["rounds"].append({"anchors": int(len(anchors)),
                                 "move_median_mm": float(np.median(move) * 1000),
                                 "move_max_mm": float(move.max() * 1000),
                                 "residual_median_mm": float(np.median(res) * 1000)})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(Path(args.rig), allow_pickle=True))
    d["vertices"] = verts.astype(np.float32)
    np.savez_compressed(args.out, **d)
    Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→", args.out, args.json)


if __name__ == "__main__":
    main()
