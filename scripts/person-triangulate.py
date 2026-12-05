"""多视角三角化：把 person2 的 2D 关键点变成 3D 关节，再定出米制尺度。

输入
  data/ns/person2/transforms.json   —— COLMAP 相机（c2w，OpenGL 约定：相机看向 -Z）
  data/ns/person2/keypoints.json    —— person-keypoints.py 的像素坐标

输出
  data/ns/person2/joints3d.json     —— 3D 关节（COLMAP 世界系）+ 重投影误差 + 米制化后的身高/段长

米制化：稀疏点云拟合地平面 → 相机中心到地面的距离 → 假设平均机位高度 1.55 m 反推 scale。
（这套人多半是站着让手机绕一圈拍的，机位大致在胸口高度。）

用法
  .venv/Scripts/python.exe scripts/person-triangulate.py --data data/ns/person2
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def load_cameras(path: Path) -> dict:
    meta = json.loads(path.read_text(encoding="utf-8"))
    cams = {}
    K = np.array(
        [
            [meta["fl_x"], 0.0, meta["cx"]],
            [0.0, meta["fl_y"], meta["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    for fr in meta["frames"]:
        c2w = np.array(fr["transform_matrix"], dtype=np.float64).reshape(4, 4)
        cams[Path(fr["file_path"]).name] = c2w
    return {"K": K, "cams": cams, "w": meta["w"], "h": meta["h"]}


def proj_matrix(c2w: np.ndarray, K: np.ndarray) -> np.ndarray:
    """世界点 → 像素的 3x4 投影矩阵。

    COLMAP 的 c2w 是 OpenGL 约定（x 右、y 上、z 向后），像素是 OpenCV 约定（y 向下、z 向前），
    所以相机坐标要先做 diag(1, -1, -1)：u = fx*x/(-z)+cx，v = fy*y/z+cy，深度 = -z。
    （只翻 z 不翻 y 会让 v 以画面中线镜像，三角化重投影会差出 200 px。）"""
    w2c = np.linalg.inv(c2w)
    flip = np.diag([1.0, -1.0, -1.0])
    return K @ flip @ w2c[:3, :]


def project(c2w: np.ndarray, K: np.ndarray, p_world: np.ndarray) -> tuple[np.ndarray, float]:
    P = proj_matrix(c2w, K)
    h = P @ np.append(p_world, 1.0)
    depth = h[2]
    if depth <= 1e-9:
        return np.array([np.nan, np.nan]), -1.0
    return h[:2] / depth, depth


def triangulate(points_2d: list[np.ndarray], c2w_list: list[np.ndarray], K: np.ndarray):
    """DLT（齐次最小二乘），返回世界点与平均重投影误差（像素）。"""
    rows = []
    for (uv, c2w) in zip(points_2d, c2w_list):
        P = proj_matrix(c2w, K)
        x, y = uv
        rows.append(x * P[2] - P[0])
        rows.append(y * P[2] - P[1])
    A = np.asarray(rows)
    _, _, vt = np.linalg.svd(A)
    X = vt[-1]
    X = X[:3] / X[3]
    errs = []
    for uv, c2w in zip(points_2d, c2w_list):
        uv_p, depth = project(c2w, K, X)
        if depth > 0:
            errs.append(float(np.linalg.norm(uv_p - uv)))
    return X, (float(np.mean(errs)) if errs else float("nan"))


def fit_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    """最小二乘平面 n·p + d = 0（n 归一化）。"""
    centroid = points.mean(axis=0)
    u, s, vt = np.linalg.svd(points - centroid)
    n = vt[-1]
    n /= np.linalg.norm(n)
    d = -n @ centroid
    return n, d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cam-height", type=float, default=1.55, help="假设的平均机位高度（米）")
    ap.add_argument("--min-views", type=int, default=3, help="至少几个视角才三角化")
    ap.add_argument("--max-reproj", type=float, default=12.0, help="平均重投影误差上限（像素）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = Path(args.data)
    cam = load_cameras(data / "transforms.json")
    kp = json.loads((data / "keypoints.json").read_text(encoding="utf-8"))
    frames = {f["file"]: f["landmarks"] for f in kp["frames"]}

    names = sorted({n for l in frames.values() for n in l})
    joints, reproj, nviews = {}, {}, {}
    for name in names:
        obs = [(frames[f][name], cam["cams"][f]) for f in frames if name in frames[f] and f in cam["cams"]]
        if len(obs) < args.min_views:
            continue
        pts = [np.array(o[0][:2], dtype=np.float64) for o in obs]
        cs = [o[1] for o in obs]
        X, err = triangulate(pts, cs, cam["K"])
        # 一次粗三角化之后按重投影残差剔 outlier 再解一遍：人站着拍了 120 张，
        # 身体微动 + 关键点抖动会有 5% 左右的坏视角，不剔会把关节拉偏。
        for _ in range(4):
            keep = []
            for uv, c2w in zip(pts, cs):
                uv_p, depth = project(c2w, cam["K"], X)
                if depth > 0 and np.linalg.norm(uv_p - uv) < max(20.0, 2.0 * err):
                    keep.append((uv, c2w))
            if len(keep) < args.min_views or len(keep) == len(pts):
                break
            pts = [k[0] for k in keep]
            cs = [k[1] for k in keep]
            X, err = triangulate(pts, cs, cam["K"])
        joints[name] = X
        reproj[name] = err
        nviews[name] = len(pts)

    # 地平面：稀疏点云里最低 30% 的点拟一个平面（人群点位在房间中，地板占大头）
    ply = data / "sparse_pc.ply"
    plane = None
    if ply.exists():
        pts = read_ply_xyz(ply)
        if pts is not None and len(pts) > 1000:
            centers = np.array([c[:3, 3] for c in cam["cams"].values()])
            # 手持绕拍：机位大致在同一高度 → 机位点云所在的平面法向就是竖直方向
            n_up, _ = fit_plane(centers)
            # 朝向用人体关节裁决：鼻子必须在脚踝上方
            if "nose" in joints and "left_ankle" in joints and "right_ankle" in joints:
                ank = (np.asarray(joints["left_ankle"]) + np.asarray(joints["right_ankle"])) / 2
                if n_up @ np.asarray(joints["nose"]) < n_up @ ank:
                    n_up = -n_up
            up = pts @ n_up
            floor_pts = pts[up < np.percentile(up, 10)]
            n, d = fit_plane(floor_pts)
            if n @ n_up < 0:
                n, d = -n, -d
            heights = np.array([abs(n @ c[:3, 3] + d) for c in cam["cams"].values()])
            scale = args.cam_height / float(np.median(heights))
            plane = {"normal": n.tolist(), "d": float(d), "up": n_up.tolist(),
                     "cam_height_norm": float(np.median(heights)), "scale": scale}

    scale = plane["scale"] if plane else 1.0
    joints_m = {k: (np.asarray(v) * scale).tolist() for k, v in joints.items()}

    report = {"scale": scale, "plane": plane, "joints": joints_m, "reproj_px": reproj, "views": nviews}

    # 段长（米）
    def d(a, b):
        if a in joints_m and b in joints_m:
            return float(np.linalg.norm(np.asarray(joints_m[a]) - np.asarray(joints_m[b])))
        return None

    seg = {
        "shoulder_width": d("left_shoulder", "right_shoulder"),
        "hip_width": d("left_hip", "right_hip"),
        "thigh_L": d("left_hip", "left_knee"),
        "thigh_R": d("right_hip", "right_knee"),
        "shin_L": d("left_knee", "left_ankle"),
        "shin_R": d("right_knee", "right_ankle"),
        "upperarm_L": d("left_shoulder", "left_elbow"),
        "upperarm_R": d("right_shoulder", "right_elbow"),
        "forearm_L": d("left_elbow", "left_wrist"),
        "forearm_R": d("right_elbow", "right_wrist"),
        "torso": None,
    }
    if all(k in joints_m for k in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")):
        sm = (np.asarray(joints_m["left_shoulder"]) + np.asarray(joints_m["right_shoulder"])) / 2
        hm = (np.asarray(joints_m["left_hip"]) + np.asarray(joints_m["right_hip"])) / 2
        seg["torso"] = float(np.linalg.norm(sm - hm))
    nose_to_ankle = None
    if "nose" in joints_m and "left_ankle" in joints_m and "right_ankle" in joints_m:
        am = (np.asarray(joints_m["left_ankle"]) + np.asarray(joints_m["right_ankle"])) / 2
        nose_to_ankle = float(np.linalg.norm(np.asarray(joints_m["nose"]) - am))
    report["segments_m"] = seg
    report["nose_to_ankle_m"] = nose_to_ankle
    if nose_to_ankle:
        # Anny 默认体型里 (头顶-鼻) / (鼻-踝中) 的比值，用来把鼻-踝换成身高
        report["height_m"] = nose_to_ankle * 1.107
    report["joints"] = joints_m
    report["joints_raw"] = {k: np.asarray(v).tolist() for k, v in joints.items()}

    out = Path(args.out) if args.out else data / "joints3d.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"scale={scale:.4f}  joints={len(joints_m)}")
    print("reproj px:", {k: round(v, 2) for k, v in sorted(reproj.items(), key=lambda kv: -kv[1])[:6]})
    print("segments m:", {k: (round(v, 3) if v else None) for k, v in seg.items()})
    print("height_m:", round(report.get("height_m", 0), 3), "->", out)


def read_ply_xyz(path: Path):
    try:
        with path.open("rb") as f:
            header = []
            while True:
                line = f.readline()
                if not line:
                    return None
                header.append(line.decode("ascii", "ignore").strip())
                if header[-1] == "end_header":
                    break
            fmt = next(h for h in header if h.startswith("format"))
            n = int(next(h for h in header if h.startswith("element vertex")).split()[-1])
            props = [h.split()[-1] for h in header if h.startswith("property")]
            if "binary" not in fmt:
                rest = f.read().decode("ascii", "ignore").split("\n")
                xyz = [ln.split()[:3] for ln in rest if ln.strip()]
                arr = np.array([[float(v) for v in row] for row in xyz[:n]], dtype=np.float64)
                return arr if len(arr) else None
            import struct

            sizes = {"float": 4, "float32": 4, "double": 8, "uchar": 1, "uint8": 1, "int": 4, "uint": 4}
            stride = sum(sizes[p] for p in props)
            buf = f.read(n * stride)
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(n, stride)
            offs = np.cumsum([0] + [sizes[p] for p in props])
            cols = {}
            for name, o0, o1 in zip(props, offs[:-1], offs[1:]):
                if name in ("x", "y", "z"):
                    cols[name] = arr[:, o0:o1].copy().view(np.float32).ravel()
            return np.stack([cols["x"], cols["y"], cols["z"]], axis=1).astype(np.float64)
    except Exception as e:  # 点云格式不对不该挡住关键点结果
        print("读点云失败，跳过量测尺度:", e)
        return None


if __name__ == "__main__":
    main()
