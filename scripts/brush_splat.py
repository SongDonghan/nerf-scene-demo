"""Brush 导出 PLY 的读取与转换。

Brush 的 export_<step>.ply 是标准 3DGS 二进制 PLY（SH degree 3）：每个顶点 62 个 float，
属性顺序按字母序（f_dc_0..2、f_rest_0..44、opacity、rot_0..3、scale_0..2、x、y、z）。
本模块把「训练参数」翻译成可视化需要的东西：

    rgb     = clamp(0.2820948 * f_dc + 0.5)      # SH 直流项 → 颜色
    opacity = sigmoid(opacity)                    # 0..1
    scale   = exp(scale_0..2)                     # 世界单位（米）
    radius  = max(scale)                          # 单一半径，供点精灵 / 光栅器用

同时提供 `export_bin()`：把高斯压成 24 字节/点的紧凑二进制（xyz f32、rgb u8、
pad、radius f32、opacity u8、pad），给前端 WebGL 查看器直接上传。
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

SH_C0 = 0.28209479177387814
STRIDE = 24  # xyz(12) + rgb(3) + pad(1) + radius(4) + opacity(1) + pad(3)


def read_ply(path: str | Path) -> dict:
    raw = Path(path).read_bytes()
    marker = b"end_header\n"
    if marker not in raw:
        raise ValueError("不是二进制 PLY（找不到 end_header）")
    end = raw.index(marker) + len(marker)
    header = raw[:end].decode("ascii", "replace").splitlines()
    n = 0
    names: list[str] = []
    for line in header:
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "element" and parts[1] == "vertex":
            n = int(parts[2])
        elif len(parts) >= 3 and parts[0] == "property" and parts[1] == "float":
            names.append(parts[2])
    if not n:
        raise ValueError("PLY 里没有 vertex 元素")
    need = n * len(names) * 4
    if len(raw) - end < need:
        raise ValueError("PLY 数据段长度不足：header 说 %d 个顶点 / %d 个 float" % (n, len(names)))
    arr = np.frombuffer(raw[end:end + need], dtype="<f4").reshape(n, len(names))
    col = {name: arr[:, i] for i, name in enumerate(names)}

    xyz = np.stack([col["x"], col["y"], col["z"]], axis=1).astype(np.float32)
    rgb = np.stack([col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]], axis=1)
    rgb = np.clip(rgb * SH_C0 + 0.5, 0.0, 1.0).astype(np.float32)
    if "opacity" in col:
        op = 1.0 / (1.0 + np.exp(-col["opacity"].astype(np.float32)))
    else:
        op = np.ones(n, dtype=np.float32)
    if {"scale_0", "scale_1", "scale_2"} <= set(col):
        scale = np.exp(np.stack([col["scale_0"], col["scale_1"], col["scale_2"]], axis=1)).astype(np.float32)
    else:
        scale = np.full((n, 3), 0.01, dtype=np.float32)
    radius = np.max(scale, axis=1).astype(np.float32)
    # 3DGS 的旋转是四元数 (w, x, y, z)，Brush 的 PLY 里就是 rot_0..rot_3 这个顺序。
    # 光栅器需要它，否则只能用各向同性圆点，视角一变就会碎成稀疏点。
    if {"rot_0", "rot_1", "rot_2", "rot_3"} <= set(col):
        quat = np.stack([col["rot_0"], col["rot_1"], col["rot_2"], col["rot_3"]], axis=1).astype(np.float32)
        quat /= np.maximum(np.linalg.norm(quat, axis=1, keepdims=True), 1e-8)
    else:
        quat = np.zeros((n, 4), np.float32)
        quat[:, 0] = 1.0
    return {"xyz": xyz, "rgb": rgb, "opacity": op.astype(np.float32),
            "scale": scale, "radius": radius, "quat": quat, "count": int(n)}


def filtered(splats: dict, min_opacity: float = 0.02, max_radius: float = 0.5) -> dict:
    keep = (splats["opacity"] >= min_opacity) & np.isfinite(splats["xyz"]).all(axis=1)
    keep &= (splats["radius"] > 0) & (splats["radius"] < max_radius)
    if not keep.any():
        keep = np.ones(splats["count"], dtype=bool)
    out = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == splats["count"] else v)
           for k, v in splats.items()}
    out["count"] = int(keep.sum())
    return out


def export_bin(ply_path: str | Path, out_dir: str | Path, max_points: int = 400000,
               seed: int = 0) -> dict:
    splats = filtered(read_ply(ply_path))
    # Brush 会留大量浮空长尾（360_garden 30k：整云 p90 距离 400+，真花园半径只有 ~11）。
    # 中心取「高不透明度核」的中位数，只留 2.2 倍核 p85 半径内的点；否则查看器里全是噪点、
    # 包围球还会膨胀到镜头只能看到一粒灰点。
    core = splats["opacity"] > 0.3
    center0 = np.median(splats["xyz"][core] if core.sum() > 100 else splats["xyz"], axis=0)
    d0 = np.linalg.norm(splats["xyz"] - center0, axis=1)
    ref = core if core.sum() > 100 else np.ones(len(d0), bool)
    keep = d0 <= max(float(np.percentile(d0[ref], 85)) * 2.2, 1e-6)
    if keep.sum() >= 512:
        splats = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == splats["count"] else v)
                  for k, v in splats.items()}
        splats["count"] = int(keep.sum())
    n = splats["count"]
    idx = np.arange(n)
    if n > max_points:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, max_points, replace=False))
        n = max_points
    xyz = splats["xyz"][idx]
    rgb = (splats["rgb"][idx] * 255.0 + 0.5).astype(np.uint8)
    radius = splats["radius"][idx]
    opacity = (splats["opacity"][idx] * 255.0 + 0.5).astype(np.uint8)

    buf = np.zeros((n, STRIDE), dtype=np.uint8)
    buf[:, 0:12] = xyz.astype("<f4").view(np.uint8).reshape(n, 12)
    buf[:, 12:15] = rgb
    buf[:, 16:20] = radius.astype("<f4").view(np.uint8).reshape(n, 4)
    buf[:, 20] = opacity

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "splat.bin").write_bytes(buf.tobytes())
    center = np.median(xyz, axis=0)
    dist = np.linalg.norm(xyz - center, axis=1)
    meta = {
        "count": int(n),
        "source": Path(ply_path).name,
        "center": [round(float(v), 4) for v in center],
        "radius": round(float(np.percentile(dist, 90) * 1.2 + 1e-3), 4),
        "radius_p98": round(float(np.percentile(dist, 98)), 4),
        "radius_p50": round(float(np.median(radius)), 5),
        "radius_p95": round(float(np.percentile(radius, 95)), 5),
        "stride": STRIDE,
        "bytes": int(buf.nbytes),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Brush PLY → 紧凑高斯二进制（供 WebGL 查看器）")
    ap.add_argument("ply")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-points", type=int, default=400000)
    args = ap.parse_args()
    meta = export_bin(args.ply, args.out, args.max_points)
    print(json.dumps(meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
