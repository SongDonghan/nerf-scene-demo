"""检查一个 nerfstudio 数据集是不是「环拍」，能不能直接绕 360 度出环绕视频。

用法：
    .venv/Scripts/python.exe scripts/check-coverage.py data/synthetic_tex
    .venv/Scripts/python.exe scripts/check-coverage.py data/phone_scene/transforms.json

方位角算法：先用所有相机的 up 轴（c2w 第二列）平均出场景上方向 up，把相机位置
投影到与 up 垂直的平面，在该平面内取正交基 (e1, e2) 算方位角，并做中心化。
这样与数据集是 Y-up 还是 Z-up、世界系怎么摆放都无关。
（早期版本直接写死 atan2(y, x)，在 x-z 平面的轨道上会算出一个根本不存在的
227 度空缺，据此得出的「扫掠式采集」结论是错的，已修正。）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def load(path: str) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / "transforms.json"
    if not p.exists():
        raise SystemExit("[错误] 找不到 transforms.json：" + str(p))
    return json.loads(p.read_text(encoding="utf-8"))


def scene_up(frames: list) -> np.ndarray:
    ups = np.array([np.array(f["transform_matrix"], dtype=float)[:3, 1] for f in frames])
    up = ups.mean(axis=0)
    n = np.linalg.norm(up)
    if n < 1e-6:
        return np.array([0.0, 1.0, 0.0])
    return up / n


def plane_basis(up: np.ndarray):
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(ref, up))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(up, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    data = load(sys.argv[1])
    frames = data.get("frames", [])
    if not frames:
        raise SystemExit("[错误] transforms.json 里没有 frames")

    mats = [np.array(f["transform_matrix"], dtype=float) for f in frames]
    pos = np.array([m[:3, 3] for m in mats])
    up = scene_up(frames)
    e1, e2 = plane_basis(up)

    x = pos @ e1
    y = pos @ e2
    cx, cy = (x.mean(), y.mean()) if len(pos) > 2 else (0.0, 0.0)
    az = (np.degrees(np.arctan2(y - cy, x - cx)) + 360.0) % 360.0
    radius = np.hypot(x - cx, y - cy)
    height = pos @ up

    order = np.argsort(az)
    az_sorted = az[order]
    gaps = np.array([(az_sorted[(i + 1) % len(az_sorted)] - az_sorted[i]) % 360.0
                     for i in range(len(az_sorted))])
    k = int(np.argmax(gaps))
    covered = 360.0 - float(gaps[k])

    print("数据集：%s" % sys.argv[1])
    print("  图像数       : %d" % len(frames))
    print("  场景上方向   : (%.2f, %.2f, %.2f)" % (up[0], up[1], up[2]))
    print("  方位角范围   : %.1f deg ~ %.1f deg（覆盖 %.1f deg）" % (az_sorted[0], az_sorted[-1], covered))
    print("  最大空缺扇区 : %.1f deg（%.1f deg 之后）" % (gaps[k], az_sorted[k]))
    print("  水平半径     : %.3f ~ %.3f（均值 %.3f，离散度 %.1f%%）"
          % (radius.min(), radius.max(), radius.mean(),
             100.0 * (radius.std() / max(radius.mean(), 1e-9))))
    print("  高度         : %.3f ~ %.3f（跨度 %.3f）"
          % (height.min(), height.max(), height.max() - height.min()))

    print("")
    if covered >= 320.0:
        print("[结论] 接近完整环拍（覆盖 %.1f deg）：ns-video.py 用 --mode orbit 可以绕一圈。" % covered)
    else:
        print("[结论] 这是「扫掠式」采集，不是环拍：不要用 --mode orbit。")
        print("       绕圈会穿过 %.1f deg 的空白扇区，3DGS 渲出拖影与切球；" % gaps[k])
        print("       用 ns-video.py 的默认 --mode path（沿训练相机序列插值）。")
    if radius.mean() > 0 and (radius.max() - radius.min()) / max(radius.mean(), 1e-9) > 0.25:
        print("       [注意] 水平半径离散度较大，orbit 要用圆心与平均半径，不要用单台相机位姿推。")
    if height.max() - height.min() > 0.3 * max(radius.mean(), 1e-9):
        print("       [注意] 高度跨度较大（俯拍/仰拍混采），orbit 会高度突变，建议继续用 --mode path。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
