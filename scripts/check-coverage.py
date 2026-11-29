"""检查一个 nerfstudio 数据集是不是「环拍」，能不能直接绕 360° 出环绕视频。

用法：
    .venv\Scripts\python.exe scripts\check-coverage.py data\synthetic_tex
    .venv\Scripts\python.exe scripts\check-coverage.py data\phone_scene\transforms.json

输出：训练相机的方位角分布、最大空缺扇区、半径/高度范围，并给出建议
（覆盖 >= 320° 才适合 orbit，否则用 ns-video.py 的默认 --mode path）。
"""
from __future__ import annotations

import json
import math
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


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    data = load(sys.argv[1])
    frames = data.get("frames", [])
    if not frames:
        raise SystemExit("[错误] transforms.json 里没有 frames")

    pos = np.array([np.array(f["transform_matrix"], dtype=float)[:3, 3] for f in frames])
    az = (np.degrees(np.arctan2(pos[:, 1], pos[:, 0])) + 360.0) % 360.0
    order = np.argsort(az)
    az_sorted = az[order]
    gaps = np.array([(az_sorted[(i + 1) % len(az_sorted)] - az_sorted[i]) % 360.0
                     for i in range(len(az_sorted))])
    k = int(np.argmax(gaps))
    radius = np.linalg.norm(pos[:, :2], axis=1)
    covered = 360.0 - float(gaps[k])

    print("数据集：%s" % sys.argv[1])
    print("  图像数       : %d" % len(frames))
    print("  方位角范围   : %.1f deg ~ %.1f deg（覆盖 %.1f deg）" % (az_sorted[0], az_sorted[-1], covered))
    print("  最大空缺扇区 : %.1f deg（%.1f deg 之后）" % (gaps[k], az_sorted[k]))
    print("  水平半径     : %.3f ~ %.3f（均值 %.3f）" % (radius.min(), radius.max(), radius.mean()))
    print("  高度         : %.3f ~ %.3f" % (pos[:, 2].min(), pos[:, 2].max()))

    if covered >= 320.0:
        print("\n[结论] 接近完整环拍：ns-video.py 用 --mode orbit 可以绕一圈。")
    else:
        print("\n[结论] 这是「扫掠式」采集，不是环拍：不要用 --mode orbit（会穿过 %.1f deg 的空白扇区，"
              "3DGS 渲出拖影与切球）。\n       用 ns-video.py 的默认 --mode path（沿训练相机序列插值）。" % gaps[k])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
