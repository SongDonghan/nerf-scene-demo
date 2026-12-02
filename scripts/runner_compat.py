"""GUI 训练启动器的公共件：status.json 契约、运行目录、预览帧。

ns-run.py 定义的 status.json 是 GUI 读取训练状态的唯一契约，Brush 与
mininerf 都没有这套东西，所以这里把两件事抽出来复用：

* write_status —— 与 ns-run.py 同样的原子写（GUI 每秒都在读）；
* push_preview —— 把任意一张 PNG 变成 /api/preview 认得的
  preview/frames/frame_<step>_0.png + latest_0.png + index.json。

这样 /api/state 与 /api/preview 不需要为新技术改一行代码。
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "outputs" / "_runs"


def write_status(path: Path, snap: dict) -> None:
    payload = json.dumps(snap, ensure_ascii=False, indent=2)
    tmp = path.with_suffix(".tmp")
    for attempt in range(8):
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(path)
            return
        except (PermissionError, OSError):
            time.sleep(0.02 * (attempt + 1))
    try:
        path.write_text(payload, encoding="utf-8")
    except OSError:
        pass


def new_run_dir(model: str, experiment: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rd = RUNS_DIR / (stamp + "_" + model)
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "experiment.txt").write_text(experiment, encoding="utf-8")
    return rd


def snapshot(state: str, *, step: int, total: int, elapsed: float,
             psnr, history: list, last_line: str, **extra) -> dict:
    percent = 0.0 if not total else min(max(step / total * 100.0, 0.0), 100.0)
    eta = None
    if percent > 1:
        eta = elapsed * (100.0 - percent) / percent
    data = {
        "state": state,
        "step": step,
        "total": total,
        "percent": round(percent, 2),
        "elapsed_s": round(elapsed, 1),
        "eta_s": None if eta is None else round(eta, 1),
        "psnr": psnr,
        "psnr_history": history[-200:],
        "last_line": last_line,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    data.update(extra)
    return data


def push_preview(run_dir: Path, step: int, src: Path, keep: int = 40) -> bool:
    """把一张图登记成预览帧；返回是否写入成功。"""
    if not src.exists():
        return False
    pdir = run_dir / "preview"
    frames = pdir / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    name = "frame_%06d_0.png" % step
    dst = frames / name
    try:
        dst.write_bytes(src.read_bytes())
        (pdir / "latest_0.png").write_bytes(dst.read_bytes())
    except OSError:
        return False
    idx = pdir / "index.json"
    try:
        entries = json.loads(idx.read_text(encoding="utf-8"))
    except Exception:
        entries = []
    files = ["frames/" + name]
    if entries and entries[-1].get("step") == step:
        entries[-1] = {"step": step, "ts": time.time(), "files": files}
    else:
        entries.append({"step": step, "ts": time.time(), "files": files})
    entries = entries[-keep:]
    tmp = idx.with_suffix(".tmp")
    for attempt in range(6):
        try:
            tmp.write_text(json.dumps(entries, indent=1), encoding="utf-8")
            tmp.replace(idx)
            return True
        except (PermissionError, OSError):
            time.sleep(0.02 * (attempt + 1))
    return True


def human(sec) -> str:
    if sec is None:
        return "--:--"
    sec = int(sec)
    return "%02d:%02d" % (sec // 60, sec % 60)


def draw_bar(snap: dict) -> str:
    width = 32
    filled = int(width * snap["percent"] / 100.0)
    return "\r[%s] %5.1f%%  %d/%d  已用 %s  剩余 %s" % (
        "█" * filled + "─" * (width - filled), snap["percent"],
        snap["step"], snap["total"], human(snap["elapsed_s"]), human(snap["eta_s"]))
