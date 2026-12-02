"""mininerf 训练启动器：把纯 PyTorch 版 NeRF 包成 GUI 认识的 status.json。

mininerf 自己只写 train_log.jsonl / checkpoint.pt / preview.png，没有状态文件；
这里按 ns-run.py 的契约补一份，并把 preview.png 转成 /api/preview 认得的帧，
于是 GUI 的进度条、PSNR 曲线、胶片条对 mininerf 一视同仁。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_compat import (ROOT, draw_bar, human, new_run_dir, push_preview,
                          snapshot, write_status)


def read_log(path: Path) -> list:
    rows = []
    if not path.exists():
        return rows
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return rows
    return rows


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="mininerf 训练（GUI 兼容启动器）")
    ap.add_argument("--data", required=True)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--experiment-name", default=None)
    ap.add_argument("--downscale", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--echo", action="store_true")
    args = ap.parse_args()

    data_root = ROOT / args.data
    if not (data_root / "transforms.json").exists():
        print("[错误] 缺少 transforms.json：%s" % data_root)
        return 2

    exp = args.experiment_name or ("mininerf-" + data_root.name)
    run_dir = new_run_dir("mininerf", exp)
    status_path = run_dir / "status.json"
    log_path = run_dir / "train.log"
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    save_every = max(200, args.iters // 12)
    log_every = max(50, args.iters // 100)

    cmd = [sys.executable, "-m", "mininerf.train",
           "--data", str(data_root), "--out", str(model_dir),
           "--iters", str(args.iters), "--batch", str(args.batch),
           "--hidden", str(args.hidden), "--layers", str(args.layers),
           "--downscale", str(args.downscale),
           "--log-every", str(log_every), "--save-every", str(save_every)]
    if not args.no_bf16:
        cmd.append("--bf16")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUTF8"] = "1"

    base = {"model": "mininerf", "data": str(args.data).replace("\\", "/"),
            "iters": args.iters, "experiment": exp, "run_dir": str(run_dir),
            "log_path": str(log_path), "cmd": cmd}

    started = time.time()
    write_status(status_path, snapshot("starting", step=0, total=args.iters,
                                       elapsed=0.0, psnr=None, history=[], last_line=""))
    print("[目录] %s" % run_dir)
    print("[命令] %s" % " ".join(cmd))

    log = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1)
    base["pid"] = proc.pid
    stop_flag = run_dir / "stop.flag"
    jsonl = model_dir / "train_log.jsonl"
    preview_png = model_dir / "preview.png"
    last_preview_mtime = 0.0
    step = 0
    psnr = None
    last_write = 0.0
    last_line = ""

    def watch_stop() -> None:
        while proc.poll() is None:
            if stop_flag.exists():
                try:
                    proc.terminate()
                except Exception:
                    pass
                return
            time.sleep(1.0)

    threading.Thread(target=watch_stop, daemon=True).start()

    assert proc.stdout is not None
    for raw in proc.stdout:
        log.write(raw)
        log.flush()
        if args.echo:
            sys.stdout.write(raw)
        last_line = raw.rstrip()
        rows = read_log(jsonl)
        if rows:
            step = int(rows[-1].get("step") or step)
            if rows[-1].get("psnr") is not None:
                psnr = float(rows[-1]["psnr"])
        now = time.time()
        if now - last_write > 0.4:
            try:
                mt = preview_png.stat().st_mtime
            except OSError:
                mt = 0.0
            if mt > last_preview_mtime:
                last_preview_mtime = mt
                push_preview(run_dir, step, preview_png)
            hist = [{"step": int(r.get("step") or 0), "psnr": round(float(r["psnr"]), 4)}
                    for r in rows if r.get("psnr") is not None]
            snap = snapshot("running", step=step, total=args.iters,
                            elapsed=now - started, psnr=psnr, history=hist,
                            last_line=last_line, **base)
            write_status(status_path, snap)
            if not args.echo:
                sys.stdout.write(draw_bar(snap) + "   ")
                sys.stdout.flush()
            last_write = now

    code = proc.wait()
    log.close()
    if stop_flag.exists():
        code = -2
    state = "finished" if code == 0 else ("stopped" if code == -2 else "failed")
    rows = read_log(jsonl)
    if rows:
        step = args.iters if code == 0 else int(rows[-1].get("step") or step)
        if rows[-1].get("psnr") is not None:
            psnr = float(rows[-1]["psnr"])
    if preview_png.exists():
        push_preview(run_dir, step, preview_png)
    final = snapshot(state, step=step, total=args.iters, elapsed=time.time() - started,
                     psnr=psnr, history=[], last_line=last_line, exit_code=code, **base)
    if code == 0:
        final["percent"] = 100.0
        final["eta_s"] = 0.0
    write_status(status_path, final)
    print("\n[%s] 退出码 %s，日志 %s" % (state, code, log_path))
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
