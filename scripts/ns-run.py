#!/usr/bin/env python
"""Launch a nerfstudio training run with a live progress bar and a status file.

为什么需要它：ns-train 自己的日志是一张会不断刷新的表格，看不清进度；而且没有任何
机器可读的状态，GUI 无法监控。本脚本负责三件事：

1. 自动准备编译/运行环境（CUDA 12.8、MSVC vcvars、torch 扩展目录），无需手动 source
2. 拉起 ns-train，把全部日志落盘到 outputs/_runs/<run>/train.log
3. 解析日志里的 "步数 (百分比)" 行，实时绘制进度条，并把状态写进 status.json（GUI 读它）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "outputs" / "_runs"

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
STEP_RE = re.compile(r"^\s*(\d+)\s*\((\d+(?:\.\d+)?)%\)")


def _reconfig_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _capture_vcvars() -> bool:
    """把 vcvars64.bat 导出的 INCLUDE/LIB/PATH 灌进当前进程环境。"""
    bat = ROOT / "tools" / "VS2022" / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not bat.exists():
        return False
    tmp = ROOT / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    dump = tmp / "vcvars-env.txt"
    runner = tmp / "vcvars-dump.bat"
    runner.write_text(
        "@echo off\r\n"
        f'call "{bat}" >nul 2>&1\r\n'
        f'set > "{dump}"\r\n',
        encoding="utf-8", errors="replace",
    )
    try:
        subprocess.run(["cmd", "/c", str(runner)], capture_output=True, timeout=240,
                       creationflags=0x08000000 if os.name == "nt" else 0)
    except Exception:
        return False
    if not dump.exists():
        return False
    text = dump.read_text(encoding="gbk", errors="replace")
    got = 0
    for line in text.splitlines():
        if "=" not in line:
            continue
        name, _, value = line.partition("=")
        if not name or " " in name.strip():
            continue
        os.environ[name.strip()] = value
        got += 1
    return got > 0


def prepare_env() -> None:
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["VSLANG"] = "1033"
    os.environ["TORCH_CUDA_ARCHITECTURES"] = "120"
    os.environ["TORCH_EXTENSIONS_DIR"] = str(ROOT / ".torch-extensions")
    os.environ["DISTUTILS_USE_SDK"] = "1"
    os.environ["MSSdk"] = "1"
    # 把各类下载缓存钉在仓库内：受限账户写不了 C:\Users\<name>\.cache
    for name, sub in (("TORCH_HOME", "torch"), ("HF_HOME", "hf"),
                      ("MPLCONFIGDIR", "mpl"), ("XDG_CACHE_HOME", "xdg")):
        path = ROOT / "tools" / "cache" / sub
        path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(name, str(path))
    os.environ.setdefault("MAX_JOBS", "6")
    # 临时目录也钉在仓库内：matplotlib / wheel 会往 %TEMP% 写（沙箱拒绝）
    tmp = ROOT / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for name in ("TEMP", "TMP", "TMPDIR"):
        os.environ[name] = str(tmp)

    cuda = ROOT / "tools" / "cuda-12.8"
    if cuda.exists():
        os.environ["CUDA_HOME"] = str(cuda)
        os.environ["CUDA_PATH"] = str(cuda)
        prefix = [str(cuda / "bin"), str(cuda / "nvvm" / "bin")]
    else:
        prefix = []
    prefix.insert(0, str(ROOT / ".venv" / "Scripts"))
    os.environ["PATH"] = ";".join(prefix + [os.environ.get("PATH", "")])

    # sitecustomize 更早就 import 了 torch，cpp_extension.CUDA_HOME 已被系统 CUDA（用户环境
    # 变量 CUDA_HOME 指向 C:Program Files...12.8）固化，这里强制改回仓库内自组装的版本。
    if cuda.exists():
        try:
            from torch.utils import cpp_extension as _ce

            _ce.CUDA_HOME = str(cuda)
        except Exception:
            pass

    if not shutil.which("cl"):
        _capture_vcvars()
        # vcvars64.bat 会按注册表探测系统 CUDA（C:Program Files...12.8）并覆盖
        # CUDA_HOME / CUDA_PATH / PATH，这里强制改回仓库内自组装的 CUDA 12.8。
        if cuda.exists():
            os.environ["CUDA_HOME"] = str(cuda)
            os.environ["CUDA_PATH"] = str(cuda)
            os.environ["PATH"] = ";".join(
                [str(ROOT / ".venv" / "Scripts"), str(cuda / "bin"), str(cuda / "nvvm" / "bin")]
                + [os.environ.get("PATH", "")]
            )


def find_exe(name: str) -> str:
    local = ROOT / ".venv" / "Scripts" / f"{name}.exe"
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    raise SystemExit(f"[错误] 找不到 {name}，请先运行 scripts/setup-env.ps1")


def human(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds != seconds:
        return "  --:--"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class Tracker:
    """解析 ns-train 日志，维护进度与指标。"""

    def __init__(self, total: int):
        self.total = max(int(total), 1)
        self.step = 0
        self.percent = 0.0
        self.started = time.time()
        self.psnr: float | None = None
        self.history: list[dict] = []
        self.last_line = ""
        self.columns: list[str] = []
        self._last_hist_step = -1

    def feed(self, raw: str) -> None:
        line = ANSI_RE.sub("", raw).rstrip()
        if not line.strip():
            return
        self.last_line = line.strip()[:300]

        if "Step (% Done)" in line:
            self.columns = [line[i:i + 20].strip() for i in range(20, len(line), 21)]
            return

        m = STEP_RE.match(line)
        if not m:
            return

        self.step = int(m.group(1))
        try:
            self.percent = float(m.group(2))
        except ValueError:
            self.percent = 100.0 * self.step / self.total
        if self.percent <= 0 and self.step:
            self.percent = 100.0 * self.step / self.total

        if self.columns:
            for i, name in enumerate(self.columns):
                chunk = line[20 + 21 * i: 20 + 21 * i + 20].strip()
                if "PSNR" in name and chunk:
                    try:
                        value = float(chunk)
                    except ValueError:
                        continue
                    if value == value:
                        self._record_psnr(value)

        # 表头往往只在第一屏打印，后面新增的 Test PSNR 列不会出现在 self.columns 里。
        # 兜底：日志里唯一那种「4 位小数的纯数值」就是 PSNR（时间是 X s, XXX ms，Rays 是 5.66 M）
        if not any("PSNR" in c for c in self.columns):
            hits = re.findall(r"(?<![\d.])(\d+\.\d{4})(?![\d.])", line)
            if hits:
                try:
                    self._record_psnr(float(hits[-1]))
                except ValueError:
                    pass

    def _record_psnr(self, value: float) -> None:
        self.psnr = value
        if self.step != self._last_hist_step:
            self._last_hist_step = self.step
            self.history.append({"step": self.step, "psnr": round(value, 4)})
            self.history = self.history[-200:]

    def snapshot(self, state: str, **extra) -> dict:
        elapsed = extra.pop("elapsed", time.time() - self.started)
        percent = min(max(self.percent, 0.0), 100.0)
        eta = None
        if percent > 1:
            eta = elapsed * (100.0 - percent) / percent
        data = {
            "state": state,
            "step": self.step,
            "total": self.total,
            "percent": round(percent, 2),
            "elapsed_s": round(elapsed, 1),
            "eta_s": None if eta is None else round(eta, 1),
            "psnr": self.psnr,
            "psnr_history": self.history,
            "last_line": self.last_line,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        data.update(extra)
        return data


def draw_bar(snap: dict) -> str:
    width = 32
    filled = int(width * snap["percent"] / 100.0)
    bar = "█" * filled + "─" * (width - filled)
    psnr = f"  测试PSNR {snap['psnr']:.2f}" if snap.get("psnr") else ""
    return (f"\r[{bar}] {snap['percent']:5.1f}%  "
            f"{snap['step']}/{snap['total']}  "
            f"已用 {human(snap['elapsed_s'])}  剩余 {human(snap['eta_s'])}{psnr}")


def write_status(path: Path, snap: dict) -> None:
    """原子写状态快照。

    Windows 上 os.replace 需要目标文件的 FILE_SHARE_DELETE；GUI 每秒都在读
    status.json，偶尔会撞上“另一个进程正打开着它”，于是 replace 抛
    PermissionError 并连带把训练启动器打死（子进程变孤儿继续占显存）。
    这里最多重试 8 次，彻底失败也只是丢一帧快照，绝不能中断训练。
    """
    payload = json.dumps(snap, ensure_ascii=False, indent=2)
    tmp = path.with_suffix(".tmp")
    for attempt in range(8):
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(path)
            return
        except (PermissionError, OSError):
            time.sleep(0.02 * (attempt + 1))
    # 实在写不进去：直接用非原子写兜底，读端可能读到半个文件，但由读端容错
    try:
        path.write_text(payload, encoding="utf-8")
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="带进度条的 nerfstudio 训练启动器")
    parser.add_argument("--model", default="nerfacto", help="nerfacto / splatfacto / ...")
    parser.add_argument("--data", required=True, help="含 transforms.json / transforms_train.json 的目录")
    parser.add_argument("--iters", type=int, default=5000)
    parser.add_argument("--res-scale", type=float, default=1.0, help="相机分辨率缩放系数")
    parser.add_argument("--rays", type=int, default=None, help="每批光线数（显存不足时调小）")
    parser.add_argument("--output-dir", default="outputs/ns")
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--vis", default="tensorboard", help="tensorboard / viewer / none")
    parser.add_argument("--extra", action="append", default=[], help="透传给 ns-train 的参数（放在 dataparser 子命令之前）")
    parser.add_argument(
        "--all-frames",
        action="store_true",
        help="所有图都参与训练（等价于在命令最后加 nerfstudio-data --eval-mode all）",
    )
    parser.add_argument(
        "--dp-args",
        action="append",
        default=[],
        help="透传给 dataparser 子命令的参数（放在 nerfstudio-data 之后），例如 --dp-args=--orientation-method --dp-args=none",
    )
    parser.add_argument("--parser", default="nerfstudio-data",
                        help="dataparser 子命令：nerfstudio-data（transforms.json）或 blender-data（transforms_train.json）")
    parser.add_argument("--echo", action="store_true", help="把子进程输出同时打到终端")
    args = parser.parse_args(argv)

    _reconfig_stdio()
    prepare_env()

    data = (ROOT / args.data).resolve() if not Path(args.data).is_absolute() else Path(args.data)
    if not ((data / "transforms.json").exists() or (data / "transforms_train.json").exists()):
        raise SystemExit(f"[错误] {data} 下没有 transforms.json / transforms_train.json")

    exp = args.experiment_name or f"{args.model}-{data.name}"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS_DIR / f"{stamp}_{args.model}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    status_path = run_dir / "status.json"

    cmd = [
        find_exe("ns-train"), args.model,
        "--data", str(data),
        "--output-dir", str(ROOT / args.output_dir),
        "--experiment-name", exp,
        "--max-num-iterations", str(args.iters),
        "--logging.local-writer.max-log-size", "0",
    ]
    if args.vis != "none":
        cmd += ["--vis", args.vis]
    if args.res_scale and abs(args.res_scale - 1.0) > 1e-6:
        cmd += ["--pipeline.datamanager.camera-res-scale-factor", f"{args.res_scale}"]
    if args.rays:
        cmd += ["--pipeline.datamanager.train-num-rays-per-batch", str(args.rays)]
    # 本机 tiny-cuda-nn 是 encodings-only 编译（CUTLASS 版本不匹配，未编进融合 MLP）。
    # nerfacto 默认 implementation=tcnn 会去构造 tcnn.NetworkWithInputEncoding 而报
    # "tiny-cuda-nn was not compiled with neural network support"，因此这里自动改用 torch MLP；
    # 哈希编码仍然由 tcnn 提供，速度只差一点，显存反而更省。
    if args.model.startswith("nerfacto") and not any("implementation" in a for a in args.extra):
        cmd += ["--pipeline.model.implementation", "torch"]
        print("[提示] tiny-cuda-nn 仅含编码器（无融合 MLP），本次 nerfacto 使用 torch MLP（哈希编码仍为 tcnn）")
    cmd += args.extra
    # dataparser 在 ns-train 的命令行上是位置子命令，必须放在所有选项之后；
    # 默认 eval_mode=fraction 会挖掉部分图，环绕视频经过这些方向时会渲染成噪声。
    if args.all_frames or args.dp_args or args.parser != "nerfstudio-data":
        cmd += [args.parser]
        if args.all_frames and args.parser == "nerfstudio-data":
            cmd += ["--eval-mode", "all"]
            print("[提示] 所有图参与训练（dataparser 子命令放在命令末尾）")
        cmd += args.dp_args

    tracker = Tracker(args.iters)
    base = {
        "model": args.model,
        "data": str(data),
        "iters": args.iters,
        "experiment": exp,
        "run_dir": str(run_dir),
        "log_path": str(log_path),
        "cmd": cmd,
    }
    write_status(status_path, tracker.snapshot("starting", **base))
    print(f"[目录] {run_dir}")
    print(f"[命令] {' '.join(cmd)}")

    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        creationflags=creationflags,
    )
    base["pid"] = proc.pid

    config_path: Path | None = None
    stop = threading.Event()

    started = time.time()

    def watch_config() -> None:
        """后台找 nerfstudio 生成的 config.yml，供 GUI 渲染/viewer 使用。

        只认本轮启动之后写出的：实验目录 outputs/ns/<exp>/ 下堆着历次实验，按 mtime
        取最新时，本轮 nerfstudio 还没写出 config.yml 的那几秒会拿到上一轮的，
        GUI 用它拉起 ns-preview 就会一直盯旧目录的 nerfstudio_models，
        实时预览永远停在上一轮最后一个 checkpoint（本轮实测踩到）。
        """
        nonlocal config_path
        exp_root = ROOT / args.output_dir / exp
        while not stop.is_set():
            found = []
            for p in exp_root.glob("**/config.yml"):
                try:
                    if p.stat().st_mtime >= started - 60.0:
                        found.append(p)
                except OSError:
                    pass
            if found:
                config_path = max(found, key=lambda p: p.stat().st_mtime)
            stop.wait(2.0)

    threading.Thread(target=watch_config, daemon=True).start()

    tb_lock = threading.Lock()

    def watch_tb() -> None:
        """后台读 tensorboard 事件文件里的 PSNR（控制台表格不一定打印这一列）。"""
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        except Exception:
            return
        exp_root = ROOT / args.output_dir / exp
        last_file = None
        acc = None
        while not stop.is_set():
            files = sorted(exp_root.glob("**/events.out.tfevents.*"), key=lambda p: p.stat().st_mtime)
            if files:
                latest = files[-1]
                if latest != last_file:
                    acc = EventAccumulator(str(latest), size_guidance={"scalars": 0})
                    last_file = latest
                try:
                    acc.Reload()
                    tags = acc.Tags().get("scalars", [])
                    tag = None
                    for cand in ("Eval Images Metrics/psnr", "Train Metrics Dict/psnr"):
                        if cand in tags:
                            tag = cand
                            break
                    if tag:
                        evs = acc.Scalars(tag)
                        if evs:
                            with tb_lock:
                                tracker.psnr = evs[-1].value
                                tracker.history = [
                                    {"step": e.step, "psnr": round(e.value, 4)} for e in evs
                                ][-200:]
                except Exception:
                    pass
            stop.wait(5.0)

    threading.Thread(target=watch_tb, daemon=True).start()

    # 优雅停止：GUI 在运行目录里放一个 stop.flag，这里轮询并终止自己的子进程。
    # （沙箱/权限受限时 GUI 侧 taskkill 会被拒，但父杀自己的子进程永远允许）
    stop_flag = run_dir / "stop.flag"

    def watch_stop_flag() -> None:
        while proc.poll() is None and not stop.is_set():
            if stop_flag.exists():
                print("\n[停止] 收到 stop.flag，正在结束训练进程 ...")
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return
            time.sleep(1.0)

    threading.Thread(target=watch_stop_flag, daemon=True).start()

    state = "running"
    last_write = 0.0
    try:
        assert proc.stdout is not None
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            for raw in proc.stdout:
                log.write(raw)
                log.flush()
                tracker.feed(raw)
                if args.echo:
                    sys.stdout.write(raw)
                now = time.time()
                if now - last_write > 0.4:
                    snap = tracker.snapshot(state, config=str(config_path) if config_path else None, **base)
                    write_status(status_path, snap)
                    if not args.echo:
                        sys.stdout.write(draw_bar(snap) + "   ")
                        sys.stdout.flush()
                    last_write = now
        code = proc.wait()
    except KeyboardInterrupt:
        print("\n[中断] 正在结束训练进程 ...")
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        code = -2
    finally:
        stop.set()

    if stop_flag.exists() and code != 0:
        # 被 stop.flag 请求终止：统一记成 stopped，而不是 failed。
        # 注意 code == 0 时不能改写：GUI 里晚到的「停止」会在训练已经跑完之后
        # 才落下 stop.flag，若照旧覆盖成 -2，一次完整训练会被记成 stopped。
        code = -2
    state = "finished" if code == 0 else ("stopped" if code == -2 else "failed")
    snap = tracker.snapshot(state, config=str(config_path) if config_path else None,
                            exit_code=code, **base)
    if code == 0:  # 训练正常结束：进度条收尾到 100%
        snap["step"] = snap["total"]
        snap["percent"] = 100.0
        snap["eta_s"] = 0.0
    write_status(status_path, snap)
    if not args.echo:
        sys.stdout.write("\r" + " " * 110 + "\r")
    print(draw_bar(snap))
    print(f"[{state}] 退出码 {code}，日志 {log_path}")
    if code != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
        print("[日志尾部]")
        print("\n".join(tail))
        hint = diagnose("\n".join(tail))
        if hint:
            print()
            print(hint)
    return 0 if code == 0 else 1


def diagnose(text: str) -> str:
    """把常见崩溃翻译成可操作的中文提示。"""
    if "parallel_datamanager" in text and "WinError 5" in text:
        return (
            "[诊断] nerfacto 用的 ParallelDataManager 要在多进程间开 Windows 命名管道，"
            "而当前这个终端环境禁止创建命名管道（受限令牌 / 沙箱）。\n"
            "  出路一：换 splatfacto（用 FullImageDatamanager，不需要多进程管道，本机可用）：\n"
            "    .venv\\Scripts\\python.exe scripts\\ns-run.py --model splatfacto "
            "--data data/synthetic_tex_ns --iters 3000\n"
            "  出路二：在你自己的 PowerShell 窗口里跑 nerfacto（普通终端没有命名管道限制）：\n"
            "    .venv\\Scripts\\python.exe scripts\\ns-run.py --model nerfacto "
            "--data data/synthetic_tex_ns --iters 20000 --res-scale 0.5"
        )
    if "CUDA_HOME" in text or "nvcc" in text.lower():
        return ("[诊断] 编译期报错，先确认 CUDA_HOME=tools\\cuda-12.8 且 PATH 里有 "
                "tools\\cuda-12.8\\bin 与 nvvm\\bin；ns-run.py 已自动注入，"
                "若仍失败请看上面第一条错误。")
    if "out of memory" in text.lower() or "CUDA out of memory" in text:
        return ("[诊断] 显存不足：把 --res-scale 降到 0.25，或减少 "
                "--pipeline.datamanager.train-num-rays-per-batch。")
    return ""


if __name__ == "__main__":
    sys.exit(main())
