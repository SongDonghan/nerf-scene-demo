"""Streamlit 训练控制台：选数据集、启动训练、看进度条与 PSNR、渲染视频、开 viewer。

启动：
    pwsh -File scripts\start-gui.ps1
或：
    .venv\Scripts\streamlit.exe run scripts\ns-gui.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "outputs" / "_runs"
NO_WINDOW = 0x08000000 if os.name == "nt" else 0

st.set_page_config(page_title="NeRF 训练控制台", page_icon="🧠", layout="wide")


# ---------------------------------------------------------------- 环境与数据
def datasets() -> list:
    return sorted(str(p.parent.relative_to(ROOT)).replace("\\", "/")
                  for p in (ROOT / "data").glob("*/transforms.json"))


def latest_status():
    files = sorted(RUNS.glob("*/status.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        return None, None
    try:
        return files[-1], json.loads(files[-1].read_text(encoding="utf-8"))
    except Exception:
        return files[-1], None


def gpu_info() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW,
        ).stdout.strip().splitlines()
    except Exception as exc:
        return "GPU 信息不可用：" + str(exc)
    if not out:
        return "GPU 信息不可用"
    name, used, total, util = [x.strip() for x in out[0].split(",")]
    return f"{name} · 显存 {used}/{total} MiB · 利用率 {util}%"


def is_alive(pid) -> bool:
    if not pid:
        return False
    try:
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                             capture_output=True, text=True, timeout=15,
                             creationflags=NO_WINDOW).stdout
        return str(pid) in out
    except Exception:
        return False


def human(sec) -> str:
    if sec is None:
        return "--:--"
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def tool_env() -> dict:
    """和 ns-run.py 一致的缓存重定向：沙箱下用户目录的缓存目录写不进去。"""
    env = dict(os.environ)
    cache = ROOT / "tools" / "cache"
    env.update({
        "TORCH_HOME": str(cache / "torch"),
        "HF_HOME": str(cache / "hf"),
        "MPLCONFIGDIR": str(cache / "mpl"),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "TORCH_CUDA_ARCHITECTURES": "120",
        "TEMP": str(ROOT / ".tmp"),
        "TMP": str(ROOT / ".tmp"),
    })
    for key in ("TORCH_HOME", "HF_HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


def spawn(cmd, log_file=None):
    log = None
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log = log_file.open("w", encoding="utf-8", errors="replace")
    return subprocess.Popen(
        cmd, cwd=str(ROOT),
        stdout=log or subprocess.DEVNULL,
        stderr=subprocess.STDOUT if log else subprocess.DEVNULL,
        stdin=subprocess.DEVNULL, creationflags=NO_WINDOW, env=tool_env(),
    )


# ---------------------------------------------------------------- 侧边栏：配置
st.sidebar.title("🧠 NeRF 训练控制台")
st.sidebar.caption("nerfstudio · nerfacto / splatfacto")

data_opts = datasets()
st.sidebar.subheader("1. 数据集")
if data_opts:
    data_choice = st.sidebar.selectbox("选择 transforms.json 所在目录", data_opts,
                                       index=max(0, len(data_opts) - 1))
else:
    data_choice = st.sidebar.text_input("数据目录", "data/synthetic_tex_ns")
    st.sidebar.warning("data/ 下还没找到 transforms.json")

model = st.sidebar.selectbox("2. 模型", ["splatfacto", "nerfacto"], index=0)
if model == "nerfacto":
    st.sidebar.caption("nerfacto 用多进程管道取数据；若 1 秒内就失败，多半是命名管道被禁，改选 splatfacto")
    st.sidebar.caption("⚠ 本机实测：7000 迭代要 34 分钟且 PSNR 只有 17.4（同一份数据 splatfacto 2.5 分钟 / 21.5），"
                       "M3 后已弃用，仅作原理对照")
else:
    st.sidebar.caption("splatfacto 单进程读图，兼容性最好；首次运行会现编译 gsplat kernel，慢几分钟")
iters = st.sidebar.number_input("3. 迭代次数", 50, 60000, 3000, step=500)
res_scale = st.sidebar.select_slider("4. 分辨率缩放（显存不足就调小）",
                                     options=[0.25, 0.5, 0.75, 1.0], value=0.5)
vis = st.sidebar.selectbox("5. 可视化后端", ["tensorboard", "none", "viewer"], index=0)
default_exp = model + "-" + (Path(data_choice).name if data_choice else "scene")
exp = st.sidebar.text_input("6. 实验名", default_exp)
all_frames = st.sidebar.checkbox("所有图参与训练（推荐）", value=True,
                                 help="默认 dataparser 会挖掉约 10% 的图做 eval，环绕视频经过这些方向会渲染成噪声")

with st.sidebar.expander("环境自检"):
    if st.button("跑一遍 check-env8.py", use_container_width=True):
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / "check-env8.py")],
                             cwd=str(ROOT), capture_output=True, text=True,
                             encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        st.code((res.stdout or "") + (res.stderr or ""), language="text")

launch = st.sidebar.button("▶ 开始训练", type="primary", use_container_width=True)

if launch:
    cmd = [sys.executable, str(ROOT / "scripts" / "ns-run.py"),
           "--model", model, "--data", data_choice, "--iters", str(iters),
           "--res-scale", str(res_scale), "--experiment-name", exp, "--vis", vis]
    if all_frames:
        cmd.append("--all-frames")
    proc = spawn(cmd)
    st.session_state["last_launch"] = {"pid": proc.pid,
                                       "at": datetime.now().isoformat(timespec="seconds")}
    time.sleep(0.6)
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("环境")
st.sidebar.caption(gpu_info())
if (ROOT / ".venv" / "Scripts" / "ns-train.exe").exists():
    st.sidebar.caption("ns-train 就绪")
else:
    st.sidebar.caption("ns-train 未找到")


# ---------------------------------------------------------------- 主面板
@st.fragment(run_every=1.5)
def status_panel() -> None:
    path, s = latest_status()
    if not s:
        st.info("还没有训练记录。在左侧选好数据集后点「开始训练」。")
        return

    state = s.get("state", "?")
    pid = s.get("pid")
    running = state in ("starting", "running") and is_alive(pid)
    icon = {"finished": "✅", "failed": "❌", "stopped": "⏹",
            "running": "🏃", "starting": "⏳"}.get(state, "•")

    left, right = st.columns([3, 1])
    with left:
        st.markdown(f"### {icon} {s.get('experiment','')} · {s.get('model','')}")
    with right:
        st.caption(f"pid {pid} · 更新于 {s.get('updated_at','')}")

    st.progress(min(max(s.get("percent", 0.0) / 100.0, 0.0), 1.0),
                text=f"{s.get('percent',0):.1f}% · {s.get('step',0)}/{s.get('total',0)} 迭代")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("已用时间", human(s.get("elapsed_s")))
    c2.metric("预计剩余", human(s.get("eta_s")) if running else "--")
    c3.metric("测试 PSNR", f"{s['psnr']:.2f}" if s.get("psnr") else "—")
    c4.metric("状态", {"running": "训练中", "finished": "已完成", "failed": "失败",
                       "stopped": "已停止", "starting": "启动中"}.get(state, state))

    hist = s.get("psnr_history") or []
    if len(hist) >= 2:
        st.line_chart({"PSNR": [h["psnr"] for h in hist]}, height=220)
    else:
        st.caption("等待第一条 PSNR 记录 … 当前日志：" + str(s.get("last_line", ""))[:120])

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("⏹ 停止训练", disabled=not running):
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, creationflags=NO_WINDOW)
        st.toast("已发送停止指令")
    if b2.button("📂 打开运行目录"):
        os.startfile(str(Path(s.get("run_dir", ROOT))))
    if b3.button("📜 打开日志"):
        os.startfile(str(Path(s.get("log_path", ROOT))))

    cfg = s.get("config")
    st.markdown("#### 训练产物")
    d1, d2, d3 = st.columns(3)
    if d1.button("🎬 渲染环绕视频", disabled=not cfg):
        with st.spinner("正在渲染环绕视频，可能要几分钟 …"):
            out_dir = ROOT / "renders"
            out_dir.mkdir(exist_ok=True)
            target = out_dir / (str(s.get("experiment", "render")) + "_orbit.mp4")
            # 不用 ns-render spiral：它不支持 splatfacto 的 FullImageDatamanager（render.py:673 assert），
            # 且 get_spiral_path 的半径是相机局部坐标下的绝对量，默认 0.35 会把镜头送进模型里。
            res = subprocess.run(
                [str(ROOT / ".venv" / "Scripts" / "python.exe"), str(ROOT / "scripts" / "ns-video.py"),
                 "--load-config", str(cfg), "--output-path", str(target),
                 "--num-frames", "240", "--turns", "1"],
                cwd=str(ROOT), capture_output=True, text=True,
                encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
                env=tool_env(),
            )
        if target.exists():
            st.success("已生成 " + target.name)
            st.video(str(target))
        else:
            st.error("渲染失败")
            st.code(((res.stdout or "") + (res.stderr or ""))[-1500:])
    if d2.button("🌐 打开 viewer", disabled=not cfg):
        spawn([str(ROOT / ".venv" / "Scripts" / "ns-viewer.exe"),
               "--load-config", str(cfg)])
        st.info("viewer 启动中，约 10 秒后访问 http://localhost:7007")
    if d3.button("📊 打开 TensorBoard"):
        spawn([str(ROOT / ".venv" / "Scripts" / "tensorboard.exe"),
               "--logdir", str(ROOT / "outputs" / "ns"), "--port", "6006"])
        st.info("TensorBoard 启动中，访问 http://localhost:6006")

    with st.expander("运行详情 / 日志尾部", expanded=False):
        cmd = s.get("cmd")
        st.code(" ".join(cmd) if isinstance(cmd, list) else str(cmd), language="bash")
        log_path = Path(s.get("log_path", ""))
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
            st.code("\n".join(tail) or "(空)", language="text")


status_panel()

st.markdown("---")
with st.expander("📚 历史运行"):
    runs = sorted(RUNS.glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not runs:
        st.caption("暂无记录")
    else:
        pick = st.selectbox("选择一次运行", [p.parent.name for p in runs], index=0)
        s = json.loads((RUNS / pick / "status.json").read_text(encoding="utf-8"))
        st.json({k: s.get(k) for k in ("state", "model", "experiment", "percent", "step",
                                       "total", "psnr", "elapsed_s", "exit_code", "updated_at")})
        log_path = RUNS / pick / "train.log"
        if log_path.exists():
            st.code("\n".join(log_path.read_text(encoding="utf-8",
                                                 errors="replace").splitlines()[-30:]),
                    language="text")
