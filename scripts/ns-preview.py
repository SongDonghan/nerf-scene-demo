"""训练中间产物渲染器：一边训练，一边把「当前 checkpoint」渲成几张固定视角的图。

为什么需要：nerfstudio 训练时只在日志里给一个 PSNR 数字，观众看不到「慢慢变清晰」的过程。
这个脚本常驻后台，加载一次 pipeline，然后轮询 nerfstudio_models/ 里最新的 checkpoint
（trainer 默认 steps_per_save=1000 存一次），每次出现新 ckpt 就把 3 个固定训练视角
渲成 PNG，写进 <run_dir>/preview/。

GUI（scripts/ns-gui.py）读 preview/index.json 做时间轴；训练结束后这些帧就是
「清晰度演进」的现成素材。

用法：
    .venv\Scripts\python.exe scripts/ns-preview.py ^
        --load-config outputs/ns/<exp>/splatfacto/<ts>/config.yml ^
        --out-dir outputs/_runs/<run>/preview --views 3 --res-scale 0.6
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_ns_run():
    spec = importlib.util.spec_from_file_location("ns_run", ROOT / "scripts" / "ns-run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load-config", required=True, help="ns-train 生成的 config.yml")
    ap.add_argument("--out-dir", required=True, help="预览帧输出目录")
    ap.add_argument("--views", type=int, default=3, help="每步渲染几个固定视角")
    ap.add_argument("--res-scale", type=float, default=0.6, help="预览分辨率缩放（省显存）")
    ap.add_argument("--poll", type=float, default=2.0, help="轮询新 checkpoint 的间隔（秒）")
    ap.add_argument("--keep", type=int, default=400, help="最多保留多少帧文件（超了删最旧的）")
    ap.add_argument("--once", action="store_true", help="只渲一次就退出（调试用）")
    args = ap.parse_args()

    mod = load_ns_run()
    mod.prepare_env()

    # 中文 Windows 上 rich 走 legacy 渲染，打印 ✅ 会 UnicodeEncodeError(gbk)；
    # 必须同时改标准输出编码和 rich 的 legacy 开关（见 docs/DEVELOPMENT.md 坑 15）。
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        from nerfstudio.utils import rich_utils
        rich_utils.CONSOLE.legacy_windows = False
    except Exception:
        pass

    import torch
    from nerfstudio.utils.eval_utils import eval_setup

    config_path = Path(args.load_config).resolve()
    out_dir = Path(args.out_dir).resolve()
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    ckpt_dir = config_path.parent / "nerfstudio_models"

    log_path = out_dir / "worker.log"

    def log(msg: str) -> None:
        line = time.strftime("[%H:%M:%S] ") + msg
        print(line, flush=True)
        try:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    log("加载 pipeline：%s" % config_path)
    try:
        _cfg, pipeline, _ckpt, _step = eval_setup(config_path, test_mode="test")
    except Exception as exc:  # 显存不足最常见
        log("加载失败（%s）。实时预览需要额外显存，可先关掉浏览器或降低 --res-scale。" % exc)
        return 2

    dataset = getattr(pipeline.datamanager, "eval_dataset", None)
    if dataset is None or len(dataset) == 0:
        dataset = pipeline.datamanager.train_dataset
    n = len(dataset)
    idxs = [round(i * (n - 1) / max(args.views - 1, 1)) for i in range(args.views)] if args.views > 1 else [0]
    idxs = sorted(set(idxs))
    cams = []
    for i in idxs:
        cam = dataset.cameras[i : i + 1].to(pipeline.device)
        # 注意：Cameras.rescale_output_resolution 是原地修改、返回 None
        if abs(args.res_scale - 1.0) > 1e-6:
            cam.rescale_output_resolution(args.res_scale)
        cams.append((i, cam))
    log("固定视角 = %s（数据 %d 张），预览分辨率 x%.2f" % (idxs, n, args.res_scale))

    index_path = out_dir / "index.json"
    try:
        entries = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        entries = []

    # 训练结束/被停止后自动退出，避免留下占着显存的孤儿 worker。
    status_path = ckpt_dir.parent / "status.json"

    def run_active() -> bool:
        try:
            st = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            return True  # 读不到就先继续等（训练可能还没写出状态）
        if st.get("state") not in ("running", "starting"):
            return False
        return time.time() - status_path.stat().st_mtime < 180

    last_mtime = -1.0
    while True:
        if not run_active():
            log("训练已结束，worker 退出。")
            return 0
        ckpts = sorted(ckpt_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime) if ckpt_dir.exists() else []
        if not ckpts:
            if args.once:
                log("还没有 checkpoint（训练刚起步），退出。")
                return 0
            time.sleep(args.poll)
            continue
        newest = ckpts[-1]
        mt = newest.stat().st_mtime
        if mt <= last_mtime and not (args.once and last_mtime < 0):
            if args.once:
                break
            time.sleep(args.poll)
            continue
        last_mtime = mt
        step = int(newest.stem.split("-")[-1])
        try:
            state = torch.load(newest, map_location="cpu")
            pipeline.load_state_dict(state["pipeline"])
            files = []
            for i, cam in cams:
                with torch.no_grad():
                    rgb = pipeline.model.get_outputs_for_camera(cam)["rgb"]
                img = (rgb.clamp(0, 1).cpu().numpy() * 255).astype("uint8")
                from PIL import Image
                name = "frame_%06d_%d.png" % (step, i)
                Image.fromarray(img).save(out_dir / "frames" / name)
                Image.fromarray(img).save(out_dir / ("latest_%d.png" % i))
                files.append("frames/" + name)
            if entries and entries[-1].get("step") == step:  # 同一个 ckpt 被重写两次，别重复记账
                entries[-1] = {"step": step, "ts": time.time(), "files": files}
            else:
                entries.append({"step": step, "ts": time.time(), "files": files})
            entries = entries[-args.keep:]
            tmp = index_path.with_suffix(".tmp")
            # 同 write_status：GUI 可能在读 index.json，Windows 的 os.replace 会撞车
            for attempt in range(6):
                try:
                    tmp.write_text(json.dumps(entries, indent=1), encoding="utf-8")
                    os.replace(tmp, index_path)
                    break
                except OSError:
                    time.sleep(0.03 * (attempt + 1))
            log("step %d 已渲染 %d 帧" % (step, len(files)))
        except Exception as exc:
            log("step %d 渲染失败：%s" % (step, exc))
        if args.once:
            break
        time.sleep(args.poll)

    log("退出")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
