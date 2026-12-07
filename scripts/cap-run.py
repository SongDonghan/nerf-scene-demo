#!/usr/bin/env python
"""采集页的一步执行器。

一次只跑一步，全部输出打到 stdout（ns-gui.py 会把子进程的输出直接写进
data/capture/<会话>/run.log，页面右侧那个「命令行输出」面板看的就是它）。
每一步都调项目里已有的脚本，不另写一套算法；没脚本的一步会明说没接，
而不是假装跑过。

用法：
  python scripts/cap-run.py --name zhangsan --step frames
  python scripts/cap-run.py --name zhangsan --step auto      # 只推进「下一步」
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
NS_PROCESS = ROOT / ".venv" / "Scripts" / "ns-process-data.exe"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

# COLMAP 是仓库里自带的；必须先放 colmap-shim：nerfstudio 1.1.5 传的是 COLMAP 3.x 的参数名，
# COLMAP 4.2 会以 "unrecognised option '--SiftExtraction.use_gpu'" 直接失败，垫片负责改名
_COLMAP_DIRS = [ROOT / "tools" / "colmap-shim", ROOT / "tools" / "colmap" / "bin"]
_paths = [str(p) for p in _COLMAP_DIRS if p.is_dir()]
if _paths:
    os.environ["PATH"] = os.pathsep.join(_paths + [os.environ.get("PATH", "")])

# nerfstudio 用 appdirs 把缓存放到 %LOCALAPPDATA%\nerfstudio，桌面沙箱里没写权限；
# 指到仓库内的 .cache 下，既能写也不会把模型缓存撒到用户目录
_la = ROOT / ".cache" / "localappdata"
_la.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(_la)
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def say(msg: str) -> None:
    print(msg, flush=True)


def run(cmd, env=None) -> None:
    say("$ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], cwd=str(ROOT), check=True, env=env)


def py(name: str) -> str:
    return str(ROOT / "scripts" / name)


# rembg / mediapipe 装在 .venv-cv 里，主 venv 没有；按脚本挑解释器
CV_PY = ROOT / ".venv-cv" / "Scripts" / "python.exe"
CV_SCRIPTS = {"person-mask.py", "person-keypoints.py"}


def interp(script: str) -> str:
    if script in CV_SCRIPTS and CV_PY.is_file():
        return str(CV_PY)
    return PY


def dirs(name: str):
    """四个目录：收素材的原始区、重建数据集、产物区。"""
    raw = ROOT / "data" / "capture" / name / "raw"
    ns = ROOT / "data" / "ns" / name
    anny = ROOT / "data" / "anny" / name
    return raw, ns, anny


def count(d: Path, exts) -> int:
    if not d.is_dir():
        return 0
    return sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in exts)


# ---------------------------------------------------------------- 素材 → 帧

def step_frames(name: str) -> None:
    """收素材 → data/ns/<会话>/images：图片直接拷，视频按 3 fps 抽帧。"""
    raw, ns, _ = dirs(name)
    if not raw.is_dir():
        raise SystemExit(f"没有 {raw.relative_to(ROOT)}，先上传素材")
    images = ns / "images"
    images.mkdir(parents=True, exist_ok=True)
    pics = sorted(f for f in raw.iterdir() if f.suffix.lower() in IMG_EXT)
    vids = sorted(f for f in raw.iterdir() if f.suffix.lower() in VIDEO_EXT)
    say(f"素材：{len(pics)} 张图 / {len(vids)} 段视频 -> {images.relative_to(ROOT)}")
    for f in pics:
        dst = images / f.name
        if not dst.is_file():
            shutil.copy2(f, dst)
    for f in vids:
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(f),
             "-vf", "fps=3,scale='min(1600,iw)':-2", "-q:v", "2",
             str(images / (f.stem + "_%04d.jpg"))])
    say(f"抽帧完成：{count(images, IMG_EXT)} 帧")


def step_detect(name: str) -> None:
    """人像掩膜（rembg）+ 17 个 COCO 关节（mediapipe）。"""
    _, ns, _ = dirs(name)
    if count(ns / "images", IMG_EXT) == 0:
        raise SystemExit("还没有帧，先跑「抽帧筛选」")
    # u2net 权重已经在仓库里（.tools/u2net），不然 rembg 会去 C:\Users\<你>\.u2net
    # 建缓存目录，沙箱里没写权限就报 WinError 5
    env = dict(os.environ, U2NET_HOME=str(ROOT / ".tools" / "u2net"))
    run([interp("person-mask.py"), py("person-mask.py"), "--data", str(ns)], env=env)
    run([interp("person-keypoints.py"), py("person-keypoints.py"), "--data", str(ns)])


def step_sfm(name: str) -> None:
    """COLMAP 增量式 SfM：帧 → 相机位姿 + transforms.json。"""
    _, ns, _ = dirs(name)
    images = ns / "images"
    if count(images, IMG_EXT) == 0:
        raise SystemExit("还没有帧，先跑「抽帧筛选」")
    if not NS_PROCESS.is_file():
        raise SystemExit(f"找不到 {NS_PROCESS}")
    n = count(images, IMG_EXT)
    # 默认的 vocab_tree 匹配要先下 100 万词的词表（还会往 %LOCALAPPDATA%\nerfstudio 写缓存，
    # 桌面沙箱里直接 PermissionError）。图不多就用 exhaustive，多就用 sequential，都不需要词表。
    matching = "exhaustive" if n <= 80 else "sequential"
    say(f"{n} 帧，匹配方式 {matching}")
    run([str(NS_PROCESS), "images", "--data", str(images), "--output-dir", str(ns),
         "--matching-method", matching])
    if not (ns / "transforms.json").is_file():
        raise SystemExit("COLMAP 跑完但没有 transforms.json，检查日志里的匹配/注册阶段")


def step_cloud(name: str) -> None:
    """场景：COLMAP 稀疏点云导出成 nerfstudio 数据集（本机没有 OpenMVS，不做稠密融合）。"""
    _, ns, _ = dirs(name)
    if (ns / "sparse_pc.ply").is_file():
        say(f"已经有 {ns.relative_to(ROOT)}/sparse_pc.ply，跳过")
        return
    model = ns / "colmap" / "sparse" / "0"
    if not (model / "images.bin").is_file() and not (model / "images.txt").is_file():
        raise SystemExit(f"没有 COLMAP 模型 {model.relative_to(ROOT)}，先跑「相机位姿」")
    say("说明：本机没装 OpenMVS，这一步导出的是 COLMAP 稀疏点云（够 splatfacto 初始化）")
    run([PY, py("colmap-to-ns.py"), "--src", str(ns), "--model", str(model), "--out", str(ns)])


def step_train(name: str) -> None:
    """3D Gaussian Splatting（nerfstudio splatfacto）。"""
    _, ns, _ = dirs(name)
    if not (ns / "transforms.json").is_file():
        raise SystemExit("没有 transforms.json，先跑「相机位姿」")
    run([PY, py("ns-run.py"), "--model", "splatfacto", "--data", str(ns),
         "--iters", "15000", "--output-dir", str(ROOT / "outputs" / "_runs"),
         "--experiment-name", name])


def _scene_exp_roots(name: str) -> list:
    """nerfstudio 的实验目录：outputs/ns/<exp>（实验名里带会话名）。"""
    out = []
    for base in (ROOT / "outputs" / "ns", ROOT / "outputs" / "_runs"):
        if not base.is_dir():
            continue
        for d in base.iterdir():
            if d.is_dir() and name in d.name:
                out.append(d)
    return sorted(out)


def _scene_config(name: str) -> Path | None:
    """这个会话最新的 config.yml。训练目录形如 outputs/ns/<exp>/<model>/<ts>/。"""
    from pathlib import Path as _P
    found = []
    for d in _scene_exp_roots(name):
        found.extend(d.glob("**/config.yml"))
    if not found:
        return None
    return max(found, key=lambda p: p.stat().st_mtime)


def step_preview(name: str) -> None:
    """场景：把检查点导成网页高斯（nsplat.py），/splat 页里直接转着看。

    训练时的实时预览 worker 已经在 <run>/preview/splat/step_* 写过分片，
    有就不重复导；没有才从 config.yml 重新导一份最新的。
    """
    _, ns, _ = dirs(name)
    runs_dir = ROOT / "outputs" / "_runs"
    run_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and name in d.name] if runs_dir.is_dir() else []
    run_dirs.sort(key=lambda p: p.stat().st_mtime)
    have = []
    for d in run_dirs:
        have.extend((d / "preview" / "splat").glob("step_*"))
    if have:
        say(f"已经有 {len(have)} 片高斯预览，跳过")
        return
    cfg = _scene_config(name)
    if cfg is None:
        raise SystemExit("找不到训练产出的 config.yml：这个会话还没跑完「训练」")
    if not run_dirs:
        raise SystemExit("outputs/_runs 下没有这个会话的训练目录")
    run_dir = run_dirs[-1]
    say(f"从 {cfg.relative_to(ROOT)} 导一份可交互高斯到 {run_dir.relative_to(ROOT)}/preview")
    run([PY, py("nsplat.py"), "--load-config", str(cfg), "--out", str(run_dir / "preview"),
         "--data", str(ns)])


def _person_cameras(name: str) -> tuple:
    """人物的相机模型与图片目录：优先去畸变后的稠密模型，其次原始稀疏模型。"""
    _, ns, _ = dirs(name)
    for model, images in ((ns / "dense" / "model-txt", ns / "dense" / "images"),
                          (ns / "colmap" / "model-txt", ns / "images")):
        if model.is_dir() and any(model.glob("*.txt")) and images.is_dir():
            return model, images
    return None, None


def step_head_dense(name: str) -> None:
    """人物稠密重建：点云 → 泊松封闭网格（head-build.py），产物 data/anny/<会话>/head.glb。"""
    _, ns, anny = dirs(name)
    pcd = ns / "dense" / "fused.ply"
    if not pcd.is_file():
        pcd = ns / "sparse_pc.ply"          # 没跑 COLMAP 稠密时用稀疏点云，也能出壳
    if not pcd.is_file():
        raise SystemExit(f"没有点云：先跑「稀疏重建」出 {ns.relative_to(ROOT)}/sparse_pc.ply，"
                         "或用 COLMAP 稠密重建出 dense/fused.ply")
    model, images = _person_cameras(name)
    if model is None:
        raise SystemExit(f"{ns.relative_to(ROOT)} 下没有 COLMAP 模型（model-txt）或图片目录，没法投影上色")
    anny.mkdir(parents=True, exist_ok=True)
    say(f"点云 {pcd.relative_to(ROOT)} · 相机 {model.relative_to(ROOT)}")
    run([PY, py("head-build.py"), "--dense", str(pcd), "--model", str(model),
         "--images", str(images), "--out", str(anny / "head.glb")])


def step_head_clean(name: str) -> None:
    """网格清理：删平面扇形、封小洞、Anny 内衬 + 五官对齐（head-fit.py）→ scan-head.glb。"""
    _, ns, anny = dirs(name)
    head = anny / "head.glb"
    if not head.is_file():
        raise SystemExit("还没有 head.glb，先跑「稠密重建」")
    model, images = _person_cameras(name)
    if model is None:
        raise SystemExit("没有 COLMAP 模型，三角化不出五官，没法对齐")
    has_rig = (anny / "rig.npz").is_file()
    rig = anny / "rig.npz" if has_rig else ROOT / "data" / "anny" / "person2" / "rig.npz"
    if not rig.is_file():
        raise SystemExit("没有 Anny 骨架 rig.npz，先跑「对齐绑骨」")
    run([PY, py("head-fit.py"), "--head", str(head), "--model", str(model),
         "--images", str(images), "--rig", str(rig), "--out", str(anny / "scan-head.glb"),
         "--preview", str(anny / "preview-fit.glb"), "--report", str(anny / "head-fit.json"),
         "--inner", "1" if has_rig else "0"])


def step_paint(name: str) -> None:
    """头部贴图：单帧图集 + 多视角烘焙。"""
    _, ns, anny = dirs(name)
    rig = anny / "rig-head.npz"
    if not rig.is_file():
        rig = anny / "rig.npz"
    if not rig.is_file():
        raise SystemExit("还没有 rig.npz，先跑「对齐绑骨」（它会先把 rig 建出来）")
    anny.mkdir(parents=True, exist_ok=True)
    run([PY, py("person-face-tex.py"), "--data", str(ns), "--rig", str(rig),
         "--frame", "0001.jpg", "--out", str(anny / "face-uv.npz"),
         "--atlas", str(anny / "face-atlas.png"), "--preview", str(anny / "preview.glb"),
         "--rig-out", str(anny / "rig-hair.npz")])
    if (anny / "rig-hair.npz").is_file():
        run([PY, py("person-face-multiview.py"), "--data", str(ns),
             "--rig", str(anny / "rig-hair.npz"), "--uv", str(anny / "face-uv.npz"),
             "--atlas", str(anny / "face-atlas.png"), "--out", str(anny / "face-atlas-mv.png"),
             "--out-json", str(anny / "face-mv.json"), "--views", "30"])


def step_fit(name: str) -> None:
    """体型拟合 + 骨架 + 头部贴图 + 三个动作的 GLB：整条 person-build 链。

    这一步会把已有的产物自动跳过，所以重复点只会补缺的那几步；但它一跑就要几十分钟
    （姿态拟合 25 分钟级别），素材不够的时候先拦住，别让人白等。
    """
    _, ns, _ = dirs(name)
    # 用 SfM 真正注册上的相机数判断，别看 images/ 里的文件个数
    # （ns-process-data 会把自己的中间图也拷进去，帧数会被抬高）
    registered = 0
    tf = ns / "transforms.json"
    if tf.is_file():
        try:
            registered = len(json.loads(tf.read_text(encoding="utf-8")).get("frames") or [])
        except Exception:
            registered = 0
    if registered < 12:
        raise SystemExit(f"位姿只注册上 {registered} 帧，person-build 拟合不出稳定体型，至少 12 帧再跑")
    run([PY, py("person-build.py"), "--name", name])


PERSON_STEPS = [
    ("frames", "抽帧筛选", lambda n: count(dirs(n)[1] / "images", IMG_EXT) > 0, step_frames),
    ("detect", "人脸检测", lambda n: (dirs(n)[1] / "masks" / "index.json").is_file(), step_detect),
    ("sfm", "稀疏重建", lambda n: (dirs(n)[1] / "transforms.json").is_file(), step_sfm),
    ("fit", "对齐绑骨", lambda n: any((dirs(n)[2]).glob("*_fit_tex.glb")) if dirs(n)[2].is_dir() else False, step_fit),
]

SCENE_STEPS = [
    ("frames", "抽帧筛选", lambda n: count(dirs(n)[1] / "images", IMG_EXT) > 0, step_frames),
    ("sfm", "相机位姿", lambda n: (dirs(n)[1] / "transforms.json").is_file(), step_sfm),
    ("dense", "稠密点云", lambda n: (dirs(n)[1] / "sparse_pc.ply").is_file(), step_cloud),
    ("train", "训练", lambda n: any((ROOT / "outputs" / "_runs").glob(f"*{n}*/point_cloud"))
     if (ROOT / "outputs" / "_runs").is_dir() else False, step_train),
    ("preview", "预览", lambda n: any(((d / "preview" / "splat").glob("step_*"))
     for d in (ROOT / "outputs" / "_runs").iterdir() if d.is_dir() and n in d.name)
     if (ROOT / "outputs" / "_runs").is_dir() else False, step_preview),
]

TABLE = {"person": PERSON_STEPS, "scene": SCENE_STEPS}

# 只在页面上单独点「跑」时执行的步骤：人物的稠密重建/清理与 person-build 有重叠，
# 放进 auto 序列会让没跑过 COLMAP 稠密重建的会话卡住，所以只接显式 --step。
EXTRA = {
    ("person", "dense"): ("稠密重建", step_head_dense),
    ("person", "clean"): ("网格清理", step_head_clean),
}

# 没有对应脚本的步骤：明说没接，别让按钮点了没反应
UNSUPPORTED = {
    ("person", "paint"): "上色并进 person-build 的头部贴图步骤（--step paint 单独调也行，但要先有 rig.npz）",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", default="", help="不填就按 data/capture/<会话>/kind.txt 判")
    ap.add_argument("--step", default="auto", help="一步的名字，或 auto（只推进下一步）")
    args = ap.parse_args()

    name = args.name.strip()
    if not name:
        raise SystemExit("会话名为空")
    kind = args.kind.strip().lower()
    if kind not in TABLE:
        kf = ROOT / "data" / "capture" / name / "kind.txt"
        kind = "person"
        if kf.is_file():
            kind = kf.read_text(encoding="utf-8").strip().lower() or "person"
        elif name.startswith("360_"):
            kind = "scene"
    steps = TABLE[kind]
    say(f"会话 {name}（{kind}）")

    if args.step != "auto":
        picked = [s for s in steps if s[0] == args.step]
        if not picked:
            # dense/clean 这些人物的补充步骤只走显式入口，不进 auto 序列
            extra = EXTRA.get((kind, args.step))
            if extra:
                say(f"[开始] {extra[0]}")
                extra[1](name)
                say("完成：" + extra[0])
                return 0
            hint = UNSUPPORTED.get((kind, args.step))
            if hint:
                raise SystemExit("这一步没接：" + hint)
            raise SystemExit(f"未知步骤 {args.step}，可选：auto / " + " / ".join(s[0] for s in steps))
        picked[0][3](name)
        say("完成：" + picked[0][1])
        return 0

    for key, label, done, fn in steps:
        if done(name):
            say(f"[跳过] {label}：产物已经在")
            continue
        say(f"[开始] {label}")
        fn(name)
        say(f"[完成] {label}")
        return 0
    raise SystemExit("这个会话的步骤都跑完了，没有可推进的一步")


if __name__ == "__main__":
    sys.exit(main())
