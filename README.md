# nerf-scene-demo

> 照片 → 可漫游的 3D 场景 → 可驱动的数字人 → 两者合成

一句话：**手机拍几十张照片重建一个能走进去的 3D 场景；再按你的照片拟合一个会跳舞的数字人，把人放进任意场景里演。**

- 目标不再是「一个能看的演示」，而是**一套可复用的资产**：场景可漫游、人物骨骼可驱动、两者能合成出片——一个自建的**虚拟摄影棚**。
- 三条主线：① **场景**（splatfacto / Brush / 3DGS，已闭环）② **人物**（Anny 参数化人体 + 照片拟合 + Mixamo/AMASS 动作，路线定稿）③ **合成**（浏览器共享深度 + 尺度对齐 + 接触阴影，待做）
- 已有地基：COLMAP 位姿、120 视角评测网格与几何真值、四分区场景工作台、WebGL2 高斯漫游、单图/少图一键流
- 环境：**原生 Windows 11，免 WSL**，RTX 5060 Laptop（8GB，sm_120）

## 三条主线

| 主线 | 输入 | 交付物 | 现状 |
|---|---|---|---|
| ① 场景重建 | 手机照片 ~100 张 / 单图 / 少图 | 可漫游的 3DGS 场景（浏览器「漫游」页）+ 环绕视频 | **已闭环**：splatfacto 30k 17.3 分钟 PSNR 28.70；Brush 零编译 13 分钟；单图 TripoSR 26 s；6 张 80 s |
| ② 人物资产 | 6–120 张人物照片 | 可播动作的 GLB（104 骨 + 蒙皮 + Mixamo/AMASS） | **路线定稿、未开工**：[docs/TASKS-3D.md](docs/TASKS-3D.md) S0–S5，3.5 天起 |
| ③ 人在场景里 | ① + ② | 实时合成（浏览器）/ 成片（mp4） | **未开工**：[docs/TASKS-3D.md](docs/TASKS-3D.md) S6（P1–P4），1–2 周 |

## 虚拟摄影棚：把数字人放进 3DGS 场景

场景重建只是布景。最终要交付的是「一个按你的照片拟合出来、能播动作、能走进任意场景的数字人」。

### 为什么不能靠 3DGS 自己长出人

- 3DGS 是渲染表示，不产网格；从高斯抽网格的最优路径（2DGS / SuGaR）要编译与显存，且从壳里长不出关节与拓扑；
- 实测把 splat 直接绑骨：手臂 1,394→47,294 高斯仍断层，腋下从未被观测——前馈壳有结构性上限；
- 所以人物走**参数化人体**（Anny 的 104 骨 + 自带蒙皮权重），几何细节靠照片拟合，不靠抽壳。

### 合成要过的四道坎

| 坎 | 做法 | 风险 |
|---|---|---|
| 尺度与坐标系 | 用 COLMAP 相机高度（1.5–1.7 m）反推场景尺度并写进配置；Anny 是米制 | 比例错会变巨人/蚂蚁 |
| 落地 | 点云拟合地平面，脚贴地 | 地面不平会穿模 |
| 深度遮挡 | 浏览器里 splat 与 skinned GLB 共用同一个 WebGL 深度缓冲 | 离线按深度合成会穿帮（3DGS 深度 abs_rel 0.50） |
| 光影 | 接触阴影（blob / SSAO）+ 从场景估环境色温染人体 | 没影子就像贴图 |

### 光线追踪：现在不做

3DGS 没有可求交的曲面（只有半透明椭球的前向混叠），所以**场景不能参与光追**——反射、二次弹射、真实阴影都做不到。可选只有三条：

1. **屏幕空间**（SSR / SSAO / 接触阴影）：实时、便宜，本项目主用；
2. **场景转网格再 RT**：质量受点云精度（中位 1.72 m）限制，不做；
3. **研究级高斯光追**（Mitsuba 3 高斯插件 / OptiX）：离线单帧，8 GB 紧，只作 P4 对比实验，不进主线。

### 分期

| 期 | 内容 | 验收 | 估时 |
|---|---|---|---|
| P1 | 人站进场景（尺度 / 落地 / 接触阴影） | 无穿帮、脚不悬空 | 2 天 |
| P2 | 播动作 + 自由转视角 | 10 s 舞蹈、60 fps | 2–3 天 |
| P3 | 光照匹配 | 截图不像「贴上去」 | 1–2 天 |
| P4 | 离线光追对比（分支） | 有/无 GI 对比图，跑不通就砍 | 3–5 天 |

任务与判据见 [docs/TASKS-3D.md](docs/TASKS-3D.md) S6 / M4–M5。

## 能力清单（场景重建与工具链）

| 环节 | 状态 |
|---|---|
| 方案与开发文档 | 已完成，见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)（含原理、环境、数据规范、4 周计划、命令手册、演示脚本、风险表） |
| 研究管线（比较与应用） | 已定稿，见 [docs/RESEARCH.md](docs/RESEARCH.md)（技术选型与排除理由、统一评测协议、实验矩阵 E1–E7、脚本清单、判据、交付物） |
| 创新点 A/B（已实测） | 见 [docs/INNOVATION.md](docs/INNOVATION.md)：**A 频谱感知评测**已跑通（unseen 只剩 0.022 cycles/px ≈ 45 像素尺度的结构可靠）；**B 主动采集规划器**已完整闭环，但在旋转对称合成场景上三策略无显著差异（诚实结论，见文档 §5.2） |
| 几何真值评测（步骤 1–2） | 已完成，见 [docs/NEXT.md](docs/NEXT.md) §3：生成器输出 depth/normal/albedo，splatfacto 30k 深度 abs_rel 0.50、点云完整度中位 0.11 m / 精度中位 1.72 m |
| 下一步开发任务（主线） | 见 [docs/TASKS-3D.md](docs/TASKS-3D.md)：**人物资产 S0–S4**（Anny + MPFB2 + 照片拟合 + Mixamo/AMASS → GLB，3.5 天起）与**合成 S6 P1–P4**（人站进 3DGS 场景、播动作、光照匹配，1–2 周）；M1–M5 判据与止损都在里面 |
| 展示层创新方案 | 已定稿，见 [docs/PRESENTATION.md](docs/PRESENTATION.md)：六条方案各自标了「挂 GUI 哪里」，P0 = 浏览器实时漫游 + 训练生长时间轴 |
| 环境自检（八项） | **8/8 通过**：GPU / MSVC cl / nvcc 12.8 / torch CUDA / tinycudann / ns-train / COLMAP / ffmpeg |
| nerfstudio 原生链 | **可训练**：nerfacc CUDA 扩展已编译并 GPU 验证、gsplat 可 import、tiny-cuda-nn 自建 wheel 且 GPU 前向反向通过、`ns-train --help` 正常 |
| 自研 mininerf | **已跑通**：纯 PyTorch NeRF，零编译零下载，能训练并渲染环绕视频 |
| 照片 → 位姿 | **已跑通**：`ns-process-data` + COLMAP 4.2.1（参数垫片见下） |
| 合成数据 | **已完成**：解析法渲染的条纹球 + 棋盘地板 + 斑点纹理，可直接当训练数据 |
| Brush（3DGS） | **已就绪**：官方 Windows 预编译包，读 nerfstudio / COLMAP 格式；它不写 config.yml，viewer / 环绕视频改由 scripts/brush_splat.py + scripts/brush-render-video.py 直接读 export_*.ply |
| 训练成本（实测） | splatfacto：7k 迭代 **4 分 06 秒**（640×480 / 30 视角，36 ms/iter），30k **17.3 分钟**（PSNR 28.70 / SSIM 0.917 / LPIPS 0.082）；nerfacto 30k ≈ **21 小时**（8GB 卡，torch MLP）。详见 [DEVELOPMENT 3.2.8](docs/DEVELOPMENT.md) |
| 训练控制台 | **三版重做**（2026-12-02）：零依赖 `http.server` + 手写深色工作台（顶部条 + 单列主区、珠光流动背景、15% 白玻璃卡片、平滑过渡折线、自绘下拉、自定义滚动条、Vercel 风格 toast、悬停微交互），把「慢慢变清晰」做成可回看的时间轴（截图见「快速开始」） |
| UI 开发规范 | 见 [docs/GUI.md](docs/GUI.md)：令牌、布局、停靠栏胶囊 / 光斑倾斜 / 按钮放大三件交互层、控件与文案规则、自检清单与坑对照表。**改 `scripts/gui/` 前先读这份** |
| 开始页（GUI 入口） | 已完成：`/` 是开始页（左侧打字机文案、右侧「人物 / 场景」两条路线入口、底部数据集 / GPU / 状态），`/ws` 是场景工作台，`/char` 是与场景工作台同构的人物工作台（动作 / 骨架 / 重定向三个页签），两条路线内都有「← 开始页」返回。版面与路由约定见 docs/GUI.md 第 12、13 节 |
| 人物动作预览（GUI 内） | 已完成：`/char`「动作」页签用 three.js 播 Anny 骨架 + Mixamo 重定向后的 GLB（舞蹈 / 走路 / 待机三个动作，可调速度、看骨架）；「骨架」「重定向」两个页签的数据来自 `/api/char/info`（104 骨、13,718 顶点、每条 GLB 的时长与关键帧）。重定向脚本与三种模式对比见 docs/DEVELOPMENT.md 第 16 节 |
| 评测区（GUI 内） | 已完成：五个页签（跨视角 / 频谱 / 几何 / 点云 / 对比）+ 与评测平级的独立「实时」区块，页签直接读 `results/*.json` 与 `results/renders/`，「实时」随训练 checkpoint 现算，都不占训练显存（截图见「快速开始」） |
| 点云查看器（GUI 内） | 已完成：点云页签里可拖拽的 WebGL 点云，预测 / 真值 / 叠合 / 误差四种着色，30 万点 5.7 MB（截图见「快速开始」里的点云查看器） |
| 评测图（随仓库） | 已完成：原始 1280px 对照图 197 MB 不入库，仓库带 16 张 800px JPEG + `index.json`（`results/renders/*/repr/`），clone 下来就能对着方位角看断崖 |
| 公开数据集 | **已落地 20 个场景**（Blender 8 / Mip-NeRF 360 8 / nerfstudio 3 / Tanks and Temples 1），全部转成 nerfstudio 格式，控制台下拉框直接能选（见 §3「公开数据集」） |

> 已知限制：tiny-cuda-nn 以 `--no-networks` 构建，**哈希编码可用、CUTLASS 融合 MLP 不可用**。注意 nerfacto 的默认实现其实是 `implementation: "tcnn"`（`nerfstudio/models/nerfacto.py:125`），会去构造 `tcnn.NetworkWithInputEncoding` 并直接报 "not compiled with neural network support" —— 所以 **本项目 `scripts/ns-run.py` 对 nerfacto 系列自动追加 `--pipeline.model.implementation torch`**（哈希编码仍走 tcnn，MLP 走 PyTorch，显存更省）。手写 `ns-train` 命令时要自己加这个参数；另外 tcnn 编码输出是 fp16，接 torch MLP 前必须 `.float()`。

## 公开数据集（已下载，控制台里直接选）

合成场景只够讲原理。想现场说「真实照片也行」，需要几张公开数据兜底——全部落在 `data/ext/`（原始下载）和 `data/ns/`（转好的 nerfstudio 格式），**不入库**，重下用下面两条命令。

| 数据集 | 场景 | 张数 | 特点 |
|---|---|---|---|
| Blender / NeRF Synthetic | chair, drums, ficus, hotdog, lego, materials, mic, ship | 100 训练 + 200 测试 | 合成物体，指标干净，官方协议就是 PSNR/SSIM/LPIPS |
| Mip-NeRF 360 | bicycle, bonsai, counter, flowers, garden, kitchen, stump, treehill | 125–279 | 真实室内外，无界场景，最能体现 NeRF 的「真实感」 |
| nerfstudio captures | poster, dozer, redwoods2 | 100（仓库自带 images_2/4/8） | 官方示例，位姿已经是 nerfstudio 格式 |
| Tanks and Temples | train | 287 | 大口径室外，纹理丰富，考验视角覆盖 |

~~~powershell
# 1) 拉数据（python 标准库，走 hf-mirror，支持断点续传）
.venv\Scripts\python.exe scripts\fetch-hf.py --repo nvs-bench/mipnerf360 --dest data\ext\mipnerf360

# 2) COLMAP → nerfstudio（自动写入 transforms.json + sparse_pc.ply，顺带修图和内参尺寸）
.venv\Scripts\python.exe scripts\colmap-to-ns.py --src data\ext\mipnerf360\bonsai ^
    --model data\ext\mipnerf360\bonsai\sparse\0 --out data\ns\360_bonsai
~~~

镜像站里 `room` 的 `sparse/0` 是空的（没带 COLMAP 模型），所以这个场景没落地；其余八个 Mip-NeRF 360 场景都在。

控制台会自动把 `data/**/transforms.json` 与 `data/**/transforms_train.json` 都列进「数据集」下拉；Blender 那种只有 `transforms_train.json` 的目录会走 `blender-data` 解析器（`scripts\ns-gui.py` 按文件名自动判断，无需手选）。

数据集和技术并不是任意组合都能跑，控制台按后端给的 `dataset_caps` **把不可选项直接置灰并加后缀说明**：Brush 必须有 COLMAP 初始化点云（`sparse_pc.ply` 或 `colmap/sparse/*/images.bin`），Blender 的 `transforms_train.json` 目录和只有位姿的目录都不行；mininerf 只认 `transforms.json`，同样跑不了 Blender 拆分。选中不可用项时表单下方给一句原因，后端 `/api/start` 也会再拦一次（前端置灰只是防呆，不是唯一防线）。

![选择 Brush 后不可用的数据集自动置灰](docs/images/gui-dataset-guard-2026-12-02.png)

> 为什么不用 `ns-process-data images --skip-colmap`：它第一步就 `check_colmap_installed`（跑 `colmap -h`），本机没装 COLMAP 会直接 `sys.exit(1)`。`scripts/colmap-to-ns.py` 直接调 `nerfstudio.process_data.colmap_utils.colmap_to_json`，不需要 COLMAP 可执行文件。

## 三条可选路线

| 路线 | 需要什么 | 适合什么 |
|---|---|---|
| A. mininerf（自研） | 只有 torch | 演示当天最稳的保底，零依赖 |
| B. nerfstudio 原生 | 本仓库已配好的 MSVC + CUDA 12.8 + 编译好的扩展 | 正式实验、nerfacto / splatfacto 对比 |
| C. Brush | 只要 `tools/brush/brush_app.exe` | 3DGS 现场快速出效果，不需要 CUDA 编译 |

## 快速开始

### 0) 环境（已完成，可复现）

~~~powershell
# 一次性：Python 3.10 + torch cu128 + nerfstudio（走 uv，全部装在仓库内）
powershell -ExecutionPolicy Bypass -File scripts\setup-env.ps1

# 编译类依赖（nerfacc / gsplat / tiny-cuda-nn）需要 MSVC + CUDA 12.8，见开发文档 3.2
# 自检：应当 8/8 通过
cmd /c "scripts\run-env-python.bat" scripts/check-env8.py
~~~

### 1) 合成场景验证管线（不需要手机、不需要 COLMAP）

~~~powershell
.venv\Scripts\python.exe scripts\make-synthetic-scene.py --out data\synthetic --frames 24
powershell -ExecutionPolicy Bypass -File scripts\run-demo.ps1 -Data data\synthetic -Out outputs\demo -Render
~~~

### 1b) 自研 mininerf（路线 A，纯 PyTorch、零编译）—— 完整命令

mininerf 不依赖任何 CUDA 扩展，只用仓库里已装好的 torch；演示当天编译链坏了也能出片。

**一条命令（训练 20000 步 + 渲 120 帧环绕视频）**：

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts\run-demo.ps1 -Data data\synthetic -Out outputs\demo -Render
~~~

**分步跑（要调参就用这个，效果等价）**：

~~~powershell
$env:PYTHONPATH = "src"      # 必须：mininerf 在 src/ 下，不在 site-packages

.venv\Scripts\python.exe -m mininerf.train ^
  --data data\synthetic --out outputs\demo ^
  --iters 20000 --batch 4096 --downscale 1 --hidden 128 --layers 6 --bf16 ^
  --log-every 200 --save-every 2000

.venv\Scripts\python.exe -m mininerf.render ^
  --ckpt outputs\demo\checkpoint.pt --data data\synthetic ^
  --out renders\demo_orbit.mp4 --frames 120
~~~

输出物：

| 路径 | 内容 |
|---|---|
| `outputs\demo\checkpoint.pt` | 权重 + 场景归一化参数（center / radius / focal） + 训练超参 |
| `outputs\demo\train_log.jsonl` | 每 `--log-every` 步一行 `{step, loss, psnr, elapsed_s}` |
| `outputs\demo\preview.png` | 训练结束时按 `--preview-frame` 渲的第 0 帧（和原图对比看收敛） |
| `renders\demo_orbit.mp4` | 环绕视频（另存同名的 `renders\demo_orbit\*.png` 逐帧） |

**train 参数**（`python -m mininerf.train --help` 全在这）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--data` | 必填 | 含 `transforms.json` 的目录（合成 / COLMAP 产物 / `data\subsets\sweep_XX` 都行） |
| `--out` | `outputs/default` | checkpoint / 日志 / preview 的输出目录 |
| `--iters` | 200000 | 训练步数（演示用 20000 就够看形状） |
| `--batch` | 2048 | 每步光线数；显存不够就降到 1024 |
| `--downscale` | 2 | 图像降采样倍数（640×480 场景用 1 会更慢但更清晰） |
| `--hidden` / `--layers` | 256 / 8 | MLP 宽度与层数（演示档常用 128 / 6） |
| `--coarse` / `--fine` | 64 / 128 | 粗采样 + 重要性采样点数 |
| `--bf16` | 关 | Blackwell 上约 **3.9×** 加速，强烈建议开 |
| `--log-every` / `--save-every` | 200 / 5000 | 日志与 checkpoint 间隔 |
| `--preview-frame` | 0 | 存 checkpoint 时顺带渲第 N 帧到 `preview.png` |

**render 参数**：`--ckpt`（必填）、`--data`（用它取分辨率与焦距）、`--out`（默认 `renders/orbit.mp4`）、`--frames`（默认 120）、`--fps`（30）、`--elevation`（0.35 rad）、`--distance`（1.9 个场景半径，太大会穿出场景）

> **实测速度与预期**（RTX 5060 Laptop 8GB，320×240 合成场景）：hidden 256/8 层/batch 1024 的 fp32 是 496 ms/步，换 `--bf16` 掉到 129 ms；演示档（hidden 128/6 层/batch 4096/bf16）**127 ms/步 ≈ 8 步/秒**，20000 步约 **42 分钟**。但 20000 步只到 **PSNR 19~20 dB**（能看出形状），认真收敛要 200k 步 ≈ 7 小时 —— mininerf 是「零依赖保底」，不是质量担当。
>
> **口径提醒**：`train_log.jsonl` 里的 `psnr` 是**训练光线上**的滑动 PSNR，不是留出视角的指标；跨视角评测脚本 `scripts/bench-mininerf.py` 还没写（见 [RESEARCH §4](docs/RESEARCH.md)），所以现在拿 mininerf 和 splatfacto 比，只能用渲染视频目视 + 同一网格上的 `research-cross-eval.py`（只支持 nerfstudio checkpoint）。
>
> **常见问题**：`ModuleNotFoundError: No module named 'mininerf'` → 忘了 `$env:PYTHONPATH = "src"`；`CUDA out of memory` → 降 `--batch` 到 1024 或加 `--downscale 2`；`render` 只出了 PNG 没有 mp4 → 系统 PATH 里没有 ffmpeg，手动跑 `ffmpeg -framerate 30 -i renders\demo_orbit\frame_%05d.png -pix_fmt yuv420p renders\demo_orbit.mp4`。

### 2) 真机照片：照片 → 位姿 → transforms.json

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts\process-photos.ps1 -Images D:\nerf-data\my_scene -Out data\scene
powershell -ExecutionPolicy Bypass -File scripts\run-demo.ps1 -Data data\scene -Out outputs\scene -Render
~~~

### 3) nerfstudio 原生训练（主推 splatfacto）

~~~powershell
# COLMAP 4.2.1 的参数名与 nerfstudio 预期不一致，必须先挂垫片
$env:PATH = "D:\Document\Github\nerf-scene-demo\tools\colmap-shim;$env:PATH"
$env:PYTHONUTF8 = "1"

.venv\Scripts\ns-train.exe splatfacto --data data\synthetic_tex_ns --max-num-iterations 7000 nerfstudio-data --eval-mode all
# nerfacto 已弃用（7000 迭代 34 分钟，PSNR 仍只有 17.4），仅作原理对照时用，见文末「结果与指标」
.venv\Scripts\ns-viewer.exe --load-config outputs\...\config.yml
~~~

> **实测耗时，别按官方 README 估（本机 RTX 5060 Laptop 8GB，命令与数据见 [DEVELOPMENT 3.2.8](docs/DEVELOPMENT.md)）**
> - nerfacto：**2.49 秒/迭代**（4096 rays，torch MLP）→ 20000 迭代约 **14 小时**；官方默认 30000 迭代约 **21 小时** —— 本机已弃用，理由见下面「两种表示方式的对照」
> - splatfacto：**0.036 秒/迭代**（640×480 / 30 视角 / `num_downscales 0`）→ 7000 迭代实测 **4 分 06 秒**、30000 迭代实测 **17.3 分钟**；`bench-splatfacto.py` 给的 0.242 秒/迭代含启动与每 100 步 eval 开销，当作上限看
> - 峰值显存：nerfacto 4096 rays 2.17 GB / 8192 rays 4.01 GB（顶满 8GB 卡）；splatfacto res-scale 1.0 3.19 GB
> - **训练前先关浏览器**：实测桌面程序空闲就占 6.6GB / 8.2GB，不关会直接 OOM 或整机卡顿

### 4) 3DGS 对照（零编译）

~~~powershell
# 输入必须是「带 COLMAP 初始化点云」的目录：data\synthetic_tex_ns 有 sparse_pc.ply；
# data\synthetic_tex 只有图片，Brush 会 panic: cannot sample empty range
tools\brush\brush_app.exe data\synthetic_tex_ns --with-viewer --total-steps 30000

# 无窗口训练 + 每 2000 步留出 4 个视角（GUI 里跑的就是这条）
tools\brush\brush_app.exe data\synthetic_tex_ns --total-steps 30000 --max-resolution 640 ^
  --eval-split-every 3 --eval-every 2000 --eval-save-to-disk ^
  --export-every 5000 --export-path outputs\brush\full30k --export-name export_{iter}.ply
~~~

> 实测（30k 步 / 30 帧 / 640×480）：约 **13 分钟**，留出 4/30 视角 **PSNR 15.13 ± 1.78 / SSIM 0.323 / LPIPS 0.474 / BL-PSNR 8.59**（`scripts\brush-eval.py` → `results/brush_eval.json`）。注意 Brush 在非 tty 下 **stdout 是 0 字节**，拿不到 loss/PSNR，进度只能靠导出文件名 `export_<step>.ply` 与 `eval_<step>/` 目录推断——所以 GUI 里 Brush 的 PSNR 显示 `--`。

### 5) 训练控制台（终端进度条 + 网页 GUI）

不想记命令行就用这个：开一个本地网页，点几下开始训练；训练过程中会**反复渲染同一个机位**，画面一点点变清晰的全过程都能看见。

![训练控制台：大号进度、实时预览时间轴、PSNR 曲线与训练日志](docs/images/gui-2026-12-02.png)

![控制台下半部分：固定机位预览、胶片条、训练日志与右侧训练表单](docs/images/gui-controls-2026-12-02.png)

> 界面按「深色极光 + 玻璃」重做：顶部一条窄栏放站点标记（它同时是全页唯一的 h1「场景工作台」）、四个分区页签（新建 / 运行 / 漫游 / 评测）、数据集计数、GPU 显存与运行状态，主区单列（页头大进度 → 预览 + 表单 → 日志 → 实时 → 评测），**不再有左侧导轨与侧栏**。卡片是 12px 高斯模糊 + 深色玻璃层（`rgba(16,16,34,.52)`，极光透得过来但不吃字）；背景是「珠光流动」——三团大色块各自带一条 15 s / 20 s / 18 s 的关键帧动画，边漂移边旋转，圆角半径也在四个值之间来回变，所以形状一直在缓慢变形，而不是两块定住的光斑。折线改成单调三次贝塞尔，数据变化时 420 ms 逐点插值过渡；页签切换时内容淡入 + 上浮 6 px（不动高度，避免整块卡片跳变）。数据集与模型下拉改成自绘面板：原生 `<select>` 只留值与 `change` 事件（透明覆盖），面板是圆角玻璃、自有 3 px 滚动条、超长数据集名省略号 + 「不可用」小标签右对齐。滚动条换成 3 px 半透明细轨（原生条隐藏）；操作反馈统一走右下角深色 toast，不再用 alert；所有可点元素悬停抬升 1 px + 阴影加深、按下回弹。页签高亮与主按钮是「液态玻璃」：半透明白渐变 + 背景模糊 + 顶部内高光，悬停时底色变亮但字色一起跟着走（旧规则只改底色不改字色，深色主题下出现过白底白字）。页签的选中态是一块**会走的液态玻璃胶囊**（`scripts/gui/dock.js` 读当前页签的 `offsetLeft/offsetWidth` 写进 `--pill-at/--pill-w`，移动中沿方向拉长到 1.06 再回弹到 1，边缘是一圈 1px 内高光 + 顶部反光）；卡片是液态玻璃材质，光标在卡内移动时用 `radial-gradient` 在光标处生一团柔和光斑，靠近光标那段 `1px` 边框用遮罩环单独提亮，卡片跟着光标做 2° 以内的透视倾斜，且只给小卡（≤640×480；大卡片只保留光斑与边框提亮，不整体倾斜）（`scripts/gui/glass.js`，事件委托 + `rAF`，指针粗/降级模式直接跳过）；按钮悬停原位放大到 1.055，按下在放大后的尺寸上压回 0.955。分区切换时胶囊移动与内容上浮淡入走同一条缓动（`--ease-pill`）。全部颜色 / 圆角 / 时长走 `:root` 令牌，`prefers-reduced-motion`、`prefers-reduced-transparency`、`prefers-contrast` 三档降级齐全（见 `scripts/gui/style.css` 末尾「视觉四版」）。
>
> 八版修的是页签内容本身：评测的「频谱」「点云」从单列改回双列——画布吃满剩余高度、读数留在 380px 右列，六条低通记录和四个阈值记录不再掉到卡片外面（`app.js` 的 `renderEvalSide` 只对这两个页签跳过 `bare`）；评测右栏那三块小读数（`.figtile`）也接进 `glass.js`，跟着光标出光斑并做 2° 倾斜，训练日志卡则只给光斑、不倾斜。
>
> 六版 / 七版再往前推一步：三处标签栏（顶栏导航、新建的「已有数据集 / 单图 / 少图」、评测页签）统一成同一套**浮动玻璃停靠栏**（`scripts/gui/dock.js`）：胶囊的宽度与位置由当前项实测尺寸写入 `--pill-w/--pill-at`，指针靠近时各项按 `1 + 0.08·e^(-d²/62²)` 放大（`--dock-s`），当前项的放大量同时喂给胶囊（`--pill-s`），所以胶囊跟着一起呼吸，指针一离开就全部回落；胶囊只过渡 `translate` 与 `scale`，移动中沿方向拉长、到位弹性回弹。卡片倾斜收敛到 2° 且只给小卡，大卡片保留光斑与边框提亮但不倾；分区内各块间距统一由 `.pane { gap: var(--s3) }` 给 16px。下拉面板统一成自绘玻璃层：原生 `<select>` 用 `display: none` 彻底藏掉（只剩值与 `change` 事件，`visibility: hidden` 在部分 Chrome 里仍会被 `label[for]` 点出系统灰列表），同一时刻只允许一个面板打开，两个面板叠在一起的问题随之消失；面板底色换成实色令牌 `--panel-solid`，不再透出下面的输入框。
>
> 九版收的是「同类问题一次扫干净」：停靠栏的胶囊按 padding box 内缩 5px，不再和栏边框贴成双层胶囊；评测右列加了 4px 内边距，悬停放大后的「预测 / 真值 / 叠合 / 误差」不会被 `overflow` 裁掉左缘；新建页的训练表单铺满整行（数据集与实验名、模型与迭代、分辨率与预览步长各占一半），「开始训练」在左、「停止 / 渲染视频 / viewer」靠右，卡片按内容收高后在分区里垂直居中；卡片内的分段只有一屏字段时不再为了撑满而空出一大条。小读数的外发光换成 1px 描边——深色卡面上那圈外阴影看着像折射，不是层级。

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts\start-gui.ps1
# 然后浏览器打开 http://127.0.0.1:8501
~~~

- 零依赖：`scripts\ns-gui.py` 用标准库 `http.server` 起服务（**不再需要 Streamlit**），前端是 `scripts/gui/` 里的 `index.html` + `style.css` + `app.js`，深色极光工作台（玻璃卡片、等宽数字、顶部五锚点单列）
- 首页：顶栏（GPU 占用/状态）+ 大号百分比与进度轨 + 实验/已用/剩余/PSNR + **实时预览**（固定 3 个机位，每 N 步渲染一次，双图交叉淡入，**大图默认跟着最新帧走**，点一下胶片条才钉在那一帧、点回最新一帧或换 run 会自动恢复跟随，下方胶片条可回看历史帧）+ 带坐标刻度的 PSNR 折线 + 训练日志窗口
- 右侧面板：数据集 / 模型 / 迭代数 / 分辨率缩放 / 预览步长 / 实验名，以及「开始训练」「停止」「渲染视频」「viewer」
- 训练与预览是**两个进程**：`ns-run.py` 负责训练，`ns-preview.py` 常驻轮询 `nerfstudio_models/*.ckpt`，一有新 checkpoint 就 `load_state_dict` 后渲染固定机位。预览约占 0.5~1 GB 显存，显存紧就在面板里关掉「训练时实时预览」。这个 worker 只认**本轮**实验目录的 config（`ns-run.py` 只挑启动后新生成的 `config.yml`，GUI 再用 run 目录创建时间兜底，发现 config 变了会重启 worker）；训练结束或中途停止后，GUI 会拿最后一个 checkpoint 补渲一版，所以「实时」区块不会停在中间某一步
- 停止按钮：GUI 在运行目录写 `stop.flag`，`ns-run.py` 收到后自己 `terminate()` 训练子进程（父杀子永远允许，比外部 `taskkill` 稳），最终状态记为 `stopped`
- 训练完成后可一键「渲染环绕视频」（走 `scripts/ns-video.py`：ns-render spiral 不支持 splatfacto 的 FullImageDatamanager，且它自带的螺旋轨迹半径太小会把镜头送进模型里，详见下面第 11 条；`--mode path` 会先按相机平面 PCA + 方位角把训练相机排成环，再按方位角**均匀**重采样位置（实拍数据集里 `transforms.json` 的拍摄顺序有 100° 以上的回跳，不排序镜头就会来回甩；按相机序号插值又会忽快忽慢），轨迹的 up 固定成世界 Z（实拍每台相机的 up 与 Z 夹角 2°~38°，逐帧沿用画面就会一边走一边翻），`--seconds 10 --fps 30` 控制时长也就是镜头速度，GUI 按钮默认就按 10 s 走）、「打开 viewer」（每次点都会先停掉上一次的 ns-viewer 再起一个新的、固定加载**当前** run 的 config，端口从 7007 起自动避开被旧进程占住的那些——旧实现用 `bind(127.0.0.1)` 探空，而 Windows 上别人监听 `0.0.0.0` 时这个 bind 照样成功，于是浏览器会连到旧 viewer、看着像「卡在上一个数据集」；地址由前端在你自己的浏览器里开新标签页，服务端不再 `webbrowser.open`，免得撞上管理员权限的 Edge 实例弹「是否用普通权限重启」）、「打开 TensorBoard」（localhost:6006）、「打开 TensorBoard」（localhost:6006）
- 首次跑 splatfacto 会就地编译 gsplat 的 25 个 CUDA 源文件（实测约 11 分钟：单文件 nvcc 80~145 秒，4 并发；产物落在 `.torch-extensions\gsplat_cuda\`），之后靠 build 签名缓存秒级启动
- 命令行等价物：`.venv\Scripts\python.exe scripts\ns-run.py --model splatfacto --data data\synthetic_tex_ns --iters 3000 --all-frames`（`--all-frames` 让所有图都参与训练，见第 13 条），终端里同样有 `█───` 进度条
- 每次运行的实时状态写在 `outputs\_runs\<时间戳>_<模型>\status.json`，日志在同目录 `train.log`，预览帧与索引在同目录 `preview\`（`index.json` + `frames\*.png`）
- 页面底部的**评测区**把已有实验变成可点的证据，五个页签都只读本地文件、完全离线：`跨视角` 是 120 个方位角的 PSNR 曲线（训练视角 28.6 / 中间 13.6 dB）+ 逐视角 GT 与预测并排图；`频谱` 是分带 PSNR 与 BL-PSNR / f_eff20；`几何` 是绝对相对误差曲线 + 深度/法线 2×2 对照；`点云` 是精度 / 完整度 / Chamfer 随不透明度阈值变化，左侧图表换成一个**可拖拽的三维点云**（见下）；`对比` 把三种技术摆到一张柱状图上，每一行都标着协议（见下）。后端只多了三个路由：`GET /api/eval`（聚合 `results/*.json`，把 `Infinity` 清洗成 `null`）、`GET /api/eval_live`（读最近一次运行的 `preview/live.jsonl`）与 `GET /results/<path>`（限定在 `results/` 内，防目录穿越、不缓存）

![评测区：跨视角 PSNR 曲线与 GT/预测并排图](docs/images/gui-eval-2026-12-02.png)

- **点云查看器**（点云页签内）：`scripts/export-pointcloud.py` 把 30k checkpoint 的 874,395 个高斯按不透明度过滤、降采样到 30 万点导出成 5.7 MB 二进制，同时用 `data/eval_grid_120` 的解析深度反投影出 239,760 点真值点云，每个预测点带一条「到真值表面最近距离」通道；`scripts/gui/pointcloud.js` 用原生 WebGL1 渲染，拖拽旋转、滚轮缩放、双击复位
- 四种着色：`真值` 只有球壳与条纹地面；`预测` 是高斯中心的点云（默认只画误差 ≤0.35 m 的 9.8%，其余是漂浮的雾）；`误差` 按距离上色——球顶平均 0.19 m（灰），4 m 外地面平均 1.74 m（砖红），全场 75% 的点误差 >1.5 m。这就是「PSNR 28.70 但几何是雾」的直观证据
- **真值只有一份，跨数据集时不再假装有**：真值点云由 `data/eval_grid_120` 的解析深度反投影而来，只对合成四套场景（`data/synthetic_tex`、`data/synthetic_tex_ns`、`data/eval_grid_120`、`data/eval_grid_smooth_120`）成立。`GET /api/eval` 现在多带一个 `gt = {dataset, run, run_data, match}`；当前 run 不是这些场景时，「点云」页签只画预测，「真值 / 叠合 / 误差」三个按钮置灰，下方一行正文写清「真值点云只有合成球场景一份（data/eval_grid_120），当前 run 是 data/ns/360_garden，不是同一个场景，所以只显示预测」；「实时」区块的点云同一套规则（滑块照常切导出步数，真值那一档自动收起）
- **评测页签跟着这次 run 走，不再固定顶合成球**（2026-12-03）：120 视角那套评测（`results/cross_30k_grid120.json` 等）只对 `data/eval_grid_120` 成立，训练实拍数据集时页签原来永远显示球。现在 `GET /api/eval` 多带一个 `own = {run, data, state, step, total, views[]}`——从该 run 的 `preview/live.jsonl` 里取有渲染图的检查点，跨视角页签直接显示这些检查点的 GT | 预测并排图（滑块按检查点走，横轴改成步数），频谱与几何改成一句「只对合成场景生成 / 没有深度真值」的说明，页签说明里写清当前是 `data/ns/360_flowers` 这样的实拍数据集。点云页签同时只画预测高斯

![评测页签跟随本次 run：训练 data/ns/360_flowers 时，跨视角显示这次 run 自己的检查点（左真值、右预测），频谱与几何各自说明为什么没有这项评测](docs/images/gui-eval-own-2026-12-03.png)

- 跨视角 / 几何的渲染对照图原始尺寸共 197 MB，不入库；仓库里带了 16 张代表视角的 800px JPEG（`results/renders/grid120_30k/repr/`、`results/renders/geometry_30k/repr/`）与 `index.json`（每个方位角的 seen / PSNR / SSIM）：训练视角 az 0° 30.08 dB、中间 63° 只剩 12.2 dB、最好的中间视角 333° 14.67 dB、最差 69° 11.97 dB
- 点云只在本地生成、不入库：`results/pointcloud_scene/` 下 `pred.bin`、`gt.bin`、`meta.json`（`python scripts/export-pointcloud.py --load-config <config.yml>` 重跑）

![点云查看器：真值（球壳 + 条纹地面）](docs/images/gui-pointcloud-2026-12-02.png)

- **实时区块**（与评测平级，不藏在页签里）：`scripts/ns-preview.py` 每渲染完一个 checkpoint，顺带在 8 个固定机位（0°/3°/63°/123°/183°/243°/303°/333°，0.75 分辨率、40k 点采样）算 PSNR、低频 PSNR、深度 abs_rel 与点云精度，追加一行到 `outputs/_runs/<时间戳>_<模型>/preview/live.jsonl`；前端每 3 s 拉 `/api/eval_live` 画成四行小图，右侧给出当前值、下方列出每个 checkpoint 的明细。实测一次 3000 迭代的运行：第 1000 步 PSNR 14.01 / 低频 15.45 / abs_rel 0.843 / 点云 4.15 m，第 2500 步 14.33 / 16.27 / 0.840 / 3.73 m——**四个指标同屏看涨，比单看训练 PSNR 诚实得多**。四行小图不再固定 300px 高：左列折线按右侧明细的高度撑满（`align-items: stretch` + 画布 `height: 100%`），不同 checkpoints 数量、不同窗口宽度下都不会在图表下方留一大块空玻璃
- 每个 checkpoint 不止四个数字，还落三件可视化证据：`live/step_%06d_view.png`（方位角 63° 的中间视角，GT | 预测并排 960×360）、`live/step_%06d_geo.png`（2×2 的 GT 深度 / 预测深度 / GT 法线 / 深度误差热图，960×720）、`live/step_%06d_cloud.bin`（该步 40k 个高斯的中心与误差，20 字节/点）。区块右侧三个按钮 `跨视角 / 几何 / 点云` 直接切图；点「点云」**在原位**把图片位换成 WebGL 画布（真值 63,344 点 + 预测 40,000 点），下排再给 `叠合 / 预测 / 真值 / 误差` 四种着色，拖拽旋转、滚轮缩放都在这个画布内完成，**不再跳去评测页签**；评测区「点云」页签保留的是 30 万点的整场景点云，两者共用 `scripts/gui/pointcloud.js` 里的同一个查看器工厂（`PC` 与 `LPC` 两个实例）
- 踩过的三个坑：① 训练进程正在写 `.ckpt` 时 `torch.load` 会卡死，worker 现在先取两次 `stat()` 比对大小、并要求 mtime 距今 >1 s 才加载；② 大图原来只认第一帧（`selStep` 被首帧钉死），改成显式 `follow` 标志：点历史帧取消跟随、点最新帧恢复、换 run（按 `run_dir` 判断，不看实验名）一律重置，否则同名实验重跑时会一直停在上一轮的帧上；③ GUI 重启后旧 worker 变孤儿，同一 run 会有两个进程写同一份 `live.jsonl`，现在 `ns-preview.py` 用 `preview/.worker.pid` 独占锁，第二个进程直接退出

![实时区块：四条指标曲线 + 每个 checkpoint 的 GT/预测对照](docs/images/gui-live-2026-12-02.png)

- **对比页签**：`scripts/research-tech-compare.py` 把散在各处的指标汇总成 `results/tech_compare.json`（每行带 `tech / label / protocol / detail`），前端画成柱状图 + 逐行明细：splatfacto 训练视角 28.70 / 跨视角 120 个视角 17.36 / 中间 unseen 90 个视角 13.62 / Brush 留出 4 of 30 15.13 / mininerf 训练光线 20.91。**这个页签要讲的第一句话不是谁高谁低，而是「协议不同」**——28.70 是全参与训练的视角、15.13 是留出视角，两者根本不是一件事；所以每行都带自己的协议说明，末尾用一行正文写「各行的评测协议不同，PSNR 不可直接横向比较」，mininerf 那行再注明「滑动平均，没有留出视角评测」。
![评测区对比页签：五种协议同屏，每行自带协议说明](docs/images/gui-eval-compare-2026-12-02.png)

- 模型下拉里现在有四条路线：`splatfacto`（nerfstudio）、`brush`、`mininerf`、`nerfacto`。Brush 与 mininerf 由各自的启动器 `scripts/brush-run.py` / `scripts/mininerf-run.py` 拉起，但它们写的是**同一份 `status.json` 契约**（state / step / total / percent / psnr / psnr_history / elapsed_s / eta_s + `preview/` 帧），所以 `/api/state` 与 `/api/preview` 一行没改：Brush 的进度来自 eval / export 产物文件名（评测点默认 `min(500, iters/40)`，所以 30k 训练几十秒就有第一张预览图）、PSNR 留空显示 `--`；mininerf 读 `train_log.jsonl` 的 psnr，并把 `preview.png` 镜像成 `preview/frames/` 时间轴。三个启动器共用的状态与预览逻辑在 `scripts/runner_compat.py`。

![实时区块点云模式：该 checkpoint 的高斯云与真值点云叠加，原位显示不跳页签](docs/images/gui-live-cloud-2026-12-02.png)

- **Brush 训练中也能看高斯云，而且能走进去看**：Brush 不写 live.jsonl、也不会算 PSNR，所以「实时」区块在 brush 的 run 上整个换成高斯云浏览器——`scripts/brush-run.py` 每遇到一个新的 `export_<step>.ply` 就调 `scripts/brush_splat.py` 转一版（存到 `preview/splat/step_<步数>/`，40 万点 / 12.8 MB，约 3.5 s），前端每 5 s 拉 `/api/splat_steps` 自动跟到最新一版，也可以拖滑块回到任意一次导出（第 3000 步只有 27 万点，越往后越密）；画布用的是与独立查看器同一份 `scripts/gui/splat-view.js`（工厂 `createSplatViewer`，GUI 里挂 `SVIEW`，独立页 `/splat?run=` 挂同一套）。查看器是 **WebGL2 实例化高斯泼溅**（不是点精灵）：每颗高斯按 scale + 四元数算 3D 协方差、投成屏幕椭圆、按深度排序做 alpha 混合，画质与 Brush 客户端同一类；默认「漫游」——拖动看四周、W/A/S/D 平移、Q/E 升降、Shift 加速、滚轮调速、F 或双击复位，左下角实时显示速度（`2.6 m/s`），按钮可切「轨道」绕场景转。画布左下角那两个按钮与速度胶囊在独立页和「实时」区块里是同一套。30k 训练默认每 3000 步一版（`export_every = max(1000, iters/10)`），想更密就调小 `--export-every`——代价是每版 PLY 275 MB、每次转换 3.5 s。

![实时区块里 Brush 的高斯云：按导出步数切换，40 万点，可原地拖拽](docs/images/gui-live-splat-2026-12-03.png)

- **splatfacto 训练完也能走进去**（2026-12-03）：同一套 `splat-view.js` 也吃 nerfstudio 的 splatfacto——`scripts/nsplat.py` 从 checkpoint 的 `model.gauss_params` 直接读 3D 高斯，压成同样的 32 字节/点，所以「实时」区块与 `/splat?run=` 对 splatfacto 与 Brush 是同一份代码（人物、显示器、窗子都能看清，不再是一团灰雾）。**高斯原样留在 nerfstudio 的模型空间导出，不搬回数据集坐标**：那个自动定向的旋转试了 6 种组合都对不上（见 DEVELOPMENT 坑 36），取景框改成用「跟它同一空间的训练相机」现算——center = 训练相机中心均值，radius = 中位环半径 ×1.25，up = 相机中心平面的法线；meta 里 `space: "model"` 标记这一点。

![splatfacto 的高斯云在浏览器里漫游：人物、显示器、窗子都清楚（`/splat?run=<splatfacto run>`）](docs/images/gui-splat-splatfacto-2026-12-03.png)

![同一套查看器挂在「实时」区块：splatfacto 的 run 默认就摆在漫游页签](docs/images/gui-live-splat-splatfacto-2026-12-03.png)

- **只给 6 张图也能走进去**（2026-12-03）：数据集下拉里新增 `data/subsets/person2_06`（原 120 帧每 60° 取一张）。3000 步、80 秒、留出视角 PSNR 37.1，导出 13.4 万高斯，`/splat?run=` 与「实时」区块都能漫游；再砍到 **3 张**（`--views 3`）也还能走进去，只是薄片拖影明显更多（3 张时测试集只剩 1 张，PSNR 不能当质量指标）。这一版顺手补了个取景毛病：少图训练的高斯会为补洞拉出很长薄片，从随便挑的方位进去像满屏拖影，所以导出时把前 8 个**训练相机**的位姿写进 `meta.views`，查看器有它就从这个机位起步；取景框的相机数阈值也从 8 降到 2，否则 6 张图的子集算不出取景框（见 DEVELOPMENT 坑 39）。

![6 张图训出来的高斯云：从训练相机机位进，人物、课桌、显示器都可辨，边缘仍有少图外插的薄片拖影](docs/images/gui-splat-6view-2026-12-03.png)

![只给 3 张图也还能走进去：人像与课桌仍在，薄片拖影比 6 张明显更多](docs/images/gui-splat-3view-2026-12-03.png)

- **工作台拆成四个分区**（2026-12-03）：顶栏不再是一排锚点，而是 `运行 / 漫游 / 评测 / 新建` 四个页签（`scripts/gui/panes.js` 只管显隐与 URL，`#run`/`#roam`/`#eval`/`#new` 可以直接收藏，刷新回到上次停留的分区）。
  - **运行**：左边大预览、右边日志，两侧并排——画面糊了立刻能对日志；日志卡片和左列预览等高（`flex:1 1 0`，不是 `auto`，否则一次训练的几十万字符会把卡片撑到天上去，见坑 60），长日志在卡内自己滚。上面那条细进度条是常驻的，切到漫游/评测也看得见进度、PSNR 和剩余时间。
  - **漫游**：WebGL2 高斯泼溅整块独占一屏，导出步数滑杆、漫游/轨道、速度胶囊都在原处；第一次切进来才初始化，隐藏状态下不跑渲染循环（隐藏容器里画布是 0×0）。
  - **评测**：跨视角 / 频谱 / 几何 / 点云 / 对比，原来那一套原样搬进来。
  - **新建**：数据来源分成「已有数据集 / 单图 / 少图」三段——完整训练、TripoSR 前馈、从现有数据集里挑几张重训，从此不用跳页；只有切到那一段才挂载对应的表单、缩略图和日志。旧地址 `/ff`、`/pick` 保留成薄壳页，书签和旧文档链接都不会断。

![工作台四个分区：运行条常驻在顶栏下方，预览与日志并排](docs/images/gui-workbench-2026-12-03.png)

![新建分区：数据来源三段式，已有数据集 / 单图 / 少图](docs/images/gui-workbench-new-2026-12-03.png)

- **GUI 里一条龙：挑图 → 训练 → 走进去**（2026-12-03）：顶栏「新建 → 少图」（旧地址 `/pick` 仍可用），选好数据集后缩略图网格铺开所有帧（`/api/dataset_frames` 读位姿，`/ds_thumb` 按宽 260 现生成 JPEG 并缓存到 `.tmp/thumbs/`）；点图选中/取消，序号就是取景顺序，也可以「自动挑 3/6/12」按等角度铺开；缩略图墙按整行铺到视口底（滚动条隐掉、滚动按行吸附），滚到哪一屏都不会只露出半张图。点「开始训练」会先调 `scripts/views-subset.py --index` 造出 `data/subsets/<集名>_pickNN` 子集，再用和首页同一个 `do_start` 起 splatfacto（选 ≤3 张时自动开 `all_frames`），进度条 / PSNR / 子集名实时刷，训完状态行直接给一个「在漫游里打开」按钮（链路同 `/splat?run=`）。实测 person2 挑 6 张：3000 步、100 s、20 万高斯，训完点进去人物与课桌可辨（少图留出视角本来就少，PSNR 别当质量指标）。三个坑见 DEVELOPMENT 坑 40。

![少图采集页：缩略图网格里挑帧，序号就是取景顺序，右边直接起训练](docs/images/gui-pick-2026-12-03.png)

- **一张图直接出一个能走进去的 3D**（2026-12-03）：顶栏「新建 → 单图」（旧地址 `/ff` 仍可用），拖一张物体照片 → 约 26 s 出一个可漫游的高斯场景，**完全不训练**。照片背景越干净越好（透明 PNG 最稳）；没有 alpha 的截图/白底图会先按边框颜色自动抠一遍背景，抠不掉的话 TripoSR 会把整张方图当物体、重建出一块薄板（坑 61）。链路是 `scripts/ff-init.py` 调 TripoSR（源码 `vendor/triposr/`（随仓库走，200 KB），权重 `models/triposr/model.ckpt`（1.68 GB，不入库））单图前向 → triplane 密度场用 marching cubes 提出带顶点色的网格（192³ 采样，23,556 顶点 / 47,112 面）→ 按面积均匀采样 20 万点、每点压成薄片各向异性高斯（面内半径 1.6×点间距保证不露缝、法线方向 0.22×）→ 复用 `brush_splat.pack_splats` 写同一份 `splat.bin`（32 字节/点、`fmt:3`）。所以 `/splat?ff=<set>` 与训练出来的高斯走的是**同一个 WebGL2 查看器**：漫游、轨道、速度胶囊全都在，产物落 `outputs/_ff/<时间戳>_ff/`（`input.png`、`mesh.ply`、`sparse_pc.ply`、`splat/`、`ff.json`），历史列表直接回看。选中图片后拖拽区收成「96px 缩略图 + 文件名」的窄条，生成时的日志固定 150px、不再被历史列表压成两行（坑 58）；分段本身可滚，生成中也能翻到下面的「生成过的」。每条历史行右边是两个按钮：「漫游」就地打开同一个查看器，「点云」另开 `/pc?ff=<set>` 看这次前馈的 `sparse_pc.ply`——20 万点，`ns-gui.py` 首次访问时按查看器的 20 字节 STRIDE 转成 `pc.bin` 缓存（坑 59）。
- 三条必须知道的坑（细节见 DEVELOPMENT 坑 38）：① 本机 RTX 5060 是 sm_120，官方 `torch 2.4.1+cu121` 装得上但一跑就 `CUDA capability sm_120 is not compatible`，所以 TripoSR 走**混合环境**——主 `.venv` 的 torch 2.11+cu128 提供推理运行时，`.venv-ff/Lib/site-packages` 只放 TripoSR 的纯 python 依赖（GUI 用 `PYTHONPATH` 挂上去）；② `torchmcubes` 要 MSVC 编译，直接不装，改成注入一个用 `skimage.measure.marching_cubes` 实现的同名 shim；③ TripoSR 规范空间的「上」是 **+X**（实测椅子包围盒 X 最长），导出前绕 Z 转 90° 把 +X 对齐 +Y、取景半径给到包围球 3 倍，否则椅子躺着而且糊在镜头上。

![单图生成页：拖一张图，约 26 秒出一个能漫游的高斯场景，下面是历史列表](docs/images/gui-ff-2026-12-03.png)

![前馈出的椅子：同一套 WebGL2 查看器，W/A/S/D 能走进去看](docs/images/gui-ff-splat-2026-12-03.png)

![同一个链路跑汉堡：盘子和夹层都在（面片越薄，逆光处越透）](docs/images/gui-ff-splat-burger-2026-12-03.png)
  生成完不再跳页：结果直接摆进工作台的**漫游**页（`window.openFFInRoam(set)` 让 `pollSplat` 改问 `/api/ff_steps`、`/api/ff.bin`，画布沿用同一个查看器），历史行右边的「漫游」按钮也走同一个函数（旁边那个「点云」是另一条链路，见上）。换 run 时这段自动失效，不会把漫游页粘在旧物体上。

  ![单图生成完就地进漫游：汉堡在漫游页里，W/A/S/D 直接走进去](docs/images/gui-ff-roam-2026-12-03.png)

- **前馈结果再微调成 3DGS**（2026-12-03）：单图生成完成后，「新建 → 单图」里多出一个「再微调 3DGS」按钮——`scripts/ff-views.py` 解出前馈的 20 万颗高斯，绕物体渲 24 个视角当伪 GT、同一批点写 `sparse_pc.ply`，再起 splatfacto 1500 步。产物就是一条普通 run，`/splat?run=` 照常漫游。两个反直觉点：① 伪 GT 的背景要用**深色**（白底会让模型长出满屏白色大高斯，走进去等于站在白雾里，汉堡 3000 步从 PSNR 17.6 / 白雾变成 23.4 / 干净）；② 前馈本质是一层薄片壳，微调只能把壳擦亮，补不出背面。

![前馈的椅子再微调 1500 步：座面、靠背、四条腿都在，表面仍发虚](docs/images/gui-ff-refine-2026-12-03.png)

![汉堡前馈 + 3000 步微调：夹层和盘子清楚，背景雾跟深色底色融在一起](docs/images/gui-ff-refine-burger-2026-12-03.png)

- **Brush 的 viewer / 环绕视频**：Brush 只吐 export_&lt;step&gt;.ply，没有 config.yml，所以 ns-viewer 与 ns-video.py 那套读 load_config 的链路都用不了。为此加了两条独立通道，都直接吃 PLY：
  - scripts/brush_splat.py：解析二进制 PLY（62 个 float/顶点）→ rgb = clamp(SH_C0·f_dc + 0.5)、opacity = sigmoid、radius = max(exp(scale))，并保留 scale 三轴与四元数（查看器要靠它们算各向异性协方差）；先按「不透明度 > 0.3 的核」定中心，裁掉 2.2 倍核半径以外、以及 6 倍相机环半径以外的浮空长尾，再压成 **32 字节/点**的 splat.bin + meta.json（xyz f32×3 / scale f32×3 / quat int8×4 / rgb u8×3 / opacity u8；meta 里 `fmt:3` 标布局版本，`center`/`radius` 取**相机位**的均值与中位环半径 ×1.25，没有 transforms.json 才退回点云分位数）。GUI 的「viewer」按钮对 model=brush 会现转一次（缓存在 run 目录 splat/，之后按 mtime 复用），然后打开 /splat?run=&lt;run&gt;
  - scripts/gui/splat-view.js + splat.html + splat.js：WebGL2 高斯泼溅查看器——属性走 4 张 RGBA32F/RGBA8 纹理（位置+不透明度 / scale / 四元数 / 颜色）+ 1 张 R32I 排序纹理，顶点着色器用 `gl_InstanceID` 取高斯、算 2D 椭圆（雅可比 + 特征分解），片段阶段 `exp(-4.5 r²)` 加权、`SRC_ALPHA/ONE_MINUS_SRC_ALPHA` 远→近混合；排序是 CPU 计数排序（768 桶）。相机有「漫游 / 轨道」两种模式，键盘鼠标手柄操作见上一条；查看器做成工厂 `createSplatViewer(canvasId)`，独立页与「实时」区块各挂一个实例。标题栏直接写 export_30000 · 400,000 个高斯
  - scripts/brush-render-video.py：用 gsplat 1.4 做正规 3DGS 光栅化（EWA 各向异性协方差投影 + 按深度排序的 alpha 合成 + tile 并行，nerfstudio 的 splatfacto 后端就是它），输入是 PLY 里的原样参数（xyz / scale=exp(scale_i) / rot 四元数 wxyz / opacity=sigmoid / SH 直流项颜色）；相机环从数据集的 transforms.json 反推——相机中心平面 PCA 的法线当 up（360_garden 的法线与世界 Z 差 28.1°，硬用 Z 会把地表画斜）、环半径取相机中位数，内参按输出画幅等比缩放；绕场景一圈交 ffmpeg。GUI 的「渲染视频」按钮对 model=brush 改走它，输出 renders/&lt;实验名&gt;_orbit.mp4。实测 360_garden 30k：90 万高斯 / 1280×828 / 300 帧 / 51 s。**旧版是手写点光栅器**（每颗高斯压成 1.2~24 px 圆点、3×3 采样、按像素最近深度硬切、不排序也不做 alpha 合成），所以看起来就是一片稀疏点云，已删除
  - 三个必须知道的坑：① PLY header 写着 Vertical axis: y，但实测绕 y 转会把草地转成隧道，真正的上方向是 COLMAP 的 +z；② 整片云里绝大多数点是不透明度极低的浮空长尾（整云 p90 距离 400+，真花园半径只有 ~11），不裁就是一片噪点；包围球若用点云分位数，person2 的 p98 距离是 49.8（真实相机环半径只有 3.49），镜头会退到 55 单位外、每颗高斯投到屏幕上不足 1 像素，画面就是一层灰雾——所以 `meta.center/radius` 一律取相机位；③ 高斯坐标是 COLMAP 尺度（person2 的相机环半径 3.49，点云长尾一直甩到 61），把浏览器里的场景缩放当成米会误判「场景怎么这么大」

![Brush 的 PLY 查看器：WebGL2 高斯泼溅，能走进去（W/A/S/D），左下角带漫游/轨道与速度](docs/images/gui-splat-roam-2026-12-03.png)

![实时区块里的高斯云：同一套查看器，训练期间按导出步数切](docs/images/gui-live-splat-roam-2026-12-03.png)

![Brush 环绕视频的一帧：brush-render-video.py 用 gsplat 光栅化 export_30000.ply](docs/images/brush-orbit-2026-12-03.png)

产物：`outputs\<name>\checkpoint.pt`、`train_log.jsonl`（PSNR 曲线）、`preview.png`、`renders\demo_orbit.mp4`。

## 结果与指标（本机实测，2026-11-29）

样例数据 `data/synthetic_tex`（30 张 640×480 合成图：蓝橙条纹球 + 黑白格地面）。`splatfacto` 全帧参与、`num_downscales 0`、`--all-frames`：

| 迭代数 | 耗时 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| 7000 | 4 分 06 秒 | 23.98 | 0.816 | 0.211 |
| **30000** | **17.3 分钟**（1037 秒） | **28.70** | **0.917** | **0.082** |

指标来源：`scripts/ns-tool.py eval` → `outputs/eval-synth-tex-all7k.json` / `outputs/eval-synth-tex-30k.json`（30 张整图 640×480）。
30k 的 checkpoint 在 `outputs/ns/synth-tex-30k-all/splatfacto/2026-11-29_173400/`，高斯数随迭代增长（7k 时 673k）。
实时漫游：viewer `512×395px` 实时出图（`scripts/ns-tool.py viewer` → localhost:7007）。

![viewer 实时漫游：蓝橙条纹球与训练相机视锥](docs/images/viewer-2026-11-29.png)

视频：`renders/synth-tex-30k-sweep.mp4`（240 帧 / 8 秒 / 640×480 / 6.2 MB），沿训练相机序列插值，逐帧干净。

### 几何精度（同一 30k checkpoint，用生成器的解析真值）

合成场景可以输出精确的深度/法线，所以除了 PSNR 还能算几何。实测（`results/geometry_30k_grid120.json`、`results/pointcloud_30k.json`）：

| 口径 | 全部 120 视角 | seen 30 | unseen 90 |
|---|---|---|---|
| 深度 abs_rel ↓ | 0.50 | 0.51 | 0.50 |
| 深度 abs_rel（物体区）↓ | 0.14 | 0.14 | 0.14 |
| 深度 abs_rel（地面区）↓ | 0.67 | 0.69 | 0.66 |
| 法线夹角（s=10 平滑）↓ | 62.1° | 62.2° | 62.1° |

点云口径（874,395 个高斯，opacity>0.1 的 769,233 个）：

| 指标 | mean | median | p95 |
|---|---|---|---|
| 完整度（真值表面 → 最近高斯）↓ | 0.199 m | 0.106 m | 0.629 m |
| 精度（高斯中心 → 最近真值表面，仅真值体积内）↓ | 1.323 m | 1.719 m | 2.166 m |

读法：**表面覆盖到了，但高斯中心不等于表面采样**——大量看不见的小高斯浮在空处（47.6% 的高斯离场景中心超过 2 个归一化单位），这正是渲染图里黑色噪点的来源。所以本书所有几何数字都分开报「覆盖」和「精度」，跨技术只比同视角相对差。细节见 [docs/NEXT.md](docs/NEXT.md) §3。

> **为什么视频仍推荐 `--mode path`（沿训练序列插值）**：`data/synthetic_tex` 的 30 台相机是**完整环拍、每 12° 一张**（`scripts/check-coverage.py` 实测覆盖 348°、半径恒 3.2、高度恒 1.392）。绕圈本身不需要穿空洞，但**两个训练视角中间（Δθ≤6°）模型插不准**：30k 模型在训练视角上 PSNR 28.57，在中间的视角上只有 13.62（SSIM 0.24），画面就是「球被切开 + 黑条纹」。
> 所以：演示视频走 `--mode path`（每帧都落在训练视角上，逐帧干净）；`--mode orbit` 留给「覆盖够 + 采得密」的数据。更多实测见 `docs/RESEARCH.md` §2.4。

### 两种表示方式的对照（M3，2026-11-29）

同一个数据集、同一套位姿、30 张全参与训练，只换"表示方式"，各跑 7000 迭代：

| | nerfacto（连续场 + tcnn 哈希编码） | splatfacto（3D 高斯） |
|---|---|---|
| 训练耗时 | 34.00 分钟（0.291 s/iter） | **2.48 分钟**（0.021 s/iter） |
| 峰值显存 | 2.75 GB | **0.96 GB** |
| PSNR（6 图子集 @320×240，同口径） | 17.39 | **21.46** |
| SSIM（同上） | 0.345 | **0.742** |
| 整图 30 张 @640×480 | >35 分钟没跑完 | **PSNR 23.98 / SSIM 0.816 / LPIPS 0.211** |
| 观感 | 轮廓正确但整体偏糊，7000 迭代远未收敛 | 条纹锐利、地面格纹清晰 |

![同一视角上下对照：上 nerfacto-7k，下 splatfacto-7k](docs/images/compare-nerfacto-splatfacto.png)

### 三条技术路线同表（2026-12-02，协议不同，不可横比）

| 技术 | 协议 | PSNR | SSIM | 备注 |
|---|---|---|---|---|
| splatfacto 30k | 训练视角 30 个（全部参与训练） | **28.70** | 0.917 | 上线标准，最乐观 |
| splatfacto 30k | 跨视角网格 120 个（训练视角之间 3°） | 17.36 | 0.409 | 同一模型，只换评价视角 |
| splatfacto 30k | 中间视角 90 个（unseen） | 13.62 | 0.241 | 与两张 GT 相隔 3° 的 15.38 同量级 |
| Brush 30k | 留出 4 of 30 视角（`--eval-split-every 3`） | 15.13 ± 1.78 | 0.323 | 零编译、13 分钟；训练视角未报 |
| mininerf 70k | 训练光线滑动平均 | 20.91 | — | 不是留出指标，只作保底参考 |

汇总脚本 `scripts/research-tech-compare.py` 会把这张表写成 `results/tech_compare.json`，GUI「对比」页签直接读它。**答辩时必须先说协议再说数字**：28.70 与 15.13 不是同一把尺子。

结论：本机 8 GB 卡上，**演示用 splatfacto**（又快又准）。**nerfacto 已弃用**——整图评测连跑两次都在第 35~40 分钟被打断（单张 60~80 秒），训练也要 34 分钟才到 17.4；它的数字留在文档里，只用于讲"连续场表示 vs 显式高斯基元"的时间/质量 trade-off。复现命令与踩坑见 [DEVELOPMENT.md 8.4](docs/DEVELOPMENT.md)。

### 创新点实测（2026-12-01）

**A 频谱感知评测**：把 splatfacto 30k 在 120 视角网格上的 PSNR 按八度带拆开（带内 PSNR 按该带能量归一）。

| | seen 30 视角 | unseen 90 视角 | ceiling（最近训练图）|
|---|---|---|---|
| 全频 PSNR | 28.57 | 13.62 | — |
| BL-PSNR（能量加权）| 28.38 | **9.13** | 12.97 |
| f_eff20（能分辨到多细）| 0.500（Nyquist）| **0.022 cycles/px** | 0.059 |

unseen 视角前五个频带的 PSNR 全为负（误差能量 > 信号能量），只有 < 0.0156 cycles/px 那一带还剩 9.99 dB ⇒ **未观测方向上只有约 45 像素以上的结构是可靠的**，「13.6 dB」不是模型崩了，而是这套高频纹理场景的跨视角评测本来就这个量级。

**B 主动采集规划器**：从 6 张挤在 60° 弧内的 seed 出发，三种策略各补 4 张、各训 7000 迭代：

| 策略 | 最大角空缺 | unseen PSNR | unseen SSIM |
|---|---|---|---|
| G-Gap（几何空隙）| 75.0° | 12.02 ± 1.14 | 0.154 |
| Random | 78.0° | 11.91 ± 0.98 | 0.141 |
| O-Gap（oracle 上界）| 87.0° | 11.93 ± 0.91 | 0.132 |

差异 0.11 dB，落在噪声内 —— **判据「规划比随机高 ≥1 dB」未达成**。但 SSIM 与最大角空缺严格单调（75°→0.154、78°→0.141、87°→0.132），说明覆盖均匀性对结构一致性有方向一致但量级很小的作用。原因是这个场景**旋转对称**：6 张 seed 已经把球体几何定死，新视角带来的都是同分布的高频细节。要让 B 成立，需要真实桌面场景或带遮挡的合成场景（详见 [INNOVATION §5.3](docs/INNOVATION.md)）。

## 目录

| 路径 | 内容 |
|---|---|
| [docs/TASKS-3D.md](docs/TASKS-3D.md) | **当前主线**：照片 → 会跳舞的人 → 人进 3DGS 场景（Anny 路线 S0–S6、M1–M5 判据、风险止损） |
| [docs/GUI.md](docs/GUI.md) | 场景 / 人物工作台的 UI 开发规范：令牌、布局、三件交互层、控件与文案规则、自检清单与坑对照表 |
| [docs/LAB.md](docs/LAB.md) | **探索台（当前验收口径）**：图片 → 3D 的四条目标轴（更少图 / 更快 / 反光 / 采集）、三个可证伪问题、评测矩阵、协议硬约束、最小实验路线图与实验记录 |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | 开发文档：目标、原理、本机实测配置、Windows 安装实录、数据规范、4 周计划、命令手册、演示脚本、风险表 |
| [docs/INNOVATION.md](docs/INNOVATION.md) | 创新点：频谱感知评测（A）与主动采集规划器（B）——问题、定义、接口、实验协议、判据、风险、实测回填 |
| [docs/PRESENTATION.md](docs/PRESENTATION.md) | 展示层创新：浏览器实时漫游、训练生长时间轴、频域对照图、采集选点动画、单图 3D、三技术同屏——每条都标了「挂 GUI 哪里」；含立项硬规则与演示验收清单 |
| [docs/NEXT.md](docs/NEXT.md) | 下一阶段：少图重建 + 几何真值评测（深度/法线/反照率 pass、深度与点云指标、少图实验计划、实测回填）|
| [docs/RESEARCH.md](docs/RESEARCH.md) | 研究管线：比较矩阵框架、技术选型与排除理由、统一评测协议（120 视角网格 / 指标口径 / 坐标一致性）、实验 E1–E7、脚本清单与判据、成本预算、交付物与章节映射、风险备选 |
| `src/mininerf/` | 自研纯 PyTorch NeRF（dataset / model / train / render） |
| `scripts/` | 环境搭建、CUDA 扩展编译、合成数据、COLMAP 预处理、一键训练、自检 |
| `tools/` | 本地二进制与工具链（不入库）：`colmap/`、`colmap-shim/`、`brush/`、`cuda-12.8/`、`VS2022/` |

### 脚本速查

| 目的 | 脚本 |
|---|---|
| 环境自检（八项） | `scripts/check-env8.py` |
| 扩展是否可用 | `scripts/check-exts.py`、`scripts/test-tcnn.py` |
| 生成合成场景 | `scripts/make-synthetic-scene.py` |
| 照片 / 视频 → 位姿 | `scripts/process-photos.ps1` |
| 一键训练 + 环绕视频（mininerf） | `scripts/run-demo.ps1` |
| nerfstudio 训练 + 进度条 | `scripts/ns-run.py` |
| 训练控制台（网页 GUI） | `scripts/start-gui.ps1` → `scripts/ns-gui.py`（+ `scripts/ns-preview.py` 预览 worker、`scripts/gui/` 前端） |
| 视频渲染（支持 splatfacto；`--mode path` 沿训练序列 / `orbit` 绕圈 / `spiral` 原版） | `scripts/ns-video.py` |
| 采集覆盖诊断（能不能绕 360°，先跑这个） | `scripts/check-coverage.py` |
| 覆盖度曲线 E2（6/10/15/20/25/30 视角各训一遍并评测） | `scripts/research-run-e2.ps1` |
| 生成 120 视角评测网格（3° 步长，与训练集同源） | `scripts/research-evalgrid.py` |
| 跨视角评测（seen/unseen + ceiling 基线 + 存对比图） | `scripts/research-cross-eval.py` |
| 频谱感知评测（把 PSNR 拆成结构/细节，带 ceiling 曲线） | `scripts/research-spectral.py` |
| 主动采集规划（gap/random/oracle，直接写成可训练数据集） | `scripts/research-active-capture.py` |
| 几何评测：渲染深度 vs 解析深度真值（abs_rel / delta1 / 法线夹角，按 seen/unseen 分组） | `scripts/research-geometry-eval.py` |
| 几何评测：点云精度/完整度（3DGS 高斯中心 ↔ 真值表面） | `scripts/research-pointcloud-eval.py` |
| 点云导出（GUI 查看器用，20 字节/点二进制） | `scripts/export-pointcloud.py` |
| Brush 评测（留出视角 PSNR / SSIM / LPIPS / 分带） | `scripts/brush-eval.py` |
| Brush 训练启动器（GUI 用，写 status.json + 预览帧） | `scripts/brush-run.py` |
| Brush PLY / nerfstudio checkpoint → 32 字节/点 splat.bin + meta（viewer 用） | `scripts/brush_splat.py`、`scripts/nsplat.py` |
| 单图 → 3D 前馈（TripoSR → 网格 → 20 万高斯，写同一份 splat.bin） | `scripts/ff-init.py` |
| 前馈结果 → 多视角伪 GT + `sparse_pc.ply`，当 splatfacto 的初始点继续微调 | `scripts/ff-views.py` |
| 人物冒烟（Anny 实例化 / 104 骨 / 导出 PLY） | `scripts/anny-smoke.py`（待写） |
| 照片拟合体型（轮廓 IoU + 关键点重投影） | `scripts/anny-shape-fit.py`（待写） |
| 动作重定向（Mixamo / AMASS → 104 骨） | `scripts/bvh-to-anny.py`（待写） |
| 导出 GLB（+ 验收打印） | `scripts/anny-export-glb.py`（待写） |
| 按等角度抽帧造少图子集（抽帧 + 复制图 + 按可见性过滤稀疏点云） | `scripts/views-subset.py` |
| Brush PLY → 环绕视频（gsplat 3DGS 光栅化 + ffmpeg） | `scripts/brush-render-video.py` |
| mininerf 训练启动器（GUI 用，同上） | `scripts/mininerf-run.py` |
| 启动器共享件（status.json 原子写 / 预览帧镜像） | `scripts/runner_compat.py` |
| 三条技术路线指标汇总（GUI 对比页签） | `scripts/research-tech-compare.py` |
| nerfstudio 官方 CLI 包装（eval / viewer / render / export / process-data） | `scripts/ns-tool.py` |
| 对比实验训练器（nerfacto 换 VanillaDataManager，无命名管道） | `scripts/ns-exp.py` |
| 给 VanillaDataManager 的 checkpoint 算指标 | `scripts/ns-eval-vanilla.py` |
| 快速子集指标（30 张里取 N 张，比官方整图 eval 快一个数量级） | `scripts/ns-eval-quick.py` |
| 同视角并排对比图（nerfacto / splatfacto） | `scripts/compare-models.py` |
| 渲染质量诊断（训练相机 / eval 相机对比） | `scripts/diag-render-cams.py` |
| 训练速度基准（mininerf） | `scripts/bench-speed.py` |
| 显存/速度基准（nerfacto 模型侧） | `scripts/bench-nerfacto.py` |
| 显存/速度基准（splatfacto 真实训练） | `scripts/bench-splatfacto.py` |
| 任意命令的显存峰值采样 | `scripts/measure-vram.py` |
| 编译 nerfacc / gsplat / tcnn | `scripts/build-nerfacc-manual.bat`、`build-gsplat.bat`、`build-tcnn.bat` |
| 组装 CUDA 12.8 + 补头文件 | `scripts/assemble-cuda128.py`、`download-cuda-redist.py`、`graft-*.py`、`get-nvrtc.py` |

## 里程碑

| 里程碑 | 目标 | 验收物 |
|---|---|---|
| M0 | 环境可用 | 八项自检全绿（`scripts/check-env8.py`）**已达成** |
| M1 | 合成数据全管线跑通 | viewer 里能自由旋转合成场景 **已达成**（2026-11-29） |
| M2 | 真实场景重建 | 1 个真实场景可漫游 + 环绕视频 |
| M3 | 对比实验 | nerfacto vs splatfacto 指标表 **已达成**（见「两种表示方式的对照」） |
| M4 | 演示包装 | 10 分钟脚本 + 全量录屏备份；训练控制台（网页 GUI + 中间产物时间轴）**已完成**（2026-12-02） |
| M5 | 交互式证据 | 评测区五个页签 + 独立实时区块（含三技术对比）+ 点云查看器 + 代表视角图入库 **已完成**（2026-12-02），PSNR 28.7 与 unseen 13.6 能当场点出来，Brush / mininerf 也能在同一个控制台里启动 |
| M6 | 场景 × 人物（静态） | 数字人站进 3DGS 场景，比例 / 落地 / 接触阴影正确 **未开始**（TASKS-3D S6 P1） |
| M7 | 场景 × 人物（动态） | ≥10 s 舞蹈在浏览器实时播放、可自由转视角、遮挡正确 **未开始**（S6 P2–P3） |

## Windows 上的坑（都已在文档里写清）

1. **ninja 跑 nvcc 会静默挂死** → 用 `.venv/Lib/site-packages/_nerf_jit_patch.py` 改为「`ninja -t commands` 取命令 + 并行执行 + 串行链接」。
2. **MSVC 报 C2872「std: 不明确的符号」** → nvcc 必须加 `-Xcompiler /permissive-`。
3. **控制台编码导致 cl 输出解码失败** → `sitecustomize.py` 给 `oem` codec 加 UTF-8 兜底；bat 里 `chcp 936` + `VSLANG=1033`。
4. **COLMAP 4.x 参数改名** → `tools/colmap-shim/colmap.cmd` 把 `--SiftExtraction.*` 映射到 `--FeatureExtraction.*`。
5. **Windows 控制台 GBK** → 训练前设 `PYTHONUTF8=1`，否则 emoji 日志会 `UnicodeEncodeError`。
6. **pip 的 Windows 轮子不带 .lib** → 只抽 CUDA 头文件，链接只需要 `cudart.lib` / `nvrtc.lib`。
7. **torch 默认往 `C:\Users\<你>\.cache\torch` 下权重**（splatfacto 的 LPIPS 要下 AlexNet）→ 受限账户写不进去，`ns-run.py` 已把 `TORCH_HOME` / `HF_HOME` 重定向到 `tools\cache\`。
8. **nerfacto 依赖多进程命名管道** → 在某些受沙箱/受限令牌约束的终端里会 `PermissionError: [WinError 5]`；换 `splatfacto`（单进程读图）或在普通 PowerShell 窗口里跑即可。
9. **CUDA_HOME 会被两处悄悄改写** → ①用户环境变量里 `CUDA_HOME` 指向 `C:\Program Files\...\v12.8`（带空格，nvcc 路径一空格就编不了）②`vcvars64.bat` 会按注册表探测系统 CUDA 再覆盖一次 ③`sitecustomize` 比 `prepare_env` 更早导入 torch，`cpp_extension.CUDA_HOME` 已被固化。`ns-run.py` 现在三处都强制改回 `tools\cuda-12.8`。
10. **torch ≥ 2.6 的 `torch.load` 默认 `weights_only=True`** → nerfstudio 1.1.5 的 checkpoint 会加载失败（`Unsupported global: numpy...`）。已在 `sitecustomize.py` 里把默认值改回 `False`，所有 `ns-render` / `ns-eval` 才能用。
11. **环绕视频不能直接用 `ns-render spiral`**，有两个独立原因：①`render.py:673` 的 `assert isinstance(datamanager, ...)` 只允许 Vanilla/Parallel/RandomCameras，splatfacto 的 `FullImageDatamanager` 直接 `AssertionError`；②`nerfstudio/cameras/camera_paths.py:55` 的 `get_spiral_path(radius=...)` 里半径是**相机局部坐标系下的绝对量**（默认 0.1~0.35），对归一化后的场景（相机距原点约 1）太小，相机只会在原地抖一小圈、直接钻进模型内部（渲染出来是球体占满画面、地面糊成黑白噪点）；它还把 `camera_to_worlds[0,:3,2]`（相机 +z，实际朝后）当 up 轴。→ `scripts/ns-video.py` 改成自研环绕轨迹：目标点取所有训练相机朝向射线的最小二乘交点，轨迹平面取相机中心点云的拟合平面，半径/高度取训练相机的平均值（`--radius 0` 即自动），再逐帧 `pipeline.model.get_outputs_for_camera` + ffmpeg 编码。
12. **tiny-cuda-nn 没有融合 MLP** → `nerfstudio/models/nerfacto.py:125` 默认 `implementation: "tcnn"`，走到 `nerfstudio/field_components/mlp.py:252` 的 `tcnn.NetworkWithInputEncoding` 就抛 `Cannot create NetworkWithInputEncoding because tiny-cuda-nn was not compiled with neural network support`。`scripts/ns-run.py` 已自动给 nerfacto 系列补 `--pipeline.model.implementation torch`，手写 `ns-train` 时要自己加（`splatfacto` 不受影响）。
13. **3DGS 的 eval PSNR 会低得吓人，不代表重建坏了** → 本机 `data/synthetic_tex` 训练到 30k 迭代：TensorBoard 里 `Train Metrics Dict/psnr` = **30.97**，但 `Eval Images Metrics/psnr` 只有 **13.33**（held-out 的 3 张图完全没被覆盖，高斯在无约束方向长出大团噪声）。判断重建好坏要看**训练视角渲染 + 环绕视频**，不要只看 eval 指标；`scripts/diag-render-cams.py` 会把训练/评测相机的渲染图都存下来做对照。更要紧的是这些 held-out 图会在环绕视频里留下**空洞扇区**：本机 `eval_mode: fraction`（`train_split_fraction` 默认 0.9）挖掉的是索引 0/10/20，正好是 0°/120°/240°，渲染到那儿球会被切开、糊成黑条纹。重训时把 dataparser 子命令放到命令最后并加 `--eval-mode all`（`ns-train splatfacto --data ... nerfstudio-data --eval-mode all`；`nerfstudio/data/dataparsers/nerfstudio_dataparser.py:62`，:215 走 `get_train_eval_split_all`，所有图都参与训练）即可消除——注意写成 `--pipeline.datamanager.dataparser.eval-mode all` 会被 tyro 判为 Unrecognized options，因为 dataparser 在 CLI 上是**位置子命令**；`scripts/ns-video.py` 现在会先打印覆盖检查（本机实测 240 帧里 21 帧离最近训练相机超过 6°、最差 12°）；用 `scripts/ns-run.py --all-frames` 也可以，它会在命令末尾替你补上这个子命令——实测重训 7000 迭代（640×480、30 图）只花 **4 分 06 秒**，重渲的环绕视频抽帧全干净。但**更根本的一条**：30k 全帧重训后绕圈到末段依然会切球，原因**不是覆盖空洞**（实测 30 台相机覆盖 348°、每 12° 一张），而是**两个训练视角中间模型插不准**：训练视角 PSNR 28.57 / SSIM 0.91，中间视角只有 13.62 / 0.24（详见 `docs/RESEARCH.md` §2.4）。所以演示视频用 `scripts/ns-video.py --mode path`（每帧落在训练视角上）；真要绕圈，先 `scripts/check-coverage.py` 确认覆盖 ≥320°，再确认采集够密（间隔 ≤5°）。
14. **直接跑 `ns-eval.exe` / `ns-viewer.exe` 会绕开环境准备** → 这些 `.exe` 不走 `scripts/ns-run.py` 的 `prepare_env()`，于是 `TORCH_EXTENSIONS_DIR` 退回 `C:\Users\<你>\AppData\Local\torch_extensions`（gsplat 发现没有现成 kernel 就重新编译，并在 `gsplat/cuda/_backend.py:125` 的 `shutil.rmtree(build_dir)` 撞 `PermissionError: [WinError 5]`），`CUDA_HOME` 也会退回系统路径。→ 统一改用 `python scripts\ns-tool.py {eval|viewer|render|export|process-data} ...`，它会先 `prepare_env()` 再调用同一个 `nerfstudio` 入口（`[jit] cached (gsplat_cuda.pyd), skip rebuild` 会正常命中）。

## 许可协议

本项目基于 [MIT License](LICENSE) 开源。
