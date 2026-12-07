# nerf-scene-demo

> 手机拍几十张照片，重建一个能走进去的 3D 场景；按本人照片拟合一个会跳舞的数字人；把人放进场景里出片。

原生 Windows 11、免 WSL，一张 8 GB 显卡（RTX 5060 Laptop）跑完全流程。仓库里同时带了**命令行流水线**和一个零依赖的**本地网页工作台**：场景重建、数字人生成、评测都在浏览器里点。

```
powershell -ExecutionPolicy Bypass -File scripts\start-gui.ps1     # 然后开 http://127.0.0.1:8501
```

![场景工作台](docs/images/gui-workbench-2026-12-03.png)

## 能做什么

| 能力 | 输入 → 输出 | 实测 |
|---|---|---|
| **场景重建** | 30–280 张照片 / 单图 / 少图 → 可漫游的 3DGS 场景 + 环绕视频 | splatfacto 30k 训完 17.3 分钟，训练视角 PSNR **28.70** / SSIM 0.917 |
| **数字人** | 6–120 张人物照 → 104 骨的 GLB（Anny 参数化人体 + 蒙皮 + Mixamo 动作） | 一条命令出全套；剪影 IoU 0.78（干净帧 0.80），人脸余弦 0.49 |
| **工作台** | 浏览器里的场景 / 人物两个工作台 | 标准库 `http.server`，不装 Streamlit、不装 Node |

## 快速开始

### 0) 环境

Windows 11 + NVIDIA 显卡（本项目在 RTX 5060 Laptop 8 GB / sm_120 上开发），Python 3.10，依赖全部装在仓库内的 `.venv` 里，不动系统环境。

```powershell
git clone https://github.com/SongDonghan/nerf-scene-demo.git
cd nerf-scene-demo

# 一次性：Python 3.10 + torch cu128 + nerfstudio（走 uv）
powershell -ExecutionPolicy Bypass -File scripts\setup-env.ps1

# 自检：应当 8/8 通过（GPU / MSVC / nvcc / torch / tcnn / ns-train / COLMAP / ffmpeg）
cmd /c "scripts\run-env-python.bat" scripts\check-env8.py
```

编译类扩展（nerfacc / gsplat / tiny-cuda-nn）需要 VS2022 MSVC + CUDA 12.8，步骤与踩坑见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) §3。**编译没搞定也能用**：路线 A 的 mininerf 只需要 torch。

### 1) 打开工作台

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start-gui.ps1
```

浏览器打开 **http://127.0.0.1:8501**，三个入口：

| 路由 | 是什么 |
|---|---|
| `/` | 开始页：人物 / 场景两条路线入口，底部是数据集、GPU、服务状态 |
| `/ws` | 场景工作台：新建（选数据集 / 模型 / 迭代）、运行（进度 + 实时预览 + 日志）、漫游、评测 |
| `/char` | 人物工作台：动作（播 GLB）、骨架、重定向、评测、新建（选数据集一键出整套 GLB） |

服务是单文件 `scripts/ns-gui.py`（Python 标准库），前端在 `scripts/gui/`。端口被占用时加 `--port 8502`。改前端之前先读 [docs/GUI.md](docs/GUI.md)（令牌、布局、交互层与自检清单）。

### 2) 建一个数字人

输入是 **`data/ns/<名字>/`**：`images/` + `transforms.json`（手机围着人拍 30–120 张，`scripts/process-photos.ps1` 会生成位姿）。然后一条命令：

```powershell
.venv\Scripts\python.exe scripts\person-build.py --name zhangsan
.venv\Scripts\python.exe scripts\person-build.py --name zhangsan --clips walk,idle_fight   # 只出指定动作
```

七步流水线：抠像 → 17 个 COCO 关节 → 多视角三角化 → 体型拟合（Anny phenotype）→ 骨架与蒙皮 → 头部照片贴图 → Blender 导出 GLB。**每步先看产物、在就跳过**，中途挂掉重跑只补缺的；`--force` 全量重跑。

产物落在 `data/anny/<名字>/`：

| 文件 | 内容 |
|---|---|
| `<动作>.glb` | 标准体型 + 动作（舞蹈 / 走路 / 待机） |
| `<动作>_fit.glb` | 换成按本人骨段长拟合的体型 |
| `<动作>_fit_tex.glb` | 再叠上照片贴脸的头部 |

不想敲命令：`/char` 的「新建」页签选数据集点「生成」，日志实时打到页面上，出完直接「打开」。

### 3) 重建一个场景

```powershell
# 照片 → 位姿（COLMAP）
powershell -ExecutionPolicy Bypass -File scripts\process-photos.ps1 -Images D:\shots\room -Out data\room

# 训练（splatfacto，30 张 640×480 约 17 分钟）
.venv\Scripts\python.exe scripts\ns-run.py --model splatfacto --data data\room --iters 30000 --all-frames

# 沿训练轨迹出片（每帧都落在训练视角上，最干净）
.venv\Scripts\python.exe scripts\ns-video.py --load-config outputs\<run>\config.yml --mode path --out renders\room.mp4
```

不想拍照片、也不想装编译环境，先用合成场景验证管线：

```powershell
.venv\Scripts\python.exe scripts\make-synthetic-scene.py --out data\synthetic --frames 24
$env:PYTHONPATH = "src"    # mininerf 在 src/ 下
.venv\Scripts\python.exe -m mininerf.train --data data\synthetic --out outputs\demo --iters 20000 --bf16
.venv\Scripts\python.exe -m mininerf.render --ckpt outputs\demo\checkpoint.pt --data data\synthetic --out renders\demo_orbit.mp4
```

### 4) 公开数据集（可选）

20 个场景已转成 nerfstudio 格式（Blender 8 / Mip-NeRF 360 8 / nerfstudio 3 / Tanks and Temples 1），控制台下拉框直接选。数据不入库，重下两条命令：

```powershell
.venv\Scripts\python.exe scripts\fetch-hf.py --repo nvs-bench/mipnerf360 --dest data\ext\mipnerf360
.venv\Scripts\python.exe scripts\colmap-to-ns.py --src data\ext\mipnerf360\bonsai ^
    --model data\ext\mipnerf360\bonsai\sparse\0 --out data\ns\360_bonsai
```

## 实测数字

同一张 8 GB 卡，全部可复现（脚本与协议见文档）：

| 项目 | 协议 | 耗时 | 质量 |
|---|---|---|---|
| splatfacto 30k | 训练视角 30 个 | 17.3 min | PSNR **28.70** / SSIM 0.917 / LPIPS 0.082 |
| splatfacto 30k | 跨视角网格 120 个 | 同一模型 | PSNR 17.36 / SSIM 0.409 |
| splatfacto 30k | 中间未观测视角 90 个 | 同一模型 | PSNR 13.62 / SSIM 0.241 |
| Brush 30k | 留出 4/30 视角 | 13 min | PSNR 15.13 / SSIM 0.323 |
| mininerf 20k | 训练光线滑动平均 | 42 min | PSNR ≈ 19–20 |
| 人物剪影 | 120 帧逐帧轮廓 IoU | — | 干净帧 **0.7992** / 全帧 0.7810 |
| 人脸 | ArcFace 余弦（同一人判据 0.363） | — | **0.4906** |

**先说协议再说数字**：28.70 是全参与训练的视角，15.13 是留出视角，两者不是一把尺子。评测页把这一条写在每行明细里。

![评测区：总览三格 + 逐帧剪影 IoU + 围度](docs/images/gui-eval-2026-12-02.png)

## 设计取舍

- **人不用 3DGS 抽壳**：高斯是渲染表示，抽不出关节与拓扑。实测把 splat 直接绑骨，手臂从 1,394 涨到 47,294 个高斯仍然断层。所以走参数化人体（Anny 104 骨 + 自带蒙皮），几何靠照片拟合。
- **场景用 splatfacto，nerfacto 已弃用**：同一数据集 7k 迭代，splatfacto 2.5 分钟到 PSNR 21.46，nerfacto 34 分钟只有 17.39。nerfacto 的数字留在文档里，只用于讲「连续场 vs 显式高斯基元」的 trade-off。
- **不做光线追踪**：3DGS 没有可求交的曲面，反射与二次弹射做不到。只做屏幕空间（接触阴影 / SSAO），场景转网格再光追受点云精度限制（中位 1.72 m），不值得。
- **零依赖优先**：工作台用标准库 `http.server`，保底路线用纯 PyTorch。演示当天编译链坏了也能出片。

## 目录

| 路径 | 内容 |
|---|---|
| `scripts/` | 98 个脚本：环境、CUDA 扩展编译、合成数据、COLMAP 预处理、训练启动器、人物流水线、评测 |
| `scripts/gui/` | 工作台前端（`index.html` / `char.html` / `style.css` / `app.js` / `char.js` …） |
| `src/mininerf/` | 自研纯 PyTorch NeRF（dataset / model / train / render） |
| `data/` | 数据集、人物产物（不入库） |
| `docs/` | 全部开发文档，见下 |
| `tools/` | 本地二进制：COLMAP、Brush、CUDA 12.8、VS2022（不入库） |
| `results/` | 评测结果与代表视角图 |

## 文档

| 文档 | 读它做什么 |
|---|---|
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | 原理、本机实测配置、Windows 安装实录、数据规范、命令手册、**14 条 Windows 坑** |
| [docs/GUI.md](docs/GUI.md) | 工作台 UI 规范：令牌、布局、交互层、控件与文案规则、自检清单 |
| [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md) | **自研与开源的边界**：每个模块谁写的、第三方组件与许可、数据来源、贡献该怎么表述 |
| [docs/ROADMAP.md](docs/ROADMAP.md) | **唯一的路线图**：场景线与人物线现状、S6 合成方案、M1–M5 判据、下一步顺序与「别再走」清单 |
| [docs/RESEARCH.md](docs/RESEARCH.md) | 技术选型与排除理由、统一评测协议、实验 E1–E7 |
| [docs/INNOVATION.md](docs/INNOVATION.md) | 两个创新点的定义、协议、判据与实测回填 |
| [docs/PRESENTATION.md](docs/PRESENTATION.md) | 展示层方案：实时漫游、训练生长时间轴、频域对照 |
| [docs/LAB.md](docs/LAB.md) | 探索台：四条目标轴、可证伪问题、实验矩阵 |

## 已知限制

1. **8 GB 显存是硬边界**：nerfacto 4096 rays 就吃掉 2.17 GB，整图评测跑不完；训练前先关浏览器（桌面程序空闲能占 6.6 GB）。
2. **tiny-cuda-nn 以 `--no-networks` 构建**：哈希编码可用，CUTLASS 融合 MLP 不可用。`scripts/ns-run.py` 会给 nerfacto 系列自动补 `--pipeline.model.implementation torch`，手写 `ns-train` 时要自己加。
3. **3DGS 的 eval PSNR 会低得吓人**：本机 30k 模型训练视角 30.97、留出视角只有 13.33，原因是中间视角插不准（训练视角 3° 之外掉到 13.62）。判断好坏看训练视角渲染 + 环绕视频，或直接用 `--mode path` 出片。
4. **脸已换成扫描头，但头是薄壳**：手机没拍后脑下半截，45°/侧视能看穿；头发是扫描糊块、没有发丝，也没有表情骨。详见 [docs/ROADMAP.md](docs/ROADMAP.md) §3.5。
5. **剪影 IoU 0.8110（干净帧）**：剩余缺口是衣服形状，不是厚度（厚度场只加 0.0014）。再往上要上逐帧姿态或 MExECON。
6. **人在场景里（合成）还没开工**：尺度、落地、共享深度、接触阴影的方案已写在 [docs/ROADMAP.md](docs/ROADMAP.md) §4。
7. **深度先验实测不达标、没有接线**：Depth Pro 2 在合成球 120 帧上整场拟尺度后 abs_rel 0.2485（S）/ 0.2763（B），判据 0.15 不通过；详见 [docs/ROADMAP.md](docs/ROADMAP.md) §2.6，评测页「深度先验」页签可直接看数。

## 许可

本项目基于 [MIT License](LICENSE) 开源。第三方模型与二进制（Brush、COLMAP、Anny、TripoSR 等）各自遵循其原始许可。

其中 **Depth Pro 2 的模型权重**采用 Apple Machine Learning Research Model License，**仅限非商业科研用途**；
本项目为纯科研项目，不使用它做产品化路径。详见 [docs/ROADMAP.md](docs/ROADMAP.md) §2.6。
