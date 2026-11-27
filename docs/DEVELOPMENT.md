# 神经隐式场课程演示项目 · 开发文档

| 项 | 内容 |
|---|---|
| 文档版本 | v1.0 |
| 编写日期 | 2026-11-27 |
| 项目类型 | 课程演示（非科研、非作品集） |
| 主技术 | 神经隐式场（NeRF 家族：nerfacto / 3D Gaussian Splatting） |
| 实施周期 | 4 周 |
| 文档状态 | 方案定稿，代码与环境待执行 |

---

## 1. 项目目标

### 1.1 一句话定位

用手机拍 80~150 张照片，训练一个神经网络"记住"整个场景，然后在网页浏览器里以任意视角实时漫游。

答辩时最有力的一句：**没有 3D 建模，没有扫描仪，只有一个神经网络和 100 张照片。**

### 1.2 必须达成的目标（G1–G5）

| 编号 | 目标 | 判定方式 |
|---|---|---|
| G1 | 全管线跑通 | 从原始视频/照片到网页可漫游，一条命令链走完，无需手工改中间文件 |
| G2 | 真实场景重建成功 | 至少 1 个真实场景可自由视角浏览，近景清晰、无明显漂浮块 |
| G3 | 网页实时交互 | 浏览器中拖拽旋转 / 缩放流畅（交互帧率可接受，现场不卡死） |
| G4 | 表示方式对比 | 同一数据训 nerfacto 与 splatfacto，产出指标与观感对比 |
| G5 | 演示可复现 | 10 分钟演示脚本 + 全量录屏备份，设备故障也能演完 |

### 1.3 明确不做（非目标）

- 不追求算法创新、不发论文、不做消融实验的科学严谨性论证。
- **不自己写训练代码**：不改网络结构、不手写 loss、不实现体渲染。所有训练走 nerfstudio CLI。
- 不做动态场景（人/车运动）、不做 SLAM 在线重建、不做语义编辑与场景擦除（列为可选加分项，见第 12 节）。

### 1.4 决策口径

当"效果更好"与"能稳定演完"冲突时，**优先稳定**：降分辨率、降帧数、减少场景数量，都比现场翻车好。

---

## 2. 技术路线

### 2.1 总体数据流

~~~text
                     ┌──────────────────────────────────────────┐
   手机拍摄          │  位姿估计（COLMAP，ns-process-data 自动调用）│
   照片/视频  ──────► │  输出：images/ + transforms.json（每张的  │
   80~150 张          │  相机内外参）                             │
                     └───────────────────┬──────────────────────┘
                                         │
                    ┌────────────────────▼─────────────────────┐
                    │  训练神经隐式场（nerfstudio，单卡）        │
                    │  ├─ nerfacto：多分辨率哈希 + MLP + 体渲染  │
                    │  └─ splatfacto：3D 高斯 + 可微光栅化       │
                    └────────────────────┬─────────────────────┘
                                         │
              ┌──────────────────────────┼──────────────────────────┐
              ▼                          ▼                          ▼
      网页 viewer 实时漫游        ns-eval 量化指标            ns-render 环绕视频
      （演示主力）              （PSNR/SSIM/LPIPS）        （保底素材 + 对比页）
~~~

### 2.2 原理最小集（讲清这 4 点即可撑住答辩）

**① 隐式表示。** 场景不被存成网格或点云，而是被一个网络"记住"：

~~~text
F_Θ(x, y, z, θ, φ) → (r, g, b, σ)
输入：三维空间坐标 + 观察方向（5 维）
输出：该点的颜色 + 体积密度（4 维）
~~~

网络权重 Θ 就是场景本身。查询任意坐标都能得到颜色和密度，这就是"隐式场"。

**② 体渲染。** 一条从相机出发的射线 r(t) 上，把沿途的颜色按密度加权积分成像素：

~~~text
C(r) = ∫[tn→tf] T(t) · σ(r(t)) · c(r(t), d) dt
T(t) = exp( -∫[tn→t] σ(r(s)) ds )        （透射率：前面挡得越多，后面越看不见）
~~~

工程上离散成 N 个采样点求和，用分层采样（coarse）+ 重要性采样（fine，nerfacto 用 proposal network）把采样点集中到有几何的地方。

**③ 监督信号极其简单。** 只用"渲染出的像素"和"真实照片像素"的 L2 误差：

~~~text
L = Σ_pixels ‖ C_hat(r) − C_gt(r) ‖²
~~~

位姿由 COLMAP 提供，**不需要 3D 真值**。这就是"只要照片就能重建"的根本原因，也是演示时最反直觉、最值得强调的一点。

**④ 为什么能快。** 纯 MLP 查询极慢。Instant-NGP 的思路是把坐标查表化：多分辨率哈希网格存特征、小 MLP 解码，训练从数小时缩到数分钟。nerfacto 用的是这一路线的工程化组合；splatfacto 则换了一种表示——用一堆各向异性 3D 高斯 + 可微光栅化，思想仍是"可微渲染 + 梯度下降拟合照片"，但渲染快得多。

### 2.3 方案选型对比

| 方案 | 表示 | 训练耗时（单场景） | 渲染速度 | 本项目角色 |
|---|---|---|---|---|
| vanilla NeRF | 纯 MLP | 数小时 | 慢 | 不用（最多留一张原理图叙事） |
| Instant-NGP | 哈希网格 + 小 MLP | 数分钟 | 快 | 思路来源，不单独训 |
| **nerfacto** | 哈希网格 + proposal 采样 | 10~30 分钟 | 较快 | **主力模型**，重建质量与稳定性最好 |
| **splatfacto** | 3D 高斯 | 10~20 分钟 | 很快 | **对比模型**，观感亮、交互顺 |
| DeepSDF / Occupancy | SDF / 占据场 | 数小时（ShapeNet） | — | 不做（属方向 2，与本次演示无关） |

**决策理由：**

- 选 nerfstudio 而不是自研：训练 / 评估 / viewer / 导出 / 视频渲染全部内置，演示友好度最高，工程量集中在拍摄与包装。
- nerfacto 作主力：对真实场景（无界、曝光不均）鲁棒性最好，开箱即用。
- splatfacto 作对比：零额外成本（同一份 data 目录），却能把"神经隐式场有多种表示"这一层讲出来，技术深度免费获得。
- 不训 vanilla NeRF：太慢，答辩节奏撑不住，只在 PPT 里提一句即可。

---

## 3. 环境与依赖

### 3.0 本机实测配置（2026-11-27 扫描）

| 项目 | 实测值 | 对方案的影响 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop，8GB 显存，compute capability 12.0（Blackwell / sm_120） | 算力可用，显存偏紧 → 训练必须降采样 |
| 显卡驱动 | 621.24（CUDA UMD 13.5） | 可驱动 CUDA 12.8 / 13.x 运行时 |
| CUDA Toolkit | 13.4（nvcc 13.4.92 已装） | 与 Blackwell 兼容；但 tiny-cuda-nn 建议用 12.8 编译 |
| CPU | Intel Core Ultra 7 356H，16 逻辑核 | 编译与 COLMAP 特征匹配够用 |
| 内存 | 31.5 GB | 充足 |
| 系统 | Windows 11，Build 26340 | 原生 Windows 方案可行 |
| 磁盘 | C: 剩 334GB / D: 剩 231GB | 充足（单场景 outputs 约 2~10GB） |
| Python | Anaconda base 3.14.6；torch 2.14.1+cpu（无 CUDA） | 现有环境不可用 → 必须新建 Python 3.10 环境 |
| conda / pip | conda 26.5.3 / pip 26.2.1 | 可直接建环境 |
| 编译工具链 | **无 MSVC、无 cmake、无 ninja** | 必须补装：tiny-cuda-nn 与 gsplat 都依赖 |
| 位姿工具 | **无 COLMAP** | 需装 Windows 预编译版 |
| 其他 | ffmpeg 9.0.2、git 2.56、uv 0.11.28、7z、choco 均可用 | ffmpeg 可直接抽帧 |
| WSL | WSL 3.0.5.0 已安装，但**无任何发行版** | 本方案不采用（按需求优先原生 Windows） |
| 网络 | 系统 IE 代理 127.0.0.1:12041，WinHTTP 直连 | 装包前先确认 pip 能联网，必要时配代理或换国内镜像 |

### 3.1 硬件基线

| 项目 | 最低 | 推荐 | 说明 |
|---|---|---|---|
| GPU | NVIDIA，8GB 显存（RTX 3060 级） | 12GB+ | 必须支持 CUDA；AMD / Apple 芯片不可用 |
| 内存 | 16GB | 32GB | COLMAP 特征匹配吃内存 |
| 磁盘 | 40GB 空闲 | 100GB SSD | 原始图 + 多份 outputs 体积很大 |
| 系统 | Windows 11 原生（免 WSL） | Windows 11 + MSVC 2022 | RTX 50 系（sm_120）必须配新 CUDA，WSL 并非必需 |
| CUDA | 12.8 | 12.8 | Blackwell 需要 12.8+；与已装 13.4 可并存 |
| Python | 3.10 | 3.10 | 用 conda 隔离，不污染系统环境 |

> 演示当天用的笔记本最好就是训练机；否则必须提前把 viewer 与视频都准备好。

### 3.2 安装步骤（Windows 原生，免 WSL）

> 结论：本机（RTX 5060 / sm_120 / 8GB）**不必用 WSL**。原生 Windows 只缺一个 MSVC 编译工具链，补上即可编译 tiny-cuda-nn 与 gsplat。WSL 仅作为连续失败后的最后手段。

**第 1 步：编译工具链（必装）**

~~~powershell
choco install -y visualstudio2022buildtools visualstudio2022-workload-vctools cmake ninja
# 新开终端确认：
where cl
cmake --version
ninja --version
~~~

**第 2 步：CUDA Toolkit 12.8（与已装的 13.4 并存）**

~~~text
下载：https://developer.nvidia.com/cuda-12-8-0-download-archive
安装时只勾 CUDA Toolkit，取消"回退安装驱动"（本机 621.24 已足够新）
记下安装路径，后面作为 CUDA_HOME 使用
~~~

**第 3 步：COLMAP Windows 预编译版**

~~~text
从 COLMAP Releases 下载 windows-cuda 压缩包
解压到 D:\tools\COLMAP，把其中的 bin 目录加入系统 PATH
新开终端执行 colmap -h 确认
~~~

**第 4 步：conda 环境 + PyTorch（cu128）**

~~~powershell
conda create -n nerfstudio python=3.10 -y
conda activate nerfstudio
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability())"
# 期望：2.x.x+cu128 True (12, 0)
~~~

**第 5 步：编译环境变量（针对 sm_120 的关键一步）**

~~~powershell
setx CUDA_HOME "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
setx TORCH_CUDA_ARCHITECTURES "120"
setx DISTUTILS_USE_SDK "1"
setx MAX_JOBS "8"
# setx 只对新终端生效，设置后请新开终端继续
~~~

**第 6 步：安装 nerfstudio（首次会编译 tiny-cuda-nn，约 10~30 分钟）**

~~~powershell
pip install ninja
pip install nerfstudio
# 若 tiny-cuda-nn 单独失败，先单独编译：
pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
~~~

**第 7 步：注册命令 + 验收**

~~~powershell
ns-install-cli
ns-train --help
~~~

注意事项：

- 路径不要有空格和中文，数据放 D:\nerf-data 这类短路径（Windows 260 字符上限会在 COLMAP 阶段报错）。
- 每次新开终端都要 conda activate nerfstudio；setx 设置的环境变量则自动生效。
- 装包前先确认网络可用：本机系统代理为 127.0.0.1:12041，若 pip 拉包失败，用 pip install --proxy http://127.0.0.1:12041 或换国内镜像源。
- 8GB 显存偏紧：预处理加 --num-downscales 2，训练加 --pipeline.datamanager.camera-res-scale-factor 0.5；短边 540~720 是 8GB 卡的预期稳定区间（以实测为准）。
- splatfacto 依赖 gsplat（pip install gsplat，同样走 MSVC 编译，首次 import 时 JIT）。

### 3.3 环境自检清单（M0 验收）

| 检查项 | 命令 | 期望 |
|---|---|---|
| GPU 可见 | nvidia-smi | RTX 5060 Laptop / 8151MiB / 驱动 621.24 |
| MSVC 编译器 | where cl | 有输出（否则 tiny-cuda-nn 一定编译失败） |
| CUDA 编译器 | nvcc -V | 显示 release 12.8（PATH 中的 v12.8） |
| torch 能用 GPU | python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_device_capability())" | True (12, 0) |
| tiny-cuda-nn | python -c "import tinycudann as tcnn;print(tcnn.__version__)" | 打印版本号 |
| nerfstudio 命令 | ns-train --help | 打印子命令帮助 |
| COLMAP | colmap -h | 打印帮助 |
| ffmpeg | ffmpeg -version | 打印版本 |

八项全绿才能进入 M1。

---

## 4. 仓库结构

~~~text
nerf-scene-demo/
├── README.md              项目速览
├── docs/
│   ├── DEVELOPMENT.md     本文档
│   └── assets/            原理图、MLP 结构图、体渲染示意图（待补充）
├── raw/                   原始素材：手机照片 / 环绕视频（不进 Git）
├── data/                  ns-process-data 产物：images/ + transforms.json + colmap/
├── outputs/               ns-train 产物：checkpoints + config.yml（不进 Git）
├── eval/                  ns-eval 输出的指标 json
├── renders/               ns-render 输出的漫游 / 环绕视频
├── exports/               ns-export 输出的点云 / gaussian splat / mesh
└── scripts/               环境自检、批量训练、批量渲染脚本（待补充）
~~~

约定：

- 场景命名：scene_a / scene_b / scene_c（对应主场景 / 备选 1 / 备选 2）。
- 实验命名：outputs/<scene>/<method>/<timestamp>/config.yml，训练时用 --experiment-name 固定场景名，便于脚本定位。
- 建议 .gitignore：raw/、data/、outputs/、renders/、exports/。

---

## 5. 数据规范

拍摄质量决定成败的 80%。这一节是硬约束，不是建议。

### 5.1 场景选型

| 合格（优先） | 不合格（避开） |
|---|---|
| 书桌 + 杂物、文具、杯子 | 大面积白墙 / 纯色墙面 |
| 盆栽、绿植、干花 | 玻璃、镜面、水面等强反光/透明物 |
| 雕像、手办、模型 | 大面积重复纹理（瓷砖、格子布、书架密排书脊） |
| 实验室仪器一角、带标签的设备 | 有人走动的公共区域 |
| 纹理丰富、颜色有层次的角落 | 单一方向强光 / 频繁变光的窗边 |

**至少准备 2~3 个候选场景**，总有一个能通过 COLMAP。这是最便宜的风险对冲。

### 5.2 拍摄规范

| 项目 | 硬约束 |
|---|---|
| 张数 | 80~150 张（视频方案则 2~3 分钟、抽 120 帧） |
| 环绕 | 以物体为中心绕 2~3 圈，每圈 30~50 张；第二圈改变高度或俯仰角 |
| 重叠度 | 相邻两张画面重叠 ≥ 70%（宁可多拍，不要跳步） |
| 焦距 | 全程固定焦距，不推不变 |
| 曝光 | 锁定 AE/AF（手机用专业模式或长按锁定），避免画面忽明忽暗 |
| 快门 | ≥ 1/60s，手持慢移；糊片直接毁掉位姿估计 |
| 光圈 | 小光圈（大景深），保证前后都清晰 |
| 视差 | 要有平移，不要原地纯旋转（纯旋转无法三角化出深度） |
| 遮挡 | 拍摄时人和手不要进入画面，物体不要移动 |

经验：**宁慢勿糊，宁多勿少**。120 张清晰图优于 200 张模糊图。

### 5.3 视频抽帧方案（更省事，推荐先用这个跑通）

用手机录一段 2~3 分钟环绕视频，交给 ns-process-data 自动抽帧 + 估计位姿：

~~~bash
ns-process-data video --data raw/scene_a.mp4 --output-dir data/scene_a --num-frames-target 120
~~~

视频方案的好处：不容易漏拍、重叠度天然足够；坏处：抽帧可能带上糊帧。因此录制时移动要稳。

### 5.4 数据验收（进入训练前必查）

| 检查项 | 方法 | 通过标准 |
|---|---|---|
| 位姿注册率 | 看 ns-process-data 结束输出的 registered 图像数量 | registered / total ≥ 90%（目标 95%） |
| 位姿可视化 | ns-process-data 结尾会提示可查看 COLMAP 结果；或用 viewer 打开训练初期 | 相机轨迹形成闭合环绕，无跳变、无错位 |
| 图像质量 | 随机抽看 10 张 | 无运动模糊、无过曝、焦距一致 |
| 覆盖完整性 | 看轨迹是否包住物体 | 无明显缺口（缺口会在重建里变成"洞"） |

注册率过低时：换场景，或补拍一圈，或降低 --num-downscales。**不要硬训**，坏位姿训不出好结果。

---

## 6. 实施计划（4 周）

### 6.1 里程碑总览

| 里程碑 | 时间 | 目标 | 验收物 |
|---|---|---|---|
| M0 | W1 前半 | 环境可用 | 3.3 节六项自检全绿 |
| M1 | W1 后半 | 合成数据全管线跑通 | 网页里能自由旋转合成场景（质量不追求） |
| M2 | W2 | 真实场景重建 | 1 个真实场景可漫游 + 一条环绕视频 |
| M3 | W3 | 对比实验 + 质量打磨 | 指标对比表 + 精修后的主力场景 |
| M4 | W4 | 演示包装 | 10 分钟脚本 + 全量录屏 + 展示页（可选） |

### 6.2 W1：环境 + 合成数据跑通（最关键的一周）

| 任务 | 产出 |
|---|---|
| 装 MSVC + CUDA 12.8 + COLMAP + conda 环境 + nerfstudio（按 3.2） | 3.3 八项自检全绿 |
| 用官方数据集或 Blender 导出合成场景 | data/blender_scene |
| 跑通 ns-train + viewer | 网页可旋转的合成场景 |
| 记录整条命令链（写进 scripts/） | 可复制的命令序列 |

合成数据的作用是**验证管线，不是验证效果**。它绕开了拍摄与 COLMAP 两个最大不确定源，能在一周内确认"环境没问题"。

可用官方数据集快速起步（如 nerfstudio 提供的 blender / 其他公开数据），也可以自己用 Blender + nerfstudio 插件摆一个"桌子 + 几个彩色物体"的简单场景。

**M1 通过标准：** 浏览器里拖动鼠标能连续旋转 360°，画面不糊成一团。

### 6.3 W2：真实场景拍摄与重建

| 任务 | 产出 |
|---|---|
| 选景 + 拍摄 2~3 个候选场景 | raw/scene_a.mp4 等 |
| ns-process-data 处理 | data/scene_a |
| 数据验收（注册率 ≥ 90%） | 验收记录 |
| ns-train nerfacto 训练主场景 | outputs/scene_a/nerfacto/... |
| viewer 检查 + 调参（降分辨率/加训练步数） | 可接受的重建 |
| ns-render 渲染一条环绕视频 | renders/scene_a_orbit.mp4 |

**M2 通过标准：** 主场景在 viewer 中近景清晰、远景不炸、没有大片漂浮物；环绕视频可当保底素材。

### 6.4 W3：对比实验与质量打磨

| 任务 | 产出 |
|---|---|
| 同数据训 splatfacto | outputs/scene_a/splatfacto/... |
| ns-eval 两模型指标 | eval/scene_a_nerfacto.json、eval/scene_a_splatfacto.json |
| 记录训练耗时 / 显存 / 交互帧率 | 指标对比表（第 8 节） |
| 精修主力场景（补拍盲区、更高分辨率、更长训练） | 质量提升版 |
| 准备对比页素材（同视角截图、并排视频） | docs/assets 或 PPT 素材 |

对比实验是本项目"技术深度"的全部来源，且**零额外代码**，务必做。

### 6.5 W4：演示包装

| 任务 | 产出 |
|---|---|
| 10 分钟演讲稿 + 时间轴彩排 | 演讲稿 |
| 全量录屏（viewer 交互、训练过程、对比页） | renders/demo_recording.mp4 |
| 展示页（可选：Three.js / model-viewer 嵌导出的 splat） | 单页 HTML |
| 保底检查（离线可用、checkpoint 就位、电量/转接头） | 检查清单 |

---

## 7. 命令手册

所有命令默认已 conda activate nerfstudio，工作目录为仓库根目录。

### 7.1 数据预处理

~~~bash
# 图像输入
ns-process-data images --data raw/scene_a --output-dir data/scene_a

# 视频输入（推荐先跑这个）
ns-process-data video --data raw/scene_a.mp4 --output-dir data/scene_a --num-frames-target 120
~~~

常用可选参数：--num-downscales（降采样层数，显存紧张时加大）、--matching-method（特征匹配器）、--skip-colmap（已有位姿时跳过）。

### 7.2 训练

~~~bash
# 主力：nerfacto
ns-train nerfacto --data data/scene_a --experiment-name scene_a

# 对比：3D Gaussian Splatting
ns-train splatfacto --data data/scene_a --experiment-name scene_a_3dgs
~~~

训练开始后终端会打印 viewer 地址（默认 http://localhost:7007），训练过程中即可实时观察画面从模糊变清晰。

显存不足的处理顺序：先降分辨率（--pipeline.datamanager.camera-res-scale-factor 或预处理时多降采样），再减采样数，**最后**才考虑换机器。不要为了显存去改模型结构。

### 7.3 查看 / 加载已有模型

~~~bash
# 训练结束后重新打开 viewer
ns-viewer --load-config outputs/scene_a/nerfacto/<timestamp>/config.yml
~~~

演示保底：现场不重新训练，直接 load-config 加载已训好的 checkpoint。

### 7.4 量化评估

~~~bash
ns-eval --load-config outputs/scene_a/nerfacto/<timestamp>/config.yml --output-path eval/scene_a_nerfacto.json
ns-eval --load-config outputs/scene_a_3dgs/splatfacto/<timestamp>/config.yml --output-path eval/scene_a_splatfacto.json
~~~

输出含 PSNR / SSIM / LPIPS（数值以实测为准）。把 json 里的数值抄进第 8 节的表。

### 7.5 渲染漫游视频

~~~bash
# 用训练相机插值出一条平滑轨迹
ns-render --load-config outputs/scene_a/nerfacto/<timestamp>/config.yml --traj interpolate --output-path renders/scene_a_interpolate.mp4

# 用 viewer 里手动摆的相机路径（更帅，推荐）
# viewer → Render 面板 → 打关键帧 → 导出 camera path json
ns-render --load-config outputs/scene_a/nerfacto/<timestamp>/config.yml --traj filename --camera-path-filename renders/camera_path.json --output-path renders/scene_a_orbit.mp4
~~~

--traj 还支持 spiral（螺旋上升）、inside（内部视角）等，现场可以用 spiral 做"环绕上升"镜头。

### 7.6 导出

~~~bash
# 点云（可用于对比页 / 后续 Three.js）
ns-export pointcloud --load-config outputs/scene_a/nerfacto/<timestamp>/config.yml --output-dir exports/scene_a --num-points 1000000

# 3D 高斯（可嵌 model-viewer / Three.js）
ns-export gaussian-splat --load-config outputs/scene_a_3dgs/splatfacto/<timestamp>/config.yml --output-dir exports/scene_a_3dgs
~~~

### 7.7 每次训练要记录的东西

| 字段 | 来源 |
|---|---|
| 命令原文 | 终端历史，抄进 docs 或 scripts |
| 训练耗时 | 终端起止时间 |
| 峰值显存 | nvidia-smi 观察 / 训练日志 |
| 指标 | ns-eval 的 json |
| 数据规模 | 注册图像数 |
| 主观评价 | 一句话（近景清晰度 / 远景 / 漂浮物） |

---

## 8. 对比实验设计

### 8.1 实验矩阵

| 编号 | 场景 | 方法 | 目的 |
|---|---|---|---|
| E1 | scene_a（主） | nerfacto | 主力演示结果 |
| E2 | scene_a（主） | splatfacto | 表示方式对比 |
| E3 | scene_b（备选） | nerfacto | 稳健性展示（可选） |
| E4 | blender 合成 | nerfacto | 管线验证记录（不用于对比指标） |

### 8.2 对比指标表（模板，数值待实测填入）

| 指标 | nerfacto | splatfacto | 采集方式 |
|---|---|---|---|
| 训练耗时 | 待测 | 待测 | 终端计时 |
| 峰值显存 | 待测 | 待测 | nvidia-smi |
| PSNR ↑ | 待测 | 待测 | ns-eval |
| SSIM ↑ | 待测 | 待测 | ns-eval |
| LPIPS ↓ | 待测 | 待测 | ns-eval |
| viewer 交互帧率 | 待测 | 待测 | 现场目测/浏览器帧率 |
| 导出体积 | 待测 | 待测 | exports 目录大小 |
| 主观观感 | 待测 | 待测 | 一句话点评 |

### 8.3 叙事要点

- 同一组照片、同一套位姿，只换"场景的表示方式"，结果差异说明**表示形式**（连续场 vs 显式高斯基元）对质量/速度的权衡。
- PSNR 高不一定"看起来好"：splatfacto 常在细节与锐度上更讨喜，nerfacto 在无纹理区域更稳。现场让观众自己看，比念数字有效。
- 不要宣称哪一个是"更好的方法"，只讲 trade-off——这是演示，不是评测论文。

---

## 9. 演示设计

### 9.1 10 分钟脚本

| 时间 | 内容 | 操作 | 话术要点 |
|---|---|---|---|
| 0:00–1:00 | 开场：给素材 | 展示照片墙 / 手机相册 | "全部输入只有这些照片，没有 3D 模型，没有扫描仪" |
| 1:00–3:00 | 原理最小集 | 体渲染示意图 + MLP 结构图 | "网络学会的是：任意坐标 + 任意方向 → 颜色和密度" |
| 3:00–5:00 | 现场训练（最帅的镜头） | 提前开训，切到 viewer 看从模糊到清晰 | "现在它正在学这个场景，看画面一点点变实" |
| 5:00–7:30 | 自由漫游 | viewer 里拖拽旋转、缩放、切视角 | 让观众指哪看哪，互动感最强 |
| 7:30–9:00 | 对比页 | 并排 nerfacto / splatfacto，指标表 | "同一组照片，两种表示，速度与质量的权衡" |
| 9:00–10:00 | 收尾 | 输入照片 vs 重建视角对照 | "没有 3D 建模，只有一个神经网络和 100 张照片" |

### 9.2 现场操作顺序（预置好，减少临场操作）

1. 提前 10 分钟启动：viewer 服务、浏览器标签页（漫游 / 对比 / 视频）全部就位。
2. 训练进程提前 2~3 分钟启动（不是从零开始），保证讲完原理时画面已经有轮廓。
3. 所有视频预先加载到本地播放器，不依赖网络。
4. 演示机断网可用（viewer 是本地的，但要确认没有外部依赖的页面）。

### 9.3 保底素材清单（缺一不可）

| 素材 | 用途 |
|---|---|
| scene_a 环绕视频（mp4） | viewer 崩了直接放视频 |
| scene_a 训练过程录屏 | 现场训练失败时替代"从模糊到清晰" |
| 对比并排视频 / 截图 | 对比页兜底 |
| 指标表截图 | 网络/字体异常时兜底 |
| 全套 PPT（含原理图） | 一切电子设备异常时口述也能讲完 |

---

## 10. 风险与对策

| 风险 | 概率 | 影响 | 对策 |
|---|---|---|---|
| COLMAP 位姿估计失败（弱纹理/反光） | 高 | 高 | 备 2~3 个场景；换纹理丰富场景；改用视频抽帧；补拍 |
| 原生 Windows 编译 tiny-cuda-nn 失败 | 中 | 高 | 先核对 CUDA_HOME=v12.8 与 TORCH_CUDA_ARCHITECTURES=120；再单独编译 tcnn；两次失败转云 GPU（Colab/租卡）训练，本地只做 viewer；WSL 为最后手段 |
| 显存不足 OOM | 中 | 中 | 降分辨率 → 减采样 → 换机器，按此顺序 |
| 训练太慢，演示节奏撑不住 | 中 | 中 | 提前训好，现场只 load-checkpoint；现场训练仅作氛围镜头 |
| 重建质量差（糊/漂浮物） | 中 | 中 | 补拍盲区；加训练步数；提高输入分辨率；换场景 |
| 演示当天设备故障 | 低 | 高 | 全量录屏 + 视频 + PPT 三重保底 |
| gsplat（splatfacto 依赖）编译失败 | 中 | 中 | 主线只跑 nerfacto，3DGS 对比降级为引用公开结果，不阻塞演示 |
| 现场网络不可用 | 中 | 低 | viewer 与视频全部本地化，不依赖外网 |

---

## 11. 验收标准（Definition of Done）

课程演示交付前逐项打勾：

- [ ] M0：3.3 节六项环境自检全部通过
- [ ] M1：合成场景在浏览器中可连续 360° 旋转
- [ ] M2：至少 1 个真实场景可漫游，环绕视频已渲染
- [ ] M3：nerfacto 与 splatfacto 指标表填满（无"待测"）
- [ ] M4：10 分钟脚本彩排一次通过（不超时、不卡顿）
- [ ] 保底素材四件套齐全（视频 / 录屏 / 对比图 / PPT）
- [ ] 断网状态下完整走一遍演示流程成功
- [ ] 仓库 README 与实际目录一致，命令可直接复制执行

---

## 12. 可选加分项（仅在主线完成后考虑）

| 加分项 | 成本 | 价值 | 风险 |
|---|---|---|---|
| 稀疏视角（10~20 张 + 深度正则） | 中 | 讲"数据效率" | 需调参，易翻车 |
| 语义分割 + 物体擦除 | 高 | 讲"场景编辑" | 工程量大，不建议 |
| 导出 splat 用 Three.js 自建展示页 | 低~中 | 展示页更可控、更帅 | 半天到一天，可做 |
| 与 DeepSDF 形状重建做小模块对比 | 高 | 学术完整度 | 与主线关联弱，不建议 |

原则：主线未验收前，不碰任何加分项。

---

## 13. 术语表

| 术语 | 含义 |
|---|---|
| 神经隐式场（Neural Implicit Field） | 用神经网络隐式表示连续三维场（密度/颜色/SDF），而非离散网格或点云 |
| NeRF | Neural Radiance Fields，把场景表示为"坐标 → 颜色 + 密度"，用体渲染监督 |
| 体渲染（Volume Rendering） | 沿射线积分颜色与密度得到像素值 |
| 哈希网格编码 | Instant-NGP 提出的多分辨率可训练特征网格，把连续坐标映射为特征向量 |
| 位姿（Pose） | 相机的内外参（位置、朝向、焦距），由 COLMAP 从图像匹配中估计 |
| COLMAP | 开源 SfM/MVS 工具，本项目用于从照片估计相机位姿 |
| 3DGS | 3D Gaussian Splatting，用一堆 3D 高斯基元表示场景，光栅化渲染 |
| PSNR / SSIM / LPIPS | 图像重建质量的三种常用指标（前两者越高越好，LPIPS 越低越好） |
| nerfstudio | 集成 NeRF / Instant-NGP / 3DGS 的训练、评估、可视化框架 |

---

## 14. 参考

- nerfstudio 官方文档：https://docs.nerf.studio/
- NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis：https://arxiv.org/abs/2003.08934
- Instant Neural Graphics Primitives (Instant-NGP)：https://arxiv.org/abs/2201.05989
- 3D Gaussian Splatting for Real-Time Radiance Field Rendering：https://arxiv.org/abs/2308.04079
- Nerfstudio: A Modular Framework for Neural Radiance Field Development：https://arxiv.org/abs/2302.04264
