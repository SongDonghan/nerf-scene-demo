# nerf-scene-demo

> 从照片到可漫游的 3D 场景 —— 基于神经隐式场的真实场景重建（课程演示项目）

一句话：**手机拍约 100 张照片，训练一个神经网络「记住」整个场景，然后在浏览器里任意视角漫游。**

- 技术主线：神经隐式场（NeRF 家族）→ 位姿估计（COLMAP）→ 训练 → 实时 viewer
- 对照实验：同一组照片，nerfacto（MLP + 体渲染）vs splatfacto（3D Gaussian Splatting）
- 项目定位：课程演示。目标是**管线跑通 + 现场够帅**，不追求算法创新
- 环境：**原生 Windows 11，免 WSL**，RTX 5060 Laptop（8GB，sm_120）

## 当前状态

| 环节 | 状态 |
|---|---|
| 方案与开发文档 | 已完成，见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)（含原理、环境、数据规范、4 周计划、命令手册、演示脚本、风险表） |
| 环境自检（八项） | **8/8 通过**：GPU / MSVC cl / nvcc 12.8 / torch CUDA / tinycudann / ns-train / COLMAP / ffmpeg |
| nerfstudio 原生链 | **可训练**：nerfacc CUDA 扩展已编译并 GPU 验证、gsplat 可 import、tiny-cuda-nn 自建 wheel 且 GPU 前向反向通过、`ns-train --help` 正常 |
| 自研 mininerf | **已跑通**：纯 PyTorch NeRF，零编译零下载，能训练并渲染环绕视频 |
| 照片 → 位姿 | **已跑通**：`ns-process-data` + COLMAP 4.2.1（参数垫片见下） |
| 合成数据 | **已完成**：解析法渲染的条纹球 + 棋盘地板 + 斑点纹理，可直接当训练数据 |
| Brush（3DGS） | **已就绪**：官方 Windows 预编译包，读 nerfstudio / COLMAP 格式 |

> 已知限制：tiny-cuda-nn 以 `--no-networks` 构建，**哈希编码可用、CUTLASS 融合 MLP 不可用**。nerfacto 默认是 tcnn 编码 + torch MLP，不受影响；只有 `--pipeline.model.implementation=cutlass_fp16` 这条不可用。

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

### 2) 真机照片：照片 → 位姿 → transforms.json

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts\process-photos.ps1 -Images D:\nerf-data\my_scene -Out data\scene
powershell -ExecutionPolicy Bypass -File scripts\run-demo.ps1 -Data data\scene -Out outputs\scene -Render
~~~

### 3) nerfstudio 原生训练（nerfacto / splatfacto）

~~~powershell
# COLMAP 4.2.1 的参数名与 nerfstudio 预期不一致，必须先挂垫片
$env:PATH = "D:\Document\Github\nerf-scene-demo\tools\colmap-shim;$env:PATH"
$env:PYTHONUTF8 = "1"

.venv\Scripts\ns-train.exe nerfacto --data data\synthetic_tex_ns --max-num-iterations 20000
.venv\Scripts\ns-train.exe splatfacto --data data\synthetic_tex_ns --max-num-iterations 7000
.venv\Scripts\ns-viewer.exe --load-config outputs\...\config.yml
~~~

### 4) 3DGS 对照（零编译）

~~~powershell
tools\brush\brush_app.exe data\scene --with-viewer --total-steps 30000
~~~

产物：`outputs\<name>\checkpoint.pt`、`train_log.jsonl`（PSNR 曲线）、`preview.png`、`renders\demo_orbit.mp4`。

## 目录

| 路径 | 内容 |
|---|---|
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | 开发文档：目标、原理、本机实测配置、Windows 安装实录、数据规范、4 周计划、命令手册、演示脚本、风险表 |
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
| 一键训练 + 环绕视频 | `scripts/run-demo.ps1` |
| 训练速度基准 | `scripts/bench-speed.py` |
| 编译 nerfacc / gsplat / tcnn | `scripts/build-nerfacc-manual.bat`、`build-gsplat.bat`、`build-tcnn.bat` |
| 组装 CUDA 12.8 + 补头文件 | `scripts/assemble-cuda128.py`、`download-cuda-redist.py`、`graft-*.py`、`get-nvrtc.py` |

## 里程碑

| 里程碑 | 目标 | 验收物 |
|---|---|---|
| M0 | 环境可用 | 八项自检全绿（`scripts/check-env8.py`）**已达成** |
| M1 | 合成数据全管线跑通 | viewer 里能自由旋转合成场景 |
| M2 | 真实场景重建 | 1 个真实场景可漫游 + 环绕视频 |
| M3 | 对比实验 | nerfacto vs splatfacto 指标表 |
| M4 | 演示包装 | 10 分钟脚本 + 全量录屏备份 |

## Windows 上的坑（都已在文档里写清）

1. **ninja 跑 nvcc 会静默挂死** → 用 `.venv/Lib/site-packages/_nerf_jit_patch.py` 改为「`ninja -t commands` 取命令 + 并行执行 + 串行链接」。
2. **MSVC 报 C2872「std: 不明确的符号」** → nvcc 必须加 `-Xcompiler /permissive-`。
3. **控制台编码导致 cl 输出解码失败** → `sitecustomize.py` 给 `oem` codec 加 UTF-8 兜底；bat 里 `chcp 936` + `VSLANG=1033`。
4. **COLMAP 4.x 参数改名** → `tools/colmap-shim/colmap.cmd` 把 `--SiftExtraction.*` 映射到 `--FeatureExtraction.*`。
5. **Windows 控制台 GBK** → 训练前设 `PYTHONUTF8=1`，否则 emoji 日志会 `UnicodeEncodeError`。
6. **pip 的 Windows 轮子不带 .lib** → 只抽 CUDA 头文件，链接只需要 `cudart.lib` / `nvrtc.lib`。

## 许可协议

本项目基于 [MIT License](LICENSE) 开源。
