# 归属与依赖清单：哪些是自己写的，哪些是开源的

> 用途：答辩/评审被问「这是你做的还是现成项目」时，指这里。
> 口径：只统计仓库内代码，第三方二进制在 `tools/`，不算自研行数。
> 最后核对：2026-12-07。

## 0. 一句话结论

**地基全是开源，中间层（编排、评测、工作台）与顶层专项算法是自己写的；最值钱的原创是评测体系与几处几何修补，不是「重造了一个 3DGS」。**
仓库内自研代码约 **2.76 万行**：`scripts/*.py` 82 个文件约 17.4k 行，`scripts/gui/`（HTML/JS/CSS）约 10.2k 行。
`tools/` 下是第三方二进制（brush / colmap / cuda-12.8 / triposr / VS2022），不入库、不计行数。

## 1. 完全自研

| 模块 | 代表文件 | 做了什么 |
|---|---|---|
| 流水线编排 | `scripts/person-build.py`、`scripts/cap-run.py` | 人物 7 步、采集页 8 步 / 6 步的状态机、子进程调度、断点续跑、产物判定 |
| 工作台后端 | `scripts/ns-gui.py` | 全部路由、任务队列、上传、评测聚合、静态服务 |
| 前端 | `scripts/gui/` 下 HTML/JS/CSS | 首页、人物、采集、场景、评测页；**`splat-view.js` 是自写 WebGL2 高斯渲染器**（32 字节/点、协方差投影、深度分桶排序），不是拷贝 Brush 前端 |
| 人物拟合 | `anny-fit.py`、`anny-dump-rig.py`、`person-posefit.py`、`person-iou.py`、`person-head-morph.py`、`person-shell.py` | 体型参数拟合、骨架/权重导出、**剪影逐帧精修**（125 候选代理 IoU + 前 6 全分辨率复核）、IoU 评测、头形形变、壳层 |
| 脸与头 | `person-face-tex.py`、`person-face-multiview.py`、`person-face-landmarks.py`、`anny-build-rig.py`、`mixamo-retarget.py`、`head-build.py`、`head-fit.py`、`head-frames.py` | 头部 UV 重排、多视角烘焙、Blender 双材质与扫描头挂骨、Mixamo→Anny 重定向、掩膜/球裁/Poisson/Taubin/删扇形/内衬/五点 ICP |
| 训练与查看链路 | `ns-run.py`、`nsplat.py`、`colmap-to-ns.py`、`ns-preview.py`、`brush-run.py`、`brush-eval.py` | 统一入口、COLMAP→nerfstudio 转换、高斯预览导出、Brush 训练与评测 |
| 评测体系 | `research-evalgrid.py`、`research-geometry-eval.py`、`research-pointcloud-eval.py`、`research-spectral.py`、`research-cross-eval.py`、`ns-eval-quick.py` | 合成场景 GT 深度/法线/反照率、深度 abs_rel、点云精度/完整度、频域对照、跨模型对照 |
| 合成数据 | `make-synthetic-scene.py`、`ff-views.py`、`views-subset.py` | 生成带真值的场景、前馈单图输入、少图子集 |
| 环境与兼容 | `assemble-cuda128.py`、`graft-*.py`、`download-*.py`、`runner_compat.py`、`check-env8.py`、`bench-*.py` | Windows + 8 GB 显存下的 CUDA/tcnn 拼装、兼容层、自检与基准 |

## 2. 开源组件（直接使用，未修改源码）

| 组件 | 用途 | 许可以及我们的用法 |
|---|---|---|
| **Anny 0.6.2** | 参数化人体、104 骨、蒙皮权重 | Apache-2.0；只加载模型做拟合，不改其代码 |
| **nerfstudio**（splatfacto / mininerf / ns-process-data） | 3DGS 与 NeRF 训练、COLMAP 封装 | Apache-2.0；按 CLI/配置调用，未改模型代码 |
| **Brush** | 第二条 3DGS 训练器（Rust） | 二进制在 `tools/brush`，按 CLI 调用 |
| **COLMAP** | SfM 位姿与稀疏点 | BSD；`tools/colmap` + 自写 `tools/colmap-shim/colmap.cmd` 壳 |
| **TripoSR** | 单图前馈出 3D | MIT 代码；权重另有条款，仅研究展示 |
| **Blender (bpy)** | GLB 导出、切头、挂骨 | GPL；仅作离线工具，不随仓库分发 |
| **Mixamo** | 三段动作（舞蹈 / 走路 / 待机） | Adobe 免费素材；**动作本身不可当资产再分发**，只随演示 GLB 使用 |
| **MediaPipe Pose / FaceMesh** | 2D 关键点、人脸比例度量 | Apache-2.0 |
| **rembg + u2net_human_seg** | 人像抠图 | 代码 MIT；u2net 权重单独下载（`.tools/u2net`） |
| **YuNet (OpenCV)** | 头部帧的人脸框与椭圆 mask | Apache-2.0 |
| **three.js** | 人物动作页渲染 | MIT；vendor 在 `scripts/gui/vendor/three` |
| **trimesh / open3d / xatlas / gsplat / numpy / scipy** | 网格、平滑、UV、光栅化、数值 | 各自 MIT/BSD/Apache |
| **ffmpeg** | 抽帧、转码 | LGPL/GPL，按构建而定 |
| **Depth Pro 2**（2026-12-07 调研，未接线） | 单目米制深度先验 | Apple Research License，**仅非商业科研**；见 ROADMAP §2.6 |

## 3. 数据来源

- **公开数据集**（已转 nerfstudio 格式，数据不入库）：Blender 8 个、Mip-NeRF 360 8 个、nerfstudio 3 个、Tanks and Temples 1 个，共 20 个场景。
- **自己采集**：`person2`（120 帧人物环绕）、`head1`（117 帧手机绕头视频）、采集页上传的素材（`data/capture/`）。
- **合成数据**：评测场景的深度/法线/反照率真值由本项目脚本渲染生成，因此才有像素级 GT。

## 4. 贡献边界（照实说）

**能写成自己贡献的**

1. 剪影逐帧精修：IoU 0.7810 → 0.8110，含两类负结果（各向异性整体缩放、逐帧肢体刚体旋转）；
2. 多视角人脸烘焙，以及把发际线亮带定位到「贴图条渐变 + glTF 导出 v 翻转」；
3. Anny 内衬补后脑（替代 Poisson 平面扇形）；
4. 合成场景几何评测协议（深度 / 法线 / 点云三套指标 + 真值）；
5. 采集→重建→评测→工作台的工程闭环（一条命令出全套）。

**属于「应用既有方法」的**

Anny 参数拟合、ICP 对齐、Poisson 重建、Taubin 平滑、Mixamo 重定向、splatfacto 训练——都是已有方法的应用与调参，不是我们发明的算法。

**天花板在开源侧的**

脸与头的质量上限受限于「手机扫描 + Poisson」这条开源链路（薄壳、糊块），不是拟合算法的问题；这也是为什么 Depth Pro 2 只对「头」有窄口子、对「脸」没意义。

## 5. 许可注意事项

1. **Mixamo 动作**：免费可用，但不能把动画文件当独立素材分发；演示 GLB 内嵌动作可用，单独发动作文件不行。
2. **Depth Pro 2 权重**：仅非商业科研；本项目纯科研可接受，产品化前必须换掉。
3. **TripoSR 权重**：研究用途；README 已注明。
4. **公开数据集**：各自遵循原数据集许可，仓库不转存原始图片。
5. 本项目自身代码：MIT。

## 6. 怎么核

- `git log --oneline` 看自研提交历史（原 NEXT.md / TASKS-3D.md 已合并进 ROADMAP）。
- `ls tools/` 看第三方二进制；`scripts/gui/vendor/` 只有 three.js。
- 第三方调用点：搜 `subprocess` / `bpy` / `import nerfstudio` / `COLMAP` 即可定位所有边界。
