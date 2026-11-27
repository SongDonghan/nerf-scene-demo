# nerf-scene-demo

> 从照片到可漫游的 3D 场景 —— 基于神经隐式场的真实场景重建（课程演示项目）

一句话：**手机拍 100 张照片，训练一个神经网络"记住"整个场景，然后在浏览器里任意视角漫游。**

- 技术主线：神经隐式场（NeRF 家族）→ nerfstudio 训练 → 网页实时 viewer
- 对照实验：同一组照片，nerfacto（MLP + 体渲染）vs splatfacto（3D Gaussian Splatting）
- 项目定位：课程演示。目标是**管线跑通 + 现场够帅**，不追求算法创新

## 当前状态

| 项 | 状态 |
|---|---|
| 方案与开发文档 | 已完成（见下方文档） |
| 代码 / 环境 / 数据 / 训练 | 待执行（尚未创建任何脚本与数据） |

## 目录

| 路径 | 内容 |
|---|---|
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | 开发文档：目标、原理、环境、数据规范、4 周计划、命令手册、演示脚本、风险 |

## 里程碑一览

| 里程碑 | 目标 | 验收物 |
|---|---|---|
| M0 | 环境可用 | 原生 Windows 下 nvidia-smi / torch.cuda.is_available() / tinycudann / ns-train 全部通过（见开发文档 3.3） |
| M1 | 合成数据全管线跑通 | 网页里能自由旋转合成场景 |
| M2 | 真实场景重建 | 1 个真实场景可漫游 + 环绕视频 |
| M3 | 对比实验与打磨 | nerfacto vs splatfacto 指标表 + 精修场景 |
| M4 | 演示包装 | 10 分钟脚本 + 全量录屏备份 |

详细任务分解、命令与验收标准见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)。

## 快速开始（环境就绪后）

~~~bash
conda activate nerfstudio
ns-process-data video --data raw/scene_a.mp4 --output-dir data/scene_a --num-frames-target 120
ns-train nerfacto --data data/scene_a --experiment-name scene_a
# 终端会打印 viewer 链接，浏览器打开 http://localhost:7007
~~~

## 许可协议

本项目基于 [MIT License](LICENSE) 开源。
