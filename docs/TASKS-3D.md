# 路线：照片 → 会跳舞的人（Anny + MPFB2 + 动作重定向）

> 定稿 2026-12-04，同日增补 S6（合成）。上游评测结论见 [NEXT.md](NEXT.md)。本文是**唯一执行路线**，旧任务表里被取代的项见 §8。
> 目标分两段：① 给有限张照片，产出一个**像本人、能播动作、能导出 GLB** 的人体模型（S0–S5）；② 把这个人**放进任意 3DGS 场景**里站定、跳舞、实时播（S6）。
>
> **进度（2026-12-05）**：S0–S4 已跑通——Anny 0.6.2 + warp 1.19 装好，Mixamo 三条动作重定向成 GLB，体型由 `person2` 的 120 帧照片解出（`fit-person2.json`，相对 RMS 5.2%），人物工作台的 `/char` 可切「标准 / 本人」两版。轮廓 IoU 已测（120 帧均值 **0.6795**、最好 0.80），围度搜索也跑过（最优落在 weight 边界，说明在解「羽绒服厚度」而不是本人围度）。**M2「像本人」仍未达成**（判据 0.85）：脸还是通用头模，IoU 缺口来自裸模 vs 衣服、头发、以及单一站姿。当前待办见 §9。

## 0. 一句话

用 **Anny**（MakeHuman 那 1,136 个 blendshape 的可微版，Apache-2.0，自带 104 骨）当演员；**MPFB2 手捏**给冷启动、**照片梯度拟合**定体型；**Mixamo/AMASS 动作**驱动；**Blender 导出 GLB**。
进场景走**浏览器共享深度 + 尺度对齐 + 接触阴影**；不碰 3DGS 抽壳、不碰 Anny-Fit、不做布料模拟、不做实时光追。

## 1. 选型与排除

| 组件 | 选它 | 为什么 | 排除了谁 |
|---|---|---|---|
| 人体模型 | **Anny 0.6.2** | 与 MakeHuman 同源（同拓扑、同 blendshape、CC0 资产），但**可微**，能反传梯度；Apache-2.0 可商用；自带 104 骨 rig 与蒙皮权重 | SMPL-X（许可证 + 无现成 rig 管线） |
| 体型获取 | **MPFB2 手捏 + 梯度拟合** | 手捏给审美初值（10 分钟），拟合给量化精修（照片轮廓 + 关键点） | 纯手捏（不可复现）、纯拟合（易陷局部解） |
| 动作来源 | **Mixamo（先行）→ AMASS（精修）** | Mixamo 免费无需申请，先把链路跑通；AMASS 是 SMPL-H，Anny 已支持 | 自己编动作（无质量保证） |
| 蒙皮 | **Anny 自带权重** | 不需要 Blender 自动权重，跳过一整类失败 | Blender 自动权重（对胖壳不稳） |
| 导出 | **Blender → GLB**（`topology="soma"` 或 `"smplx"`） | 骨骼 + 动画 + 顶点色一包带走 | STL（无骨架无动画） |
| 已排除 | 3DGS 抽壳 + splat LBS | 复盘文档实测：手臂 1,394→47,294 高斯仍断层，腋下从未观测 | — |
| 已排除 | Poisson 提网格 | 四版全碎（3,515 块 / boundary 2,491） | — |
| 已排除 | Anny-Fit | Windows 依赖地狱：conda + mmcv 编译 + detectron2 + 三个注册下载（CameraHMR / ViTPose / SMPL） | — |

## 2. 数据流

```
照片(6–120 张)
   ├─ 前景 mask（复用 scripts/ff-init.py 的 bg_cutout，或装 rembg）
   ├─ 相机位姿（已有 COLMAP，person2 120 帧）
   ↓
[1] MPFB2 手捏 → 初值参数（性别/年龄/身高/体重/体型 + 外套资产）
[2] Anny 梯度拟合 → 精修参数（轮廓 IoU + 2D 关键点，复用 COLMAP 位姿投影）
   ↓
Anny 网格 + 104 骨骨架 + 蒙皮权重
   ↓
[3] 动作：Mixamo FBX/BVH → Blender 重定向；或 AMASS(SMPL-H) → anny.utils.pose.transfer_pose_parameters
   ↓
[4] Blender 导出 GLB → three.js / Blender 播放验收
   ↓
[5] 合成：GLB + 3DGS 场景 → 尺度对齐 / 落地面 / 接触阴影 → 浏览器实时播（S6）
```

## 3. 分阶段任务

### S0 装环境（1–2 h）

```bash
cd /d/Document/Github/nerf-scene-demo
uv pip install --python .venv/Scripts/python.exe anny        # 装进现有 venv，复用 torch 2.11+cu128
export ANNY_CACHE_DIR=/d/Document/Github/nerf-scene-demo/.tmp/anny-cache
```

- 依赖已核：`torch / roma / numpy / pyyaml / pillow / requests / safetensors / trimesh / warp-lang`，需要 Python ≥3.10（本机 3.10.20 ✅）
- **唯一未知数：`warp-lang`（NVIDIA Warp）**。装不上就新建 `.venv-anny` 隔离，回滚只删包与缓存
- MPFB2 另装进 Blender（先进 Blender 4.x，确认版本再装扩展）

**验收**：`import anny` 成功。

### S1 冒烟（0.5 h）

三个断言，任一不过就停：

1. `anny.Anny()` 能实例化（首次解析 MakeHuman 资产，几分钟，之后走缓存）
2. `model.bone_count == 104`，`model.bone_labels` 含骨盆/脊柱/四肢
3. 导出 PLY → trimesh/Blender 能开，顶点数在几万级

### S2 动作链路（0.5–1 天，**生死点，必须早于个性化**）

1. Mixamo 下载一段舞蹈 FBX → Blender 导入
2. 用 anny 的 104 骨命名做骨骼映射，重定向 → 导出 GLB
3. three.js 播一遍

**退路**：Mixamo 不通 → AMASS `.npz`（SMPL-H 52 关节）→ `transfer_pose_parameters`。
**止损**：两天做不出至少一段能播的舞，整条路线否掉，回头讨论视频动捕（GVHMR/WHAM）。

### S3 体型像本人（1.5–3 天）

1. **MPFB2 手捏（10–30 min）**：在 Blender 里拖滑块捏出接近的体型，套一件接近的外套，导出参数/网格当初值
2. **Anny 梯度拟合（1–2 天）**：优化 phenotype / local-changes 参数，目标函数 = 多视角轮廓 IoU + 2D 关键点重投影误差（位姿直接复用 COLMAP）
3. **取优**：同源 blendshape，参数可互转，手捏的审美 + 拟合的量化取更好的一组，参数存 json

**退路**：拟合不收敛 → 只用手捏结果交付（成功率从 65% 提到 ~85% 的意义就在这里）。

### S4 导出与验收（0.5 天）

`topology="soma"`（或 `"smplx"`）→ Blender 导 GLB。

**验收三条**：动作播放无自交；脚不穿地；three.js/Blender 里能播。

### S5 可选升级（按需，不阻塞交付）

| 项 | 价值 | 代价 |
|---|---|---|
| 衣服/头发/鞋子资产（MPFB2） | 跳舞时不是裸体 | 半天，无模拟 |
| 真实舞蹈视频动捕（GVHMR/WHAM） | 「跳我跳的那支舞」 | 1–2 天，8 GB 边缘 |
| 脸部/手部细化（Anny 的 face/hands 子模型 + `facial_actions`） | 认出是谁 | 1–2 天 |
| 扫描纹理投射到人体 | 衣服颜色/图案 | 1 天 |

### S6 合成：让人进到场景里（1–2 周，P1–P4）

**前置**：S4 产出的 GLB；一个**没有人**的 3DGS 场景（`data/ns/synthetic_tex`、`data/ns/360_flowers`；`person2`、`tanks_train` 里本来有人，不能用）。

| 期 | 做什么 | 验收 | 估时 |
|---|---|---|---|
| **P1 静态合成** | 用 COLMAP 相机高度（1.5–1.7 m）反推场景尺度；点云拟合地平面定落地点；加接触阴影（blob 或 SSAO） | 无穿帮、脚不悬空、人影比例对 | 2 天 |
| **P2 动画合成** | GLB 播 Mixamo 动作，splat 场景自由转视角；splat 与 skinned mesh 共用 WebGL 深度缓冲 | 10 s 舞蹈片段，60 fps，遮挡正确 | 2–3 天 |
| **P3 光照匹配** | 从场景估环境色温 / 亮度给人体染色；接触阴影加强；轻微 AO | 截图不被认成「贴上去的」 | 1–2 天 |
| **P4 光追实验（分支）** | Mitsuba 3 高斯插件或 OptiX，对**单帧**做路径追踪对比 | 有/无 GI 对比图；跑不通就砍，不进主线 | 3–5 天 |

**四个技术判断**：

1. **3DGS 不能参与光线追踪**——它没有可求交的曲面，只有半透明椭球的前向混叠。场景侧光影只能走屏幕空间，或把场景转网格（质量受点云精度限制）。所以 RT 只作为离线对比实验。
2. **共享深度是成败点**——浏览器里 splat 与 skinned GLB 同一个 WebGL 深度缓冲，遮挡自然正确；离线按深度合成会穿帮（3DGS 深度 abs_rel 0.50）。
3. **尺度必须显式定死**——Anny 是米制，3DGS 是 COLMAP 任意尺度；用相机高度反推并写进配置，P1 第一件事。
4. **复用现成件**——`scripts/gui/splat.html` + `splat-view.js`（WebGL2 高斯渲染）、`scripts/gui/` 外壳、`scripts/colmap-to-ns.py`、`scripts/research-*.py` 里的投影 / 反投影。

## 4. 验收判据

| 里程碑 | 判据 |
|---|---|
| **M1 会动** | GLB 能播 ≥1 段舞蹈；骨架 104 骨；无自交、无穿地 |
| **M2 像本人** | 多视角轮廓 IoU ≥0.85；关键点误差 ≤5% 身高；身高误差 ≤2 cm |
| **M3 可复用** | 一条命令从照片到 GLB；参数存 json；换动作只需换动作文件 |
| **M4 会合成** | 人站进场景：身高误差 ≤5%、脚贴地、接触阴影可见、无穿帮 |
| **M5 能出片** | ≥10 s 舞蹈在浏览器实时播放（≥30 fps）、遮挡正确、可自由转视角 |

## 5. 风险与止损

| 风险 | 概率 | 应对 | 止损点 |
|---|---|---|---|
| `warp-lang` 在 CUDA 13.4 上装不上 | 中 | 隔离 `.venv-anny`，或装 CPU 版 warp | 一天内没解决就换 CPU 路径 |
| 104 骨 ↔ SMPL-H 52 关节映射对不上 | 中 | 先 Mixamo 重定向，AMASS 后置 | 两天 |
| 拟合不收敛 / 被羽绒服带偏 | 高 | 退回 MPFB2 手捏结果 | 1–2 天 |
| GLB 导出丢权重 | 中 | 走 anny 原生导出，Blender 只做校验 | 半天 |
| 许可证 | 低 | Anny/MPFB2 资产 CC0；只有 AMASS/SMPL 需注册（且不在关键路径） | — |
| 场景尺度与 Anny 米制对不上 | 高 | 用 COLMAP 相机高度反推尺度，写进配置并断言 | P1 第一天 |
| 场景里本来有人 | 中 | 选没人场景（synthetic_tex / 360_flowers），或先修场景 | P1 选场景时 |
| 浮空高斯让人物边缘发脏 | 高 | 按 opacity 阈值清理（>0.1 保留 769,233 / 874,395），必要时局部重训 | P1 |
| 百万级高斯 + skinned mesh 掉帧 | 中 | 降 splat 点数 / 分块加载 / 限画布分辨率 | P2 |

## 6. 交付物

- `scripts/anny-smoke.py`：S1 三个断言
- `scripts/anny-shape-fit.py`：照片轮廓 + 关键点拟合，输出参数 json
- `scripts/bvh-to-anny.py`：动作重定向
- `scripts/anny-export-glb.py`：导出 + 验收打印
- 一份参数 json + 一个能播舞的 GLB
- `scripts/compose-scene.py`（待写）：尺度对齐 + 地平面 + 接触阴影参数，输出合成配置
- `scripts/gui/glb.html`（待写）：GLB 播放页，照 `splat.html` 改

## 7. 时间预算

| 阶段 | 估时 | 累计 |
|---|---|---|
| S0 + S1 | 半天 | 0.5 天 |
| S2 动作链路 | 0.5–1 天 | 1.5 天 |
| S3 体型（含手捏） | 1.5–3 天 | 3–4.5 天 |
| S4 导出验收 | 0.5 天 | **3.5–5 天** |
| S6 P1–P3 合成（静态 / 动作 / 光照） | 5–7 天 | **~2 周** |
| S6 P4 光追实验（可选分支） | 3–5 天 | 另计，不阻塞交付 |

**最短可交付 3.5 天**：一个体型接近、能播舞、能导出的 GLB。

## 8. 旧任务表的下场

| 旧项 | 现在 |
|---|---|
| T0 编译工具链（VS + CUDA 12.8） | 从主线移除；只有 S5 想跑 2DGS 时才需要 |
| T1 voxmesh radius 假说 / T2 mask + carving / T4 2DGS | 降为 S5 可选（做「扫描细节/衣服」时才回来） |
| T3 `ff-init.py` 导出 STL | 保留，S5 的独立小活 |
| T6 SMPL-X 拟合 / T7 非刚体配准 | **被 S3 取代** |
| T8 Blender 自动权重 | **被 Anny 自带权重取代**（Blender 只做导出/校验） |
| T9 mesh-report | 保留，但指标换成 §4 的 M2 |
| D2 SMPL-X 许可证决策门 | **消失**（Anny 是 Apache-2.0） |
| M1 里「表面积 1.8–2.6 m²」 | 删除。壳不再是交付物 |
## 9. 当前待办（2026-12-05 复核）

S0–S4 的骨架已搭完，剩下两件事：**把「像不像」量化出来**，以及**把脸做像**。原因是架构性的：Anny 的 6 个 phenotype（`gender / age / muscle / weight / height / proportions`）**没有一个管脸**，所以再怎么拟合体型，出来的都是「同样身材的陌生人」。脸只能走贴图或换头。

### 9.1 可以直接开工

| # | 事项 | 做什么 | 估时 |
|---|---|---|---|
| 1 | **轮廓 IoU 验收（M2）** | 把 fitted mesh 从 A-pose 摆成照片里的站姿，按 120 个相机位姿投影出 mask，与 `data/ns/person2/masks` 的 rembg mask 比 IoU；顺带补上关键点重投影误差 | 约 1 天 |
| 2 | **放开围度拟合** | IoU 有了之后把 `muscle / weight` 从钉死 0.5 放开（现在是因为长度拟合会把它们顶到 1.0 把人捏胖） | 半天 |
| 3 | **脸部 UV 纹理投影** | Anny 自带 UV 与身体分块（`head / eye_front / eye_back / mouth_cavity / tongue`），把正脸 ±40° 的照片按可见性加权投上去，眼睛口腔分块不污染 | 约 1 天 |
| 4 | **「像不像」指标** | ArcFace（insightface）余弦相似度：正脸渲染 vs 本人照片，之后每步改动都有数字 | 半天 |
| 5 | **新建人物入口** | GUI 选数据集 → 一条命令跑 mask / 关键点 / 三角化 / 拟合 / 出 GLB，人物库可切换 | 1–2 天 |

> **1、2 已完成（2026-12-05）**：`scripts/person-iou.py` 给出 120 帧净轮廓 IoU **均值 0.6795 / 最好 0.8021 / 最差 0.4456**；`scripts/anny-girth.py` 在 `muscle × weight` 6×6 网格上搜到 0.754（`muscle 0.2 / weight 1.0`），但最优贴在 weight 上界、单调上升，判定为「在拟合衣服厚度」，故 **GUI 仍用 `fit-person2.json`**（`muscle/weight 0.5`），结果留档在 `data/anny/fit-person2-girth.json`。
>
> 由此新增两条待办：**①' 逐帧姿态拟合**（现在 120 帧共用一次三角化出来的站姿，侧后视角掉到 0.55 以下；用每帧 2D 关键点重解四肢旋转可把天花板从 0.8 抬到 0.85 以上）；**②' 衣服厚度**（想解出本人围度，得用贴身照，或给躯干/大腿加一个固定厚度偏移再拟合）。

### 9.2 待确认 / 待素材

| 事项 | 需要什么 | 影响 |
|---|---|---|
| 正脸免冠照 | 手机自拍即可，越大越好。现有 120 帧是全身环绕：人高 1845 px（1047 px/m），耳间距 123 px，脸区约 **160×240 px** | 纹理质量差一档，近景会糊 |
| 换头路线选型 | **FLAME**（EMOCA / DECA / MICA 解身份参数）仅限非商业研究；商用走 Blender + **FaceBuilder**（$149 一次性，每人 30–60 分钟人工） | 决定脸能否「几何也像」 |
| 眼镜 | 重建常把眼镜抹掉或糊成一坨：单独做简化镜框挂载，或接受无眼镜 | 还原度 |

### 9.3 之后

| 事项 | 做什么 | 估时 |
|---|---|---|
| 换头（几何也像） | 切开 Anny 脖子以上换成本人重建的头，颈部桥接 + `head / neck` 权重转移；UV 贴图管线可直接复用 | 2–3 天 |
| 人物进场景（S6 P1–P3） | 人物与 Gaussian 点云同框渲染、可漫游 | 2–3 天 |
| 加壳（MPFB2） | 衣服 / 发型 / 鞋子 + 材质，现在是裸模 | 1–2 天 |
| 头部 3DGS 重建 | 120 帧裁头部跑 3DGS/NeuS，最像但不好绑骨：适合展示，不适合动作 | 3 天+ |

> §5 里「脸部/手部细化（Anny 的 face/hands 子模型 + facial_actions）」这条 S5 项说的是**表情单元**（Anny 自带 `faceunits01`），它能让脸动起来，但**不会让人长得像本人**——这两件事别混。

| 评测四件套（PSNR / abs_rel / 法线） | 对 GLB 资产不适用；M2 换成轮廓 IoU + 关键点 + 身高，旧的只作场景侧证据保留 |
