# 技术地图：每一项技术都用在了什么功能上

一句话读法：这份文档回答「这条技术线具体撑起了哪个能用得上的功能」，不是安装手册，也不是路线图。
路线与优先级看 [ROADMAP.md](ROADMAP.md)，工程流水账看 [DEVELOPMENT.md](DEVELOPMENT.md)，UI 规范看 [GUI.md](GUI.md)。

- 状态标记：**✅ 在用**（主路径，用户能点到）· **◐ 对照 / 实验室**（界面里有，但不进交付主线）· **⛔ 负结果 / 已弃**（留脚本复现，别再往这走）。
- 落点写文件名，不写行号（行号会漂）。全部脚本在 `scripts/`，前端在 `scripts/gui/`。
- 现盘实测：93 个 `scripts/*.py`、13 个页面 HTML、18 个前端 JS、`ns-gui.py` 里 83 个 `u.path` 分支。

---

## 0. 一页总览

| 技术 | 用它做成了什么功能 | 在哪儿 |
|---|---|---|
| COLMAP 增量 SfM | 照片 → 相机位姿 + 稀疏点云，所有场景玩法的入口 | `colmap-to-ns.py` |
| COLMAP 稠密 MVS + Poisson 网格 + UV 烘焙 | 手机绕头视频 → 一颗能贴图的真实人头 | `head-frames.py` `head-build.py` |
| splatfacto（nerfstudio 3DGS） | 场景高斯，导成网页能读的 32 字节/点 | `nsplat.py`，页面 `/splat` |
| Brush（原生 3DGS C++/CUDA） | 同一份前端的第二条 3DGS 后端，可对照画质与速度 | `brush-run.py` `brush_splat.py` |
| nerfacto / mininerf | 对照实验与「NeRF 到底长什么样」的教学页 | `ns-run.py` `mininerf-run.py` |
| 32 字节/高斯 二进制布局 | 110 万点一次性铺满浏览器，三视图共用一份数据 | `comp-pack.py` `dp2-fuse.py` `nsplat.py` |
| 米制元数据（scene.json / person.json） | 「人站在地板上」的尺度与朝向，不打开 Blender 也能合成 | `scene-meta.py` `person-meta.py` |
| Depth Pro 2 单图深度 | 合成视图里连续的「家具挡人」；漫游/点云的稠密点云 | `dp2-infer.py` `dp2-depth.py` `dp2-fuse.py` |
| three.js 单 pass 渲染器 | 照片底图 + 动态人物 + 真实遮挡的合成预览 | `comp-view.js`，页面 `/lab/comp` |
| 3DGS 高斯泼溅漫游查看器 | 在重建场景里自由飞，或沿轨道看 | `splat-view.js`，页面 `/pc` `/splat` |
| Anny + MPFB2 + Blender | 从照片捏出一个可动、可换衣、可贴脸的数字人 | `anny-*.py` `person-*.py` |
| MediaPipe Pose / FaceMesh | 17 个身体关节点、468 个人脸特征点，人体的量测全部从这来 | `person-keypoints.py` `person-face-landmarks.py` |
| 多视角三角化 | 2D 特征点 → 米制 3D 关节与身高（把重建从「无量纲」变成「米」） | `person-triangulate.py` `person-face-triangulate.py` |
| rembg u2net_human_seg | 人像剪影，既是拟合目标也是验收判据 | `person-mask.py` `person-iou.py` |
| SFace 人脸嵌入余弦 | 「像不像本人」的一个可计算数 | `person-face-score.py` |
| 平面投影 UV + 多视角烘焙 | 照片贴到头上，侧面/后脑用多帧补，不是一张正面糊上去 | `person-face-tex.py` `person-face-multiview.py` |
| Mixamo 动作重定向 | 一个人会走路、会做动作（用旋转增量重定向到 Anny 骨架） | `mixamo-retarget.py` |
| TripoSR 单图前馈 | 一张图出初始高斯场景（实验室分支） | `ff-init.py` `ff-views.py`，页面 `/ff` |
| PSNR / SSIM / LPIPS + 频谱 + 几何 | 「哪个重建更好」的可计算证据，而不是目测 | `research-*.py` `ns-eval-*.py` |
| 零依赖 HTTP 服务 + 手写前端 | 整套工作台：13 个页面，无框架、无构建步骤 | `ns-gui.py` + `scripts/gui/` |

---

## 1. 场景重建线：把「一间房」变成能算的几何

### 1.1 COLMAP 增量 SfM ✅
- **功能**：任何一段照片/视频 → `images/` + `transforms.json`（c2w，OpenGL 约定）+ `sparse_pc.ply`。这是 `/splat` 训练页、`/cap` 采集页、静态对位、合成机位共同的上游。
- **落点**：`colmap-to-ns.py`（把 `images/ + sparse/0` 转成 nerfstudio 数据格式，splatfacto / mininerf / Brush 三家通吃）；`head-frames.py`（头部视频先抽帧 + 椭圆 mask，再交给 COLMAP，避免背景抢特征点）。
- **为什么重要**：没有位姿就没有一切。尺度是这一步之后才「补」出来的（见 1.5）。

### 1.2 COLMAP 稠密 MVS + Poisson 网格 + UV ✅
- **功能**：手机绕头转一圈的视频 → 带贴图的人头 GLB，最终装到数字人身上。
- **落点**：`head-build.py`（`feature_extractor → exhaustive_matcher → mapper → image_undistorter → patch_match_stereo → stereo_fusion` → Poisson → UV → 多视角烘焙贴图）；`head-fit.py`（用眼睛/鼻子/嘴角五点求相似变换，把头对到 Anny 坐标系）。
- **注意**：弱纹理白墙会大片失败——这也是场景侧不敢默认走稠密 MVS 的原因。

### 1.3 splatfacto（nerfstudio 的 3DGS）✅
- **功能**：场景重建成高斯，训练过程中的「画面一点点变清晰」就是它的 checkpoint 序列。
- **落点**：`ns-run.py`（包一层进度条 + `status.json`，GUI 只认这个契约）、`ns-preview.py`（每出一个新 checkpoint 就渲固定视角 + 实时 PSNR/深度误差/点云精度，存 `live/<step>_view.png` `live/<step>_geo.png`）、`nsplat.py`（导出 32 字节/点 + `meta.json`，和 Brush 的导出格式完全一致，前端一份代码看两家）。
- **页面**：`/splat`（训练 + 生长时间轴 + 点云）。

### 1.4 Brush（原生 3DGS）◐
- **功能**：第二条 3DGS 后端，用来对照画质/速度，并把「高斯长什么样」做成可漫游的东西。
- **落点**：`brush-run.py`（把 `brush_app.exe` 包成 GUI 认的 `status.json`；它的 stdout 在非 tty 下是空的，进度只能从 `export_<step>.ply` 与 `eval_<step>/` 的文件名推断）、`brush_splat.py`（读 Brush 的 62 float/顶点 PLY，翻译成可视化需要的颜色/尺度/不透明度）、`brush-eval.py`（`--eval-save-to-disk` 的留出视角算 PSNR/SSIM/LPIPS）、`brush-render-video.py`（环绕视频）。
- **状态**：◐ 对照件，不进合成主线。

### 1.5 nerfacto / mininerf ◐
- **功能**：对照组。回答「为什么选 3DGS 而不是 NeRF」，也是 `ns-train` 在本机能跑通的证据。
- **落点**：`mininerf-run.py`（纯 PyTorch 版 NeRF，按 `ns-run.py` 的契约补 `status.json`，于是 GUI 的进度条、PSNR 曲线、胶片条对它一视同仁）、`bench-speed.py` `bench-nerfacto.py` `bench-splatfacto.py`（同进程测速度/显存）、`compare-models.py`（同一批相机并排对比 nerfacto/splatfacto）、`ns-exp.py` `ns-eval-vanilla.py` `ns-eval-quick.py`（绕开 `ParallelDataManager` 的命名管道限制、绕开整图 eval 的 30 分钟）、`test-nerfacto-stack.py` `test-tcnn.py`（最小组件栈自检）。
- **状态**：◐ 对照与排障用。

### 1.6 32 字节/高斯二进制格式 ✅
- **功能**：把 110 万～150 万点一次性塞进浏览器，机位视图、漫游视图、点云视图共用同一份数据。
- **落点**：`comp-pack.py`（静态对位的点云打包，布局与 `brush_splat.py` 的 fmt 2/3 一致）、`dp2-fuse.py`（311 帧 DP2 深度反投影融合，同样 32 字节/点）、`nsplat.py`、`brush_splat.py`；前端 `comp-view.js` `splat-view.js`。

### 1.7 米制元数据 ✅
- **功能**：「这个人在这个房间里有多高、站在哪、朝哪看」——合成器不开 Blender 也能知道。
- **落点**：`scene-meta.py` 产出 `scene.json`（COLMAP 只定义到相似变换，这里把尺度/重力/地面定出来）、`person-meta.py` 产出 `person.json`（GLB 的米制量测）。

---

## 2. 深度线：Depth Pro 2（阶段 2.6）

一句话：**3DGS 不供深度，深度由单目前馈给**。三档消费同一份模型。

| 档 | 技术动作 | 功能 | 落点 | 状态 |
|---|---|---|---|---|
| A/B | 单帧 DP2 深度 → 用 COLMAP `fl_x` 覆盖它猜的焦距 → 用稀疏点云重投影拟合 scale/shift → `depth.bin` | 机位视图里连续的「家具挡人」，洞从一片降到 0 | `dp2-depth.py` + `comp-view.js` 的深度网格 | ✅ |
| C | 311 帧 DP2 深度按 c2w 反投影 + 2 cm 体素去重 → 全局稠密点云 | 漫游与点云视图终于「成片」，不再是点点点 | `dp2-fuse.py` | ✅ |
| 出图 | 单图 → 彩色深度图 / 16 位反深度 / 米制 `-depth.npy` / 彩色点云 | 实验室里肉眼验深度质量 | `dp2-infer.py`，页面 `/lab/dp2` | ◐ |
| 评测 | 带真值网格上量 abs_rel / δ1（raw 0.3953、global_median 0.2763、per_frame 0.2006） | 说明「当训练先验不够格、当深度源够用」 | `dp2-eval.py` | ◐ 结论 |
| 训练种子 | 单视角 DP2 反投影当 splatfacto 初值，与 COLMAP 稀疏点 A/B | 想省掉 SfM | `dp2-seed.py` `dp2-seed-ab.py` | ⛔ 判 skip |

实测读数（可复现）：`scale=2.0704`（对照 1/mpu=2.2609）、锚定后 `abs_rel 0.0447`（基线 0.2763）、序关系错判 14.33%、有效像素 100%；C 档 1.5M 点 / 48 MB / 311 帧 / 55 min / 5 cm 格密度 p50 3、p75 6、p90 12、p99 31。

---

## 3. 人物线：从照片到一个会走路的米制人

### 3.1 Anny + MPFB2 + Blender ✅
- **功能**：给人一套标准骨架 + 可参数化的网格，之后所有「捏成本人」都是改它的 phenotype。
- **落点**：`anny-dump-rig.py`（导出静止姿态网格/104 骨/蒙皮权重 → `.npz`）、`anny-build-rig.py`（在 Blender 里重建骨架并导 GLB）、`anny-fit.py`（按骨段长拟合 phenotype）、`anny-girth.py`（`muscle/weight` 对骨段长不敏感，改用剪影 IoU 搜围度）。

### 3.2 衣服厚度当未知量 ✅
- **功能**：照片里人穿羽绒服，网格是裸模——差值就是衣服。解出来才敢说「围度对上了」。
- **落点**：`person-body.py`（等厚壳：躯干/手臂/腿/头各一个数）、`person-shell.py`（非等厚：厚度随身高变化的场）。

### 3.3 MediaPipe Pose ✅
- **功能**：每张照片 17 个 COCO 关节 → 逐帧姿态拟合的输入。
- **落点**：`person-keypoints.py` → `person-posefit.py`（把 2D 抬成 3D、逐帧摆姿态、搜朝向、加衣服壳，最后算剪影 IoU）。

### 3.4 MediaPipe FaceMesh ✅
- **功能**：468 点 + 虹膜，用来「量脸」和「捏头」。
- **落点**：`person-face-landmarks.py`（抽点）、`person-face-metrics.py`（照片 vs 渲染的比例表）、`person-face-triangulate.py`（多帧三角化成 3D）、`person-head-fit.py` / `person-head-morph.py`（按五官位置改头形）。
- **负结果**：`person-head-deform.py`（稠密特征点 + 拉普拉斯形变，头上不去）⛔。

### 3.5 多视角三角化 ✅
- **功能**：把「像素」变成「米」——骨段长、身高、关节位置。
- **落点**：`person-triangulate.py`（c2w 是 OpenGL 约定：相机看向 -Z）。

### 3.6 rembg 剪影 ✅
- **功能**：人像 mask。既是拟合目标（IoU），也是验收判据（多视角轮廓 IoU）。
- **落点**：`person-mask.py`（`u2net_human_seg`，跑在 `.venv-cv`）、`person-iou.py`（逐视角投影比 IoU）。

### 3.7 SFace 人脸嵌入余弦 ✅
- **功能**：给「像不像本人」一个数，而不是靠嘴说。
- **落点**：`person-face-score.py`（照片正脸 vs three.js 渲染头，余弦；本机无 pip/onnxruntime，所以选 OpenCV 自带 SFace 而不是 insightface）。

### 3.8 平面投影 UV + 多视角烘焙 ✅
- **功能**：照片贴到头上，正面是照片，侧面/耳朵/后脑用多帧里真实可见的颜色补，头发单独材质。
- **落点**：`person-face-tex.py`（逐顶点 UV + 图集 + 预览 GLB）、`person-face-multiview.py`（重写图集里头部三角形覆盖的像素）。

### 3.9 Mixamo 动作重定向 ✅
- **功能**：人「会走路」——合成视图里那个走动的 GLB 就是这条线的产物。
- **落点**：`mixamo-retarget.py`（用旋转增量 `delta(b,f)=R_mix_pose·R_mix_rest⁻¹`，而不是复制世界朝向）、`mixamo-inspect.py`、`render-fbx.py` `compare-retarget.py`（原始动作与重定向并排目视对照）、`render-glb.py`（抽帧检查）。

### 3.10 一条命令出全套 ✅
- **功能**：`data/ns/<name>/` 进，`data/anny/<name>/` 出一堆 GLB。
- **落点**：`person-build.py`（新人物入口）；GUI 的「新建」页签就是调它。

---

## 4. 合成与查看：three.js 那一侧

### 4.1 单 pass three 渲染器 ✅
- **功能**：`/lab/comp` 的机位视图——照片当底图、动态人物站在正确位置、被家具正确遮挡。
- **落点**：`comp-view.js`（一个 renderer、一个 pass：照片底图 quad → 深度挡板 → 人物 GLB → 点云；站位滑条前后/左右、遮挡开关、深度开关、三视图切换）。
- **关键实现**：不用 `gl_FragDepth`（WebGL2 + GLSL1 拿不到 `EXT_frag_depth`），改成**把深度图铺成网格几何**——顶点直接放相机空间 `((u-cx)/fx*d, -(v-cy)/fy*d, -d)`，`colorWrite:false` 只写深度。这一招同时解决了「点云当挡板会被切成一块块」的问题。

### 4.2 3DGS 漫游查看器 ✅
- **功能**：`/pc` 与 `/splat` 的漫游：自由飞（fly）和绕轨道（orbit），高斯按 32 字节/点流式加载。
- **落点**：`splat-view.js`（TEXW=2048、BINS=768；`pointcloud.js` 是它的点云模式）。

### 4.3 静态对位 ✅
- **功能**：把人和场景摆到一起，出第一张「人真的站在房间里」的静帧。
- **落点**：`studio-align.py`（写 `composite.json` + 一张对齐静帧）、`align-run.py`（一键流水线：场景元数据 → 人物元数据 → 单帧硬对位，GUI「运行」页直接读它的 stdout）。

---

## 5. 前馈分支：TripoSR ◐
- **功能**：一张图出初始高斯场景，走「前馈给初始化 + 3DGS 精修」的路线。
- **落点**：`ff-init.py`（TripoSR → 网格 → 转高斯）、`ff-views.py`（把规范空间里的物体渲成多视角，凑成一个能训练的小数据集）。
- **状态**：◐ 在 `/lab` 前馈三页签里能跑能看，不进合成主线（本机训不了前馈模型，只能复用开源权重）。

---

## 6. 评测与研究：把「看起来更好」变成可计算的数

| 技术 | 回答什么问题 | 落点 |
|---|---|---|
| 跨视角 PSNR/SSIM/LPIPS | 模型在新视角上到底差多少 | `research-cross-eval.py` `ns-eval-quick.py` `brush-eval.py` |
| 频谱分解 | PSNR 掉了是「模型崩了」还是「高频本来就不可能复现」 | `research-spectral.py` |
| 解析真值几何 | 深度/法线对不对（像素像 ≠ 几何对） | `research-geometry-eval.py` `make-synthetic-scene.py` |
| 点云表面样本 | 3DGS 深度求导会爆，改用表面点云比几何 | `research-pointcloud-eval.py` |
| 主动采集规划 | 下一张照片该拍哪儿 | `research-active-capture.py` |
| 覆盖度实验 | 6/10/15/20/25/30 张图的曲线 | `research-subsets.py` `views-subset.py` `research-evalgrid.py` |
| 横向汇总 | 三条技术路线一张表（协议不同，必须标注） | `research-tech-compare.py` |
| 遮挡/密度判据 | 合成视图的洞数、点云 5 cm 格密度 | `dp2-fuse.py` 的日志 + `comp-view.js` 的 diag |

---

## 7. 环境与工程：让上面这些能在 8 GB 卡上跑起来

- **CUDA 12.8 自组装**：`download-cu128-wheels.py` `download-cuda-redist.py` `assemble-cuda128.py` `graft-*.py` `get-nvrtc.py` `get-tcnn-deps.py` `build-nerfacc-manual.py` —— 主流 wheel 没有 cu128 + Windows 组合，只能自己拼；tcnn 缺 nvrtc，所以单独补。
- **自检**：`check-env8.py`（八项全过才算能开工：GPU / MSVC / nvcc / torch / tcnn / ns-train / COLMAP / ffmpeg）、`check-exts.py`（`gsplat`/`nerfacc` 的 .pyd 在不在）、`test-tcnn.py`。
- **零依赖工作台**：`ns-gui.py` 一个 `ThreadingHTTPServer` + 手写前端，13 个页面（`/` `/splat` `/pc` `/ff` `/pick` `/char` `/cap` `/lab` `/lab/dp2` `/align` `/lab/comp` `/preview`）与 83 个路由；替换掉原来的 Streamlit 版，卖点是训练中能看画面变清晰。
- **前端外壳**：`glass.js`（液态玻璃）、`dock.js`（底栏）、`panes.js`（分区）、`select.js`（自绘下拉，全站统一）、`style.css` 令牌制。
- **训练契约**：`runner_compat.py`（`status.json` 契约、运行目录、预览帧）——新增一个训练后端只要满足这份契约，GUI 零改动。
- **辅助**：`cap-run.py`（采集页一步一个真脚本，输出直接进 `run.log`）、`measure-vram.py`（轮询 nvidia-smi 统计显存峰/均）、`fetch-hf.py`（HF 镜像多线程断点续传）、`ns-tool.py`（调 `ns-eval/ns-viewer/ns-render` 前先 `prepare_env()`，否则 gsplat 会往 `%LOCALAPPDATA%` 重编译并撞 `WinError 5`）。

---

## 8. 明确走过的弯路（别再走）

| 尝试 | 结论 | 留在哪 |
|---|---|---|
| 3DGS 自带深度当遮挡/几何 | 半透明 + 排序 + 无逐片元深度，切硬洞；改 rasterizer 加 Σα·z 成本高 | ROADMAP §2.4 第 1 条 |
| DP2 当训练期深度先验 | `abs_rel 0.2763`，判据要求 ≤0.15 → skip。**但用途不同，不能因此说 DP2 不能给深度** | `dp2-eval.py` |
| DP2 单视角种子初始化 | 省不了步数 | `dp2-seed-ab.py` ⛔ |
| 稠密特征点形变头 | 头形上不去 | `person-head-deform.py` ⛔ |
| 手写「点精灵 + 3×3 采样 + 最近深度」光栅器 | 400k 点铺不满屏、背景成块透出，已换成正式 3DGS 渲染 | `brush-render-video.py` 头部注释 |
| 稀疏点云当深度挡板 | 5 cm 格 75% 只有 1–2 点，人被切成一块块 | 已被 DP2 深度网格取代 |

---

## 9. 怎么维护

1. **新增一项技术**：在 §0 总览加一行，再到对应章节写「功能 / 落点 / 状态」，三条缺一不可。
2. **脚本改名或删除**：同批改这里的所有落点；文档与代码不一致比没有文档更糟。
3. **状态变更**（◐ → ✅ 或 ⛔）：同批改标记，并在 [ROADMAP.md](ROADMAP.md) 的状态表里对齐——两份文档说的是同一件事。
