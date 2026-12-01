# 研究管线：不同技术构建 3D 场景的比较与应用

> 本文是课程项目「**不同技术构建 3D 场景的比较和应用**」的研究执行文档：技术选型、统一评测协议、实验矩阵、脚本清单、判据、成本与交付物。
> 环境与踩坑记录见 [DEVELOPMENT.md](DEVELOPMENT.md)，使用说明见 [../README.md](../README.md)。
> 状态标记：`[x]` 已完成并实测、`[~]` 已写未验证、`[ ]` 待做。

---

## 0. 一句话定位

把「隐式神经场」与「显式高斯」两类表示放到**同一套评测协议、同一组采集条件**下对照，回答两个问题：

1. **同一份数据，不同技术各付出多少、得到什么**（质量 / 成本 / 可用性三轴）；
2. **采集条件变化时，技术排名是否翻转** —— 即「没有绝对最优的技术，只有与采集条件匹配的技术」。

「应用」的落点是一条**可执行的选型决策树** + 一份**采集指南**（拍多少度、每多少度一张、缺口怎么定位补拍）。

> 在这套横向比较之上还有两条纵向推进（见 [INNOVATION.md](INNOVATION.md)）：**A 频谱感知评测**（解决跨视角 PSNR 不可比）与 **B 主动采集规划器**（给定预算选下一张该拍哪）。
> 再往下一阶段的路线（少图重建 + 用解析几何真值评深度/点云）见 [NEXT.md](NEXT.md)，其中步骤 1、2 已实测：splatfacto 30k 深度 abs_rel 0.50、点云完整度中位 0.11 m 但精度中位 1.72 m。
>
> **两条都已跑出实测（2026-12-01）**：A 给出 splatfacto 30k 的分频曲线 —— unseen 视角前五个频带 PSNR 全为负，只有 ≈45 像素以上的结构可靠（`f_eff20 = 0.022 cycles/px`）；B 的闭环在旋转对称合成场景上三策略差异 0.11 dB（噪声内），结论与失败原因见 INNOVATION §5.2。数字与命令都在 INNOVATION §5。

---

## 1. 技术选型（含排除理由）

| 编号 | 技术 | 表示 | 实现 | 训练成本（本机实测/预估） | 是否纳入 |
|---|---|---|---|---|---|
| T1 | **mininerf** | 隐式神经场（位置编码 + MLP，自研） | PyTorch，纯 Python，代码完全可控 | 8 步/s；7k 步 ≈ 15 min，20k 步 ≈ 42 min | **纳入**（唯一能打印内部量的实现） |
| T2 | **splatfacto** | 显式 3D 高斯 | nerfstudio + gsplat（CUDA） | 7k ≈ 4.1 min；30k ≈ 17.3 min | **纳入**（质量/速度基准） |
| T3 | **Brush** | 显式 3D 高斯 | Rust + wgpu，独立实现 | 待实测（预估 3k~5k 步 2~5 min） | **纳入（带闸门）**：首次试跑能出图且 ≤20 min 才继续，否则只作定性附录 |
| T4 | COLMAP 稠密 MVS + 网格 | 传统几何（非学习） | COLMAP 4.2.1 + CUDA | 30 张 640×480 预估 5~15 min | **可选**：与 T3 同闸门，跑通则作为「非学习方法」基线 |
| — | ~~nerfacto~~ | 隐式神经场 | nerfstudio + tcnn | 整图 7k 训练 34 min；评测 35~40 min 未跑完 | **排除**：开销是 splatfacto 的 8 倍以上 |

**排除规则（硬约束）**：凡开销显著大于 nerfacto 的路线一律不纳入；nerfacto 本身也不纳入。
→ 矩阵只保留「单次训练 ≤ 20 分钟」的技术，T3/T4 必须先在闸门里验证再决定。

明确不做的：nerfacto-big / nerfacto-huge / zipnerf / tetra-nerf / instant-ngp 全分辨率训练，以及任何 A100 口径的官方复现。

---

## 2. 统一评测协议（P0，所有实验的地基）

### 2.1 评测视角网格

训练用的 30 张图是**完整环拍**：方位角 0°~348° 每 12° 一张（覆盖 348°，最大空缺 12°）、半径恒 3.200、相机高度恒 1.3919（`scripts/check-coverage.py data/synthetic_tex` 实测）。也就是说方向是全覆盖的，**稀疏的是角分辨率（12°）**。评测网格要回答的正是「两个训练视角之间插进去，模型还行不行」：

- 120 个视角，方位角 **0°/3°/…/357°**（步长 3°），半径与仰角**与训练集完全一致**（半径 3.2、`--elevation 0.45` → `y = 3.2*sin(0.45) = 1.3919`），**只把方位角作为唯一新变量**（`--radius-min 3.2 --radius-max 3.2 --y-jitter 0`）；
- 索引为 4 的倍数（0/4/8/…）正好落在训练视角上，所以 seen = 30、unseen = 90；
- 与训练集**同一世界坐标系**；校验方式：`data/eval_grid_120/images/eval_0000.png` 与 `data/synthetic_tex/images/frame_000.png` 必须逐像素相同（实测 maxdiff 0.0）；
- 存为 `data/eval_grid_120/transforms.json + images/`，不参与任何训练。

> **历史修正**：早期版本的 `check-coverage.py` 用 `atan2(y, x)` 算方位角，而本项目的轨道在 x–z 平面，于是算出一个并不存在的「227° 空缺」，一度被误判成「扫掠式采集」。现在改成先由相机 up 轴求场景上方向、再在垂直于 up 的平面内投影，口径才正确。

> **为什么必须这样做**：只有合成场景能「免费」造出没拍过的方向。真实采集做不到反事实实验，这是本项目方法上的立足点。

### 2.2 指标口径

| 类别 | 指标 | 计算方式 |
|---|---|---|
| 质量 | PSNR / SSIM / LPIPS | 120 个评测视角逐视角计算，报 mean ± std；同时按 **seen / unseen**（该视角是否在训练集内）分组 |
| 质量（参照基线） | 最近训练视角 PSNR | `--ceiling`：把「方位角最近的那张训练图」直接当预测算 PSNR/SSIM，作为「不同视角之间画面本来就差多少」的标尺（见 §2.4） |
| 质量（人眼） | 失败模式分类 | 每技术 × 条件抽 12 个视角，标注：漂浮片 / 模糊 / 空洞 / 纹理拉伸 / 正常 |
| 成本 | 训练墙钟、峰值显存、产物体积、首次编译时间 | 墙钟取 `outputs/_runs/*/status.json` 的 `elapsed_s`；显存用 `torch.cuda.max_memory_allocated()` 或 `scripts/measure-vram.py`；体积按 ckpt/ply/mesh 实测 |
| 可用性 | 渲染 fps、导出格式、web 可播放性、依赖复杂度 | fps 用官方 eval 或自测；导出格式实测；依赖分「纯 pip / 需编译 / 需 Rust 工具链」三档 |

### 2.3 坐标系一致性（必须遵守，否则数字全部作废）

子集训练会让 dataparser 按**该子集**重新归一化，直接拿全集相机渲染会错位。正确做法：

1. 每次训练后从运行目录读 `dataparser_transforms.json`（`transform` 4×4 与 `scale`）；
2. 把 120 个评测相机的 `c2w` 用该变换映射到这次训练的归一化坐标系；
3. 在该坐标系下渲染并算指标。

**不要**用「关掉自动归一化」绕过 —— 那会改变 `scene_box` 尺度，引入新混淆变量。
（tyro 备注：布尔参数写 `--auto-scale-poses True|False`，**不是** `--no-auto-scale-poses`。）

---

### 2.4 PSNR 的可比性：视角变化本身就会掉十几个 dB（实测，必须写进报告）

`data/synthetic_tex` 的场景纹理是高频散斑，**换一个视角，两张 GT 之间的 PSNR 也只有十几 dB** —— 这不是模型的问题，是画面的高频成分随视角整体移动：

| 对比 | PSNR | 说明 |
|---|---|---|
| GT(θ=0°) vs GT(θ=3°) | 15.38 dB | 只差 3°，散斑已基本去相关 |
| GT(θ=0°) vs GT(θ=12°) | 11.88 dB | 差一个训练间隔 |
| splatfacto 30k，seen 30 视角 | **28.57 ± 1.36 dB** / SSIM 0.913 | 训练视角，能复现到接近原图 |
| splatfacto 30k，unseen 90 视角（Δθ ≤ 6°） | **13.62 ± 0.54 dB** / SSIM 0.241 | 介于两个训练视角之间就崩 |
| 「最近训练图充数」基线（`--ceiling`） | unseen 15.14 dB | 比模型的 13.62 还高 |

结论与执行口径：

1. **不要只报 PSNR**：本场景 unseen 视角的 PSNR 绝对量级就在 13~15 dB，单看它会误判「模型坏了 / 模型还行」。
2. 每次评测**同时给出 seen / unseen 两组 + `--ceiling` 基线 + SSIM/LPIPS**，跨技术比较只用同一套视角上的相对差。
3. 逐视角分布是**严格周期**的（训练视角 26~30 dB，中间的 12.4~14.2 dB），报告里要画出来，不要只给均值 —— 均值会被 seen/unseen 比例左右。
4. 想要更"公平"的绝对量级，用低纹理档 `data/synthetic_smooth`（`make-synthetic-scene.py --texture smooth`，配套 `data/eval_grid_smooth_120`）；但它只是把 GT-vs-GT 从 15.4 抬到 17.5 dB，**换不来数量级改善**，所以默认仍用 rich 档做相对比较。

| 实验 | 技术 | 条件 | 次数 | 预算 | 产出 |
|---|---|---|---|---|---|
| **E1 主表** | T1 / T2 / T3 | C1 充足（30 视角，覆盖 133°）、C2 不足（15 视角，覆盖 53°） | 6 | ≈1.5 h | 3 技术 × 2 条件 × 4 类指标的对比矩阵主表 |
| **E2 覆盖度曲线** | T2、T1 | k = 6 / 10 / 15 / 20 / 25 / 30（T2 全 6 点，T1 取 10 / 15 / 30） | 9 | ≈1.3 h | 覆盖度-质量曲线 + 极坐标误差环图 |
| **E3 补拍策略** | T2（从 k=15 出发） | 补 5 / 10 张，策略：均匀 / 误差驱动 / 随机 | 6 | ≈40 min | 「补拍预算-质量」三曲线 + before/after 视频 |
| **E4 mininerf 改造** | T1 | — | — | ≈1 h | 密度探针图、编码消融表、mesh 导出 |
| **E5 可交付性** | T1 / T2 / T3 | C1 | — | ≈30 min | 资产对照表（体积 / 加载时间 / web 播放） |
| **E6 Brush 闸门** | T3 | C1 | 1~2 | ≈30 min | 能跑通则进 E1，否则写入「已评估但不纳入」 |
| **E7 展示层** | T1 / T2 | — | — | ≈40 min | 三段视频（见 §7） |

**总预算 ≈ 6 小时机器时间**，可夜间分批。

### 变量控制（硬性）

- 同一实验内：步数、分辨率、评测网格、指标库版本完全一致；
- 每个技术用**自己的默认推荐配置**，不为赢指标专门调参；调参结果单独作为 E4 报告；
- 随机性：固定 `--machine.seed`（nerfstudio 侧）与 mininerf 的 seed；T2 每条件跑 1 次即可，std 用「逐视角标准差」而非「多次训练标准差」（成本考虑，报告里需说明）。

---

## 4. 脚本清单与职责

| 脚本 | 状态 | 职责 |
|---|---|---|
| `scripts/make-synthetic-scene.py` | [x] | 现有合成器，`render(w,h,focal,c2w,light)` 接受任意位姿；评测网格复用它 |
| `scripts/research-evalgrid.py` | [x] 已跑通 | 生成评测网格 `data/eval_grid_120/`（120 张 640×480 + transforms.json，含 `eval_grid` 元数据：方位角 / 半径 / 相机高度）；参数 `--views --radius-min --radius-max --elevation --camera-y --y-jitter --cycles --texture`。**默认半径 3.2、仰角 0.45，与训练集严格一致**；`--radius-min/--radius-max` 或 `--camera-y` 与训练集不一致会让 GT 位姿与模型看到的不是同一个场景，PSNR 会莫名其妙掉到 10 dB 级 |
| `scripts/research-subsets.py` | [x] 已跑通 | 按方位角抽取训练子集，输出 `data/subsets/sweep_XX` 与 `_coverage.json`；已生成 6 档：4.8° / 17.5° / 53.0° / 115.5° / 128.2° / 133.0° |
| `scripts/research-cross-eval.py` | [x] 已验证 | 在任意评测集上逐视角算 PSNR/SSIM/LPIPS，按 seen/unseen 汇总。**不替换 datamanager**，而是读运行目录 `dataparser_transforms.json` 把评测位姿映射进该次训练的归一化坐标系（`c2w = T @ c2w_world; c2w[:3,3] *= scale`）再自建 `Cameras` 渲染。自检：`--eval-data data/synthetic_tex` 得 PSNR 28.70±1.38 / SSIM 0.915，与官方 `outputs/eval-synth-tex-30k.json` 的 28.704±1.381 一致。**`--ceiling` 加「最近训练图充数」基线**（§2.4）；`--train-meta` 读子集的 `_coverage.json` 限定训练视角，`--seen-tol`（默认 2.5°）判 seen/unseen |
| `scripts/research-run-e2.ps1` | [x] 已跑通 | E2 一键循环：对 `data/subsets/sweep_06…30` 逐个 `ns-run.py` 训练（默认 7000 迭代、`--all-frames`）→ 找最新 `config.yml` → `research-cross-eval.py --ceiling`；单步失败不中断，日志写 `logs/e2_XX.log`。参数 `-Ks 6,10,15`、`-Iters`、`-SkipTrain`、`-SkipEval` |
| `scripts/research-active-capture.py` | [ ] **待写** | 三种补拍策略选点（均匀 / 误差驱动 / 随机），输出下一批补拍位姿，并串行调用训练 |
| `scripts/ns-run.py` | [x] | 训练启动器（进度条 / status.json / PSNR 抓取 / `--all-frames` / `--dp-args` 透传 dataparser 参数） |
| `scripts/ns-video.py` | [x] | 视频渲染，`--mode path|orbit|spiral` |
| `scripts/check-coverage.py` | [x] 已修正 | 采集覆盖诊断：由相机 up 轴求场景上方向，把位置投影到垂直平面后算方位角覆盖 / 最大空缺 / 半径 / 高度，再给「能不能绕圈」的结论（覆盖 ≥320° 才建议 `--mode orbit`） |
| `scripts/bench-mininerf.py` | [ ] **待写** | 统一测量 mininerf 的墙钟 / 显存 / PSNR 曲线，与 nerfstudio 侧共用评测脚本 |
| `scripts/research-report.py` | [ ] **待写** | 把 `results/*.json` 汇总成矩阵表（Markdown）+ 三张图（曲线 / 散点 / 极坐标环） |

---

## 5. 可直接复制的命令

### 5.1 P0：评测协议

```powershell
# 1) 生成 120 视角评测网格（脚本待写）
.venv\Scripts\python.exe scripts\research-evalgrid.py --out data\eval_grid_120 --views 120 --az-step 3

# 2) 对一个已有 checkpoint 做跨视角评测（脚本已写，需先验证）
.venv\Scripts\python.exe scripts\research-cross-eval.py ^
  --load-config outputs\ns\synth-tex-30k-all\splatfacto\2026-11-29_173400\config.yml ^
  --eval-data data\eval_grid_120 --out results\p0_splat_30k.json
```

### 5.2 E1：主表（以 splatfacto 为例）

```powershell
# C1 充足（30 视角）
.venv\Scripts\python.exe scripts\ns-run.py --model splatfacto --data data\synthetic_tex ^
  --iters 7000 --experiment-name e1-splat-c1 --all-frames ^
  --extra=--pipeline.model.num-downscales --extra=0 --extra=--machine.seed --extra=1

# C2 不足（15 视角，覆盖 53°）
.venv\Scripts\python.exe scripts\ns-run.py --model splatfacto --data data\subsets\sweep_15 ^
  --iters 7000 --experiment-name e1-splat-c2 --all-frames ^
  --extra=--pipeline.model.num-downscales --extra=0 --extra=--machine.seed --extra=1
```

### 5.3 mininerf（T1）

```powershell
.venv\Scripts\python.exe scripts\bench-mininerf.py --data data\synthetic_tex --out outputs\mininerf\c1 --iters 20000
```

> `src/mininerf/train.py` 现在通过 `scripts/run-demo.ps1` 调用（`-Data -Out -Iters -Batch -Downscale -Hidden -Layers -NoBf16 -Render`）。管线里统一改走 `bench-mininerf.py`，以便与 nerfstudio 侧共用评测与 status.json 口径。

---

## 6. 判据（什么算这一步完成）

| 实验 | 完成判据 |
|---|---|
| P0 | `research-cross-eval.py` 在 30k checkpoint 上复现 `ns-eval` 的同量级 PSNR（±0.5 dB 内），且能在 120 视角网格上输出逐视角 JSON |
| E1 | 6 次训练全部 exit 0；矩阵表 12 格（3 技术 × 2 条件 × 质量/成本/可用性）无空缺；每格至少 1 张渲染图 |
| E2 | 覆盖度-质量曲线单调拟合 R² > 0.8；角距离-误差散点给出斜率与相关系数 |
| E3 | 三种策略在 m=5、m=10 上各有点；误差驱动相对均匀补的「省张数」有明确数字（或反证无差别，也是结论） |
| E4 | 密度探针能画出「空缺方向密度 vs 覆盖方向密度」对比；编码消融 3 档有 PSNR；mesh 能导出并被第三方 viewer 打开 |
| E5 | 每个产物给出体积 / 加载时间 / 能否 web 播放的实测值 |
| E6 | Brush 要么出图（进 E1），要么记录失败原因与耗时后归档 |
| E7 | 三段视频可播放，before/after 一眼可辨 |

---

## 7. 交付物（对应报告章节）

| 交付物 | 文件 | 对应章节 |
|---|---|---|
| 对比矩阵主表 | `results/matrix.md` + `results/*.json` | 「比较」核心章节 |
| 覆盖度-质量曲线 | `results/coverage_curve.png` | 「采集条件的影响」 |
| 角距离-误差散点 + 极坐标误差环 | `results/error_vs_angle.png`、`results/error_ring.png` | 同上（解释机理） |
| 补拍策略曲线 | `results/active_capture.png` | 「先进性」+「应用」 |
| 失败模式矩阵 | `results/failure_modes.md`（含 12 张拼图） | 「表示方式的差异」 |
| 视频 1：before/after | `renders/e3_before_after.mp4` | 现场演示 |
| 视频 2：30k 高斯生长 | `renders/e7_grow_30k.mp4` | 教学讲解 |
| 视频 3：三种技术并排转一圈 | `renders/e7_side_by_side.mp4` | 现场演示（最直观） |
| 资产：高斯点云 / 网格 | `exports/splat.ply`、`exports/mininerf_mesh.obj` | 「应用：可交付性」 |
| 选型决策树 + 采集指南 | `docs/GUIDE.md`（待写） | 「应用」落脚点 |
| 跨视角评测（120 视角 + seen/unseen + ceiling） | `results/cross_30k_grid120.json`、`results/renders/grid120_30k/repr/`（16 张代表视角） | 「PSNR 会骗人」核心证据 |
| 频谱 / 几何 / 点云三份口径 | `results/spectral_30k.json`、`results/geometry_30k_grid120.json`、`results/pointcloud_30k.json` | 「几何与表示方式的差异」 |
| 交互式证据页（GUI 评测区 + 点云查看器） | `scripts/ns-gui.py`、`scripts/gui/`、`scripts/export-pointcloud.py` | 现场演示（断网可用） |

---

## 8. 风险与备选

| 风险 | 影响 | 备选 |
|---|---|---|
| Brush 跑不起来（wgpu 驱动 / 显存） | T3 缺席，只剩 2 技术 | 把对照改成「同技术不同超参」；或只作定性附录 |
| mininerf 质量上不去（20k 只到 19~20 dB） | 主表里 T1 明显落后 | 写成「同预算下的权衡」而非「谁更好」；补报「达到指定 PSNR 所需时间」而非固定迭代 |
| 120 视角评测太慢（LPIPS 尤其） | P0 拖长 | LPIPS 每技术每条件抽 30 个视角，PSNR/SSIM 全量 |
| 补拍需要串行迭代（训练→取误差→补拍） | E3 时间翻倍 | 先做「一次性误差图 + 两批补拍」，不迭代到底 |
| 坐标变换算错 | 所有数字作废 | P0 判据里加交叉验证：同一 checkpoint 在训练集 30 视角上跑 cross-eval，应与 ns-eval 一致 |

---

## 9. 建议推进顺序

1. **P0**：`research-evalgrid.py` + 验证 `research-cross-eval.py`（含坐标变换交叉验证）
2. **E1**：三技术 × 两条件主表（先跑 T2，最快，能立刻验证协议）
3. **E2**：覆盖度曲线（子集已生成，直接跑）
4. **E4**：mininerf 密度探针（可与 E2 并行）
5. **E3**：补拍策略（依赖 E2 的误差图）
6. **E5 / E6 / E7**：可交付性、Brush 闸门、视频

> 每步完成后把实测数字回填本文对应表格，并把新踩的坑写进 [DEVELOPMENT.md](DEVELOPMENT.md) 的坑列表，保持两处文档不重复、不漂移。
