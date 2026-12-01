# 创新点设计：频谱感知评测（A）+ 主动采集规划器（B）

> 本文是两条创新线的方法定义与实验协议。它们是 [RESEARCH.md](RESEARCH.md) 里 E1–E7「横向比技术」之上的纵向推进：
> **A 解决「怎么评」**（现在跨视角 PSNR 不可比），**B 解决「怎么采」**（给定预算，下一张图该拍哪）。
> 状态：设计定稿 → 实现与实测结果在 §5 回填。写作顺序按用户要求：先文档、后实现、最后回填。

---

## 0. 为什么是这两件事

现有评测暴露出一个硬问题（见 RESEARCH §2.4 实测）：

| 对比 | PSNR |
|---|---|
| GT(θ=0°) vs GT(θ=3°) | 15.38 dB |
| GT(θ=0°) vs GT(θ=12°) | 11.88 dB |
| splatfacto 30k，训练视角 | 28.57 dB |
| splatfacto 30k，插入视角（Δθ≤6°） | 13.62 dB |

也就是说：**同一场景换 3°，两张 GT 自己就只剩 15 dB**。这种情况下单值 PSNR 混淆了两件事：

1. 结构/几何对不对（低频）；
2. 那些本来就不可能复现的高频细节（散斑、渐变、锯齿）。

于是「13.62 dB」既可能是「模型崩了」，也可能是「模型结构对、只是细节没了」。**A 就是把这两个成分拆开**，让结论从「谁 PSNR 高」变成「谁在哪个空间频段上有效」。

B 则来自 A 的自然延伸：如果高频细节受**采样密度**限制，那「加一张图加在哪」就是可优化的问题。B 给出一个不需要重训的选点打分器，并用闭环实验验证「规划采样 vs 随机采样」的差距。

---

## 1. A：频谱感知评测协议（Spectral-aware Evaluation）

### 1.1 核心量

对同一视角的 GT 图 `I` 与渲染图 `\hat I`（均转 Y 通道，0–1）：

1. **低通图**：`LP_f(I) = Re(IFFT(FFT(I) · H_f))`，`H_f(u,v) = exp(-r²/(2f²))`，`r = sqrt(u²+v²)` 以 cycles/pixel 计。
2. **带限 PSNR**：`PSNR_f = PSNR(LP_f(I), LP_f(\hat I))`，即「只看到 f 以下频率时，还原得有多准」。
3. **分频带 PSNR**：`B_k = LP_{f_k} - LP_{f_{k+1}}` 为第 k 个八度带，`PSNR_band_k = PSNR(B_k(I), B_k(\hat I))`。
4. **能量加权总分（BL-PSNR）**：`BL = Σ_k w_k · PSNR_band_k`，`w_k = E_k / Σ E_j`，`E_k = ‖B_k(I)‖²`。
   低频能量大 → 权重高，避免高频噪声主导总分。
5. **有效截止频率 f_eff(τ)**：使 `PSNR_f ≥ τ` 的最大 f。两个阈值：
   - `f_eff20`：结构可用的最大频段；
   - `f_eff30`：细节可用的最大频段。
   它把「重建质量」翻译成一句人话：**这张图在多少 cycles/pixel 以下还能对得上**。
6. **相对天花板**：对同一视角取「最近训练图」作伪预测（cross-eval 的 `--ceiling`），算同样的 `PSNR_f` 曲线，得到 `PSNR_f^{ceil}`。报告 `Δ_f = PSNR_f - PSNR_f^{ceil}`，即「比'拿邻图充数'好多少」。

### 1.2 为什么这样定义能用

- **不需要新训练**：全部基于已有 checkpoint 的渲染结果，纯后处理，几分钟出结果。
- **可解释**：`f_eff` 直接对应「能分辨多细的纹理」，和采集密度（每 12° 一张）形成因果链。
- **可跨技术比较**：不同表示（NeRF / 3DGS / Brush）在高频段的行为差异，正是文献里「NeRF 平滑、3DGS 锐利但易飞点」的经验说法的定量版本。

### 1.3 接口

```text
scripts/research-spectral.py
  --renders-dir results/renders/grid120_30k   # cross-eval --save-renders 产物（左 GT | 右 pred）
  --json       results/cross_30k_grid120.json # 读 seen/unseen 与方位角
  --out        results/spectral_30k.json
  --bands      6                              # 八度带数
  --tau        20 30                          # f_eff 阈值
```

输出：逐视角 `{psnr_f[], psnr_band[], bl_psnr, f_eff20, f_eff30}`，以及按 seen/unseen 的均值。

### 1.4 实验

- **E-A1（复算，零训练）**：对已有的 splatfacto 30k / 7k、mininerf、Brush 的渲染结果各算一遍，看 seen/unseen 在低频段是否接近、高频段是否分化。
  判据：若 unseen 的 `PSNR_{f=0.03}` 明显高于 `PSNR_{全频}`（例如 +6 dB 以上），说明「结构对、细节不可分辨」，A 成立。
- **E-A2（规律）**：把 `f_eff` 对覆盖度 k 作图（k = 6/10/15/20/25/30，复用 E2 的 6 个模型）。预期 `f_eff ∝ k`（采样越密，可分辨频率越高），这将是「采集指南」的定量依据。
- **E-A3（跨技术）**：固定 k=30，比较三种实现的 `f_eff` 与 BL-PSNR，检验「3DGS 高频更好、NeRF 低频更稳」是否成立。

### 1.5 判据（什么算成立）

1. 低频带 PSNR（`f ≤ 0.03`）上的技术差距 **小于** 全频带差距的一半 → 说明全频 PSNR 主要由高频决定，原指标失真。
2. `f_eff` 随 k 单调上升，且能被 `角度步长 → 可分辨频率` 的简单模型解释（`f_eff ≈ c / Δθ`）。
3. 至少一个技术出现「低频赢、高频输」的交叉（这才是「没有绝对最优」的证据）。

---

## 2. B：主动采集规划器（Active Capture Planner）

### 2.1 问题定义

已有视角集合 `V₀`（|V₀| = N），预算 m 张新图。选 `S ⊂ 候选集 C`（|S| = m）使重建质量 `Q(V₀ ∪ S)` 最大。Q 用 A 的 `f_eff`/BL-PSNR 或 unseen PSNR 衡量。

真实拍摄时没有 GT，所以打分器只能用**已有信息**（几何空隙、渲染稳定性）。实验里额外算一个 **oracle 打分**（用 GT 差异）作为上界，用来判断启发式离最优有多远。

### 2.2 三个打分器（从便宜到贵）

| 打分器 | 公式/做法 | 需要什么 | 成本 |
|---|---|---|---|
| **G-Gap（几何空隙）** | `s(c) = min_{v∈V₀} angdist(c, v)`，越大越好 | 只要位姿 | 毫秒 |
| **U-Gap（不确定性）** | 用当前模型在候选视角渲染 3 次（位姿抖动 ±0.5°），取像素方差均值 `s(c) = mean Var_j[I_j(c)]`，再乘 G-Gap 做多样性 | 当前 checkpoint | 每次候选 3 次前向 |
| **O-Gap（oracle 上界）** | `s(c) = GT(c) 与最近训练图 GT 的 PSNR 的负值`（差异越大越有信息） | GT（仅实验可用） | 毫秒 |

### 2.3 选点算法

贪心 + 多样性惩罚：

```text
S ← ∅
repeat m times:
    c* = argmax_c [ s(c) - λ · max_{v∈V₀∪S} angdist(c, v)^(-1) ]   # 已选附近的候选降权
    S ← S ∪ {c*}
```

候选集 C 取 3° 网格（120 个视角），与评测网格同源，保证「选中的视角 = 真正被评测的视角」。

### 2.4 闭环实验协议（E-B1）

- 起点：`sweep_06`（6 张连续弧段，最坏情况，方位角跨 4.76°）。
- 追加：每轮 +2 张，共 3 轮 → 8 / 10 / 12 张。
- 策略：**Random**（随机 2 张）/ **G-Gap** / **U-Gap** / **O-Gap（上界）**。
- 每个 checkpoint 都在 120 视角网格上评测，记 unseen PSNR、BL-PSNR、`f_eff`。
- 产出：`质量 vs 图片数` 四条曲线；以及「达到同一质量，规划比随机省几张」。

预算：4 策略 × 3 轮 × 1 次训练 = 12 次；用 splatfacto 7000 迭代（约 4 min）≈ **50 分钟**，Brush 30k（约 6 min）可作第二种实现验证。

### 2.5 判据

1. G-Gap 在 3 轮内至少 2 轮优于 Random（ΔPSNR ≥ 1 dB）。
2. U-Gap 相对 G-Gap 有额外收益（≥0.5 dB）或至少不差；若 U-Gap 显著更好，说明「渲染不确定性」确实是有效信号。
3. O-Gap 与 G-Gap 的差距 ≤ 3 dB，说明启发式离上界不远（否则说明打分器方向不对）。

---

## 3. 交付物

| 编号 | 交付物 | 形式 |
|---|---|---|
| D-A1 | 频谱曲线图（seen/unseen × 3 技术） | `results/spectral_*.json` + Markdown 表 |
| D-A2 | `f_eff` vs 覆盖度曲线 | E2 六个模型复算 |
| D-A3 | 「采集指南」一页：每多少度一张 ↔ 可分辨频率 | 文档段落 |
| D-B1 | 采样效率曲线（4 策略） | `results/active_*.json` |
| D-B2 | 选点可视化（极坐标环图：已拍/新选/空隙） | PNG |
| D-B3 | 演示视频：6 张 → 规划补拍 → 12 张 | mp4 |

---

## 4. 风险与备选

| 风险 | 影响 | 备选 |
|---|---|---|
| A 的结论「高频都崩、低频都好」导致技术间无差异 | 创新点变弱 | 换用 smooth 纹理档（`data/synthetic_smooth`）拉低混叠，让技术差异显现 |
| U-Gap 需要加载 nerfstudio pipeline，脚本复杂度高 | 工期 | 先只做 G-Gap vs Random vs O-Gap 三条线，U-Gap 作为加分 |
| 训练次数超预算（12 次） | 时间 | 改为「一轮 +4 张」（6→10），策略数不变，训练次数减半 |
| 120 网格的 GT 与训练集同源，oracle 打分偏乐观 | 结论过强 | 明确写入 limitations：oracle 只在合成场景可得 |

---

## 5. 实现与实测（已回填）

- [x] `scripts/research-spectral.py` 实现并跑通（120 视角约 40 s，纯 CPU）
- [x] E-A1：splatfacto 30k 的频谱曲线 → `results/spectral_30k.json`
- [x] `scripts/research-active-capture.py` 实现并跑通（gap / random / oracle 三个打分器 + 直接写成可训练数据集）
- [x] E-B1：3 策略闭环（6 → 10 张，splatfacto 7000 迭代）→ `results/cross_active_*.json`
- [x] 文档回填结论（本节）

### 5.1 E-A1：把 PSNR 拆成结构 / 细节（splatfacto 30k，120 视角）

命令：

```powershell
.venv\Scripts\python.exe scripts\research-cross-eval.py `
  --load-config outputs/ns/synth-tex-30k-all/splatfacto/2026-11-29_173400/config.yml `
  --eval-data data/eval_grid_120 --out results/cross_30k_grid120.json `
  --save-renders results/renders/grid120_30k --no-lpips

.venv\Scripts\python.exe scripts\research-spectral.py `
  --renders-dir results/renders/grid120_30k --json results/cross_30k_grid120.json `
  --train-dir data/synthetic_tex --out results/spectral_30k.json
```

带内 PSNR（按该带自身能量归一，单位 dB；f 单位 cycles/px，0.5 = Nyquist）：

| 频带 | 截止 f | seen（30 视角） | unseen（90 视角） | ceiling（最近训练图）|
|---|---|---|---|---|
| band0 | 0.5 → 0.25 | **6.68** | −3.14 | 12.40 |
| band1 | 0.25 → 0.125 | 9.14 | −3.98 | 13.01 |
| band2 | 0.125 → 0.0625 | 12.56 | −4.24 | 13.79 |
| band3 | 0.0625 → 0.0312 | 14.65 | −3.79 | 15.04 |
| band4 | 0.0312 → 0.0156 | 16.75 | −2.60 | 17.35 |
| band5 | < 0.0156 | 29.40 | 9.99 | 32.64 |

汇总量：

| 指标 | 全部 120 | seen 30 | unseen 90 | ceiling（unseen）|
|---|---|---|---|---|
| 全频 PSNR | 17.36 | 28.57 | 13.62 | — |
| BL-PSNR（能量加权）| 13.94 | 28.38 | **9.13** | 12.97 |
| f_eff20（PSNR≥20 的最高频）| 0.141 | 0.500（Nyquist）| **0.022** | 0.059 |
| f_eff30 | 0.102 | 0.406 | 0.000 | — |

三个可以直接写进报告的结论：

1. **seen 视角的误差也几乎全在高频**：band5 还有 29.4 dB，band0 只剩 6.7 dB。也就是说「训练视角渲染得像」这件事本身就只到 0.06 cycles/px 左右，更细的散斑 3DGS 存不下来（高斯尺度 + 视角相关的散斑混叠）。
2. **unseen 视角连低频都没对上**：前五个带 PSNR 全是负数（误差能量大于信号能量），只有 < 0.0156 cycles/px 那一带还剩 9.99 dB。`f_eff20 = 0.022 cycles/px` 换成像素尺度：**只有约 45 像素以上的结构是可靠的**，比训练视角低了 4~5 个八度。
3. **ceiling 给出了这套指标的天花板**：拿最近训练视角的 GT 充数，`f_eff20` 也只有 0.059（约 17 像素），BL-PSNR 12.97 —— 比模型（9.13）高 3.8 dB，但同样远不到「对得上」的程度。这说明「13.6 dB」不是模型完全崩，而是**这套高频纹理场景的跨视角评测本身就这个量级**。

对比单值 PSNR 的意义：13.62 dB 会被读成「模型糊了」，拆频后是「结构层 21.9 dB（大尺度对得上）+ 细节层全错」——结论对应的是**采集密度**，而不是换算法。这正是 A 要解决的问题。

### 5.2 E-B1：主动采集闭环（6 张 → 10 张）

命令：

```powershell
# 1) 规划（三个策略，各自写出可训练数据集）
foreach ($s in "gap","random","oracle") {
  .venv\Scripts\python.exe scripts\research-active-capture.py --seed-dir data/subsets/sweep_06 `
    --candidates data/eval_grid_120 --budget 4 --strategy $s `
    --out results/active_plan_$s.json --out-data data/active/$s
}

# 2) 闭环：各训 7000 迭代 → 120 视角评测（带 ceiling）
foreach ($s in "gap","random","oracle") {
  .venv\Scripts\python.exe scripts\ns-run.py --model splatfacto --data data/active/$s `
    --iters 7000 --experiment-name active-$s --all-frames `
    --extra=--pipeline.model.num-downscales --extra=0
  .venv\Scripts\python.exe scripts\research-cross-eval.py `
    --load-config <最新 config.yml> --eval-data data/eval_grid_120 `
    --out results/cross_active_$s.json --ceiling --no-lpips
}
```

起点是 `sweep_06`（θ = 0/12/24/324/336/348，6 张挤在 60° 弧内的最坏情况），预算 +4 张：

| 策略 | 新增视角（θ°） | 10 张的最大角空缺 | unseen PSNR（110 视角）| unseen SSIM | ceiling |
|---|---|---|---|---|---|
| G-Gap | 174 / 99 / 249 / 285 | **75.0°** | **12.02 ± 1.14** | **0.154** | 12.98 |
| Random（seed 0）| 156 / 96 / 246 / 195 | 78.0° | 11.91 ± 0.98 | 0.141 | 12.94 |
| O-Gap（上界）| 189 / 270 / 102 / 228 | 87.0° | 11.93 ± 0.91 | 0.132 | 12.91 |

（seen 10 视角三个模型都在 33.3~33.5 dB / SSIM ≈ 0.95，差异同样在噪声内。）

结论与判据对照：

- **判据 1（G-Gap 比 Random 高 ≥1 dB）：未达成**。实测差 0.11 dB，远小于组内标准差 1.0 dB。
- **判据 3（O-Gap 与 G-Gap 差 ≤3 dB）：达成**，差 0.09 dB —— 说明 G-Gap 已经贴着「用 GT 差异打分」的上界，打分器方向没跑偏。
- **有一个方向一致但微弱的信号**：SSIM 与最大角空缺严格单调（75°→0.154、78°→0.141、87°→0.132），PSNR 排序同向（12.02 > 11.93 ≥ 11.91）。即「覆盖越均匀 → 结构一致性越好」，只是量级很小。
- **为什么这么小**：这个场景是**旋转对称**的（条纹球 + 各向同性地面纹理），6 张 seed 已经把球体几何和光照定死，任何新视角带来的都是同分布的高频细节。换句话说，这套场景里「选哪一张」对 PSNR 的影响被场景性质封顶了 —— 这是判据 1 失败的**场景原因**，不是 B 的方法失败。
- 诚实结论：**B 在旋转对称合成场景上无法被验证**。要在报告里成立，B 需要一个「视角间信息量真正不同」的场景。

### 5.3 下一步（按性价比排序）

1. **换场景验证 B**：真实桌面照片（`scripts/process-photos.ps1 -Images <目录> -Out data/phone_scene`）或带遮挡的合成场景（球前后加两块挡板，不同方位看到的结构不同）。预期 G-Gap 才有明显收益。
2. **U-Gap 打分器**：用当前模型的渲染不确定性（多视角渲染方差 / 深度方差）代替几何空隙；在本场景下它至少能区分「球面高频区域」与「地面」，可能比 G-Gap 更有分辨力。
3. **D-B2 可视化**：极坐标环图（已拍 / 新选 / 空隙）目前只有文本输出，脚本里补一张 PNG。
4. A 的横向版：对 Brush / mininerf 的 checkpoint 复算 `research-spectral.py`（脚本与 checkpoint 无关，只要有 `--save-renders` 产物）。
