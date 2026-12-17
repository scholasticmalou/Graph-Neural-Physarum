# PhysProp 骨干升级与水网等搬动量诊断执行协议

**日期**：2026-12-10  
**状态**：Stage 0–2 已完成；Stage 2 未过闸，本版冻结，Stage 3 不启动。见[执行结果与冻结决定](../../results/GENFP_PHYSPROP_STAGE0_TO_2_2026-12-10.md)。  
**工作树 / 分支**：`.worktrees/phase2`（`phase2/sndlib-transfer`，主仓库 `master` 严禁改动）  
**配套方法规范**：[GENFP_PHYSPROP_SPEC_2026-12-10.md](../../docs/method/GENFP_PHYSPROP_SPEC_2026-12-10.md)  
**前置闭环结果**：[NEURAL_PHYSARUM_V2_WATER_CAUSAL_2026-12-10.md](../../results/NEURAL_PHYSARUM_V2_WATER_CAUSAL_2026-12-10.md) · [执行复盘](../../results/NEURAL_PHYSARUM_V2_WATER_EXECUTION_REVIEW_2026-12-10.md)

---

## 执行总原则（硬纪律）

1. **严守“零重训探针 → 结构单测 → 短配对门控 → 满预算五种子”的升级顺序**，禁止未过门控就启动十组长训。
2. **禁止在真实留出集上调参或选架构**：`SNDlib`、`IEEE`、`Tokyo` 与五座真实水网城市在 Stage 2 门控期间**绝对不碰**，只在 Stage 3 权重冻结后一次性评估。
3. **只保留唯一主线**：不恢复 `ResponseExchange / ValueExchange`、不恢复全量精确非线性 N-1 观测、不在 2-hop GNN 输出头上做局部补丁重训。
4. **每次运行必须归档**：源码/配置/数据 SHA-256 指纹、逐图逐种子结果 JSON、前向耗时与求解计数、以及明确写清“该结果改变了什么决策”。

---

## Stage 0：水网 T11–15 等搬动量（Equal-TV）零重训诊断（预计 < 10 分钟）

**目的**：承接 [执行复盘 §4](../../results/NEURAL_PHYSARUM_V2_WATER_EXECUTION_REVIEW_2026-12-10.md) 的遗留机理问题，用极低成本把现有 `gnn` 切线臂的 `+3.91%` 水网成本差拆解为“方向问题”还是“动作幅度问题”，并作为后续对比 `physprop` 的诊断基准留档。

- **输入**：直接复用 `lab:/mnt/data/Zhangxuheng/bioai_np_water_causal_20261210_GXPYb6` 中切线臂 5 个 E105 权重及同批冻结验证图（20 图 × 5 种子，**零重训**）。
- **操作**：
  1. 取切线臂 rollout 第 11–15 步中“动作前常态已达标（$\le 10^{-4}\text{ m}$）”的状态集合；
  2. 对每个状态，同时取 `NP` 实际候选 $x_{\text{NP}}$ 与同一状态下 `Fixed(0.75)` 的**首个预算可行候选** $x_{\text{Fix}}$（不使用 Armijo 线搜索挑过的解）；
  3. 用总变差 $\text{TV}(d) = \frac{1}{2}\sum_e |x_{\text{next}, e} - x_e|$ 对齐两者的实际材料搬动量：将较大位移沿各自可行线段缩放到较小的共同 TV（天然保预算和盒界；零位移单列）；
  4. 对原幅与等幅两组候选分别做离线精确水力评分，报告服务保持率、N-1 分项、常态耗散项及总目标的配对差与 95% 区间。
- **决策边界**：**仅作诊断留档，无论结果偏向方向还是幅度，均不由此触发 2-hop GNN 输出头修补重训**；完成后直接进入 Stage 1。

---

## Stage 1：`PhysProp` 实现与 5 项强制结构验收（CPU & CUDA）

按 [GENFP_PHYSPROP_SPEC_2026-12-10.md](../../docs/method/GENFP_PHYSPROP_SPEC_2026-12-10.md) 在 `src/physical_observables.py` 与 `src/neural_physarum_v2.py` 接入 `--backbone physprop` 和 `--physprop-mode full | monopole | frozen_medium`，并新增单元测试通过以下全部检查（现有 16 项回归测试必须 100% 继续通过）：

| 编号 | 测试项 | 验收门槛 |
|---|---|---|
| **P1** | **节点置换等变性** | 随机置换有效节点顺序（线性含多分量、水网含多水库），映射回原序后动作与隐态最大绝对误差 `< 1e-12`（float64）。 |
| **P2** | **边方向随机翻转不变性** | 随机翻转 50% 有效边的端点 `(u, v) -> (v, u)`（同步重跑物理态与 `observe()`），验证 `Monopole` 顺流势差与 `Dipole` 发射/读出后的最终动作最大绝对误差 `< 1e-12`（float64）。 |
| **P3** | **物理量纲缩放不变性与极端电导界** | 严格区分量纲变换与物理任务变更（因 `BoxSoftmax` 下界与 $L/\mathrm{budget}$ 成正比）：<br>① **算子级不变性**：固定隐状态 `(h_edge, h_node)`，分别将电导 $w$、流量 $Q$ 缩放 `10×`，验证 `PhysPropLayer` 输出最大误差 `< 1e-10`；<br>② **端到端单位不变性**：线性图将长度 $L$ 与预算 `budget` **同时**乘 `10`（或将需求 $q$ 乘 `10`），保持材料坐标与盒界不变，验证整步动作最大误差 `< 1e-10`；<br>③ **极端电导比检验**：构造电导比跨越 $10^8\times$ 的水网图，验证无 NaN/Inf 且严格满足最大值原理 $\|\bar u^{\text{mono}}\|_\infty \le 1$、$\|B_{\text{full}} u^{\text{dip}}\|_\infty \le 2/\kappa_{\min}$。 |
| **P4** | **物理长程选择性构造检验** | ① **8-环 + 2-跳死端支路**：在 8-环的一条边 $e^*$ 上注入单位偶极应力，**先直接验收原始势差 $|(B_{\text{full}} u^{\text{dip}})_e|$**（防止死端边因流量为零导致乘以 $\hat Q$ 后平凡归零）：验证相距 4 跳的对侧并联边原始势差显著大于仅相距 2 跳的死端支路，且死端支路原始势差随 $\kappa \to 0$ 趋近 0；随后再验收流向对齐读出 $\hat Q_e (B_{\text{full}} u^{\text{dip}})_e$；<br>② **水库供水树**：单水库 + 6 跳远端节点注入单极求救信号，验证上游供水主干 6 条边均获得同号非零原始势差与顺流势差，而旁路死端边接近 0。 |
| **P5** | **多步可微性、零目标梯度与性能核验** | ① 线性与水网 2 步 rollout 在 CPU 与 CUDA 上通过有限差分 `gradcheck`，专项验证参数 $\kappa_g$ 与**穿过演化介质 $M_g(w^t)$ 对 $D^t$ 的一阶梯度非零且准确**；同时按域核对 $\gamma_g$ 梯度：**线性域（$b_{\text{res}} \equiv 0$）应精确为零**，**水网（$b_{\text{res}} \neq 0$）应非零且与有限差分一致**；<br>② 15 步 rollout 中目标函数与伴随调用为 `0`，水网 N-1 GGA 调用为 `0`（仅 15 次常态 GGA）；<br>③ 验证 `PhysProp` 使用完整关联矩阵 `B_full`（线性参考点不进入算子、水库仅通过 $\gamma_g$ 项耦合）及填充节点/边掩码隔离（改填充值输出差 `0.0`），并记录与 `gnn` 骨干的参数量比与单步前向耗时比。 |

---

## Stage 2：短配对门控实验（2 种子 `0, 1`，同预算 1:1 对打 `gnn` vs `physprop`）

Stage 1 全部绿灯后，在 `lab` 上启动两域短配对门控（严禁触碰真实留出网）：

### 2A. 线性短配对门控（稀疏混训协议）
- **配置**：完全复用 [NEURAL_PHYSARUM_V2_PRESSURE_STABILITY_2026-12-09.md](../../results/NEURAL_PHYSARUM_V2_PRESSURE_STABILITY_2026-12-09.md) 的稀疏混训协议（192 图 = 144 密集 + 48 稀疏，35 epoch，Suite A `0.5/0.5`，有界观测，seeds `0, 1`）；
- **对照**：`--backbone gnn`（可直接复核/复用同种子指纹基线）vs `--backbone physprop --physprop-mode full`；
- **评估集**：仅用合成独立密集开发集与合成两套稀疏开发集（不评 `SNDlib / IEEE / Tokyo`）；
- **核心读数**：T5 / T15 目标差、后段单步总变差 `TV15`、每图前向耗时。

### 2B. 水网短配对门控（切线观测 + `feas_norm` 协议）
- **配置**：完全复用 [GENFP_NP_WATER_CAUSAL_GATE_2026-12-10.md](GENFP_NP_WATER_CAUSAL_GATE_2026-12-10.md) 的切线控制臂协议（同批 64/20 冻结训练验证图、105 epoch / 840 updates、保存 E35 & E105、`feas_norm` 选模，seeds `0, 1`）；
- **对照**：`--backbone gnn`（直接复用本轮切线臂 seeds `0, 1` 归档结果）vs `--backbone physprop --physprop-mode full`；
- **评估集**：冻结水网 `ID 24` 与 `OOD42 16`（不评五座真实城市）；
- **核心读数**：T5 / T10 / T15 / `BEST_SERVICE` 达标数与共同达标图相对 `Fixed(0.75)` / `gnn` 的成本差、T11–15 已达标后段失分次数与等搬动量方向对比、每图前向耗时与 GGA 调用次数。

### Stage 2 门控判定规则（停下来汇报老大与猫猫，再决定是否扩五种子）
- **明确通过（建议全量 5 种子）**：
  - 线性稀疏开发集 T15 相比 `gnn` 明显改善（且密集组不明显退化）；**且**
  - 水网 ID 与 OOD42 上，`physprop` 在不降低达标覆盖率的前提下，稳定缩小对 `Fixed(0.75)` 的成本差（目标看到 ID 逼近或优于 `+1.5%`、OOD42 优于或持平 `Fixed(0.75)`，且后段 T11–15 失分率明显低于 `gnn`），前向耗时增幅可控（`< 1.5× gnn`）。
- **部分通过（回传诊断再定）**：若仅单域明显胜出或水网出现意外尺度/训练动态问题，**立即停止扩跑**，输出逐图与尺度权重 $\kappa_g, \gamma_g$ 轨迹诊断并汇报，不擅自加正则或改目标。
- **未通过**：保留 `gnn` 归档基线，不做盲目扩种子。

---

## Stage 3：全量 5 种子主表、核心消融与外部基线（Stage 2 过门控并经老大批准后启动）

1. **五种子正式训练与真实网冻结重评**：
   - **线性**：seeds `0–4`，冻结权重一次性正式评测合成全四组 + 真实网 `SNDlib-26`、`IEEE-5`、`Tokyo`（验证真实稀疏长环是否反超 `Dyn7`）；
   - **水网**：seeds `0–4`，冻结权重一次性正式评测 `ID 24`、`OOD42 16` 及五座真实城市网（含 Balerma 454 管，单列 `LAST` 与 `BEST_SERVICE` 及 2×2 达标表）。
2. **ICML 核心机制消融表（同预算、同参数量、同协议）**：
   - `Pointwise + GRU`（无空间耦合）
   - `Topological 2-hop GNN + GRU`（静态无权拓扑 $A$）
   - `PhysProp (frozen_medium)`（固定初态介质 $w^0$，分离“结构—计算共演化”净收益）
   - `PhysProp (monopole)`（仅单极，分离“偶极长环备份”净收益）
   - `PhysProp (full)`（完整单极 + 偶极共演化主模型）
3. **P1 外部发表基线正式对照**（主模型在三组冻结后启动，按 [EXTERNAL_BASELINE_SURVEY_2026-12-09.md](../../docs/baselines/EXTERNAL_BASELINE_SURVEY_2026-12-09.md) 与 [GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md](../../docs/baselines/GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md)）：
   - `FSNet` (NeurIPS 2025)、`Go with the Flow` (ECML PKDD 2025)、`Unrolled Primal-Dual GNN` (ICASSP 2026, `arXiv:2601.17274`)、公平输入审计后的 `GraphGPS+RRWP`，以及经典解析 `Tero Physarum`（各基线先过 10 分钟保真度冒烟校验，不重训无关原生任务）。
4. **P2 可选扩展（P0 + P1 全部收口且有余量时）**：
   - 首选**在线非平稳适应 / 突发断管与需求漂移自愈演示**（1–2 天，零新物理求解器，直接呼应长期“自组织物理网络”愿景）；
   - 若仍有 ≥1 周余量，再补第三物理域（导热–辐射热网）。
