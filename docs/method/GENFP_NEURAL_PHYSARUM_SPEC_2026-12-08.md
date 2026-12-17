# Neural Physarum（GenFP 2.0）定稿规格：物理状态驱动的神经材料适应律

**日期**：2026-12-08  
**状态**：2026-12-08 批准的 Phase 0/Phase 1 实现规格（当时标记为定稿；供按阶段实现）  
**分支与保护红线**：在 `.worktrees/phase2`（`phase2/sndlib-transfer`）下新增独立模块开发；**根 `master` 保持 100% 干净**；旧 `Dyn7` / `Exchange V2.1` / `active_cap8` 代码、权重与归档结果原样保留，不得破坏或覆盖。

**状态澄清（2026-12-09）**：这里的“定稿”指当时的实现规格已经锁定，不代表研究问题、理论推导与论文主张已最终闭合。当前总研究问题以[结构生长研究对齐](../theory/GENFP_STRUCTURE_GROWTH_RESEARCH_ALIGNMENT_2026-12-09.md)为准；本规格仍是已实现 Phase 0/1 的阶段性模型设计和执行边界，不单独授权新的训练或模型改造。

> **目标范围更新（2026-12-09）**：本规格实现的是固定候选支持上的边材料动作；图的节点与候选连接不随 rollout 生成或消失，也没有外部资源摄入/维护状态。因此它是新目标下的阶段性控制器，不是最终结构生长模型。后续架构以[结构生长研究对齐](../theory/GENFP_STRUCTURE_GROWTH_RESEARCH_ALIGNMENT_2026-12-09.md)为准，历史 Phase 0/1 结果继续按原协议引用。

---

## 1. 核心思想与架构红线

**回归 GenFP 的仿生核心思想**：
> **物理场负责输运与全局耦合，神经网络就是局部材料适应律，任务目标只出现在训练与评分中。**

旧形式化（`Dyn7` / `Exchange V2.1`）把仿生思想翻译成了「带对角预条件器的精确梯度镜像下降」，导致 95% 决策权在解析优化器手里，且推理期被迫依赖目标伴随梯度 $g = -\nabla_x \widehat J$ 与大量数值补丁。本版彻底重置为**以早期 [neural_physarum.py](../../src/neural_physarum.py#L167) 为起点、用 Twin-Rung 补齐扰动物理观察盲点、统一接入两域材料坐标与一阶可微物理求解器的神经适应律**。

### 绝对红线（新模块中禁止出现）
- **禁止**在推理/前向适应律中输入任何目标伴随梯度 $g = -\nabla_x \widehat J$、任务目标权重（如 $\lambda_{\text{fail}}$、$\gamma$ 惩罚系数）或域 ID / 节点绝对编号。
- **禁止**引入 `c*` 扫参、`span` / `active_cap8` 初试步幅公式、Armijo 逐步回溯与接受判据、`var_reg`（把神经输出往常数拉回的正则）、FISTA 活跃集求解器。
- **禁止**维护与盒界耦合的独立累积潜变量 $z^{t+1} = z^t + a^t$（避免贴界饱和死锁，见 §3）。

---

## 2. 闭环动力学与三模块极简结构

新模型在严格材料可行集 $\mathcal X_k = \{x:\ \mathbf 1^\top x = 1,\ \ell_{k,e} \le x_e \le u_{k,e}\}$ 上展开 $T$ 步（主对比 $T=15$，同步记录 $T=5, 10$ 曲线），每步精确对应 1 次物理前向状态评估：

```text
当前连续材料份额 x^t ∈ X_k
  ──▶ 前向物理状态求解（无目标梯度、无伴随）──▶ 边物理观测 o_edge^t + 节点物理观测 o_node^t
  ──▶ 共享 2 层边-点-边 GNN + 边 GRU 跨步记忆 h^t ──▶ 直接输出每条边的生长/萎缩动作 a^t
  ──▶ BoxSoftmax 材料竞争层：x^{t+1} = BoxSoftmax_X(log x^t + a^t)
  ──▶ 进入下一步物理反馈（t = 0 .. T-1）
```

### 2.1 数学表达
$$
(a^t,\ h^{t+1}) = F_\theta\!\left(G,\ o_{\text{edge}}^t,\ o_{\text{node}}^t,\ h^t\right),\qquad
x^{t+1} = \mathrm{BoxSoftmax}_{\mathcal X_k}\!\left(\log x^t + a^t\right),
$$
其中 $\mathrm{BoxSoftmax}_{\mathcal X_k}(z)$ 定义为唯一满足预算守恒的盒界指数竞争映射：
$$
\mathrm{BoxSoftmax}_{\mathcal X_k}(z)_e = \mathrm{clip}\!\left(\exp(z_e - \nu),\ \ell_{k,e},\ u_{k,e}\right),\qquad \sum_{e \in E_{\text{valid}}} x_e = 1.
$$

- **为什么去掉独立潜变量 `z`、改用 $\log x^t + a^t$？**
  - 白龙饱和反例：若用 $z^{t+1}=z^t+a^t$，在盒界 `[0.1, 0.9]` 下潜变量累积到 `(20, 0)` 后，连续 8 步输出反向动作 `(-1, +1)` 仍贴死 `(0.9, 0.1)` 且局部梯度为零。
  - 改从当前真实状态 $\log x^t$ 出发、由**边 GRU 独占全部跨步记忆**后：每步输出均能立即释放贴界边；同时从任意正份额 $x^t$ 出发，取 $a_e = \log(y_e / x_e^t)$ 即可一步表达任意正目标分布 $y \in \mathcal X_k$，严格预算不限制非梯度探索或跨盆地跳跃。
  - 每步物理均在正式预算 $B_k$ 下求得，彻底避免水网「演化期超预算致盲、末态投影爆欠压」的问题（温和超预算包络留作后续机制实验，首版不引入）。
- **动作安全界**：$a_e^t = a_{\max} \tanh(\tilde a_e^t)$，首版取 $a_{\max} = 3.0$（单步允许 $e^{\pm 3} \approx 20\times$ 跨度，足以跨越线性与水网全盒界区间，仅防初始随机权重下 $\exp(50)$ 数值溢出），末层权重零初始化（或 $10^{-3}$ 小初始化）使第 0 轮平稳起步。

---

## 3. 两域统一的纯物理状态观测（无目标梯度、跨规模无量纲）

所有输入均由当前物理状态 $(x^t, q^{(0)}, \Delta h^{(0)}, h^{(0)})$ 与物理切线转移阻抗算得，**不含任何目标公式与伴随梯度**，且对节点重编号、边重排、端点翻转严格等变/不变，padding 边与节点严格清零。

### 3.1 边观测 $o_{\text{edge}}^t$（分 Rung 渐进接入）

1. **基础材料与常态输运通道（Rung 1：`NP-State`）**：
   - 材料坐标状态（2 维）：相对材料份额 $\log\!\big(x_e^t / \bar x^t\big)$、盒界归一化位置 $\frac{x_e^t - \ell_{k,e}}{\max(u_{k,e}-\ell_{k,e}, \epsilon)} \in [0, 1]$。
   - 常态物理输运（3 维，全图均值对数归一化，跨规模不变）：
     - 相对流量 $\log\!\big((|q_e^{(0)}|+\epsilon)/(\mathrm{mean}_j |q_j^{(0)}|+\epsilon)\big)$；
     - 相对势差/水头损失 $\log\!\big((|\Delta h_e^{(0)}|+\epsilon)/(\mathrm{mean}_j |\Delta h_j^{(0)}|+\epsilon)\big)$；
     - **单位材料物理耗散率**（仿生核心刺激，两域完全同义）：
       $$
       \rho_e^{(0)} = \log\!\left(\frac{|q_e^{(0)}\Delta h_e^{(0)}|/x_e^t + \epsilon}{\mathrm{mean}_j\big(|q_j^{(0)}\Delta h_j^{(0)}|/x_j^t + \epsilon\big)}\right).
       $$
     *(多工况场景 $K>1$ 时，先在场景维取均方根/均值，再做图内对数归一化。)*

2. **他边扰动物理响应通道（Rung 2：`NP-Perturb`，直接回应 Twin-Rung 观察盲点）**：
   - **两域统一的一阶物理切线转移阻抗计算（每步只需 1 次常态前向物理求解！）**：
     - 线性网：切线电导 $w_e = D_e / L_e$，切线阵 $J = A_{\text{free}}^\top \mathrm{diag}(w) A_{\text{free}}$（即 Kirchhoff 拉普拉斯，转移阻抗公式与原 N-1 物理完全精确一致）；
     - 水网：在常态 GGA 平衡点 $(H^{(0)}, Q^{(0)})$ 直接由当前 $(Q^{(0)}, d)$ 构造可微切线电导 $w_e = g_{\text{tan},e}(Q^{(0)}, d)$ 与 SPD 切线阵 $J = A_{\text{user}}^\top \mathrm{diag}(w) A_{\text{user}}$，一次 `torch.linalg.solve` 得边对转移矩阵 $C_{ef} = b_e^\top J^{-1} b_f$ 与自杠杆率 $\ell_e^{\text{tan}} = w_e C_{ee} \in [0, 1)$。
     - 对所有有效非桥边 $f$（$1 - \ell_f^{\text{tan}} > \tau_{\text{bridge}}$），当他边 $f$ 失效/大幅缩径时，本边 $e \ne f$ 的一阶物理重分配流量为：
       $$
       q_e^{(-f)} = q_e^{(0)} + \frac{w_e C_{ef}}{1 - \ell_f^{\text{tan}}}\, q_f^{(0)}.
       $$
     - *说明*：线性网中该式即精确 N-1 物理流量；水网中该式为一阶物理扰动流量响应，**把每步水网前向求解量从 $1+M_{\text{nb}}$ 次降到 1 次**（Balerma 454 管也可秒级前向），同时训练/评测评分仍严格使用 100% 精确的全非线性 N-1 目标函数；后续可单列「全非线性 N-1 观测 vs 切线扰动观测」水网消融。
   - 汇总为 **4 个纯物理、无量纲边通道**（在 Twin-Rung 上可直接区分两条局部同构边）：
     - 自杠杆率 $\ell_e^{\text{tan}}$ 与对数冗余度 $\log\!\big(\max(1 - \ell_e^{\text{tan}}, 10^{-4})\big)$（反映本边是否拓扑瓶颈/桥）；
     - **他边故障均方根流量激增比**：$\log\!\left(\frac{\mathrm{rms}_{f \ne e} |q_e^{(-f)}| + \epsilon}{|q_e^{(0)}| + \epsilon}\right)$；
     - **他边故障峰值流量激增比**：$\log\!\left(\frac{\max_{f \ne e} |q_e^{(-f)}| + \epsilon}{|q_e^{(0)}| + \epsilon}\right)$；
     - **他边故障单位材料均方耗散率**（图内对数归一化）：基于 $\mathrm{mean}_{f\ne e}\big(|q_e^{(-f)}|^2 / (w_e x_e^t)\big)$ 经图均值对数归一化。

### 3.2 节点观测 $o_{\text{node}}^t$（Rung 3：`NP-GNN-GRU` 直接入节点，不压成边极值）
- **节点服务余量（2 维）**：
  - 水网：用户节点归一化压力余量 $m_v = (h_v^{(0)} - h_{\min,v}) / H_{\text{ref}}$（$H_{\text{ref}}$ 取任务边界水头尺度如 `max(h_res - h_min)`，无调参），经平滑压缩输出 $\mathrm{asinh}(m_v)$ 与欠压强度 $\mathrm{softplus}(-m_v)$；水库节点置 `0` 并附水库/边界标记或由余量自然区分（须满足跨图尺度不变）。
  - 线性网：无硬节点压力门槛，两通道统一为 `0`。
- **节点归一化需求/注入幅值（1 维）**：$\log\!\big((|b_v|+\epsilon)/(\mathrm{mean}_u |b_u|+\epsilon)\big)$（纯物理边界条件，无绝对节点编号）。

---

## 4. 神经适应律网络架构（`NP-GNN-GRU`）

- **边输入编码**：$e_e^{(0)} = \mathrm{MLP}_{\text{edge}}(o_{\text{edge},e}^t) \in \mathbb R^d$（建议首版宽度 $d = 32$）。
- **节点输入编码**：$v_u^{(0)} = \mathrm{MLP}_{\text{node}}(o_{\text{node},u}^t) \in \mathbb R^d$。
- **2 层边-点-边局部消息传递**（严格掩码、端点对称、无向边翻转不变）：
  - 每层先将有效入射边特征经掩码均值+最大值（或均值）聚合更新节点表示 $v_u^{(\ell)}$；
  - 再用两端节点的对称组合 $\big(\tfrac{1}{2}(v_u^{(\ell)} + v_v^{(\ell)}),\ |v_u^{(\ell)} - v_v^{(\ell)}|\big)$ 与当前边表示残差更新 $e_e^{(\ell)}$。
  - 使水网下游欠压信号沿真实拓扑逆向传播至上游干管，并让线性网感知局部环路/并联竞争。
- **跨步边记忆（GRU）**：
  - $h_e^{t+1} = \mathrm{GRUCell}\big(e_e^{(2)},\ h_e^t\big)$（$h_e^0 = \mathbf 0$，padding 边恒为 $\mathbf 0$）。
- **直接动作读出**：
  - $a_e^t = a_{\max} \tanh\!\big(W_{\text{out}} h_e^{t+1} + b_{\text{out}}\big)$（零/微初始化），输入 `BoxSoftmax_X(log x^t + a^t)`。

---

## 5. 统一端到端可微物理训练设计

### 5.1 完整一阶物理反传（两域统一主线，`detach(o)` 作显式对照）
- **核心优势**：因不再输入目标梯度 $g(D)$，展开训练只需**物理状态一阶导 $\partial o / \partial D$**，不碰二阶目标 Hessian：
  - **线性网**：PyTorch 原生自动微分穿过 `solve_kirchhoff`（`torch.linalg.solve`）及切线转移矩阵 $C_{ef}$。
  - **水网**：直接复用 [hanoi_hydraulics.py](../../src/hanoi_hydraulics.py#L765) 中已验证的 `_ImplicitHazenWilliamsFn.backward` 获得可微的 $(H^{(0)}, Q^{(0)}, \Delta H^{(0)})$，再在 PyTorch autograd 内由 $(Q^{(0)}, d)$ 构造 $g_{\text{tan}}$ 与 $J$ 并求 $C_{ef}$，梯度自动穿过物理状态、GNN、GRU 与 `BoxSoftmax`。
- **对照模式**：同一代码支持 `--detach-physics-obs` 开关（仅在任务损失处反传 $\partial \widehat J / \partial x^t$，切断 $\partial o^t / \partial x^t$），作为单变量训练消融。

### 5.2 两域统一、防梯度绑架的训练损失
针对今早在水网发现的「1–2 张极难不达标图因线性比值 `J/J_unit` 梯度大 40–80× 绑架全部达标图」以及 15 步 BPTT 稳定性问题，两域采用**完全同一套无参、单调、尺度不变的多步折扣对数损失**：
$$
\mathcal L(\theta) = \sum_{t=1}^{T} w_t \,\log\!\left(\frac{\widehat J_k(x^t)}{\widehat J_k^{\text{ref}}}\right),\qquad
w_t = \frac{\rho^{T-t}}{\sum_{s=1}^T \rho^{T-s}}\quad (\rho = 0.8),
$$
其中 $\widehat J_k^{\text{ref}}$ 为冻结的 `Unit` 终态目标（仅作常数基线，不回传梯度）。
- **性质**：
  1. 任意一张图（无论是线性 `0.05`、水网达标 `3,000` 还是水网不达标 `200,000`），相对改进 `10%` 对应的损失下降严格等权（$-\log 0.9 \approx 0.105$），彻底消除不达标图梯度绑架，且不引入任何手工裁剪阈值；
  2. 多步折扣加权既提供 15 步 BPTT 深监督防梯度消失/爆炸，又天然优化 `T=5 / 10 / 15` 全程适应曲线；
  3. 配合全局梯度范数裁剪（如 `max_norm = 1.0`）与平滑对数/`asinh` 观测防奇点。
- **水网训练期全非线性目标评估频率（工程注意）**：若每步 $t=1\dots 15$ 都算完整非线性 N-1 目标耗时过高，允许在训练期仅对稀疏锚点步（如 $t \in \{5, 10, 15\}$）计算精确全非线性 $\widehat J_k(x^t)$，但前向物理状态演化仍走完整 $15$ 步可微链（此细节请在白龙审查时核对水网单 epoch 耗时后定死）。

---

## 6. 渐进式 4 级消融阶梯与公平评测协议

严格遵循**「先回答观察到什么，再回答网络结构，最后看训练反传深度」**，所有层级使用完全相同的切分、5 种子（`0–4`）、`BoxSoftmax` 读出、损失函数与评测口径：

| 阶梯 | 模型 | 检验的科学问题 |
|---|---|---|
| **Rung 0** | 经典仿生基线（绒泡菌规则 $\dot D_e \propto |Q_e|^\alpha - \mu D_e$ + 扰动流量版，接同一 `BoxSoftmax`） | 手工仿生局部律的天花板在哪里？ |
| **Rung 1** | `NP-State`（纯常态物理观测，0-hop MLP，无 GRU） | 统一坐标版早期 `NeuralPhysarum` 能走多远？暴露 Twin-Rung 盲点。 |
| **Rung 2** | `NP-Perturb`（Rung 1 + 切线转移阻抗扰动响应，仍 0-hop，无 GRU） | 纯物理扰动观测能否在不引入 $\nabla_x\widehat J$ 下补齐容错盲点？ |
| **Rung 3** | `NP-GNN-GRU`（Rung 2 + 2 层边-点-边 GNN + 节点服务余量 + 边 GRU） | 局部拓扑通讯与跨步记忆是否带来非凸跳盆地与水网压力达标净增益？ |
| **Ablation 3b** | `NP-GNN-GRU` + `--detach-physics-obs` | 穿过物理状态的一阶反传 $\partial o / \partial D$ 相对截断观测的真实贡献？ |

### 评测与验收门槛（完全沿用既定严格口径）
1. **主线优先级**：仍以现有**三组正式评测**（合成线性、真实线性零样本迁移、非线性水网）的 `T=15` 设计质量与水网达标为核心主指标，`T=5 / 10` 作为适应速度曲线补充报告。
2. **三项计算成本单列**：明确记录「适应步数 $T$」、「实际前向工况求解量（常态 + 扰动，含最终评分求解）」、「端到端 wall-clock 耗时」，直观呈现零伴随、零回溯带来的真实计算优势。
3. **双集验证防过拟合**：所有结构消融与模型选型只在现有合成回归集 + **全新冻结 i.i.d. 留出集**（`fresh_iid_48` / `fresh_iid_24`）上用二维图×种子配对 bootstrap CI95 验收；水网严格分开报告 `LAST` 与 `BEST_SERVICE` 并附 2×2 达标列联表；**真实线性网（SNDlib / IEEE / Tokyo）与 5 座真实水网在候选验证过关前绝不触碰**。
4. **旧基线对照（原样复用冻结归档）**：对比 `GenFP Unit`、`Fixed`、旧 `Dyn7`、旧 `Exchange V2.1`（同时标出各自实际消耗的前向+伴随求解量）。

---

## 7. 结构测试门槛（Phase 0，跑任何训练前 CPU + CUDA 全过）

新增独立测试文件 `tests/test_neural_physarum_v2.py`，必须全部通过 `N1–N7`：
- **N1（`BoxSoftmax` 精度、梯度与释放）**：内点、单边贴界、多边贴界下预算残差 $<10^{-12}$、盒界零违约；白龙反例 `[0.1, 0.9]` 贴界后单步反向动作立即释放；`torch.autograd.gradcheck`（`float64`）全覆盖通过。
- **N2（严格零目标梯度依赖）**：前向适应律代码路径不接收、不调用任何目标函数或伴随梯度（删掉/阻断目标计算后完整 15 步 rollout 照常运行并给出合法 $\mathcal X_k$ 份额）。
- **N3（Twin-Rung 观测分辨力）**：在归档 Twin-Rung 图上，验证 `NP-State`（Rung 1）对两条同构边输出完全相同观测，而 `NP-Perturb`（Rung 2）的纯物理扰动通道能给出明确非零差异。
- **N4（对称性与无泄漏）**：节点重编号、边重排、有向边端点翻转、padding 边/节点修改下，物理观测、GNN 读出、动作与最终材料份额严格等变/不变（误差 $<10^{-11}$）。
- **N5（线性完整可微物理 `gradcheck`）**：小图上 3 步 `NP-GNN-GRU`（含切线转移阻抗 + `BoxSoftmax`）对模型参数 $\theta$ 的梯度通过有限差分核验（确认梯度真实穿过 `solve_kirchhoff`、`C_ef` 与 `GRU`）。
- **N6（水网完整可微物理 `gradcheck`）**：小水网上 2–3 步 `NP-GNN-GRU`（复用 `_ImplicitHazenWilliamsFn` + 可微 `g_tan` / `J` 切线转移阻抗 + 节点压力余量 + `BoxSoftmax`）对模型参数 $\theta$ 的梯度通过有限差分核验，且无 NaN/Inf。
- **N7（`detach` 对照差异性）**：确认完整物理反传与 `--detach-physics-obs` 的参数梯度有明确非零差（证明 $\partial o / \partial D$ 确实在生效而非静默断图）。

---

## 8. 交白龙执行前的定向审查清单（请直接给具体技术结论，勿空泛附和）

请白龙在写代码前，先针对以下 **5 个具体技术细节**做硬核核查并给出明确修正建议，然后按 **Phase 0（`N1–N7` 结构测试）→ Phase 1（线性 4 级阶梯 MVP）→ Phase 2（水网接入与验证）** 顺序推进：

1. **水网可微切线转移阻抗的精确性与数值稳定性**：从 `_ImplicitHazenWilliamsFn` 返回的可微 `(H, Q, dH)` 出发，在 PyTorch autograd 内重构 `g_tan(Q, d)` 与 `J = A^T diag(g_tan) A` 并求 $C_{ef}$ 时，在接近零流（$|Q_e| \approx 0$、`eps_q = 1e-14`）与近桥边（$1 - \ell_f^{\text{tan}} \to 0$）处，$\partial C_{ef}/\partial Q$ 会不会出现梯度尖峰？需要怎样的光滑阈值 $\tau_{\text{bridge}}$ 与 `clamp` 才能同时通过 `N6` `gradcheck` 且训练不炸？
2. **水网多水库与线性多连通分量/单源的规范固定**：构造切线阵 $J$ 求 $C_{ef}$ 时，线性网（需固定参考节点或用伪逆/正则求解）与水网（`res_mask` 固定水头节点自动消除规范自由度）如何共享一套无奇异矩阵报错的干净实现？
3. **水网训练期全非线性 N-1 监督步点选择**：每步都算全非线性 N-1 目标 vs 仅在锚点步（如 $t \in \{5, 10, 15\}$ 或仅 $t=15$）算全非线性目标（其余步用常态或不做中间监督），在合成水网 64 图上单 epoch 耗时与 BPTT 稳定性怎么权衡？请给出实测基准或明确建议。
4. **Rung 0 经典仿生基线的公平定义**：在固定预算 `BoxSoftmax` 框架下，经典绒泡菌规则（常态版 + 扰动流量版）的精确离散更新式与极简调参口径（确保是诚实、有竞争力的强仿生基线，而不是稻草人）。
5. **模块边界与复用清单**：确认新建文件清单（如 `src/neural_physarum_v2.py`、`src/box_softmax.py`、`src/physical_observables.py`、`tests/test_neural_physarum_v2.py`、`experiments/run_neural_physarum_v2.py`）与现有代码（`src/material_coordinates.py`、`src/physics.py`、`src/hanoi_hydraulics.py`）的精确边界，确保不污染旧 `genfp_*` 路径。
