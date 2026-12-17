# GenFP 架构八段核对与解析参照统一口径

- **日期**：2026-12-07
- **核心叙事**：**GenFP 是统一理论框架，我们在其下设计神经模型，学习更有效的资源适应与交换规则。**

---

## 1. 四类解析参照的清晰边界

| 对象 | 实际代码机制 | 定位与对照用途 |
|---|---|---|
| **历史解析 GenFP** | 线性侧：固定点目标与阻尼迭代；水网侧（`run_nonlinear_gen_physarum_fp`）：归一化驱动、EMA、退火、限幅与投影。 | 历史强解析基线（保留作外部参照，**不是**当前神经头零初始化恢复的对象）。 |
| **历史调优 GenFP** | 在旧解析算法上选择整体倍率。 | 曾胜过当时学习倍率模型的强参照。 |
| **当前 `Unit` / `Fixed(c)`** | 统一材料坐标 `MaterialCoordinates`、盒约束熵子问题 `material_mirror_step`、共同回溯 `run_genfp`，固定响应 $s_e \equiv 1$ 或 $c$。 | **倍率型神经模型（`Dyn7`）的精确零初始化恢复点**；用于分离「学习带来的增益」。 |
| **`Exchange-Ref (alpha_0)`** | 固定全局参考池 $w_{ij}=\alpha_0 x_i x_j$ 与盒约束成对通量变分子问题 `material_exchange_step`、共同回溯 `run_exchange_genfp`。 | **交换型神经模型（`ExchGNN`）的精确零初始化恢复点**；用于分离「换算子的变化」与「学习带来的变化」。 |

> 后续一切对照严格区分两件事：**换算子带来的变化**（如 `Exchange-Ref` vs `Fixed`、`span` vs 有界稳健步幅）与**学习带来的变化**（如 `Dyn7` vs `Fixed`、`ExchGNN` vs `Exchange-Ref`）。

---

## 2. 八段数据流逐段源码核对

共同数据流：**任务与材料坐标 → 物理解算和边际收益 → 状态与历史观察 → 神经响应 → 受约束候选 → 步幅和接受 → 服务交付 → 训练。**

| 段号与模块 | 当前源码入口与实现 | 已核实的关键事实与潜在瓶颈 |
|---|---|---|
| **1. 材料坐标** | [material_coordinates.py](../../src/material_coordinates.py) | 统一定义 $x_e = c\,L_e d_e^\gamma / B$、预算 $\sum x_e = 1$ 与连续盒界 $[\ell_e, u_e]$，无分域硬编码，保持边权连续。 |
| **2. 物理适配器** | [transport_feedback.py](../../src/transport_feedback.py)、[hanoi_hydraulics.py](../../src/hanoi_hydraulics.py) | 仅保留各域方程与求解器，输出同义边际收益 $g^+$（及线性 `absolute_floor` 折点处单侧 $g^- \ge g^+$）。**已源码核实**：水网水头惩罚采用 `smooth_tau = 0.25` 的 Softplus 平方惩罚（`compute_head_penalty`），目标处处 $C^\infty$ 光滑，故「`nom_max_deficit == 0`」**不是**非光滑折点；真实状态需看带符号压力余量 `nom_min_pressure - h_min` 与局部曲率。 |
| **3. 观察与历史** | `_universal_dynamics_features` ([genfp_factorized.py](../../src/genfp_factorized.py)) | 7 通道严格置换/padding/尺度不变：`abundance`、`box_pos`、`norm_g`、`delta_g`、`weighted_drive`（$\operatorname{asinh}((g-\nu_x)/\mathrm{rms}_x)$）、`ema_drive`、`prev_log_dx`。**压缩/缺失项**：(a) 不含任何服务约束/压力余量或回溯历史信号（如上一轮被拒次数或 `eta_acc / eta0`），无法直接区分水网难例是距压力边界近还是纯耗散区；(b) `norm_g` 与 `weighted_drive` 均按整图尺度归一化，掩盖了极端单边梯度的绝对曲率变化。 |
| **4. 神经响应** | [genfp_factorized.py](../../src/genfp_factorized.py)、[genfp_exchange.py](../../src/genfp_exchange.py) | `Dyn7` 学逐边相对响应 $r_e = \exp(\text{centered}(\tanh z_e))$（内点小步极限下等价于因子化交换强度 $w_{ij}\propto r_i x_i \cdot r_j x_j / \sum r_k x_k$）；`ExchGNN v2` 在此基础上增加线图边对局部调制 $z_{ij}$。**冻结定位已发现**：`ExchGNN v2` 中未按 $x$-加权守恒归一化的 $s_i$ 导致有效全局电导 $(\sum x_i e^{s_i})^2$ 膨胀，贡献了 `94%` 的额外密集试探与稀疏组失分。 |
| **5. 受约束候选** | [material_update.py](../../src/material_update.py)、[genfp_exchange.py](../../src/genfp_exchange.py) | 结构性保证 $\sum y_e = 1$、$\ell_e \le y_e \le u_e$ 与边界释放。**已修复一致性问题**：`material_exchange_step` 此前对单侧收益取中点，现已改为严格 Fenchel 对偶方向子问题（`_solve_exchange_qp_kink_1d`），补齐中点失效反例与跨折点 `gradcheck`（Gate E7，CPU/CUDA 全绿通过）。 |
| **6. 步幅和接受** | [genfp_rollout.py](../../src/genfp_rollout.py) | 公共初试步长 $\eta_0 = \text{initial\_scale} / (\max g - \min g)$，按 `shrink=0.5`、`armijo=1e-4`、`max_trials=12` 回溯接受。极差 `span = max - min` 易被单条极值边压扁（水网正在做冻结诊断与有界稳健尺度干预）。 |
| **7. 服务交付** | [genfp_rollout.py](../../src/genfp_rollout.py)、[eval_genfp_factorized_water_main.py](../../experiments/eval_genfp_factorized_water_main.py) | 严格分别报告末态 `last` 与沿途最佳已核验达标解 `best_service`（水网容差 `1e-4 m`），互不混报。 |
| **8. 训练层（独立待查项）** | [run_genfp_factorized.py](../../experiments/run_genfp_factorized.py)、[run_genfp_factorized_water.py](../../experiments/run_genfp_factorized_water.py) | 终态目标 `terminal_objective(last) / ref + var_reg * reg`，固定反馈 $g$ 与接受分支（隐式截断梯度，不穿回物理解算器）；水网选模已收口为 `feas_norm`，但训练目标仍只监督末态 `last` 而非服务交付一致性（列为独立待查项，待步幅与交换通道定位后再单因素排查）。 |
