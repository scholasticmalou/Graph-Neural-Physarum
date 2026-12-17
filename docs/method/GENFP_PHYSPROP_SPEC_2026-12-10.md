# GenFP-PhysProp：演化物理媒介信号传播规范

**日期**：2026-12-10  
**状态**：本版常态流门控 PhysProp 已实现，Stage 2 未过闸，现冻结。保留规范和代码供复现；后续问题见[冻结后的设计判断](../../results/GENFP_PHYSPROP_STAGE0_TO_2_2026-12-10.md#冻结后的设计判断)。  
**工作树 / 分支**：`.worktrees/phase2`（`phase2/sndlib-transfer`，主仓库 `master` 保持不动）  
**上游依据**：
- 基础架构规范：[GENFP_NEURAL_PHYSARUM_SPEC_2026-12-08.md](GENFP_NEURAL_PHYSARUM_SPEC_2026-12-08.md)
- 理论与问题对齐：[GENFP_RESEARCH_RECONSTRUCTION_2026-12-09.md](../theory/GENFP_RESEARCH_RECONSTRUCTION_2026-12-09.md)
- 线性主线与稀疏混训结果：[NEURAL_PHYSARUM_V2_PRESSURE_STABILITY_2026-12-09.md](../../results/NEURAL_PHYSARUM_V2_PRESSURE_STABILITY_2026-12-09.md)
- 水网 N-1 因果诊断闭环：[NEURAL_PHYSARUM_V2_WATER_CAUSAL_2026-12-10.md](../../results/NEURAL_PHYSARUM_V2_WATER_CAUSAL_2026-12-10.md) · [执行复盘](../../results/NEURAL_PHYSARUM_V2_WATER_EXECUTION_REVIEW_2026-12-10.md)

---

## 1. 为什么必须升级骨干：从“外挂 2-hop GNN”到“演化物理网络即神经基底”

### 1.1 研究定位与愿景衔接
- **长期终极愿景**：构建真正去中心化、无大脑的**自组织物理输运网络**（Self-Organizing Physical Transport Networks），使网络仅凭局部物理感知与物理反馈，在拓扑变化、断管故障与需求漂移下自主涌现容错结构。
- **ICML 2027 务实核心（本规范主线）**：真实生物输运体（如多头绒泡菌 *Physarum polycephalum*）实现无大脑自组织的物理发动机，正是**“管网结构本身既是输运载体，也是神经/化学信号传播媒介”**（Structure–Computation Co-Evolution）：局部应力释放的化学/压力信号（morphogen）直接通过当前管网的物理电导算子在全网扩散，管网一边重构粗细 $D^t$，其自身的通信信道 $L(D^t)$ 也随之实时演化。

### 1.2 当前 `NP-GNN-GRU` 的概念与实证双瓶颈
1. **概念瓶颈**：当前 `NeuralPhysarumV2` 在去掉所有经典优化器技巧（目标梯度、Armijo、步幅缩放、正则）后，模型本体退化成通用的 `2-hop 无权静态拓扑 GNN + GRU + BoxSoftmax`。审稿人容易将其视作“可微仿真器 + 通用 MPNN/GRU”的组合，缺乏从生物输运物理内生出来的核心神经算子。
2. **实证聚焦（作为待检验的核心结构假说）**：
   - **线性网**：稀疏混训后，合成套组已全面反超经典参考（Suite A ID `-0.598%`、OOD50 `-0.850%`、OOD100 `-1.287%`），东京反超 `Dyn7`（`+0.482%` vs `+0.587%`）；但真实稀疏长环网仍留有尾巴（`SNDlib +1.848%` vs `Dyn7 +0.844%`，`IEEE +1.682%` vs `Dyn7 +0.258%`）。
   - **水网（2026-12-10 因果诊断新结论）**：
     - 修正 `feas_norm` 选模后，同样是切线观测 + `NP-GNN-GRU`，ID 成本差相对 `Fixed(0.75)` 已从 `+20.77%` 骤降至 **`+3.91%`（LAST）/ `+3.97%`（BEST_SERVICE）**，且 `BEST_SERVICE` 达标率达到 **120/120（100%）**（优于 `Fixed(0.75)` 的 115/120）；OOD42 满达标 **80/80**，成本差已缩至 **`+2.27% [-1.08%, +6.29%]`（LAST）/ `+1.37% [-1.59%, +4.71%]`（BEST_SERVICE）**。
     - 将切线 N-1 观测替换为全量精确非线性 N-1 GGA 后，前向慢 `2.7–2.9×` 且无收益（ID `+0.86%`、OOD42 `-0.001%`，冻权动作余弦 `0.991`），**排除了“只要把切线观测换成精确非线性 N-1 即可恢复后段收益”的假说**，正式关闭全量精确 N-1 观测分支。
     - 哪怕给定精确非线性 N-1 传感器，模型在 T11–15 已达标状态仍有 `226/576`（ID）和 `132/400`（OOD42）次动作推高总目标。需要注意：原 2-hop GNN 已经接收全图物理解算生成的特征，并非“完全看不见远端”；但其神经消息传递本身仍局限于 2 跳静态无权邻接。**将学习到的神经信号改由演化物理电导网络本身传播，能否进一步改善长环稀疏与水网后段边级排序，是本轮 Stage 2 要严格检验的核心假说。**

### 1.3 明确排除的路线（防止跑偏）
- **不恢复** `ResponseExchange / ValueExchange` 加性交换支线（保持冻结，仅保留其账本恒等式与有限步曲率余项 $R_L = 0.476$ 作为理论反证）。
- **不恢复**全量精确非线性 N-1 前向观测分支（保持切线观测，确保零额外 GGA 求解并可扩展至 Balerma 454 管）。
- **不在通用 2-hop GNN 输出头上做局部补丁式微调**（既无核心理论创新，也无法消除 2-hop 空间近视）。
- **严格保持零目标梯度与零优化技巧**：前向推理仍禁止读取目标梯度 $g(D)$、禁止 Armijo 回溯、禁止 `c*`/`span`/`active_cap8`/`var_reg`、禁止神经网络内部出现 `if water:` 分域分支。

---

## 2. `PhysProp` 核心算子数学规范

`PhysProp` 作为 `NeuralPhysarumV2` 中 2 层静态拓扑 `_EdgeNodeLayer` 的 **1:1 精准替换**（通过 `--backbone gnn | physprop` 切换，其余编码器、`GRU`、`BoxSoftmax`、有界物理观测、训练目标与 `feas_norm` 选模完全不变）。

物理输运网络的长程协同天然分解为两类正交物理机制：
- **单极传播（Monopole / 树与源汇供水）**：节点压力/需求失衡沿着真实物理电导网络向边界/水库传播，点亮整条上游供水主干；
- **诺顿偶极传播（Norton Dipole / 环与并联备份）**：单条边沿自身流向发射偶极应力，经电导格林函数在全图精准感应出**同一并联环路/割集中的远端备份边**（哪怕相距 10 跳），同时天然过滤无关死端支路。

### 2.1 从 `observe()` 复用的物理媒介字段（零额外物理解算）
在 [physical_observables.py](../../src/physical_observables.py) 的 `Observations` 中暴露以下三个**已在 `observe()` 中算好、零额外求解代价**的字段（全部遵循 `edge_mask` / `node_mask` 掩码归零）：

1. **瞬时物理边电导** $w_e^t \in \mathbb{R}_{\ge 0}^{B \times E}$（float64）：
   - 线性网：$w_e^t = D_e^t / L_e$（即 `sol.weight`）；
   - 水网：$w_e^t = \frac{1}{S}\sum_{s=1}^S g_{\tan, s, e}^t$（即 `weights.mean(1)`，其中 $g_{\tan} = \partial Q_e / \partial \Delta H_e = 1/D_q > 0$ 已在 `_headloss_and_deriv_q` 中平滑计算）。
2. **平滑定向归一化流量** $\hat Q_{s,e}^t \in (-1, 1)^{B \times S \times E}$（float64）：
   $$\hat Q_{s,e}^t = \frac{Q_{s,e}^t}{\sqrt{(Q_{s,e}^t)^2 + (q_{\text{rms},e}^t)^2}}$$
   其中 $q_{\text{rms},e}^t = \sqrt{\frac{1}{S}\sum_s (Q_{s,e}^t)^2 + q_{\text{floor}}^2} > 0$。该量在 $Q=0$ 处光滑、严格满足 $|\hat Q_{s,e}^t| < 1$、严格尺度不变，且在边方向翻转时严格反号（$\hat Q \to -\hat Q$）。
3. **物理边界掩码** $b_{\text{res}} \in \{0, 1\}^{B \times N}$：即现有 `observe()` 中的 `boundary`（水网为水库节点 `topology.fixed`，线性网恒为 `0`）。

> 若 `detach_physics_obs=True`，同步对 `conductance` 与 `unit_flow` 执行 `.detach()`；默认 `detach_physics_obs=False`，一阶反传自然穿过演化介质 $M_g(w^t)$（体现结构—计算共演化）。

### 2.2 统一的多尺度物理平衡算子（严防 $D^{4.87}$ 病态）
**关联矩阵约定（关键实现约束）**：`PhysProp` **严禁复用** `PreparedTopology.incidence()`（后者会清零线性参考点与水库列）。本算子必须使用保留全部有效端点的**完整关联矩阵**：
$$B_{\text{full}} = \big(\operatorname{one\_hot}(u) - \operatorname{one\_hot}(v)\big) \cdot \mathbf{1}_{\text{edge\_mask}} \cdot \mathbf{1}_{\text{node\_mask}}$$
水库仅通过显式边界项 $\gamma_g \operatorname{diag}(b_{\text{res}}) D_{\text{deg}}$ 耦合；线性求解器的任意参考点绝不进入 `PhysProp`，保证严格置换等变。

记有效边上的完整电导拉普拉斯 $L(w^t) = B_{\text{full}}^\top \operatorname{diag}(w^t) B_{\text{full}}$，节点物理电导度 $d_v^t = \sum_{e \ni v} w_e^t$（仅对填充/孤立节点下限截断 $d_v^t \leftarrow \max(d_v^t, 10^{-30})$），度矩阵 $D_{\text{deg}}(w^t) = \operatorname{diag}(d^t)$。

设 $G = 3$ 组可学习尺度参数（覆盖“全局长环 / 区域子网 / 近邻物理环境”）：
- 空间衰减率 $\kappa_g = \operatorname{softplus}(\theta_{\kappa, g}) + \kappa_{\min}$（$\kappa_{\min} = 0.02$，初始化使 $\kappa_g \approx [0.03, 0.25, 2.0]$）；
- 边界接地耦合率 $\gamma_g = \operatorname{softplus}(\theta_{\gamma, g})$（初始化使 $\gamma_g \approx [2.0, 0.8, 0.2]$）。

定义各尺度的演化物理媒介算子及其对称平衡化形式（令 $S_t = D_{\text{deg}}(w^t)^{-1/2}$）：
$$M_g(w^t) = L(w^t) + \big(\kappa_g I + \gamma_g \operatorname{diag}(b_{\text{res}})\big) D_{\text{deg}}(w^t)$$
$$\hat M_g(w^t) = S_t M_g(w^t) S_t = \underbrace{\big(I - S_t A(w^t) S_t\big)}_{\hat L(w^t),\ \operatorname{spec}\subseteq[0,2]} + \kappa_g I + \gamma_g \operatorname{diag}(b_{\text{res}})$$
对填充节点（`~node_mask`），将 $\hat M_g$ 对应行/列置零、对角置 `1.0`。

**数值与物理保证**：
- 即使水网管径的 $D^{4.87}$ 导致边电导跨越 $10^{10}$ 量级，$\hat M_g(w^t)$ 在**有效节点块**上的条件数恒被严格上界控制在 $\frac{2 + \kappa_g + \gamma_g}{\kappa_g}$（若连同对角为 `1.0` 的填充块一起计算，分母为 $\min(1, \kappa_g)$），且不依赖任何任意参考节点（严格置换等变）。
- 一次向量化的批量 `torch.linalg.cholesky`（形状 `(B, G, N, N)`）与一次 `torch.cholesky_solve` 同时解完所有 $G=3$ 尺度、所有单极通道与所有 $S$ 工况的偶极通道。

### 2.3 单层 `PhysPropLayer` 前向步骤（$G=3,\ C_m=4,\ C_d=4,\ W=32$）
设当前节点与边隐表示分别为 $h_v \in \mathbb{R}^{B \times N \times W}$、$h_e \in \mathbb{R}^{B \times E \times W}$：

1. **电导加权局部源发射**：
   - 先做物理电导加权邻边聚合进入节点：
     $$\bar h_v^{\text{inc}} = \frac{\sum_{e \ni v} w_e^t \, h_e}{\sum_{e \ni v} w_e^t}$$
   - 节点单极源（形状 `(B, G, N, C_m)`）：
     $$r = \tanh\big(\operatorname{Linear}_{2W \to G C_m}([h_v, \bar h_v^{\text{inc}}])\big)$$
   - 边诺顿偶极源（形状 `(B, G, S, E, C_d)`）：
     $$\psi = \tanh\big(\operatorname{Linear}_{W \to G C_d}(h_e)\big), \qquad j_{g,s,e} = w_e^t \cdot \hat Q_{s,e}^t \cdot \psi_{g,e}$$
2. **合并右端项并一次性批量 Cholesky 求解**：
   - 单极方程：$M_g(w^t) u_g^{\text{mono}} = D_{\text{deg}}(w^t) r_g$，等价于
     $$\hat M_g \tilde u_g^{\text{mono}} = D_{\text{deg}}^{1/2} r_g, \qquad \bar u_g^{\text{mono}} = \kappa_g \, D_{\text{deg}}^{-1/2} \tilde u_g^{\text{mono}}$$
     （乘以 $\kappa_g$ 做尺度归一，消除不同 $\kappa_g$ 间的 $1/\kappa_g$ 幅值差）。
   - 诺顿偶极方程：$M_g(w^t) u_{g,s}^{\text{dip}} = B_{\text{full}}^\top j_{g,s}$，等价于
     $$\hat M_g \tilde u_{g,s}^{\text{dip}} = D_{\text{deg}}^{-1/2} B_{\text{full}}^\top j_{g,s}, \qquad u_{g,s}^{\text{dip}} = D_{\text{deg}}^{-1/2} \tilde u_{g,s}^{\text{dip}}$$
     （因 $\mathbf{1}^\top B_{\text{full}}^\top j = 0$ 与常数零空间正交，$u^{\text{dip}}$ 在 $\kappa_g \to 0$ 时直接收敛到有限 $O(1)$ 基尔霍夫格林函数，**不要**乘以 $\kappa_g$）。
3. **物理场读出与残差更新**：
   对每条边 $e=(u,v)$（遵循完整关联矩阵 $(B_{\text{full}}\phi)_e = \phi_u - \phi_v$ 约定）：
   - 单极读出（共 $3 G C_m = 36$ 维）：
     - 势均值：$\frac{1}{2}(\bar u_u^{\text{mono}} + \bar u_v^{\text{mono}})$
     - 势差幅值：$|\bar u_u^{\text{mono}} - \bar u_v^{\text{mono}}|$
     - **顺流单极势差**：$\frac{1}{S}\sum_{s=1}^S \hat Q_{s,e}^t (\bar u_u^{\text{mono}} - \bar u_v^{\text{mono}})$（直接区分“位于欠压节点上游供水链路”与下游支路！）
   - 偶极读出（共 $2 G C_d = 24$ 维）：
     - **流向对齐环路耦合**：$\phi_e^{\text{align}} = \frac{1}{S}\sum_{s=1}^S \hat Q_{s,e}^t (B_{\text{full}} u_{g,s}^{\text{dip}})_e$（正反工况下 $\hat Q$ 与 $B_{\text{full}} u$ 同号翻转，多场景绝不抵消；在并联备份边上呈现强相干信号）
     - 耦合幅值：$\phi_e^{\text{mag}} = \sqrt{\frac{1}{S}\sum_{s=1}^S (B_{\text{full}} u_{g,s}^{\text{dip}})_e^2 + 10^{-12}}$
   - 残差 MLP 更新（保留 `node_mask` / `edge_mask` 归零）：
     $$h_v \leftarrow h_v + \operatorname{MLP}_{\text{node}}\big([h_v, \bar u^{\text{mono}}_v]\big)$$
     $$h_e \leftarrow h_e + \operatorname{MLP}_{\text{edge}}\big([h_e, \text{mono\_readout}_e, \text{dip\_readout}_e]\big)$$

### 2.4 理论性质（可直接入论文方法节定理/命题）
1. **严格对称性与量纲不变性**：
   - **节点置换等变**：不依赖任何任意接地节点选择；
   - **边方向翻转严格不变**：翻转任意子集边的端点 $(u,v) \to (v,u)$ 时，$(B_{\text{full}})_{e,:} \to -(B_{\text{full}})_{e,:}$ 且 $\hat Q_{s,e} \to -\hat Q_{s,e}$，故 $B_{\text{full}}^\top j$、$\bar u^{\text{mono}}$、$u^{\text{dip}}$、顺流单极势差与偶极对齐耦合均严格不变；
   - **物理量纲严格不变**：对所有边电导同乘任意 $c > 0$ 或对流量同乘任意 $c' > 0$，输出严格不变。
2. **无条件 $\ell_\infty$ 最大值原理（跨规模稳定性）**：
   因为 $M_g(w^t)$ 是严格对角占优 M-矩阵且 $|\hat Q_{s,e}^t| < 1$，对任意图规模 $N$、任意工况数 $S$ 与任意电导比 $w_{\max}/w_{\min}$，严格有：
   $$\|\bar u_g^{\text{mono}}\|_\infty \le \|r_g\|_\infty \le 1, \qquad \|B_{\text{full}} u_{g,s}^{\text{dip}}\|_\infty \le \frac{2}{\kappa_g}\|\psi_g\|_\infty \le \frac{2}{\kappa_{\min}}$$
   从根本上杜绝稀疏 OOD 或水网高动态范围图上的特征爆炸。
3. **转移阻抗长程耦合与树-环正交分工**：
   令 $W = \operatorname{diag}(w^t)$。当 $b_{\text{res}}=0,\ \kappa_g \to 0$ 时，偶极势差算子 $B_{\text{full}} L^\dagger B_{\text{full}}^\top W$ 对应基尔霍夫**转移阻抗响应**；经 $W^{1/2}$ 相似变换得到 $P = W^{1/2} B_{\text{full}} L^\dagger B_{\text{full}}^\top W^{1/2}$，其数学上是加权**割空间（势差空间）正交投影**（而加权循环空间投影为 $I - P$）。对任意两条不同边 $e \neq e^*$，非对角耦合 $(I - P)_{e,e^*} = -P_{e,e^*}$ 大小相等、符号相反：桥边与无源死端支路完全落在割空间内，其全部非对角转移阻抗严格为零（因此不接收来自环路边的偶极势差），而同一环路上的远端并联备份边具有 $O(1)$ 非零转移阻抗响应；单极算子则负责将水网远端节点的欠压信号沿供水树直传水库。
4. **同参数量严格对齐**：
   `W=32, G=3, C_m=4, C_d=4` 时，单层 `PhysPropLayer` 约 **7,710 参数**（与现有 `_EdgeNodeLayer` 的 **7,296 参数**基本持平，两层总参数差 `< 6%`），确保与 `2-hop GNN` 公平 1:1 胜负对照。

---

## 3. 代码接口与内置消融开关（禁止另起平行支线）

在 [neural_physarum_v2.py](../../src/neural_physarum_v2.py) 内直接扩展，不新建独立模型脚本或第 5 条竞争支线：
- `NeuralPhysarumV2.__init__` 新增：
  - `backbone: str = "gnn"`，合法值 `("gnn", "physprop")`；
  - `physprop_mode: str = "full"`，合法值 `("full", "monopole", "frozen_medium")`（仅 `backbone="physprop"` 时生效）：
    - `"full"`：完整单极 + 偶极 + 随 $D^t$ 共演化介质（默认主模型）；
    - `"monopole"`：关闭偶极通道（置零偶极读出），用于验证“树/压头 vs 环/备份”分解；
    - `"frozen_medium"`：保持物理 rollout 在 $D^t$ 上正常运行，但 `PhysProp` 内部固定使用初态 $t=0$ 的电导 $w^0$（detach），直接因果验证“**结构—计算共演化**”本身的净收益！
- 线性与水网所有训练/评估入口透传 `--backbone` 和 `--physprop-mode`，所有旧检查点默认 `backbone="gnn"`，100% 向后兼容。
