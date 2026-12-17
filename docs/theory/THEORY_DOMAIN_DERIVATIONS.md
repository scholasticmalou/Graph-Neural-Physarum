# GenFP 分域推导与数值核验归档

> **文档状态**：迁移前理论基座的归档。§1–7 原样保留（Phase 2.25、2.35、2.4）；原导言与 §8 留作演进记录。现行统一记号、适用范围与共同更新见[理论基础](THEORY_FOUNDATION.md)。
>
> **上游依据**：[RESEARCH_FOUNDATION.md](../history/RESEARCH_FOUNDATION.md) | **对应实现**：[generalized_physarum.py](../../src/generalized_physarum.py)、[hanoi_hydraulics.py](../../src/hanoi_hydraulics.py)、[hanoi_models.py](../../src/hanoi_models.py) | **精度验证**：[test_theory_verification.py](../../tests/test_theory_verification.py)、[test_hanoi_hydraulics.py](../../tests/test_hanoi_hydraulics.py) | **诊断图**：[theory_pillars_diagnostics.png](../../outputs/theory_diagnostics/theory_pillars_diagnostics.png) | **Phase 2.4**：[phase2_4_hanoi_results.md](../../outputs/phase2_4_hanoi/phase2_4_hanoi_results.md)

---

## 0. 导言：跨场景问题与理论来源

**问题定义。** 给定候选图、固定材料预算、领域输运方程和边界条件，以及事先规定的需求与扰动工况，求各边的连续设计量，使方案满足材料与设计边界及交付门槛，并尽量降低任务目标。电导和管径是不同的设计变量；材料份额提供共同的比较坐标。本文要回答的是：如何从常态与扰动下的物理响应得到每条边的材料边际收益，再用一条共同的适应律在预算内重新分配材料？

**阅读顺序。** §8.1 给出共同坐标与反馈定义。§1–5 记录线性网络的物理与优化推导，§6 给出非线性水力的专门结果，§7 汇总核验。两域都遵循「结构改变输运，输运反馈再改变结构」的闭环；各自的物理解算负责提供反馈，解析更新律负责分配材料。这两个职责的区分决定了后续该统一哪里。

### 历史动机：四个实证问题

在 Phase 1.6（合成图全相图）与 Phase 2.2（3 组 2023–2025 忠实现代基线 × 12 张真实 SNDlib 骨干网 5-seed 对照）中，一组尖锐而互相关联的实证冲突直接摆在了桌面上：

1. **相变边界之谜**：在 $\gamma = 1.5$ 下，经典不动点、`Best_Known_Ref` 与 `NeuralPhysarum` 全部收敛到误差 $< 0.1\%$ 的同一解；一旦跨过 $\gamma = 1$ 进入强凹 $\gamma = 0.5$，优化景观立刻碎裂，无容错保护时坍缩为生成树（$\beta_1 = 0$），加入 $N-1$ 容错后又自发形成环路冗余——$\gamma = 1$ 究竟是不是严格数学相变临界点？单边冗余的精确分岔门槛在哪？
2. **体制鸿沟之谜**：纯前向零反传的 `NeuralPhysarum_LevOnly`（5.3k 参数）在合成 `ID_N20` 仅落后参考解 `+3.14%`，远胜 `GraphGPS_RRWP`（267k, `+50.4%`）与 `FSNet_2025_15`（204k, `+9.1%`），但在 12 张真实 SNDlib 上均值为 `+39.84%`（在 `polska` 高达 `+123.66%`）；而同为 ~5.5k 参数的 `LearnedMirrorDescent_L2O` 却在 SNDlib 打出 `+3.75%`（`polska +0.42%`）。**只看本边流与自杠杆率 $\ell_e$ 的纯局部动力学，究竟存在什么理论盲区？**
3. **无反传物理完备化之谜**：传统 Tero / Lonardi–De Bacco 不动点在 $\lambda_{\text{fail}} > 0$ 下缺乏 Lyapunov 函数，在真实 `polska` 上崩溃至 `7.3134 (+904.7%)`。**是否存在与经典 Thomson–Physarum 幂律完全同构、但精确囊括 $N-1$ 故障的广义守恒动力学，且能在推理期完全不做任何反向传播或额外求逆的前提下严格单调下降？**
4. **“物理已完备，为何还要学习”之谜**：既然存在精确广义不动点，为什么可学习的 `L2O` 仅用 15 步就接近收敛，而无预处理的经典步长收敛仍明显慢于学习规则？

后续各节给出对应的定理、反例和数值核验。可证明的物理反馈与有限求解预算下的学习收益是两条互补的证据线：前者说明该依据什么更新，后者检验怎样调整更新能改善交付结果。

---

## 1. 精确变分形式化与流形几何

设无向连通候选图 $G = (V, E)$，$|V| = N, |E| = M$，关联矩阵 $B \in \mathbb{R}^{M \times N}$（每条边 $e=(u,v)$ 对应行 $b_e = \mathbf{e}_u - \mathbf{e}_v$），边长 $L_e > 0$。对正电导向量 $D \in \mathbb{R}_{>0}^M$，定义边导纳 $w_e \triangleq D_e / L_e$ 与图拉普拉斯算子：
$$L(D) = B^T \operatorname{diag}(w) B = \sum_{e=1}^M w_e b_e b_e^T$$
设多商品需求矩阵 $I = [I^{(1)}, \dots, I^{(K)}] \in \mathbb{R}^{N \times K}$ 且 $\mathbf{1}^T I^{(k)} = 0$。常态 Kirchhoff 平衡满足 $L(D) p^{(k)} = I^{(k)}$，边压降 $\Delta p_{e,k} = b_e^T p^{(k)}$，边流量 $Q_{e,k} = w_e \Delta p_{e,k}$。常态期望耗散为：
$$\mathcal{D}(D) = \frac{1}{K} \sum_{k=1}^K \operatorname{tr}\!\left((I^{(k)})^T L(D)^+ I^{(k)}\right) = \sum_{e=1}^M w_e \Delta p_{e,\text{rms}}^2, \qquad \Delta p_{e,\text{rms}}^2 \triangleq \frac{1}{K}\sum_{k=1}^K (\Delta p_{e,k})^2$$

### 1.1 硬下界材料预算流形
给定代价指数 $\gamma > 0$、总预算 $B = \sum_e L_e$（使均匀解 $D_{\text{unif},e} = (B / \sum L_{e'})^{1/\gamma} \equiv 1$）与硬下界 $d_{\min} > 0$（确保 $\sum_e d_{\min}^\gamma L_e < B$），可行电导空间为：
$$\mathcal{M}_{B,\gamma}^{d_{\min}} \triangleq \left\{ D \in \mathbb{R}^M : D_e \ge d_{\min},\ \sum_{e=1}^M D_e^\gamma L_e = B \right\}$$
引入**预算份额单纯形坐标（Budget-Share Simplex）** $x_e \triangleq \frac{D_e^\gamma L_e}{B}$：
$$x \in \Delta_{d_{\min}}^{M-1} \triangleq \left\{ x \in \mathbb{R}^M : x_e \ge \frac{d_{\min}^\gamma L_e}{B},\ \sum_{e=1}^M x_e = 1 \right\}, \qquad D_e(x) = \left(\frac{B x_e}{L_e}\right)^{1/\gamma}$$
在单纯形坐标下，材料预算约束成为**线性单纯形**，物理优化与几何分岔可在纯凸/非凸几何中无混淆地展开。

### 1.2 两种规范单边故障模型
对场景概率权重 $\pi \in \Delta^{M-1}$（如均匀 $\pi_j = 1/M$ 或边长加权 $\pi_j \propto L_j$），边 $j$ 失效后的电导设为：
- **绝对下界模式（`absolute_floor`，主线默认）**：$D_j^{(-j)} = \min(D_j, d_{\text{fail}} d_{\text{unif}})$；
- **相对衰减模式（`relative_drop`，稳健性对照与分岔解析）**：$D_j^{(-j)} = \rho D_j$（$\rho \in [0, 1)$）。

令 $\delta_j(D) \triangleq \frac{D_j - D_j^{(-j)}}{L_j} \ge 0$，失效图拉普拉斯为 $L^{(-j)}(D) = L(D) - \delta_j(D) b_j b_j^T$。定义总变分目标：
$$\mathcal{J}(D) = (1 - \lambda_{\text{fail}})\,\mathcal{D}(D) + \lambda_{\text{fail}}\,\mathcal{D}_{N-1}(D), \qquad \mathcal{D}_{N-1}(D) = \sum_{j=1}^M \pi_j\,\mathcal{D}^{(-j)}(D)$$

---

## 2. 定理 1：电导空间凸性与并联环路的局部稳定性

### 定理 1a（电导空间 $D$ 的全局凸性）
对**任意** $\gamma > 0, \lambda_{\text{fail}} \in [0, 1]$ 以及两种单边故障模式（`relative_drop` 与 `absolute_floor`），目标泛函 $\mathcal{J}(D)$ 在正象限 $D \in \mathbb{R}_{>0}^M$ 上**全局凸且关于每个 $D_e$ 单调不增**。

**证明**：
1. 令 $W^{(-j)}(D) \in \mathbb{R}_{\ge 0}^M$ 为边 $j$ 失效后的全图电导向量（故障权重、预算及故障阈值固定）：
   - 在 `relative_drop` 下，$W^{(-j)}_e(D) = (\rho^{\mathbb{I}(e=j)} / L_e) D_e$，是 $D$ 的正系数线性函数；
   - 在 `absolute_floor` 下，$W^{(-j)}_j(D) = \min(D_j, d_{\text{fail}} d_{\text{unif}})/L_j$，作为两个线性函数之最小为**凹函数**，而 $W^{(-j)}_{e \neq j}(D) = D_e/L_e$ 为线性函数。
   因此 $L^{(-j)}(D) = \sum_e W^{(-j)}_e(D) b_e b_e^T$ 在 Loewner 半正定序 $\succeq$ 下关于 $D$ **矩阵凹且分量单调不减**：
   $$L^{(-j)}(\theta D^{(1)} + (1-\theta)D^{(2)}) \succeq \theta L^{(-j)}(D^{(1)}) + (1-\theta)L^{(-j)}(D^{(2)})$$
2. 固定需求 $I$，扩展值耗散 $F_I(X) = \sup_p (2 I^T p - p^T X p)$ 是一族关于 $X$ 的仿射函数的上确界，故**凸且关于 Loewner 序单调不增**。若 $I \in \operatorname{range}(X)$，则 $F_I(X)=I^T X^+ I$；否则可沿 $\ker X$ 无界增加线性项，故 $F_I(X)=+\infty$。对拉普拉斯矩阵，有限的条件是每个导通分量各自注入平衡。目标只汇总正权重的工况。
3. 凸且单调不增算子与矩阵凹算子的复合保持全局凸性：
   $$\mathcal{D}^{(-j)}(\theta D^{(1)} + (1-\theta)D^{(2)}) \le \mathcal{D}_{\text{dissipation}}\!\left(\theta L^{(-j)}(D^{(1)}) + (1-\theta)L^{(-j)}(D^{(2)})\right) \le \theta \mathcal{D}^{(-j)}(D^{(1)}) + (1-\theta)\mathcal{D}^{(-j)}(D^{(2)})$$
   因此 $\mathcal{J}$ 是单调不增的扩展值凸函数。在有有限解的 `absolute_floor` 折点，右导数减左导数为 $\frac{\lambda_{\text{fail}}\pi_e}{L_e}\Delta p_{e,\text{rms}}^2 \ge 0$。正流不足以保证严格凸性。例如单位需求、同长并联双边在 $\lambda_{\text{fail}}=0$ 时有 $\mathcal{J}(D)=1/(D_1+D_2)$，两边均有正流，但保总电导的方向是平坦方向。$\square$

### 定理 1b（预算单纯形上的凸性保留条件）
将变量切换至预算份额单纯形 $x \in \Delta_{d_{\min}}^{M-1}$，$D_e(x) = (B x_e / L_e)^{1/\gamma}$：
- **当 $\gamma \ge 1$ 时**：$x_e \mapsto x_e^{1/\gamma}$ 逐分量**凹**；由定理 1a 知 $\mathcal{J}(D)$ 关于 $D$ **凸且单调不增**。由单调非增凸函数与凹函数复合保凸性，复合目标 $\widetilde{\mathcal{J}}(x) \triangleq \mathcal{J}(D(x))$ 在凸单纯形 $\Delta_{d_{\min}}^{M-1}$ 上**全局凸**，任意满足一阶 KKT 条件的驻点均为全局最优解。
- **当 $0 < \gamma < 1$ 时**：$x_e \mapsto x_e^{1/\gamma}$ 为严格凸增函数，复合不再普遍保凸。同长并联边在无故障时给出非凸例子；曲率也会因故障权重和图结构而改变。

### 定理 1c（$k$-重并联环路的精确二阶变分）
考察由单位需求连接的两节点、$k \ge 2$ 条单位长度并联边构成的典型局部环路冗余模块（总预算 $B = k$，均匀解 $x_i = 1/k, d_0 = 1$，相对衰减因子 $\rho \in [0, 1)$）。沿任意零和单位范数预算微扰（$\sum_{i=1}^k \delta_i = 0,\ \sum_{i=1}^k \delta_i^2 = 1$），均匀多边环路在单纯形切空间上的精确二阶变分为：
$$\left.\frac{d^2 \widetilde{\mathcal{J}}}{d\epsilon^2}\right|_{\epsilon=0} = \frac{1}{\gamma^2}\left[ -(1 - \lambda_{\text{fail}})(1-\gamma) + \lambda_{\text{fail}}\,\frac{k}{a}\left( \frac{2(1-\rho)^2}{a^2} - (1-\gamma) \right) \right], \qquad a \triangleq k - 1 + \rho$$

**两条局部推论**：
1. **双边环路曲率翻转临界线（$k = 2$）**：在临界值位于可行参数区间时，均匀双边环路的切空间二阶变分为零：
   $$\lambda_c^{(2)}(\gamma, \rho) = \frac{(1+\rho)^3(1-\gamma)}{(1-\rho)\big[4(1-\rho) - (1+\rho)^2(1-\gamma)\big]} \xrightarrow{\rho \to 0^+} \frac{1-\gamma}{3+\gamma}$$
   当 $\lambda_{\text{fail}} > \lambda_c^{(2)}$ 时，双边冗余环路稳定（主战区 $\gamma=0.5, \rho=10^{-3}$ 下 $\lambda_c^{(2)} = 0.1436$，而 $\lambda_{\text{fail}}=0.5$ 处特征值 $+4.962 > 0$）。
2. **三重与四重并联边的均匀态失稳**：当 $\gamma = 0.5, \rho = 10^{-3}$ 时，$k=3,4$ 在 $\lambda_{\text{fail}} \in [0, 1]$ 上的切向曲率均为负，其中 $\lambda_{\text{fail}}=0.5$ 时分别约为 $-1.004$ 与 $-1.742$。二阶变分给出均匀态的局部结论；演化终点、全局相变和最终活动边连通性需要另外验证。

---

## 3. 定理 2：转移阻抗精确分解与局部+自杠杆率的不可能性定理

### 符号定义
在连通正常图上，令 $R$ 为删去一个接地节点后所得拉普拉斯逆，并用零行零列嵌回原坐标。$R$ 与 $L^+$ 一般不同，但在关联向量的二次型上等价。定义全图 **Foster–Kirchhoff 互转移阻抗矩阵** $C \triangleq B R B^T \in \mathbb{R}^{M \times M}$：
$$C_{ej} \triangleq R_{u_e u_j} - R_{u_e v_j} - R_{v_e u_j} + R_{v_e v_j} = b_e^T L(D)^+ b_j$$
其中对角元 $C_{ee}=r_e$ 是有效电阻（自杠杆率 $\ell_e=w_e r_e \in [0,1]$），非对角元 $w_e C_{ej}$ 是对 $j$ 两端注入转移的流量灵敏度（PTDF）。对不造成孤岛的完全开断，$e\ne j$ 的 LODF 是 $w_e C_{ej}/(1-\ell_j)$。同时定义正故障裕度下的敏感度：
$$\alpha_j \triangleq \frac{\delta_j}{1 - \delta_j r_j}, \qquad \iota_e \triangleq \begin{cases} \mathbb{I}(D_e > d_{\text{fail}} d_{\text{unif}}), & \text{absolute\_floor} \\ 1, & \text{relative\_drop} \end{cases}$$

### 定理 2a（$N-1$ 耗散梯度的 Foster–Kirchhoff 精确三项分解）
在正常图连通、参与目标的每个故障后图仍连通的光滑点，$\mathcal{J}(D)$ 对 $w_e=D_e/L_e$ 有纯前向解析闭式。完全开断造成孤岛时，按分量平衡决定是直接重解还是不可服务；后者不存在有限耗散梯度。记自故障含链式权重的均方压降为 $\overline{\Delta p_e^2}^{\,N-1} \triangleq -\frac{\partial \mathcal{D}_{N-1}}{\partial w_e}$，在上述光滑点有：
$$\overline{\Delta p_e^2}^{\,N-1} = \underbrace{\mathcal{N}_e}_{\text{(1) 自存局部项}} + \underbrace{2 \sum_{j \neq e} \pi_j \alpha_j C_{ej}\,\langle \Delta p_e, \Delta p_j \rangle_{\text{OD}}}_{\text{(2) 重路由相干干涉项 } \mathcal{I}_e} + \underbrace{\sum_{j \neq e} \pi_j (\alpha_j C_{ej})^2 \Delta p_{j,\text{rms}}^2}_{\text{(3) 备用走廊承载能量 } \mathcal{B}_e}$$
其中自存局部项在 `absolute_floor` 下为 $\mathcal{N}_e = (1 - \pi_e \iota_e)\,\Delta p_{e,\text{rms}}^2$，在 `relative_drop` 下为 $\mathcal{N}_e = \left[(1 - \pi_e) + \pi_e \frac{\rho}{(1 - (1-\rho)w_e r_e)^2}\right]\Delta p_{e,\text{rms}}^2$。且精确一阶导数为：
$$\frac{\partial \mathcal{J}}{\partial D_e} = -\frac{1}{L_e}\left[(1 - \lambda_{\text{fail}})\,\Delta p_{e,\text{rms}}^2 + \lambda_{\text{fail}}\,\overline{\Delta p_e^2}^{\,N-1}\right]$$

**证明**：对单边失效系统 $L^{(-j)} p^{(-j)} = I$ 在平衡点应用能量包络定理（$p^{(-j)}$ 对 $w_e$ 的全导数因驻点性抵消），对 $j \neq e$ 有 $-\frac{\partial \mathcal{D}^{(-j)}}{\partial w_e} = \frac{1}{K}\sum_k (\Delta p_{e,k}^{(-j)})^2$；由矩阵求逆引理（Sherman–Morrison）$L^{(-j)+} = L^+ + \alpha_j (L^+ b_j)(L^+ b_j)^T$，左乘 $b_e^T$ 得故障后精确压降：
$$\Delta p_{e,k}^{(-j)} = \Delta p_{e,k} + \alpha_j C_{ej}\,\Delta p_{j,k}$$
将其平方后关于 $k$ 求平均并对 $j \neq e$ 按 $\pi_j$ 加权，再结合 $j=e$ 时 `absolute_floor` 钳位边对 $w_e$ 导数为零（`relative_drop` 下由链式法则乘 $\rho$ 且 $\Delta p_{e,k}^{(-e)} = \Delta p_{e,k}/(1 - (1-\rho)w_e r_e)$），即得上式。$\square$

### 定理 2b（纯局部 + 自杠杆率规则的不可能性定理）
在 $\lambda_{\text{fail}} > 0$ 下，**任何**仅以每条边的局部电学量（$D_e, L_e, Q_{e,\text{rms}}, \Delta p_{e,\text{rms}}, \dots$）、自身杠杆率 $\ell_e = w_e C_{ee}$ 以及自身断线惩罚 $\Delta \mathcal{D}^{(-e)}$ 作为输入的共享边级更新律 $g_\theta(\phi_e)$，均**无法普遍保持严格最优流形梯度方向**，甚至会在特征完全不可区分的双边上给出物理最优方向完全相反的决策。

**构造性反例证明（7 节点 Twin-Rung 图，[build_twin_rung_counterexample](../../src/generalized_physarum.py)）**：
构造由节点 $3$ 连接的两个全同电桥模块 $W_1=\{0,1,2,3\}$ 与 $W_2=\{3,4,5,6\}$，对称周长边长为 $(1,1,4,4)$，各自横桥 $e_A=(1,2)$ 与 $e_B=(4,5)$ 边长 $0.5$。仅在 $W_1$ 施加对称需求 $I_1 = I_2 = +1, I_0 = -2$（$W_2$ 无净需求）。由图对称性，在均匀初值 $D = D_{\text{unif}}$ 下：
1. **局部特征与自杠杆率全同**：$e_A$ 与 $e_B$ 上全部 13 维局部与杠杆/自冲击特征完全相等（$\max|\phi_{e_A} - \phi_{e_B}| = 2.89 \times 10^{-15}$，$\ell_{e_A} = \ell_{e_B} = 0.7619$，$Q_{\text{nom}} = 2.22 \times 10^{-16}$，自故障冲击 $= 1.03 \times 10^{-31}$）；因此任何满足 $g_\theta(\phi_{e_A}) = g_\theta(\phi_{e_B})$ 的规则必然给两者赋予完全相同的乘性更新因子。
2. **真实物理需求截然相反**：非对角备用能量 $\mathcal{B}_{e_A} = 0.04407 > 0$ 而 $\mathcal{B}_{e_B} = 0$，导致预算流形切向负梯度分别为 **`+0.02778`（必须增长！）** 与 **`-0.01629`（必须剪枝！）**；收敛至真实 KKT 最优解时，$D^*_{e_A} = 17.70$ 而 $D^*_{e_B} = 10^{-4}$（**差距超过 $1.77 \times 10^5$ 倍！**），而此时 $e_A$ 的常态流量依然精确为零（$6.14 \times 10^{-17}$）。$\square$

**机制推论（解释 Phase 2.2 的真实网瓶颈）**：该定理严格解释了为何 `NeuralPhysarum_LevOnly` 在真实 SNDlib 上陷入“**欠剪枝—误剪备用边两难困境**”：对低流量并联备用走廊而言，局部特征和自杠杆率都无法辨别它究竟是无用废边 $e_B$ 还是救命备用走廊 $e_A$，而该区分信息**完全由互转移阻抗矩阵非对角项 $(\mathcal{I}_e, \mathcal{B}_e)$ 唯一编码**。

---

## 4. 定理 3：广义容错 Thomson–Physarum 定理与 Lyapunov 耗散律

### 定义：广义容错有效流量（Generalized Fault-Aware Flow）
$$\widetilde{Q}_{e,\text{rms}}(D) \triangleq w_e \sqrt{(1 - \lambda_{\text{fail}})\,\Delta p_{e,\text{rms}}^2 + \lambda_{\text{fail}}\,\overline{\Delta p_e^2}^{\,N-1}}$$
利用定理 2a 可将一阶导数统一改写为与古典零故障物理完全同构的极简形式：
$$-\frac{\partial \mathcal{J}}{\partial D_e} = \frac{\widetilde{Q}_{e,\text{rms}}^2(D)\,L_e}{D_e^2}$$

### 定理 3a（广义 Thomson–Physarum KKT 幂律充要定理）
在目标有限且局部满足上述包络/单侧导数公式的区域，$D \in \mathcal{M}_{B,\gamma}^{d_{\min}}$ 是容错输运问题的一阶 KKT 驻点，**当且仅当**存在预算乘子 $\nu^* \ge 0$ 使得（边界折点使用可行方向右导数）：
$$\frac{\widetilde{Q}_{e,\text{rms}}^2(D)}{D_e^{\gamma+1}} = \nu^* \quad (\forall D_e > d_{\min}\ \text{非折点}), \qquad \frac{\widetilde{Q}_{e,\text{rms}}^2(D)}{D_e^{\gamma+1}} \le \nu^* \quad (\forall D_e = d_{\min})$$
若在 `absolute_floor` 模式下存在内点边恰好落于不可微折点 $D_e = d_{\text{fail}} d_{\text{unif}}$，则等式条件推广为**闭区间子微分包含关系**：
$$\nu^* \in \big[\,r_{e,+}(D),\ r_{e,-}(D)\,\big], \qquad r_{e,\pm}(D) \triangleq \frac{\widetilde{Q}_{e,\text{rms},\pm}^2(D)}{D_e^{\gamma+1}}$$
其中右极限比值 $r_{e,+}$ 取 $\iota_e = 1$（故障钳位生效），左极限比值 $r_{e,-}$ 取 $\iota_e = 0$（边已低于故障地板，$r_{e,-} - r_{e,+} = \frac{\lambda_{\text{fail}}\pi_e w_e^2 \Delta p_{e,\text{rms}}^2}{D_e^{\gamma+1}} \ge 0$）。在 $\nu^*>0$ 的非退化情形，非折点自由边满足：
$$D_e^* \propto \left(\widetilde{Q}_{e,\text{rms}}(D^*)\right)^{\frac{2}{\gamma+1}}$$

**证明**：对约束 $\sum_e D_e^\gamma L_e = B$ 引入乘子 $\mu = \nu^*/\gamma$，Kuhn–Tucker 子微分平衡条件为 $\mu \gamma D_e^{\gamma-1} L_e \in -\partial_{D_e}\mathcal{J}(D)$（对 $D_e = d_{\min}$ 则 $\ge -\partial_{D_e}^+\mathcal{J}(D)$）。代入 $-\frac{\partial \mathcal{J}}{\partial D_e} = \frac{\widetilde{Q}_{e,\text{rms}}^2 L_e}{D_e^2}$，**两端边长 $L_e$ 精确消去**，立得上述等式、不等式与折点闭区间包含（实测收敛解内点 KKT 比值相对标准差达 `5.53e-12`）。$\square$

### 定理 3b（无反传连续时间 Lyapunov 加权方差耗散律）
在活跃集 $\mathcal{A}(D) \triangleq \{e : D_e > d_{\min}\}$（无折点驻留的内点流上，自由集预算测度 $p_e(D) \triangleq \frac{D_e^\gamma L_e}{\sum_{e' \in \mathcal{A}} D_{e'}^\gamma L_{e'}} \in \Delta^{|\mathcal{A}|-1}$，有效 KKT 比值 $r_e(D) \triangleq \widetilde{Q}_{e,\text{rms}}^2 / D_e^{\gamma+1}$）上考虑无参数的连续时间广义 Physarum 镜像流：
$$\frac{d D_e}{dt} = D_e \Big( r_e(D) - \bar{\nu}_{\mathcal{A}}(D) \Big)\quad (e \in \mathcal{A}), \qquad \bar{\nu}_{\mathcal{A}}(D) \triangleq \sum_{e' \in \mathcal{A}} p_{e'}(D)\,r_{e'}(D)$$
（当 $\mathcal{A} = E$ 即全部边位于内点时，$\sum_{e' \in \mathcal{A}} D_{e'}^\gamma L_{e'} = B$。）则：
1. **流形严格不变性**：$\frac{d}{dt}\left(\sum_{e \in \mathcal{A}} D_e^\gamma L_e\right) = \gamma B_{\mathcal{A}} \sum_{e \in \mathcal{A}} p_e(D)\big(r_e(D) - \bar{\nu}_{\mathcal{A}}(D)\big) \equiv 0$；
2. **精确能量耗散恒等式**：
   $$\frac{d\mathcal{J}(D(t))}{dt} = -B_{\mathcal{A}}\,\operatorname{Var}_{p(D)}\!\left(\frac{\widetilde{Q}_{e,\text{rms}}^2(D)}{D_e^{\gamma+1}}\right) \le 0$$
   等号恰对应自由集 $\mathcal{A}$ 的比值为常数。完整 KKT 驻点还需验证下界及折点条件。该恒等式适用于固定自由集上的光滑连续流，离散更新与跨活跃集事件需另行验证。

**证明**：直接链式求导：
$$\frac{d\mathcal{J}}{dt} = \sum_{e \in \mathcal{A}} \frac{\partial \mathcal{J}}{\partial D_e}\frac{dD_e}{dt} = -\sum_{e \in \mathcal{A}} \frac{\widetilde{Q}_{e,\text{rms}}^2 L_e}{D_e^2} \cdot D_e (r_e - \bar{\nu}_{\mathcal{A}}) = -B_{\mathcal{A}}\sum_{e \in \mathcal{A}} p_e\,r_e\,(r_e - \bar{\nu}_{\mathcal{A}}) = -B_{\mathcal{A}}\,\operatorname{Var}_{p(D)}(r)$$
该恒等式以相对误差 `3.56e-16`（精确内积）与 `8.63e-11`（中心有限差分）得到机器精度核验。$\square$

### 推论 3c（零推理反传计算红利与诚实渐近复杂度边界）
与 `LearnedMirrorDescent_L2O` 每步必须构建计算图并对 $N-1$ 目标调用反向自动微分不同，计算完整的 $\widetilde{Q}_{e,\text{rms}}$ **不需要任何 `autograd`**（可全程在 `@torch.inference_mode()` 下运行），且接地逆矩阵 $R = L_{\text{grounded}}^{-1}$ 在求解有效电阻时**已一次性算出**。为严格区分一阶与二阶机制的可扩展性边界，显式比较三种计算路径的单步渐近复杂度（$N$ 节点、$M$ 边、$K$ 需求场景）：

| 计算路径 | 推理期 `autograd` | 单步时间复杂度 | 峰值额外显存 | 适用边界与实测表现 |
|---|---|---|---|---|
| **1st-Order 转移阻抗**（定理 2+3，`compute_second_order=False`） | **无** | $O(N^3 + N^2 K + M^2)$ | $O(M^2)$ | $\mathcal{I}_e$ 通过节点空间结合律 $B(R(B^T U)) - r_e U$ 规避 $M^2 K$ 缩并；在 `OOD_N100` (`96 ms`) 与 12 张 SNDlib (`134 ms`) 均比 `L2O` 快 **2.1–3.2×** |
| **Full 1st+2nd-Order 转移阻抗**（定理 2+3+4，`compute_second_order=True`） | **无** | $O(N^3 + M^2 K)$ | $O(M^2)$ | 额外通过 $C_{\text{off}}^{\odot 3}, C_{\text{off}}^{\odot 4}$ 给出精确对角 Hessian；稀疏基础设施图 ($M \lesssim 10^3$) 仅增 `~5–19 ms` 且显著加速 $T=15$ 强刚度图收敛；但当 $M \gg 10^3$ 时稠密 $M^2 K$ 将成为瓶颈，此时应切换至 `1st-Order` |
| **`L2O` 反向自动微分**（Sherman–Morrison 梯度预言机） | **需要** | $O(N^3 + N^2 K + M K)$ | $O(N^2 + M K)$ | 渐近不含 $M^2$ 项，但在 $M \lesssim 10^3$ 稀疏基础设施图上受计算图记录与反向传开销拖累（`280–303 ms`，慢 2.1–3.2×） |

---

## 5. 定理 4：对角曲率与特定近桥极限

既然定理 3 给出了精确纯前向广义 Physarum 不动点，为什么真实图 `polska` 仍需 ~50–60 步（才从 `0.9506` 收敛到 `0.72793`），而 `LearnedMirrorDescent_L2O` 在第 15 步就达到 `0.73099`？答案隐藏在二阶导数的渐近几何奇异性中。

### 定理 4（光滑非孤岛工况的精确对角二阶导数）
在纯前向矩阵乘（$C_{\text{off}}, C_{\text{off}}^{\odot 2}, C_{\text{off}}^{\odot 3}, C_{\text{off}}^{\odot 4}$）下，$\mathcal{J}(D)$ 对每条边电导的精确对角二阶导数为：
$$\frac{\partial^2 \mathcal{J}}{\partial D_e^2} = \frac{1}{L_e^2}\left[ (1-\lambda_{\text{fail}})\,2 r_e \Delta p_{e,\text{rms}}^2 + \lambda_{\text{fail}}\left( 2 r_e \sum_{j \neq e} \pi_j \overline{(\Delta p_e^{(-j)})^2} + 2\sum_{j \neq e} \pi_j \alpha_j C_{ej}^2 \overline{(\Delta p_e^{(-j)})^2} + \left.\frac{\partial^2 \mathcal{D}^{(-e)}}{\partial w_e^2}\right|_{\text{self}} \right) \right]$$
（该纯前向闭式与 `autograd.functional.hessian` 对角元吻合至 `2.20e-15`）。设 $j\ne e$ 的故障裕度 $\varepsilon_j=1-\delta_j r_j\to0^+$。若 $\delta_j$、$|C_{ej}|$、$\Delta p_{j,\mathrm{rms}}$、$\pi_j$ 与 $\lambda_{\text{fail}}$ 的上下界均为正，且正常压降有界，则 $\alpha_j=\Theta(\varepsilon_j^{-1})$、$\overline{(\Delta p_e^{(-j)})^2}=\Theta(\varepsilon_j^{-2})$，故该故障的曲率贡献为 $\Theta(\varepsilon_j^{-3})$（$L_e$ 固定）。总曲率还取决于其他故障的贡献。单点 $C_{ej}\ne 0$ 不保证此渐近条件；固定相对残余 $\rho>0$ 时更有 $\varepsilon_j\ge\rho$。

实现的 $D_e^2\,\partial_{D_e}^2\mathcal{J}$ 是供更新律使用的缩放曲率特征。完整对数坐标对角还含 $D_e\partial_{D_e}\mathcal{J}$，进一步限制到预算面也会改变曲率。

同时在真实 `polska` 预算单纯形上，当 $\gamma$ 从 $1.5 \to 1.0 \to 0.75 \to 0.5$ 时，条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$ 从 `22.5` 飙升 37 倍至 `830.1`（`λ_min: 3.13 → 0.41`，`λ_max: 70.3 → 342.2`）。

**推论与 Phase 2.35 最小机制消融实证结论**：
1. 无步长预处理的纯经典广义不动点受最硬近桥通道制约，被迫全局保守阻尼（15 步在 `polska` 仅至 `0.8341` [+14.6%]，在 12 张 SNDlib 平均 `+16.51%`，需 50–60 步方至 `+1.57%`）；
2. **一阶 vs 二阶的精确归因（5-Seed 消融，见 [phase2_35_ablation_results.md](../../outputs/phase2_35_ablation/phase2_35_ablation_results.md)）**：
   - **仅用定理 2+3 的纯一阶模型 `NeuralPhysarum_TI_1stOrder`（5,572 参数，关闭 $C^{\odot 3}, C^{\odot 4}$）** 在 12 张 SNDlib 上 15 步即达 **`+1.91 ± 0.29%`**（中位 `+1.08%`, `133.8 ms`），已以 95% 配对 CI **`[-3.22%, -0.40%]`** 显著击败 `L2O`（`+3.75 ± 3.92%`, `279.6 ms`），并在 `T=30` 达到全部模型最低均值 **`+1.13 ± 0.28%`**（中位 `+0.66%`）与 `OOD_N100` 最低 **`+1.05 ± 0.17%`**；
   - **叠加定理 4 精确二阶对角曲率后的 `NeuralPhysarum_TI_Full`（5,764 参数，+192 参数）** 专精**短步数（$T=15$）强刚度与大尺度加速**：在 `OOD_N100 (T=15)` 上以 95% 配对 CI **`[-0.64%, -0.22%]`** 统计显著优于纯一阶（`+1.98%` vs `+2.41%`），在最刚性的真实 SNDlib 骨干网 `zib54` 将误差从 `+7.92%` 砍半至 `+3.30%`（12 网均值 `+1.91% → +1.36%`）；而在 `T=30` 时两者统计打平（CI `[-0.13%, +0.28%]`），精准印证定理 4 作为**早期迭代刚度预处理器**的理论定位。

---

## 6. 定理 5：非线性流体动力学统一延拓（Hazen–Williams Content 变分律与零反传隐式伴随，Phase 2.4）

在市政供水管网（EPANET Hazen–Williams 湍流摩阻律）中，本构关系由线性欧姆定律退化为强非线性幂律（$\alpha = 1.852, \kappa = 4.8704, \omega_{\text{EPANET}} \approx 10.6745$）：
$$\Delta H_e = r_e(d_e)\,|Q_e|^{\alpha - 1} Q_e, \qquad r_e(d_e) = \frac{\omega L_e}{C_e^\alpha d_e^\kappa}$$
实现对管径盒与预算流形 $\mathcal{M}_{\text{box}} = \{ d \in [d_{\min}, d_{\max}]^M : \sum_e c_0 d_e^\gamma L_e = B \}$ 作硬投影（$\gamma = 1.5$），最低压力则作为软罚项，并逐工况审计达标。含高程时门槛为 $H_i-z_i\ge P_{\min}$。水网 $N-1$ 结果只覆盖保留水源可达性的缩径工况。

### 定理 5a（Content–Co-Content 严格凸变分律、不等水头多水库延拓与双右端零反传伴随）
引入流量空间光滑（$\epsilon_q = 10^{-14}\,\text{m}^3/\text{s}$）原始 **Hydraulic Content** 与一般多水库（含不等固定水头 $H_{\text{res},r}$）边界功修正变分泛函：
$$\tilde{\Psi}(Q; d) \triangleq \sum_{e=1}^M \frac{r_e}{\alpha+1}(Q_e^2 + \epsilon_q^2)^{(\alpha+1)/2} - \sum_{r \in \mathcal{R}} H_{\text{res},r}\,(B^T Q)_r$$
固定正管阻与 $\epsilon_q>0$ 时，$\tilde{\Psi}$ 在非空质量守恒仿射集上强凸且强制增长，故有唯一流量极小值。其驻点条件恢复与平滑 Content 一致的水头损失方程。若各用户节点均连到固定水头边界，水头也唯一。这个结论针对方程的解；GGA 返回状态前逐工况验算质量与水头损失残差，失败显式报错。严格凸性本身不提供 GGA 的全局收敛速度。

在多工况水力平衡 $(H^*(d), Q^*(d))$ 处，设节点水头违约惩罚为 $\mathcal{V}_{\text{head}}(H) = \sum_{i \in V_{\text{user}}} \psi(z_i + P_{\min} - H_i)$：
1. **单水库/等水头特例**（所有水库满足 $H_{\text{res},r} \equiv H_0$）：边界流移项 $\sum_r H_0 (B^T \partial_d Q)_r = -H_0 \mathbf{1}_u^T B_u^T \partial_d Q = 0$，故总水力耗散精确退化为纯粹局部包络恒等式 $\frac{\partial \mathcal{P}_{\text{diss}}}{\partial d_e} = -\frac{\kappa \gamma_w}{K d_e}\sum_k Q_{e,k}^* \Delta H_{e,k}^*$；
2. **一般不等水头多水库情形**（如 Pescara `53.08–57.00 m`、Modena `72.0–74.5 m`、Balerma `112–127 m`）：管径变动会重新分配不同水头水库的取水比例，边界功项 $H_r^T B_r^T \partial_d Q \ne 0$。复用同一次 GGA 切线阵 $J_{\tan}^{(k)} = B_{\text{user}}^T \operatorname{diag}(g_{\tan}^{(k)}) B_{\text{user}} \succ 0$ 做**双右端（2-RHS）前向 LU 伴随求解**：
$$J_{\tan}^{(k)} [\lambda_{\text{head}}^{(k)},\, \lambda_{\text{diss}}^{(k)}] = [-\nabla_H \mathcal{V}_{\text{head}},\, -B_{\text{user}}^T (g_{\Delta H,\text{diss}} + g_{\tan} \odot g_{Q,\text{diss}})]$$
则两项对管径 $d_e$ 的精确梯度（完全在 `torch.inference_mode()` 内、零推理期 `autograd`）为：
$$\frac{\partial \mathcal{V}_{\text{head}}}{\partial d_e} = \frac{\kappa}{K d_e}\sum_{k=1}^K g_{\tan,e,k} h_{f,e,k} (\lambda_{\text{head},u_e}^{(k)} - \lambda_{\text{head},v_e}^{(k)}), \qquad \frac{\partial \mathcal{P}_{\text{diss}}}{\partial d_e} = \sum_{k=1}^K \big(g_{Q,\text{diss},e,k} + \Delta\lambda_{\text{diss},e}^{(k)}\big)\frac{\kappa g_{\tan,e,k} h_{f,e,k}}{d_e}$$
双右端纯前向闭式与 `torch.autograd.grad` 隐式微分在单水库 Hanoi（`6.13e-16` / 含 $N-1$ `5.92e-12`）、三不等水头水库 Pescara（`5.37e-16` / 含 $N-1$ `1.38e-11`，FD `6.88e-07`）与四不等水头水库 Modena（`3.27e-16`）全部达到机器精度一致。

### 定理 5b（非线性广义 Physarum 流形 KKT 定律与不动点一致性预条件原则）
在盒约束等造价流形 $\mathcal{M}_{\text{box}}$ 上定义尺度不变边级无量纲 KKT 比值与自由内点集加权乘子：
$$r_e^{\text{NL}}(d) \triangleq \frac{-d_e\,\partial_{d_e}\mathcal{J}(d)}{\gamma c_0 d_e^\gamma L_e}, \qquad \bar{\nu}_{\mathcal{A}}(d) \triangleq \sum_{e \in \mathcal{A}} p_e(d)\,r_e^{\text{NL}}(d), \qquad \tau_e(d) \triangleq r_e^{\text{NL}}(d) - \bar{\nu}_{\mathcal{A}}(d)$$
对光滑的含压力罚项设计目标，KKT 条件要求存在同一乘子 $\nu$，使自由边 $r_e^{\text{NL}}=\nu$，下界边 $r_e^{\text{NL}}\le\nu$，上界边 $r_e^{\text{NL}}\ge\nu$。有自由边时可取 $\nu=\bar{\nu}_{\mathcal{A}}$；无自由边时，以 $[\max_{e\text{ 在下界}} r_e^{\text{NL}},\,\min_{e\text{ 在上界}} r_e^{\text{NL}}]$ 非空为准（空集合端点分别为 $-\infty$、$+\infty$）。

若实际驱动力在驻点为零，且扩展状态的动量初始化为零，则正对角预条件和无加性残差的动量更新保留该不动点。对于活跃盒边界，须另证实现的约束处理令驻点更新为零；对非零历史动量、有限离散步长和带加性残差的 TI，不由这一条件推出固定点、下降或收敛保证。

---

## 7. 数值机器精度核验总表

以下全部指标均可由 `python tests/test_theory_verification.py` 与 `python tests/test_hanoi_hydraulics.py` 在远端服务器一键复现（`float64`，详见 [theory_diagnostics_summary.json](../../outputs/theory_diagnostics/theory_diagnostics_summary.json)）：

| 理论命题 | 验证对象与测试规模 | 实测最大误差 / 数值指标 | 结论 |
|---|---|---|---|
| **定理 1a** ($D$-空间凸性 & 折点跳变) | 50 组跨折点随机对 ($\gamma \in \{0.5, 1.5\}$) + `polska` 折点子微分 | Jensen 严格成立 (`< 1e-13`)；折点左/右导数差匹配解析值 (`< 1e-6`) | **PASS** |
| **定理 1b** ($\gamma \ge 1$ 单纯形全局凸) | `polska` 切空间完整 Hessian | $\gamma=1.5 \Rightarrow \lambda_{\min}=3.13$ ($\kappa=22.5$)；$\gamma=1.0 \Rightarrow \lambda_{\min}=3.60$ | **PASS** |
| **定理 1c** ($k$-重并联叉式分岔与 $\lambda_c$) | $k \in \{2..5\}, \gamma \in \{0.35,0.5,0.75\}, \rho \in \{10^{-6},10^{-3},0.1\}$ | 全部二阶变分与 Hessian 误差 **`< 1e-12`**；$(\gamma=0.5,\lambda=0.5)$ 下 $e_2=+4.962, e_3=-1.004, e_4=-1.742$ | **PASS** |
| **定理 2a** (转移阻抗一阶/二阶闭式) | 多尺寸带 Padding 批图 + `abilene`/`polska` × 4 种 `(mode, weight)` | 相对 Autograd 梯度误差 **`5.07e-15`**；对角 Hessian 误差 **`2.20e-15`**；`u↔v`/Padding 泄漏 **`0.0`** | **PASS** |
| **定理 2b** (Twin-Rung 不可能性反例) | 7 节点 10 边双梯级图，13 维局部+杠杆+自冲击全同 | 特征差 **`2.89e-15`**；切向力相反 (`+0.0278` vs `-0.0163`)；收敛比 $D^*_{e_A}/D^*_{e_B}=$ **`1.8e5`** | **PASS** |
| **定理 3** (广义 KKT 与 Lyapunov 耗散) | `polska` 连续流 + 60/200 步纯前向广义不动点 | Lyapunov 精确内积误差 **`3.56e-16`**（FD **`8.63e-11`**）；60 步单调收敛至 **`0.72793`**（参考 `0.72792`）；内点 KKT `rel_std=` **`5.53e-12`** | **PASS** |
| **定理 4** (近桥三次曲率爆炸) | 3 节点三角傍路图，$\varepsilon_j \in [10^{-3}, 10^{-1}]$ | $\partial^2\mathcal{J}/\partial D_e^2$ 对 $\varepsilon_j$ 双对数回归斜率 **`-3.004` ~ `-3.011`**（理论 `-3.000`） | **PASS** |
| **定理 5** (非线性 GGA、多水库边界功与双右端伴随) | 5 座真实 EPANET 城市（Hanoi/Pescara/ZhiJiang/Modena/Balerma，$R=1\text{--}4$） | 5 城质量残差 **`≤4.44e-16`**，相对水头残差 **`≤7.98e-13`**；双右端纯前向伴随误差 **`3.27e-16`–`6.13e-16`**（含 $N-1$ **`5.92e-12`–`1.38e-11`**，Pescara FD `6.88e-07`） | **PASS** |
| **推论 3c** (大尺度复杂度与显存交叉) | 平面多商品图 $N \in \{50..500\}, M \le 1482, K=64$（RTX 4090） | $N=500$：`TI_Full` **`140.7 ms / 109.0 MB / +12.71%`** vs `TI_1st` `124.3 ms / 91.9 MB / +24.01%` vs `L2O` `301.7 ms / 20.3 MB / +16.50%` | **PASS** |

## 8. 共享神经更新与理论边界

### 8.1 共同坐标与反馈

对物理域 $k$，记 $\theta_{k,e}$ 为领域原生设计量（如电导或管径），$C_{k,e}$ 为边材料成本，$B_k$ 为总预算。以材料份额 $x_e=C_{k,e}(\theta_{k,e})/B_k$ 为共同坐标，则 $\sum_e x_e=1$。当材料成本可逆时，记 $\widehat J_k(x)=J_k(\theta_k(x))$。在目标和成本可微且 $C'_{k,e}(\theta_{k,e})>0$ 处，区分两种尺度的边际收益：

$$
m_{k,e}=-\frac{\partial_{\theta_{k,e}}J_k}{C'_{k,e}(\theta_{k,e})},
\qquad
g_{k,e}=-\partial_{x_e}\widehat J_k=B_k m_{k,e}.
$$

$m_{k,e}$ 是每单位材料带来的目标一阶下降量；$g_{k,e}$ 是同一个量在材料份额坐标下的表达。从自由边 $j$ 向自由边 $i$ 转移一小份额 $\delta$，目标的一阶变化为 $-\delta(g_{k,i}-g_{k,j})$。§4 的线性比值 $r_e=\gamma m_{k,e}$，§6 的非线性比值 $r_e^{\mathrm{NL}}=m_{k,e}$：转移阻抗和水力伴随给出同义反馈，输入策略前仍需按统一规则处理数值尺度。故障折点、上下界和全贴界按原问题的单侧条件或边界约束处理。

### 8.2 现行 Phase B：共享神经策略，保留原解析更新

两域用同一套神经权重读取共义反馈，每图每步输出一个有界正倍率。倍率作用于各域原有的解析提议：线性版保留固定点阻尼和回溯，水网版保留平滑、退火、限幅和投影。倍率为 1 时复现的是**各域原有的轨迹**。早期 NP-TI 与 NP-Adjoint 各有一个神经头，留作内部参照；现行模型共享一个头，仍以两套解析更新为基础。

单位倍率逐步恒等与零驱动、零历史时的静止性是独立的实现检验。非零历史可在切向驱动为零时推动更新；异构倍率经投影后也可能改变活跃集和驻点。§4 的固定自由集连续耗散律与 §6 的条件性不动点结论各按原条件使用。预算与设计边界由对应算子执行，压力另行核验。跨域效果由同结构分域对照、联合权重冻结后的逐域评估分别检验，口径见[共享策略方案](../../experiments/protocols/SHARED_NEURAL_POLICY_PLAN.md)和[执行记录](../../results/MAIN_TABLE_EXECUTION_2026-12-05.md)。

### 8.3 下一版候选：共同解析更新

**连续原型。** 对固定的非空自由集 $\mathcal A$，令 $a_e=x_e s_e>0$，其中 $s_e$ 是正倍率；固定其余边。用相同的权重确定预算乘子 $\nu_s=\sum_{e\in\mathcal A}a_e g_{k,e}/\sum_{e\in\mathcal A}a_e$，再令 $\dot x_e=a_e(g_{k,e}-\nu_s)$。于是 $\sum_{e\in\mathcal A}\dot x_e=0$，且在光滑区间内 $\dot{\widehat J}_k=-\sum_{e\in\mathcal A}a_e(g_{k,e}-\nu_s)^2\le0$。这与[已有连续推导](THEORY_FOUNDATION.md#41-连续原型)使用的是同一构造。全图正倍率只缩放连续速度；逐边倍率需要按新的权重重算预算乘子。

**离散候选。** 先令倍率为 1。在可逆的材料坐标中，用 $\mathcal C_k=\{x:\sum_e x_e=1,\ \ell_{k,e}\le x_e\le u_{k,e}\}$ 表示非空材料可行集，上下界由原问题转换得到（缺省上界可取 1），首版考虑正下界。用适用于单纯形的[熵镜像步](https://www.tau.ac.il/~becka/3.pdf)生成候选：

$$
x^+=\arg\min_{y\in\mathcal C_k}\left[-\eta\langle g_k(x),y-x\rangle+\sum_e y_e\log\frac{y_e}{x_e}\right],\qquad \eta>0.
$$

同一个子问题处理两域的材料守恒和边界。精确求解时，候选满足材料可行性；在可微点，$x^+=x$ 的一阶条件等价于 $\widehat J_k$ 在 $\mathcal C_k$ 上的一阶驻点条件，因为熵项在 $y=x$ 处的梯度是常向量，沿等预算方向的内积为零。有限步候选的任务目标和服务表现由重新解算检查，拟用共同回溯规则决定接受。压力等依赖物理状态的交付条件单独核验，不属于上述盒约束。

**验证顺序。** 本节是候选推导，现行 Phase B 配置与结果口径保持不变。下一步先在不学习的条件下验证离散预算与盒界、平滑内点和贴界驻点、故障折点与活跃集切换，再用相同任务、反馈及评测口径与两套历史解析更新比较，分别报告固定步数及等时质量。共同解析规则通过验证后，再检验共享神经调节；该版本的单位倍率将回到这条共同规则。
