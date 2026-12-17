# GenFP 理论扩展：非单调博弈与非守恒输运域

> **2026-12-14 神经主线。** [统一单骨架与域内接口](../method/GENFP_SINGLE_BACKBONE_2026-12-14.md)将微血管列为第一扩展候选，导热与辐射第二，Braess 仅作储备。下文原表中的“零改动”仅指解析材料镜像步，不能据此推断神经策略或水网预演已可直接迁移。

2026-12-06。本文在[统一理论基础](THEORY_FOUNDATION.md)的材料份额坐标与带权熵镜像更新框架下，将已讨论的两个正交扩展场景——**带 Braess 悖论的拥塞博弈容量分配**与**混合导热–辐射热网络**——纳入同一套抽象接口，并明确各自的物理平衡方程、伴随灵敏度、非光滑/病态边界与立项准入门槛。

> **2026-12-13 范围更新**　[总问题](GENFP_RESEARCH_RECONSTRUCTION_2026-12-09.md)允许在固定连接上演化材料分配，支持静态设计与同图事件。非均匀导热与辐射、[微血管灌注](GENFP_MICROVASCULAR_DOMAIN_SPEC_2026-12-13.md)是待选扩展，Braess 是可选储备。下文的伴随与 `material_mirror_step` 用于解析参照。若转入神经主线，需要规定公开观测、域内服务指标和反馈更新，并核验跨域适用性。

> **范围与状态声明**：本文属于**理论扩展规划与准入规范**，尚未实现代码或纳入当前两域（线性 Kirchhoff + 非线性水力）论文主表。两个扩展域均在线性与水网完成正式验收后再按本文 §4 的准入条件逐项立项，不改变现有主表与归档口径。

---

## 1. 为什么这两个场景能打破现有两域的数学假设

线性 Kirchhoff 与非线性 Hazen–Williams 水力均规定自由节点的净输入。固定注入线性网的耗散具有 Rayleigh 型单调性。多库异水头下改变管径会改变各库注入，水网耗散已可能反向变化，见[功率恒等式](GENFP_RESEARCH_RECONSTRUCTION_2026-12-09.md#34-整体效率与局部服务为什么会分离)。Braess 引入路径选择均衡，热网引入依赖节点状态的辐射散热。

| 物理/资源域 | 打破的假设 | 状态平衡 $F_k(z,x)=0$ | 材料边际收益 $g_{k,e}$ 的符号 | 服务交付门槛 $c_k \le 0$ | 共用算子是否需改动 |
|---|---|---|---|---|---|
| 线性 Kirchhoff（已有） | 基准域 | $A_{\mathrm{free}}^\top q=b_{\mathrm{free}},\ (Ah)_e = \frac{L_e}{D_e}q_e$ | 常规为非负（折点处双侧次梯度） | 材料预算 + 连通供需 | 现有基准 |
| 非线性水力（已有） | 非线性管损与逐点压力门槛 | $A_{\mathrm{free}}^\top q=b_{\mathrm{free}},\ (Ah)_e = R_e(d_e)\lvert q_e\rvert^{0.852}q_e$ | 可带符号（压损与欠压罚项耦合） | $\min_i (H_i-z_i)\ge P_{\min}$ 或逐节点 $H_i \ge H_{\min,i}$ | 现有基准 |
| **扩展一：Braess 拥塞博弈容量分配** | **打破 Rayleigh 单调性**（加粗边可能恶化全局目标） | 多 OD BPR **Wardrop 均衡**（Beckmann 势能 KKT 互补系统） | **严格可为负**（Braess 毒边 $g_e < 0$） | 材料盒预算 + 均衡残差（可选链路最大拥塞比） | **零改动**（直接进 `material_mirror_step`） |
| **扩展二：混合导热–辐射热网络** | **打破纯零和流守恒**（节点存在四次幂辐射散热源项） | $A_{\mathrm{free}}^\top q + \varepsilon_i\sigma A_i(T_i^4 - T_{\mathrm{env}}^4) = Q_i$ | **可带符号**（强导热路径向热点导热时可为负） | **峰值温度上界** $\max_{i\in V_{\mathrm{srv}}} T_i \le T_{\max}$ | **零改动**（直接进 `material_mirror_step`） |

核心统一性在于：[THEORY_FOUNDATION.md §4.2](THEORY_FOUNDATION.md#42-离散候选与神经自由度) 的带权熵镜像步

$$
x^+ = \mathop{\arg\min}_{y\in\mathcal X_k}
\left\{-\eta\langle g(x),y-x\rangle + \sum_e \frac{y_e\log(y_e/x_e)-y_e+x_e}{s_e}\right\}
$$

在数学与实现（[src/material_update.py](../../src/material_update.py)）上**原生支持任意实数符号的 $g_{k,e}\in(-\infty,+\infty)$**（通过图内参考偏移与单一预算乘子 $\nu$ 共同中心化）。新域只需实现自身的物理适配器（求解 $F_k(z,x)=0$、返回单位材料边际收益 $m_{k,e}$ 与服务判定 `service_feasible`），无需修改材料坐标、镜像求根、Armijo 接受或边响应网络结构。

---

## 2. 扩展场景一：带 Braess 悖论的拥塞博弈容量分配

### 2.1 问题设定与材料份额坐标

给定有向（或双向）候选路网/数据网 $G=(V,E)$ 与材料预算 $B$，待分配的连续设计量为边容量 $\theta_e = c_e \in [c_{\min,e}, c_{\max,e}]$（$c_{\min,e}>0$）。边建设/扩容成本为 $C_e(c_e) = \kappa_e L_e c_e^\gamma$（$\gamma > 0$），映射至共同材料份额：

$$
x_e = \frac{C_e(c_e)}{B} \in [\ell_e, u_e], \qquad \sum_{e\in E} x_e = 1.
$$

给定多组起讫点需求 $\{d_w > 0\}_{w\in\mathcal W}$，路径流 $f_p \ge 0$ 满足 $\sum_{p\in\mathcal P_w} f_p = d_w$，聚合边流量 $q_e = \sum_{p\ni e} f_p$。边延迟采用标准非线性 BPR 函数：

$$
t_e(q_e; c_e) = t_{0,e}\left(1 + \alpha_e\left(\frac{q_e}{c_e}\right)^{\beta_e}\right), \qquad t_{0,e}>0,\ \alpha_e=0.15,\ \beta_e=4.
$$

### 2.2 内层 Wardrop 均衡与外层社会目标（双层博弈）

- **内层平衡（自私路由 Wardrop 均衡）**：用户各自选择最短延迟路径，等价于最小化严格凸的 Beckmann 势能：

$$
q^*(x) = \mathop{\arg\min}_{q\in\mathcal Q(d)} \Phi_{\mathrm{Beck}}(q; c(x))
:= \sum_{e\in E}\int_0^{q_e} t_e(u; c_e)\,du
= \sum_{e\in E} t_{0,e}\left(q_e + \frac{\alpha_e}{\beta_e+1}\frac{q_e^{\beta_e+1}}{c_e^{\beta_e}}\right).
$$

  在 $t_{0,e}>0,\ \alpha_e>0,\ c_e>0$ 时，$\Phi_{\mathrm{Beck}}$ 对**聚合边流量** $q$ 严格凸，因此均衡边流量 $q^*(x)$ 唯一（注意：个体路径流 $f^*$ 或分商品边流未必唯一，实现与伴随推导必须注意这一点，不能把非唯一的路径分解当成唯一状态）。

- **外层系统目标（社会总延迟，可叠加 $N-1$ 缩容故障）**：规划者最小化社会总出行时间：

$$
\widehat J_{\mathrm{soc}}(x) = H_{\mathrm{soc}}(q^*(x), c(x)) = \sum_{e\in E} q_e^*(x)\,t_e\big(q_e^*(x); c_e(x)\big),
$$

  若纳入扰动韧性，可按统一口径加权单边缩容工况 $c_e \mapsto \rho_{\mathrm{fail}} c_e$（$\rho_{\mathrm{fail}}\in(0,1)$）的社会总延迟。

- **为什么会出现 Braess 悖论（$g_e < 0$）**：内层最小化的是 $\int t_e$，外层最小化的是 $q_e t_e$（社会边际延迟 $t_e + q_e t'_e \ne t_e$）。由于目标错配，外层目标 $\widehat J_{\mathrm{soc}}(x)$ 一般**非凸且不满足 Rayleigh 单调性**。

### 2.3 隐式伴随灵敏度与非光滑边界

在满足**严格互补条件**的活跃路径集合 $\mathcal P^+ = \{p : f_p^* > 0\}$ 上（或等价的活跃边–商品 KKT 约化系统上），均衡条件构成光滑隐函数 $F_{\mathrm{UE}}(z^*, x) = 0$。沿用统一伴随形式 $F_z^\top \lambda = H_z$，对原生容量的全导数分解为两项：

$$
\frac{\partial J_{\mathrm{soc}}}{\partial c_e}
= \underbrace{q_e^*\,\frac{\partial t_e(q_e^*; c_e)}{\partial c_e}}_{\text{直接扩容减拥堵 } (<0)}
+ \underbrace{\text{自私重路由伴随项 } (-F_{c_e}^\top \lambda)}_{\text{可能严格为正且幅值更大}}.
$$

换算至材料份额坐标得 $m_e = -\frac{\partial_{c_e} J_{\mathrm{soc}}}{C'_e(c_e)}$ 与 $g_e = B m_e$：

- **Braess 毒边见证**：在经典 Braess 菱形网络及多层拥塞网格中，高流量的「捷径边」由于诱导自私用户涌入瓶颈路段，会出现重路由伴随项压过直接减拥堵项，导致 $\partial_{c_e} J_{\mathrm{soc}} > 0 \implies g_e < 0$。
  - 传统流量正反馈（如 Tero 幂律 $c_e \propto q_e^\mu$）看到捷径上高流量 $q_e^*$ 会持续对其扩容，掉进 Braess 陷阱；
  - GenFP 将带符号的 $g_e < 0$ 直接送入带权熵镜像步，同一步自动将毒边材料转移给真正缓解社会总延迟的边，直至把毒边压回下界 $\ell_e$。
- **非光滑活跃集切换边界**：当某条路径刚进入或退出活跃集 $\mathcal P^+$（互补退化点）时，$\widehat J_{\mathrm{soc}}(x)$ 仅分段光滑。立项实现必须：（1）检查内层 Wardrop 均衡的相对对偶间隙与互补残差，未收敛状态拒绝进入伴随；（2）在活跃集退化切换点不假定全域 $C^1$，通过候选重算与 Armijo 接受校验实际下降，与线性故障折点保持同一严谨口径。

---

## 3. 扩展场景二：混合导热与辐射热网络

**2026-12-16 更新。** [T0 单图接口验证](../../results/GENFP_THERMAL_T0_2026-12-16.md)已通过。双支路初始净辐射为零而响应随有效辐射面积改变；公开边界属性对首步可辨识性有独立作用。T0 使用热源加权平均温升与受保护温度上限分立的口径，原 §3.3 的峰值搜索仍保留为可选定义。扩域模型与性能比较未启动。

### 3.1 问题设定与非守恒平衡方程

给定热传导网络 $G=(V,E)$，节点温度 $T_i > 0$（开尔文），环境温度 $T_{\mathrm{env}} > 0$，定温边界节点集为 $\mathcal D \subset V$（给定 $T_i = T_{\mathrm{fix},i} > 0$），自由节点集 $V_{\mathrm{free}} = V \setminus \mathcal D$。每条导热路径的连续设计量为截面积/导热系数 $\theta_e = k_e \in [k_{\min,e}, k_{\max,e}]$，边热导 $G_e(\theta_e) = \theta_e / L_e$，边材料成本 $C_e(\theta_e) = \kappa_e L_e \theta_e^\gamma$，同样映射到 $\mathcal X_k = \{x : \mathbf 1^\top x = 1,\ \ell_e \le x_e \le u_e\}$。

边导热流为 $q_e = G_e(\theta_e)(AT)_e$，节点具备非线性 Stefan–Boltzmann 辐射散热 $\phi_{\mathrm{rad},i}(T_i) = \varepsilon_i \sigma A_i (T_i^4 - T_{\mathrm{env}}^4)$（$\varepsilon_i \in [0,1]$、$\sigma>0$、$A_i \ge 0$）。自由节点的稳态能量平衡打破了纯零和流守恒：

$$
F_{\mathrm{th},i}(T, x) := \big(A_{\mathrm{free}}^\top q(T; \theta(x))\big)_i + \varepsilon_i \sigma A_i\big(T_i^4 - T_{\mathrm{env}}^4\big) - Q_i = 0, \qquad i \in V_{\mathrm{free}}.
$$

**神经接口中的等价表示。** 可引入一个温度固定为 $T_{\mathrm{env}}$ 的环境节点，对每个有效辐射点添加一条不可分配材料的环境交换边，带符号通量为 $q_{i,\mathrm{env}}=\varepsilon_i\sigma A_i(T_i^4-T_{\mathrm{env}}^4)$。此处 $A_i$ 与发射率给定。将该通量计入节点净流出即可恢复扩展图上的能量账本，原方程与辐射边只能计一次。预算投影只作用于可设计导热边。温度低于环境时通量反向，环境不一定总是冷端。

热服务余量取 $T_i^{\max}-T_i$。同一条散热干线可以同时缓解多个热点，也可能把热量引向受保护区域。因而不能简单反转水网传信方向。冻结温度预演只反映导热边变化在当前温度场上引起的通量失配；温度重平衡后辐射量还会改变。该表示是域内建模建议，尚无神经迁移结果。

### 3.2 热势严格凸性、Hessian 正定与断边连通性条件

在正温度区域 $\{T_{\mathrm{free}} > 0\}$ 上，定义自由节点的热势函数：

$$
\Phi_{\mathrm{th}}(T_{\mathrm{free}}; x)
= \frac{1}{2}\sum_{e\in E} G_e(\theta_e)\big((AT)_e\big)^2
+ \sum_{i\in V_{\mathrm{free}}} \varepsilon_i\sigma A_i\left(\frac{T_i^5}{5} - T_{\mathrm{env}}^4 T_i\right)
- \sum_{i\in V_{\mathrm{free}}} Q_i T_i.
$$

其梯度恰为平衡残差 $F_{\mathrm{th}}(T, x)$，Hessian（即雅可比 $F_T$）为：

$$
J_T(T, x) = \nabla_{T_{\mathrm{free}}}^2 \Phi_{\mathrm{th}}(T_{\mathrm{free}}; x)
= L_{\mathrm{free}}(G(\theta)) + \operatorname{diag}\!\big(4\varepsilon_i\sigma A_i T_i^3\big).
$$

- **正定与唯一性充要条件**（须在常态与**每个断边/缩容故障工况**下重新检查）：在 $\{T>0\}$ 上 $J_T \succ 0$ 当且仅当有效导热图的**每一个连通分量**都至少包含一个定温边界节点（$i\in\mathcal D$）**或**至少一个有效正辐射散热节点（$\varepsilon_i A_i > 0$）。
  - 若断边后产生既无定温边界又无辐射散热的孤立子图，且子图总净热输入 $\sum Q_i \ne 0$，则稳态解不存在（温度发散），适配器必须按断供/无解拦截，不得强行求解或混入平均目标；
  - 另须注意：在多定温边界或辐射散热存在时，图论上的「桥边」切线杠杆率未必取 1，特征与拓扑归因须直接由精确切线矩阵 $J_T^{-1}$ 定义。
- **求解器收敛口径**：Newton 法的二次收敛仅是局部性质；实现必须采用保持 $T > 0$ 的阻尼 Newton（对 $\Phi_{\mathrm{th}}$ 或残差做 Armijo 线搜索），并在进入伴随前强制校验逐节点能量平衡残差。

### 3.3 热点目标、隐式伴随与服务门槛

- **任务目标与服务交付分离**：搜索目标采用可微平滑峰值温度（如 $\tau \log\sum_{i\in V_{\mathrm{srv}}}\exp(T_i/\tau)$）或温升罚项，并可叠加 $N-1$ 导热故障工况的应急温升；最终候选的**服务可行性**单独按严格热点上界判定：

$$
c_{\mathrm{th}}(T) := \max_{i\in V_{\mathrm{srv}}} T_i - T_{\max} \le 0.
$$

  这与水网常态最低压力下界 $\min_i (H_i - z_i) \ge P_{\min}$ 恰好对偶，可直接复用 [src/genfp_rollout.py](../../src/genfp_rollout.py) 中「终态 `last` 与最佳已核验达标交付 `best_service` 分离」的同一机制。
- **隐式伴随与带符号材料收益**：复用收敛时的对称正定矩阵 $J_T$，仅需一次线性求解 $J_T \lambda = \nabla_{T_{\mathrm{free}}} H_{\mathrm{th}}$（$\lambda|_{\mathcal D}=0$），即得精确原生梯度：

$$
\frac{\partial J_{\mathrm{th}}}{\partial \theta_e}
= \frac{\partial H_{\mathrm{th}}}{\partial \theta_e} - \frac{\partial G_e}{\partial \theta_e}(AT)_e (A\lambda)_e,
\qquad
m_e = -\frac{\partial_{\theta_e} J_{\mathrm{th}}}{C'_e(\theta_e)},\quad g_e = B m_e.
$$

  当强化某条导热边会把更高热流从热源引入受保护的关键热点时，$(AT)_e(A\lambda)_e < 0$，从而出现 $g_e < 0$——同样无需修改镜像算子即可正确缩减该边。

---

## 4. 两个扩展域的立项准入门槛（未过闸不开训练）

**立项顺序（2026-12-07）**：按[投稿执行方案](../../experiments/protocols/GENFP_ICML2027_EXECUTION_PLAN_2026-12-07.md#2-任务顺序与停走条件)，改进的神经模型在合成线性、真实线性迁移与非线性水网三组均胜出后，才择一启动扩展。以下是新域自身的技术准入要求，当前作为理论储备。

任一扩展域在接入 `run_genfp` 或启动神经策略训练前，必须先独立通过以下四道验证关口（与 [GENFP_CLOSURE_PROTOCOL.md](../method/GENFP_CLOSURE_PROTOCOL.md) 同口径）：

1. **物理求解器与参考解可复核**：
   - *Braess 域*：内层 Wardrop 均衡在经典 Braess 4 节点 5 边图及多 OD 网格上相对对偶间隙与互补残差达到 FP64 严格容差；建立独立多起点/SLSQP 参考解。
   - *热网域*：常态与断边故障下逐分量检验定温/辐射可达性，逐节点能量平衡残差达标，非法孤立高温分量被明确拦截；建立独立多起点参考解。
2. **一阶伴随灵敏度逐位/差分校验**：
   - 隐式伴随求出的 $g_e$ 在内点与盒界释放点对高精度中心差分（或 FP64 自动微分）相对误差需达到预登记容差；Braess 路径活跃集切换点需做双侧方向验证。
3. **标志性机理反例通过（单位倍率解析 GenFP）**：
   - *Braess 域*：在经典 Braess 构造图上，验证 $g_{\mathrm{shortcut}} < 0$，且单位倍率 `material_mirror_step` 自动将捷径边压至下界 $\ell_e$ 并严格降低社会总延迟，同时对照朴素流量正反馈陷入 Braess 退化。
   - *热网域*：在含辐射与多定温边界的热点图上，验证断边应急温升与 `service_feasible`（$\max T_i \le T_{\max}$）严格一致，且最佳达标交付不被后续超温迭代覆盖。
4. **神经策略与外部对照口径**：
   - 仅在上述 1–3 项全部通过后，再复用同一 `EdgeResponse` / `MarginalHistoryResponse` 架构做本域合成训练与留出评估，优先对照同算子单位倍率，再按需补充独立外部学习基线。

---

## 5. 备忘：其他已讨论但暂不立项的外延方向

此前头脑风暴中还记录过两类潜在外延，当前仅作概念留档，不排入近期实验：

- **无源汇图谱 / 算力通信带宽分配**：打破「显式 OD 源汇流」，以 $\operatorname{Tr}(L(x)^+)$（A-optimal 有效电阻/去中心化共识方差）或 $\log\det(L(x)+\mu I)^{-1}$ 为外层目标，材料边际收益同样有纯前向闭式，适合未来对接分布式训练通信拓扑场景。
- **在线非平稳资源分配**：打破「静态已知工况集合」，需求与故障按时间步 $\omega_t$ 漂移或突变，以动态累积遗憾（Dynamic Regret）与突变恢复速度评估适应能力，直接对应 [GENFP_RESEARCH_DIRECTION.md](../method/GENFP_RESEARCH_DIRECTION.md#2-genfp-与学习的关系) 中提到的在线学习形式化。
