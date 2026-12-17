# 交换型 GenFP 模型设计与同预算协议（Exchange-Law GenFP）

- **日期**：2026-12-07
- **定位**：GenFP 是统一理论框架，`Unit` / `Fixed` 是解析参考，`UniversalDyn7`（0-hop）与一跳倍率头（`neighborhood`）是倍率型神经参考；本协议单列**交换型神经模型**，从资源守恒的边间交换律 $\dot x_i = \sum_j w_{ij}(g_i - g_j)$ 直接出发，让 GNN 学习**边与边之间的对称非负交换强度 $w_{ij}$**。
- **关联入口**：理论基础 [THEORY_FOUNDATION.md](../theory/THEORY_FOUNDATION.md)、统一设计 [GENFP_MODEL_SPEC.md](GENFP_MODEL_SPEC.md#本轮以后怎么改)、原型实现 [genfp_exchange.py](../../src/genfp_exchange.py)、结构与反例门控 [test_genfp_exchange.py](../../tests/test_genfp_exchange.py)。

---

## 1. 连续原型：从边间交换律到解析参考恢复

对有效边集合 $E$（$|E| = M$），令边间交换矩阵 $W = (w_{ij})_{i,j \in E}$ 满足**对称非负** $w_{ij} = w_{ji} \ge 0$，对应的交换图拉普拉斯为 $(L_W)_{ii} = \sum_{j \ne i} w_{ij}$、$(L_W)_{ij} = -w_{ij}$（$i \ne j$）。连续材料交换动力学定义为：

$$
\dot x_i = \sum_{j \in E} w_{ij}(x, g)\,(g_i - g_j), \qquad \text{即} \quad \dot x = L_W\, g.
$$

### 1.1 交换强度的双通道参数化（全局参考池 + 局部线图交换）

令 $\mathcal{E}_{\mathrm{LG}} = \{(i, j) \in E \times E : i \ne j,\; i \text{ 与 } j \text{ 共享至少一个有效节点}\}$ 为候选图的线图邻接边集，$\deg_{\mathrm{LG}}(i)$ 为边 $i$ 的线图度数。用统一的 7 通道材料动力学特征 $\phi_i \in \mathbb{R}^7$ 经共享编码器得 $h_i = \mathrm{MLP}_{\mathrm{enc}}(\phi_i)$，再对每条线图邻边 $(i, j) \in \mathcal{E}_{\mathrm{LG}}$ 用端点置换对称读出计算对数调制量：

$$
z_{ij} = \mathrm{MLP}_{\mathrm{pair}}\!\left(\tfrac{1}{2}(h_i + h_j),\; |h_i - h_j|\right) \equiv z_{ji},
$$

其最终线性层**零初始化**（$z_{ij} \equiv 0$）。定义尺寸一致的局部增益上界 $\beta_{ij} = \log\!\big(1 + \kappa\, c_{ij}\big)$，其中 $c_{ij} = \frac{M}{\sqrt{\max(\deg_{\mathrm{LG}}(i),1)\,\max(\deg_{\mathrm{LG}}(j),1)}}$（使局域邻边总权重在任意图规模 $M$ 下均与全局池保持同阶 $O(1/M)$）。交换强度定义为：

$$
w_{ij}(x, g) = \alpha_0\, x_i x_j \cdot \begin{cases}
\exp\!\big(\beta_{ij}\,\tanh(z_{ij})\big), & (i, j) \in \mathcal{E}_{\mathrm{LG}}, \\
1, & (i, j) \notin \mathcal{E}_{\mathrm{LG}},
\end{cases}
\qquad \alpha_0 > 0.
$$

**因子化全局参与度扩展（v2，`--use-node-participation --max-local-log 1.0`）**：在保持零初始化精确恢复与全连通非负对称的前提下，为每条边加入零均值对数参与度 $s_i = B_{\mathrm{node}}\tanh(\tilde s_i - \bar{\tilde s}) - \text{mean}$ ($B_{\mathrm{node}} = 0.5$，零初始化)，并对局部对幅度设上限 $B_{\mathrm{loc}} = 1.0$ 以抑制稀疏图方差：

$$
w_{ij}^{\mathrm{v2}}(x, g) = \alpha_0\, x_i x_j\,\exp(s_i + s_j) \cdot \exp\!\Big(\mathbf{1}[(i,j)\in\mathcal{E}_{\mathrm{LG}}]\,\min(\beta_{ij}, B_{\mathrm{loc}})\,\tanh(z_{ij})\Big).
$$

### 1.2 四项理论性质

1. **解析参考精确恢复**：当神经网络处于零初始化（$z_{ij} \equiv 0$）时，$\exp(0) \equiv 1$，故 $w_{ij} \equiv \alpha_0 x_i x_j$。由 $\sum_{j \in E} x_j = 1$ 直接得到
   $$
   \dot x_i = \alpha_0 \sum_{j \in E} x_i x_j (g_i - g_j) = \alpha_0 x_i \left(g_i - \sum_{j \in E} x_j g_j\right) = \alpha_0 x_i (g_i - \nu_x),
   $$
   在 $\alpha_0 = 1$ 与 $\alpha_0 = c$ 时分别精确恢复 [THEORY_FOUNDATION.md §4.1](../theory/THEORY_FOUNDATION.md#41-连续原型) 的 `Unit` 与 `Fixed(c)` 连续原型；同时 $\left.\frac{\partial w_{ij}}{\partial z_{ij}}\right|_{z_{ij}=0} = \alpha_0 x_i x_j \beta_{ij} > 0$，保证零初始化处梯度严格非零且处处 $C^\infty$ 光滑。
2. **精确预算守恒**：因 $w_{ij} = w_{ji}$，对任意实向量 $g$ 均有 $\mathbf{1}^\top \dot x = \frac{1}{2}\sum_{i,j}(w_{ij} - w_{ji})(g_i - g_j) \equiv 0$，材料总份额恒为 $1$。
3. **严格 Lyapunov 下降**：在目标可微内点，
   $$
   \frac{d\widehat J}{dt} = -\langle g, \dot x \rangle = -g^\top L_W g = -\frac{1}{2}\sum_{i,j \in E} w_{ij}(g_i - g_j)^2 \le 0.
   $$
   由于所有有效边对均满足 $w_{ij} \ge \alpha_0 x_i x_j e^{-\beta_{ij}} > 0$，交换图 $W$ 在正份额边上**永远全连通**；因此在内点 $\dot{\widehat J} = 0 \iff g_i = g_j\;(\forall i, j)$，绝不出现局部断连伪驻点。
4. **盒界与边界释放（KKT 一致性）**：不能把贴界边一律冻结。正确方式是将盒约束 $\ell_i \le y_i \le u_i$ 直接写入成对通量变分子问题（见 §2），由对偶乘子 $\phi_i \in N_{[\ell_i, u_i]}(y_i)$ 自动决定贴界边何时保持、何时释放。

---

## 2. 离散实现：盒约束成对通量变分算子与隐式微分

给定当前可行份额 $x \in \mathcal{X}_k$、右侧收益 $g^+$（及故障折点处的左侧收益 $g^- \ge g^+$）、步长 $\eta > 0$ 与对称正交换矩阵 $W$，离散候选 $y^\star$ 定义为严格凸的**成对通量变分子问题**的唯一解：

$$
\min_{f_{ij} = -f_{ji}} \; \sum_{i < j} \left[ \frac{f_{ij}^2}{2\,\eta\, w_{ij}} \right] - \eta^{-1} \cdot \eta\,\psi_{\mathrm{dir}}\!\left(\sum_j f_{ij}\right) \quad \text{s.t.}\quad \ell_i \le x_i + \sum_{j \in E} f_{ij} \le u_i,
$$

在光滑点（$g^- = g^+ = g$）等价于：

$$
y^\star = \mathop{\arg\min}_{y \in \mathcal{X}_k} \left\{ -\eta\langle g, y - x \rangle + \frac{1}{2}(y - x)^\top L_W^\dagger (y - x) \right\},
$$

其精确 KKT 系统以边界法锥对偶势 $\phi \in \mathbb{R}^M$ 表示为：

$$
y^\star = x + \eta\, L_W(g - \phi^\star), \qquad \ell_i \le y_i^\star \le u_i, \qquad \phi_i^\star \begin{cases} = 0, & \ell_i < y_i^\star < u_i, \\ \le 0, & y_i^\star = \ell_i, \\ \ge 0, & y_i^\star = u_i. \end{cases}
$$

*(遇故障折点 $g^-_i > g^+_i$ 时，[genfp_exchange.py](../../src/genfp_exchange.py) 通过精确 Fenchel 对偶方向子问题 `_solve_exchange_qp_kink_1d` 求解 $\min_q \frac{\eta}{2}q^\top L_W q + \sum_i h_i^\star(-q_i)$，保证增边用 $g^+_i$、减边用 $g^-_i$、折点锁边 $y_i=x_i$ 时 $q_i^\star\in[g^+_i, g^-_i]$，已由 Gate E7 反例与跨折点 `gradcheck` 验证与协议完全一致。)*

### 离散算子的五项硬保证
1. **自动守恒**：因 $L_W \mathbf{1} = 0$，对任意 $\phi$ 均有 $\mathbf{1}^\top y^\star = \mathbf{1}^\top x = 1$（实测 FP64 残差 $\le 10^{-13}$）。
2. **严格盒界与精确释放**：$y^\star = x \iff \exists \nu \in \mathbb{R}$ 使自由边 $g_i = \nu$、下界边 $g^+_i \le \nu$、上界边 $g^-_i \ge \nu \iff$ 公共交换残差 $\Delta_{\mathrm{exch}}(x) = 0$。当 $x=(0.2, 0.8)$ 全贴界且 $g=(1, 0)$ 时，$y^\star$ 严格释放两条边并把材料从边 2 转移到边 1。
3. **严格一阶下降**：比较 $y^\star$ 与零通量可行点 $f=0$（$y=x$），得
   $$
   \langle g, y^\star - x \rangle \ge \frac{1}{2\eta}\sum_{i < j}\frac{(f_{ij}^\star)^2}{w_{ij}} > 0 \qquad (\forall\, \Delta_{\mathrm{exch}}(x) > 0),
   $$
   因而必存在满足 Armijo 条件的有限步长 $\eta > 0$，可直接接入现有 `run_genfp` 回溯与物理重算闭环。
4. **FP64 精确求解（PDAS / 活动集牛顿 + 对偶近端回退）**：在给定活跃集 $A = L \cup U$ 与自由集 $F = E \setminus A$ 上，$\phi_F = 0$，而 $\eta L_{W,AA} \phi_A = x_A - y_A^{\mathrm{bound}} + \eta (L_W g)_A$ 是严格对称正定线性方程组（当 $F \ne \emptyset$）；若 $F = \emptyset$（全贴界），取固定参考规范求最小范数解并检查是否存在满足 $\phi_L \le 0 \le \phi_U$ 的常数平移，否则释放违约最重的一条边进入 $F$。通常 2–6 步收敛至 $10^{-13}$。
5. **固定活跃集隐式 VJP（端到端可微）**：在已收敛的 $(y^\star, \phi^\star, F, A)$ 处，记上游梯度为 $u = \partial \mathcal{L} / \partial y^\star$，令 $\tilde u_F = u_F$ 并解 $\tilde u_A = -L_{W,AA}^{-1} L_{W,AF} u_F$（若 $F = \emptyset$ 则 $\tilde u = 0$），则
   $$
   \frac{\partial \mathcal{L}}{\partial x} = \tilde u, \qquad \frac{\partial \mathcal{L}}{\partial w_{ij}} = \eta\,(\tilde u_i - \tilde u_j)\,\big((g_i - \phi_i^\star) - (g_j - \phi_j^\star)\big).
   $$

---

## 3. 必须通过的跨分量反例

构造两类反例（均已编入 [test_genfp_exchange.py](../../tests/test_genfp_exchange.py) 自动验收）：
1. **双连通分量共享全局预算**：分量 $C_1$（边 $0, 1$）与分量 $C_2$（边 $2, 3$）之间无任何公共节点，所有边处于内点 $x_e = 0.25$，边际收益 $g = (2.0, 2.0, 1.0, 1.0)$，真实交换残差 $\Delta_{\mathrm{exch}} = 1.0 > 0$。
   - **纯局部交换对照（$\alpha_0 = 0$，仅线图邻边）**：$C_1$ 内 $g_0 - g_1 = 0$，$C_2$ 内 $g_2 - g_3 = 0$，故 $L_{W^{\mathrm{loc}}} g \equiv 0 \implies y_{\mathrm{loc}} = x$，**错误判为平衡（伪驻点）**。
   - **本文双通道交换算子（$\alpha_0 > 0$）**：通过全局参考池直接将材料从 $C_2$ 转向 $C_1$，严格满足 $\sum_{i \in C_1} (y_i^\star - x_i) > 0$ 与 $\langle g, y^\star - x \rangle > 0$。
2. **单连通图但细桥贴界扼流（Pinned Thin-Bridge Bottleneck）**：一条 3 边链图 $e_0 - e_{\mathrm{bridge}} - e_2$，桥边 $e_{\mathrm{bridge}}$ 贴在极小下界 $x_1 = \ell_1 = 10^{-4}$ 且收益最低（$g_1 = 0.0$），两端边在内点 $x_0 = x_2 \approx 0.5$ 且 $g_0 = 1.0 > 0.2 = g_2$。
   - **纯局部 $x_i x_j$ 交换对照（仅线图邻边）**：虽然变分对偶乘子 $\phi_1 < 0$ 可让桥边充当零净变化中继，但局部电导 $w_{01} = x_0 x_1 = O(\ell_1) \sim 10^{-4}$ 被细桥严重扼流，单步跨桥转移量被压到 $< 5\times 10^{-4}$（且若改用无对偶中继的朴素局部截断步则完全停滞）。
   - **本文双通道交换算子（$\alpha_0 > 0$）**：通过全局通道 $w_{02} = \alpha_0 x_0 x_2 = O(0.25)$ 直接跨越贴界细桥完成 $e_2 \to e_0$ 的 $O(1)$ 材料转移（超过纯局部转移量 100 倍以上），同时精确保持 $y_1^\star = \ell_1$。

---

## 4. 独立同预算对照协议

- **任务与切分**：线性 Suite A `0.5/0.5`，严格复用原 192/32 合成切分、48 图独立密/疏验证与 5 种子 `0–4`。
- **同预算与对照**：部署 15 步，共用 `run_genfp` 回溯与物理重算核验；与 `Mirror-Unit`、`Mirror-Fixed (1.5)`、`Exchange-Ref (z=0)`、`Dyn7 (pointwise)`、`Dyn7 + 1-hop (neighborhood)` 同台比较。
- **验收顺序**：先全绿通过 `test_genfp_exchange.py`（反例、边界释放、守恒/下降、`gradcheck`、线性+水网 15 步回路），再在独立密/疏验证与 50 步平衡残差诊断中核验相对 `Dyn7` 与 `1-hop` 的净收益，过门槛后再冻结权重评真实网。
