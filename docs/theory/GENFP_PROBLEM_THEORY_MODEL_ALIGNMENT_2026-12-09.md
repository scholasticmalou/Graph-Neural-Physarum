# GenFP 问题、理论与神经模型重新对齐

2026-12-09。本文记录固定支持阶段的问题定义及解析更新与神经动作的数学联系。分域推导见 [THEORY_FOUNDATION.md](THEORY_FOUNDATION.md) 和 [THEORY_DOMAIN_DERIVATIONS.md](THEORY_DOMAIN_DERIVATIONS.md)。已执行模型见 [Neural Physarum v2 规格](../method/GENFP_NEURAL_PHYSARUM_SPEC_2026-12-08.md)。

> **范围（2026-12-09）**：本文记录固定图材料分配及历史模型的数学关系。当前主问题与任务分工见[五问七要素研究重构](GENFP_RESEARCH_RECONSTRUCTION_2026-12-09.md)。

**本轮结论**：研究对象不是从空间中生成一张新拓扑，而是在固定候选图上，以固定总材料份额连续调整边强度。GenFP 的理论核心是物理解算、材料边际收益和预算竞争；Neural Physarum 是在同一材料状态空间上学习边级动作的策略。两者可以有严格的一阶联系，但神经模型不自动继承解析 GenFP 的下降保证。本文补出这个联系，并据此重新规定问题、模型职责和下一项机制证据。

## 1. 五问

### Q1. 问题是什么

给定固定候选图 \(G=(V,E)\)、总材料预算 \(B_k\)、边级成本函数与设计界、物理域 \(k\) 的平衡方程、常态需求及任务指定的扰动场景。求连续材料份额 \(x\)，使有限次物理解算后的设计在任务评分下有竞争力，并满足预算、设计界及明确规定的服务交付要求。

若原生边设计为 \(\theta_e\)，成本为严格递增的 \(C_{k,e}(\theta_e)\)，则

$$
x_e=\frac{C_{k,e}(\theta_e)}{B_k},\qquad
\mathcal X_k=\{x:\mathbf 1^\top x=1,\;\ell_{k,e}\le x_e\le u_{k,e}\}.
$$

每个常态或扰动场景 \(\omega\) 由物理平衡

$$
F_{k,\omega}(z_{k,\omega},x)=0
$$

确定状态。图拓扑在本研究的当前问题中固定；学习与更新改变的是连续边权，不做 hard top-k、边生灭或空间候选边搜索。

**服务要求与评分目标必须分开定义。** 若服务为硬约束，问题是

$$
\min_{x\in\mathcal X_k} J_k(x)\quad\text{s.t.}\quad c_{k,\omega}(z_{k,\omega}(x),x)\le 0.
$$

若服务违约只进入平滑罚项，则实际优化的是

$$
J_{k,\tau}(x)=J_{k,\mathrm{physical}}(x)+\kappa P_\tau(x),
$$

并应把硬达标率作为独立结果报告。当前水网实现属于第二种：`compute_hanoi_objective` 将常态欠压罚项与 N-1 项计入 `total`，而常态最大欠压不超过 `1e-4 m` 才单独记为服务达标；`BoxSoftmax` 只保证材料预算与边界，不把压力可行性变成更新时的硬约束。因此，当前结果不能表述为“在压力可行集合上求得最优设计”。后续若要主张硬约束优化，须先改写问题和候选选择规则，不能只换一个训练损失。

当前任务的扰动语义也由场景定义：线性网络采用给定的残余导电故障评分；水网采用预定管段缩径 N-1 评分和常态压力门槛。共同理论统一材料坐标和更新形式，不把不同故障模型伪装成同一物理过程。

**研究难点**：边的价值具有系统外部性。提高一条边的材料，会改变所有场景的全网平衡和故障后重分流；单凭该边常态流量或自身故障冲击，未必能识别它对其他故障场景的备援价值。问题的研究对象因此是“在指定物理和故障协议下，如何形成有依据的连续材料适应”，不是泛化的“用神经网络刷低目标值”。

### Q2. 前人解决了什么，留下了什么具体问题

| 近邻工作 | 已建立的能力 | 对本研究主张的约束 |
|---|---|---|
| Tero, Kobayashi & Nakagaki, 2007, *Journal of Theoretical Biology* 244:553–564 | 用管道导通状态随流量反馈增长/衰减的动力学描述 Physarum 路径适应；更新式为流驱动增长减去衰减项。 | “流动改变边强度、边强度反过来改变流动”以及 Physarum 式连续适应不是本项目首创。原模型的资源/流量设定也不等同于本项目的固定材料单纯形。 |
| Tero et al., 2010, *Science* 327:439–442 | Physarum 与其生物启发模型在东京铁路类网络上展示成本、运输效率、故障容忍之间的权衡。 | 不能声称首次将仿生自适应与韧性网络设计结合，也不能把“局部适应产生容错网络”作为独占贡献。 |
| Katifori, Szöllősi & Magnasco, 2010, *Physical Review Letters* 104:048704 | 显式把随机边损伤纳入输运网络优化；损伤和负载波动可使最优网络产生环路冗余。 | “把故障纳入目标后会形成冗余”已是明确理论结果。Twin-Rung 只能证明某一组边局部特征不足以判断系统级备援价值，不能证明前人没有研究韧性。 |
| Ronellenfitsch & Katifori, 2016, *Physical Review Letters* 117:138301 | 说明组织生长与局部流量适应耦合可改变局部极小困境并获得高质量输运网络。 | 不能泛称“只有学习模型才能从局部规则越出差解”。当前固定候选图的神经策略与生长改变网络的机制不同。 |
| Lonardi et al., 2021, *Physical Review Research* 3:043010 | 多商品输运下构造具有 Lyapunov 泛函的导纳动力学，并证明长时极限对应约束优化问题；不同流商品本身也可产生环路。 | 解析自适应动力学、Lyapunov 解释和多商品网络优化已有成熟近邻。GenFP 的贡献不能仅表述为“写出一条守恒下降的 Physarum 方程”。 |
| Matthews, Gounaris & Kevrekidis, 2019, *European Journal of Operational Research* 279:704–720 | 对多重边故障的单商品网络进行两阶段鲁棒设计，并在 SNDlib 改编实例上测试。 | SNDlib 上的故障韧性网络设计不是空白；需要区分连续物理平衡设计与离散/流量重路由优化。 |
| Klyuchikov et al., 2025, arXiv:2504.17031 | 研究多商品流边故障，并明确以固定强化预算提升所选边容量，使用分层线性规划求解。 | “固定预算下把容量投给抗故障边”已有直接先例。该工作是线性多商品流/容量强化优化，不是 Kirchhoff/Hazen–Williams 物理平衡上的连续材料适应策略；不能把它当完全同任务基线，但必须列入定位。 |
| Almeida & Dilão, 2022, *Physica D* 436:133322 | 从不可压 H-P 流与能量耗散推出导纳适应方程；明确守恒网络流体体积，固定源汇下趋向连接源汇的树状稳态。 | 这是固定体积连续物理适应的同行评审理论前作。其名义输运最优稳态与本项目一般材料 KKT 在 H-P、体积成本 \(L\sqrt D\) 的特例重合；不应把该稳态关系或体积约束称为 GenFP 首创。 |
| Almeida, 2021 MSc thesis; arXiv:2305.12244v1 (2023) | 在上述守恒 H-P 模型上研究源汇流量波动，构造高性能、具韧性的葡萄牙铁路类网络，并扩展到多食物源与网络生长；韧性以阈值子图的桥边比例衡量。 | 已有“守恒材料 + 自适应物理流 + 波动下冗余”的直接生物物理实例。它没有在每次 N-1 删除后重解并优化明确的故障后物理目标，也没有神经有限步动作策略。 |
| Almeida, Valente & Dilão, 2026, *Mathematical Methods in the Applied Sciences* 49:4539–4547 | 同研究线将自适应 Hagen–Poiseuille 流用于通信网络设计；文中明确以总管道体积守恒，连续更新导纳，并从 Delaunay 候选图中提取路径/树结构，在葡萄牙铁路网络上演示。 | 这进一步排除了“固定资源 + 连续物理流适应 + 通信/铁路韧性”本身作为缺口。当前可区分点要落到显式故障场景的 N-1 边际价值、固定候选图的连续再分配和神经有限步策略，而不是预算守恒或场景应用。 |
| Oishi et al., 2026, *Scientific Reports*, 14 July 2026 | 将 Physarum-OT 做成仅需邻域通信的分布式图输运更新，并证明有限内层迭代条件下的收敛性质，展示对成本变化的平滑响应。 | “基于 Physarum 的局部图更新、动态适应或分布式输运”在 2026 年已不是空白。该文求 Beckmann 型最优输运，不是固定候选图上的连续材料投资与 N-1 设计。 |
| Zhu et al., 2026, *Nature Communications* 17:4278 | 用 PPO 与攻击策略交互，逐步加边设计抗攻击网络，并观察到 multi-backbone 结构。 | “用学习策略设计鲁棒网络”已经有近期发表工作。其动作是离散加边，目标是攻击过程中的连通鲁棒性，不是固定图上的连续材料再分配与物理服务目标；应进入相关工作，不直接当作同任务数值基线。 |
| NeurIPS 2025 ProjNet；ICASSP 2026 Unrolled GNNs for Constrained Optimization | GNN 可作为约束优化输出模型，也可把原始—对偶更新展开成耦合图网络。 | GNN、迭代展开、约束输出本身不是方法新意；须由本任务的物理反馈和动作机制说明为何需要这些组件。 |

#### 最接近的理论交叠：守恒体积的 H-P Physarum

Almeida–Dilão 2022 年 *Physica D* 论文给出核心 H-P 适应模型；Almeida 的 2021 年硕士论文（2023 年以 arXiv:2305.12244v1 发布）进一步研究源汇波动下的韧性网络，2026 年期刊文章继续面向通信网络应用。这组工作是当前最需要逐式对照的前作。对 H-P 管道，导纳 \(D_e=\pi r_e^4/(8\eta)\)，边管内容积为

$$
V_e=\pi r_e^2L_e=\beta L_e\sqrt{D_e},\qquad
V=\sum_eV_e=\beta\sum_eL_e\sqrt{D_e}.
$$

令材料份额 \(x_e=V_e/V\)，则 \(\sum_e x_e=1\)，且

$$
x_e=\frac{L_e\sqrt{D_e}}{\sum_jL_j\sqrt{D_j}}.
$$

这与本项目一般材料坐标 \(x_e=C_e(D_e)/B\) 完全同型，是 \(C_e(D_e)=\beta L_e\sqrt{D_e}\) 的一个具体物理实例，不是仅有语言上的类比。对固定源汇的 H-P 耗散目标 \(\mathcal P=\sum_e L_eQ_e^2/D_e\)，在该体积约束下的 KKT 条件给出

$$
D_e^*\propto |Q_e|^{4/3},\qquad
x_e^*\propto L_e|Q_e|^{2/3}.
$$

其守恒适应律在份额坐标中可写成

$$
\dot x_e=\frac{L_e|Q_e|^{2/3}}
{\sum_jL_j|Q_j|^{2/3}}-x_e,
\qquad \sum_e\dot x_e=0.
$$

**这与 GenFP 的精确关系**：在无故障、固定源汇的 H-P 特例下，GenFP 材料 KKT 条件（成本 \(L_e\sqrt{D_e}\)，即幂指数 \(1/2\)）与上述稳态 \(D\propto |Q|^{4/3}\) 一致；因此“从固定物理体积推出连续导纳份额和流驱动稳态”不能作为 GenFP 的新理论主张。两者的向量场和有限步轨迹并不因此相同：该工作使用朝流量幂律目标的体积守恒弛豫，GenFP 推导的是由任务边际收益中心化的下降流。

重要区别在故障评分与学习机制：Almeida–Dilão 已评价单边删除风险，但以阈值化网络的桥边比例 \(1-b/|E|\) 作为“删除后是否断连”的指标；它不是在每次 N-1 删除后重解流场，再按耗散/水压/服务目标对每个故障结果计分并把该目标写进材料边际收益。该工作因此既是**非常近的物理/解析参照**，又不是与当前任务完全同定义的数值基线。当前 Rung 0 的 Tero-style 增长/衰减后接 `BoxSoftmax`，也不等于上述体积守恒弛豫；报告时必须分别命名。

**可继续检验的缺口（工作假设，不是已完成的新颖性证明）**：在固定候选图和任务指定故障集合下，能否把每个故障后的物理输运质量/服务评分直接纳入材料边际价值，再让不接收目标梯度的神经动作策略学习如何在有限步内利用这些跨边外部性？必须与三类近邻逐项区分：体积守恒 H-P Physarum 的流驱动稳态/弛豫和连通性鲁棒度量；固定预算下直接求解边故障容量强化问题；以及通过学习动作改变拓扑的鲁棒网络设计。现在只能称为候选差异，不能称为文献已证明的新颖性。

### Q3. GenFP 理论主张是什么，重新推导后怎样连接神经动作

#### 3.1 物理灵敏度到材料边际收益

在某个固定场景的平衡方程 \(F(z,x)=0\) 可微、且 \(F_z\) 可逆时，令该场景目标为 \(\phi(z,x)\)。隐函数定理给出

$$
F_z^\top\lambda=\nabla_z\phi,\qquad
\nabla_x J=\nabla_x\phi-F_x^\top\lambda.
$$

对多个工况按任务规定的权重汇总后，定义材料边际收益

$$
g_e(x)=-\frac{\partial J}{\partial x_e}.
$$

如果在内点把一小份材料从边 \(j\) 转给边 \(i\)，即 \(\delta x=\epsilon(e_i-e_j)\)，则

$$
\left.\frac{dJ(x+\epsilon(e_i-e_j))}{d\epsilon}\right|_{0}
=-(g_i-g_j).
$$

所以在总材料守恒下，单边流量大小不是充分排序准则；有关方向的是两边对同一任务目标的相对材料边际收益。线性 Kirchhoff 的转移阻抗和水网的隐式伴随是计算该共同量的不同物理适配器。现有 Twin-Rung 是对所列局部观测集合的构造性反例；它支持增加跨边故障响应信息，不支持“GNN 必须存在”或“所有局部规则都不可能工作”的更宽主张。

#### 3.2 解析 GenFP 连续流：严格成立的部分

令自由边集合为 \(F\)，取正响应率 \(s_e>0\)，并记

$$
\bar g_s=\frac{\sum_{e\in F}x_es_eg_e}{\sum_{e\in F}x_es_e},\qquad
\dot x_e=x_es_e(g_e-\bar g_s),\quad e\in F;
\qquad \dot x_e=0,\quad e\notin F.
$$

对固定活动集，

$$
\sum_e\dot x_e=0,
\qquad
\dot J=-\sum_{e\in F}x_es_e(g_e-\bar g_s)^2\le 0.
$$

这是光滑、固定活动集连续流的守恒与下降结论；边界折点使用可行单侧方向。它不保证任意离散步都下降。共同熵子问题的精确解保持预算与盒界，但有限步目标下降仍需另行验证或接受机制。以上是解析 GenFP 的理论参照，不可直接写成 Neural Physarum 的性质。

#### 3.3 新推导：BoxSoftmax 神经动作的局部几何

Neural Physarum v2 不是输出 \(s_e\) 并解带权熵子问题，而是输出有界动作 \(a_e\)，用

$$
x(\epsilon)=\operatorname{BoxSoftmax}_{\mathcal X}
\big(\log x+\epsilon a\big)
$$

形成下一份额。下面给出两者可比较、但不混同的关系。

**命题（稳定活动集上的局部动作—目标变化）**。令当前严格自由的边集合为 \(F\)，边界固定边在小扰动下仍停留于同一活动分支；记自由材料质量 \(M_F=\sum_{e\in F}x_e\)、\(p_e=x_e/M_F\)，以及 \(\bar a_F=\sum_{e\in F}p_ea_e\)。则

$$
\left.\frac{dx_e(\epsilon)}{d\epsilon}\right|_0
=x_e(a_e-\bar a_F),\quad e\in F;
\qquad
\left.\frac{dJ(x(\epsilon))}{d\epsilon}\right|_0
=-M_F\operatorname{Cov}_{p}(g,a).
$$

**证明**。在此活动分支，边界份额不变，自由份额总和固定为 \(M_F\)，故

$$
x_e(\epsilon)=M_F\frac{x_e e^{\epsilon a_e}}
{\sum_{j\in F}x_j e^{\epsilon a_j}}.
$$

在 \(\epsilon=0\) 求导得 \(x'_e=x_e(a_e-\bar a_F)\)。又 \(\nabla J=-g\)，于是

$$
J'(0)=-\sum_{e\in F}g_ex_e(a_e-\bar a_F)
=-M_F\operatorname{Cov}_{p}(g,a).\quad\square
$$

因此 `BoxSoftmax` 保证的是材料可行性；一阶严格下降当且仅当动作与材料边际收益在自由边上具有正加权协方差，一阶非增当且仅当该协方差非负。动作加任意图内共同常数不改变份额，所以只应分析其中心化部分。

解析 GenFP 连续流是该动作映射的一阶特例：取

$$
a_e=\eta s_e(g_e-\bar g_s),\qquad e\in F.
$$

则 \(\sum_{e\in F}x_ea_e=0\)，故 \(\bar a_F=0\)，从而

$$
x'_e=\eta x_es_e(g_e-\bar g_s),\qquad
J'(0)=-\eta\sum_{e\in F}x_es_e(g_e-\bar g_s)^2\le0.
$$

这给出清晰的理论—模型接口：**解析 GenFP 规定了一个由物理边际收益产生的可行下降动作场；神经模型在不把目标梯度作为推理输入的前提下，从物理观测学习动作场。**神经动作若近似上述场，理论保证解释其局部下降；若神经策略有意采取与该场不同的动作，则它是在学习更一般的有限步轨迹策略，不能借用 GenFP 的逐步下降保证。训练目标和测试得分仍依赖任务目标，因此“推理不输入目标梯度”不等于“目标无关”或“无需任务监督”。

有限动作和跨活动集切换下，局部协方差条件不保证整步下降。若策略为了越过非凸障碍而短暂上升，这可以是一个更强的学习策略假设，但必须通过同状态轨迹和固定物理求解预算证明长期净收益，而不是由 `BoxSoftmax` 或 GNN/GRU 的名称推出。

### Q4. 怎样实现理论，模型组件分别承担什么

| 组件 | 数学/研究职责 | 当前实现 | 必须由实验回答的假设 |
|---|---|---|---|
| 物理适配器 | 实现 \(F_{k,\omega}(z,x)=0\)，并给出状态、任务评分和可微或可核验的物理观测。 | Kirchhoff/转移阻抗与 Hazen–Williams/GGA/伴随分别实现；共享的是接口与量的角色，不是物理方程。 | 观察通道是否准确覆盖指定故障下的边际价值；观测计算的成本是否落在同预算内。 |
| 连续材料状态与 `BoxSoftmax` | 保证 \(x\in\mathcal X_k\)，表达边间资源竞争。 | 在 `log x+a` 上作盒约束指数归一化。 | 只能据此主张预算/盒界可行；不能据此主张目标下降、压力达标或全局最优。 |
| 直接神经动作头 | 学习从物理状态到有效边偏好的映射 \(a_\theta\)。 | 共享边编码器；Neural Physarum v2 的 Rung 3 另有 GNN、GRU。 | 动作与离线计算的 \(g\) 是否有正协方差；其偏离下降方向是否带来可复现的有限步净收益。 |
| GNN | 让一条边利用相邻边/节点上下文。 | 两层 edge-node-edge message passing。 | 扰动观测已包含全图的边间响应汇总；GNN 是否在这些信息之外增加有用邻域关系，不能由 Twin-Rung 推出。 |
| GRU | 保存跨步历史，形成路径依赖的策略。 | 边级 GRU 隐状态。 | 当前任务实例在给定 \(x\) 与物理观测后是否仍需历史。必须与同参数量、同输入、无记忆控制单独比较。GRU 不是 Physarum 记忆机制的生物等价物。 |
| 训练目标 | 把有限步的任务性能反馈给共享参数。 | 多步任务目标经可微物理求解反传；推理时不输入伴随梯度。 | 训练目标、选模指标和正式报告目标是否一致；不能把训练协议变化算成理论机制。 |

仿生只落在有依据的层面：**物理输运反馈参与连续边材料适应，改变后的材料再反馈到输运；对 H-P 管网，总管内容积守恒也有明确的生物物理依据。**但任务中的材料价格、硬边界、故障概率/权重和服务阈值仍由工程任务规定；`BoxSoftmax` 是约束实现，GNN/GRU 是待验证的机器学习结构，不是 Physarum 生物机制的直接对应。尤其本项目物理观测含有由全图求解得到的扰动响应；因此当前网络不是仅靠邻居信息运行的分布式生物体。

### Q5. 用什么对照验证各层主张

| 对照类别 | 对象 | 要回答的问题 |
|---|---|---|
| 解析理论参照 | GenFP Unit、Fixed、任务内的解析更新 | 所提物理边际收益和连续资源竞争是否有用；学习动作是否超出固定解析节奏。 |
| 外部非学习仿生动力学 | Almeida–Dilão 体积守恒 H-P Physarum；现有 Tero-style Rung 0 单列 | 它是当前固定预算 H-P 连续适应的最近解析参照。若声称 GenFP 将显式 N-1 边际收益推广到材料更新，必须在同一固定图、需求、故障评分和求解预算下与其适配版本比较；不得把现有 Tero-style Rung 0 说成已复现该论文。 |
| 神经机制对照 | State-only vs perturbation；GNN vs 参数匹配 pointwise；GRU vs 无记忆；完整物理反传 vs detach | 每项具体物理信息、邻域传递、跨步记忆和训练梯度分别改变什么。一次只变一项。 |
| 外部学习方法 | 同一物理任务、数据访问和前向/评分预算下的已发表学习方法 | 完整神经策略是否有竞争力。自建 L2O 是内部机制控制，不代表 μLO。 |
| 外部鲁棒优化方法 | 固定预算容量强化/两阶段鲁棒设计等 | 在小规模可精确对照问题上验证任务质量或最优性差距。其决策变量和物理模型不同，不能冒称已匹配的神经基线。 |

## 2. 七要素论证链及当前状态

| 七要素 | 当前表述 | 状态 |
|---|---|---|
| 1. 已确立的问题 | 固定候选网络上的连续材料预算设计，在常态与任务指定故障下满足服务与质量要求。 | 方向已收窄；需冻结每个任务的目标/服务定义和预算口径。 |
| 2. 前人应对 | Physarum 流量适应、损伤鲁棒输运设计、稳健网络容量优化、图神经优化。 | 已有重要近邻；不再主张泛化的“首次仿生韧性设计”。 |
| 3. 剩余缺口 | 如何用任务物理平衡和故障后重分流定义连续材料的边际价值，并形成可学习有限步动作场。 | 可检验的定位假设；尚需按近邻具体机制继续收窄，不是文献穷尽后的新颖性结论。 |
| 4. 新原则 | 用材料边际收益刻画预算内边间竞争；直接神经动作在 `BoxSoftmax` 几何下以动作—收益协方差决定局部下降。 | 前半部分有既有解析推导；`BoxSoftmax` 局部关系为本轮补出的可证明桥梁。新颖性贡献仍待审查。 |
| 5. 方法实现 | 物理适配器提供场景状态/扰动响应，神经策略输出边动作，`BoxSoftmax` 形成下一状态。 | 代码已实现；与解析 GenFP 不是同一离散算法，下降性质不能互相转借。 |
| 6. 竞争效果 | 学习策略在相同任务与预算下优于外部学习和解析方法。 | 尚未整体成立：合成线性结果较强，真实线性有混合表现，当前水网仍落后于主要解析参照。 |
| 7. 验证 | 机制对照、冻结留出、真实图迁移、成本一致的外部对照。 | 部分完成；GRU 独立作用、跨场景完整竞争主张和部分评测口径仍未闭合。 |

**候选的一句话科学主张**：在固定拓扑的连续材料韧性设计中，GenFP 用跨场景物理灵敏度定义预算内的边际材料价值；我们据此研究一个以物理状态为输入、以可行边动作场为输出的神经适应策略，并检验其是否能在有限物理解算步内更有效地利用故障重分流信息。

这句话不包含“首次建立 Physarum 韧性网络”“GNN 必然有用”“跨线性与水网共用一组权重”或“神经模型逐步保证下降”。上述都是更强且当前未获证据支持的主张。

## 3. 已有证据该怎样解读

| 已有结果 | 能支持什么 | 不能支持什么 |
|---|---|---|
| Twin-Rung 构造：指定的边局部常态/自身故障特征相同，但其他边失效下的备援收益不同。 | 所列局部观测不足以普遍恢复系统级故障边际价值；为增加转移/扰动反馈提供了理论动机。 | 不能证明 GNN 有必要，也不能证明所有局部物理适应都不可能区分。 |
| GNN+GRU 对参数匹配 pointwise+GRU：稀疏 T5 上 pointwise 约差 1.21% / 1.50%；T15 各密度配对区间跨零。 | 消息传递可能改善早期稀疏适应；它尚未证明稳定的 T15 质量收益。 | 不能宣称 GNN 已被证明是核心贡献。 |
| 完整物理观测反传对 detach：密集 T15 约有 1% 差异；稀疏组证据不确定。 | 物理观测反传可能改善特定分布上的训练。 | 不能把它说成推理动力学或生物机制本身。 |
| GRU | Rung 3 使用了记忆。 | 当前没有同输入、同容量的独立 GRU/无记忆对照，故其独立贡献未测。 |
| 线性稀疏混训 | 训练图分布会影响稀疏拓扑泛化；IEEE 指标明显改善。 | 它是数据协议干预，不是 GNN/GRU/GenFP 动作律的机制证据。 |
| 水网压力观测与延训 | 压力输入与训练时长的已测效果不稳定。 | 不能据此继续枚举压力通道或训练策略并称为核心理论优化。 |

详细结果保留在[机制报告](../../results/NEURAL_PHYSARUM_V2_MECHANISMS_2026-12-08.md)、[后续报告](../../results/NEURAL_PHYSARUM_V2_FOLLOWUP_2026-12-08.md)和[压力观测报告](../../results/NEURAL_PHYSARUM_V2_PRESSURE_STABILITY_2026-12-09.md)。上述结果不重写、不改协议。

## 4. 后续研究闸门

当前下一步是**冻结训练权重的机制诊断，不是重新训练或调参**。在现有开发/验证图上重放固定模型；每个状态离线计算解析 GenFP 的 \(g\)，记录神经动作 \(a_\theta\)、自由边集合、\(\operatorname{Cov}_{p}(g,a_\theta)\)、实际单步 \(\Delta J\)、服务变化和材料位移。\(g\) 只用于诊断，绝不作为策略输入。按密/疏和 T5/T10/T15 分层，不以真实测试集选模型。

这项诊断会决定下一步：

1. 若扰动输入确实使 Twin-Rung 类样本的动作排序更符合故障边际收益，且对应真实一步/有限步质量改善，则保留扰动信息主张，再判断 GNN 是否提供额外增益。
2. 若 GNN 只在 T5 改善、T15 无稳定优势，则把它定位为早期传播机制或删去，不把架构规模当贡献。
3. 在新的模型训练前，先把固定体积 H-P Physarum 解析参照映射到当前材料坐标，确认其在相同候选图/评分下的更新式与求解预算；再判断现有 Rung 0 是否覆盖它。覆盖不足时，把它登记为待补的机制基线，而不是直接宣称当前解析比较完整。
4. 若动作协方差为正但累计目标无收益，问题在离散幅度/长期轨迹与局部理论的差距；此时再检验步数轨迹，不先换损失或增加训练轮数。
5. 若有收益的轨迹依赖短暂负协方差动作，则候选理论应从“逐步逼近 GenFP 下降场”转向“由 GenFP 物理信息约束的有限时域神经适应策略”，并以固定预算长程对照验证；这属于科学主张变化，需要另记决策。
6. GRU 只有在相同当前状态/观测但历史确实改变正确动作，且参数匹配的无记忆控制无法恢复该效果时，才进入核心模型。

在该闸门完成前，不根据水网落后幅度发明新的观测或损失，不重跑稀疏混训，不开联合权重或跨物理零样本训练。此为研究建议，不启动本轮之外的任务。

## 5. 文献定位

以下清单是本轮决定性近邻，不是穷尽式综述。筛选规则是：文献必须改变我们对“仿生韧性已有何种覆盖、固定预算任务是否有前例、GNN 优化是否新颖”的判断。

1. Tero, A., Kobayashi, R., & Nakagaki, T. (2007). A mathematical model for adaptive transport network in path finding by true slime mold. *Journal of Theoretical Biology*, 244(4), 553–564. [DOI](https://doi.org/10.1016/j.jtbi.2006.07.015)
2. Tero, A. et al. (2010). Rules for Biologically Inspired Adaptive Network Design. *Science*, 327(5964), 439–442. [DOI](https://doi.org/10.1126/science.1177894)
3. Katifori, E., Szöllősi, G. J., & Magnasco, M. O. (2010). Damage and Fluctuations Induce Loops in Optimal Transport Networks. *Physical Review Letters*, 104, 048704. [DOI](https://doi.org/10.1103/PhysRevLett.104.048704)
4. Ronellenfitsch, H., & Katifori, E. (2016). Global Optimization, Local Adaptation, and the Role of Growth in Distribution Networks. *Physical Review Letters*, 117, 138301. [DOI](https://doi.org/10.1103/PhysRevLett.117.138301)
5. Lonardi, A., Facca, E., Putti, M., & De Bacco, C. (2021). Designing optimal networks for multicommodity transport problem. *Physical Review Research*, 3, 043010. [DOI](https://doi.org/10.1103/PhysRevResearch.3.043010)
6. Matthews, L. R., Gounaris, C. E., & Kevrekidis, I. G. (2019). Designing networks with resiliency to edge failures using two-stage robust optimization. *European Journal of Operational Research*, 279(3), 704–720. [DOI](https://doi.org/10.1016/j.ejor.2019.06.021)
7. Klyuchikov, A. et al. (2025). Robustifying networks for flow problems against edge failure. *arXiv:2504.17031*. [arXiv](https://arxiv.org/abs/2504.17031)
8. Almeida, R., & Dilão, R. (2022). Adaptive Hagen–Poiseuille flows on graphs. *Physica D: Nonlinear Phenomena*, 436, 133322. [DOI](https://doi.org/10.1016/j.physd.2022.133322)
9. Almeida, R. (2021). Formation and Optimisation of Vein Networks in Physarum. MSc thesis, University of Lisbon / Instituto Superior Técnico; circulated as *arXiv:2305.12244v1* (2023, arXiv record lists Almeida & Dilão). [arXiv](https://arxiv.org/abs/2305.12244)
10. Almeida, R., Valente, A. F., & Dilão, R. (2026). A Biophysical Approach to the Design of Networks of Communication Systems. *Mathematical Methods in the Applied Sciences*, 49(5), 4539–4547. [DOI](https://doi.org/10.1002/mma.70359)
11. Oishi, K. et al. (2026). Physarum-based approach to distributed optimal transport on graphs. *Scientific Reports*. Published 14 July 2026. [DOI](https://doi.org/10.1038/s41598-026-61965-x)
12. Rashwan, A. et al. (2025). Enforcing convex constraints in Graph Neural Networks. *NeurIPS 2025*. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fc16c02dfd3086dee22f1b999e03ad8b-Abstract-Conference.html)
13. Hadou, S., & Ribeiro, A. (2026). Unrolled Graph Neural Networks for Constrained Optimization. *ICASSP 2026*. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11463159)
14. Zhu, B. et al. (2026). Design of robust networks via reinforcement learning prompts the emergence of multi-backbones. *Nature Communications*, 17, 4278. [DOI](https://doi.org/10.1038/s41467-026-70745-0)

**文献结论**：仿生流—结构闭环、守恒材料的连续流网络适应、流量波动下的韧性网络生成、显式故障容量强化、学习型鲁棒拓扑设计、分布式 Physarum-OT，以及 GNN 约束优化均已有前作。我们的可辩护区别须逐项落到固定候选图、明确 N-1 评分、物理边际敏感度、直接神经材料动作和有限步证据上。仅靠给现有网络冠以“Neural Physarum”或用一组训练配置刷新分数不能建立该区别。
