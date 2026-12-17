# 外部基线文献核实与审计（2025–2026，面向 ICML 2027）

**2026-12-16 · [ICML / ICLR 近邻复核](GENFP_ICML_ICLR_SURVEY_2026-12-16.md)** · [20 篇题录及检索记录](GENFP_ICML_ICLR_SURVEY_2026-12-16.json)。更正下文两点：BP/IPNN 由网络预测内点，并非要求测试题提供内点；FlowOptimizer 主实验用 20 个候选，但原论文也报告小种群消融，限制是同预算下的核验成本。新增 Deep FlexQP、灵敏度条件化拓扑设计与服务感知对照分析。下文保留历史判断，准入建议与正式排期分开。

**[2026-12-16 对照定表](GENFP_BASELINE_FREEZE_2026-12-16.md)** 区分已完成的图适配、附表、条件准入与内部机制参照。以下为历史来源与候选审计。

**2026-12-15 补充。** [X21 后的组成与步幅机制调研](../method/GENFP_ADOPTION_EXECUTION_REVIEW_2026-12-15.md)核对了 Descent-Net 接收稿、RAYEN、FAB、FSNet、CDU 及相关工作。它们用于界定方向学习、可行修复与功能协调的区别，不自动增加主表实验。

**日期**：2026-12-09  
**2026-12-13 进展**　§0 记录基线分类，§1 至 §6 保留早期筛选与排期。§7 汇总按物理域划分的候选与已有开发对照。正式比较范围和评分口径见[任务协议](GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md)。

**基线与任务的执行入口**：本文件负责文献和候选审计；首轮原文复现、GenFP 共同任务适配与扩展场景的任务矩阵及验收顺序，以[基线复现与任务协议](GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md)为准。水网的 **SPI-GNN**（IJCNN 2025，水力状态代理）与 **Go with the Flow**（ECML PKDD 2025，代理梯度管径改造）是两项不同工作，不再合并为一个基线。

> **研究范围（2026-12-09）**：主任务是资源约束下的自适应输运网络设计，三组实验均更新连续边资源。外部学习基线按通用约束优化与同类网络设计组织，连接形成方法用于设计变量匹配的扩展任务。候选与准入规则见[基线与任务协议](GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md)。

**PINCO 出版状态（2026-12-09 核查）**。arXiv v1 于 2024-10-07 公开，OpenReview 稿标注 ICLR 2025 投稿。作者博士论文提到计划向 *Applied Soft Computing* 投稿。2026-07-29 的 arXiv v2 改题为 *Physics-Informed Graph Neural Networks for Robust AC-Optimal Power Flow*。以两版题名和作者核查后，能确认的公开版本仍为 arXiv 预印本。论文中引用 v2，归入 AC-OPF 相关工作。来源见 [OpenReview 稿](https://openreview.net/pdf?id=BfI0D1ci9r#page=1)、[arXiv v2](https://arxiv.org/abs/2410.04818v2)和[作者博士论文第 5 章](https://www.research-collection.ethz.ch/server/api/core/bitstreams/c3e21187-4ae6-4747-9025-eb651602e577/content#page=94)。

## 0. 新范围下的两类学习型外部基线

下表按所比较的能力筛选方法。原生任务复现、项目图适配与同预算终表分开记录。旧 `FSNet-style`、`GraphGPS+RRWP` 等保留原协议身份。

### A. 通用约束学习型优化方法

| 候选 | 发表状态 | 适合回答的问题 | 纳入正式比较的条件 |
|---|---|---|---|
| [FSNet](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3874e2be479a9d4e94d4514046c1f934-Abstract-Conference.html) | NeurIPS 2025 主会 | 学习型方法怎样寻找非线性约束下的可行解。 | 保留原可行性寻求层。能表达同一终态设计变量与约束时，比较可行率、目标值与成本。若使用连续松弛，单独报告松弛设定。 |
| [Unrolled GNNs for Constrained Optimization](https://www.cmsworkshops.com/ICASSP2026/view_paper.php?PaperNum=10174&bare=1) | ICASSP 2026 | 原始与对偶迭代怎样展开为两个耦合图网络。 | 保留原始与对偶展开机制，并对齐设计变量、约束、数据和评分。 |

### B. 同类型的学习型网络形成与结构设计方法

| 候选 | 发表状态 | 已有决策能力 | 对本项目的角色 |
|---|---|---|---|
| [Varbella et al., Goal-oriented graph generation for transmission expansion planning](https://doi.org/10.1016/j.engappai.2025.110350) | *Engineering Applications of Artificial Intelligence*, 2025 | 图 Q 网络逐步在既有走廊增建平行输电线路，权衡扩建成本与级联失效风险。 | 物理网络设计候选。逐项核对其增建线路动作与新连接形成、连续强度和资源回收的差异。 |
| [SPI-GNN](https://doi.org/10.1109/IJCNN64981.2025.11229349) | IJCNN 2025 | 物理信息图网络水力状态估计及需求/管径变化下的泛化与鲁棒性。 | 原文复现作为水力代理证据，不把它单独算作管径更新策略。 |
| [Go with the Flow](https://doi.org/10.1007/978-3-032-06129-4_3) | ECML PKDD 2025 Applied Data Science Track，2025-10-02 在线 | 以预训练 PI-GCN 代理和梯度方法进行水网管径改造，并与 NSGA-II 比较。 | 水网固定支持管径改造候选；原生目标与本项目固定材料预算/故障评分不同。独立官方代码见[任务协议](GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md)。 |
| [Iliopoulou et al., transit network resilience](https://doi.org/10.1016/j.seps.2025.102228) | *Socio-Economic Planning Sciences*, 2025 | 学习增强的元启发式设计抗扰公交网络。 | 公交路线设计候选。比较前需对齐客流需求、候选线路和韧性评价。 |
| [Zhu et al., robust networks via reinforcement learning](https://www.nature.com/articles/s41467-026-70745-0) | *Nature Communications*, 2026 | 通过策略逐步增边，优化攻击下的网络连通鲁棒性。 | 序贯增边候选。接入同任务需对齐物理状态和目标。 |
| [Li et al., NEMARL](https://www.nature.com/articles/s41467-026-75382-1) | *Nature Communications*, 2026 | 固定节点集内，以多智能体协商增删连接，拟合网络演化特征。 | 连接演化的机制近邻。原文评价的是网络统计特征。 |
| [TANGCO](https://arxiv.org/abs/2608.13212) | 2026 预印本 | GNN 在固定总容量下给节点分配资源，以缓解级联失效。 | 图上资源分配近邻。决策变量是固定节点集的容量。 |

两类候选共用任务条件、可行域、物理评分器和资源额度。终态质量允许比较一次性求解器和序贯策略。生长轨迹对照需要共同种子图、合法动作空间、物理反馈权限和求解预算。报告原生实现与必要适配，分别计入训练、选参与推理成本。

解析 GenFP、Tero/Almeida Physarum、固定图的鲁棒优化器，以及 [Bhoite et al. 的 EUSIPCO 2026 图增广](https://arxiv.org/abs/2609.29790)继续作为非学习型理论/机制参照单列；它们不并入这两类外部学习型基线。

---

## 1. 固定图 Phase 1 基线缺口与代码审计（历史范围）

对照 [GENFP_MAIN_RESULTS_TABLE.md](../../results/GENFP_MAIN_RESULTS_TABLE.md)、[GENFP_L2O_MECHANISM_CONTROL_2026-12-07.md](../../results/GENFP_L2O_MECHANISM_CONTROL_2026-12-07.md) 与 [src/modern_baselines.py](../../src/modern_baselines.py)，当前外部对照存在三处明确短板：

1. **有效外部已发表基线偏少且缺 2025–2026 顶会锚点**：线性主表仅有两项文献适配（`FSNet-style`、`GraphGPS+RRWP`）；自建 `L2O` 属于内部机制对照，不能替代已发表外部 L2O。
2. **水网外部学习基线为零**：`DiOpt`（ICML 2026）因固定维度去噪器依赖有序边槽位、不支持可变图零样本迁移已移至 Related Work，水网主表仍空缺已发表外部学习方法。
3. **现有 `GraphGPS+RRWP` 与 `FSNet-style` 存在「稻草人」审稿风险**：
   - 核对 [src/modern_baselines.py](../../src/modern_baselines.py#L226-L245) 与 [L445-L461](../../src/modern_baselines.py#L445-L461)：两者前端仅读取均匀初值下的常态流量 `_initial_flow_features`，**未输入 N-1 扰动物理观测**，且直接对 `8.0 * tanh(...)` 取指数导致稀疏真实网（`IEEE`）出现 `+132,387%` 极端失分；若主模型读取 N-1 物理扰动而一次性图基线只看常态初值，审稿人极易质疑输入不公平。
   - 现有 `FSNetFaithful`（`FSNet-style`）是在预算流形上做目标梯度细化，并非原版 **FSNet（NeurIPS 2025）** 的「可微可行性寻求层」；原版 FSNet 的真正优势场景是**水网非线性压力不等式约束**。

---

## 2. 固定图候选矩阵与迁移性假设

新范式核心主张为**「物理状态驱动的神经适应律（推理零目标梯度、零 Armijo）」**，外部基线按「回答什么科学问题」与「是否支持可变图规模零样本迁移」分组准入：

| 类别 / 回答的问题 | 方法 | 精确出处与官方代码 | 核心机制 | 可变图零样本 | 覆盖域 | 准入建议 |
|---|---|---|---|---|---|---|
| **手工仿生适应律** | **规范版 Tero Physarum**（+ 扰动流扩展） | Tero et al. (2007/2010) | 原始流量正反馈–衰减动力学（非均值归一化变体） | 原生支持 | 线性 + 水网 | **必备**。封死“未与原版绒泡菌对照”的直接质疑。 |
| **约束优化可行性寻求（2025）** | **FSNet**（原版忠实接入） | Nguyen & Donti, **NeurIPS 2025** · [MOSSLab-MIT/FSNet](https://github.com/MOSSLab-MIT/FSNet) | GNN 预测头 + 无约束可微可行性寻求层（专攻非线性不等式可行性） | 支持（配 GNN 前端） | **水网（强契合）** + 线性 | **必备**。取代旧 `FSNet-style` 伪适配，重点对标水网压力达标。 |
| **物理约束 AC-OPF GNN（预印本）** | **PINCO** | Varbella et al., [arXiv:2410.04818v2](https://arxiv.org/abs/2410.04818v2)；v1 曾投稿 ICLR 2025，未核实到正式发表 venue | hPINN/增强拉格朗日式物理约束 GNN；v2 覆盖至 N-2 事故拓扑 | 需按当前结构生长目标复核 | 电力系统 OPF | 按预印本引用；不作 ICLR 2025 已发表论文或网络生长基线。 |
| **水网物理状态代理** | **SPI-GNN** | Ashraf et al., [IJCNN 2025](https://doi.org/10.1109/IJCNN64981.2025.11229349) · [作者代码](https://github.com/inaamashraf/SPIGNNs_for_WDSs) | 物理信息图网络估计水力状态并测试变化需求/管径下的泛化。 | 逐网络检查公开权重与数据 | 水网 | 原文状态估计/鲁棒性复现；不能单独作为材料优化策略。 |
| **水网管径改造** | **Go with the Flow** | Ashraf et al., [ECML PKDD 2025](https://doi.org/10.1007/978-3-032-06129-4_3) · [官方代码](https://github.com/inaamashraf/go_with_the_flow) | 预训练 PI-GCN 代理梯度管径更新，与 NSGA-II 比较。 | 需复核官方案例及权重能否直接运行 | 水网 | 首轮领域优化器复现候选；共同任务适配时明确预算/故障目标差别。 |
| **展开流 L2O（2026）** | **FlowOptimizer** | Saravanos, So, Ahmad, Fan (MIT), **ICML 2026 Spotlight**（*Learning-to-Optimize via Deep Unfolded Flows*）· [MIT-REALM/flowopt](https://github.com/MIT-REALM/flowopt) | 深度展开种群速度场 L2O，自监督目标评估训练，覆盖电网与供应链 | **待核查代码**（是否支持逐边/图共享可变维） | 视维度核查决定 | **2026 最高含金量 L2O 候选**。开跑前先做 10 分钟代码审查；若原生支持可变图则取代“仅自建 L2O”短板，若固定维则转 Related Work。 |
| **N-1 图注意力一次性预测（2026）** | **DeepOPF-GAF**（或补全输入审计后的 `GraphGPS+RRWP`） | Qiu, Duan, Zhou, **ICLR 2026**（*Graph Self-Attention Framework for N-1 SCOPF*） | 面向 N-1 安全约束与跨规模图扩展（至 2000 节点）的残差图自注意力 | **原生支持** | 线性（+ 水网可选） | **推荐**。与补齐同等初始扰动特征的 `GraphGPS+RRWP` 二选一，彻底消除稻草人质疑。 |

---

## 3. 明确不入主表、归入 Related Work 的方法

| 方法 | 出处 | 不入主表原因 |
|---|---|---|
| **DC3** | Donti et al., ICLR 2021 | 已有同团队 2025 升级版 **FSNet（NeurIPS 2025）**，主表不必同时排两代，DC3 归 Related Work 交代演进。 |
| **HardNet / HardNet++** | Min & Azizan（ICLR 2025 撤稿 / NeurIPS 2025 Workshop，[azizanlab/hardnet](https://github.com/azizanlab/hardnet)） | 与已发表的 FSNet (NeurIPS 2025) 相比 venue/任务适配需单独核对；PINCO 不作为 ICLR 2025 已发表工作。 |
| **DiOpt** | Ding et al., ICML 2026 | 已在 [GENFP_DIOPT_IMPLEMENTATION_2026-12-07.md](../../results/GENFP_DIOPT_IMPLEMENTATION_2026-12-07.md) 归档中止：固定维度去噪器不支持可变图零样本迁移。 |
| **μLO** | Therien et al., ICLR 2026 | 已在 [GENFP_ICML2027_EXECUTION_PLAN_2026-12-07.md](../../experiments/protocols/GENFP_ICML2027_EXECUTION_PLAN_2026-12-07.md) 移出主表：针对神经网络权重与 $\mu$P 宽度缩放，与物理边设计变量结构不匹配。 |
| **自建 L2O** | 本项目 [modern_baselines.py](../../src/modern_baselines.py#L251) / [hanoi_models.py](../../src/hanoi_models.py#L790) | 保留在**内部机制对照表**，不冒充外部已发表基线。 |

---

## 4. 公平对比与披露口径（正式补测时强制执行）

1. **同任务与同评分器**：所有方法使用完全一致的图划分、材料预算与盒界、故障算子和精确物理评分器；真实网（SNDlib / IEEE / Tokyo / 5 座真实水网）严禁参与训练或选模。
2. **显式单列「推理期信息权限」**：主表增加一列标明各方法推理时使用了何种信息——`目标伴随梯度`（旧 GenFP / L2O / FSNet-style）、`纯前向物理状态`（Neural Physarum v2 / Tero）、`仅图与初始状态`（一次性预测 / 代理优化），把本方法「推理零目标梯度、零伴随」的优势透明呈现。
3. **显式单列计算成本与调参预算**：并列报告适应步数、前向/伴随物理求解次数、矩阵 RHS 或墙钟时间，以及验证集调参预算。
4. **内部归因与外部基线分工**。GenFP Unit / Fixed、旧 Dyn7 / Exchange V2.1、自建 L2O 归内部对照。Best_Known_Ref（多起点 SLSQP/IPOPT）是质量参照。外部候选通过任务匹配和复现核查后进入对应主表。

---

## 5. 固定图候选的原排期

- **当前冻结（不启动训练）**：优先等主模型 `Neural Physarum v2` 完成**水网切线 N-1 压差观测两阶段五种子验收**与**线性真实稀疏网稳定性收口**，确保合成线性、真实线性、水网三组均已扎实胜出。
- **过闸后的补测顺序**：
  1. 按[基线与任务协议](GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md)冻结官方源码与原文任务，并分别处理 SPI-GNN 和 Go with the Flow；
  2. 固定图 Phase 1 的历史候选仍是**规范版 Tero Physarum** + **忠实版 FSNet (NeurIPS 2025)** + **Go with the Flow (ECML PKDD 2025, 水网)**。SPI-GNN 只作为状态代理复现，PINCO 仅按预印本候选处理；
  3. 2026 补强项：若 `FlowOptimizer (ICML 2026)` 通过可变图核查则纳入；`DeepOPF-GAF (ICLR 2026)` 或补齐同等初始扰动特征的 `GraphGPS+RRWP` 二选一更新一次性图注意力格。

---

## 6. 固定图方案的跨物理备忘

旧 [THEORY_EXTENDED_DOMAINS.md](../theory/THEORY_EXTENDED_DOMAINS.md) 假定推理期输入带符号梯度 $g_e$，在新框架（纯物理状态适应律）下需改按**「能否填满统一物理观测槽位 + 能否通过双胞胎反例门」**重新评估：

- **导热–辐射热网（最接近无缝，稳妥首选）**：热流、温差、耗散直接对应；切线阵 $J_T = L + \mathrm{diag}(4\varepsilon\sigma A T^3)$ 推广现有切线转移阻抗即可；峰值温度余量 $(T_{\max}-T_i)/T_{\mathrm{ref}}$ 与水网压力余量严格对偶。
- **Braess 拥塞博弈（叙事最强，但工程量显著更大）**：需将无向 GNN 扩展为有向消息传递、实现 Wardrop 均衡分段光滑自定义反传，并在观测中引入物理外部性/重路由响应并通过「Braess 双胞胎毒边反例」门控。
- **在线非平稳资源分配（最契合新范式）**：需求漂移与突发故障下的连续自适应，最能发挥 `GNN + GRU` 物理适应律而非传统离线优化器的独特优势。

---

## 7. 2026-12-13 候选核查与开发对照

已有[两种子双域开发对照](../../results/GENFP_TOP2_EXTERNAL_BASELINES_2026-12-13.md)，可用于比较一次性预测、投影和测试期可行性修复的实际结果。对多步反馈作用的归因还需相同训练数据、输入和动作几何的对照。

### 7.1 各物理域的外部对照候选（动态候选池，尚未锁定终表）

| 类别 | 方法 | 来源或代码 | 共同任务中的角色 | 对应物理域与进度 |
|---|---|---|---|---|
| 通用约束 | Πnet，ICLR 2026 Oral | [antonioterpin/pinet](https://github.com/antonioterpin/pinet) | 一次性预测加凸材料投影。水网因含非凸隐式压头约束超出其适用范围。 | 线性主表候选（终表需放宽输出上限钢化）。水网仅作纯凸投影参照，不列为主对手。两域已有开发对照。 |
| 通用约束 | FSNet，NeurIPS 2025 | [MOSSLab-MIT/FSNet](https://github.com/MOSSLab-MIT/FSNet) | 预测后寻求非凸可行性，水网修复使用测试期压力梯度。 | 线性与水网主表候选。两域已有使用原版 `lbfgs.py` 的图适配开发对照。 |
| 输运网络设计 | Go with the Flow，ECML PKDD 2025 | [inaamashraf/go_with_the_flow](https://github.com/inaamashraf/go_with_the_flow) | 代理梯度管径改造。共同预算场景需允许同时增粗和缩细。 | 水网主表候选。已审计原生任务条件。 |
| 图结构展开 L2O | [ICASSP 2026 会议版](https://doi.org/10.1109/ICASSP55912.2026.11463159)与 [CDU 长文](https://arxiv.org/abs/2601.17274v2)分列 | [SMRhadou/CDU](https://github.com/SMRhadou/CDU) · [12-14 源码审查](GENFP_CDU_AUDIT_2026-12-14.md) | 双耦合原始/对偶 GNN。会议版为松弛 QP；仓库对应长文，另含无线功率任务。 | 有条件保留无线分支作多步约束近邻。QP 不直接对照非凸输运；未训练。 |
| 跨规模物理图 Transformer | TGGNN / HH-MPNN，*Energy and AI* Vol. 25, 2026 | [TU-Delft-AI-Energy-Lab/TGGNN4ACOPF](https://github.com/TU-Delft-AI-Energy-Lab/TGGNN4ACOPF) | 异构 GNN + 物理位置编码可扩展 Transformer，专攻跨规模零样本与 N−1 拓扑泛化。 | 线性与水网候选（取代过时的 `GraphGPS+RRWP`）。已核实正式发表与公开代码。 |
| 非凸硬约束线性化 | HardNet++，MIT 2026 预印本 | [azizanlab/hardnet-plus-plus](https://github.com/azizanlab/hardnet-plus-plus) · [arXiv:2604.19669](https://arxiv.org/abs/2604.19669) | 通过可微阻尼局部线性化强制满足一般非线性等式与不等式约束。 | 水网非凸硬约束强补充候选（按预印本标注，不单独充当已发表顶会门面）。已核实公开源码。 |

> **非学习型物理/解析强参照单列（不混入学习型基线）**：
> - **规范版 Tero Physarum**（2007/2010 *Science*，含扰动扩展）：经典仿生输运基准；
> - **解析梯度 `Unit` / 暖启动 `Unit` / `Fixed`**：精确局部梯度与等预算前向求解参照（同时作为离线/解析锚点）；
> - 若选择微血管扩展，区分 Pries 等 1998 年模型、后续 [AngioAdapt20](https://github.com/secomb/AngioAdapt20) 与[项目工程适配](../theory/GENFP_MICROVASCULAR_DOMAIN_SPEC_2026-12-13.md)。

### 7.2 重要勘误与降格清单（杜绝引用虚标或未核实代码）

| 方法 | 旧表（12-09）状态 | 2026-12-13 核查结论与处理 |
|---|---|---|
| **DeepOPF-GAF**（ICLR 2026 投稿 #13075） | 曾列为推荐候选 | **降格移出主表，仅归 Related Work**：实网核查未确认其正式录用结果与公开可复现代码，严禁标为已发表 ICLR 2026 主表基线。 |
| **FlowOptimizer**（Saravanos et al., MIT, ICML 2026 Spotlight） | 曾列为 2026 首选候选 | **保留为代码观察项（Watchlist）**：持续关注 [MIT-REALM/flowopt](https://github.com/MIT-REALM/flowopt) 开源进度及是否支持可变图规模；若正式主表开跑前公开且支持可变图则随时增补，否则不阻塞主表并归入 Related Work。 |
| **CONSTRAINER**（2026 约束优化预备观察项） | 新增观察 | **代码观察项（Watchlist）**：待核实正式发表状态与开源仓库后再决定是否进入主表，未核实前不入正文主表。 |
| **PINCO**（Varbella et al., arXiv:2410.04818v2） | 预印本 | 维持 12-09 判定：仅按预印本引用并归入 AC-OPF 相关工作。 |
| **FAB**（Chzhen & Donti, ICLR 2026 Poster, [MOSSLab-MIT/Fast-Autoencoder-Based-Projections](https://github.com/MOSSLab-MIT/Fast-Autoencoder-Based-Projections)） | 二轮新核查 | **归入 Related Work（不入可变图主表）**：自编码器近似投影绑定固定维度，不支持 18→454 管零样本可变图迁移。 |
| **Landing Constrained Diffusion**（Jeon, Muehlebach & Tao, ICML 2026 Spotlight, [KraitGit/efficient-constrained-diffusion](https://github.com/KraitGit/efficient-constrained-diffusion)） | 二轮新核查 | **归入 Related Work**：面向固定维非凸流形的生成式扩散采样（分子/机械臂），非可变图物理输运优化。 |
| **Efficient Bisection Projection / IPNN**（Liang & Chen, ICML 2025, PMLR v267） | 二轮新核查 | **归入 Related Work**：射线二分投影要求每张图预先已知严格可行内点 $x_{\text{int}}$，不适用于冷启动严重欠压（91–427 m）的真实水网。 |
| **LISCO**（Lüken & Lucia, *Results in Control and Optimization* Vol. 23, 2026, [lukaslueken/lisco-paper](https://github.com/lukaslueken/lisco-paper)） | 二轮新核查 | **归入 Related Work**：固定维自监督 KKT 迭代求解器；图结构原始–对偶赛道已有更原生的 `CDU`。 |

### 7.3 正式比较与扩展

1. 开发对照按原配置报告，正式表另核对同一测试划分、物理评分器、材料条件和交付规则。五城纯常态见 [A1-v2](../../results/GENFP_WATER_A1_V2_2026-12-13.md)。
2. 分列推理可用信息、前向与伴随求解、测试期修复、端到端耗时及按拓扑配对的不确定性。五种子正式评测待定。
3. 同日提案建议优先考虑微血管灌注，已有数据与物理预检。导热与辐射保留为另一扩展候选，Braess 作为可选储备。
