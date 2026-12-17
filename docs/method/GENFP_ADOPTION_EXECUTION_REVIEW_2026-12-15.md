# GenFP | X21 后的文献复核：如何协调材料去向与实际搬量

> 2026-12-16 后记：[X22 实际验证](../../results/GENFP_MICRO_JOINT_READOUT_2026-12-16.md)已按分块限幅执行。下文保留实验前判断，执行结果以归档为准。

2026-12-15 · [研究大纲](../GENFP_RESEARCH_OUTLINE_2026-12-15.md#finite) · [数学推导及反例](../theory/GENFP_ADOPTION_EXECUTION_GEOMETRY_2026-12-15.md) · [X21 冻结结果](../../results/GENFP_MICRO_ACTION_WITNESS_2026-12-15.md) · [既有基线审查](../baselines/EXTERNAL_BASELINE_SURVEY_2026-12-09.md)

**判断：保留联合学习作为唯一待议的模型验证，但改写它要回答的问题。** 学习方向与步长已有直接先例。GenFP 需要解释的是：在材料守恒、平衡响应耦合的网络里，为什么同样搬动一份材料会产生不同的功能后果；在有限次反馈内，神经策略能否按状态选择交换组成和实际搬量，既保护必要功能又保留效率收益？

本轮只查原文、读现行实现、推导数学性质。未启动新实验或训练。以下先记来源，再列项目判断。

## 1. 文献证据

这是针对 X21 的定向调研。检索线索为微循环适应与功耗均匀性、学习方向与步幅、可行域投影与约束展开、决策排序和逐样本限幅。优先核对会议论文集、作者接收稿、原论文公式和实验表。每项保留和当前决定相关的证据，不按跨任务分数排总榜。

### 1.1 功能反馈与输运效率

| 原始工作 | 作者解决的问题、方法与证据 |
|---|---|
| [Pries、Secomb、Gaehtgens，1998，American Journal of Physiology](https://pubmed.ncbi.nlm.nih.gov/9683420/) | 以组织需要驱动的管径适应为问题，建模壁面剪应力、压力、流量相关代谢刺激和沿管壁向近端传导的刺激。所研究的是生理反馈下的结构适应与稳定性，证据来自模型和模拟。[期刊 DOI](https://doi.org/10.1152/ajpheart.1998.275.2.H349) |
| [Chang 与 Roper，2019，Journal of Theoretical Biology](https://pmc.ncbi.nlm.nih.gov/articles/PMC6599712/) | 在固定拓扑上以带约束的梯度法调整导通，分别研究规则毛细血管床和斑马鱼躯干。正文图 2 的导通重排与均匀流优化说明均匀性和低耗散可以相互牵制。文章的均匀性指标与逐管最低灌注是两个目标。[期刊记录](https://doi.org/10.1016/j.jtbi.2018.10.049) |

### 1.2 学习优化与可行性

| 原始工作 | 作者改变的计算环节 | 适用条件与可复核证据 |
|---|---|---|
| [Jaggi，ICML 2013](https://proceedings.mlr.press/v28/jaggi13.pdf#page=1)，Frank–Wolfe | 算法 1 按线性子问题选可行点，再从当前解向该点做凸组合。 | 凸可行集、线性优化子问题和相应目标条件是其分析的一部分。 |
| [Wichrowska 等，ICML 2017](https://proceedings.mlr.press/v70/wichrowska17a/wichrowska17a.pdf#page=4) | §3.2.4 式 (5)–(6) 将学习优化器的张量更新分解为归一化方向与步长，递归调节相对学习率。 | 用梯度历史学习参数优化；§4.3 采用部分展开训练。并非给定总材料预算的管网调配。 |
| [Tordesillas 等，RAYEN，作者版本](https://arxiv.org/abs/2307.08336) | [§3](https://arxiv.org/pdf/2307.08336#page=6) 从可行域内点沿输出方向计算与显式边界的相交关系，限制射线长度。 | 主体针对有可计算结构的凸约束。附录还讨论特定非凸几何，对应保证依赖所给的几何条件。 |
| [Zhou 等，Descent-Net，作者接收稿](https://chenshixiang.github.io/papers/descent-net.pdf#page=14) | §4.3 式 (19) 与算法 1：从可行点读取梯度信息，展开学习方向；按线性不等式算可行上限，再乘分阶段学习的 sigmoid 系数。 | [表 C4](https://chenshixiang.github.io/papers/descent-net.pdf#page=29)的凸 QP、8 阶段，固定步、最大可行步、学习比例的目标相对误差依次为 0.012、0.033、0.00031。仅为其原任务内比较。 |
| [FSNet，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3874e2be479a9d4e94d4514046c1f934-Abstract-Conference.html) | 网络提出设计后最小化违反程度，通过修复迭代反传，联合预测误差和修复后目标训练。 | [正文 §3–4](https://arxiv.org/pdf/2506.00362#page=4)的可行性分析有光滑性、PL 等条件。修复成本与外部交付分开核算。 |
| [Chzhen 与 Donti，ICLR 2026，FAB](https://proceedings.iclr.cc/paper_files/paper/2026/hash/7991a1ef0ff5f56d2e0ac8134dfe68d0-Abstract-Conference.html) | 学习可行解到简单潜空间的编码和解码，固定该映射，在潜空间投影后解码。 | [§3.2、表 1–3](https://arxiv.org/pdf/2604.03489#page=6)包含非凸可行集和强化学习任务；这是近似修复，实际可行率和计算成本需同时评估。 |
| [Hadou 与 Ribeiro，CDU，2026 长文 v2](https://arxiv.org/pdf/2601.17274v2) | 原始网络按乘子优化拉格朗日量，对偶网络迭代改变乘子；训练用原始下降和对偶上升约束及交替更新。 | 无线任务用速率和约束违反共同衡量，表 III 以其六层方法设目标。[ICASSP 会议版](https://doi.org/10.1109/ICASSP55912.2026.11463159)和长文范围不同；[原仓库审查](../baselines/GENFP_CDU_AUDIT_2026-12-14.md)另列。 |
| [Saravanos 等，FlowOptimizer，ICML 2026](https://proceedings.mlr.press/v306/saravanos26a.html) | 会议摘要说明：在一组并行候选上学习速度场，可利用目标值、梯度与群体统计；先做位移匹配，再端到端微调。 | 涵盖非凸测试、机器人、电网和供应链。此处只按正式摘要辨认候选组织形式，不引用其求解次数或复现成绩。 |

**版本核实。** Descent-Net 的 [2025 年预印本 v2](https://arxiv.org/abs/2512.11396)题名较宽，公式为 (12)，比较在表 10；[作者发表列表](https://chenshixiang.github.io/Publications.html)标注以 *Linearly Constrained Optimization* 为题获 *Journal of the Operations Research Society of China* 接收。本文采用作者接收稿的公式与表号，未将匿名投稿稿件算作 ICLR 成果。

### 1.3 决策质量与训练归因

- [Mandi 等，ICML 2022，§4.2–4.3](https://proceedings.mlr.press/v162/mandi22a/mandi22a.pdf#page=4)：在候选解子集上把代价预测转成排序学习，构造点误差相同但决策后悔值不同的例子。核心比较是候选相对质量。
- [Chen、Wu、Hong，NeurIPS 2020，§1](https://proceedings.neurips.cc/paper_files/paper/2020/file/9ecff5455677b38d19f49ce658ef0608-Paper.pdf#page=2)：用不加隐私噪声的例子说明逐样本限幅本身可能改变平均梯度方向，再分析梯度分布与偏差之间的联系。

## 2. 对 GenFP 的独立判断

按问题排列，箭头表示分析顺序，并不主张论文间有直接继承关系：

~~~text
物理与生物反馈：管径适应 / 均匀供给与耗散冲突
    → 为什么必须看局部功能，而不能只看全网耗散
材料更新：线段更新 / 学习方向和步长 / 可行域射线
    → 如何将受预算约束的材料送到不同路径
功能评价：候选修复 / 原始与对偶展开 / 决策排序
    → 材料合法后，哪些对象在真实重平衡中受益或受损
训练动力：真实轨迹的任务梯度 / 共享读出 / 样本限幅
    → 同一策略能否在不同状态中选择合适的组成与搬量
~~~

**第一处区别：材料合法与功能达标。** 在凸材料盒里可以放心地向合法提议插值。若服务由重平衡后的绝对流量规定，两个达标设计的中间点仍可能让一条目标管断流。[桥式反例](../theory/GENFP_ADOPTION_EXECUTION_GEOMETRY_2026-12-15.md#51-为什么沿线缩步不等于线性可行步)给出精确构造。Descent-Net 的线性可行步和 RAYEN 的射线机制不能直接承诺这里的灌注。GenFP 也不是 Frank–Wolfe 的线性最小化算法。

**第二处区别：神经策略与物理判据。** 多个候选按真实结果选最优可以验证动作空间，不能证明具备在线决策能力。X21 的两跳预演在 83/127 和 25/26 对原步与安全半步上反序。它对应排序问题，却不等于当前策略用的全部信息，更不要求网络预测任意候选的精确全流场。应该评价已有策略在真实轨迹上选出了什么。

**第三处区别：仿生动机与模型贡献。** 局部刺激与跨段传导给出物理信息如何返回供给路径的启发。材料总量竞争是研究任务的约束，共用供料路径的协作来自物理重分流。采纳与执行是本项目组织决策的方式，没有把两个神经输出对应成两类真实生理器官。我们能主张的是检验一种可计算的适应原则。

**对照结论。** CDU 仍是微血管优先考虑的多步学习近邻。FSNet 适于比较末态修复后质量。Descent-Net 是最接近本轮控制分解的先例，直接迁移须处理原始失守起点与非线性服务边界，不能把它锁在材料盒内的表现当成原方法的失败。其余工作用于确定研究问题和理论边界，本次不扩展实验清单。

## 3. 与现有实现逐项核对

| 部件 | 代码事实 | 影响判断的细节 |
|---|---|---|
| 方向与逐管排序 | [X19 ingredients](../../experiments/extensions/microvascular/p2_x19_model.py#L88)、[X17 design](../../experiments/extensions/microvascular/p2_x17_model.py#L75)。共享提议 $s$、完整提议 $f$、路径修正后的逐管分数 $q$ 随状态重算。 | 冻结的是参数。X21 固定状态才同时固定这些量。$s$ 和 $f$ 不是“保证安全解”和“保证高效解”。 |
| 采纳头 | [输入](../../experiments/extensions/microvascular/p2_x17_model.py#L87)为边界控制比例、最差余量、加权同管趋势和前次执行误差。[4→16→1 读出](../../experiments/extensions/microvascular/p2_x19_model.py#L60)有 97 参数；[X20](../../experiments/extensions/microvascular/p2_x20_model.py#L64)乘 6 后取 sigmoid。 | 采纳比例 $\theta$ 规定从 $s$ 向 $f$ 交换多少份额。四维摘要不直接等于整张图。观测中的[原始余量](../../experiments/extensions/microvascular/p2_factors_frozen.py#L317)与训练、验收加入流量容差的余量分清。 |
| 配额结算 | [两侧定额](../../experiments/extensions/microvascular/p2_x12_model.py#L62)在 $s,f$ 确定的各管区间内按分数调整；两侧各分配 $\theta\,\mathrm{TV}(s,f)$。 | 改 $\theta$ 可改变从 $x$ 出发的方向和长度。只有在[特定退化条件](../theory/GENFP_ADOPTION_EXECUTION_GEOMETRY_2026-12-15.md#4-什么时候真的多出一个调节方向)下，两个控制才能在整族动作上合成一个方向变量。 |
| 执行头 | [候选特征](../../experiments/extensions/microvascular/p2_x14_model.py#L22)、[Ratio-10 掩码](../../experiments/extensions/microvascular/p2_x15_model.py#L31)、[执行](../../experiments/extensions/microvascular/p2_x20_model.py#L73)。有效输入含边界、当前及预演余量两档、压力比例、风险加权余量变化、趋势、误差与局部相对位移。 | 原 12 个输入中的总拟议搬量、最大相对步幅两槽归零；局部相对位移仍提供部分尺度信息。不应说“完全看不见搬量”。225 参数中第一层 2×16 个权重无数据梯度，至多 193 个直接收到数据梯度。AdamW 的解耦衰减另计。 |
| 状态反馈 | [真实执行点](../../experiments/extensions/microvascular/p2_x20_model.py#L74)为 $y=x+\alpha(p_\theta-x)$，下一拍校准使用该点的[历史预演](../../experiments/extensions/microvascular/p2_coordination.py#L99)。 | 当前执行头看的是候选原幅预演。X21 事后比较的半步与原步预演不是本拍已有的二选一模块。 |
| 反传与优化器 | [X20 训练入口](../../experiments/extensions/microvascular/p2_x20_fit.py#L47)、[参数视图](../../experiments/extensions/microvascular/p2_x20_model.py#L44)、[逐轨迹限幅](../../experiments/extensions/microvascular/p2_x14_model.py#L130)都只接了采纳头。 | 只改 requires_grad 不能完成联合学习。将来须一起核对参数视图、优化器、冻结审计、恢复和封存。总结构不增加参数；两读出合计 322 参数，其中至多 290 个有数据梯度通路，不能把这个计数当作动作维数。 |

## 4. 研究裁决与下一项可证伪问题

**现有证据。** [分臂表](../../results/GENFP_MICRO_ACTION_WITNESS_2026-12-15_ARMS.csv)与[连续量核查](../../results/GENFP_MICRO_ACTION_WITNESS_2026-12-15_SCALE.csv)的基准是原步全图失守，而不是全样本。只缩步能在闭塞 110/150、定流 26/30 个切点保住功能和至少一半原降耗；加入半搬量换组成，分别多覆盖 24、1 个。闭塞 125 个半搬量合格切点中，124 个只在所测的更高采纳一侧找到合格动作。这里的“只”限于离散候选。连续收益对照也支持两组有差异，但损伤、边界和规模并未全因子隔离。

**新推导改变了什么。**

1. [三支路反例](../theory/GENFP_ADOPTION_EXECUTION_GEOMETRY_2026-12-15.md#1-三支路只换组成或只缩步都可能失败)说明，某些状态下仅调整一个量不能解决效率与功能冲突。一般情况下，能否独立调整要先看分配曲线，再看重平衡对目标管的响应。
2. [共享决策条件](../theory/GENFP_ADOPTION_EXECUTION_GEOMETRY_2026-12-15.md#61-单状态可调与共享读出可学)说明，即使每个切点都有好动作，相同观测要求互不相容的输出时，一个策略也选不出来。反过来，现有预演单分数反序不能证明全部观测碰撞。
3. [训练推导](../theory/GENFP_ADOPTION_EXECUTION_GEOMETRY_2026-12-15.md#7-训练目标在奖励什么)给出两类相消：原采纳通路内部可能相消，跨轨迹更新也可能相消。仅凭首末结果不能判定哪种已经发生。

**建议保留一个问题：不改变神经策略能看到的信息，只让既有执行读出参与学习，能否在同预算内减少恢复后再失守，而不普遍压低安全状态的降耗？** 这比论证“必须有两个网络”更接近研究目标。

| 若以后获批 | 建议的唯一配对口径 |
|---|---|
| 对照与起点 | A 复用原 X20 只训采纳头的封存结果；B 从同种子 X20 **初始**策略训练两头，不从 X20 的 E24 接着训练。逐项复核同起点与批序。 |
| 归因选择 | 建议 B 按头分块、按轨迹各限幅 1，分别求批均值，保留 A 的采纳梯度处理。明确联合上界为 $\sqrt2$。若必须保持总上界 1，就采用联合限幅，但把收益归于整套训练方法，并同批记录重新加权前后的梯度。二选一，不增第三臂。 |
| 保持不变 | 不增模块、输入、标签或候选真值，不恢复两个屏蔽槽。原 X9b 损失、图与闭塞暴露、24 轮、双种子、15 步完整反传及每轨迹 16 次平衡不变。X21 的切点和事后优选不作为训练数据。 |
| 证据 | [联合线](../../experiments/protocols/GENFP_MICRO_DIRECT_ADOPTION_2026-12-15.md)不变。先报全样本持续保持和末态，再报同底图共同达标功率、首达后剩余观察步数、实际与净搬量。若采纳高而实际少搬的行为出现，须同起点确认是否保住服务或降耗，单看门值没有判别力。 |
| 结论 | 改善只来自普遍缩步、牺牲完整图，或只提升一个种子，均不足以支持状态协调。若同预算联合学习无净增益，保留 X19 参照和 X21 能力边界，按阶段一范围收口。 |

以上是讨论选项，不是开训协议。原训练文件、候选资格和留出网使用约定不变。

## 5. 论文取舍

- **科学问题。** 在资源受限的输运系统中，边界与真实需求决定材料调整的基本倾向；局部功能受到威胁时，策略如何在维持必要服务的条件下保留效率收益？
- **正文。** 用三支路例子说明一次合法交换为何仍会出错，用 $y=x+D u_\theta$ 解释分配组成与搬量。结合[固定动作切点图](../../results/GENFP_MICRO_ACTION_WITNESS_2026-12-15_FIG.png)给出“可达与可识别的差距”。主结果仍是有限步末态和全过程表现，不能用事后可达率代替。
- **附录。** 放定额距离、整族退化、真实服务雅可比、预演反序与限幅反例。区分解析结构、原实现和已观察证据。不将“学习方向和步长”本身列作首创。
