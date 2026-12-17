# 相关工作写作底稿

2026-12-03。本文档是论点与来源索引，不是投稿稿件。[基线登记](../../experiments/baselines/EXTERNAL_BASELINE_REVIEW_2026-12-03.md) 另列首次公开日期、发表 venue、实际实现和对照角色；[分布式 Physarum 对照](../../experiments/baselines/PHASE3C_DISTRIBUTED_PHYSARUM.md) 记录官方代码的独立复现。

> **范围（2026-12-09）**：本底稿记录材料适应与 N-1 韧性的阶段叙事。现行问题与主任务见[五问七要素研究重构](../theory/GENFP_RESEARCH_RECONSTRUCTION_2026-12-09.md)。近期文献谱系和两类外部学习基线见[基线与任务协议](../baselines/GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md)。

## 当前相关工作与基线组织

最终外部学习对照按两个功能族组织，而非把所有图网络论文混在一起：

1. **通用约束学习型优化器**：FSNet 的可微可行性寻求、ICASSP 2026 的原始-对偶展开 GNN，以及作为 AC-OPF 专项预印本的 PINCO。它们回答约束求解机制能否迁移到本项目任务。
2. **同类型的学习型网络形成与设计方法**。Varbella 等用图强化学习扩建输电走廊。NEMARL 学习连接增删，Zhu 等学习抵抗攻击的增边策略。固定水网的领域对照候选是 SPIGNN-Grad，优先核对管径变量、预算和代理训练数据。见[候选与准入规则](../baselines/EXTERNAL_BASELINE_SURVEY_2026-12-09.md#0-新范围下的两类学习型外部基线)。

每个候选还需标出它实际改变的是节点、连接、边材料还是物理运行状态。用 GNN、RL 或“topology”一词本身不足以进入数值主表。解析 GenFP、Physarum 动力学、鲁棒 LP/SDP 属于解析参照，不混入这两类学习型基线。PINCO 当前按 arXiv/CoRR 预印本引用，不标为 ICLR 2025 录用论文；来源和谱系见[当前对齐文档](../theory/GENFP_STRUCTURE_GROWTH_RESEARCH_ALIGNMENT_2026-12-09.md)。

## 证据与引用位置

| 写作主题 | 原始来源 | 该引用支持的论点 | 写作边界 |
|---|---|---|---|
| A1 流量–电导反馈与结构形成 | Tero、Kobayashi 与 Nakagaki [JTB 2007](https://doi.org/10.1016/j.jtbi.2006.07.015)；Tero 等 [Science 2010](https://doi.org/10.1126/science.1177894)；Ronellenfitsch & Katifori [PRL 2016](https://doi.org/10.1103/PhysRevLett.117.138301)；Almeida 等 [MMAS, online 2025 / issue 2026](https://doi.org/10.1002/mma.70359) | 连续管径受流量反馈强化和衰减，可随需求组织输运路径；生长也可改变优化景观，固定总体积的 H-P 网络可形成铁路/通信结构。 | 不把我们带重力 OD 和部分降级算子的连续代理实验称为原东京实验复刻；这些工作意味着“物理反馈长出网络”仍须进一步精确界定具体机制差异。 |
| A2 多商品与时变负载 | Lonardi、Facca、Putti 与 De Bacco [PRR 2021](https://doi.org/10.1103/PhysRevResearch.3.043010)、[PRE 2023](https://doi.org/10.1103/PhysRevE.107.024302) | 多商品可共享候选管网并共同驱动适应；时变负载的统计结构可影响环路形成。 | 多 OD、本边连续适应和环路并非本项目首次引入。 |
| A3 损伤和冗余 | Katifori、Szöllősi 与 Magnasco [PRL 2010](https://doi.org/10.1103/PhysRevLett.104.048704)；Hu 与 Cai [PRL 2013](https://doi.org/10.1103/PhysRevLett.111.138701) | 前者用逐链路损伤的平均耗散以及稀疏波动负载解释环路；后者用响应局部流量的适应律，讨论波动下的层级环。 | 不把显式考虑单边损伤、故障诱导环、或局部流量反馈写作新颖性。比较应落在相同任务上的备用边边际收益与达到目标的成本。 |
| B1 邻域内层求解 | Oishi 等 [Scientific Reports 2026](https://www.nature.com/articles/s41598-026-61965-x)，[Methods、Theorem 1 和 Figs. 3–4](https://www.nature.com/articles/s41598-026-61965-x_reference.pdf) | 外层调电导、内层做邻居 Chebyshev 近似；内层误差条件支持实际收敛。算例展示涨价后的平滑重分流。 | 邻居矩阵向量乘与端到端分布式是两回事。官方实现用全局残差检查与集中停止；它求的是线性代价 OT，不是显式 N−1 材料设计。 |
| B2 连通性代理与设计动作 | Ghosh、Boyd 与 Saberi [SIAM Review 2008](https://web.stanford.edu/~boyd/papers/eff_res.html)；Bhoite 等 [2026-09-24 预印本](https://arxiv.org/abs/2609.29790)；Zhu 等 [Nature Communications 2026](https://www.nature.com/articles/s41467-026-70745-0) | 全对有效电阻可用于边权分配，也可作为预算约束增边的性能指标；节点移除下的巨连通分量刻画另一类结构韧性。 | 说明对象和指标，不把全对电阻、节点移除连通性与带定向需求的故障耗散视作同一任务。 |
| C1 学习更新与物理平衡 | Stern、Hexner、Rocks 与 Liu [PRX 2021](https://doi.org/10.1103/PhysRevX.11.021045)；Stern 等 [PRL 2025](https://doi.org/10.1103/PhysRevLett.134.147402)；Grattarola 等 [NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/af87f7cdcda223c41c3f3ef05a3aaeea-Abstract.html) | Coupled learning 通过物理响应实现局部学习；物理平衡和任务目标可形成不同但耦合的两个优化；GNCA 给出共享局部转移律的学习范式。 | 正文强调我们的边级规则由全图物理量驱动，不把它称为物理硬件学习或纯邻域自治。GNCA 是递归机制对照，不是同一输运算法。 |
| C2 通用约束学习型优化 | [DC3，ICLR 2021](https://openreview.net/references/pdf?id=2caOwxYZH)、[FSNet，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3874e2be479a9d4e94d4514046c1f934-Abstract-Conference.html)、[Unrolled GNNs，ICASSP 2026](https://ieeexplore.ieee.org/abstract/document/11463159)、PINCO [arXiv:2410.04818v2](https://arxiv.org/abs/2410.04818v2) | DC3 用补全和校正满足约束；FSNet 直接寻找可行解；Unrolled GNN 学习原始–对偶迭代；PINCO 是 AC-OPF 专项的物理约束 GNN 预印本。 | PINCO v1 的 ICLR 投稿状态不等于录用；截至本轮未查到后续正式 venue。按原机制保留后，才考虑作为通用方法学近邻对照。 |

## 三段论证顺序

1. **输运网络如何形成。** 先用 A1 说明仿生对象是管道电导与流量的反馈。再用 A2、A3 从形成有效路径转向形成有备用价值的结构。过渡到本项目要检验的量：常态流相近或近零的边，在其他边受损时是否具有不同的边际价值。
2. **韧性和局部性不是同一个维度。** 用 B2 区分结构连通、全对有效电阻和已知需求下的故障耗散；用 B1 从「更新写在边上」推进到「更新所需的信号能否仅靠邻居获得」。把集中物理求解、局部共享参数和纯分布式运行分别写清。Oishi 放在这段，不用来替代 N−1 主表的数值同台比较。
3. **学习究竟补哪一部分。** 用 C1 区分学习局部规则与获得局部物理信号，再用 C2 区分一次性预测、迭代可行性、原始–对偶迭代和学到的更新。随后引出同故障目标和同材料预算下的比较：给解析法和学习法相同的故障信号，检验按等耗时计能否更有效分配备用电导。GenFP 和符号律放在本文内部对照，不从相关工作「借来」。

## 投稿前证据检查

- **可以下的定位判断**：项目建模的是连续电导上的自适应输运。当前 TI 用全图物理信息构造共享边级更新，可以研究常态流不足以辨识的备援价值。[Twin-Rung 构造与导数范围](../theory/THEORY_DOMAIN_DERIVATIONS.md#L103) 支持这一限定下的判断。
- **需等下一轮数据的主张**：在未见拓扑、负载偏移和等耗时条件下，学习预处理优于同信息的解析更新。符号刹车对照只说明手写派生规则里的刹车收益未成立，不能代替原 TI 的输入消融。
- **不要合并的口径**：Oishi 是成本变化后的适应，当前 N−1 工作以预设单边降级或失效工况设计；SNDlib、IEEE 的结果属于拓扑代理，原生容量工程或潮流约束需要自己的评测协议。若讨论真正分布式，应单独提供通信预算、停止机制和方程残差。
