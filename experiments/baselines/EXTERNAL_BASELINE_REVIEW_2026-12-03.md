# 外部基线与 2026 对照选型

核对日期：2026-12-03。首次公开日期以 arXiv v1 或期刊线上日期为准。会议年份与线上公开日期分列。仓库里的方法名指实验实现；原论文的录用不等于仓库实现复现了该论文。

**选型结论**：主表优先补独立的学习方法，尤其是目前主要和非线性 L2O 比较的水网组。PGMM 属于等耗时求解器对照，Phase 3C 的 Oishi 复现属于分布式 OT 实验。实验分工见 [GenFP 研究方向](../../docs/method/GENFP_RESEARCH_DIRECTION.md)。

**2026-12-07 更新**：已有 `LearnedMirrorDescent_L2O` 和 `Nonlinear_L2O` 数值已移至[内部机制表](../../results/GENFP_L2O_MECHANISM_CONTROL_2026-12-07.md)。随后提出的 μLO 优先准入决定，经任务与核心机制复核后撤回：其原生对象是神经网络权重，μP 的层级宽度结构与当前资源变量不匹配；保留相关工作和可选跨任务诊断。主要外部对照按[执行方案 §E](../protocols/GENFP_ICML2027_EXECUTION_PLAN_2026-12-07.md#e-外部学习基线先确认任务与核心机制匹配)重新核对任务适配性。下表保留历史追溯。

## 已跑对照及其出处

| 仓库行 | 原工作与首次公开 | 正式发表或录用 | 在本任务比较什么 |
|---|---|---|---|
| `Tuned_Physarum_ODE` / `Classical_Tero_ODE` | Tero、Kobayashi 与 Nakagaki，[A mathematical model for adaptive transport network in path finding by true slime mold](https://doi.org/10.1016/j.jtbi.2006.07.015)，2006-07-24 在线；Tero 等，[Rules for Biologically Inspired Adaptive Network Design](https://doi.org/10.1126/science.1177894)，2010-01-22；Lonardi 等，[Designing optimal networks for multicommodity transport problem](https://arxiv.org/abs/2010.14377)，2020-10-27 | *Journal of Theoretical Biology*，2007-02-21 出刊；*Science*，2010-01-22；[*Physical Review Research*](https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.3.043010)，2021-10-04 | 仓库使用归一化 RMS 多 OD 常态流量、固定幂律、逐步预算投影。用于比较固定流反馈和学习更新；是同任务适配，不是三套独立复现或 Science 东京原协议。 |
| `GraphGPS_RRWP` | Rampášek 等 [GraphGPS](https://arxiv.org/abs/2205.12454)，2022-05-25；Ma 等 [GRIT](https://arxiv.org/abs/2305.17589)，2023-05-27 | [NeurIPS 2022 主会](https://proceedings.neurips.cc/paper_files/paper/2022/hash/5d4834a159f1547b267a05a4e2b7cf5e-Abstract-Conference.html)；[ICML 2023](https://proceedings.mlr.press/v202/ma23c.html) | GraphGPS 的局部消息传递和全局注意力，叠加 GRIT 的随机游走结构编码。一次预测并投影，对照多步流场反馈。不是完整 GRIT。 |
| `FSNet_2025_5/15` | Nguyen 与 Donti，[FSNet](https://arxiv.org/abs/2506.00362)，2025-05-31 | [NeurIPS 2025 主会](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3874e2be479a9d4e94d4514046c1f934-Abstract-Conference.html) | 神经初始化后先精确投影、再优化运输目标。原文第 3.1 节的迭代在最小化约束违约。报告为 **FSNet-style projected refinement**。 |
| `LearnedMirrorDescent_L2O`（内部） | 借鉴 Metz 等 [VeLO](https://arxiv.org/abs/2211.09760)，2022-11-17；Thérien 等 [μLO](https://arxiv.org/abs/2406.00153)，2024-05-31 | 自建实现无独立发表；参考工作中 μLO 为 [ICLR 2026 主会](https://proceedings.iclr.cc/paper_files/paper/2026/hash/66fdfe692a360dfbad1fba32f64694da-Abstract-Conference.html) | 同任务训练的逐边学习优化器，用完整 N−1 目标的自动微分梯度和动量。与 TI 对照推理反传的成本和性能。没有加载外部权重，也未实现 μLO 的 μP 元训练方案。 |
| `Projected_GNN_FullOD`（Phase 1.6） | Min 与 Azizan [HardNet](https://arxiv.org/abs/2410.10807)，2024-10-14；Dogoulis 等 [KCLNet](https://arxiv.org/abs/2506.12902)，2025-06-15 | HardNet [作者页](https://azizan.mit.edu/) 列为 *JMLR* 已接收（短版 NeurIPS 2025 约束机器学习 workshop）；KCLNet [ECML PKDD 2025 Applied Data Science track](https://link.springer.com/chapter/10.1007/978-3-032-06129-4_6)，2025-10-02 线上 | 对照一次预测后的硬约束。HardNet 原文处理输入依赖的约束，KCLNet 把预测功率流投影到 KCL 超平面；这里投影的是电导设计的材料预算，非两者原算法。 |
| `Recurrent_PrimalDual_GNN`（Phase 1.6） | Hadou 与 Ribeiro，[Unrolled Graph Neural Networks for Constrained Optimization](https://arxiv.org/abs/2509.17156)，2025-09-21；[扩展长文](https://arxiv.org/abs/2601.17274)，2026-01-24 | 图版 [IEEE ICASSP 2026](https://ieeexplore.ieee.org/abstract/document/11463159)，[5 月 5 日报告](https://www.cmsworkshops.com/ICASSP2026/view_paper.php?PaperNum=10174&bare=1)；长文按 arXiv 预印本引用 | 原文学习耦合原始与对偶更新，并对训练施加下降/上升约束。仓库借鉴递归原始–对偶，使用流量代理和预算投影；未复现原论文的训练约束。对照精确物理内层求解对迭代的价值。 |
| `SolverFree_GNCA_FullOD`（Phase 1.6） | Grattarola、Livi 与 Alippi，[Learning Graph Cellular Automata](https://arxiv.org/abs/2110.14237)，2021-10-27；Gala 等 [E(n)-GNCA](https://arxiv.org/abs/2301.10497)，2023-01-25 | [NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/af87f7cdcda223c41c3f3ef05a3aaeea-Abstract.html)；[*TMLR*，2024-04](https://openreview.net/pdf/472f096903626da2e235740dea1a7e5d953e77af.pdf) | 本地实现为共享边更新，迭代内不重新求解 Kirchhoff；`FullOD` 初始化仍使用一次流场。对照仅靠图上递归能否替代持续物理反馈，并非等变 GNCA 的复现。 |

实现定位：[经典与早期机制对照](../../src/baselines.py)、[现代基线](../../src/modern_baselines.py)、[Phase 1.6](../../scripts/run_phase1_6.py)、[Phase 2.5A 主比较](../../scripts/run_phase2_5a_sndlib26.py)。[Alim 等 2017](https://www.pnas.org/doi/full/10.1073/pnas.1618114114) 是黏菌信号传播的生物机制依据；数值对照表里的经典 ODE 来源是 Tero 2007/2010。

## 表格分类

- **外部文献驱动的任务适配**：上表所列方法。采用论文启发的更新规则或结构，但在本项目目标、输入与约束下实现。
- **通用求解与评分参照**：Uniform、MST、PGD 和多起点参考；多起点参考是已找到的可行解，不是全局最优证书。
- **内部理论、蒸馏与消融**：`GenFP` 是按本项目目标与预算推导的解析更新；`Symbolic_*Brake` 是由 `TI_Full` 响应面启发的手写机制规则。给通用学习更新头接入我们的物理特征，也归入内部受控归因。

## 2026 候选与决定

Oishi 作者实现及独立验收见 [Phase 3C 对照](PHASE3C_DISTRIBUTED_PHYSARUM.md)。其协议保持单列，不改变以下面向主任务的选型。

| 工作与日期 | 原论文机制和结果 | 在项目中如何用 |
|---|---|---|
| **Oishi 等，[Physarum-based approach to distributed optimal transport on graphs](https://www.nature.com/articles/s41598-026-61965-x)**，*Scientific Reports*，2026-07-08 接收，07-14 在线 | [正文 Theorem 1、Methods 与 Figs. 3–4](https://www.nature.com/articles/s41598-026-61965-x_reference.pdf)：外层更新电导，内层用邻居通信做 Chebyshev 近似求解。作者在内层误差界下证明收敛至残差邻域；示例接近线性规划解并在两条边的通行代价提高后重新分流。 | **优先纳入相关工作；需要检验分布式主张时复现。** 它已经展示了不依赖中心化 Laplacian 求解的 Physarum 更新。本文当前 TI 使用全图求解与预算归一化，应定位为共享边级更新配合全图物理反馈。用论文自己的线性代价 OT 和成本扰动复核；若做邻居通信实验，单列误差、消息轮数、恢复时间。不能把其原结果和材料等预算、显式 N−1 目标混排。 |
| Bhoite 等，[Budget-Constrained Graph Augmentation for Robust Network Design via Kirchhoff Index Minimization](https://arxiv.org/abs/2609.29790)，2026-09-24 arXiv v1，未核实正式接收 | 对既有加权图选择恰好 `k` 条新边并分配权重，以总有效电阻为目标；使用 SDP 参考及秩一更新的贪婪算法。 | 比 Oishi 更晚，适合作为固定增边数或结构代理的参考。其跨节点对平均指标与实际 OD 加权、故障后耗散不同；其离散安装约束也与连续电导不同。当前不把它加进主比较。 |
| Zhu 等，[Design of robust networks via reinforcement learning prompts the emergence of multi-backbones](https://www.nature.com/articles/s41467-026-70745-0)，*Nature Communications*，2026-02-26 接收，03-20 在线 | 强化学习优化节点移除过程中的巨连通分量稳健性，报告多骨架冗余。 | 适合讨论连通韧性和冗余结构；目标不是给定 OD 的 Kirchhoff 输运耗散，当前不做同表基线。 |

**下一步的优先级**：先补与核心能力相符的外部学习对照，同时用内部受控实验分别量化故障物理表达与学习步长的贡献。锁定候选边、OD、故障算子和验证预算，在未参与调参的拓扑或需求上报告同步数、等耗时的目标差与备用边分配。若研究扩展到「邻域信息是否足以形成故障备援」，Oishi 进入单列的通信受限实验。

**已有机制边界**：[Katifori、Szöllősi 与 Magnasco](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.104.048704) 已用逐边损伤平均耗散刻画环路（[2009-05-29 预印本](https://arxiv.org/abs/0906.0006)，*PRL* 2010-01-29）。因此项目的区别不是「故障诱导环路」或「首次考虑单边损伤」，而是在给定故障协议下比较全图备用信号、连续预算与学习更新所带来的可测收益。

## 求解效率对照

- 当前 `PGD_50` 是对数空间投影 Adam，`Best_Known_Ref` 是同一个 `_refine` 的四起点版本。这两行覆盖一次快速一阶求解和多起点参考，不是两套独立优化算法。[源码](../../src/baselines.py#L609)
- 当前 L2O 回答「与另一学习优化器相比」，GenFP 和符号律回答「与本文内部解析对照相比」。经典 ODE 与一次性图网络不检验「强的非学习自适应步长与动量在同样耗时下是否已经足够」。[历史 SNDlib-26 数据](../../outputs/phase2_5_expansion/sndlib26_results.md) 中 TI Full T15 相对 GenFP T50 的配对差异 95% 区间为 `[-0.68%, +1.28%]`，没有确立优势。
- **已纳入效率先导：Lapucci 等的 PGMM**，[Projected Gradient Methods with Momentum](https://link.springer.com/article/10.1007/s10957-026-03054-7)，*Journal of Optimization Theory and Applications* 210:20，2026-06-19 接收，2026-07-03 发表。有[作者代码](https://github.com/DiegoScuppa/PGMM)。实现保留两维二次模型联合选择梯度步与动量，以及可行投影和回溯，并接入现有输运目标。SPG（[Birgin 等，SIAM J. Optim. 2000](https://doi.org/10.1137/S1052623497330963)）可作为同约束投影、无该动量模型的经典控制。

### 保留原 N−1 目标的准入方式

主协议采用 `D_after=min(D, d_fail_ratio*D_unif)`。折点违反原 PGMM 的光滑要求，不能静默平滑或换成相对衰减。对正故障地板，令 $x_e=L_eD_e^\gamma/B$ 为材料份额，$y_e$ 用同一坐标表示边自身在其故障工况下的剩余电导。记 $l_e$ 为电导下限的份额，$c_e$ 为故障地板的份额。使用以下仿射约束：

$$
\sum_e x_e=1,\qquad x_e\ge l_e,\qquad \min(l_e,c_e)\le y_e\le c_e,\qquad y_e\le x_e .
$$

故障工况仅把对应故障边的电导替换为 $D_e(y_e)$，其余仍取 $D(x)$。固定 $x$ 时，耗散对剩余电导单调不增，所以取 $y_e=\min(x_e,c_e)$ 恰还原原目标的值。辅助变量不是新设计自由度，也不改变所有方案的共同评分。优化迭代允许 $y$ 小于规范值，评测曲线则必须用每个候选设计 $x$ 的原始折点目标评分。二维局部约束可逐边投影，再用一个标量乘子满足总份额等式。

在 `lab` 上用四节点、五边和两种注入核验了 24 个输入（`gamma=0.5,0.75,1.0`）。规范辅助变量复现原目标，降低允许的剩余电导不会改善目标；逐边投影与独立 SLSQP 的坐标差均小于 `1e-7`。这是最初的准入检查；三组任务后续的先导结果见 [PGMM 执行记录](PGMM_EXECUTION.md)，尚未做全量正式比较。

**效率比较协议**：沿用相同候选图、OD、故障权重、材料预算与原任务评分。正式扩展时冻结测试图、求解器配置和计时办法，记录初值与精度，将 PGMM 投影、拟合采样和回溯全部计入。比较目标值随耗时、物理解算工作量的变化，并报告约定的任务指标。当前保留等耗时先导，主线优先推进独立学习基线与内部机制验证。
