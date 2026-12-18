# C4-G｜外部基线执行与引用入口

**后续：[C4-H 已完成](GENFP_CDU_STRICT_2026-12-17.md)，[新版矩阵](../archive/genfp_cdu_full_20261217/project_panels.csv)新增 CDU 三行。下文保留 C4-G 当时的缺项。**

2026-12-17 · [分项协议](../experiments/protocols/GENFP_EXTERNAL_RELEASE_2026-12-17.md) · [论文数据](../archive/genfp_external_release_20261217/native_reports.csv) · [项目配置汇总](../archive/genfp_external_release_20261217/project_panels.csv) · [原始审计](GENFP_EXTERNAL_FIDELITY_2026-12-17.md) · [复核指纹](../archive/genfp_external_release_20261217/release.json)

**对任务和指标逐项取证。** 先用原文同题同指标；原表缺该项时，先找同任务、同方法和同输出协议的权重，从输入重新推理。两者都没有时须按冻结的作者算法、数据、预算、评分和停止条件复现。配置无法还原的格子不记分，不降低训练预算代替。原生数值、项目适配、部件一致性检查和数值控制分开发布。这次没有训练或调整自有架构。

## 1. 外部基线清单

| 题目 | 可用对手与证据 | 可作出的比较 |
|---|---|---|
| 独立装填、覆盖 LP | [GD-Net 论文表 1、2](https://papers.neurips.cc/paper_files/paper/2024/file/442553041ab2d860c013b870d5e8f167-Paper-Conference.pdf#page=9) 的 GD-Net 与 GCN，合计 14 行 | 直接采用原表的修复后相对差和绝对差。自建开发矩阵只保留 HiGHS 证书作数值基准。未复用 8 轮短训 |
| 无线功率分配 | [CDU 长文 §VI、表 III](https://arxiv.org/pdf/2601.17274v3#page=13)；另列 [WMMSE-ADMM 作者求解器](../archive/genfp_external_release_20261217/author_solver.csv) | 原任务平均质量耗时用原表。项目同批交付有 WMMSE-ADMM 的 7/16/51 点；CDU 在项目 512 图上的硬交付仍缺 |
| 线性输运 | [BM 原题数值重算](../archive/genfp_external_release_20261217/bm.csv)，有服务要求另列 FSNet、PDL 适配 | BM 只用于其单源格网；无保护换功能不虚设服务修复或乘子。一次预测属于内部控制 |
| 微血管 | [FSNet 与 PDL 图适配](../archive/genfp_external_release_20261217/graph_adaptations.csv)，D、N、M、闭塞逐项核验 | 同图交付与效率。CDU 微血管的 1,294 条记录也从权重复核，仍只作尺度诊断 |
| 导热辐射、水网 | 同一图适配清单，热网 192、原水网 64、新水网 128 配置 | 固定上限和修复器完整停止分列，初态欠缺组另报恢复。未用真实留出 |
| 无线可行组的投影对照 | [Πnet 作者投影层](../archive/genfp_external_release_20261217/author_layer.csv)直接调用，另有[精确 QP 及数值控制](../archive/genfp_external_release_20261217/controls.csv) | 作者投影作用在同一冻结图预测器上。只核验投影算法；不是作者训练的无线模型 |

项目配置汇总含 74 条不同题面或预算的读数：作者数值求解器 3、四域图适配 30、作者投影层 4、数值及投影控制 37。无自有主模型、内部消融、短训或接口占位。四域 30 行中有 10 行是同一 FSNet 权重的完整求解结果，不是新增的 10 个模型。

## 2. 直接引用的数字

[原表摘录](../archive/genfp_external_release_20261217/native_reports.csv)共 25 行，每行附表号、来源、指标和单位。前三组协议如下。

- 装填 S/M/L 的相对差为 GD-Net 16.53/10.68/7.35%，GCN 19.50/10.69/7.37%；覆盖为 26.68/13.09/8.42% 和 21.91/10.91/8.90%。L 到更大规模只录入作者报告的 GD-Net 两行。GCN 数字来自 GD-Net 作者的同题比较。当前独立 S 开发矩阵的最优值量级与原文不同，不能把原文成绩挂到这批矩阵再做配对检验。
- CDU 原文在 128 张无线图、平均违反不超过 0.06 且平均速率至少 2.98 两条件下的时间为 0.97 ms，WMMSE-ADMM 冷 / 暖为 5.81 / 6.80 ms；正文另报 CDU 最终平均违反 0.06。2.98 是门槛，不是模型的实测速率。论文采用 1,500 m 随机布点和随机受约束用户；公开评测入口及项目开发组采用 2,000 m 规则布局和前 50 位受保护者。两者不互填。
- 作者原生方法核查：[FSNet 附录 B.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/3874e2be479a9d4e94d4514046c1f934-Paper-Conference.pdf#page=23)三类凸问题，[PDL 表 1](https://arxiv.org/pdf/2208.09046#page=6)凸和非凸 QP，[Πnet 表 1](https://arxiv.org/pdf/2508.10480#page=20)小型非凸目标测试。Πnet 的 CV 为论文显示精度；未换算成严格逐例通过率。[此前按作者仓库运行的 QP 等任务](../archive/genfp_external_matrix_20261217/original_tasks.csv)单列。没有一项是作者在当前输运面板上公布的分数。

## 3. 权重与算法复核

**四域冻结回放。** 在 lab 上从原始任务输入、权重和随机初始化规则重新生成全部分配序列并重新物理解算。没有读取旧预测作为当前输出。逐批对比材料、目标、服务缺口、逐步合格和成功、接受位置、完整平衡数、修复梯度数；不以重新抽图或重新排名代替一致性核验。

| 分组 | 轨迹数 | 备注 |
|---|---:|---|
| 线性 | 2,176 | 含无服务的一次预测，只有有保护行进入学习适配表 |
| 微血管 | 3,882 | 含尺度诊断，未将其当成原无线结果 |
| 热网 | 768 | 192 配置 × 2 方法 × 2 种子 |
| 水网 | 768 | 原批和新增批分开，训练权重不变 |

[回放总账](../archive/genfp_external_release_20261217/weights.csv)：20 份权重、472 批、7,594 条轨迹、42,488 个已记录候选点，7 项逐帧数组逐位一致。新增水网在 fork 后遇到 PyTorch 线程池异常，改为独立进程内加载原面板并复核同一签名，未更换样本。**可复现的是这些冻结配置的输出，不是“已经达到论文训练水平”。** 训练记录、暴露和选择器见 [C4-F](GENFP_EXTERNAL_FIDELITY_2026-12-17.md)。

**三项算法检查。**

1. [作者 WMMSE-ADMM](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/core/wmmse_qos_admm.py)未插桩原函数，冷启动，50 次 BCD，30 次 ADMM、40 次二分。64 个批次、512 图最终功率与原跟踪结果逐元素相同，[最大绝对差 0](../archive/genfp_external_release_20261217/wmmse.json)。7/16 点来自已验证的跟踪档；未将中间点冒充另跑的 50 次停止。
2. [Πnet 原仓库 f258b3d](https://github.com/antonioterpin/pinet/tree/f258b3d5e1b2f3732eea2d198627693b5c2ca22b)的 19 个包源文件核验后，用 JAX x64 调用 Project。冻结双种子预测逐位一致；对归一化无线约束，100 和 400 步、两种子、231 张图，共 924 份输出。与已有分裂实现最大坐标差 $6.04\times10^{-13}$ 以内，合格位变化 0；[合格数分别 3/2 和 11/10](../archive/genfp_external_release_20261217/pinet_layer.csv)。精确 QP 的 231/231 不属于作者投影成绩。
3. [Bohn–Magnasco 单源等流吸收任务](https://arxiv.org/pdf/cond-mat/0607819#page=3)，按 U17 的半径 2/4/7、材料指数 0.5/1/2、均匀加八个随机起点。按公式逐次更新，重解势场。81 个配置的前 16 次材料与耗散均通过，完整停止耗散与原档最大差 $2.56\times10^{-15}$ 以内。只复现交替松弛，不宣称非凸全局最优。

## 4. 仍缺什么

CDU 的原生口径已有成绩，直接引用，不因缺作者权重重跑整篇论文。若另要求在项目面板报告 CDU 完整通过数，必须单独获得同题资产或执行一致的完整训练。现存公开快照没有配套的参数与权重组合，论文和作者计时脚本的场景、训练与评估分布也不同。[七步接口](../archive/genfp_cdu_interface_20261217/gate.json)没有性能含义。该列留空，不能以一次小训练或从平均违反反推。LP 同样没有把原文数字用作 200 个新开发例的同批分数。

## 5. 可复核入口

- 运行目录 `$RUN_ROOT/bioai_baseline_replay_20261217_Usbt2z`。原目录只读。四个原工作目录取 U16 / U17 的 launch.json 的 root、U18 的 lab_original 和 lab_pdl_active。分别在其环境用单线程 FP64、PYTHONPATH=. 运行[回放](../experiments/baselines/replay_external_weights.py)，组编号 0/1/2/3，参数 `--workers 10`。水网独立进程恢复用[补跑入口](../experiments/baselines/replay_external_fresh.py)与编号 0 或 3。
- C4-W 实验目录内运行[作者数值法](../experiments/baselines/replay_wmmse_author.py)及[投影](../experiments/baselines/replay_pinet_author.py)。投影入口接作者 pinet 根目录；CPU x64，依赖用 12 月 14 日作者复跑目录的 deps 和 pimat。脚本均在新运行目录，输出不回写旧实验。
- 本地执行 `python -B -m experiments.baselines.release_external` 从已取回的逐批回放证据重建数据表，再运行 `python -B -m unittest tests.test_genfp_external_release`。[生成器](../experiments/baselines/release_external.py)校验归档、来源、权重及批次完整性，[测试](../tests/test_genfp_external_release.py)阻止短训和内控混入。
