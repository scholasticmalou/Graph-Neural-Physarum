# C4-B｜各任务有哪些可用对手？哪些结果能放在同一张表里？

**最新口径：[C4-F](GENFP_EXTERNAL_FIDELITY_2026-12-17.md)。** 旧表中的 FSNet、PDL 均为本项目图适配；无线“Πnet 式”指图预测器 + 精确 QP 控制。预算内最佳、末接受和完整运行见修订矩阵。

**后续更新：[C4-L](GENFP_LP_EXTERNAL_2026-12-17.md) 仅补了 LP 双种子 8 轮开发诊断，并核验 CDU 推理接口。** 正式同协议对照仍缺。[最新矩阵](../archive/genfp_external_matrix_20261217/matrix.csv)。以下保留 C4-B 时点的准入判断。

2026-12-17 · [登记](../experiments/protocols/GENFP_BASELINE_COVERAGE_2026-12-17.md) · [逐题基线账本](../archive/genfp_baseline_coverage_20261217/ledger.csv) · [按方法与种子汇总](../archive/genfp_baseline_coverage_20261217/transport.csv) · [输入和产物指纹](../archive/genfp_baseline_coverage_20261217/coverage.json)

**排期修正。** 无线 C4-W 只是其中一组。先保证每项拟用任务有能复核的同题对手，或有来源明确的原生报告，再改协调机制。四域旧开发表可复用；LP 有原文参照和本批数值解，缺同批学习分数；无线缺 CDU 的同图权重与成绩。以下未训练新策略、未把原文数字当作新数据实测，也未打开独立确认集。

## 1. 证据入口

| 题目 | 可以直接复用的同题结果 | 仍缺或必须另列 |
|---|---|---|
| 线性功耗、无保护换功能 | U15、U17 的一次图预测、MD、BT；BM 格网有原题数值比较 | 无服务乘子和修复没有定义，不把一次预测重复写成三种方法。BM 不等于一般线性任务 |
| 线性有保护 | FSNet、PDL 图适配；MD、BT、弹性 SQP | CDU 只做过尺度核查。按目标权重分组，目标分数不是物理功率 |
| 微血管 D、N、混合与闭塞 | FSNet、PDL 图适配；MD、BT、弹性 SQP | U16 的 CDU 适配存在梯度尺度问题，单列，不代替无线 CDU |
| 热辐射、水网 | 两者都有 FSNet、PDL 图适配与 MD、BT；原合成组有弹性 SQP | 新增水网没有同批 SQP；CDU 只有接口和尺度。热网 144 个开发压力配置并非 144 台实测设备 |
| 无线 | [C4-W](GENFP_C4_WIRELESS_EXTERNAL_2026-12-17.md) 作者 WMMSE-ADMM 冷启动、Πnet 式投影适配、同信息固定规则；D2 是内部消融 | [CDU 原文表 III](https://arxiv.org/pdf/2601.17274v3#page=13)是平均质量门槛耗时，不是本批整网交付率。Πnet 硬投影仅评 231 张有解图 |
| 独立 Packing / Covering LP | 本轮 200 个开发实例的 HiGHS 原对偶最优值、常数解和固定价格控制 | GD-Net 与 GCN 已核对原文；不同矩阵和修复协议，不能与同批 HiGHS 或未来 GenFP 直接排名 |

**复用条件。** 以题面、配置编号和底图、初态/负载、公开信息、动作可行域、指标、容差、账本及选择器为键；新架构若改变其中任一项，先判断能否从付费原轨迹重评分。换了物理问题、数据划分或调用权限而无法重建，才补跑相应对手。教师标签与训练专门化另记。当前是历史开发数据的复用库，不是新架构已通过的证据。

## 2. 输运：按原题重建，不以末态代替最佳交付

核对 [U15](GENFP_U15_SERVICE_STRESS_2026-12-16.md)、[U16](GENFP_U16_EXTERNAL_2026-12-16.md)、[U17](GENFP_U17_EXTERNAL_2026-12-16.md)、[U18](GENFP_U18_MATRIX_2026-12-16.md) 的配置和成绩。1,671 个原合成配置 + 128 个新增水网配置，共 **1,799 个配置、14,719 条方法记录**。其中 FSNet 与修正版 PDL 各 2,702 条（1,351 配置 × 2 种子），另有一次预测 896 条。按底图和配置核对、确定性记录去重后，66 个总预算格的配置数、读数、成功、合格、起点不合格及恢复数与 U18 一致。

| 判据 | 历史 shared v1 | FSNet 或一次预测 | PDL | MD | 弹性 SQP |
|---|---:|---:|---:|---:|---:|
| 线性功耗改善 | 256/256 | 一次 246/256 | 不适用 | 128/128 | 不适用 |
| 线性换功能，无保护，目标改善 | 640/640 | 一次 640/640 | 不适用 | 320/320 | 不适用 |
| 线性有保护，合格且改善 | 640/640 | 632/640 | 627/640 | 320/320 | 320/320 |
| 微血管 D/N 同图两侧均合格且降耗 | 224/224 | 1/224 | 2/224 | 112/112 | 112/112 |
| 微血管混合 M，合格且降耗 | 396/400 | 142/400 | 168/400 | 200/200 | 200/200 |
| 微血管闭塞恢复 | 414/446 | 361/446 | 78/446 | 194/223 | 27/223 |
| 热辐射起点超温恢复 | 156/258 | **210/258** | 135/258 | 80/129 | **111/129** |
| 新增水网起点欠压恢复 | 86/126 | **114/126** | 100/126 | **63/63** | 无同批结果 |

学得权重按两个种子分别计，确定性方法只记一次。共同上限含起点一般为 16 次完整平衡，异水头和热网为 31 次（含 GenFP 的 15 次参考平衡）。一次预测只花 2 次。MD、BT 和 SQP 可用的梯度、额外回代列和时间与神经方法不同。新增水网恢复合计分开按等头、异头各自上限计算。完整等头/异头和 BT 在[总表](../archive/genfp_baseline_coverage_20261217/transport.csv)中。

### 为什么不能只看成功数

- [D/N 逐图交叉](../archive/genfp_baseline_coverage_20261217/dn.csv)：按同底图同种子取交，不是两组成功数的最小值。FSNet 在定流 N 上 224 个候选均合格，仅 7 个降耗。混合 M 上 FSNet 和 PDL 同样都是 400/400 合格，差异在于降耗。历史模型在混合 M 对 FSNet 低 29.10%，对 MD 却高 2.66%。
- [共同合格成本](../archive/genfp_baseline_coverage_20261217/common_cost.csv)：先在配置、种子配对，再按底图等权。负号表示 shared v1 较低。正功率用几何比差，换功能为归一化分数差，热网为温升差。热网 shared v1 与 FSNet 共同合格 275 对，低 4.88 K，却少恢复 54 次。新增异头水网相对 FSNet 低 30.70%，相对 MD 高 8.49%，交集各自单列。
- [预算外及尺度对照](../archive/genfp_baseline_coverage_20261217/separate.csv)：微血管 FSNet 在 16 次时恢复 361/446，原生停止时 420/446，最多 543 次平衡，不能混为同一预算。微血管 CDU 适配 8 次恢复 16/446，仅作失衡记录，不用作强胜负证据。
- [原生 BM 题](GENFP_U17_EXTERNAL_2026-12-16.md)：3 个格网 × 3 个指数 × 8 个随机起点，确定性 BM 分别与两种子配对，shared v1 为 0 胜 144 负。原题与自建线性题结论不同，保留这一反例。

### 真实来源的覆盖边界

[开发压力清单](../archive/genfp_baseline_coverage_20261217/development.csv)单列既有冻结评测，不重开源数据。线性 394 个配置（其中纯功耗 30 个底图簇）、五座水网、1 个 972 节点解剖样本、24 张合成热网配同一设备的实测边界共 144 个配置，有 MD/BT 及旧策略成绩；这些账本不含与本次合成表一致的 FSNet/PDL 逐题结果。历史多需求、故障和旧架构成绩不能补这些格。KL 936、FaDu 等独立来源继续冻结。

## 3. LP：作者原题报告与本次开发题不能混填

[GD-Net 论文表 1–2](https://papers.neurips.cc/paper_files/paper/2024/file/442553041ab2d860c013b870d5e8f167-Paper-Conference.pdf#page=9)报告修复后的平均相对目标差，越小越好。原表每行 100 例，未报告本项目同分母的“合格且距最优 1% 以内”比例。[按原表录入的相对与绝对差](../archive/genfp_baseline_coverage_20261217/published_lp.csv)：

| 原题 | S | M | L | L 训练 → Gen |
|---|---:|---:|---:|---:|
| Packing，GD-Net / GCN | 16.53 / 19.50% | 10.68 / 10.69% | 7.35 / 7.37% | 7.06% / 未报 |
| SC，GD-Net / GCN | 26.68 / 21.91% | 13.09 / 10.91% | 8.42 / 8.90% | 10.68% / 未报 |

**数值准入实测。** 固定[作者提交](https://github.com/NetSysOpt/GD-Net/tree/841138a6fb92e071fbff9ec1e69e373de8baa960)，仅调用核过指纹的 [gen_gen_lp](https://github.com/NetSysOpt/GD-Net/blob/841138a6fb92e071fbff9ec1e69e373de8baa960/helper.py#L312)。取论文 S 形状和密度，当前仓库的连续系数分布，两个任务各 100 个独立矩阵。200 个 HiGHS 原对偶求解全部通过，最大相对目标差小于 $5.4\times10^{-13}$，最大违反量小于 $1.8\times10^{-12}$。这些配置只供开发，不是作者的原测试集。原生报告没有直接并入开发分数。

| 本批数值控制 | 常数解平均差 | 固定价格控制 16 次方向评价后平均差 | 合格且距最优 ≤10% |
|---|---:|---:|---:|
| 装填 | 25.41% | 12.06% | 10/100 |
| 覆盖 | 48.64% | 16.65% | 0/100 |

这是独立的非学习参照，并非 GD-Net。对单纯形方向 $z$，装填按 $\max(Az)$、覆盖按 $\min(Az)$ 归一。由均匀方向起步，以 $\operatorname{softmax}(\pm Az/0.02)$ 给拥挤或不足行定价，按 $1/\sqrt t$ 更新方向的对数分数。16 次 $Az$、15 次转置作用，原始坐标独立复核。不得与输运 16 次平衡或无线 16 份速率视作相同费用。

**修复函数实测。** 隔离运行作者的 [Packing](https://github.com/NetSysOpt/GD-Net/blob/841138a6fb92e071fbff9ec1e69e373de8baa960/test_model3.py#L248) 和 [Covering](https://github.com/NetSysOpt/GD-Net/blob/841138a6fb92e071fbff9ec1e69e373de8baa960/test_covering.py#L127) 例程。只让末行违反时，修复后残差分别为 0.60、0.50，把该行排到第一行后都变为 0。覆盖的全零输入触发除零；$A=0.5I$ 时合法的覆盖解 $(2,2)$ 会被上界 1 截断。以上仅说明这些指定输入的函数行为，不推断原论文的失败率。后续保留作者原输出，再独立复核全部约束；改变修复规则必须另列。

**为什么原表不能代替同图结果？** 设每例正最优值 $f_i^\star$、相对差 $r_i$、绝对差 $a_i$，若原表对同一批按定义平均，则 $\bar a/\bar r=\sum_i r_i f_i^\star/\sum_i r_i$ 是最优值的加权均值。原表 GD-Net 小装填的 0.184 / 0.1653 约 1.11，覆盖的 0.297 / 0.2668 也约 1.11。本批最优值区间分别为 [3.057, 3.633] 与 [2.961, 3.633]，量级明显不同。这个核查不能推断作者当时的具体生成方式，但足以反对将两份分数标成同一批。原仓库当前版本的已跟踪文件没有可直接加载的匹配模型。

[原对偶与候选数组](../archive/genfp_baseline_coverage_20261217/lp_solutions.npz) · [逐例](../archive/genfp_baseline_coverage_20261217/lp_cases.csv) · [数值复核](../archive/genfp_baseline_coverage_20261217/lp_gate.json) · [分预算](../archive/genfp_baseline_coverage_20261217/lp_summary.csv)

## 4. 接续与复核

优先补的是**能够改变主表结论的缺口**：LP 的同矩阵学习对照，以及无线 CDU 配套资产或实际可承受的复现方案。原生引文足以确定相关工作与任务角色，不足以宣布新模型胜出。输运继续用已核验的同题方法，不把四域 CDU、FAB、FlowOptimizer 或新开发压力列自动排成训练队列。

实验室工作目录 `/mnt/data01/Zhangxuheng/bioai_basis_20261217_KF8z1m`。取固定提交的三个原文件到 `_tmp/gd_net_841138/`（helper.py、test_model3.py、test_covering.py，沿用已登记的文件字节）。CPU 单线程运行第一条；取回归档后，本地保留原表 CSV，运行第二、三条即可复核。

~~~text
python -B -m experiments.baselines.lp_admission
python -B -m experiments.baselines.consolidate_coverage
python -B -m unittest discover -s tests -p "test_genfp_c*.py"
~~~

[LP 入口](../experiments/baselines/lp_admission.py) · [逐例合并与复核](../experiments/baselines/consolidate_coverage.py) · [回归检查](../tests/test_genfp_c4_coverage.py)
