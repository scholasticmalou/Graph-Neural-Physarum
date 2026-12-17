# C4-L｜装填与覆盖：论文报告与 8 轮开发诊断

2026-12-17 · [预设协议](../experiments/protocols/GENFP_LP_EXTERNAL_2026-12-17.md) · [全任务矩阵](../archive/genfp_external_matrix_20261217/matrix.csv) · [分母、来源与联合检查](../archive/genfp_external_matrix_20261217/index.json) · [前轮原题与数值准入](GENFP_BASELINE_COVERAGE_2026-12-17.md)

**更正：撤回“固定价格法强于 GD-Net 和 GCN”的方法排名。** 本批只验证了 8 轮开发权重和修复行为。原论文数据、预算和评分协议没有复现，正式同协议对照仍缺。当前没有 GenFP 的同题 LP 分数。

**原文参照。** [GD-Net，NeurIPS 2024，§5 及表 1](https://papers.neurips.cc/paper_files/paper/2024/file/442553041ab2d860c013b870d5e8f167-Paper-Conference.pdf#page=9)报告每模型训练 10,000 轮，以最低验证损失选点。下表为修复后平均相对最优差，每格 100 例。GCN 列是 GD-Net 作者对 [Qian 等人的模型](https://proceedings.mlr.press/v238/qian24a.html)所做的对照，不是 Qian 原论文在这些实例上的结果。

| 原文任务 | 模型 | S | M | L |
|---|---|---:|---:|---:|
| 装填 | GD-Net | 16.53% | 10.68% | 7.35% |
| 装填 | GCN | 19.50% | 10.69% | 7.37% |
| 覆盖 | GD-Net | 26.68% | 13.09% | 8.42% |
| 覆盖 | GCN | 21.91% | 10.91% | 8.90% |

**为什么不合表排名？** 原文 S 装填是 GD-Net 优于 GCN，本批短训次序相反。按[原对偶量级核查](GENFP_BASELINE_COVERAGE_2026-12-17.md)，原文两个 S 组由均值反推的加权最优值约 1.11，本批最优值均在 2.96 以上。训练轮数、数据、接线及修复均有差异，无法把差距归因于其中一项。正式比较先核对作者数据、生成参数、权重和评估入口，优先在原任务上评 GenFP；无法同协议比较时分列，补训另行决定。

## 1. 基线矩阵怎么读

**后续修订：[C4-F](GENFP_EXTERNAL_FIDELITY_2026-12-17.md)。** [当前总表](../archive/genfp_external_matrix_20261217/matrix.csv)已扩展至 142 行，补入完整修复、无线分裂与其他预算，原 103 行实测和其余行数是 C4-L 历史快照。下表只描述当时的覆盖范围。

| 域 | 实测行 | 本轮可用的比较 | 另列 |
|---|---:|---|---|
| 线性 | 14 | 一次图预测；有保护题 FSNet、PDL；MD、BT 等数值控制 | 无保护题无需服务修复 |
| 微血管 | 24 | FSNet、PDL、MD、BT、弹性 SQP | [D/N 同图联合](../archive/genfp_baseline_coverage_20261217/dn.csv)由底图配对，不能乘两侧通过率 |
| 热辐射 / 水网 | 6 / 22 | 原合成组同上，另有新增水网 | 新增水网缺同批 SQP；[开发压力](../archive/genfp_baseline_coverage_20261217/development.csv)另列 |
| 无线 | 15 | 作者 WMMSE-ADMM、Πnet 式投影适配，D2/D3 内部对照；以 231 张有解图作交付分母 | [512 图原始读数、修复及额外截点](GENFP_C4_WIRELESS_EXTERNAL_2026-12-17.md)，CDU 缺正式权重 |
| 装填 / 覆盖 LP | 22 | 各有 GD-Net、修复接线的 GCN、统一缩放、固定价格和 HiGHS | [作者表 1](../archive/genfp_baseline_coverage_20261217/published_lp.csv)只作原文参照 |

输运沿用 [C4-B 历史题面与权限](GENFP_BASELINE_COVERAGE_2026-12-17.md)，[共同合格成本](../archive/genfp_baseline_coverage_20261217/common_cost.csv)及[逐配置账本](../archive/genfp_baseline_coverage_20261217/ledger.csv)可追溯。上表不代表新模型已参加上述每一项比较。

## 2. 仅开发诊断：8 轮权重的方向与修复

每题 100 个开发矩阵 × 2 个种子，每种方法每题共 200 条读数。统一修复后，800 条短训读数均可行，且无一优于固定价格 16 次。该结果只描述这八份权重。

装填最大化总量且 $Ax\le1$，覆盖最小化总量且 $Ax\ge1$，均要求 $x\ge0$。沿用原矩阵和 HiGHS 原对偶证书，在 FP64 下逐行复算，绝对最大违反量不高于 $10^{-7}$ 才计合格。相对差为 $|1-\sum x/f^\star|$。表中“合格 / 差”是合格条数和**仅合格组**平均差。原始不可行仍占固定分母，空集留空。

| 题目 | 模型 | 原始合格 / 差 | 作者修复合格 / 差 | 统一修复合格 / 差 | 统一后两种子差 |
|---|---|---:|---:|---:|---:|
| 装填 | GD-Net | 0 / 空 | 196 / 23.81% | 200 / 25.41% | 25.41%、25.41% |
| 装填 | GCN | 0 / 空 | 194 / 20.52% | 200 / 22.42% | 23.40%、21.44% |
| 覆盖 | GD-Net | 17 / 52.93% | 197 / 37.40% | 200 / 45.98% | 48.26%、43.70% |
| 覆盖 | GCN | 3 / 34.53% | 198 / 27.28% | 200 / 32.32% | 33.84%、30.80% |

共同缩放令 $d=[z]_+$，除以装填的 $\max_i(Ad)_i$ 或覆盖的 $\min_i(Ad)_i$，分母非正判无候选。任意正倍数的同方向输出都落到同一个解，因此只奖励选对变量的相对比例。作者修复是不同的逐行局部重排，可能比统一缩放更好。原函数的 15 条失败中，**15 条均只违反最后一行**，最大违反量 0.1310。按同题合格组算，作者修复后仅 1/785 条好于固定价格 16 次。

| 每任务 100 图，数值参照 | 均匀 | 价格 4 次 | 价格 8 次 | 价格 16 次 | 16 次时合格且差 ≤10% |
|---|---:|---:|---:|---:|---:|
| 装填 | 25.41% | 16.19% | 13.96% | 12.06% | 10/100 |
| 覆盖 | 48.64% | 24.90% | 20.30% | 16.65% | 0/100 |

学习方法的三种输出在两题的 1%、5%、10% 档均为 0；只看 10% 档，覆盖题完全没有分辨力。保留原档位，同时读连续差和逐图胜负。共同缩放后 GCN 优于 GD-Net 的次数为装填 71/100、81/100，覆盖 85/100、90/100。分种子结果显示这是方向差异，不是单一种子带来的名次。

[逐例 2,400 行](../archive/genfp_lp_external_20261217/lp_readouts.csv) · [分种子与阈值](../archive/genfp_lp_external_20261217/lp_summary.csv) · [配对](../archive/genfp_lp_external_20261217/lp_paired.csv) · [输出向量](../archive/genfp_lp_external_20261217/predictions.npz) · [价格法截点](../archive/genfp_baseline_coverage_20261217/lp_summary.csv)

## 3. 机制复核：模型学到了变量分工吗？

这是评分后的冻结诊断。每个实例把原始输出随机置换 32 次，再做同一缩放，不动矩阵。方法和种子共用置换。若一个模型只学到图级尺度，置换不会伤害分数。下表是打乱后平均差减原平均差，单位百分点，正数表示正确对应关系有用。

| 方法 | 装填 0 / 1 | 覆盖 0 / 1 |
|---|---:|---:|
| GD-Net | −0.000003 / 0.000000 | +0.39 / +9.67 |
| GCN | +6.70 / +7.02 | +30.21 / +29.62 |

GD-Net 装填短训的种子 1 在全部 100 个矩阵内逐变量完全同值；种子 0 的平均极差仅 $9.61\times10^{-8}$。把四份权重反填回作者的逐通道模型，400 次逐图 FP64 重放对归档 FP32 批输出最大绝对差 $5.21\times10^{-7}$。这验证了固定权重的推理一致性，不验证训练是否充分。GCN 短训已利用变量对应信息。保留置换和统一缩放作为方向质量诊断。

[置换与原模型复核](../archive/genfp_lp_external_20261217/lp_controls.csv) · [复核指纹](../archive/genfp_lp_external_20261217/controls.json)

## 4. 复现、预算与差异

- [固定源文件](../experiments/protocols/GENFP_LP_EXTERNAL_2026-12-17.json)来自 [GD-Net 仓库](https://github.com/NetSysOpt/GD-Net/tree/841138a6fb92e071fbff9ec1e69e373de8baa960)。按 S 形状各抽 5,000 训练和 100 验证，使用旧开发批各 100。三组共 10,400 个不同矩阵指纹。标签为 10,200 次额外 HiGHS 最优向量监督，生成时间未独立计时。训练每份 8 轮、1,256 更新，按验证 MSE 选点。两种子每轮矩阵顺序在方法间相同。原日志从第 1 轮开始，打开开发评分前按同种子重建 E0，8/8 比选中点差。[初态核查](../archive/genfp_lp_external_20261217/initial.json)。
- [结构核查](../archive/genfp_lp_external_20261217/gate.json)：GD-Net 批处理对原版 FP64 输出及输入梯度最大差分别 $8.89\times10^{-16}$ 和 $6.51\times10^{-19}$。GCN 原训练入口使用空关系名，模型注册 `to`；受控改变矩阵时空关系的输出变化为 0。修正关系并为追加的单位目标行补一个节点后，装填和覆盖的输出最大变化为 0.01887、0.01799。保留原入口实际启用的共享权重和残差。两种模型均过行列置换、批内隔离与两次更新检查。这是指定公开版本的开发适配，不是原论文训练预算复现。
- [成本](../archive/genfp_lp_external_20261217/lp_timing.csv)：GD-Net 装填 / 覆盖 1,676 / 1,656 参数，GCN 34,306。四份 GCN 都选到 E8，继续训练能否改变排序尚未知。实验室 CPU，GD 每作业单线程、GCN 每作业四线程；八份各 191–295 秒。统一单线程批量推理计入输入打包，折算 GD 每例 1.39–1.88 ms，GCN 18.05–20.45 ms。另计作者修复 1.84–2.02 ms，统一修复 0.018–0.020 ms，不含结果汇总。GD 每层各一次正反矩阵作用，GCN 四层双向图聚合，统一缩放加一次 $Ad$。价格法 $k$ 个方向需要 $k$ 次正向、$k-1$ 次转置作用，保留已查最优。层数、通道数、方向数不能等同为墙钟。
- 实验室目录 `/mnt/data01/Zhangxuheng/bioai_lp_ext_20261217_BbGcLy`。训练矩阵与断点保留在远端 `panels/`，本地保留[输入清单](../archive/genfp_lp_external_20261217/inputs.json)、八份权重及训练历史、[输出清单](../archive/genfp_lp_external_20261217/evaluation.json)。在独立目录按配置准备原仓库所列文件及 C4-B 的 `lp_solutions.npz`。使用 Python 3.12、PyTorch 2.8、SciPy 1.18、NumPy 2.5，PyG 使用可用后端。只复核存档时执行最后三条即可，无需训练；加 `--source` 另需原仓库固定文件以重放 GD 和作者修复。

~~~text
python -B -m experiments.baselines.lp_panels
python -B -m experiments.baselines.lp_train gate
python -B -m experiments.baselines.lp_train fit --method gd
python -B -m experiments.baselines.lp_cpu
python -B -m experiments.baselines.lp_scores
python -B -m experiments.baselines.verify_lp_external
python -B -m experiments.baselines.external_matrix
python -B -m unittest discover -s tests -p "test_genfp_lp_external.py"
~~~

## 5. 无线 CDU 的独立接口检查

[加载与七步回放](../experiments/coordination/wireless_cdu_replay.py)按[作者计时入口](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/compute_study.py#L36)读取参数和两份模型，保留原随机对偶初值并记录种子，独立复核每一步的所有用户速率。无权重调用仅允许训练信道。用临时初始化权重测试 4 图 × 7 点 × 100 用户，最大绝对差 $5.96\times10^{-7}$，重载逐比特一致。只保存[接口检查](../archive/genfp_cdu_interface_20261217/gate.json)，不写模型成绩。实验室 `/mnt/data01/Zhangxuheng/bioai_c4w_20261217_5qfZ5P` 下可运行 `python -B -m experiments.coordination.wireless_cdu_replay`；成套文件到位后可指定 `--bundle <dir> --split valid` 做兼容性检查。

CDU 所需 `args.json`、`primal_model.pt`、`dual_model.pt` 尚缺。[早期 CPU 成本记录](GENFP_C4_WIRELESS_EXTERNAL_2026-12-17.md)和本轮 GPU 占用支持先补发布权重或做空闲 GPU 小批成本检查。微血管适配、随机权重、原文质量门槛耗时均不能填这一格。
