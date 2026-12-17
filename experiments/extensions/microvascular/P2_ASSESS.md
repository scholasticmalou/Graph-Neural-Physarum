# 微血管 P2-X8 | 同状态动作评估的复核入口

2026-12-15 · [主协议](../../protocols/GENFP_MICRO_ASSESS_2026-12-15.md) · [配额补查](../../protocols/GENFP_MICRO_ASSESS_ORDER_2026-12-15.md) · [余量拆解](../../protocols/GENFP_MICRO_ASSESS_SPLIT_2026-12-15.md) · [报告](../../../results/GENFP_MICRO_ASSESS_2026-12-15.md) · [独立数值核验](../../../results/GENFP_MICRO_ASSESS_2026-12-15_VERIFY.json)

实验室 lab，原始输入 /mnt/data01/Zhangxuheng/bioai_micro_trace_20261215_rMRhmk；X8 独立目录 /mnt/data01/Zhangxuheng/bioai_micro_assess_20261215_4fNsXa。本地同份数据在 archive/micro_assess_20261215。FP64，实验室 Python 3.12.2、PyTorch 2.8.0+cu128。CPU 单线程评估；CPU/CUDA 均过门控，CUDA 用 RTX 4090。统计在本地 Python 3.14、NumPy 2.5.3 完成。无需载入真实测试网。

## 1. 审核链

| 文件 | SHA-256 |
|---|---|
| 主协议 | 7ebfbf05167012bb3fa9c17f036da97b88c6ff08df6cd6ac6a5b812b82f3457c |
| gate.json | 69a4901a3714a5faa1f7c92cd33df432a3d0e336f3293308982b27fce9ae1044 |
| choices.json | 42a74e42867ce752f7381d95517ac8441a8c163930281ba86af2346a0c97cfaa |
| endpoint_x7/manifest.json | 18589d69b5662a87a5fea58691468db4fa7c81074365571ffd4e6b3960495080 |
| truth.json | 4756d20485b3445ac94c8e401c0dbac0bc13d6b3f4cf4c331de0859fee2f7203 |

1. [比较器](p2_assess_pair_core.py) 输入当前物理状态、公开图属性、当前两提议、原始头 logit、两端近似和 Soft 已有的逐管贡献。没有损伤编号、未来标签或事件时间戳。初始阈值沿用 X2 的 .02，容差沿用 $10^{-6}$。两轮局部响应来自冻结的 Flow.response。未加载或拟合任何新预测器。
2. [门控与封存](p2_assess_pair_run.py) 拦截完整求解，先查定压串并联系统、方向、补位、预算违法、相等候选、次序、单图与混批，再按当前及以前的服务记录提取可行动状态。所有候选在当前时刻重新生成。选择文件 keys 为规则种子、事件分组和历史策略，先封存全部 16 组的比较选择。
3. [真值检查](p2_assess_pair_audit.py) 第一次读取 X7 时因第一组旧端点指纹不匹配立即退出。核查发现 X7 的四个模型在相同面板及策略上使用了同名压缩包，原 sq1（Soft 种子 1）以外的 12 份被覆盖。X7 的逐例 JSON 和每次写出时的 16 个摘要没有丢失。[恢复程序](p2_trace_endpoint_restore.py) 只在新目录生成缺失文件，逐例比较全部字段、预算和文件摘要，复用其余 4 项，并检查重复写入必失败。[恢复清单](../../../results/GENFP_MICRO_TRACE_2026-12-15_RESTORED.json)与[历史更正](P2_TRACE.md#来源与完整性)保留完整来源。恢复前后 X8 选择签名一致。
4. 审计程序重新用原封存选择，对照每一笔实际材料、候选压力、管流、导通、真实损害身份和功率。校验原规则下的 B 不是从当前状态到 A 的线段中点；H 的 B 在线段 $s$ 至 $f$ 上，Soft 按软分配取半量。最大材料偏差 $2.78\times10^{-17}$，最大自由节点质量残差 $1.56\times10^{-12}$ 以内。
5. [建表](p2_assess_pair_tables.py) 以显式关联矩阵复算原局部传播，按 X7 的逐步记录对齐 4,072 个决策和 91,430 个目标。目标数按管、状态计，每个目标有 A、B 两笔余量。主表、机制解释和补记分开生成，见[统计](p2_assess_pair_report.py)与[共同量替换](p2_assess_pair_split.py)。
6. [独立核查](p2_assess_pair_verify.py) 用逐次半松弛而非展开式重建传播，最大偏差 $7.11\times10^{-15}$ 以内；从压力和关联重建真实功率。正交残差恒等式相对误差 $1.25\times10^{-15}$ 以内。核查 1,120 行分组比较以及原始数据到最终输出的签名。另做事后敏感性检查：仅在同一局部公式中使用归档的真实导通，再查选择差别，不重新执行分配。该项不参与原选择。

## 2. 成本和表字段

- X8 比较和真值读取各为 **0 次新增平衡、0 次伴随**。这依赖 X7 已对实际动作、另一动作及端点求过真实平衡，X7 有效回执仍为 89,016。X8 为恢复原文件另外重放 3,116 个旧状态各 3 项，实付 9,348 次原平衡，约 8.2 秒，另计归档维护。若从未产生过候选后果，在线额外验算一个分配就要计一次完整线性平衡。
- [计时](../../../results/GENFP_MICRO_ASSESS_2026-12-15_AUDIT.json)每个分片预热 2 次、测 15 次取中位数，加和除以 4,072。当前和双候选名义本构合计约 36.4 微秒/状态，两候选原两轮局部响应约 8.7 微秒/状态，区间核查约 10.1 微秒/状态。是现有分批下的单线程摊销，非独立单图延迟。含检查及全套规则的分片评估累计约 .844 秒，不含读取、另测与写盘。
- CASES 用 label / policy / split / idx / t 关联到 X7 的 label / policy / split / index / t。p 为训练后头实际轨迹，z 为中性轨迹。两批规则的字母 A 均指训练头，B 均指同规则半量；规则列 1 为选 B。powerA/B 相对当拍耗散，power_absA/B 是 nW。U 是按当前势差的能量上界账比，g 是最大超线，b 是保护余量的最大损失。三档次序以 $10^{-12}$ 打平。同余量下的能耗变化用共同达标固定子集而不是切换后的新集合。
- [匹配表](../../../results/GENFP_MICRO_ASSESS_2026-12-15_MATCHED.csv) 附每个状态的配额选择概率，Random 为同格期望，Rank 在分界平分。RESULTS 用 rule 区分预定规则、事后同配额读数、真实量替换；net 为相对 A 的避免减新增，pctA/B 是共同安全功率比折回百分数。INTERVALS 的 safer_pp 正号表示左侧更保护；power_pct 负号表示左侧更省电。按 40 底图同步重采样，规则与种子、事件与时刻随底图整体保留。计数按状态加权；长轨迹贡献更多状态。
- BOUNDS 每个面板分别列 A、B；成对信息 orders、wrong_orders、power_orders 两行相同，不能重复加总。actual 表示已知真实候选导通的物理界，nominal 是名义变化率。PHYSICS 的 nominal_error、known_error、local_delta 为无量纲余量绝对误差的和或两估计之差的和，均除以 main_n 得均值。
- 逐个目标的原始余量在 archive/micro_assess_20261215/final_tables 下的 TARGETS.csv（文件名前缀同主表），诊断定位在 final_report 的 POSITIONS.csv。OBJECTS 中 diagnostic 读真实单安事件失守侧最弱管，仅作归因；current 与 account_a 各按当前及评估 A 的最弱位置。SPLIT 的 level、contrast 分别只换真实余量均值和半差，both 都换；不是四份权重。对照[统计摘要](../../../results/GENFP_MICRO_ASSESS_2026-12-15_CHECK.json)与[补查摘要](../../../results/GENFP_MICRO_ASSESS_2026-12-15_SPLIT_CHECK.json)。

## 3. 从本地封存包复算

工作树根目录运行，输出到不存在的复核目录；保留 final_tables、final_report、final_split、final_validation。用已发布表即可单独出图，不必连接服务器。

~~~powershell
$p = 'experiments/extensions/microvascular'
$a = 'archive/micro_assess_20261215'
python -B "$p/p2_assess_pair_tables.py" "$a/check_tables"
python -B "$p/p2_assess_pair_report.py" "$a/check_tables" "$a/check_report"
python -B "$p/p2_assess_pair_split.py" "$a/check_tables" "$a/check_report" "$a/check_split"
python -B "$p/p2_assess_pair_verify.py" "$a/check_tables" "$a/check_report" "$a/check_split" "$a/check_verify"
& 'D:/Anaconda/envs/paper-figures/python.exe' -B "$p/plot_p2_assess_pair.py" results/GENFP_MICRO_ASSESS_2026-12-15
~~~

实验室原顺序为 p2_assess_pair_run.py gate、p2_assess_pair_run.py choose、旧文件恢复、p2_assess_pair_audit.py。用环境变量 GENFP_X7 指向前述 X7 根目录，GENFP_X8 指向独立输出目录，OMP、MKL 和 OpenBLAS 都设为单线程。完整文件已就位，不需要再做恢复。

复查原始机的门控与选择时，在新目录放入主协议、core 和 run，按前两步执行。计时字段可变，比较 16 组逐决策数值，不覆盖旧回执。审计入口专门核对首次封存的选择：要重放审计，在另一空目录放入同一批代码、原 gate.json、choices.json、16 份原始 choice.npz 和已验签的 endpoint_x7，不能用新计时的选择回执替换。日常复算直接按上面的本地命令执行。
