# 微血管 P2-X7 | 模块追踪与同状态动作复核

2026-12-15 · [问题与判读](../../protocols/GENFP_MICRO_TRACE_2026-12-15.md) · [端点复核补记](../../protocols/GENFP_MICRO_TRACE_ENDPOINT_2026-12-15.md) · [主报告](../../../results/GENFP_MICRO_TRACE_2026-12-15.md) · [解算账本](../../../results/GENFP_MICRO_TRACE_2026-12-15_SUMMARY.json) · [交叉复核](../../../results/GENFP_MICRO_TRACE_2026-12-15_CHECK.json)

## 来源与完整性

实验室 lab：/mnt/data01/Zhangxuheng/bioai_micro_trace_20261215_rMRhmk。工作树与实验室的相对输出目录均为 archive/micro_trace_20261215。实验室保存四个模型目录的逐时刻物理场、材料、服务缺口和表征；本地保存 gate.json、done.json、extract 下的压缩包、动作交叉表及审核回执。完整端点归档位置见下方更正。使用实验室 Python 3.12.2、PyTorch 2.8.0+cu128、FP64、RTX 4090；本地统计 Python 3.14、NumPy 2.5.3。

**X8 复核更正，2026-12-15。** 原端点文件名缺规则与种子，同一分布和策略的四份结果先后覆盖。原核查按路径建字典未发现重名。实际 69 项为 56 份主轨迹与扰动、4 份端点、9 份 JSON。逐例记录、原输入和 16 项端点哈希均已留存。X8 在选择封存后只补了缺失的 12 份，额外复算 9,348 次原线性平衡，逐项 SHA-256 与逐例记录一致。原 4 份直接复用。恢复后的 16 份在本机 archive/micro_assess_20261215/endpoint_x7 与实验室 /mnt/data01/Zhangxuheng/bioai_micro_assess_20261215_4fNsXa/endpoint_x7。新入口包含规则、种子、面板、策略，排他写入并检查所有输出。原版三个统计或端点脚本保存在本机 archive/micro_trace_20261215/sealed_code 供验签；[恢复入口](p2_trace_endpoint_restore.py)及[回执](../../../results/GENFP_MICRO_TRACE_2026-12-15_RESTORED.json)。复算九张 X7 汇总 CSV 与原文件逐字节一致。

| 来源或回执 | SHA-256 |
|---|---|
| 事前协议 | 1e5a9e3dbaad298411a246fda061eff7c11f57f8ee1191d43e325fc6f7e7e62c |
| 先追踪后锁定的端点复核 | c614b07e6b0be68ae8087fd12db4efb4e0477a0690b9032f3e00e5629271cfe2 |
| gate.json | 5cd1b87e68950c36aba85aa3b40cd69f62872818d1c1857b5c106b2e84ab250d |
| done.json | e0dbff849942cd7937bb2d07ce27f9e812be553db845f47890395d104e252d9b |
| extract/verified.json | 9417a56d516edbc22aa545296fff3c2e51281fd8d457d9947e19eef226f98aba |
| extract/routes.json | 202e765c89608748b389cd004b2473c986d8dd8c22f3770ebbb08196ad5e6a41 |
| extract/endpoint.json | f5dbc0f5efce14583affc81807d3c9db471a8844abc067f5834610e8312a099a |
| probe/receipts.json | 999e02df2a160efe0d6d0462f7aa188a5876bf2e78c9e363d282a1cb1c8bfa20 |

**冻结与保真。** [采集器](p2_trace_blocks.py)逐个核验 X4 封存的 damage_gated、初始 433 参数头、P 头的状态指纹，前后逐组复核。保留 [X5](P2_PASSIVE.md) 的结构零流证书。GNN 同拍复用时按调用序只记录常态支路。独立重构 GRU 重置、保留门、候选态、写回和输出，核对输入确为第二层边状态加广播。初次检查发现捕获的条件项已含边界系数，检查器误乘第二次，已修正并重跑；执行网络未改。此前缺失的归档依赖补齐后才进入正式回放。

[门控](p2_trace_gate.py)在 CPU、CUDA 两设备各跑两策略与四组，开关记录的所有原字段逐比特一致；重排样本、单图、管序反转复原和两设备对照，服务位全同，采纳差与隐态差按 $|a-b|/(1+|a|)$ 分别小于 $9.2\times10^{-12}$、$1.5\times10^{-10}$。反转存储顺序不是互换管的首尾节点。

[回放](p2_trace_run.py)逐组核对 X5 训练图、闭塞事件和中性轨迹。与 X5 的训练 E0 表征最大绝对偏差低于 $9.0\times10^{-10}$。外部正负扰动在首达前及首达当拍的物理场、材料、两提议和对象特征最大相对尺度差 $5.66\times10^{-11}$ 以内。独立[数组复核](p2_trace_extract.py)检查边界、本构、流量守恒、功率、服务、时序评分、从两提议到执行点的真实搬量以及采纳头重建。最大守恒残差 $7.13\times10^{-9}$ 以内，首达扰动组 $4.28\times10^{-12}$ 以内，采纳头重建误差 $5.34\times10^{-16}$ 以内。正式回执没有触发精度补解。

| 有效回执用途 | 样本与次数 | 完整线性平衡 |
|---|---|---:|
| 结构门控 | 4 组 × 2 策略 × 2 设备 × 33 轨迹 × 16 | 8,448 |
| 冻结主轨迹 | 4 × (188 D + 188 N + 79 D 外部) × 2 策略 × 16 | 58,240 |
| 外部首达的 .49 / .51 | 4 × 79 × 2 × 16，包含无可行动首达的原样对照 | 10,112 |
| 端点与另一决策 | (2,319 + 1,753) 个状态 × 3 次 | 12,216 |
| 合计 | 不含编写期间中止的检查；无伴随解算 | 89,016 |

每条执行轨迹仍是初态加 15 次更新。训练图有限扰动来自 X5 原始账本，不重算。正式回放计时之和 55.7 秒，门控另计 50.8 秒，端点审计脚本 90.2 秒含读取、验证、写盘。并发计时不能当作单图推理延时。端点求解用 CPU，重用冻结执行后真实场，每个替代点一次完整平衡。

## 如何读表

- label 为 h0、h1、sq0、sq1。policy 为 z（中性轨迹）或 p（已训练 P 轨迹）。前缀 p_ 在两种轨迹中都指训练后的头；在 z 轨迹中它只旁读。STATES.direct 是实际采纳，shadow 是训练头采纳。**DECISIONS 里 theta 为训练头读数，executed 为实际采纳**，z 上后者恒为 .50；other 为同一底图、物理场和记忆下另一个头的决策。s、f、actual、other 是失灌目标数，非成功指示量。remain 指仍受损的原目标数，new 指原动作未损害的新目标数。
- [固定读出](p2_trace_probe.py)：SCORES.index 是组内合并训练及测试的行号；用 MAP 按 label、policy、target、pooled 找 split 和 index，再查 STATES（part）、STEPS 或 DECISIONS。H 与 Soft 分开，不把同一个底图多个闭塞当独立底图。外部固定 40 图中 39 图至少贡献一个可行动首达，训练池 64 图不与外部相交。训练中性首达 1,109 条、P 1,097 条，外部各 268 条。训练 D、N 按底图分别做四折检查。Soft 0 的 E0 D 短窗在一折中训练标签全同，按中心化岭回归解析输出常量；无正负对的子集不报告 AUROC 和 AP。
- PROBES 的 risk 指当前策略首达后到 T15 任一次失守，next3 只在首达不晚于 T12 查未来三步，reduce 为当前一拍 .49 余程评分优于 .50 和 .51。read/logit 固定为负的 P logit，read/clock 是负的首达步号，仅供混杂检查。AP 把相同分数并组。SAME_GRAPH、FRAGILE 和 [恒等式](p2_trace_decision.py) 都是原评分上的事后子组，不重拟合；标签打乱是同样本数的底图组内循环错位，单次负对照，不当成置换显著性检验。
- [路径回查](p2_trace_paths.py)：STEPS 只含发生失守的轨迹。trace_lag=1 即失守前一拍。trace_ids 为失守目标的原图管编号，trace_mf 为该目标集当前最差余量，trace_bound_s/f 为其两路预演；DECISIONS 的 m0/ms/mf 则取全体目标最小值。LOGIT_RAW 的 base 是训练 D 参考均值通过融合网络后的 logit；pool、energy、mass 为相对 base 对三类输入枚举 8 个组合得到的 Shapley 加项，三者加 base 恰好等于 value。每个规则、种子和轨迹策略单独固定参考，不使用同批其他图。
- [真实端点](p2_trace_endpoint.py)只在首达后至第一次失守前（含最后决策）计算。无损情况下取到 T14。IMMEDIATE 的 loss 为原策略下步失守，avoidable 只看原失守时另一读出能否避开，matched 只看两读出成败相反时原读出是否失守；s/f 为该端点自身失守。特征取负采纳或负余量。DRIFT 比较有两个不同时点的轨迹，不等于同长度变化。CROSS 的 lost_from_safe 单列在 avoided 行，分母为所有原安全决策。
- [汇总](p2_trace_summary.py)按底图同步重采样各组，先算各组 AUROC 后等权平均。没有可比正负例的抽样不进入相应区间，valid 记录有效次数。[验证](p2_trace_validate.py)在特征空间另解 120 个线性岭回归，与核空间预测最大差 $7.11\times10^{-15}$；用分数分箱另算 5,280 格排序和 AP，其中 88 格单类，余者最大差 $4.45\times10^{-16}$。本地重算 probe 全部六份文件哈希一致。端点文件的初检遗漏与恢复见本页更正。

## 现有数据复算

最轻量方式是从工作树根目录直接对 results 的 CSV 重做条件拆解或出图，不需执行物理解算。后三项需要本地 archive 下的 X3、X5（lab 子目录）、X6 和 X7 紧凑数据。首次输出目录保留；下列复算输出用新目录。摘要和验证固定指向原始 probe 回执，新的 probe 先核对后再用。

~~~powershell
$p = 'experiments/extensions/microvascular'
$a = 'archive/micro_trace_20261215'
python -B "$p/p2_trace_decision.py" results "$a/recheck_join"
& 'D:/Anaconda/envs/paper-figures/python.exe' -B "$p/plot_p2_trace.py" results/GENFP_MICRO_TRACE_2026-12-15
python -B "$p/p2_trace_probe.py" "$a/recheck_probe"
python -B "$p/p2_trace_summary.py" "$a/recheck_tables"
python -B "$p/p2_trace_validate.py" "$a/probe" "$a/release" "$a/recheck_counts"
~~~

## 实验室原始重放

复现时另建空目录。用 [X5](P2_PASSIVE.md) 的 input.tar.gz 与 [X6](P2_CENTER.md) 的 input_x5.tar 复原相同目录结构，加上 p2_passive_gate.py、本轮两份协议及采集脚本。原始归档和本轮探针的摘要锁绑定当前输入；重新计算会因耗时、设备、压缩包等导致 SHA 不同。原始重放先核对键、权重、输入和逐项数值，不覆盖旧回执或绕过校验。下面前三个脚本为采集与重建；最后两项锁定首次生成的 extract/verified.json，从已有完整场复核。

~~~bash
p=experiments/extensions/microvascular
py=/home/ices204/anaconda3/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES=0 "$py" -B -u "$p/p2_trace_gate.py"
CUDA_VISIBLE_DEVICES=0,1 "$py" -B -u "$p/p2_trace_run.py" 2
"$py" -B -u "$p/p2_trace_extract.py"
# 原目录已保留首次生成的 routes.json 和 endpoint.json，以下为原运行顺序
"$py" -B -u "$p/p2_trace_paths.py"
"$py" -B -u "$p/p2_trace_endpoint.py"
~~~

若只需查权重和物理场来源，gate.json 的 lock 记录 X4/X5 与代码指纹，done.json 的 jobs 含四组骨干、E0、P 的状态指纹。extract 下各组回执保存每个分片的原始文件摘要、事件映射、物理误差与解算账。正式主回放并行使用两卡，端点检查与汇总未启动训练。
