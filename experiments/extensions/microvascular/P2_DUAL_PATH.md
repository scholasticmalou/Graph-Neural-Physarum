# P2-X12 | 双通路实现、执行与复核

[结构](../../../docs/method/GENFP_MICRO_DUAL_PATH_2026-12-15.md) · [冻结协议](../../protocols/GENFP_MICRO_DUAL_PATH_2026-12-15.md) · [位置雅可比](../../../docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md#417-哪些协调信号能改变真实落点)

## 数据和实现

实验室 `lab:/mnt/data01/Zhangxuheng/bioai_micro_dual_path_20261215_tip1qq`。本地 `archive/micro_dual_path_20261215` 保留两级门控、合成样本、训练日志、E24 权重与逐图轨迹摘要。全部逐管过程场由实验室 `fields/` 保存，索引和每份指纹在 `release/`。

- [构造面板](p2_x12_data.py)。只用原合成生成器、单独的训练事件缓存、X9 批序和 X11 已恢复的合成面板。不加载含真实留出网的总包。训练图按原坐标逐项重建长度，再按原参考流量百分位在未填充的单图上确定目标。在该环境里，相比直接调用生成器，重建后有 2 个百分位掩码位改变；与原训练缓存的 64 张图几何键、188 个事件和初始流量核对，流量最大差为零。训练目标掩码未从旧混合包单独取出逐位核验。全部实验共用同一重建表，不能将新训练与跨环境历史训练之差全部归于模型。
- [双通路模型](p2_x12_model.py)。共享 26,707 参数骨干；468 参数 E 采纳读出冻结。新增 832 参数，输入为 32 维边记忆、4 维局部目标刺激、两个方向各 4 维投递和 6 维局部提议、流压与排序量；50→16→1，SiLU、末层无偏置且从零开始。相同的读出权重用于所有边。承接原图的路径传导，Near、Path 指新增通路的传播范围，不是取消原骨干的消息传递。Near 也有本管连续刺激和原有全图信息。
- [结构与梯度门控](p2_x12_gate.py)。原 E 零扰动基准与所有新臂在第一训练批逐位核对初始材料、Q、P、功率及采纳量。激活后检查边翻转和置换、填充和零流、额度端点、同侧常数平移、释放与接收的守恒、末拍梯度流向首拍、有限差分和单轨迹梯度和。六节点独立链例上首尾信号在新增 Near 均为 0，Path 为 .5。末步方向导数 CPU .000327211486、有限差分 .000327211502；CPU/CUDA 激活后实际末态材料的最大差为 $1.10\times10^{-14}$。正式训练用 CPU 双精度，每个进程一线程。
- [配对训练](p2_x12_fit.py)。每个样本损失对训练参数作完整反传，先按该样本全部可训练参数的合并范数限幅至 1，再由 8 个样本求平均。解冻时原主干梯度也会影响分支的限幅比例。冻结与开放的比较是训练方案整体效果，不能解释为仅增加可训练参数的纯表达能力增量。每个 epoch 的 `resume.pt` 只为断线接续。全部 E24 封存之前不评测。
- [闭环评估](p2_x12_eval.py)。每条实际轨迹每步只写一份 GRU。原分配只能作为同状态参考，真实执行量始终由该臂决定。原 E 在原合成面板上重新核对 X9 的达标序列、功率、余量和采纳度。每个动作核对两侧额度和材料盒，逐状态验算导通、节点守恒、边界与功率。Path 的 `near` 列是同一权重在当前状态只保留第一跳后的材料差，不是重新训练的 Near 模型。只读清除和短路不再调用平衡求解，不计为另一条实际交付轨迹。

## 顺序与成本定义

在新的独立实验目录放置程序和协议，X7/X9/X10/X11 均指向原归档；不要在已封存目录重复启动。各封存清单含计时和序列化文件的指纹，重新执行不应伪称与旧清单逐字节相同。实际环境为 Python 3.12.2、Torch 2.8.0+cu128。

```bash
export GENFP_X7=/mnt/data01/Zhangxuheng/bioai_micro_trace_20261215_rMRhmk
export GENFP_X9=/mnt/data01/Zhangxuheng/bioai_micro_feedback_20261215_nqkv6j
export GENFP_X10=/mnt/data01/Zhangxuheng/bioai_micro_first_swap_20261215_U0XWvP
export GENFP_X11=/mnt/data01/Zhangxuheng/bioai_micro_path_scale_20261215_LIqpXI
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/home/ices204/anaconda3/bin/python
"$PY" -B p2_x12_data.py
"$PY" -B p2_x12_gate.py
"$PY" -B -u p2_x12_fit.py
"$PY" -B -u p2_x12_eval.py
```

完整训练预算为 10 × 192 × 8 × 16 = 245,760 次前向平衡；主评估为 12 × (159 + 3 × 96) × 16 = 85,824 次。建图与初态核验 676 次，结构门 3,456 次，评估导出接口在两个训练子批上额外核验 128 次。以上单列，不把候选响应、反传及三角传递当免费运算。每个实际动作都有原骨干的两向单通道三角传播；Path 再加两向各 4 个通道共 8 个三角右端项，Near 只做边上聚合，不新增完整压力平衡或目标伴随。训练反传使用每批 8 条损失的向量化 VJP。批耗时合计不同于墙钟延迟。

## 从封存摘要复算

全部 10 份 E24 权重已归档，训练指纹 `b6e54e40898cb5bfc6885812adb4d01ed38f0653df608e4123177f20785ac461`，评估 `3e20bf02e735176cd2018b3f9d681be4ceb13a6eaefc07aaf7f373cffb7f588b`。180 份逐管面板已复读校验。训练前向和测评未调用额外高精度修正，测评最大守恒残差为 2.50e−11 以内。各进程计时合计：训练 4,947.89 秒，评估前向 739.88 秒。[逐面板账本](../../../results/GENFP_MICRO_DUAL_PATH_2026-12-15_LEDGER.csv) · [合成报告](../../../results/GENFP_MICRO_DUAL_PATH_2026-12-15.md)。

[N300 输入复核](p2_x12_channels.py)在完整评测封存后执行，读取已保存的 8 组分支输出及相同状态，用原权重先重建分配，再清空投递或同时清空新增目标通道。24 个面板共 11,520 个决策，未增加压力平衡。保留结果在 `channel/`。[清零汇总](p2_x12_direct.py)中 dist 为有无分支的半一范数差，message 为清除新消息的影响，explicit 为去掉新刺激与消息的影响，residual 为显式通道清零与整支关闭之差。它们不相加。[交互分析](p2_x12_interaction.py)在底图级同步重采四臂的同一组数据。两项均为事后归因。

从工作树根执行；使用未创建的新目标文件夹。统计与验证只需 NumPy，图另需 Matplotlib 和中文字体。

```powershell
$p = 'experiments/extensions/microvascular'
$a = 'archive/micro_dual_path_20261215'
python -B "$p/p2_x12_stats.py" "$a/check_report"
python -B "$p/p2_x12_verify.py" "$a/check_report" "$a/check_validation"
python -B "$p/p2_x12_direct.py" "$a/check_diag"
python -B "$p/p2_x12_interaction.py" "$a/check_report" "$a/check_diag"
& 'D:/Anaconda/envs/paper-figures/python.exe' -B "$p/plot_p2_x12.py" $a
```

[主分析](p2_x12_stats.py)沿用 X9 的闭塞首次恢复、保持、稳定起点、完整双赢、共同安全功率和整图重采样（5,000 次，种子 1214）。同图关联的种子和事件一起抽样，三组等权先平均对数比再还原。`base/f_near/f_path/live/l_near/l_path` 分别指 E、冻结一跳、冻结完整、单独开放骨干、联合一跳、联合完整。[复核](p2_x12_verify.py)从未舍入的物理缺口、功率和全图材料差重新计算实际交付，另列逐种子得失与作用位置。[图源](plot_p2_x12.py)只读取发布表。

指纹：协议 `d2849baf9631a973a9ff99873704509388b61c98331aa0a8b82073bc244d9a04`；输入 `4ef4c8d9ea10f500e0b7bcee50e5cd1cc3e1eadfccb9a832c360be3325ebde5e`；结构门 `245244a76ad79e7e8e504409bae345cbae6d74ec5ff259ab570975ecbcfb9e06`。
