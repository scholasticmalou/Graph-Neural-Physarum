# 微血管 | X24 到 X26 复算入口

复用 [X22](P2_JOINT_READOUT.md) 的归档依赖、底图、微血管物理与材料参数。运行前从该文取得 GENFP_X7 至 GENFP_X21 等路径，另设置如下变量。目录均为实际实验室归档。复跑先另建输出目录，按相同相对布局放置各阶段源码和对应协议。历史包依赖字节级锁；重算时先核对源和数据，计时、权重容器和运行记录带来不同散列时另建清单，勿以新包覆盖旧包。

```bash
export GENFP_X22=/mnt/data01/Zhangxuheng/bioai_micro_joint_20261216_LmgWpM
export GENFP_X24=/mnt/data01/Zhangxuheng/bioai_micro_feedback_transfer_20261216_1gQw8z
export GENFP_X25=/mnt/data01/Zhangxuheng/bioai_micro_feedback_adapt_20261216_2bTqR3
export GENFP_X26=/mnt/data01/Zhangxuheng/bioai_micro_feedback_reduction_20261216_useDCi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/home/ices204/anaconda3/bin/python
```

## X24 两侧替换

[协议](../../protocols/GENFP_MICRO_FEEDBACK_TRANSFER_2026-12-16.md) · [结果](../../../results/GENFP_MICRO_FEEDBACK_TRANSFER_2026-12-16.md) · [实际命令和分片](../../../archive/micro_feedback_transfer_20261216/launch.json)。本地 archive/micro_feedback_transfer_20261216 保存执行源码、CPU/CUDA 门、48 份紧凑结果、独立检查与逐图统计；5.5 GB 逐管轨迹留在服务器 fields/。首次冻结运行的门签名为 a12e4dca250cc21be313d574186a8d0b49d0e84b23532e369e19f0a437f8e5da，release/complete.json 为 e5c3f751c0728def151fb202be5aed94f8ebebf6820bc17995afec5155a6f372。

1. 在空目录平铺 [原模型注入点](p2_feedback_transfer.py)、[数值与梯度核验](p2_feedback_gate.py)、[评测器](p2_feedback_eval.py)和协议。门控在训练图上逐设备复现父代；检查真实导通变化的差分、守恒、转置、通道掩码、边排序和方向、错误写回、梯度、零位移及实际调用账。CPU 与 CUDA 使用同一完整预演公式。真实损伤外生锁定；预演不能看真实下一拍平衡。已执行点在第 15 步也仅按预测公式记录用于检查，不再写回策略。
2. 实验室先运行 `$PY -B -u p2_feedback_gate.py`，再运行 `$PY -B -u p2_feedback_eval.py --workers 12`。正式评估 CPU FP64，每进程一个线程，四组面板的图、闭塞顺序和初始输入按 X22 锁定。元数据震荡或缺项会阻止后续训练；每份完整结果有收据，允许在没有 complete.json 的情况下续跑。
3. 只在完整归档后运行 [定压起点互换](p2_feedback_onset.py)和[逐侧分差核算](p2_feedback_strength.py)，同样在 X24 目录。定压切点 896 次真值仅作归因，强度审计读原始字段，零新增平衡解。两者都不产生新策略。血管的全局方向响应不是一次免费神经前向，需分开列出实际分解、前向、转置与下一次平衡。
4. 活跃工作树下运行 `python -B experiments/extensions/microvascular/p2_feedback_stats.py` 与 `python -B experiments/extensions/microvascular/p2_feedback_review.py`。[原统计复用](p2_x20_stats.py)与[独立复核](p2_feedback_review.py)均从归档重建。保留原 n 和 N 字段；在大小写不敏感的读取器中应使用明确映射或 Python csv。下游用首个分叉而非全程不同状态作对照。

## X25 继承与适应

[训练协议](../../protocols/GENFP_MICRO_FEEDBACK_ADAPT_2026-12-16.md) · [完整结果](../../../results/GENFP_MICRO_FEEDBACK_ADAPT_2026-12-16.md)。在独立目录中平铺协议、[参数与梯度](p2_adapt.py)、[门控](p2_adapt_gate.py)、[续训](p2_adapt_fit.py)、[只读复现](p2_adapt_replay.py)、[精化](p2_balance_precision.py)及[断点续训](p2_adapt_recover.py)。启动顺序是 p2_adapt_gate.py → p2_adapt_fit.py。依赖 X24 已封存的全局响应实现。输入来自原训练 64 张图和原闭塞缓存；评估不改变参数。门控 SHA-256 9919005f0942c9e1997ba91f4ac044a6d734fc0a03033dfbe536ac9178693373，训练封存 99c83af291b59ed1de4ad70c269bc5645da30d4d8e3ab02544bffe51b686e75b。

**数值问题与恢复。** 原样本强定流下，少数自由点残差在旧版 8 次对角精化后仍略大于 1e−8。四个任务分别 global_heads 0、global_live 0、old_live 0、old_live 1 在更新编号（自 0）14、101、101、109 停止。只读复现用 p2_adapt_replay.py 加臂名和种子，再以 p2_adapt_recover.py 同样两个参数从前一整轮的权重、优化器和历史续跑。只有原守恒精化确实失败时，才解同一当前算子的残差方程 $L\,\delta p=j-BQ$，用 $d+B^\top\delta p$ 保留小压差。不是候选试探。以 60 位独立逐边组装检查压力及流量，保留 1e−8 守恒门、分类不变、材料预算与计算图。6 个修正各多一次分解与一列回代。重跑 p2_adapt_fit.py 收齐全部 8 份 done，封存后统一评估，不重复完成的训练。

**成本。** 每份 192 次更新、24,576 次真实平衡；8 份共 196,608 次。每份全局训练另有 23,040 次响应分解、69,120 列正向及 23,040 列物理转置。门控 6,144 次平衡；四个失败片段合计 3,176 次，只读复现另 3,176 次，不算学习更新。训练后四臂共 57,216 次正式验证平衡。自动微分的反向计算包含在实测训练时间内，不折算成前向成功。记录见 [完整会话与失败现场](../../../archive/micro_feedback_adapt_20261216/execution_history.json)和[逐次精化](../../../results/GENFP_MICRO_FEEDBACK_ADAPT_2026-12-16_PRECISION.csv)。

在本地运行 [p2_adapt_stats.py](p2_adapt_stats.py)。逐一核验父代、192 批数据和学习率、开放和冻结组、X24→X25 同起点以及原始评测轨迹。精化脚本独立签名；复核时同时检查 fit 下 refinement.json 与 history.json，不能只复制 E24 权重。

## X26 逐项删减

[干预协议](../../protocols/GENFP_MICRO_FEEDBACK_REDUCTION_2026-12-16.md) · [结果](../../../results/GENFP_MICRO_FEEDBACK_REDUCTION_2026-12-16.md) · [实际命令与日志](../../../archive/micro_feedback_reduction_20261216/launch.json)。在独立空目录平铺协议、[消融入口](p2_reduce.py)、[反例与一致性](p2_reduce_gate.py)，绑定 X25 E24 封存和 X24 原始代码签名。先运行 p2_reduce_gate.py，再运行 p2_reduce.py。门签名 fbe9188391743ef07b870116b34576097c6cd65022e6d2cb4fee5ccb1fa47390，release/complete.json 2511e03020fda45ac2f4a043a40c618d5ad7b3792628065863bc245853bef186。既有母体不重跑。恒定配额和执行比例只修改内存副本；逐管干预仅在指定作用点替换。no_credit 同时取消分数中物理项和输入中的单一归因槽，但本次仍实跑转置。裁决用完整执行，不把可能节省的时间当成已实现。

本地 [p2_reduce_stats.py](p2_reduce_stats.py) 接续 X24 和 X25 的密封轨迹后重建原线。随后 [p2_reduce_review.py](p2_reduce_review.py) 以每拍原始欠灌量、单图初末功率独立核对 8,940 条记录；对同一套逐管归因和神经修正构成 2×2 后，按相同底图重算二阶差值。功率的四格交互只用四种干预都达标的公共样本；两两比较与四格的共同样本数量不同。一次性零参照导致某次重抽样中无共同样本时以缺失记账，支持数另列。X26 无额外精化调用。

## 汇总口径

- X24、X25、X26 各自的 release/ 是紧凑的逐轨迹数组，完整逐拍逐管字段保留在对应远端 fields/ 目录。末态权重、输入和分片收据保存在本地 archive/，不把模型或压缩数据混入 Git 提交。每一轮的 report/ 同时含复用的旧参照；成本表 COST 若统计本轮计算量，按本轮 release/complete.json 中的 arms 名单筛选，不能重复加前轮。
- X25 的[同管与换位](p2_adapt_routing.py)读取远端封权的实际分配，重算流量绝对值的乘积分解，不进行候选求解。分析用 routing_full，保留早期 routing 仅供核对。执行 [p2_adapt_review.py](p2_adapt_review.py) 时，在本地读取 routing_full 的签名、原始表及三阶段紧凑数组中 X24 和 X25 的结果。
- 汇总入口依次为 p2_feedback_stats、p2_feedback_review、p2_adapt_stats、p2_adapt_review、p2_reduce_stats、p2_reduce_review。各自在脚本所属阶段 report/ 下产生同名表，results/ 保留文中所用表。绘图用对应的 p2_feedback_plot、p2_adapt_plot 和 p2_reduce_plot，使用 Microsoft YaHei。

## 补充：固定 global_heads 的首步检查

[结论表](../../../results/GENFP_MICRO_FEEDBACK_ADAPT_2026-12-16_FIRST.csv)。正式 X26 后在 X25 归档目录运行 [p2_adapt_geometry.py](p2_adapt_geometry.py) 读原始几何、[p2_adapt_first_check.py](p2_adapt_first_check.py) 重算原执行比例、[p2_adapt_matched.py](p2_adapt_matched.py) 比较共同 TV。全部使用同一输出目录下的 release/complete.json 绑定，不读下一步标签决定动作。取回 geometry/、first_check/ 和 matched/ 及脚本，运行 [p2_adapt_first_review.py](p2_adapt_first_review.py) 核对 896 个方向的上下界、1,792 条原比例 D/N 读数及 896 条等 TV 定压动作；启动和退出记录单列 [影子动作日志](../../../archive/micro_feedback_adapt_20261216/posthoc.json)。

## X27 冻结退让和混合边界

[预注册](../../protocols/GENFP_MICRO_RETREAT_2026-12-16.md) · [结论和分母](../../../results/GENFP_MICRO_RETREAT_2026-12-16.md) · [实际命令、环境和返回码](../../../archive/micro_retreat_20261216/launch.json)。本轮在实验室独立目录 /mnt/data01/Zhangxuheng/bioai_micro_retreat_20261216_XSGONq 运行。沿用上文 X24 环境，GENFP_X25 指向 /mnt/data01/Zhangxuheng/bioai_micro_feedback_adapt_20261216_2bTqR3。旧训练入口不执行。所有候选冻结使用同一对 E24 原权重；训练图只用于门控。

1. 在新目录平铺 [冻结落点干预](p2_retreat.py)、[检查](p2_retreat_gate.py)及协议同名文件。先运行检查，再运行冻结干预。首轮检查在 CPU/CUDA 结果比较处因检查函数参数个数报错，改用显式 atol=1e-7、rtol=1e-6 后全部重过，最大材料差 $1.66\times10^{-12}$ 以内。未用失败门启动评估。主评估 6 臂两种子、每臂 8 个分片，含历史母体精确复跑、独立的均匀臂与 4 个干预。归档 gate.json、release/、precision/ 分别是冻结来源与设备、紧凑轨迹与分片、异常精度账。所有臂保留一套神经权重和执行反馈；均匀臂跳过熵结算。
2. [M](p2_retreat_mixed.py)依赖同一冻结门，用 X25 归档 D 初态注入构造 M。两种子各 24+16 张，另包含四个干预。记录真实执行方向的单次正向回代功率与独立的事后分场；模型没有读取未来标签。看到 M 结果后，[区间支持](p2_retreat_support.py)只在原排序状态追加 5 次真值复核，[区间外等搬量](p2_retreat_freedom.py)再加 1 次。原始场留在服务器 mixed/fields/；[原表](../../../archive/micro_retreat_20261216/mixed/GENFP_MICRO_RETREAT_2026-12-16_M_STEPS.csv)留有每个图步的真实方向与一阶读数。
3. [同状态回放](p2_retreat_cuts.py)从服务器 fields/ 的 5.6 GB 轨迹中读取全部原臂 T1、T2–15 宽松达标起点以及每个臂的失守。锁定落点之前的全部输入，重解每个状态。审计用 bare04/20 仅删 $c$ 的分数加项，不是额外闭环策略。重算执行头 8 项，固定比例 7 项，加起点复原 1 项。原样干预占一个位置，固定比例时不重复计数。按 arm、seed、batch、side、j、step 定位事件；j 从 0 开始，step 从 1 开始。切点签名在 [cuts/complete.json](../../../archive/micro_retreat_20261216/cuts/complete.json)。
4. [跨臂对偶核查](p2_retreat_dual.py)仅读 M 归档，补齐 6,000 步的分侧加权分位数证书和两列同方向功率读数，未增加平衡或响应求解。输出 mixed/dual.json 和 M_RANGE、M_DETAIL 表。
5. 本地运行 [主表](p2_retreat_stats.py)、[归因](p2_retreat_review.py)、[绘图](p2_retreat_plot.py)。前两项依赖只读 X22–25 与 X27 的封存输出，第三项读 report 及 mixed 表。T1-C 另见[热网报告](../../../results/GENFP_THERMAL_CONFLICT_2026-12-16.md)。整体归档不包含真实域评测。

**签名边界。** 上述历史复核程序绑定实际生成的结果签名，时间、目录等字段会随新执行变化。复查本轮直接对照本机归档；独立重算在新目录先比输入、权重及数值数组，给新分片单独签名，不覆盖或伪造历史签名。
