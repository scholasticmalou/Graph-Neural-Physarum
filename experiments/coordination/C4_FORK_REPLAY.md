# C4-F 运行说明

[登记](../protocols/GENFP_C4_FORK_2026-12-17.md) · [报告](../../results/GENFP_C4_FORK_2026-12-17.md)。本轮 CPU、FP64，不训练。先使用原始开发题，输运回归通过后才运行历史开发组。记录在 `archive/genfp_c4_fork_20261217/`。已完成目录只读，重新运行请用独立副本。

## 本机统计复核

在活跃工作树根使用 Python 运行。脚本按每条轨迹的两臂读数检查成本、约束、实际 L1 与后续成本排序。依赖 U13/U15 与 C3 原有输入、已有脚本指纹和 C4-F 新归档；不调用服务器。

~~~text
python -B -m unittest discover -s tests -p "test_genfp_c*.py"
python -B -m experiments.coordination.analyze_fork
~~~

[统一配平与评分](equal_future.py) · [汇总](analyze_fork.py) · [单测](../../tests/test_genfp_c4_fork.py)。主表与动态比较按两臂分开保留完整逐步代价、缺口、逐步实际量、分叉两端的材料和各对象缺口。`early` 是当步占优者，−1 表示无明确方向；`lost` 表示当步占优方独自末态失守；`cost_flip` 仅限末态共同合格；`reverse` 是严格末态支配反转，不等同于 `cost_flip`。`first0/1` 从分叉前一状态记 0，只描述后缀。无线 `lock0/1` 是从原初态起算的首次放宽不可达时刻，16 为已交付。

## 实验室原始执行

使用 `/home/ices204/anaconda3/bin/python`，OMP、MKL、OpenBLAS 每个进程各 1 线程。工作目录 D 为 `/mnt/data01/Zhangxuheng/bioai_c3_dist_20261217_GyIJL9`，脚本均在 D 的 `experiments/coordination`。U 为已发布输运测试根 `/mnt/data01/Zhangxuheng/bioai_service_stress_20261216_isRjwl`（含原 `models/` 及 `src/`），I 为 `/mnt/data01/Zhangxuheng/bioai_genfp_release_20261216_4pB88F/inputs`。下面命令的 I、U 代表上述绝对路径，输运时 PYTHONPATH 指向 U，无线时指向 D。另需 D 中的原 U15 条目表、历史线性开发输入和 `experiments/transfer/linear_stress.py`。

~~~text
python -B -u experiments/coordination/fork_transport.py gate I U
python -B -u experiments/coordination/fork_transport.py synthetic I U
python -B -u experiments/coordination/fork_transport.py real I U
python -B -u -m experiments.coordination.fork_wireless
~~~

[输运脚本](fork_transport.py)核对 3 个门控批、20 个合成数据包和 152 个历史开发包。合成组每个分叉的原策略重走验证，另借对方方向；T5 时对方隐态从主策略实际执行历史得到。每次换向或缩放后用实际材料重算预测。案例名只用于加载和结果索引。无线第一次启动缺两份审计依赖，补齐后执行 [无线回放](fork_wireless.py)，未变更策略、数据或比较口径。使用原 C3 训练及验证的 D3 功率轨迹校对自然分支。

### 额外检查（主结果后确定，不是预注册判据）

~~~text
python -B -u experiments/coordination/free_follow.py I U
python -B -u experiments/coordination/fork_baseline.py I U
python -B -u experiments/coordination/four_way.py I U
python -B -u experiments/coordination/fork_distance.py I U
~~~

- [自由续走](free_follow.py)只改首步后是否继续配平；[原档](fork_baseline.py)提供被干预前的逐步真值。首步原量较小的一侧未发生变化，逐步回归原轨迹。
- [四路配平](four_way.py)只检查 L-power 和 M-M。`four.csv` 的双下标顺序为**后续主种子、首步方向来源**。每步都把四条路径缩至原提议 L1 的最小者。
- [累计量对照](fork_distance.py)只在原轨迹能走足共同总量时比较；不多走、不外推。原折线跨目标位置的那一段内直接线性插值，重新核验材料与物理状态。
- 之后统一核对 1,415 个合成配置原始首步和末态、闭环方向分解、5,000 次底图聚类区间；顺手复核即时排序、多步后排序、固定首步跨两种续走的读数。结论只适用于这两份冻结权重和设定的干预。

## 离线成本

合成主实验 203,760 次负载反馈，200,930 次神经前向，158,480 列额外预测回代；历史开发 37,920 次负载反馈、35,550 次神经前向、23,700 列额外预测回代。主种子每次网络调用自身还需 4 列前向和 2 列转置，参考列按原任务独立核算。追加自由续走 86,315 次、四路配平 20,008 次负载反馈；累计量复核 656 个终点再加对应初态。合成主、历史、自由、四路进程用时分别合计约 1,106 / 648 / 460 / 87 秒，为作业时间之和，不是并行墙钟。

无线有 4,608 次 LP、每次 5 个真实速率候选评价以及按实际轨迹重算。每个切点 $t$ 的每个配置调用 $t+4(15-t)$ 次策略步（含配平和自由后续）、两种子 4 个进程合计约 162 秒。这些诊断花费均不属于 15 步部署能力。
