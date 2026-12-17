# P2-X21 | 冻结动作见证复算

[协议](../../protocols/GENFP_MICRO_ACTION_WITNESS_2026-12-15.md) · [结果](../../../results/GENFP_MICRO_ACTION_WITNESS_2026-12-15.md) · [计费](../../../results/GENFP_MICRO_ACTION_WITNESS_2026-12-15_COST.csv) · [父目录](P2_DIRECT_ADOPTION.md)

## 运行

实验室目录 `lab:/mnt/data01/Zhangxuheng/bioai_micro_witness_20261215_P4nrTv`。本地 `archive/micro_action_witness_20261215/` 保存本轮完整原始数据。只读 X20 逐管场，所有后代文件在独立目录。运行环境为 Python 3.12.2，Torch 2.8.0+cu128，NumPy 2.5.0，SciPy 1.18.0。延续 X20 的 FP64 CPU 单线程单进程设置，4 个进程并行。

在新目录平铺 [replay](p2_x21_replay.py)、协议和 [X20 CUTS](../../../results/GENFP_MICRO_DIRECT_ADOPTION_2026-12-15_CUTS.csv)，保留字节和文件名。在该目录执行：

```bash
export GENFP_X7=/mnt/data01/Zhangxuheng/bioai_micro_trace_20261215_rMRhmk
export GENFP_X9=/mnt/data01/Zhangxuheng/bioai_micro_feedback_20261215_nqkv6j
export GENFP_X10=/mnt/data01/Zhangxuheng/bioai_micro_first_swap_20261215_U0XWvP
export GENFP_X11=/mnt/data01/Zhangxuheng/bioai_micro_path_scale_20261215_LIqpXI
export GENFP_X12=/mnt/data01/Zhangxuheng/bioai_micro_dual_path_20261215_tip1qq
export GENFP_X14=/mnt/data01/Zhangxuheng/bioai_micro_execute_20261215_NQrz5H
export GENFP_X15=/mnt/data01/Zhangxuheng/bioai_micro_radius_20261215_EOgYCZ
export GENFP_X17=/mnt/data01/Zhangxuheng/bioai_micro_price_20261215_BnzaTR
export GENFP_X19=/mnt/data01/Zhangxuheng/bioai_micro_shift_20261215_bYNJKw
export GENFP_X20=/mnt/data01/Zhangxuheng/bioai_micro_direct_20261215_U3bk4k
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
/home/ices204/anaconda3/bin/python -B -u p2_x21_replay.py
```

从本地活跃工作树根目录核对原封存表并出图：

```powershell
python -B experiments/extensions/microvascular/p2_x21_stats.py
& 'D:/Anaconda/envs/paper-figures/python.exe' -B experiments/extensions/microvascular/p2_x21_plot.py
```

[汇总](p2_x21_stats.py)绑定本次 complete.json，重做物理回放所得新计时应独立归档，另核对数值而非覆盖旧指纹。[绘图](p2_x21_plot.py)只读固定比例与同切点汇总。

## 核验

- 原协议 SHA-256 `7f437811780252f2c02e150e7e9cc65674ae176455984d22f151524467cbf22c`，X20 release `a3a19dd493684a1d92c250528340d424e6a95112ae2e619bb1d47148c30761ac`，本轮 replay/complete.json `fa29987df0afdc3e6889f180e85d65f6078cb27e63b28fe6c7fa67a3cb8d8272`。逐任务元数据绑定父场、权重及候选表。错误指纹、错误遮挡编号、失守与安全错位、越界执行、假达标均有检查。
- 本地逐行复核 12 个块、360 个原步、14,685 次平衡。匹配基于 4,404 个闭塞和 570 个定流前后安全步。不同种子/事件可来自同一底图，报告描述性计数。所有原步核对逐管场，最大材料绝对偏差 3.47e-18，功率相对偏差 1.74e-14 以内，已有实际点余量预演偏差 5.56e-17 以内。候选最大守恒残差 6.36e-12 以下，配额与等搬量偏差均小于 2e-17。
- 每个切点 1 个原步加 5 组各 8 个候选。原搬量 V 有 75 个不可达，半搬量均可达。执行 360 × 41 − 75 = 14,685 次完整平衡，其中 14,325 次为备选；建图 0，目标伴随 0。并行计算段墙钟 18.48 秒，分块进程时间合计 62.50 秒，物理重解累计 17.30 秒，原两跳预演累计 2.91 秒。原预演计 17,966 个批内槽位（含不可达位置的占位计算），另有 14,685 个按实际导通校正的误差核查，后者无额外完整平衡。计时不作为部署速度。
- 原动作与反事实均从同一切点独立出发，复用的是冻结策略产生的 s、f、q 与执行所需表征，不再写 GRU。原幅预演用于重算联动执行比例。实际点预演补到 T15。表中 adjusted 改用实际闭塞规则计算导通差，仍只使用旧场压差，不用真实下一拍选候选。
- 主表按动作族报告“至少存在一个”的切点数。R 的 param 是实际比例乘数，Q/Qfix/V/Vhalf 的 param 用负数表示向 0 插值、正数表示向 1 插值，绝对值是插值比例。Vhalf 对照 R 的 0.5 档。half 评价降耗留存而非搬量；正收益分母另列。top_* 在原动作与相应合法候选中按估计最差余量从大到小取第一，平局优先原动作、再按参数绝对值。稳态对照中的 harm_any 是存在任一有害干预，harm_top 才是该排序造成的实际失守数。
- [连续量](../../../results/GENFP_MICRO_ACTION_WITNESS_2026-12-15_SCALE.csv)为事后补充解释，不改 50% / 90% 线。SCALE 的 prefer_original 是半步达标时原步预演余量严格更高的次数；target_harmed / target_wrong 锁定原步实际最差目标，对象编号不进入决策。对闭塞，P2-X21 的 N300 子组仍是定压受损，不要同完整定流 N300 合并。
