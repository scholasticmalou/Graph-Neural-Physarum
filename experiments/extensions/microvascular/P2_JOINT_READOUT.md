# P2-X22 | 联合读出的执行记录与复算

[协议](../../protocols/GENFP_MICRO_JOINT_READOUT_2026-12-16.md) · [裁决](../../../results/GENFP_MICRO_JOINT_READOUT_2026-12-16.md) · [X20 源与环境](P2_DIRECT_ADOPTION.md) · [X21 切点](P2_ACTION_WITNESS.md)

## 封存

- 实验室 `lab:/mnt/data01/Zhangxuheng/bioai_micro_joint_20261216_LmgWpM`，逐管轨迹在 fields/。本地 `archive/micro_joint_20261216/` 保存实跑源码、门控、原始训练记录与 E24 权重、紧凑评测轨迹、交叉回放、复算表。父代不写入。
- 门控 `b2d1aff03913522426fb1e8ca23e6c6b64d60081b7c497f57732385e53d2c7e7`，fit/sealed.json `f46f93c0f85dfc420b1382877ee7f38c0665e83c390e9c8cf03a60f64f6ac955`，release/complete.json `abd2ba6ff81f184a75bbc1d14f8285af8734bf9f2853e6a68fb8a8c65ffa1324`，cross/complete.json `d9a320e518c33c447f4c6fee5de0ea5f9ef7f12d9d9f3f9e21bb3f5d3525995d`。
- joint0/e24.pt `fb52abdf1122e452705a3bd67a5582abaa08e9e36ffde86485df04e5bbae8d1f`；joint1/e24.pt `0a3b9bffedb7838ae54a9f5a887353db23418ef60fc58f05e267fd1b5e7d7f9b`。

## 复算顺序

将 [model](p2_x22_model.py)、[gate](p2_x22_gate.py)、[fit](p2_x22_fit.py)、[eval](p2_x22_eval.py)、[cross](p2_x22_cross.py) 和协议平铺在独立空目录，保留原文件名与字节。使用实验室 X20 环境，按顺序执行。训练与评估用 CPU，每进程一个线程；CUDA 仅作门控。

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
export GENFP_X21=/mnt/data01/Zhangxuheng/bioai_micro_witness_20261215_P4nrTv
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDA_VISIBLE_DEVICES=4
PY=/home/ices204/anaconda3/bin/python
"$PY" -B -u p2_x22_gate.py
"$PY" -B -u p2_x22_fit.py
"$PY" -B -u p2_x22_eval.py
"$PY" -B -u p2_x22_cross.py
```

本地在活跃工作树根目录核对原始归档：

```powershell
python -B experiments/extensions/microvascular/p2_x22_stats.py
python -B experiments/extensions/microvascular/p2_x22_review.py
& 'D:/Anaconda/envs/paper-figures/python.exe' -B experiments/extensions/microvascular/p2_x22_plot.py
```

[主统计](p2_x22_stats.py)复用 X20 的逐图和分面板统计；[独立核对](p2_x22_review.py)绑定本次指纹，从原始数组重新判定每条轨迹，检查成对身份、首达、再失守与共同观察窗，另给出四批分层汇总。报告 CSV 来自本地 report/，图由[绘图入口](p2_x22_plot.py)生成。不同运行有计时和序列化差异，另立清单，不覆写本轮记录。

## 正负门控与账本

1. 初始策略直接复用原 X20 前向。对原执行层收集每拍线性层的输入与上游梯度，以每条轨迹上 15 次外积之和求参数梯度，再分别限幅。与完整逐样本自动微分在首批和首个试更新后核对。错放开主干、错误限幅、以原幅候选误差代替执行点反馈、旧 E、单价格前向均受检查。原训练头梯度、真实材料、损失项同原始初值对齐。门控 CPU/CUDA 各两种子，初始轨迹同设备最大偏差均为 0，跨设备最大 5.66e−14。两头末层偏置整轨有限差分、末步传回首步及初始几何核验全部通过。门控 4 × 896 = 3,584 次前向平衡。
2. 正式训练每种子 24 × 8 批 × 8 条 × 16 次平衡，总 49,152。训练步合计 228.40、230.47 秒。首次尝试日志 step 重名，首批写入前退出，两份初始运行各 128 次另记。归档 p2_x22_fit_first.py 仅作追溯，改为嵌套日志后检查两种子目录无恢复点，均从同一 E0 重启。没有重选模型。
3. 四批每种子 112 × 2 + 223 = 447 条。两种子 894 条，共 13,410 次 GRU 写入和 14,304 次前向平衡，目标伴随 0；分块评测秒数合计 197.58，非并行墙钟。最大质量残差 4.95e−11，配额偏差 2.78e−17、等价重建 2.36e−16、执行点反馈差 8.44e−15 以内。统计汇总时将历史 CSV 与新字段中的闭塞管编号统一转成整数；逐事件核对底图和管编号后再统计。
4. 两种子 X20 的 360 个固定切点（含匹配安全步），各 4 次平衡，共 1,440 次，分块合计 56.63 秒，最大质量残差 5.15e−12。00、10、01、11 的第一位为是否替换原采纳头、第二位为是否替换执行头。两种提议、原始分数和前史全部来自 X20；替换采纳后按新的提议重算按原步执行的输入。00 独立复现 X20。交叉组合仅用于归因，不是新增候选。
5. 持续保持的原定义不变。WINDOW 是双方都在给定窗口前到达的同一批事件，分别从各自首达向后量同样多步；不是相同物理起点的干预。PAIRED 按原组、新 N42、N150、N300 四层各重抽等数底图，层内保留多事件与双种子，5,000 次、随机种子 1214；报告百分点差的百分位区间，条件于这两个种子。CHANGE 与 POWER 沿用逐面板口径。MATCHED_MOVE、TIMING 是机制解释，不改晋级门槛。
