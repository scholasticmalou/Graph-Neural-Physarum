# P2-X4a | 归档重排和定流误差复核

[事前协议](../../protocols/GENFP_MICRO_SUFFIX_2026-12-15.md) · [主检后补记](../../protocols/GENFP_MICRO_SUFFIX_COMPANION_2026-12-15.md) · [结果](../../../results/GENFP_MICRO_SUFFIX_2026-12-15.md) · [数据索引](../../../results/GENFP_MICRO_SUFFIX_2026-12-15.json) · [双设备复核](../../../results/GENFP_MICRO_SUFFIX_2026-12-15_CHECK.json)

## 复算

2026-12-15。实验室 SSH 两次连接超时。本轮只重排本地封存合成结果，没有发起训练、真实图或新平衡求解。活动工作树下 archive/micro_suffix_20261215 保存分步回执。主检用本地 Python 3.14 与 NumPy；独立 VJP 用 Opt 环境 Python 3.10、PyTorch 2.12.0.dev20260408+cu128，CPU 与 RTX 5060 Laptop GPU 上 FP64。作图使用 paper-figures。

从活动工作树执行，复算时改用新的独立输出目录。所有源数据通过既有归档位置解析，须保留 [X3](P2_LEARN.md)、[X2](P2_X2.md)、[X](P2_X.md)、[G](P2_GATE.md) 与 archive/micro_p2_train_20261214/geometry.npz。只读程序只允许五个合成切分。按清单验证源代码需要的输入指纹，清单及实际脚本指纹见 CHECK、RANK、POWER、TIME 各表。

~~~powershell
$p = "experiments/extensions/microvascular"
$d = "archive/micro_suffix_20261215/replay"
New-Item -ItemType Directory -Path $d
python -B "$p/p2_suffix_rank.py" "$d/rank"
python -B "$p/p2_suffix_work.py" "$d/work"
python -B "$p/p2_suffix_timing.py" "$d/timing"
& "D:/Anaconda/envs/Opt/python.exe" -B "$p/p2_suffix_verify.py" "$d/check" cpu cuda
python -B "$p/p2_suffix_release.py" $d "$d/report"
& "D:/Anaconda/Scripts/conda.exe" run --no-capture-output -n paper-figures python -B "$p/plot_p2_suffix.py" "$d/report/GENFP_MICRO_SUFFIX_2026-12-15"
~~~

## 证据与成本

- 事前协议 a7c3c8834635753796fec1c5f8d47016cff587bd7891ac6bc37540b9a290fddf。事后补记 51af9d35019f0b41e2fefc64e59ff14ea20c3e5bec9bbfea173eda8920356edc。两者独立存放，后者回应前者结果。
- 12 个历史策略：F、S、H、R、R-Q、H-A、R-A、R-AQ、Soft-AQ、Soft-0.5、H-Learn、SoftQ-Learn。每策略 $(64\times3+79)\times 2=542$ 条，T0、T1 至 T15，合计 6,504 条。原 X3 的评分表包含其中 11 个策略，另从 X2 加入单目标 R-A。程序从逐管流量、目标与容差重算，禁止错分组、错配 T0、越权切分、丢帧和负功率。按底图成簇，重复的同图事件、同一种子、多种策略配对不能视为独立样本。
- 统计键为 split、seed、index、graph、side，加两个方案名。arm 短码 h、sq0、hl、sql 分别表示 H、Soft-0.5、H-Learn、SoftQ-Learn。CASE19、PAIRED、DEEP、CASES、CONFLICTS 的索引从 0 开始。主检固定半量为 A，学习版为 B，差值为 B−A；优质配对均按其他减优质。旧得分差最大复算误差小于 $2.02\times10^{-15}$。bad_suffix_count 和 soft_count 只有时间项，平分不算排对；deep 只比较双方全程保持且终态与共同稳定期均至少省 2%、首达不晚的方向。
- 主检不可达界用排序后的系数前缀和，复核逐一生成所有阈值门后直接重计；最大差 $1.56\times10^{-15}$ 以下。保零平滑用 FP64 expm1、log1p，$\rho\le\log 2$ 保证所用尺度不会溢出。独立 Torch 版本按各后缀最大值平移，另测 FP32 极限。所有评分在两设备与 NumPy 最大差 $7.11\times10^{-15}$ 以下；局部方向有限差分最大偏差 $1.61\times10^{-10}$ 以下。正缺口导数用显式雅可比与自动微分两套路径核对。只对已交付的结果变量求导。
- 功率检查：旧 F 同状态 5,970 个图步，另有 X3 已执行动作 24,390 个图步，合计 30,360 个不同记录。旧 F 每步比较 s/f、x/s、x/f，故 work/decisions.csv 有 42,300 个比较。先用局部多项式、归档导通及材料比独立重建预演，随后才读取结果作对比。预测流与原记录最大绝对差 $3.27\times10^{-12}$ 以下，原效率特征最大差 $4.67\times10^{-14}$ 以下。估计不调用线性解或策略。M 对应公开压力锚 0、3，只有一个压力锚的固定流量分支才使用 $U_q$。完整 D、N 核对真值落在界内，混合和闭塞不作认证。N 表中的 kept 是建议的输入修正读数，不是新策略。
- CPU/CUDA 数值测试涵盖零交换、零流、无效导通、无锚、填充、边翻向、共同尺度、单峰、并列、零缺口、从未恢复、错配以及平滑时序导数。时序和功率分别验证，不把二者当成一起训练的结果。

主检全表在 rank/，含 pairs、losses、stress、delays。补记在 timing/，逐例核对与梯度数据在 check/。复核并交付至 results/ 的是精简表及 PNG、PDF，主报告里的新起点分数均为同批数据上的后验解释。
