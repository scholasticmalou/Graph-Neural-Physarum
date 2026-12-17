# P2-X11 | 运行、校验与复算

2026-12-15 · [预先锁定的口径](../../protocols/GENFP_MICRO_PATH_SCALE_2026-12-15.md) · [结果与判断](../../../results/GENFP_MICRO_PATH_SCALE_2026-12-15.md) · [X10](P2_FIRST_SWAP.md)

## 合成输入与防泄漏

实验室 `lab` 的新目录为 `/mnt/data01/Zhangxuheng/bioai_micro_path_scale_20261215_LIqpXI`，本地完整归档为 `archive/micro_path_scale_20261215/`。沿用 X9 的 CPU FP64 环境（Python 3.12.2，Torch 2.8.0+cu128，NumPy 2.5.0，SciPy 1.18.0），每进程单线程；两臂任务相互独立。只复制既有 joint0、joint1、damage0、damage1 训练目录中的权重、训练记录和完成清单。X7、X9、X10 目录只读。没有调用包含真实留出输入的总包载入器、原始数据准备入口或历史真实评测入口。

[合成建图](p2_x11_panel.py)直接调用原 `generate_synthetic_microvascular_dataset` 和 `select_thrombosis_events`。N42、150、300 每档均固定 24 个新拓扑、48 个闭塞事件；逐项排除旧训练、验证、各合成评估底图及本轮重复哈希。N 使用 D 的实际初始流量一次性定义公开的边界注入，不在迭代时调整。旧 ID/OOD 用原种子及 X10 保存的目标表恢复。第一次重建未通过旧图指纹：长度平方和的浮点舍入不同，影响了 OOD 百分位附近的 4 个目标掩码位。改用原两项分别平方求和后开根的舍入方式，核对 40/40 个几何指纹、初始流场和逐目标门槛。新图两次生成的几何键、事件表相同，第一次生成的临时文件不用于结果。最终面板清单只指向 `inputs/`。

## 实验室流程

新建隔离运行目录，平放本轮执行脚本、协议和四个旧训练目录。下列环境变量指向已完成的父代数据。不要在已封存目录重写。源码含归档清单锁；独立重跑若计时和序列化字节改变，先验证图键、事件、模型和数值一致，再在新副本分阶段登记新清单。

```bash
export GENFP_X7=/mnt/data01/Zhangxuheng/bioai_micro_trace_20261215_rMRhmk
export GENFP_X9=/mnt/data01/Zhangxuheng/bioai_micro_feedback_20261215_nqkv6j
export GENFP_X10=/mnt/data01/Zhangxuheng/bioai_micro_first_swap_20261215_U0XWvP
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/home/ices204/anaconda3/bin/python
"$PY" -B -u p2_x11_panel.py
"$PY" -B -u p2_x11_scale.py
"$PY" -B -u p2_x11_placement.py
"$PY" -B -u p2_x11_attribution.py
"$PY" -B -u p2_x11_check.py
```

- [落点检验](p2_x11_placement.py)：X10 原状态、原决策与目标身份，固定目标材料并锁住原搬量。以当前精确流量雅可比构造逐目标余量的局部线性近似，最大化最差余量；严格档再增加目标压差等价的额外余量约束。固定搬动符号线性规划，再允许改变符号的混合整数规划。每次在当前最好点附近，逐坐标半径为原搬量的 .02、.10、.5、2、.08、.025 倍。严格见证和普通见证分别止于首次成功，内层合格解传到外层。只以真实重平衡和等量核验后通过的解计数。未证明失败例不可行，不代表推理期可用的优化器。
- [冻结体检](p2_x11_scale.py)：先锁定图，再执行 3 档 × 11 个模型种子组合 × 3 个任务。E/G 使用 X9b 指纹与单次 GRU 写入，Soft-0.5 以同骨干中性头保证采纳严格 .5。joint/damage 加载各自原 E24，沿用 X5 无源零块的数值处理。Unit 使用原解析镜像更新 .25，原函数末态也计算了梯度。每个小组独立留档，校验功率、节点平衡、份额和边界。
- [事后扫描与分解](p2_x11_attribution.py)：对 E 已发生的首次再失守，预先固定前一步的提议和信用排序。`audit/*.npz` 首行为实际动作，余下 11 行依次为 0 到 1。`grid_mask` 从左到右列这 11 档是否全部达标；每目标的可行档允许计入原动作。`pre/post` 是有限交换的两种端点分解。`remote_adverse` 用两种负贡献绝对值之和计算远端占比，不把净贡献和负贡献混为一谈。`far_major` 要求两端均超过净损失的一半。
- [独立验算](p2_x11_check.py)：从 1,573 个候选材料及节点压力重算导通、流量、平衡和代价，按固定端、份额、搬量及服务条件逐项核对。最大自由节点残差 $7.55\times10^{-13}$，搬量偏差 $7.12\times10^{-17}$ 以内。`review/` 还保留独立导出的合成几何。

## 求解账本

| 范围 | 数量 | 含义 |
|---|---:|---|
| 合成图准备 | 612 | 最终封存批的前向平衡；首次不通过的建图尝试另有至多 532 次，不计入方法用量 |
| 六方法规模主表 | 50,688 | 3,168 条 × 16 次平衡，0 次额外精度修正，最大残差 $2.60\times10^{-11}$ 以内 |
| 其中 Unit 反传 | 4,608 | 288 条 × 16，另外列出，不混入前向 |
| 离线重排 | 2,925 | 原动作复核、线性化点、候选真实平衡合计 |
| 离线局部雅可比 | 27,599 | 按逐目标等价反传右端项，不是同等次数独立分解矩阵 |
| 线性规划与混合整数规划 | 895 + 681 | 3 个候选未满足数值可行阈值，不进入 1,573 个已核验候选 |
| 离线标量扫描 | 2,662 | 242 个切点 × 11 次真实平衡 |
| 离线远端分解 | 484 | 242 个切点 × 两端各 1 个线性右端项 |

主表计时为各进程合计约 482.51 秒，包含策略与求解，不是墙钟或串行延迟。逐批账见[运行表](../../../results/GENFP_MICRO_PATH_SCALE_2026-12-15_LEDGER.csv)。[汇总指纹](../../../results/GENFP_MICRO_PATH_SCALE_2026-12-15_CHECK.json) · [复核指纹](../../../results/GENFP_MICRO_PATH_SCALE_2026-12-15_VERIFY.json)。

## 本地复算

在活跃工作树下保留归档及 X10 合成轨迹。以下只需 NumPy，绘图另需 Matplotlib 和中文字体。输出目录使用新名字。

```powershell
$p = 'experiments/extensions/microvascular'
$a = 'archive/micro_path_scale_20261215'
python -B "$p/p2_x11_stats.py" "$a/recheck_report"
python -B "$p/p2_x11_verify.py" "$a/recheck_report" "$a/recheck_verification"
& 'D:/Anaconda/envs/paper-figures/python.exe' -B "$p/plot_p2_x11.py" $a $a
```

[统计程序](p2_x11_stats.py)从封存的 `placement/scale/audit/inputs/review` 子目录读取。`REACH` 是按最终满足的集合归类的累计见证，`WITNESSES` 的索引是 `wNN.npz` 的候选行号；策略没有读取任何事后最优动作。[交叉验证](p2_x11_verify.py)从原始 99 份面板和几何重建流量与服务、种子交集和按图配对。`SUMMARY` 中 Unit 单次运行仅有一个种子位置，`both` 不作跨种子解释。计算功率比时只纳入双方 T15 都达标的同图同事件，等权对数平均后还原。独立规模比较分别重采 24 张底图，同规模不同方法共用抽样权重，均为 5,000 次、随机种子 1214，两种子与每图两事件不拆。区间反映底图变动，不估计额外训练种子的变异。[图源](plot_p2_x11.py)读取已封存的 `report/verification`。
