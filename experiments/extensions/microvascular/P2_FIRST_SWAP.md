# P2-X10 | 单次首步替换复算记录

2026-12-15 · [协议](../../protocols/GENFP_MICRO_FIRST_SWAP_2026-12-15.md) · [报告](../../../results/GENFP_MICRO_FIRST_SWAP_2026-12-15.md) · [X9 环境及原权重](P2_COORDINATION.md)

## 封存数据

实验室 `lab`，`GENFP_X7` 和 `GENFP_X9` 同 X9。新运行目录 `/mnt/data01/Zhangxuheng/bioai_micro_first_swap_20261215_U0XWvP`，本地全量归档 `archive/micro_first_swap_20261215/`。使用 `/home/ices204/anaconda3/bin/python`，Python 3.12.2、PyTorch 2.8.0+cu128；CPU FP64，两种子并行，每进程一线程，沿用 X9b 评测环境。`p2_first_swap.py` 和协议放在新目录根，不在封存目录重复运行。实验原命令的环境：

```bash
export GENFP_X7=/mnt/data01/Zhangxuheng/bioai_micro_trace_20261215_rMRhmk
export GENFP_X9=/mnt/data01/Zhangxuheng/bioai_micro_feedback_20261215_nqkv6j
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
/home/ices204/anaconda3/bin/python -B -u p2_first_swap.py
```

- [冻结控制器](p2_first_swap.py)仅控制读出来源；`e` 全程 E，`oe` 首个 O 后续 E。调用原 X9b 的 `rollout`，同一批次、同种子、同骨干。每臂每条 15 次 GRU 写入和 16 次平衡，逐步核对上次执行导致的误差、采纳头、提议范围、盒、预算、物理本构、边界与功率。没有模型输入时钟。
- `sq0/`、`sq1/manifest.json` 记每份归档 SHA、底图键、来源及成本。24 份完整 NPZ、2 份 `series.npz`；X9b 对照 E 的全部 28 个字段逐值相等，O→E 与旧 O 的第一步同样核对。实际参与统计的 636 条合计 10,176 次前向，零额外候选平衡、零伴随、零精度修正。前向进程计时合计 20.75 秒，非墙钟时间。最大守恒残差 $5.45\times10^{-12}$ 以内。[逐组账本](../../../results/GENFP_MICRO_FIRST_SWAP_2026-12-15_LEDGER.csv)
- 两次校验程序中断单列：首次复核缺少单存压差，用已经存下的端点压力还原；第二次将归一化差分的尾数误判为非零历史。最终仍要求原始误差严格为零，归一化差分绝对值低于 $10^{-15}$，实际首拍 E 新槽最大 $2.23\times10^{-16}$ 以内。两次都只到首个 ID24 定压面板，额外前向上界分别 768 和 1,536。未改变 X9 权重、求解器、轨迹或交付口径。
- 执行前协议 SHA-256：`3c802eb976991d8366ba67ec84531b3ca49f2b0fa3c76a9d5afe0342930d8f54`。封存清单：`ccd79ce3c145b9db629277b8b06632e9c53079a81a53dd0533ad1b0d1d6ad7ed`。其余源文件和逐表指纹见[汇总](../../../results/GENFP_MICRO_FIRST_SWAP_2026-12-15_AUDIT.json)、[独立复核](../../../results/GENFP_MICRO_FIRST_SWAP_2026-12-15_CHECK.json)和[再失守读表](../../../results/GENFP_MICRO_FIRST_SWAP_2026-12-15_ATTRIBUTION.json)。

## 本地复算

保留上述本地归档、X9b 以及 `archive/micro_learn_20261215/finished.json`。从工作树根目录执行，输出路径用全新目录。分析只需 NumPy；图需要 Matplotlib。无需实验室连接。

```powershell
$p = 'experiments/extensions/microvascular'
$a = 'archive/micro_first_swap_20261215'
python -B "$p/p2_first_swap_stats.py" "$a/recheck_report"
python -B "$p/p2_first_swap_verify.py" "$a/recheck_report" "$a/recheck_validation"
python -B "$p/p2_first_swap_crossings.py" "$a/recheck_crossings"
python -B "$p/plot_p2_first_swap.py" results $a
```

[主分析](p2_first_swap_stats.py)输出 `report/`，其中 `BINARY` 的 `value` 是百分点，`DELTA` 的功率 `*_pp` 以各自初态为分母，`POWER` 只在两侧共同达标时按几何均值计算相对百分比。`first` 与 `stable` 的 16 表示未恢复，`held` 要求曾恢复且此后无失守。`index` 是分组中的零起始索引，底图、事件、种子需一起匹配。

[交叉复核](p2_first_swap_verify.py)从 24 份逐管输出独立还原 636 条轨迹，核对同底图材料、事件身份、损失及稳定恢复，写入 `validation/`。D/N 交叉表和双位置对照只重排已有结果。[再失守分解](p2_first_swap_crossings.py)写入 `crossings/`，每条仅取首个越界点，压差由 $|Q|/G$ 恢复。两项事后分析均不做新决策。[作图](plot_p2_first_swap.py)只读取发布表。
