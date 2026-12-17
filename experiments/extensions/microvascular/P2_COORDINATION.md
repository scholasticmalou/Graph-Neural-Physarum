# P2-X9 | 误差反馈与神经协调的复算

2026-12-15 · [X9a 事前口径](../../protocols/GENFP_MICRO_FEEDBACK_2026-12-15.md) · [X9b 事前口径](../../protocols/GENFP_MICRO_COORDINATION_2026-12-15.md) · [单步校准结果](../../../results/GENFP_MICRO_FEEDBACK_2026-12-15.md) · [闭环训练结果](../../../results/GENFP_MICRO_COORDINATION_2026-12-15.md)

## 1. 先分清三份比较

- [冻结比较](p2_feedback_frozen.py)只用 X7 的先前真实平衡、当时执行的分配与 X8 的候选。在 P 历史上上一拍执行 A，在 E0 上执行 B。已恢复窗口第一行也要找回先前动作。先固定各反馈方案的选择，再由[计分程序](p2_feedback_score.py)读取 X8 已存后果。没有新候选平衡，也没有用离线选择教网络。
- [协调头训练](p2_coordination.py)只用原 64 张训练底图。`old/loss/err/gru` 分别为 O/L/E/G，`h/sq` 分别为 H/Soft，末位 0/1 为种子。O 与另外三组都用同一逐例梯度限幅，不能把历史 P 与 L 的差直接解释为训练目标贡献。看目标用 O→L，看同管误差用 L→E，看 GRU 摘要用 E→G。
- [同状态复核](p2_coordination_mechanism.py)在 X7 的两批 4,072 个已恢复位置清除输入，比较协调头读数。首步对照使用本次完整图各臂实际走过的 T0→T1，先核验起点和两提议相等。没有将旧头的动作接入新头继续模拟。

## 2. 本地从封存输出复算

从活跃工作树运行。保留原 `archive/micro_{x2,learn,factors,assess,feedback}_20261215` 归档和当前源文件；评分与验证读取原封存清单。四个目标目录都用此前不存在的新路径。复算无需安装训练框架。

```powershell
$p = 'experiments/extensions/microvascular'
$a = 'archive/micro_feedback_20261215'
python -B "$p/p2_feedback_score.py" "$a/recheck_score"
python -B "$p/p2_coordination_report.py" $a "$a/recheck_report" archive/micro_x2_20261215
python -B "$p/p2_coordination_verify.py" $a "$a/recheck_validation" "$a/recheck_report"
python -B "$p/p2_coordination_mechanism.py" $a "$a/recheck_mechanism" "$a/recheck_report"
python -B "$p/p2_coordination_first_term.py" "$a/recheck_mechanism" "$a/recheck_first_term"
```

本轮在独立输出目录复算过一次。`score/report/validation/mechanism` 分别 5、14、3、4 个文件，共 26 份与原输出逐字节相同。结果目录的 24 份表和回执也逐一相同。两份长表只放在本地 `archive/micro_feedback_20261215/report/`：`*_ACTIONS.csv` 和 `*_STEPS.csv`。`*_PATHS.csv` 是逐轨迹，`*_PAIRS.csv` 是同图 D/N，`*_POWER.csv` 只比较各自共同达标集合，`*_COMMON.csv` 是同状态读出，`*_FIRST_CASES.csv` 是已执行的首步结果。图由 [plot_p2_coordination.py](plot_p2_coordination.py) 读取这些表生成，参数一指向含表的图输出目录，参数二是预览目录；另需 Matplotlib。

第五条命令为[额外的首项解析复核](p2_coordination_first_term.py)，只读封存的首步配对表。`*_FIRST_TERM.csv` 另有两份字节相同的输出，分别以归档和已发布的 `*_FIRST_CASES.csv` 为输入。`minimum_gap` 是各图各自取两个折扣端点中的较小值、再取组内最小值。正数表示每个配对在整个共同折扣范围都偏好旧动作；它不是另一次闭环执行的成绩。

## 3. 实验室锁定来源与顺序

以下是本次归档坐标，不在这些位置重新开跑。实验室 `lab` 使用 `/home/ices204/anaconda3/bin/python`，Python 3.12.2，PyTorch 2.8.0+cu128，FP64。`OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 都为 1，`CUBLAS_WORKSPACE_CONFIG=:4096:8`。结构门同时用 CPU 和 RTX 4090，训练用独立单线程 CPU 进程并行。

| 环境变量 | 已归档目录 |
|---|---|
| GENFP_X7 | `/mnt/data01/Zhangxuheng/bioai_micro_trace_20261215_rMRhmk` |
| GENFP_X8 | `/mnt/data01/Zhangxuheng/bioai_micro_assess_20261215_4fNsXa` |
| GENFP_X9 | `/mnt/data01/Zhangxuheng/bioai_micro_feedback_20261215_nqkv6j` |

1. X9 根目录平放本轮脚本和两份协议，X7 提供旧骨干、事件表和依赖，X8 提供选择与预演。运行 `p2_feedback_frozen.py` 封存 `past.json` 及 16 份 `*_past.npz`，本地完成 X9a 评分后把 `*_GATE.json` 回传至 X9 根目录。
2. [结构门](p2_coordination_gate.py)生成 `coordination/structure.json`，再由 [p2_coordination_admit.py 8](p2_coordination_admit.py) 检查 E0 全池 504 条训练轨迹。检查的是裁剪前后的逐例头梯度、独立动作方向和合批方向，未将后两者当成同一件事。
3. [p2_coordination_fit.py 16](p2_coordination_fit.py) 逐轮存 `progress.pt` 与 `history.json`，192 次更新后封存 `e24.pt` 和 `done.json`。全部 16 份通过后才写 `sealed.json`。随后运行 [p2_coordination_eval.py](p2_coordination_eval.py)，4 个进程，只读 E24。全量 176 份面板在 `coordination/test/{h0,h1,sq0,sq1}/`，封存前已复读哈希。`release/` 含紧凑轨迹和同状态比较。本地归档平铺 X9 根的过去误差文件和 `coordination/` 内的门控、权重、训练日志、紧凑输出。全量面板保留在实验室。
4. 上述门控间包含文件指纹，部分记录包含实测耗时。复算表格用原归档。独立重做训练须在新目录保留数据、代码和协议校验，分阶段记录本次回执，不能把新运行的计时文件宣称为旧指纹。

## 4. 分项账本

| 完成的部分 | 前向平衡次数 | 进程计时合计 |
|---|---:|---:|
| X9a 冻结读表，含一次残差复核 | 0 | 残差约 .34 s |
| CPU/CUDA 结构门 | 3,072 | 单独门控 |
| E0 16 组 × 504 条 × 16 | 129,024 | 448.24 s |
| 16 次训练 × 24 轮 × 8 批 × 8 条 × 16 | 393,216 | 2,653.72 s |
| 16 份权重 × 271 条 × 16 | 69,376 | 121.48 s |
| 有效前向合计 | **594,688** | 多进程计时不可当作墙钟时间 |

每条闭环轨迹含初态 1 次、执行后 15 次平衡。每份权重的 271 条为 3 种边界 × (24 ID + 16 OOD + 24 等压补充) 加 47 + 32 个闭塞。合计 4,336 条。独立[验证程序](p2_coordination_verify.py)的 3,184 条主轨迹只计 D/N 与闭塞，不含 M 和等压补充。前向账不含训练反传；新反馈未增加候选完整平衡解或推理伴随。

首次评估导出历史目标时缺少 `dissipation` 字段，四个工作进程在首批 ID 定压图中止，上界 4 × 24 × 16 = 1,536 次额外前向，单列在有效账之外。仅在导出端从 `power / ops.POWER` 还原字段，用原封存权重重做评估。复核节点守恒及功率，最大残差 `5.95e-12`。正式训练和完整评估没有追加高精度修正。CPU/CUDA 初始动作最大差 `4.00e-15`，独立解析与自动微分输出梯度最大差 `1.38e-10` 以内。

## 5. 封存指纹

相对本地 `archive/micro_feedback_20261215/`，SHA-256：

```text
past.json                                             66ffaa9414aa8a0289ab0b8a281d3f951df2c4561260d3c4f8b4878caf77f5dd
score/GENFP_MICRO_FEEDBACK_2026-12-15_GATE.json        6ebb19b4e71ad056557c79804009e0caf6c79f81aa9590cc24d1ac3c550961d6
structure.json                                        6a2012f17dc9830171bc463554b66300bc23b869d8c2dcc0119461566c9923fc
admit/receipt.json                                    386260718509ed3a018e829e08b5c2ffd9c571f4f003fb7db985f9af50a7d464
sealed.json                                           d6619b781d7fa0f17618bacec618c6f65ef31a777a3ac220cdf16d054d2db0b2
release/finished.json                                 d7df132f0b404b69204c911fb63895e2d48afcec4ab6d692cf7e58447fa24a49
report/GENFP_MICRO_COORDINATION_2026-12-15_AUDIT.json  c1d0ce5b14751ebcf8a668674f3285835f30251f659f14caec2e16dc7ab12c4f
validation/GENFP_MICRO_COORDINATION_2026-12-15_CHECK.json b929e9e554044cf2e4efcbee1f5a5c05919f782e7baed608e03f037332d5b8e8
```
