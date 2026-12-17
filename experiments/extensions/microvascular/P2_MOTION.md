# P2-X13 | 冻结回放与复算

[预先登记](../../protocols/GENFP_MICRO_MOTION_2026-12-15.md) · [结果与决策](../../../results/GENFP_MICRO_MOTION_2026-12-15.md) · [搬量下界](../../../docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md#418-双提议给实际搬量设下的下界) · [X12 前置归档](P2_DUAL_PATH.md)

## 归档和输入

实验室目录 `lab:/mnt/data01/Zhangxuheng/bioai_micro_motion_20261215_2oabFp`。本地 `archive/micro_motion_20261215`。读取 [X12](P2_DUAL_PATH.md) 的 12 份模型状态、180 份原始逐管轨迹，始终用 CPU 双精度。沿用 X12 的 Python 3.12.2、PyTorch 2.8.0+cu128 和依赖目录。锁定 X12 评测清单 `3e20bf02e735176cd2018b3f9d681be4ceb13a6eaefc07aaf7f373cffb7f588b` 与协议 `38209ef73921d7555b4cb0ffd070eb2b008126cc901b4c4b86676b18941cf8da`。不从真实数据集重新生成输入。

- [原轨迹账本](p2_x13_account.py)逐步验证新增分支有无两种分配的实际额度、质量和搬量恒等式。以 X12 原始封存权重和文件哈希验真，不加载优化器。
- [单步复算](p2_x13_replay.py)保存两类历史。E 表示实际执行的永远是 E-Soft，在每个已存状态重新提议，各模型串行读入该历史，不把新候选喂给下步；own 直接取本模型已存提议、隐态与物理记录。全程核对实际动作、守恒、服务标签和权重。E 的共同历史不意味着不同模型的隐态一样。跨读出只计算两段提议距离。N 额外核验两个端点、按较小搬量缩放的两种动作，已执行的原动作复用原始解。D 和闭塞不做端点与等量。刺激清零只去掉 50 维新增输入中从第 33 到第 44 维的本地刺激与路径消息；差分在两次有界读出后做。保留原有物理、隐态、基本排序、两侧容量和同一额度。
- [包络最小搬量](p2_x13_floor.py)是事后增加的几何验算。对原始 N300 三组和共同 E 历史 N 组，在每个增撤侧分别构造达到闭包下界的分配，复核预算、提议区间、指定额度和实际半一范数；独立用 [线性规划](check_p2_x13_floor.py)直接优化最终份额和绝对偏移上图变量，在 100 组三元输入上共核对 600 个问题，含重合提议、原位、区间内点、零额度和满额。两项不调用平衡求解。
- [紧凑包复核](p2_x13_stats.py)校验两轮清单、所有摘要、底图、事件表与实际动作，按底图合并两种子和同图事件。95% 区间只反映底图变异，按 24 张图成簇配对有放回抽样 5,000 次，随机种子 1214。比率在每次抽样内重算，分母为零时不计该次。功率为共同达标动作对的平均对数比乘 100。

## 执行

在新目录放入四个服务端文件（协议原文及 account、replay、floor），沿用 [X12 的环境变量](P2_DUAL_PATH.md#顺序与成本定义)。原始逐管场留在实验室 `probes/`，各自指纹在 `checks/`；其余取回本地。避免覆盖已结束的封存目录。

```bash
export GENFP_X12=/mnt/data01/Zhangxuheng/bioai_micro_dual_path_20261215_tip1qq
"$PY" -B -u p2_x13_account.py
"$PY" -B -u p2_x13_replay.py
"$PY" -B -u p2_x13_floor.py
```

在工作树根目录，前者需 NumPy，后两者分别需 SciPy 与 Matplotlib。图使用微软雅黑。

```bash
python -B experiments/extensions/microvascular/p2_x13_stats.py --dest report
python -B experiments/extensions/microvascular/check_p2_x13_floor.py
python -B experiments/extensions/microvascular/plot_p2_x13.py archive/micro_motion_20261215
```

## 封存与预算

清单为 SHA-256。62 个回放块中 58 个包含额外物理候选，已逐个在服务器重读并校验。E 自回放和自身历史已有分配逐值重建，所核对的最大绝对动作差为 0。最大节点守恒残差约 `2.16e-11`，搬量恒等式最大误差约 `2.43e-17`，独立线性规划最大误差约 `3.33e-16`。

| 文件 | SHA-256 |
|---|---|
| `account/complete.json` | `0432b5b3402e13bfaa54f3ace6bc55adb97e19c175bf2156a085ca23b5b328f2` |
| `checks/complete.json` | `3cb0bf0f20d2749130acd479db460b1afd6000ba264a1c7e5aa79c435a488eca` |
| `floor/complete.json` | `499bc70a5c182c024f3bb0b464af1fb966a99b76cd9b4641b232eb835e8f87e7` |

[求解与计时](../../../results/GENFP_MICRO_MOTION_2026-12-15_COST.csv)：新做 108,000 次离线候选平衡，0 次目标伴随。按历史拆分：E 66,240，自身 41,760；按任务拆分：定流 45,360，定压 20,880，闭塞 41,760。包含 E 对 E 的等量自检。回放块计时和 938.53 秒，为四进程累计的计算与检查时间，不含输入读取、写出与独立几何验证，不是墙钟耗时或模型推理耗时。原 X12 每轨迹 16 次平衡未变。无训练更新。

## 表头

- `MOTION`：距离以占材料预算的百分数计，净位移取分段末相对 T0。差分项为百分点，`cancel` 已反号。自身历史首个达标到未达标标记为 `first_exit`，全部次数为 `exits`。共同历史中没有替代动作闭环标签。
- `CROSS`：每个量的 `state` 为共同 E 历史换策略，`history` 为同策略换回自身历史；`hidden` 与 `read` 为两种替换顺序平均。隐态表示整个上游计算的输出。
- `TRIAL`：比较 action 与 ref，`actual` 原动作，`off` 关新增分支，`zero` 清本管刺激和消息，`contrast` 只保留有界输出差，`matched` 与 `matched_e` 各自缩到相同搬量。`common` 取两动作之后都达标，不限动作前；`INTENSITY` 的 `matched_both` 另要求动作前已达标，`common` 再要求原幅两动作也过线。各表的 `*_lo/hi` 为相应的 95% 底图重采样区间。
- `ENDS/OBJECTS`：`first_drop` 是最差归一化余量相对上步严格减少超过 1e−10；目标按该段历史实际动作后余量最小的目标管选取，所有端点在该管比较。共同历史的靶管由 E 选定。图、管索引从 0 开始，动作编号从 1 开始。`forecast_s/f` 为原局部预演绝对流量，不包含上步误差输入带来的额外信息。
- `FLOOR`：按步求几何下界后求和，`fixed` 只能重排，`free` 还能任意改变额度；`PAIRED` 留出三组开放骨干在共同定流历史的全部 2,160 个动作，距离用原始份额，未乘 100。`free > common_move + 1e-12` 判定该搬量在闭包外。
