# C4-W｜无线同题对照：把找到高收益分配与消除最后的缺口分开

**[C4-F 复核](GENFP_EXTERNAL_FIDELITY_2026-12-17.md)。** 下文图预测器和精确 QP 是独立投影控制，分裂是相同冻结预测下的机制回放，两者均非作者 Πnet 的无线复现。原始分数不变。

2026-12-17 · [范围与输入](../experiments/protocols/GENFP_C4_WIRELESS_EXTERNAL_2026-12-17.md) · [投影适配预设](../experiments/protocols/GENFP_C4_WIRELESS_PROJECTION_2026-12-17.md) · [原 D3](GENFP_C3_DELAYED_2026-12-17.md)

**本轮判断。** D3 更常直接找到整图合格解，WMMSE-ADMM 冷启动原输出的全分布平均速率更高。给两者同一个末次投影后，双种子平均速率很接近，但 D3 只在 78/231 张图上更好。保留“跨步转交有额外价值”的同权重证据；下一步应验证同步协作能否减少对最后一次投影的依赖，同时提高普通样本的效率。CDU 尚缺同图结果。

## 1. 数据与方法

共用 C3 的 2,000 m 原题复建开发批。1,024 / 128 / 512 张信道按矩阵指纹互不相交，可行数 473 / 69 / 231。100 对收发端，前 50 个最低速率 1.5 bit/s/Hz，硬判定容差 $10^{-8}$。512 图不补抽，281 图无解。训练不使用开发评估图，原 D2/D3 不重训；该批已用于前期分析，不当作新盲测。

- **D2/D3。** 读取已签名的两种子功率轨迹，按同一 FP64 评分器复算。D2 175 / 168、D3 201 / 196，均复现。满功率 T0 已付费，T15 共 16 个点。
- **WMMSE-ADMM。** 从 [CDU 固定源码](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/core/wmmse_qos_admm.py)读取原函数，数值运算不改，额外记录完整外迭代边界。按[作者评估入口](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/compute_study.py)取冷启动（幅度半满，功率 0.25）、30 次 ADMM、40 次二分，最长 50 次 BCD。将接收端行、发射端列的归一化矩阵还原为瓦与物理增益，20 MHz、0 dBm。原返回 FP32 使 1 mW 换算后最多超过单位盒 $4.75\times10^{-8}$，仅在表示上限截回 1。8 张验证图的前两次与原函数独立运行输出逐项相等。第 16 份核验对应 BCD15，另报 BCD50。
- **独立图预测 + 精确 QP。** 训练一份一次输出的共享消息传递预测器（3,649 参数，种子 0/1 各 24 轮、120 次更新），仅使用各自可行分区。欧氏投影用 quadprog 0.1.14 和活跃面隐式导数，无最优解标签。另用相同冻结预测回放分裂迭代，分开报告。它是投影原理的独立适配，不是作者预训练模型或原库训练结果。训练前方向导数最大误差 $4.83\times10^{-8}$；评估两种子 KKT 残差各项最大 $2.21\times10^{-12}$。无解行没有硬投影点。

## 2. 同图成绩

全批原输出为人均速率及每个受保护者平均正缺口。硬交付为可行组 231 张上，已核验点中能否找到**全部 50 人**合格的配置。在固定分母上再要求合格配置的人均速率达到指定门槛。原输出与最佳交付不混算。

| 方法 | 付费点 | 全 512 速率 / 缺口 | 末态合格 | 可交付 | 合格且 ≥3.00 | 合格且 ≥3.25 |
|---|---:|---:|---:|---:|---:|---:|
| D2 | 16 | 3.03369 / 0.018212（种子均值） | 175 / 168 | 175 / 168 | 140 / 144 | 89 / 94 |
| D3-0 | 16 | 2.96122 / 0.016209 | 201 | 201 | 158 | 98 |
| D3-1 | 16 | 3.01123 / 0.016360 | 196 | 196 | 166 | 107 |
| WMMSE-ADMM | 16 | 3.20810 / 0.027575 | 0 | 1 | 1 | 1 |
| WMMSE-ADMM | 51 | 3.16414 / 0.019902 | 1 | 3 | 3 | 2 |
| 一次预测，未投影 | 1 | 仅可行组 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 常数 0.5 + QP 投影 | 1 | 仅可行组 | 231 | 231 | 100 | 30 |
| 图预测器 + 精确 QP | 1 | 仅可行组 | 231 / 231 | 231 / 231 | 140 / 138 | 69 / 66 |

**质量取舍。** 图预测器 + 精确 QP在 231 图上平均 3.05741 / 3.05475，高于同一投影的常数预测 2.90139。D3 少交付 30 / 35 图，但在双方都交付的 201 / 196 图上分别达到 3.21292 / 3.24578，投影预测为 3.13121 / 3.13468，D3 胜 191 / 194 图。按 7 份核验，D3 仅达标 69 / 68；8 份是 113 / 107。不能按最终质量宣称各预算均领先。3.00 和 3.25 是描述性曲线切点，非为本轮预设的胜出条件。

**为什么 WMMSE 很少整图达标？** 它在 BCD2 已有全批 3.18839 / 0.05544，达到[论文表 III](https://arxiv.org/pdf/2601.17274v3#page=13)采用的平均速率与平均缺口目标，但整图服务要求不同。BCD15 在可行组的用户平均缺口只有 0.00637，逐图最差用户缺口中位却有 0.06629；放宽到 0.01 也只有 56/231 张末态合格。BCD50 最差用户缺口中位降至 0.00488。不能归因于严格容差下的尾数误差，也不能由此推断方法没有高收益解。

**为什么投影要分开报？** 同一个训练好的预测器换成归一化余量的分裂回放，100 次仅 3 / 2 张合格，400 次 11 / 10 张；400 次分别仅 12 / 12 张满足功率盒，离 QP 结果的逐图最大坐标差中位为 0.135 / 0.155。该结果限于本次有限迭代实现与缩放，不能用精确 QP 的达标率替代分裂结果，也不代表 Πnet 原版在其论文数据上的表现。

[原输出与分组](../archive/genfp_c4_wireless_external_20261217/native.csv) · [预算与达成](../archive/genfp_c4_wireless_external_20261217/returns.csv) · [共同合格配对](../archive/genfp_c4_wireless_external_20261217/matches.csv) · [逐例交付位置](../archive/genfp_c4_wireless_external_20261217/records.csv) · [投影检查](../archive/genfp_c4_wireless_external_20261217/projection_check.csv) · [缺口分层](../archive/genfp_c4_wireless_external_20261217/shortfall.csv)

## 3. 追加机制检查：同一投影还剩多少差距？

看到上述结果后追加，未重训。只用 231 张可行图。各自保留前 15 份已核验候选，第 15 份（T14 / BCD14）做同一欧氏 QP 投影，第 16 份只核验该投影，返回历史最佳。没有取原 16 步结果再赠送投影；但投影是额外数值计算，且可能增功率，不属于 D3 原动作域。

| 方法 | 投影前当步达标 | 投影后 | 平均修正 L1 | 最佳交付速率 |
|---|---:|---:|---:|---:|
| WMMSE-ADMM + QP | 0 | 231 | 1.530 | 3.17016 |
| D2 + QP | 174 / 166 | 231 / 231 | 0.329 / 0.356 | 3.14026 / 3.16741 |
| D3 + QP | 199 / 193 | 231 / 231 | 0.154 / 0.185 | 3.15525 / 3.18243 |

按图先平均种子，再重抽底图 5,000 次。D3 + QP 对 WMMSE-ADMM + QP 的人均速率差为 **−0.00132**，95% 区间 [−0.01220, +0.01050]，中位差 −0.02493，逐图胜 78/231。两个种子的均值差分别 −0.01491、+0.01227。不能据此称稳定胜过数值法。

**均值掩盖了两种情况。** 按 D3 在 T14 自身是否达标做事后分组：原本已合格的 199 / 193 张，修复后相对数值法平均差 −0.04136 / −0.01365；原本未达标的 32 / 38 张差 +0.14958 / +0.14393，胜 28 / 34 张。分组依赖 D3，不能当成独立的难度标签。说明只追最后几例达标还不够，也要看已合格图上有没有继续提效的余地。

**转交是否只是在帮投影？** 对相同权重 D2 + QP，D3 + QP 多 +0.01501 [0.01191, 0.01846]，胜 178/231，修正量也更小。原受限动作域下，跨步请求的价值独立于最终是否允许相同投影；同步释放开放后仍需重新验证。

[修复汇总](../archive/genfp_c4_wireless_external_20261217/repair.csv) · [逐种子配对](../archive/genfp_c4_wireless_external_20261217/repair_pairs.csv) · [逐图数组](../archive/genfp_c4_wireless_external_20261217/repair_audit.npz)

## 4. 资产与成本

[CDU 作者仓库](https://github.com/SMRhadou/CDU)主分支固定为 `09d5943f834cb029c1e8e3964ff355411e0ed66f`。Git 历史文件名、当前完整树、[发布页](https://github.com/SMRhadou/CDU/releases)、公开标签、本工作区和实验室本人两个数据目录中，未找到成套 `primal_model.pt`、`dual_model.pt`、`args.json` 或指定的原测试缓存。公开训练代码可以用，原始权重与测试批尚未取得。论文表 III 的 0.97 ms / 5.81 ms 不作本机质量对照。

[CDU CPU 体检](../experiments/coordination/wireless_cdu_preflight.py)仅用训练信道。兼容处理：绕过绘图导入，原 scatter 二进制不兼容，改用 PyG 同义 mean；对一一配对检查值和导数。作者速率与统一评分误差最大 $4.91\times10^{-8}$。单线程原 256 图对偶批第一次更新 173.72 s，参数确有变化，进程驻留曾约 31 GiB。第二次更新期间人工止损，未完成多次中位数与原始网络计时。按首批数量级乘 16,000 次对偶更新约 772 CPU 小时，不是 GPU 外推或完整训练实测。8 张 GPU 巡检均繁忙。优先索取成套发布资产或另做空闲 GPU 小批准入，不把简化训练命名为原 CDU。

**本机计时抽查。** 同 8 张可行图、CPU 单线程、预热 1 次取 3 次中位，输入已载入，含最后一次速率，不含离线汇总。D3-0 15 步 5.61 ms/图；一次预测 + QP 种子 0 为 3.83 ms/图；作者 WMMSE-ADMM 15 次 BCD 1,935.25 ms/图。小批 CPU 数字不可代替 GPU 吞吐。WMMSE-ADMM 每轮 30 次 ADMM，每次 40 次二分，15 轮共 450 次和 18,000 次；另计初态与输出。D3 每次更新一列条件响应及一列服务转置、一列效率转置，另有原状态信道评价，15 步含起点共 16 个真实速率点。投影网络两层各有正反向消息聚合，另做一次 100 变量、250 条不等式 QP，评估最多 91 次求解器迭代。两种子训练分别 56.93 / 58.33 s。WMMSE 512 图至 BCD50 用 12 个单线程 CPU 进程，墙钟 327.61 s。

## 5. 复核与接续

实验室 `/mnt/data01/Zhangxuheng/bioai_c4w_20261217_5qfZ5P`；只读 C3 原始输入见[指纹与评分](../experiments/coordination/wireless_external.py)。官方固定 Git 对象的 `wireless/` 放在本次运行目录 `_tmp/c4w_cdu_author/wireless/`，未纳入项目源码。服务器 Python 3.12.2、torch 2.8.0，单线程 BLAS。归档不依赖作者源码即可核对汇总。

~~~text
# 本地，核对哈希与逐图配对
python -B -m experiments.coordination.verify_wireless_external
python -B -m unittest discover -s tests -p "test_genfp_c*.py"
# 服务器，仅在新目录重建时执行；投影程序需 quadprog 0.1.14
python -B -m experiments.coordination.wireless_external
python -B -m experiments.coordination.wireless_admm
python -B -m experiments.coordination.wireless_pinet fit
python -B -m experiments.coordination.wireless_compare
python -B -m experiments.coordination.wireless_repair_audit
python -B -m experiments.coordination.wireless_compare --reuse
python -B -m experiments.coordination.wireless_external_timing
~~~

[数值基线与逐步核验](../experiments/coordination/wireless_admm.py) · [投影训练](../experiments/coordination/wireless_pinet.py) · [共同评分](../experiments/coordination/wireless_compare.py) · [统一修复](../experiments/coordination/wireless_repair_audit.py) · [计时](../archive/genfp_c4_wireless_external_20261217/cpu.json) · [原始产物清单](../archive/genfp_c4_wireless_external_20261217/manifest.json) · [复核](../experiments/coordination/verify_wireless_external.py) · [单测](../tests/test_genfp_c4_wireless.py)
