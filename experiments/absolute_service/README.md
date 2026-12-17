# P0 | 从超过参考策略到满足服务要求

[冻结协议](../protocols/GENFP_ABSOLUTE_SERVICE_P0_2026-12-14.md) · [结果](../../results/GENFP_ABSOLUTE_SERVICE_P0_2026-12-14.md)

本轮只更换合成水网压力目标。训练、模型和评测复用 12 月 14 日原 Sec 配对，所有脚本都在独立目录运行。原训练器和缓存只读，评测不包含真实城市。

## 复算归档（本地）

在活跃工作树根目录，Python 3.10+、NumPy。verify.py 不需要 PyTorch 或服务器连接。

```powershell
python experiments/absolute_service/verify.py archive/absolute_service_20261214 archive/sec_ppr_20261214
python experiments/absolute_service/check_dynamics.py
python -B experiments/absolute_service/check_queries.py
python -B experiments/absolute_service/hold.py --self-test
```

如需从原始记录重制 JSON 和 CSV，另建空输出目录，将其路径放在以下命令最后。原相对目标目录提供锁定的 report_sec.py 及旧表 600 个轨迹包。

```powershell
python experiments/absolute_service/summarize.py archive/absolute_service_20261214 archive/sec_ppr_20261214 OUTPUT
python experiments/absolute_service/breakdown.py archive/absolute_service_20261214 archive/sec_ppr_20261214 OUTPUT
```

- train_absolute.py 的 service 对每图每步最差用户收费。替换只限当前进程的训练器，不改原始供参、模型或评测函数。run.sh 运行 CPU/CUDA 门控、四份 CPU FP64 训练、核对 192 条更新与最后一轮封权。
- assess.py relative/absolute 分别核查两套冻结模型在训练轨迹上的新旧损失。absolute 还在旧评测的同 100 个批次上复评。原始路径与新旧评测通过文件摘要、初始状态、样本和训练批序对应。
- summarize.py 按底图对两头两种子成簇配对。rel/abs 指相对或绝对压力项，plain/sec 指当前读出或带预演读出。plain_P0 与 sec_P0 是同架构 abs 减 rel；abs_Sec 是同新目标 Sec 减 Plain。比率型差值以百分点记，耗散以双方共同达标的 kW 比取几何平均后报相对百分比。states 是 T0 到 T15 的全图达标序列，first_t、best_t、last_t 在 T1 至 T15 查找，-1 表示未达标。stop_t 为首次有效预警时的**当前状态编号**，无预警取 15，Plain 留空。
- verify.py 独立从用户水头及原提议预演重算达标、历史最佳和停止时点；核对报告、权重、协议、日志、训练原始记录和两轮轨迹包。
- check_dynamics.py 仅读公开汇总与轨迹 CSV，按 T0–15 核对出入守恒、四类互斥结果、固定预警的停止上界。对应[推导](../../docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md)。
- check_queries.py 按批摘要读取 P0 广域 Sec 的原始包，核实名单定位、边界并列与用户重排。[计数](../../results/GENFP_ABSOLUTE_SERVICE_P0_2026-12-14_QUERY.json)中 any 为找对至少一位的图步，all 为找全的图步，hits 为命中的用户步，queries 为所有入选用户步。只读复核默认不写文件。
- hold.py 的 --self-test 只用构造样例。正式 P1a 命令、输出与进入 P1b 的条件见[P1 执行协议](../protocols/GENFP_FUNCTIONAL_HOLD_P1_2026-12-14.md#3-p1a无需拟合的过程与效率核查)。不覆盖原归档。
- breakdown.py 读取已验证的两轮归档，复算广域同在 T3 达标的子集、原提议风险与修正后风险交叉表、不同交付方式的逐对耗散差。只处理已有记录，不调用模型或物理解算。

## 实验室重放

使用 lab 的新目录，放入本目录的 .py、.sh 与协议原名文件。保留以下历史路径，训练及评测都在原环境启动，运行时的工作目录由 service_gates_lab.sh 切换。不要把新文件写入旧实验或已封存的本轮目录。

- 固定环境：/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD
- 相对目标：/mnt/data01/Zhangxuheng/bioai_sec_ppr_20261214_AjBIfT
- 本轮原始目录：/mnt/data01/Zhangxuheng/bioai_p0_20261214_AbDi97

以下命令在新目录逐行执行。开训前确认可用设备，将 GPU 设为一张实际空卡供梯度核查，训练本身按历史口径使用 CPU。

```bash
bash run.sh
GPU= bash /mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh "$PWD/assess.py" relative 6
bash score.sh
bash report.sh
```

原始执行中 relative 复核与训练并行；score.sh 和 report.sh 依次等锁，检查前序产物再运行。训练可从完整轮次恢复；评测按 100 个批头检查摘要后补缺。

## P1b：已拟出动作的剩余风险

[事前口径](../protocols/GENFP_FUNCTIONAL_HOLD_P1_2026-12-14.md) · [结果](../../results/GENFP_FUNCTIONAL_HOLD_P1B_2026-12-14.md)。在工作树根目录运行下列只读校验，不加载分类器或执行训练：

~~~powershell
python -B experiments/absolute_service/verify_hold_risk.py
~~~

实验室归档 /mnt/data01/Zhangxuheng/bioai_p1b_20261214_Noyg6t。Python 3.12.2、NumPy 2.5.0、scikit-learn 1.8.0，单线程数学库、4 个拟合进程。复现实验使用新的独立根目录，保留 experiments/absolute_service 下的这四个脚本及 verify.py、check_queries.py，保留同路径原协议和只读 archive/absolute_service_20261214、archive/functional_hold_p1a_20261214。新建空 archive/functional_hold_p1b_20261214，依次运行：

~~~bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B experiments/absolute_service/risk_features.py
python -B experiments/absolute_service/fit_hold_risk.py
python -B experiments/absolute_service/score_hold_risk.py
python -B experiments/absolute_service/verify_hold_risk.py
~~~

ready.json 锁定输入、特征与校验。fitted.json 记录 40 个模型、校准/测试分数包及各折阈值。results.json 的 paired_ap 使用分种子折外 AP 的等权平均；full.ap 是合并排序的补充读数。oof.csv 的 step 是下一状态编号（1–15）；prefix 包括首次越界当步，之后不再计入首险统计。episodes.csv 的 first_cross 和 first_臂名 为首次越界和首次报警时点，0 表示无事件，eligible=0 的轨迹没有可判别动作。
