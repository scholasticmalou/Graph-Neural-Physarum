# P2 微血管三阶段配对 | 复现与成本

[事前协议](../../protocols/GENFP_MICRO_P2_TRAIN_2026-12-14.md) · [执行报告](../../../results/GENFP_MICRO_P2_TRAIN_2026-12-14.md) · [前检与定理](P2_PRECHECK.md)

## 封存位置

- lab 主目录 /mnt/data01/Zhangxuheng/bioai_p2_train_20261214_E1nz0M。沿用 /mnt/data01/Zhangxuheng/bioai_micro_o_20261214_Fnb3zb 的纯物理、合成切分与旧 O 脚本，沿用 /mnt/data01/Zhangxuheng/bioai_p2audit_20261214_ZjvDrH 的 p2_check.py。原始检查点和切分未写入。
- 本地 archive/micro_p2_train_20261214 保留训练清单、E24、原始日志、评测分片、真实封存和合成图布局。中间轮与优化器状态在 lab 保留。报告选用 sealed（最终汇总）、analysis（追加分解）、released（核验和真实表）。汇总历史中途首次合并时发现旧 Unit 的新增失灌数记 T1–15，不含 T0，已统一在 T0 补零；T0 本身已有的缺口仍如实保留。后续修正了导出计数的 NumPy 整数类型；均未重训、重评。
- weights.tar.gz SHA256 ef52097936448c34b3e08b6b7a158eb31c79df46216c5caf59ac4f6375720915；synthetic.tar 4dddda0fc6ae7fe87dd2b320d9a4f9c29359cadca9e6b00af63f2f026d714c78；anatomy.tar.gz 8394a6b59591209ce6bcd5881736795f2d725468dd5b2841a9c0dc9445b91adb。geometry.npz 为追加的合成坐标索引、连接、目标线与材料边界，由 p2_layout.py 输出。实际运行环境为实验室 Python 3.12.2，PyTorch 2.8.0+cu128。
- 三阶段清单依次为 9cf024169f0d5b61d6771fe969d84d09ce69977f755e3074b2cbb1308ded1296、9793cba3d2bc27937551de9ed0a0a8aca233ac3432bbb87d7f448bead491fa1d、3301347b78d625c775a2ae964c5ab2bc2c5289b7c129bd28d9d5e44dd22f7db2。各自记录主干和完整初值、终点、批序、求解与时间。所有新臂双种子固定 E24；原验证封权 O 与旧 E24 不混为一组。

## 入口

首选下面的只读本地复核，不再打开真实样本。脚本仅需 Python 3.11+ 和 NumPy。为避免覆盖，请另选新输出目录。p2_results.py 重算主表并复核训练；p2_attribution.py 对存量合成轨迹分解；p2_mixed.py 为合成图额外 680 次离线平衡；p2_recheck.py 从状态表独立重算并导出真实明细。

~~~powershell
$p = "experiments/extensions/microvascular"
$r = "archive/micro_p2_train_20261214"
python -B "$p/p2_results.py" $r "$r/check_main"
python -B "$p/p2_attribution.py" $r "$r/check_post"
python -B "$p/p2_mixed.py" $r "$r/check_post"
python -B "$p/p2_recheck.py" $r "$r/check_main" "$r/check_post" "$r/check_records"
python -B "$p/p2_check_same.py" $r "$r/check_main" "$r/check_records"
& "D:\Anaconda\Scripts\conda.exe" run --no-capture-output -n paper-figures python -B "$p/plot_p2.py" "$r/check_main/steps.csv" "$r/check_records/figure"
~~~

原始运行顺序如下，仅供复现。独立实验室目录 R 放入 p2_policy.py、p2_fit.py、p2_queue.sh、p2_assess.py、p2_certify.py、p2_layout.py、原名协议和前检的 GENFP_MICRO_P2_PRECHECK_2026-12-14_GRAD.csv。训练入口先核验旧封权、实现、损失尺度和训练域事件。恢复按完整轮，队列逐阶段核对后才继续。合成验收检查通过之前真实入口拒绝执行。**本轮已完成真实测试，禁止用此命令反复调参。**

~~~bash
R="$PWD"
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
GPU= bash "$runner" "$R/p2_policy.py"
GPU= bash "$runner" "$R/p2_fit.py" gate cpu
GPU=2 bash "$runner" "$R/p2_fit.py" gate cuda
bash "$R/p2_queue.sh"
GPU= bash "$runner" "$R/p2_assess.py" synthetic
GPU= bash "$runner" "$R/p2_certify.py" synthetic
# Below: one-time approved archive generation only.
GPU= bash "$runner" "$R/p2_assess.py" anatomy
GPU= bash "$runner" "$R/p2_certify.py" real
GPU= bash "$runner" "$R/p2_layout.py"
# Post hoc, synthetic only, using saved states. Requires p2_same_state.py.
GPU= bash "$runner" "$R/p2_same_state.py"
~~~

## 成本与核验

- 所有神经执行都沿用 15 个动作、16 个状态平衡（包括 T0 和终态），无测试期目标梯度或试探。给定材料后黏度按直径确定，每个样本每次平衡都按一个完整线性系统计数。Unit 历史规则包含终态，共 16 个状态及 16 次梯度。
- 训练事件预检 927 个系统；门控 CPU、CUDA 各 588。两端对同一方向的额外读出导数分别为 −15.59414872，有限差分 −15.59414800。原始训练 14 × 192 × 8 × 16 = 344,064 个系统。每次更新一次优化器反传；B/C 在指定四轮还读取两项损失的两侧读出 VJP（每次四个，共 1,280 次），重用已有轨迹，不新增平衡。训练一任务约 100–131 秒，单线程 CPU FP64 并发，非单请求延迟。
- 从 train/val/ID/OOD/等压的几何连接与长度构造底图键检验拆分。合成初态 D/N/M 一致性核对 84×3=252；合成神经轨迹（含 O、验证和清零诊断）106,080；两种首步候选互换 3,696；新增 Unit 实际 188×16=3,008，另引 D 及原事件的 143 条历史 Unit。换锚只重读头，不执行新候选。实际跑出的最大合成质量残差 1.82e−11 nl/min 以下。
- 真实解剖对齐复核两次，原始/已对齐各一次，10 份冻结交付 ×16=160。另引原 O 两种子、Unit 和不动四份旧结果。最大真实质量残差 ≤1.03e−10 nl/min。[耗时与分项求解](../../../results/GENFP_MICRO_P2_TRAIN_2026-12-14_TIMES.csv)含正式神经轨迹执行时间（不含导出、读数重组及外部交叉核验）。真实 15 步含终态单次序列 1.16–2.10 秒，非时限实验。
- 合成追加分解在本地用归档场计算，完整线性系统 40 张初态 + 40×4 个条件×2 种子×2 时点 = 680。无新增神经回放，未使用真实网。审计程序 p2_certify.py 不求新解，直接用材料重建物性与平衡关系、原目标和服务状态。
- 后续同状态归因 p2_same_state.py 只重放 contrast 与 damage_cond 的合成主组与原始闭塞组。使用归档物理场，逐拍按原历史写 GRU，核对 9,540 个实际动作的最大份额差为 0。每步额外一次完整共享候选、一次较大位移缩至共同搬量后的候选，较小者复用已解状态，合计 19,080 个完整线性系统。额外计算单列，不计入训练或部署。same_state.tar.gz 和本地 audit/same_check.json 记录复算；p2_check_same.py 匹配所有真实图步编号（合成数据），并核验配对及半径不变侧。

## 数据字典

主 JSON 的 scores 以“切分/边界/方法/种子”索引，main=ID+OOD，events=原 47+32，等压独立列出；paired 按右减左，单位为百分点、共同成功功率相对变化百分比或缺口原始单位；unit_pairs 的顺序为首步双赢、终态双赢、终态双达标。Unit 的 −1 是固定参照，不是第三个训练种子。O 是原历史选轮，legacy 是原目标 E24。配对表 D_N 表示 D 提出的首步材料放到 N 实际解算，N_D 反之。零化只禁用条件修正项，不改共享权重及原边界位。

训练诊断 mean、diff 是两边读出梯度半和/半差的范数；branch 为新增线性读出实际梯度范数。保持分析 stops 标记曾达标但终态失守，extra_avg 是实际损失减去最后一次达标后不动的反事实损失，负值才是原目标偏好失守。在 held-out 组检查这一量只作事后解释。原合成轨迹 states 从 T0 到 T15，首达包含 T0。完整网的 win 比初始功率；闭塞首先看 ok，不能以相对受损功率降低替代灌注恢复。
