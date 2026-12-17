# U15-C1R｜冻结线性策略的历史实网压力测试

2026-12-16 · 接 [C1 指标](GENFP_U15_LINEAR_METRICS_2026-12-16.md)。本次“进入下一轮之前”的开发复核，只取 [U14 清单](../../data/GENFP_U14_GROUPS_2026-12-16.csv) 中 linear / development / historical_multiload 的已用来源，按 SHA-256 白名单登记新单工况。U14 自身不授予评分权限，其文件、隔离来源与独立确认集保持原状。禁用历史成绩选题、选模型、调参。此次不做多工况共同设计。

## 1. 看什么

1. **外部给定的负荷**。MATPOWER case14/30/57/118/300 逐例过物理门控。核对有效支路、发电机、唯一参考节点和相移。按 [makeBdc](https://matpower.org/docs/ref/matpower7.1/lib/makeBdc.html) 与 [runpf](https://matpower.org/docs/ref/matpower7.1/lib/runpf.html) 的 DC 约定用在线发电减负荷、实分流，除 baseMVA；参考节点平衡差额。零变比字段按 1，在线支路系数 $1/(x\,tap)$，同走廊并联合并。非正电抗、非零相移等无法无损映射者整例单列，不取绝对值。等效长度为合并系数倒数，除均长。独立逐支路线性方程与项目适配器起点走廊流量及复原相角均须相符（最大误差 $10^{-8}$ pu、rad）。材料指数 $\gamma\in\{0.5,1.5\}$，$d=1$ 起步，盒 [0.25,2]，预算为长度总和。读数为输运二次代价，非实际线路有功损失或 AC-OPF。
2. **最高需求单对压力**。SNDlib 26 份 XML，沿原有无向候选走廊，不补边；沿用 [地理或平面距离](../../src/sndlib.py) 和长度归一化，记录近零长度。每网仅用一个外部 OD，取最大正需求，同量按源/宿 ID 字典序，保留其原量记录。源注入归一到 1、宿接地，其余零注入。同上两材料指数。测试负荷集中时的迁移，不代表原多 OD 容量规划。东京 36 站用原地理候选与重力模型最大对，另表列为构造题。
3. **只换拓扑的控制**。所有准入图沿 [C1 原 L-power](../unification/common_domains.py) 的 0,1,2,3 节点顺序设 1,1,0,0，初解后把 1,2 改为定流、0,3 仍定势。初态流场必须一致。再在有坐标的 SNDlib 和东京沿 [U8](../unification/goal_core.py) 设横坐标两端为 0/10，其他点固定 RNG(16129000+n) 置换取前三为 9/6/3 源，第三源最近的非源非锚点为保护对象。长度和候选边不变。材料指数 1、盒 [0.2,3]，五个目标权重和保护关闭/开启（初势 +0.2，容差 $10^{-6}$）。这些边界是受控载荷，非真实温度或通信业务。三个面板不混算。

## 2. 执行前固定

- 用 U13 独立包的 shared v1 两种子，按 U11 同场重放 MD、BT 和不动起点。每方法 16 次负载平衡含起点和拒步；BT 不接受步照付。额外参考回代、方向响应、转置与离线复核分别记账。CPU FP64，归档每次材料决策、保留与末态、失败和时长。先核输入哈希与独立初解，再验 MD/BT 和冻结策略回归。
- 沿用 C1 的真实改善、共同合格成本和 2/4/6/8/11/16 前缀。先看两个种子是否均能改善、对数功率比、保护前后越限和末态退步。按来源与指数分开；SNDlib 先在同拓扑内平均种子和重复来源（norway / sun），再等权汇总 25 簇，固定 5,000 次按簇重采样；四个电网逐例列，东京单列。同图受控混合与集中注入结果若不同，优先分辨任务/边界和拓扑效应。用相同一次搬量的首步降耗作方向诊断，额外验算不得进入候选。
- 有退化如实列入，不以此数据重选主方法。复核后停，独立终考、其他域、外部训练和扩展不启动。

## 3. 执行与复核入口

本次 [评分与证据](../../results/GENFP_U15_LINEAR_STRESS_2026-12-16.md)。U14 注册表在输入端核对，策略端只收到独立导出的 [单工况物理输入](../../archive/genfp_linear_stress_20261216/inputs.json)。原包与两个权重均核 SHA。输入导出在工作树运行。实验室使用干净目录，解压 U13 发布包后加入本轮评估入口、C1 评分代码、U13 回归读取器和 U11 选择器。环境变量 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS 和 MKL_NUM_THREADS 均为 1。

~~~sh
python -B -m experiments.transfer.linear_stress_inputs inputs.json
python -B -m experiments.transfer.linear_stress_gate <U13-inputs> <U11-raw> models inputs.json gate.json
python -B -m experiments.transfer.linear_stress inputs.json models <new-output> gate.json
~~~

以下为已完成结果的复核。把同次 inputs.json 和 gate.json 与输出一起放入归档。检查完整摘要后按簇汇总，比较窗内最佳和末态；补列同簇的比值变化 $(P_{NN}/P_{MD})_{peak}/(P_{NN}/P_{MD})_{mixed}-1$ 为事后机制诊断。首步方向以同一图、同指数、两种子与两对照的最小首步实际 TV 作共同比例缩放目标。在各自方法内封存原始决策后才做，不影响交付。

~~~sh
python -B -m experiments.transfer.report_linear_stress archive/genfp_linear_stress_20261216
python -B -m experiments.transfer.plot_linear_stress
python -B -m unittest tests.test_genfp_linear_stress tests.test_genfp_linear_metrics tests.test_genfp_transfer_lock tests.test_genfp_budget tests.test_genfp_release tests.test_genfp_shared_tasks
~~~

服务器：`/mnt/data01/Zhangxuheng/bioai_linear_real_20261216_S0lAO6`。回归输入为同一磁盘个人目录下 `bioai_genfp_release_20261216_4pB88F/inputs` 和 `bioai_genfp_budget_20261216_50wWvL/raw` 中的 elec、paired 文件。未访问其他域样本。程序：[转换](../transfer/linear_stress_inputs.py) · [回归](../transfer/linear_stress_gate.py) · [同场运行](../transfer/linear_stress.py) · [汇总](../transfer/report_linear_stress.py) · [画图](../transfer/plot_linear_stress.py) · [测试](../../tests/test_genfp_linear_stress.py)。
