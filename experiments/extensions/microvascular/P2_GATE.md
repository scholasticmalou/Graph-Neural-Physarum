# P2-G | 单骨架逐边门复现与成本

[冻结协议](../../protocols/GENFP_MICRO_GATE_2026-12-15.md) · [结果](../../../results/GENFP_MICRO_GATE_2026-12-15.md) · [统计](../../../results/GENFP_MICRO_GATE_2026-12-15.json) · [复核](../../../results/GENFP_MICRO_GATE_2026-12-15_CHECK.json) · [耗时](../../../results/GENFP_MICRO_GATE_2026-12-15_TIMES.csv)

## 文件来源

- 本轮 lab：/mnt/data01/Zhangxuheng/bioai_micro_gate_20261215_zG0kiG。只在该独立目录运行。Python 3.12.2，PyTorch 2.8.0+cu128，FP64。门控用 CPU 和 CUDA 3，四项训练沿用历史单线程 CPU 并发，合成评测用 8 个单线程进程。继承[上一阶段](P2_TRAIN.md)的环境、物理求解器、192 批计划、训练域 188 个事件与合成留出切分。固定主体损失、优化器、训练初值和 E24。未训练标量门。
- 前序目录同级 bioai_p2_train_20261214_E1nz0M；沿用其 p2_policy.py、p2_fit.py、p2_assess.py 与 p2_certify.py。P2-G 只调用合成输入、轨迹和核验函数。训练不读取留出样本做更新；评测逐点匹配旧对照的几何键、事件、初态材料、导通、压力、流量、功率及缺口。旧 joint、contrast、damage、damage_cond 和 Unit 为归档读数。
- 实验室与本地 archive/micro_gate_20261215 的 bundle.tar.gz SHA-256 为 d35d28b97c5629c9b6909e14bdb4a0a1818c5fc790f97d9861144ff482d39e54。含原样训练脚本、只读协议、环境核验、日志、E24、24 个分片和两份清单。中途优化器状态留在 lab。sealed.json 哈希 f889385103b32aadc55bde940e3d3847e8db63033d95247980bec6212f7d87ca；synthetic.json 哈希 9948dd2806645789f1a0f74dab2309aba4f8e45100b7ca054c23afdf46f7f807。各 E24 哈希、训练用时与门梯度记录见统计文件 training.stats。

## 本地只读复算

依赖 Python 3.11+、NumPy。由活跃工作树根目录运行，三个输出目录须为新路径。原结果使用 seal、checked、release。下列命令不执行训练或平衡求解。

~~~powershell
$p = "experiments/extensions/microvascular"
$r = "archive/micro_gate_20261215"
$old = "archive/micro_p2_train_20261214"
python -B "$p/p2_gate_stats.py" $r "$r/recalc" $old
python -B "$p/p2_gate_check.py" $r "$r/recheck" $old "$r/recalc"
python -B "$p/p2_gate_publish.py" "$r/recalc" "$r/recheck" "$r/republish"
$f = "$r/republish/GENFP_MICRO_GATE_2026-12-15"
& "D:\Anaconda\Scripts\conda.exe" run --no-capture-output -n paper-figures python -B "$p/plot_p2_gate.py" $f ($f + "_FIG")
~~~

拟复现原始计算时，新建同级目录放入 p2_gate_fit.py、p2_gate_queue.sh、p2_gate_eval.py 和冻结协议原文件。需要上面的只读父级依赖。以下是运行顺序，已封存目录不应重复运行。

~~~bash
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
DEVICE=3 bash p2_gate_queue.sh
GPU= bash "$runner" "$PWD/p2_gate_eval.py"
~~~

## 账本和核验

- CPU、CUDA 各 592 次完整线性平衡。核对 15 个隐态写入、初始轨迹相等、边向和边序、填充和盒约束、两侧项梯度、激活后门方向有限差分。CPU 两个方向导数 0.00332262230、0.00373431689，有限差分 0.00332262253、0.00373431686；CUDA 对应误差低于 1e−9。门控测试中的非零参数只用于微分检验，不写入训练权重。
- 每任务 192 批 × 8 图 × 16 状态 = 24,576 个完整线性系统。四次训练共 98,304 个系统，768 次优化器更新。四个记录轮每批额外读取 4 次读出梯度，共 512 个 VJP，复用该批前向。单任务累计 130.6–140.2 秒。含损伤臂每种子 1,536 条训练轨迹中 768 条有闭塞。
- 合成起点核查 84 × 3 = 252 个系统。新权重正式 4 × (84 × 3 + 79) = 1,324 条轨迹，共 21,184 个系统。84 包含验证 20、ID 24、OOD 16、等压组 24。部署每图 15 次神经决策，T0–T15 共 16 次平衡，不调用目标梯度。N 额外换三个锚的只读检查不额外求解。两侧首步互换 672 个系统，离线均值门与关条件项两种干预 1,324 × 15 × 2 = 39,720 个系统，各自仅从已执行状态出发，均不进入部署或训练。
- 合成评测共 24 片，含写盘及复核墙钟 5.89 秒。并行任务批耗时累加，正式轨迹约 23.57 秒，含采集开销；替换干预约 7.60 秒。前者不同于单请求延迟。原始轨迹独立重建流变、压力、守恒、功率与缺口，最大守恒残差 1.68e−11 nl/min 以下。重投影复现全部已执行分配，PyTorch 最大误差 0；用 NumPy 在乘性尺度上独立求公共水位，对主组和闭塞的 11,940 个动作复算的最大份额差为 1.11e−16。
- 合并后共有 4,303 条轨迹、68,848 个状态记录，含历史参照；1,008 个 D/N 对与 19,860 个新门图步。配对统计的重采样种子 1214。统计表 pair 的 own1、own15 额外要求两侧均降耗，both1、both15 只要求两侧均服务达标。M 与闭塞不混入 D/N 成对统计。DEPTH 的 both_D、both_N 表示两侧同时进入同一交集。held 为无中断的首达后保持，事件 ever 为曾恢复，二者不可互换。
- 详细文件：seal/traces.csv 含每步每图三种候选的功率、缺口、方向与搬量；checked/effects.csv 记录幅度分解及投影后的差额，checked/remote.csv 与 checked/tails.csv 对应远端相对份额与最后达标点冻结。CHECK.json 的 scaled100 统一把原数值乘 100；涉及开度或预算份额时是百分点。GATES 表的 near、spare 仅对同时有脆弱和富余目标的图步取组均值。ACUTE 表的 material_diff 是两组每管平均份额变化之差，fragile_mass 才是脆弱目标的合计变化。D/N 首步反向采用实际投影位移余弦为负；绝对份额差不等于管对相对次序。
