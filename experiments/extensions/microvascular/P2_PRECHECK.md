# P2 冻结核查复现

[协议](../../protocols/GENFP_MICRO_P2_PRECHECK_2026-12-14.md) · [报告](../../../results/GENFP_MICRO_P2_PRECHECK_2026-12-14.md) · [微血管 O 原封存](../../../results/GENFP_MICRO_O_2026-12-14.md)

**范围。** train_64 的完整图 D/N。原合成包作为整体反序列化，只向实验提供 train_64；不导入或求解真实解剖图，不取事件或测试字段评分。0、1 是训练种子，不是两个额外数据集。没有优化器。

**入口。** lab 的只读来源 /mnt/data01/Zhangxuheng/bioai_micro_o_20261214_Fnb3zb，封权 SHA256 92b7c246796f4ea6ece931ae2a91c449177145bf56612e25e30801d05979cacd。只读源码、整包、首轮顺序和各冻结点记录在 check_cpu.json 与两份分片清单中。原始核查目录 /mnt/data01/Zhangxuheng/bioai_p2audit_20261214_ZjvDrH。Python 3.12.2，PyTorch 2.8.0+cu128。复现另建空目录 R，仅复制 p2_check.py、p2_frozen.py、p2_gradients.py、p2_cancellation.py 和原名核查协议，先核对 CPU/CUDA 门控。正式核查使用 CPU FP64 单线程、八进程，避免将 CUDA 与 CPU 结果混作重复。

~~~bash
R="$PWD"
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
GPU= bash "$runner" "$R/p2_check.py" cpu
GPU=2 bash "$runner" "$R/p2_check.py" cuda
GPU= bash "$runner" "$R/p2_check.py" verify
GPU= bash "$runner" "$R/p2_gradients.py"
GPU= bash "$runner" "$R/p2_frozen.py"
GPU= bash "$runner" "$R/p2_cancellation.py"
~~~

p2_gradients.py 和 p2_frozen.py 相互独立。后者的首字母是给 MicroO 的边界掩码，次字母是实际线性平衡控制；DD/NN 为自然读数。每个分片含 8 图、16 个状态、15 次决策的流量、压力、材料、功率、缺口、原始动作、逐边隐态、T0 中间层差及 T1 切换控制掩码的只读分数。E12 等阶段是历史 D 训练快照，sealed 是原验证封权。p2_cancellation.py 是追加诊断，仅分解相同效率梯度及检查反向可行见证、换锚不变性，没有将反向见证写入主策略。

**成本。** 按单图一次完整线性平衡，不用批调用数代替。四格共同 T0 128 次，独立 N 核查四个锚 512 次，T1–15 共 4×128×15=7,680 次，合计 8,320。初始候选的两侧执行就是每行的两列 T1，未再次计费。T1 只读切换掩码不执行候选。梯度核查 80 批×2×16×8=20,480 次；分模块复核 48 批×2×16×8=12,288；反向与锚点复核 16 批×6×8=768。正式和诊断共 41,856 次，原始分片记录墙钟，分别约 3.6、25.9、7.8 秒（最后两项同一进程池计时）。另外 CPU、CUDA 每端均先测随机方向，后以共同确定性方向重新核验，门控 4×136=544 次。服务数值导数另在门控内临时提高阈值以触发非零梯度，该样例不进入正式训练图统计。全部求解都在给定直径后计算黏度与线性平衡。

**本地复核。** 在工作树下，源归档 archive/micro_p2_precheck_20261214，grad.tar.gz、p2runs.tar、detail.tar.gz 已解包；本轮 report 保存主表，verified 保存追加的独立交叉功检查。以下两个脚本只依赖 NumPy，输出到新目录，不写入源分片。后者独立从 P、Q 和管径份额重算 8,192 个存储状态的功率、质量约束、灌注、投影与候选交叉功，检查层梯度平方分解。

~~~powershell
python -B experiments/extensions/microvascular/p2_report.py archive/micro_p2_precheck_20261214 archive/micro_p2_precheck_20261214/recomputed
python -B experiments/extensions/microvascular/p2_verify.py archive/micro_p2_precheck_20261214 archive/micro_p2_precheck_20261214/recomputed
~~~

**字段。** 结果目录的 PATHS、PAIRS、ZONES、GRAD 分别对应 paths.csv、pairs.csv、zones.csv、grad.csv；CHECK、MIRROR、WORK 对应 check.json、mirror.csv、work.csv。nW 是功率；p1、p15 是相对起点的比值，非百分比。far2 和 far3 分别为距节点集 ≥2 和 ≥3 的嵌套集合。R 为全部四端，changed 为三处改变。score 与 hidden 判别用 1e−10，投影份额用 1e−12，对数比用 1e−9；所有计数都保留种子。角度或余弦分母为零时留空。average 行只合成梯度，不把 D/N 状态平均成虚拟交付。
