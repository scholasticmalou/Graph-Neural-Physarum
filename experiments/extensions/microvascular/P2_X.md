# P2-X | 冻结材料交换的复现和成本

[事前协议](../../protocols/GENFP_MICRO_EXCHANGE_2026-12-15.md) · [研究报告](../../../results/GENFP_MICRO_EXCHANGE_2026-12-15.md) · [分项成本](../../../results/GENFP_MICRO_EXCHANGE_2026-12-15_COSTS.csv) · [独立重建](../../../results/GENFP_MICRO_EXCHANGE_2026-12-15_CAUSAL.json)

## 路径与冻结对象

- 本轮 lab 独立目录 /mnt/data01/Zhangxuheng/bioai_micro_exchange_20261215_O8Htop。运行环境为原 Python 3.12.2、PyTorch 2.8.0+cu128、FP64，正式 CPU 单线程子进程 ×8。与 [P2-G](P2_GATE.md) 冻结目录、[P2](P2_TRAIN.md) 同级。代码只取无损及持续闭塞的合成组。没有训练、真实图入口或 CDU 复现。
- CPU 与 CUDA 1 都通过门控并逐元素互查。代码、协议、旧封权、原分片引用记录在 finished.json 与每个新分片的 meta 中。P2-G 清单 f889385103b32aadc55bde940e3d3847e8db63033d95247980bec6212f7d87ca，合成归档 9948dd2806645789f1a0f74dab2309aba4f8e45100b7ca054c23afdf46f7f807。实验室 finished.json 为 fde3eda76010330b560bc95cacd432a03eb868c96cce8fb8c0daf2ad3b80bb14，协议为 79753c420fe2ef250cd64c14d895b25857fc78f1e53be290fa2f911012a471de。
- 20 个完整分片、原训练权重哈希引用、测试与运行记录已取回 archive/micro_exchange_20261215。archive.tar 两端 SHA-256 均为 07c204643a7adec78b49c799c88dcec4dcd38d34405aecb5508902b6174f06c5。analysis 是本地合并结果，release 是发布文件。旧权重和历史原始数组不改动、不再训练。

## 只读复核

在活跃工作树执行。下列命令先检查归档哈希，再从原数组复算所有汇总；使用新输出目录，避免覆盖已发布文件。先将本轮的 finished.json、运行源文件、协议、两份 gate 及 runs 目录从 archive.tar 解到复算目录；无需再次连接实验室。P2-G 的 seal、scores 和 P2 的 geometry.npz 保持原样。

~~~powershell
$p = "experiments/extensions/microvascular"
$root = "archive/micro_exchange_20261215"
$g = "archive/micro_gate_20261215"
$prev = "archive/micro_p2_train_20261214"
$r = "$root/replay"
New-Item -ItemType Directory -Path $r
tar -xf "$root/archive.tar" -C $r
python -B "$p/p2_x_stats.py" $r "$r/analysis" $g
python -B "$p/p2_x_evidence.py" $r "$r/release" $g
$f = "$r/release/GENFP_MICRO_EXCHANGE_2026-12-15"
python -B "$p/p2_x_verify.py" $r $prev ($f + "_CAUSAL.json")
& "D:\Anaconda\Scripts\conda.exe" run --no-capture-output -n paper-figures python -B "$p/plot_p2_x.py" $f
~~~

原执行顺序（在含 p2_x_core.py、p2_x_exchange.py、p2_x_run.py、同名冻结协议的实验室独立目录，沿用同级只读依赖）：

~~~bash
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
GPU= bash "$runner" "$PWD/p2_x_core.py" cpu
GPU=1 bash "$runner" "$PWD/p2_x_core.py" cuda
GPU= bash "$runner" "$PWD/p2_x_core.py" check
GPU= bash "$runner" "$PWD/p2_x_run.py"
~~~

## 实际计量

- 旧 F 的 1,084 条轨迹复用 P2-G。新闭环：每法 4 份冻结权重 × (64 张完整图 × D/N/M + 79 个原闭塞) = 1,084 条。四法共 4,336 条，合并 F 后 5,420 条、86,720 个状态。每图 15 个动作，T0 与交付终态均计平衡。
- S、H、R 各 17,344 次完整平衡；X 另查两端各 15 次，合计 49,864 次平衡、16,260 个响应右端。各方法批时长累计 S 20.32 s、H 20.31 s、R 24.84 s、X 27.52 s。并行作业不以总和替代墙钟。R 和 H 的完整求解次数相同；R 仍需候选本构、两次正向和一次转置的稀疏局部响应以及两侧排序。每次响应为两轮对角更新的合并式，端点本构和有限传递为线性复杂度，排序为 O(E log E)。
- 原轨迹同状态干预不含等压附组：4 × (40 × 3 + 79) × 15 = 11,940 个图步。每步复用 F，另解 S、H、R、X、反向半量和三组等搬量的大侧缩后候选。合计 95,520 次平衡及 11,940 个响应右端。总计正式闭环与单步 197,416 次平衡 + 28,200 次响应 = 225,616 个系统。另计初态同源核验 252 个系统（含历史验证组的初始化，无验证选模）。两端最终门控各 76 平衡、24 响应和 2 个极简反例右端。
- 运行历史：初版连通性检查使用 CUDA 不支持的布尔归约，改为整数累计后两端重测。首批回放导出遗漏历史状态的耗散字段（run.log），未产出任何有效分片。补上由流量和压差重建、与归档逐拍核对后，run2.log 一次完成全部 20 片。前次调试试算不纳入成功运行账本。本地汇总复核中，独立索引曾漏掉 split，引起事件与完整图重号；补键后逐条匹配，原分片未变化。
- 复核：逐项校验原始 F、原条件清零的损失与搬量、盒及预算、等采纳量与等搬量。复用 p2_certify.validate 由已执行材料重建本构、定压端、守恒、耗散、服务线与原目标。最大流量残差 1.84e−11 nl/min 量级。同状态最弱目标贡献和的最大误差 X 2.71e−12 以下、R 1.12e−15 以下。p2_x_verify.py 独立用 NumPy、历史几何和现有材料重建候选本构比例，按显式矩阵多项式（仅供核验）和独立排序核对所有 16,260 次 R，目标集合逐项相等，最大贡献差 2.07e−14，材料份额差 1.39e−17。核验不求逆、不读候选重平衡结果，不传闭塞位置。

## 字段表

- F / S / H / R / X 在 CSV 和 JSON 以 f / s / h / r / a 编码，b 为单步反向分配。policy 指冻结来源，arm 或 action 指实际规则。单步文件的 fsf、fss 依次是匹配 F/S 搬量后的 F、S，rhh、rhr 和 ahh、aha 同理。R 是局部近似，X 使用全量端点与转置求解。
- 主 JSON 的 scores 按“权重/面板/侧/规则/种子”索引；paired 方向为右减左。held 含首达在 T15 的轨迹。T1、T15 双赢 own1、own15 与仅服务的 both1、both15 分列。真实耗散单位 nW，绝对缺口单位 nl/min，功率变化为百分比，服务差是百分点。净/累计搬量及所有以 move 命名的字段均为总材料份额。路径 CSV 的 best_t 是按原总目标的事后最佳达标状态，不用于执行。
- CHECK.json 中 phase 为同状态样本，reference 为历史配对，events 和 fixed 为再失守及共同时间窗。STATES.csv 的 target 始终按原提议 F 的真实最差目标核验，hit 表示预报名单与它交叠。rescued 表示相对 H 让原目标从未达标变为达标；rescued_new 表示同时使 H 下另一已达标对象失守；rescued_unresolved 表示未新增受损对象但全图仍不合格。闭环与单拍对照分母不可相加。原步级文件见 analysis/same.csv 与 analysis/steps.csv。
