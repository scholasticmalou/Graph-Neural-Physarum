# 微血管 P2-X6 | 冻结末层方向复算

[执行协议](../../protocols/GENFP_MICRO_CENTER_2026-12-15.md) · [研究判断与全部对照](../../../results/GENFP_MICRO_CENTER_2026-12-15.md) · [联合判读](../../../results/GENFP_MICRO_CENTER_2026-12-15_VERDICT.csv) · [文件指纹](../../../results/GENFP_MICRO_CENTER_2026-12-15_CHECK.json)

## 来源与口径

2026-12-15。实验室 lab 目录为 `/mnt/data01/Zhangxuheng/bioai_micro_center_20261215_POY7Sf`。使用原 [X5](P2_PASSIVE.md) 输入包、同样的 Python 3.12.2 / PyTorch 2.8.0+cu128 与 FP64，1、2 号 RTX 4090 各跑一个种子。实验室保存 archive/micro_center_20261215 下每组的逐拍材料、压力、流量、导度、缺口、两提议、表征与分配。活动工作树同名目录有方向封存、门控、逐组回执、紧凑数组与本地统计。原 X5 实验室训练记录在本机 archive/micro_passive_20261215/lab 下只读复用。

| 对象 | SHA-256 |
|---|---|
| 事前协议 | 774e94a4b4da72016b87d362caf879725835eb0bfb057b98e431a5bb5dd7abe9 |
| directions.json | 7c989746ce4a6e413f120b38daf00ba547705dbb2470eee4636cc49fbaf0b7f1 |
| gate.json | 4ad3467bf80aa1b0a5e0dc765c518fbcc4113a5c4877400dc3fb68752e8c3d8d |
| done.json | 898045fe97751ff252b88a3faf12a1526738b5a82484e37908cd0906cb08af93 |
| verified.json | 82b975a9e97eb47e0d56f6a587cbdd97357bdfc079886623f3b56db6f61106bd |

[方向封存](p2_center_lock.py)读取旧批次、两种子的 E0 表征和动作导数、既存有限位移结果及划分指纹。每个底图在原批序占 24 条 D/N 曝光，按实际出现次数而非按闭塞数量加权。每折一个固定的均值、两个方向，不在推理时重新中心化。对于单批投影复核，方向取 X5 每批原向量，参考由其余 60 图中按预定顺序的前 32 图构造，不使用任何验收底图。内部交叉读出每个底图每方向只进入一次评估组。两项皆零新平衡。

**执行先后。** 先生成 directions.json，后完成 [单图、异图与设备门控](p2_center_replay.py)。首轮源核验因手抄哈希不符中止，改为核准封存的 X5 门控文件后从其中读取原模块指纹，未改源模块。正式 [run](p2_center_run.py) 校验 gate 后只在新目录输出，不在旧归档上改代码或写参数。大批内 17 个策略切片相互独立：一个 E0，加两折 × 两方向 × C、D、S、D_eq；D_eq 只查幅度。landmark 为当次平衡首次达标后启用所选项，而非用未来结果触发。full 从第一拍即启用。首达当拍的记忆写回在当拍采纳计算之前完成。

**独立核验。** [verify](p2_center_verify.py) 以保存的物理场复核边界、守恒、本构、功率及服务。再以数组计算重建 16 维表征、读出、熵正则分配与材料去向，核验完整回放和恢复接续的中性轨迹相同。X3 归档中 H 和 Soft-0.5 的 1,084 条对应轨迹与本轮 E0 逐拍服务记录一致，终态相对功率最大差 $1.49\times10^{-10}$ 以内。单图、混批与洗牌门控的最大绝对差 $5.35\times10^{-12}$ 以内；正式回放至首次恢复当拍的组内 GRU 写回最大差为 0。

| 正式用途 | 轨迹实例 | 完整平衡次数 |
|---|---:|---:|
| 每策略完整图 D/N/M（24 + 16 + 24） | 192 | 3,072 |
| 每策略原闭塞（47 + 32），全程与接续 | 158 | 2,528 |
| 四组 × 17 策略 | 23,800 | 380,800 |
| 另计 CPU 与 CUDA 门控 | 3,408 | 54,528 |

原始完整图中同批的样本数是 192，不等于 X5 的 192 个训练批次。每轨迹 16 次平衡、15 次记忆写回；预演没有额外物理平衡。正式有效回放计时求和约 58.5 秒，含并发重叠，不能作为单张图推理时间。无精度修正帧，最大质量残差 $6.70\times10^{-12}$ 以内，材料重建误差 $2.78\times10^{-17}$ 以内。

## 已有结果复算

从工作树根目录运行，指定新输出目录。首次归档为 tables、release，复核时保留它们。统计依赖本地 X3、X5 归档以及取回的 X6 系数与紧凑包；不执行任何策略或解算。最后一行直接使用同名环境的解释器。

~~~powershell
$p = 'experiments/extensions/microvascular'
$a = 'archive/micro_center_20261215'
python -B "$p/p2_center_stats.py" "$a/check_tables"
python -B "$p/p2_center_report.py" "$a/check_release"
Copy-Item -Path "$a/check_tables/GENFP_MICRO_CENTER_2026-12-15*" -Destination "$a/check_release/" -ErrorAction Stop
& 'D:/Anaconda/envs/paper-figures/python.exe' -B "$p/plot_p2_center.py" "$a/check_release/GENFP_MICRO_CENTER_2026-12-15"
~~~

[统计](p2_center_stats.py) 独立从原始逐轨迹向量重建方向，核对固定分解、初始前史、真实位移、底图配对及历史 E0。[判读](p2_center_report.py) 读首次封存的 tables，核对 SHA 并产生逐种子矩阵及排序界。图只用 VERDICT、LANDMARK 和 DELTA。不同硬件或 NumPy 版本的浮点末位可能不同，应以首次封存方向为锚核对，不用重新拟合替换它。

## 完整重放

在实验室另建同结构独立目录，复原 input.tar.gz、input_x5.tar、当前协议及本目录的 p2_center 脚本。原始路径相对根目录解析。方向已有封存时从第二项开始；gate、done、verified 会拒绝在旧输出上覆盖。重放命令示例：

~~~bash
p=experiments/extensions/microvascular
py=/home/ices204/anaconda3/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$py" -B -u "$p/p2_center_lock.py"
CUDA_VISIBLE_DEVICES=0 "$py" -B -u "$p/p2_center_replay.py"
CUDA_VISIBLE_DEVICES=1,2 "$py" -B -u "$p/p2_center_run.py" 2
"$py" -B -u "$p/p2_center_verify.py"
~~~

设备号为本次记录，按实际空闲情况调整。每张图均按自身当前表征决定采纳，门控包含单图只运行一项的独立读出。原始场的 SHA 在逐策略回执内；紧凑数组存储逐时刻 E0 表征、全部组的真实采纳量、服务标签、缺口、功率、累计与净搬量所需记录。

## 表字段

- H 为均匀插值，sq 为 Soft，C 公共项，D 差异项，S 为二者在 logit 层相加。D 与边界类型 D 通过字段区分：tag 中为差异项，side 中为定压。A/B 是互换的估计与参考切分。
- PATHS 的 state 为 T0 到 T15 依次是否达标；first 首达，从未达标记 16；stay 从此不再失守的起点，末态不达标记 16；held 为从首达起持续到 T15。SCORES 中 matched_ 开头为接续。PAIRS 按相同底图、种子把定压和定流配成双赢。
- LANDMARK 的变化是采纳量原值；乘 10,000 为基点，乘 100 为百分点。MATCHED 的 B 为两种候选之间的半 L1 搬量；在同一初态，D_move 为实际执行相对 E0 的半 L1。OOF 与 INTERNAL 对应原训练池交叉读出。
- DELTA 同图、同种子、同事件配对；保持率和双赢率的变化用百分点，成本以共同达标子集的功率比取几何平均，再对 D、N、闭塞三组等权。按 40 个底图整簇重采样 5,000 次，随机种子 1214，不把事件和种子当独立底图。RANK 仅检验固定读出的次序，不拟合阈值。
