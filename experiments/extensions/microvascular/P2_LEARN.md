# P2-X3 | 冻结骨干上的两臂采纳学习

[事前锁定](../../protocols/GENFP_MICRO_LEARN_2026-12-15.md) · [裁决和轨迹](../../../results/GENFP_MICRO_LEARN_2026-12-15.md) · [检查回执](../../../results/GENFP_MICRO_LEARN_2026-12-15_CHECK.json) · [逐批测试成本](../../../results/GENFP_MICRO_LEARN_2026-12-15_TIMES.csv)

## 执行与来源

2026-12-15，lab 独立目录 /mnt/data01/Zhangxuheng/bioai_micro_learn_20261215_abPzMb。本地 archive/micro_learn_20261215。上游只读目录及环境沿用 [P2-X2](P2_X2.md)。Python 3.12.2，PyTorch 2.8.0+cu128，FP64；CPU 与 RTX 4090（GPU 1）过门，训练与 E0 各四个单线程 CPU 进程，合成评测八进程。固定边界与预存损伤，拒绝脚本、协议、起始权重、闭塞位置或顺序不符的接续。GPU 只用于数值核验。

| 记录 | SHA-256 |
|---|---|
| 协议 | 425188631fddfb7a77ea214c08fd9e687e128001e821eb5c004160a30c4c5e62 |
| damage_gated 0 | 49b59852c52b4d72dd616261ee6624a235bba616c4ba848f38e34205e5c1b673 |
| damage_gated 1 | a06f8bbe279848293c4837947aaa247c21155d46533474e9631fb005af04534f |
| audited.json（先于训练） | 47331b49b49c045c554969b5cf106889493b5511f5c6f9527f973ca2e8eedf87 |
| sealed.json（先于合成验收） | c6a97a16eb7087c9206b424f7b4b3c750d5fcecec89e383bc0a12e3681bae591 |
| finished.json | 32d05957a55d65ef6afdec3ecdc13cb4a459730ed75fe47b0994653dfe7adb3f |
| archive.tar（两端一致） | f1407094e4db112c63935296d88eb60a39eaf2f390c415c9845ba91141194d6c |

核心包内含实际脚本与协议、双设备测试、E0 逐项导数、训练日志、四个 E24 采纳头、合成输入索引、30 个原始分片和旧状态上的预计损益核查。后续定流误差溯源单独保留同目录 p2_learn_work.py、work.csv、work.json；work.json 绑定脚本、数据和 forecast.json 指纹。无新真实样本。四个目录 h0、h1、sq0、sq1 分别是均匀、软分配的两种子，e24.pt **只保存采纳头**，加载必须配同一种子原主干。模型哈希、优化时间见[主 JSON](../../../results/GENFP_MICRO_LEARN_2026-12-15.json)的 training。

## 实验室复现

用新的同级目录，同目录下预放协议与 p2_learn*.py、p2_learn_queue.sh。上游 X2、X、G 与基础训练目录名按各入口中的相对路径保留。队列检查锁防止重复更新，按完整轮断点接续。以下为执行顺序，原目录保留归档。

~~~bash
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
GPU= bash "$runner" "$PWD/p2_learn_gate.py" cpu
GPU=1 bash "$runner" "$PWD/p2_learn_gate.py" cuda
GPU= bash "$runner" "$PWD/p2_learn_gate.py" check
bash p2_learn_queue.sh audit
bash p2_learn_queue.sh fit
bash p2_learn_queue.sh eval
GPU= bash "$runner" "$PWD/p2_learn_forecast.py"
GPU= bash "$runner" "$PWD/p2_learn_work.py"
~~~

| 部分 | 实际完整前向平衡 | 口径 |
|---|---:|---|
| 门控端到端及翻向 | 544 | 每端两条 8 图批 ×16，加原/翻向各 8 张。另做无求解的代数及有限差分测试 |
| E0 | 32,256 | (64+188) × D/N × 4 份 × 16；按训练批出现次数还原全暴露，去重不混种子 |
| 训练 | 98,304 | 4 × 192 × 8 × 16；逐次完整反传 |
| 正式两臂 | 17,344 | 2 × 2 × (64 × 3 + 79) × 16 |
| Soft-0.5 | 8,672 | 双种子中性初始化，只测不训 |
| 旧 F 同状态与功率复核 | 0 | 5,970 图步，含 D/N 完整 2,400 图步，复用两端真值 |

这里数物理前向，不把 AD 的反向线性代数当免费训练。程序分别拦截真实物理调用与 torch.linalg.solve；执行时每条轨迹写 15 次 GRU、16 次完整平衡、无试探系统或完整伴随。路径传播、两个稀疏预测和软臂每侧 72 次标量二分都占时间。H-Learn、SoftQ-Learn、Soft-0.5 的并发进程累计前向批时依次 12.59、17.00、16.91 s，含导出校验的合成分片阶段墙钟 8.29 s（不含启动与最终归档）。E0 对首步的直接梯度和末拍回传分别取 VJP。训练每条完整物理链都回传，固定 D/N 端口系数和离散名单依旧按分段定义处理。原训练批配对有时同批包含完整和闭塞；E0 用同号原始图及同位置损伤唯一化，非新增随机抽样。

## 本地复算

在活跃工作树根目录执行。创建新的 replay 子目录以免覆盖原结果。NumPy 表格分析无需 Torch；独立重建只用本地 Opt 的 Torch 读取权重，实际运算为 NumPy。需保留两轮父级原始分片、X2 已校验的 analysis 表及原几何。

~~~powershell
$p = "experiments/extensions/microvascular"
$root = "archive/micro_learn_20261215"
$x1 = "archive/micro_exchange_20261215"
$x2 = "archive/micro_x2_20261215"
$geom = "archive/micro_p2_train_20261214"
$r = "$root/replay"
New-Item -ItemType Directory -Path $r
Copy-Item -LiteralPath "$root/archive.tar","$root/work.csv","$root/work.json","$root/p2_learn_work.py" -Destination $r
tar -xf "$r/archive.tar" -C $r
python -B "$p/p2_learn_stats.py" $r "$r/analysis" $x2
python -B "$p/p2_learn_mechanism.py" $r "$r/mechanism" $x2 $x1
& "D:/Anaconda/envs/Opt/python.exe" -B "$p/p2_learn_verify.py" $r "$r/check" $x2 $geom $x1
& "D:/Anaconda/Scripts/conda.exe" run --no-capture-output -n paper-figures python -B "$p/plot_p2_learn.py" "$root/report/GENFP_MICRO_LEARN_2026-12-15"
~~~

- 逐图键为 split、index、seed、side、arm；graph 对应同底图整簇。主 JSON 的 delta 按右减左；energy 右对左，ok 双方终态达标、held 双方全过程保持、common 另要求 R-Q 与两个学习臂同达标。功率几何均值基于逐对对数比。SCORES 的 ok_power 相对本臂各自达标样本的 T0，与共同功率不可混用。PATHS 的 best_t 指已核验达标点中旧评估总目标最低者，不用其替代 T15。实际搬量为总材料份额的半 L1。
- 表格短码 h、r、rq 为历史 H、R、R-Q；sq0 为中性 Soft-0.5（不是种子 0）；hl、sql 为 H-Learn、SoftQ-Learn。原始权重目录中 sq0 则是 SoftQ-Learn 种子 0，须按文件层级区分。逐步信号和 16 个状态分别见 analysis/signals.csv 和 steps.csv。fresh 指刚首达且仍有决策，acute 指首达前，relapse 指首达后当前再次失灌，safe 为其余已达标步。
- E0 的 fall 梯度取单次首次失守的加权服务项，不除 15；eff、gap 和 complete 为相应全程均值对各决策的梯度。MECHANISM 的 earlier 排除越界动作本身，并限首次恢复后。OBJECTIVE 的 pressure 含原权重，eff 是逐轨迹 T1–15 平均对数功率比之差。报告损益对齐的完整轨迹，不以同状态替代真实执行。
- 评测从 T0 重验物理守恒。独立核查在每步给定当下物理场和冻结骨干两份提议后，重建稠密两轮响应、对象名单及权重、预计功率、433 参数头、软分配落点，合计 24,390 次。比较时不把下一步真值输给策略。
