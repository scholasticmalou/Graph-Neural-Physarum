# P2-X5 | 冻结验证与复算

[方案](../../protocols/GENFP_MICRO_PASSIVE_2026-12-15.md) · [完整结果](../../../results/GENFP_MICRO_PASSIVE_2026-12-15.md) · [理论](../../../docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md#48-单端无源子网与零流归一化) · [校验清单](../../../results/GENFP_MICRO_PASSIVE_2026-12-15.json)

## 范围与存放

- 时间 2026-12-15。实验室目录 `/mnt/data01/Zhangxuheng/bioai_micro_passive_20261215_ahftbf`；本地活动工作树下 `archive/micro_passive_20261215`，其中 lab 子目录为服务器的紧凑副本。服务器同名 archive 目录保留所有 B 扰动的完整材料、流量、势、导度、目标管缺口、功率、两项提议及分片校验；本地有 A 完整包、B 指标和回执。
- 实验室 Linux Python 3.12.2、PyTorch 2.8.0+cu128、NumPy 2.5.0、NetworkX 3.6.1；A 为单任务单 CPU 线程，4 组同源冻结回放，B 在 RTX 4090 上分片执行。Windows 复核用 Python 3.10.20、PyTorch 2.12.0.dev20260408+cu128、NumPy 2.2.6、NetworkX 3.4.2，门控含 RTX 5060 Laptop GPU。统计用本地 Python 3.14.4，NumPy 2.5.3，图用 paper-figures。两侧全部双精度。
- 只使用 X4 的训练缓存和五个合成面板，复用 X3 两提议、damage_gated 主干、旧头与 X4 O/P 的原封权。预演仍是两跳近似，整轨迹仍为 16 次物理平衡。无优化器步、梯度更新或从面板重新选模。手工轨迹和额外重放不属于部署预算。

| 核对对象 | SHA-256 |
|---|---|
| 协议 | be4ea64c40067b8e7f0c500b5bcf12fadd8dbc552bba5575b67e1050a6cc63c6 |
| 本机与服务器输入包 input.tar.gz | 410b4d709ae5593dbd55ba1edb4a31b73e4da944f5f5cb2ff8f1360a9929490d |
| 本机 A | dbea13fc1b6e2cc2fea02ccc8e6ffe03e3cb3a24dcec7e456f0a3dab4997153c |
| 实验室 A | c7a84b889b186ee2620fabbd3236e8253023317db7d2081a0faf526bd6bf5a09 |
| 实验室 B | e7eeefe523ed4511774eed6403c15d896749cb211c68558ddc108319c38b57da |
| B 独立物理复算 | b229bff07626d2ce582b40ab417a3f9f195f5cab7db784665d650d2256b9b224 |

## 只读复算

从活动工作树执行，结果目录用新的空路径，避免覆盖已经封存的摘要。A 对照须先将服务器 gate、a_*、census_*、panels_* 放在本地 lab 子目录，B 还须保留 b_gate、b_done、verified 以及 b_h0、b_h1、b_sq0、b_sq1 下的 one/head 的 JSON 和 NPZ。本次已取回。统计入口只依赖这些记录及既有归档，不启动模型。

~~~powershell
$p = "experiments/extensions/microvascular"
$a = "archive/micro_passive_20261215"
python -B "$p/p2_passive_cross.py" "$a/check_compare"
python -B "$p/p2_passive_stats.py" "$a/check_measure"
python -B "$p/p2_passive_inspect.py" "$a/check_inspect"
python -B "$p/p2_passive_release.py" "$a/check_release"
& "D:/Anaconda/envs/paper-figures/python.exe" -B "$p/plot_p2_passive.py" "$a/check_release/GENFP_MICRO_PASSIVE_2026-12-15"
~~~

首三项分别与原 compare、measure、inspect 比较。汇编脚本从首次封存的这三个目录取表，另从已核验的原始包复算首次恢复、重复恢复和轨迹内冲突。仅重绘时，将 ACTIONS、PHASE、KERNEL、RANK 四个同名前缀表放入新目录并执行最后一行。文件清单中的 other_archive 另列了原始 STATES、DECISIONS、MODES 三份大表。

## 执行与续接

全新重放在独立目录复原工作树相对路径、input.tar.gz 内文件和当前 X5 脚本。不能在已封存输出上原地重跑。A 以 [gate](p2_passive_gate.py) 检查 X4 的协议、代码、划分、事件和权重指纹，然后在两台机器运行 [replay](p2_passive_replay.py)。[证书](p2_passive.py) 使用点与双连通块构成的森林，按连接和控制集合缓存，预钩子只对微血管服务路径输入生效。关闭上下文后移除，不改变共享水网模块或原权重。

~~~bash
p=experiments/extensions/microvascular
py=/home/ices204/anaconda3/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=1
"$py" -B -u "$p/p2_passive_gate.py"
"$py" -B -u "$p/p2_passive_replay.py"
"$py" -B -u "$p/p2_passive_probe.py" gate
"$py" -B -u "$p/p2_passive_continue.py"
"$py" -B -u "$p/p2_passive_verify.py"
~~~

GPU 编号为本次记录，复现时按空闲情况分配。B 的设备小样通过后，统一从 [continue](p2_passive_continue.py) 启动，支持空目录及按已核验分片接续。它使用 [probe](p2_passive_probe.py) 的同一决策、单拍和批次实现。原始直接 run 入口的状态指纹为元组，写入 JSON 后是列表，旧入口不能跨阶段比较；本次保留其代码指纹，续接入口将初始指纹规范为列表，逐项比较，没有跳过检查。初次调度器存于 original_replay.py 同级的 initial_dispatch.py，勿用其启动新作业。

**实施中的三处记录。**

1. A 的实验室前三个任务沿用了严格逐比特版（本机 original_replay.py）。Soft 1 恰有一个未命中证书的样本（图 2、边 10、D）在加入掩码操作后旧目标头梯度最大归一差为 $1.53\times10^{-14}$，时序导数不变。用同一计算图但全假掩码复测，未命中样本的全部记录逐比特相同。复核版保留所有前向逐比特条件；仅在存在反传差时要求全假掩码精确复现，并额外核对原计算图归一差不超过 $10^{-10}$。两版 SHA 在实验室 a_done.json 中逐任务列示。本机四组均用复核版，无需触发全假掩码。
2. B 在 H 1 的 one 第 4 号分片（零基），训练图 15、闭塞边 1、N，两条轨迹各一帧触发守恒检查，原残差 $1.004\times10^{-8}$、$1.058\times10^{-8}$。沿用 [X4 的对角残差修正](p2_factors_refine.py)，各一次后为 $6.03\times10^{-9}$、$6.38\times10^{-9}$。最大流量差 $4.15\times10^{-9}$，功率相对差 $2.23\times10^{-16}$ 以内，判定不变，无额外线性平衡。未放宽阈值，其他分片未触发。
3. [独立复核](p2_passive_verify.py) 从全量物理场按帧复原材料原生坐标、导度、势差、流量守恒、功率、服务和交换质量。读取时逐时刻传入原有坐标接口。所有有效分片最大质量残差 $8.96\times10^{-9}$ 以内，功率重建误差 $1.71\times10^{-13}$ 以内，搬量恒等式误差 $5.34\times10^{-17}$ 以内。[统计](p2_passive_stats.py) 另用起点概率显式求和复算评分，与实现的分部求和对齐。CPU/CUDA 小样达标序列完全相同；B 单拍组每条含零扰动对照，全量与 A 的 E0 达标记录一致。

## 有效预算

| 项目 | 前向平衡次数 |
|---|---:|
| A 结构扰动，原版与修复，双种子、双机 | 3,584 |
| A 训练分布 504×4×2 路径×16×2 台 | 129,024 |
| A 全假掩码复核 | 448 |
| A 冻结合成面板 3,252×2 路径×16×2 台 | 208,128 |
| B 双设备小样，两臂各一批逐拍和整批 | 104,704 |
| B 单拍 2,016×31×16 | 999,936 |
| B 整批 768×2 组×4 方向×2 正反×8 条×16 | 1,572,864 |

B 正式诊断共 2,572,800 次，记录的有效分片计算时间之和约 224 秒，不是串行墙钟或部署延时。表不计中断批和重试；物理复算、集合分析和画图不新增平衡。所有干预均保留原始来源和权重指纹。X4 旧结果不重写。

## 数据解释

- TRAIN 为两机训练分布逐轨迹核对，TRANSFER 与 VARIATION 为合成评测，不含真实数据。A 中同一底图可有多个闭塞和种子，计数单位是轨迹实例。
- one 列顺序为原点、15 个负扰动和 15 个正扰动。head 的轴依次是原批编号、同批或异图、普通导数/等范数导数/割线/等范数割线、预定下降或反向、样本。每批异图使用原顺序循环中的首个无共同底图批。该项是即时方向检查，不是泛化置信区间。
- [补充分析](p2_passive_inspect.py) 的 CHOICE 每拍各计一次，RANK 每条轨迹只计一次；KERNEL 区分线性共同分量、实际扰动、去偏置重算与 AdamW 公式；SPAN 做初态固定表征的正交投影，不训练线性分类器。PHASE 的 first 为闭塞后第一次恢复且有下一拍，entry 含再次恢复，后缀是否稳定由未干预轨迹判定。H 与 Soft 的结果展示各自种子，跨臂总数不作独立样本推断。
