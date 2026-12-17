# P2-X4b/c | 同机 O/P 与训练前时序梯度检验

[事前协议](../../protocols/GENFP_MICRO_FACTORS_2026-12-15.md) · [合成交付](../../../results/GENFP_MICRO_FACTORS_2026-12-15.md) · [可复查数据与指纹](../../../results/GENFP_MICRO_FACTORS_2026-12-15.json)

## 1. 产物与版本

2026-12-15。实验室 SSH 连接超时，按事前规定转本地归档。活动工作树的 archive/micro_factors_20261215 下保留合成输入签名、训练记录、E24 权重、每步场、完整动作及反传复核。前缀与训练程序使用 Windows Opt 环境 Python 3.10、torch 2.12.0.dev20260408+cu128，FP64，每任务 1 个 CPU 线程、至多 4 个并行任务。门控另在 RTX 5060 Laptop GPU 上验证；同机主比较不用不同设备的结果混算。独立统计使用 Python 3.14.4、NumPy 2.5.3。绘图使用 paper-figures 环境。

| 文件 | SHA-256 |
|---|---|
| 事前协议 | 45432acf9030e871449d130a34832a9c1a7a390aa2d5c8c3dab2fedb1f585857 |
| sealed.json | d81c873e267b371bb082f0fef7448079fe75b2dc2d3447e3b8ecb6e42f3641b1 |
| finished.json | bd79db4430d6822cc1a4b8dc256d291981880ea38786fdbaaa8d1746d945e7ae |
| analysis/report.json | 9048a2939416a99aa7d6682c0ede5feff503b9a3f4841cbd29a04b0415bb292f |
| check/verified.json | 483bbb905ec67516d654bb4215ce0dcd0a4b7f3d7335d12fe4f860d9fc0e19f9 |

精确来源见 [p2_factors.signature](p2_factors.py)、[历史数值定义](p2_factors_frozen.py) 和 [X4a 归档清单](p2_suffix.py)。包括冻结协议、历史缓存、原两种子 damage_gated、训练轨迹及几何、合成划分、两提议与固定 F 见证。历史数值定义按 AST 和归档源码 SHA 核验；不依赖历史程序在导入时读实验室路径。图 0、29 等编号是训练划分内部编号。闭塞边号从 0 起，完整图用 −1。

## 2. 仅复算归档

从活动工作树执行。原始包、汇总目录与首次验证均保留；下列命令把新统计和复算回执写进**新目录**。仅有结果表也能直接运行最后一行重绘，改用单独的图表工作目录，放入同名前缀的 CURVES、WITHIN 和 BATCH 即可。

~~~powershell
$p = 'experiments/extensions/microvascular'
$py = 'D:/Anaconda/envs/Opt/python.exe'
$a = 'archive/micro_factors_20261215'
$x = 'archive/micro_x2_20261215'
$geo = 'archive/micro_p2_train_20261214'
$ex = 'archive/micro_exchange_20261215'
python -B "$p/p2_factors_stats.py" $a "$a/recheck_stats" $x
& $py -B "$p/p2_factors_verify.py" $a "$a/recheck_numpy" $x $geo $ex
python -B "$p/p2_factors_release.py" $a "$a/recheck_public"
& 'D:/Anaconda/envs/paper-figures/python.exe' -B "$p/plot_p2_factors.py" "$a/recheck_public/GENFP_MICRO_FACTORS_2026-12-15"
~~~

[统计](p2_factors_stats.py)从归档重建 ID/OOD、等压、闭塞和 M，检查全部权重与实际搬量。[独立验证](p2_factors_verify.py)以 Torch 读取权重，用数组运算从归档状态及两提议重建各目标特征、采纳和分配，核对 48,780 个决策；不重新运行神经骨干。重算结果分别与原 analysis、check 比较。[汇编](p2_factors_release.py)始终读取原 analysis 与 check，核对封权、输入和评测摘要，另按每拍状态重算曲线并检查上下端点。图由 [plot_p2_factors.py](plot_p2_factors.py) 生成。

## 3. 执行顺序与复现例外

以下是本次执行记录，和只读复算分开。重新运行必须指定**全新**的 P2_FACTOR_OUT，保留历史 X、X2、X3、G、P2 及预检目录原路径。需要 CPU 与 CUDA 同时通过。历史头 FP32 初始化在两机存在末位舍入差，按原种子重建单次舍入，再用 X3 头初值指纹确认。两种子、两分配臂完全同源。

~~~powershell
$env:P2_FACTOR_OUT = 'archive/micro_factors_new'
New-Item -ItemType Directory -Path $env:P2_FACTOR_OUT -ErrorAction Stop
& $py -B -u "$p/p2_factors_gate.py"
& $py -B -u "$p/p2_factors_fit.py" power
& $py -B -u "$p/p2_factors_admit.py" collect
~~~

- [门控](p2_factors_gate.py)：CPU、CUDA 有限差分最大误差 $1.98\times10^{-10}$，T15 功率回到首拍采纳的导数相对历史最大绝对误差 $6.14\times10^{-11}$。见 gate_cpu、gate_cuda。
- [power](p2_factors_fit.py)：O 的 8 更新前缀（留检查点）与 P 的四份全程。前缀同历史对齐；[全训练集 E0](p2_factors_admit.py) 扩检出现差异后才增加同机全程 O。前缀沿原状态续跑，非重复起训。若在另一环境没有漂移，不能强行套用本次环境分支。
- [环境复核](p2_factors_environment.py) probe 复现图 0 的单端无源环微扰；anchor 保留 prefix_short.json，补入扩检签名并续接 O。若前缀已自动完成 O 或未发现归档分歧，不能重跑专为该次分歧设计的 anchor。

~~~powershell
& $py -B -u "$p/p2_factors_environment.py" probe
& $py -B -u "$p/p2_factors_environment.py" anchor
~~~

**一次数值例外。** 另外三份 O 完成；O-Soft 种子 1 在零基 step=109、T15、批索引 7（训练图 15，闭塞边 1，N）因质量守恒门控停下，最后完整检查点 104。保留输入签名，单独执行 [p2_factors_refine.py](p2_factors_refine.py) 续接此任务。该程序只接受经核对的检查点与来源，不作为通用重试入口。对触发帧的自由节点，$p'=p+\frac12\operatorname{diag}(L)^{-1}(b-Bq)$，边界固定，以同一导度重算流量与指标，保留反传。只触发 1 帧 1 次，无新因子分解；最大流量差 $4.18\times10^{-9}$ 以内，功率相对差 $-3.33\times10^{-16}$。原残差 $1.1214\times10^{-8}$ 降至 $6.7801\times10^{-9}$，仍以 $10^{-8}$ 为上限。实际有效更新仍为 192。未把这种额外舍入路径视为跨平台逐比特训练复现。

~~~powershell
& $py -B -u "$p/p2_factors_refine.py"
& $py -B -u "$p/p2_factors_admit.py" check
~~~

本次 admission.json 的 admit 为 false。仅在此情形下，下列 time 子命令只封存 O 与 P。若重新复算的准入结论不同，先停下核查，不执行可启动 T/PT 的分支。原始运行最后接 §2 中统计与独立复核（输出目录分别用 analysis 和 check），再汇编、绘图。

~~~powershell
$a = $env:P2_FACTOR_OUT
if ((Get-Content -Raw "$a/admission.json" | ConvertFrom-Json).admit -ne $false) { throw 'Check admission before proceeding.' }
& $py -B -u "$p/p2_factors_fit.py" time
& $py -B -u "$p/p2_factors_eval.py"
python -B "$p/p2_factors_batch.py" $a
& $py -B -u "$p/p2_factors_jacobian.py"
~~~

## 4. 账本与列定义

| 用途 | 完整前向平衡系统 | 说明 |
|---|---:|---|
| 8 份有效训练 | 196,608 | 每份 192 × 8 × 16；每份 1,536 条含 768 条闭塞；不将门控、失败及检查点前后重复工作算入策略预算 |
| E0 准入 | 64,512 | 8 × 504 × 16；一次轨迹同时求三种评分导数 |
| 无源环探针 | 896 | 2 × 28 × 16；其余微扰直接改归档平衡场，路径钳制不重新平衡 |
| 极端导数核对 | 12,544 | 4 × 28 × 16 × 7；含原轨迹和三档正负扰动 |
| 评测 | 52,032 | 4 历史复评 + 8 新权重，各 271 条 × 16；每条 15 次记忆写入 |
| 固定 F 状态诊断 | 0 | 5,970 个归档步，预演替换、清趋势、采纳读出，无候选平衡 |

上述为不同用途的有效前向数，不是全机物理调用总数；结构门控、重试、批处理开销、训练自动微分和路径三角运算单独理解。末态评测最大质量残差 $5.33\times10^{-12}$ 以内。各训练任务及逐组评测秒数见 TRAIN / TIME；并发任务的时间不可相加当墙钟，含前缀续接的耗时也不用于方法间性能比较。

- H 为均匀混合，sq 为 SoftQ；hl/sql 是原历史，hist_h/hist_sq 是本机复评，o_h/o_sq 是本机重训原格，p_h/p_sq 只换 N 预计功率。r/rq/sq0 为 R、R-Q、固定软半量。
- PATHS 的 states 按 T0 至 T15 记录；first 未达为 −1，held 从首次达标一直保持，returned 为失守后末态重获达标。SCORES 的 stay 是最后一次未达后第一个时刻（从未达标或 T15 未达为 16），first_capped 把未首达记 16。best_t 仅在已达标时刻按原总目标取最小，不替代末态。面积按每拍最大绝对缺口累计。
- TREND 的 trend 为有趋势减清零后的采纳，input_effect 为修正功率减原功率。SELECTIVITY 按步，WITHIN 仅取同一条 F 轨迹有危险及双安全两类的事件，在事件内先求两类均值之差。重复抽样以底图为簇，不把同事件内多拍作独立样本。
- [批序诊断](p2_factors_batch.py) 固定 E0，把逐条头梯度按 192 批组合。batch90 为一条的范数占本批范数和超过 90% 的批次数，不是剪裁后的参数更新比例。[极端导数](p2_factors_jacobian.py) 每臂取最大头梯度样本，再取该轨迹动作导数绝对值最大的一拍，逐项复核链式乘积。
