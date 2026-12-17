# CDU 训练加速与数值核验

2026-12-18 · [加速协议](../experiments/protocols/GENFP_CDU_ACCEL_2026-12-18.md) · [原训练协议](../experiments/protocols/GENFP_CDU_STRICT_2026-12-17.md) · [逐项核对](../archive/genfp_cdu_full_20261217/speed/fused.json)

本次只改同一份 CDU 实验的执行方式。数据划分、作者模型、原始和对偶交替、采样、噪声、Adam、4×4 原始乘子广播、选模及评测不变。2,000 周期，末轮仍要求 16,000 次对偶和 20,224 次原始更新。之前的约 27 小时是 GPU 2 上原始脚本的剩余估计，不是论文计时，也不是加速后的预测。

**12 月 18 日 00:34（北京时间），[已提交 155/2,000 周期](../archive/genfp_cdu_full_20261217/status.json)。** 同一剩余工作量（1,772 个普通周期、73 个长周期）在原速度下需约 26.33 小时，按当前实测均值约 3.91 小时，折算约 6.7 倍。训练在 lab GPU 2 继续，[自动评分](../archive/genfp_cdu_full_20261217/scoring_status.json)等待末轮。尚无项目交付成绩。

| 正式运行阶段 | 普通周期均值（样本） | 长周期均值（样本） | 以第 155 周期为起点估剩余训练 |
|---|---:|---:|---:|
| 原脚本 | 14.10 秒（72） | 956.10 秒（3） | 26.33 小时 |
| 加速计算，原写盘 | 9.16 秒（47） | 87.96 秒（2） | 6.29 小时 |
| 加速计算，单份异步断点 | 4.69 秒（27） | 79.15 秒（1） | 3.91 小时 |

以相邻完整周期的历史时间戳计，排除冷启动和两次切换的第一轮。训练中仍有共享磁盘等待；最后一段仅有一个长周期，若改用前两个加速长周期的均值 87.96 秒，估计为 4.09 小时。三段为先后运行，不能把 87.96 到 79.15 秒的全部差值归因于写盘。估时不含末轮 CPU 评分。

## 1. 成本来自哪里

普通周期含 8 次对偶训练、一次验证和断点记录。每 25 个周期额外按序更新 256 个原始批次，单批在一个信道图上生成 128 组乘子。原版系统实测前两次长周期各 938.4、952.4 秒，普通周期约 14 秒。主要成本在原始训练中的反复采样，而非写入权重。

- [更新入口](../experiments/coordination/cdu_accel.py)：动态读取固定版本的训练方法，精确匹配并删除逐批异常追踪与缓存清空。每次 Adam 更新前保留全梯度有限性检查；原训练损失继续经过完整反向传播。只在训练原始网络时，对仅读取分离乘子历史的两路采样不建反向图。一一对应发射机的平均聚合退化为恒等，已在缓存训练图上核实索引。
- 经典 DA 仍使用 10 路 50 步。预先整理每个节点的入边，保留邻接次序；每 5 步记录一次 CUDA Graph，在当前权重上回放 10 次。每轮均写下全部 50 拍乘子，只搬运一次完整历史。未读的诊断张量不再计算。随机初始化在图外按原 CPU 顺序生成，复用的是执行指令，不是采样值。
- [有序消息核](../experiments/coordination/cdu_ordered_messages.py)：在已固定的信道图上稳定排列目的节点，按原顺序累加，反传沿反向邻接表。只在边权不需要梯度且 TAGConv 未做额外归一时使用。FP32，不用混合精度，禁用乘加融合，保留两次舍入。每次换图重建索引。
- 只有训练作业启用加速；作者源文件、已存档的 CPU 评分路径和判据不改。启动时设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 和 `CUDA_LAUNCH_BLOCKING=0`；原入口之后仍有环境变量赋值，不将任何单项速度收益归因给该开关。

## 2. 验证过程

从同一份完整周期 75 检查点复制模型、两套优化器、元乘子和随机数状态。独立回放不写入正式权重。原 CUDA 并行求和顺序可能变化，初次原版重复的对偶梯度相对 L2 差也超过了 $10^{-5}$。未放宽门槛，改用固定归约顺序的原版与加速版一一核对。

| 固定求和顺序 | 原版完整更新耗时（秒） | 最终加速版（秒） | 误差 |
|---|---|---|---|
| 原始，连续 3 批 | 5.978 / 5.685 / 5.704 | 0.909 / 0.273 / 0.277 | 所有核验量最大绝对差 0 |
| 对偶，连续 2 批 | 4.116 / 4.054 | 0.553 / 0.409 | 所有核验量最大绝对差 0 |

独立消息核样本包括重复边、空邻居和 2、3、256 通道；前向、输入梯度逐位相同。[训练对照](../experiments/coordination/cdu_accel_check.py)逐批检查损失、训练梯度、两网络参数和缓冲、当前 Adam 状态、乘子、CPU 与 GPU 随机状态，以及原始采样完整乘子历史。[最终 GPU 测试](../experiments/coordination/cdu_ordered_check.py)通过。这里的零误差只描述这些受控更新，不承诺两条长时间随机训练轨迹相同。

仅清理调试开销的版本、使用并行无序累加的版本、首次捕获失败的版本均未用于正式权重。诊断原始文件保留在 `speed/` 下。原版确定性核查比原任务默认模式慢，不能把表中两列的倍数当作实际训练总加速比。

## 3. 检查点与写盘

加速采样后，普通周期间隔从约 4 秒到超过 20 秒不等。实际进程在内核 `rq_qos_wait` 等待磁盘。原本每周期除约 46 MiB 的完整断点外还导出两份含 Adam 的模型，合计约 92 MiB。新的[写盘实现](../experiments/coordination/cdu_checkpoint.py)只让用作评分的两份最新模型在末轮导出，最佳权重的诊断记录仍按原条件写入。每个周期完整保存两网、两套 Adam、乘子、最佳值及全部随机状态。

训练线程把状态序列化为不可变字节，后台单线程写完才以原子替换提交，再发布进度。下一轮计算可重叠，下一次提交须等上一次成功。末轮完成时，仍由原脚本逐张量校验两份权重与当前模型，最后提交断点和 `trained` 状态。在此之前，`official/*_model.pt` 可能是历史导出，**只用 `checkpoint.pt` 恢复**。

- 对周期 76 的真实断点做 CPU 序列化往返，按类型分别核对模型、张量、标量、字符串、Python 和 NumPy 状态。第一版比较器不支持 NumPy 随机状态中的字符串，改用递归逐项核对后通过。覆盖保存顺序、模型更新后快照不变、最佳与末轮导出，以及写盘失败不推进状态。
- 逐项读取实际 Adam 步数，原始网络 84 项、对偶网络 126 项在各自检查点内完全一致。完整周期 76 为 768 / 608 次，126 为 1,280 / 1,008 次，142 为 1,280 / 1,136 次，长周期后第 156 个断点为 1,536 / 1,248 次。不是仅凭周期数反推。

## 4. 交接与恢复

[启动入口](../experiments/coordination/cdu_accel_run.py)在 lab 使用原 C4-H 独立目录和同一张卡。校验原进程所有者、命令行、PID、启动时间、GPU 和已提交周期签名，先硬链接保存完整周期，再接管训练排他锁。旧 PID 的原始交接参数只允许使用一次；后续断点恢复直接用该入口，不传 `--replace`。首次尝试因服务器 Python 不支持 pidfd 接口退出，未发信号，改用进程所有者与启动时刻校验。

第 76 个完整周期[交接至计算加速版](../archive/genfp_cdu_full_20261217/speed/handoff.json)，第 126 个完整周期[交接至写盘版](../archive/genfp_cdu_full_20261217/speed/io_handoff.json)。两次都把上一个完整断点和签名留在 `speed/`。当前[续训入口](../experiments/coordination/cdu_checkpoint_run.py)与[生效记录](../archive/genfp_cdu_full_20261217/speed/io_active.json)以第二次交接为准。

1. 实验根目录 `/mnt/data01/Zhangxuheng/bioai_cdu_full_20261217_4vKRBz`，运行数据 `archive/genfp_cdu_full_20261217/`。检查 `speed/io.log`、`status.json`、`scoring_status.json`。训练会话 `bioai_cdu_io_4vKRBz`，CPU 末轮自动评分会话 `bioai_cdu_eval_4vKRBz`。旧日志 `driver.log`、`speed/accelerated.log` 留档。
2. 仅在原任务退出、排他锁已释放、设备可用时，在 `/mnt/data01/Zhangxuheng/bioai_c4w_20261217_5qfZ5P` 恢复。使用以下环境和命令，无替换进程参数。CPU 自动评分条件仍为完整 2,000 个周期及两套预定更新次数。

```bash
env CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_LAUNCH_BLOCKING=0 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=1357531 \
  PYTHONPATH=.:/mnt/data01/Zhangxuheng/bioai_formal_20261214_NfCt8K/pimat \
  WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=2 CDU_DEVICE=cuda:0 \
  /home/ices204/anaconda3/bin/python -B -u \
  /mnt/data01/Zhangxuheng/bioai_cdu_full_20261217_4vKRBz/experiments/coordination/cdu_checkpoint_run.py
```

3. 取回检查点元数据及 `history/` 后运行 `python -B -m experiments.coordination.cdu_speed_report`；[计时脚本](../experiments/coordination/cdu_speed_report.py)按已提交的状态截取连续记录，跳过两次交接的首轮；分别按普通和长周期的均值乘以剩余个数。无完整长周期样本的阶段不单独估算总耗时。[回归测试](../tests/test_genfp_cdu_speed.py)。
