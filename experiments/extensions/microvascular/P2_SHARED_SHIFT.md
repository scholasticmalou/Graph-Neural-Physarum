# P2-X19 | 冻结协调、共同偏移与独立加载

[冻结协议](../../protocols/GENFP_MICRO_SHARED_SHIFT_2026-12-15.md) · [四批报告](../../../results/GENFP_MICRO_SHARED_SHIFT_2026-12-15.md) · [响应公式](../../../docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md#424-共同分数偏移为何没有统一的采纳尺度)

## 运行与复算

运行目录 `lab:/mnt/data01/Zhangxuheng/bioai_micro_shift_20261215_bYNJKw`，逐管数据在其 `fields/`。本地 `archive/micro_shift_20261215/` 保留对应权重、原始训练记录、紧凑轨迹、代码副本、协议和校验信息。父代读 [X17 环境和路径](P2_ONE_PRICE.md#复算顺序)。在独立空目录平铺冻结协议和本轮除 stats、plot 以外的程序，保持 LF，使用原解释器与父目录。

```bash
export GENFP_X17=/mnt/data01/Zhangxuheng/bioai_micro_price_20261215_BnzaTR
export CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PY" -B -u p2_x19_gate.py
"$PY" -B -u p2_x19_fit.py
"$PY" -B -u p2_x19_bounds.py
"$PY" -B -u p2_x19_eval.py
"$PY" -B -u p2_x19_bare.py
"$PY" -B -u p2_x19_certificate.py
"$PY" -B -u p2_x19_quota.py
```

在活跃工作树根目录直接复算本次封存结果：

```bash
python -B experiments/extensions/microvascular/p2_x19_stats.py --dest report
python -B experiments/extensions/microvascular/p2_x19_plot.py archive/micro_shift_20261215
```

统计与事后核查绑定本次数据指纹。独立重跑会产生新的时间记录与封存指纹，应另建清单，不把新摘要回填旧清单。评测程序兼容首次运行已写出的 N300 定流和闭塞凭据；在新目录运行无需旧评测源码。

## 实现与负例

- [模型](p2_x19_model.py)。同种子复用 X15 的方向 26,707、逐管协调 832 与执行 225 个参数，全部冻结。共同头为 4→16→1，tanh 隐层、零末层初始化、线性输出乘 6。bare 为 27,861，anchor 为 28,329，原 R 为 28,232。仅 anchor 含 468 参数 E、两侧水位及其中点导数。两臂均保留两跳物理评估、路径协调与独立执行。共同偏移既不改变当前逐管分差也不读取步号，改变真实状态后会影响下一拍的分数。
- [纯权重加载](p2_x19_bare.py)。正式训练与复算通过父代构造器校验血缘；直接加载 bare 用空结构和新权重，不再读取父代模型。禁止调用旧加载器、E 构造器和 E 描述投影，拦截额外 torch.load。两个种子均只读本身的 e24.pt，逐一与四组评测保存的全参数指纹核对。程序仍使用项目的物理代码和来源校验环境。另在 bare 的完整评测期间禁止 E 特征入口。
- [门控](p2_x19_gate.py)。CPU/CUDA 双精度，移动水位对两端、分数、旧采纳量的最大方向导数误差 2.02e-10 以内。单价格几何、零与极小容量、饱和、翻转重排、逐样本梯度、首步至末态梯度、执行点同管误差与整轨中心差分均通过。anchor 初始 16 个状态服务标签完全相同，最大材料误差 1.60e-13，流量误差 3.37e-11。每种子还用 64 张完整 D 训练图核对解析逆水位所需偏移。门控共 4,608 次整轨内平衡加 128 次训练初态；另有最初 CPU 单批 128 次冒烟检查，无更新。
- [训练](p2_x19_fit.py)。四进程 CPU，每进程 1 线程；两种子成员配对，合并每条轨迹的 97 个参数梯度，先按范数 1 限幅再取均值。原 X9b 损失、15 次 GRU 写入与全链反传、16 次平衡。每个任务 24 轮、192 批、每批 8 条，合计 98,304 次平衡。逐批比对原事件、图 ID 与学习率；每次更新核查冻结层无梯度，终点检查参数指纹。bare 两种子训练步合计时各 238.35/241.55 秒，anchor 275.52/272.33 秒，逐轨迹限幅次数分别 184/137 和 219/152，各 1,536 条。
- [评测](p2_x19_eval.py)。四份 E24 共同封存后分成 16 个任务，60 个物理记录，1,788 条轨迹，28,608 次完整平衡。每步凭当前真实材料重建两提议间的分配，另用有效采纳与未偏移分数进行按侧结算。最大重构差 1.53e-16、误差反馈复算差 8.44e-15、平衡残差 4.25e-11 以内，未启用修正。有效评测累计进程时间 422.65 秒，不是墙钟耗时。
- 运行修复：定压首步事后弹性核查最初在 no_grad 中调用了需要局部导数的黏度函数，退出在训练完成之后。只在该离线公式处启用局部求导。按旧代码指纹复用 8 份 N300 定流/闭塞记录；其余 8 个未落盘分片重新执行，首次每个分片各执行到第一个 D 批（原 N24 和 N300 均为 24 条），按 8 × 24 × 16 另计 3,072 次前向，独立于正式计数。离线诊断入口的 control 导入名另已更正，首次导入即退出，无物理调用。
- [权重上界](p2_x19_bounds.py)、[事后功率界](p2_x19_certificate.py)和[单步核验](p2_x19_quota.py)。前两者零求解，后者按图和种子复用共同初态、原始分数和比例头，严格核对两臂对应状态相同，再将有效采纳设为 0.90 重新结算并重算比例。额外 224 次合成 D 平衡，非第三条训练臂。主表与诊断均零目标伴随。
- [统计](p2_x19_stats.py)沿用 X17 的同图配对与表头。每个 CI 按底图聚簇配对重采 5,000 次，种子 1214。POWER 为各自达标交集的几何平均功率比差；COMMON 固定 R、X17 和两条新臂交集。CURVE 逐步，CONTROL 按状态（late 限动作前达标），RESPONSE 记 logit 响应（late_all 含全部后五步），INITIAL 仅 D 首步。CERTIFICATE 固定各臂已用的执行比例，QUOTA90 重算该比例并真实执行，不能混用。绘图见 [plot](p2_x19_plot.py)。

## 指纹

```text
protocol    9accd403f50df8498261fb5cf1faa65fd3e692fc1603fe3cbfd7ad9018160319
gate        f82098691014f355c57a42c380936a13c281bbf0836d9013b25b7ca9ced8b478
fit/sealed  afd395a5f65b9d3ac8f3c00217f74ca42ec9d7c4eeddb0283586e2b066aa1fb3
release     379ac0ee4b0c7679a4366af36af4783e348a80ce96b7fb4320e3e850ca56e0a0
certificate ba61678a07a2a4c5fe8565221bf3c26b7fec60cc907b88b166e83287bfb3850a
quota90     cf2a4fb3a9a311cc82ae9fb88487f0d1b7760f84dbf05094b8410dbe34f44964
quota90 raw c4cb07d92b54a62a8cb0a7c1d3deb1c1ba59977cd91721efd18392976a8e2c27
```
