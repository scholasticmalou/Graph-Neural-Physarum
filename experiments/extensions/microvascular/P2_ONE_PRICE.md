# P2-X17 | 单价格训练与复算

[预注册协议](../../protocols/GENFP_MICRO_ONE_PRICE_2026-12-15.md) · [推导](../../../docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md#423-采纳总量与路径落点的分解) · [结果](../../../results/GENFP_MICRO_ONE_PRICE_2026-12-15.md)

## 复算顺序

实验室原始运行目录为 `lab:/mnt/data01/Zhangxuheng/bioai_micro_price_20261215_BnzaTR`，逐管场在其 `fields/`，紧凑归档、初态分解、日志、权重在本地 `archive/micro_price_20261215/`。沿用 [X15 环境与归档约定](P2_RADIUS.md#运行方式) 的解释器、父目录与 CPU 单线程设置，增加下列 X15 环境变量。在独立工作目录平铺冻结协议（保留原文件名）和 p2_x17 的 model、gate、fit、eval、initial 五份程序，保持 LF。不要在历史目录覆盖原始评测。

```bash
export GENFP_X15=/mnt/data01/Zhangxuheng/bioai_micro_radius_20261215_EOgYCZ
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PY" -B -u p2_x17_gate.py
"$PY" -B -u p2_x17_fit.py
"$PY" -B -u p2_x17_eval.py
"$PY" -B -u p2_x17_initial.py
```

取回归档后，在活跃工作树根目录执行以下两条命令即可直接复算原结果。第一条自动核对原始协议、父代、代码、权重、批次、初态分解、评测包与 X15 表格的 SHA-256。统计绑定本次封存快照；独立重跑若重建了时间戳或二进制文件，需要为新快照另立清单，不要更改本次清单。出图使用装有中文字体和 Matplotlib 的环境。

```bash
python -B experiments/extensions/microvascular/p2_x17_stats.py --dest report
python -B experiments/extensions/microvascular/p2_x17_plot.py archive/micro_price_20261215
```

## 控制与验证

1. [模型](p2_x17_model.py)。加载同种子旧模型只为取得冻结的 26,707 个方向参数、Path 协调头和 Ratio-10 比例头。去掉独立采纳网络，协调首层继承 50 列并补 4 列零权重。可训练 896 + 225 个参数，总数 28,232 → 27,828。逐管分数不再按侧中心化。用 76 次张量二分求单个守恒根，饱和时在尾概率上累加，反传用隐式导数和对数权重。旧采纳度和旧两侧水位均未输入策略。
2. [结构门控](p2_x17_gate.py)。CPU/CUDA 上复核共同分数偏移、正负侧反向平移、置换、存储方向翻转、填充、零容量、微小容量、饱和、移动端点与分数的中心差分。三项最大方向误差 1.76e-11。共同偏置测试的有效采纳量 0.08891 → 0.62186 → 0.96616。两种子跨设备差异最大 3.85e-14。完整反传中末步对首步读出的响应均非零；核对逐样本梯度、同管误差对齐、末拍偏置导数。两设备各 2 × 512 次平衡，另有前置 CPU 冒烟 128 次，均无更新。
3. [训练](p2_x17_fit.py)。E0 种子 0/1 有效采纳范围 [0.113,0.750] / [0.375,0.786]，共同分数梯度绝对值均值 0.00688/0.00575，相对分差梯度范数均值 0.00754/0.00373。两进程 CPU 双精度，复用 X15 种子、事件、数据顺序与逐步学习率 0.005 → 0.0005，AdamW 权重衰减 0.0001，X9b 有界目标。每条完整轨迹上两个头的联合梯度先限幅到 1 再做批均值。两种子限幅 192/1536、129/1536；24 轮各 192 批，每批 8 条，合计 49,152 次平衡。训练步累计分别 234.34 / 239.46 秒。只用 E24。
4. [评测](p2_x17_eval.py)。两种子同时封存后并行 8 个任务，30 份原始记录，894 条轨迹、13,410 次 GRU 写入、14,304 次完整平衡，工作进程计时累计 216.20 秒，不是并行墙钟。逐条核对原始提议、预算、盒、读出、有效采纳、执行位移和下一拍反馈。误差按真实执行点做独立复算，最大偏差 3.84e-15；守恒残差不超过 2.51e-11，预算结算误差不超过 1.39e-17。无高精度替代，无目标伴随。T15 后无下一拍，实际执行点反馈的预警统计只含 T1–14。
5. [首步归因](p2_x17_initial.py)。从封存的定压场读取 224 个初态和对应的动作，按管径依赖的实际黏度计算有效导通弹性。只算方向导数，零新平衡、零目标伴随；同时核对均匀组合线性恒等式、缩放关系。表 INITIAL 保留原始导数与有限步变化。
6. [统计](p2_x17_stats.py) 与 [图](p2_x17_plot.py)。PATHS 为各参照的服务序列与终点，PAIR 对齐 D/N，HISTORY 逐图逐事件对照旧版和本版各自的轨迹，FOCUS 标出原 35 条定压失败和 N300 的 10 条翻转，DIRECTION 对应同一初态的方向分解。CONTROL 按动作前状态汇总，late 为 T11–15 动作前已达标；CURVE 给逐种子逐步均值。搬量按全图预算百分比；有效采纳、比例为小数。POWER 给双方达标交集的平均对数功率比换算值，COMMON 固定四方法交集。CHANGE 是同对象同种子配对，BOTH 先取种子交集。5,000 次按底图整簇重采，固定随机种子 1214。

## 原始指纹

```text
protocol   80eaecc1419873a4df074253573c757118275421e256cb6f79394dc37883d4ea
gate       2bf2aa885d55ef149079bcc401721ff51f02ff50a03faece9335c969ee4129be
fit/sealed 9926effdcbed30914c781e91e08abbb3854262b0a858be8fcb0903fb2a7693a2
price0/e24 5ef49e39afc52e649ab408636c5f9f98f7257a26b21462b1090fb5e5a735eb4f
price1/e24 116284c99fe2e0df5a3d78a429ee219501cc8b7b68414b54182f09b02b619b41
release    9a0e5c5df8e7fb556b33fc6bd9dc18c755ea4c9d2b00b6dc3176a755d13f82cf
initial    e1af476c5d09b495e4c84860b48b6204a8107eab5592b3914c8d92e4c77b1ec1
```
