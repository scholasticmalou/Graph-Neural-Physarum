# 功能调节分支合成实验复算

[协议](../protocols/GENFP_COORD_BRANCH_2026-12-14.md) · [模型](../../src/genfp_coord_branch.py) · [报告](../../results/GENFP_COORD_BRANCH_2026-12-14.md)

在 lab 的独立空目录中放置本目录的 Python、shell 文件、上方协议及模型源码（平铺，保留原名）。使用已封存的 Sec 源码、E12 权重、修复见证与原合成数据；具体目录见 frozen.py 和 summarize.py。Python 3.12，PyTorch 2.8.0，CUDA 仅用于门控。先完成同一批训练轨迹及冻结输入缓存，再做双设备门控和 CPU 四路配对，按顺序运行：

```bash
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
bash "$runner" "$PWD/frozen.py"
bash "$runner" "$PWD/prepare.py"
GPU=0 bash run.sh
bash "$runner" "$PWD/assess.py" gate
bash "$runner" "$PWD/assess.py" score 12
bash "$runner" "$PWD/summarize.py"
bash "$runner" "$PWD/diagnose.py"
bash "$runner" "$PWD/support_check.py"
bash "$runner" "$PWD/substitute_witness.py"
bash "$runner" "$PWD/verify.py"
```

工作树可用 `python experiments/coord_branch/verify.py archive/coord_branch_20261214` 对评测归档独立复算。完整 cache/ 和 features/ 留在 lab，指纹见 frozen.json、features.json。本地有全部测试状态、四份权重、逐步历史、两设备门控和评测汇总。

- eval/{i}.json：底图键、分批签名、同起点替代管可用性反事实及解算成本。与相应 npz 以文件名配对。
- room、power 的维度依次为 T0–15、Sec/Point/Coord、图，余量另含节点。x、y、prior、next、gate、amount 为各自轨迹 T0–14 决策状态、提议、分支前设计、实际执行、触发强度、修正量。fixed 只在 Sec 原轨迹上改变受料分配，第二维为 Point、Coord；point_room、coord_room 等是这两个反事实的真实有限步结果。
- PATHS 中 clean 要求 T15 交付且起始达标者全程受保护。fixed_gain、fixed_loss 只计原 Sec 同状态的单步全体达标变化。ACTIONS 的保护集合沿用前一轮用户并集，和 whole 区分。RECIPIENT 的首选管只表示前一轮线性规划的一个可行见证。
- 分根反事实以同一汇合节点两个不同入流管为候选，按最大共同用户路径刺激选一对；限制其中关联权重较大的一条的可接收上限至其可行下限，另一条为被测管。before 是保留原偏好只按新容量重投影后的目标余量；after 同时刷新消息及偏好。original 是不作限制的同状态分配。分根评测不是闭环的物理输入。
- WITNESS 只在分根造成新失压的子集复核，读取上轮冻结的 sec_repair 脚本。protected 指保留原 Coord 方案已达标者，earlier 还保护原 x 已达标者。先做可用管之间的一对一转交，再用离线线性响应检验多管共同接收，真实水力逐个验收。
