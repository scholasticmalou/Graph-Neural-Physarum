# 冻结服务修正诊断

[协议](../protocols/GENFP_SEC_REPAIR_2026-12-14.md) · [报告](../../results/GENFP_SEC_REPAIR_2026-12-14.md)。加载上轮封权 Sec-PPR 的广域归档，不做神经推理、训练或真实图评估。

## 复算

在 lab 用新目录放本目录五个 Python 脚本和协议，保留协议原名。audit.py 固定读取 /mnt/data01/Zhangxuheng/bioai_sec_ppr_20261214_AjBIfT 的评测锁、逐管份额和预警清单，按 SHA 校验。脚本目录本身是输出目录。执行顺序：

```bash
runner=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
bash "$runner" "$PWD/audit.py" gate
bash "$runner" "$PWD/audit.py" run 10
bash "$runner" "$PWD/location.py"
bash "$runner" "$PWD/floor.py"
bash "$runner" "$PWD/report.py"
```

主试验用 CPU FP64、PyTorch 2.8、SciPy 1.18 HiGHS。门控先在 ID/OOD × 等/异头各一分片做方向差分；导数探针只核验本构方程，不作动作交付。位置与下界诊断另列。用已下载的张量可在工作树直接运行 `python experiments/sec_repair/report.py archive/sec_repair_20261214`，只需 NumPy。gzip 头含归档时间，跨平台比较解压后内容。

## 读数

- CASES 的 id 为分片:种子:图偏移:动作步（1–15），恢复评判按原先有服务、提议取得服务、原修正获得服务三组的并集。actual=0 为本轮主分母。各列 1 表示存在该类通过见证，0 为所试候选未过，空白为未构造。
- USERS 的名称中 gap 指带符号水头余量（m），负为欠压；first_order 为各情景一阶外推后取最低。一个 id 可有多个用户；同次干预必须同时保护。
- TRIALS 的 index 指向对应 sub 目录下同 panel 的 npz 行。w、room、kw 为每个候选材料、各节点最低余量与耗散。x、base、actual 按同名 JSON 的 cases 顺序保存。amount 是从提议出发的修正量，travel 是从当前材料出发的净搬量，均是半 L1。pct 相对原修正 z 的功率变化百分数。ray 为物理射线，score 为分数残差再投影，both 为两侧开放的等量线性规划，receive 为冻结撤料端，release 为冻结增料端。主脚本的 power 约束只作用于一阶增量，最终代价以真实 kw 判断。
