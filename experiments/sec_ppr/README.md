# Sec-PPR 合成双臂复算

[固定协议](../protocols/GENFP_SEC_PPR_2026-12-14.md) · [读出实现](../../src/genfp_sec_ppr.py) · [训练循环](../train_single_o_pair.py)。只取合成水网，两种子固定 12 轮，未调用五城入口。

## 在 lab 复算

新建独立运行目录。扁平放入本目录的脚本、上方协议、训练循环、读出实现以及 src/genfp_single_preview.py。使用已有训练栈 /mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh，脚本自行进入旧栈只读加载缓存、代码和 O0/O1，写入路径由新脚本绝对位置决定。按可用显卡选择 GPU 编号。各脚本独立运行，先确认前一阶段完成：

```bash
GPU=0 bash run.sh
WORKERS=12 bash finish.sh
bash /mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh "$PWD/time_sec.py"
/home/ices204/anaconda3/bin/python verify_sec.py
/home/ices204/anaconda3/bin/python trace_sec.py
```

run.sh 先启 CPU 和 CUDA 结构门控，均通过才接四份单线程 CPU 训练。使用原脚本的 make、sources 和输出目录扩展点，保留其批次、损失、优化器、每轮断点和封权断言。finish.sh 等待训练锁释放并要求 sealed.json，生成 100 个分片汇总及逐批张量，按底图簇重采样。只重算汇总用原解释器执行 report_sec.py。轻量归档可运行 python verify_sec.py --tables-only，完整校验还会从逐用户状态独立重算达标、失压和救回。

## 表与成本

- PATHS：按 task、key、head、seed 匹配两臂。first_t 为首次 T1–T15 达标，未达标为 −1。reopen 为曾出现全体达标到失守的转变，relost 为曾达标而 T15 未达标，clean 为 T15 达标且 T0 已达标用户从未失压。power 是 kW，obj 是原目标，搬量为半 L1 份额。
- STEPS：actual 是执行后状态，base 是从相同材料起点执行未修正提议的离线结果。eq_actual、eq_base 把两种真实位移按较小搬量缩放，均保持盒约束；blind 屏蔽前瞻后果七槽，保留提议动量、盒位置、原连续余量与当前缺口。pred 只估计 base 的响应。rec 和 lost 按上一拍逐对象计数。dir_shift 是归一到相同单位搬量后的两条位移之间的半 L1。
- mask_*：仅在同一已写回的 Sec 隐态下遮去指定读出槽，重投影一次，记录与实际材料的半 L1。need 是当前缺口双向投递，gain/harm 是预期改善/损害，service 同时遮后两组，power 是预估耗散，flow 为预估流压变化，box 为候选位置和对数位移，preview 汇合 service、power、flow。它们不是可相加的独立贡献，不生成新的闭环权重。
- 正式策略、离线评分及反事实求解分账。评测阶段复用真实动作前的物理态，末态独立评分与取完整状态各一次。秒表记录的 routes 是三种刺激共同投递的两向合计，包含两臂都有的当前缺口投递。time_sec.py 在第一批开发面板各常态格第一块 8 图上，关掉观察器，预热再交替四次；不含末拍评分，重复输出须相等。
- 运行环境内所有训练、评测与诊断输入均为已冻结合成样本，诊断结果不参与训练、选模和执行时的动作选择。
