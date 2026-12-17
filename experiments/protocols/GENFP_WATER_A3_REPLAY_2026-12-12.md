# A3 实际运行与复查

研究判据见[训练前冻结协议](GENFP_WATER_A3_2026-12-12.md)。用 lab 上独立的空目录，prior 指向原 A2，a1 指向原五城只读归档。沿用 A2 的 src、experiments、archived_w1、panels.pt、fresh.pt、d2，和 A1 的 archive、baseline、evaluate_genfp_water_a1.py。新增 A3 文件；A2 continuation 只开放可选的断点输入。不传 cut 时保留原行为。

在当前运行目录下，先验原归档的输入与权重，再并行启动种子 0、1 的重放和冷训进程。评测队列等待四份 manifest，实际评测读取冷臂 E12 和归档结果。以下为等效复现命令，限新目录使用。

```bash
export PYTHONPATH=.:experiments PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
py=/home/ices204/anaconda3/bin/python
mkdir starts out logs eval
(cd prior && sha256sum -c inputs.sha256 --quiet && sha256sum -c eval_inputs.sha256 --quiet)
sha256sum experiments/train_genfp_water_a{2,3}.py experiments/GENFP_WATER_A3_2026-12-12.md prior/out/switch*/e12.pt > inputs.sha256
for s in 0 1; do
    for a in replay cold; do
        "$py" -u experiments/train_genfp_water_a3.py "$a" "$s" > "logs/$a$s.log" 2>&1 &
    done
done
bash experiments/queue_genfp_water_a3.sh || exit 1
wait
for k in 0 1 modena pescara hanoi; do
    "$py" experiments/audit_genfp_water_a3.py "$k" || exit 1
done
"$py" experiments/summarize_genfp_water_a3.py
```

## 读数

| 字段 | 训练切点 | D2 推理切点 |
|---|---|---|
| static / static_reset | 原 A2 常态续训 | 继承 / 重置 |
| cold_reset / cold | 同一受损起点，GRU 清零 | 重置 / 反事实继承 |
| switch / switch_reset | A2 原断管续训 | 继承 / 反事实重置 |

主对照是 cold_reset 对 switch；两者切点后均继续写记忆。switch_reset 检验训练后临时移除历史的敏感性。cold 检验没训练过继承却强行加入历史的效应。训练数据由前缀模型生成，冷臂可以使用已经分配好的材料，但读不到故障前的 GRU 状态。

比较交付时用双侧达标样本。拆分耗散时取上述六列与 Unit 均达标的同一批样本，分别报告常态续训继承、常态续训重置两个参照。记 S、C、A 为常态续训、冷训重置、A2 继承的几何均值耗散，则 log(A/S) = log(C/S) + log(A/C)。第一项包含受损、锁管、应急规则和已优化材料上的训练；第二项是固定这些训练起点之后，提供历史的净增量。两个分量反向时读差额。95% 区间按底图重采样，同时保留种子、等异头和同一图的全部事件。

另做两项事后解释。1. 保留正式 31 格累计欠压分数；用 D2 既有的 area_without_probe_slots 将空载等待格剔除并用末态补齐，只拆等待成本，所有材料动作不变。2. 从封存材料重解训练切点和三城逐步物理状态，统计至少一个需求工况下欠压的非库节点占比。训练按原应急 1e-6 m，三城按原常态 1e-4 m。后两项均不影响权重选择。
