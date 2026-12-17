# DiOpt 输运任务适配

**2026-12-08 状态：已停止，退出三组主表。** 下文保留原适配与复核命令。五个种子的监督权重和阶段验证均已归档；最终比较权重未训练完成。[任务匹配审查与归档](../../results/GENFP_DIOPT_IMPLEMENTATION_2026-12-07.md)。

2026-12-07。本文档对应水网、合成线性和真实线性迁移的外部学习基线。作者论文是 Ding 等的 *Diffusion-based learning framework for Constrained Nonconvex Optimization with Weighted Bootstrapped Refinement*，ICML 2026。使用作者去噪网络、加噪损失与反向采样，在输运任务上实现论文算法 1 的训练流程。[PMLR 论文](https://proceedings.mlr.press/v306/ding26aa.html) · [固定版本源码](https://github.com/wadx2019/diopt/tree/036ca60d0f64bb080ad450949dae0e5605b460fb)

## 方法与参数

| 部分 | 本实现 |
|---|---|
| 作者运行时 | 固定 Git 版本，核验 MIT 许可与源码的 Git blob。直接调用作者的 `DiffOpt.train`、`Diffusion.sample_n`、`QAdv`，并从同一版本的 `method_new.py` 加载原 `Buffer` 类。去噪器为作者的 512 隐单元 MLP。[固定源码](https://github.com/wadx2019/diopt/tree/036ca60d0f64bb080ad450949dae0e5605b460fb) |
| 训练 | 监督阶段使用论文式 8 与作者的去噪损失。自举阶段由作者训练器控制目标步和可行性步的交替、采样、缓存以及优势加权。任务回调沿用原 ACOPF 权重的系数 0.1 和指数上截断 2，代入本项目的目标与违规。[任务回调](diopt_author.py) |
| 推理 | 每图独立采样，完整评估每个候选。优先可行候选中原目标最低者，全未达标时返回违反量最小的已解算候选。所有物理解算都失败时记录失败。 |
| 默认预算 | 论文表 6 给出 100 次去噪、训练采样 16、推理采样 64、10000 轮、监督占比 0.2、噪声倍率 1。Adam 学习率 0.0003、梯度裁剪 2、余弦噪声日程及 batch size 200 取自作者代码。对当前水网的 64 张训练图，每个自举 epoch 一个 batch。 |
| 主表权重 | 使用第 10000 轮返回的 `policy.pt`。第 2000 轮保存 `supervised.pt` 和固定验证集的候选评分作为阶段观测，两阶段的终点在开训前确定。每份检查点记录输入、代码、配置和权重指纹。旧的五轮先导使用其原评估逻辑读取。 |

## 任务映射

模型条件包括图连接、管线长度、材料预算、边界及任务参数。水网另给出全部需求工况、粗糙度、水源水头、高程、节点最低水头和可故障边。标签、参考设计与 GenFP 的学习通道均留在条件以外。

共有 $m$ 条有效边时，模型生成前 $m-1$ 条边相对最后一条边的对数份额。令 $p_i=L_i/\sum L$，$d=\log[\max_i(u_i/p_i)/\min_i(\ell_i/p_i)]$。对 $a_i\in[-1,1]$、$a_m=0$，通过 $x=\operatorname{softmax}(\log p+d a)$ 恢复全部材料份额。这是对原预算等式的变量消元。所有可行份额都有逆像 $a_i=\log[(x_i/p_i)/(x_m/p_m)]/d$。盒界仍按原任务检查，超界候选保留实际违反量。这个任务坐标是本项目的适配选择。

线性设计的条件用全部负荷工况的二阶矩。对任一候选设计和任一指定故障，平均耗散等于 $\mathrm{tr}(L^+DD^\top/K)$，其中 $D$ 的列是各工况注入。这样同一权重可表达不同数目的 OD 工况，评分器仍使用原始 $D$。水网提供逐工况负荷。正式网络容量按公共问题尺寸取水网 512 节点、512 边、4 工况，线性 320 节点、512 边。水网五城和 32 个真实线性案例的输入均在对应范围内。固定维度 MLP 的槽位有顺序，训练中未出现的有效槽位在跨规模推理时需要外推。超容量案例会单列并计入总实例数。

水网评分复用项目 GGA、名义与故障归约，材料约束容差为 `1e-10`，常态压力容差为 `1e-4 m`。故障目标按城市协议配置。训练标签由 SciPy SLSQP 在原目标、同一预算、盒界及常态逐节点/工况压力约束下求得。记录每图最好的已核验迭代、终止状态、目标评估次数和 GGA 成本。可行标签参与监督学习，全部训练实例参与自举。达到迭代上限的标签按已找到的解使用。

## 使用

权重训练前需要 PyTorch、NumPy、SciPy 和 NetworkX，可沿用项目环境。首次 `fetch` 需要网络，此后的训练与评估直接校验本地缓存。正式单种子长训练前可以用 `--epochs` 指定先导预算，权重保存实际训练轮数。下列命令采用发表版默认采样预算。

在 phase2 工作树根目录运行，原始数据路径与现有三组协议相同。命令中 `water-s0` 对应单个训练种子。

```powershell
python experiments/baselines/run_diopt.py fetch
python experiments/baselines/run_diopt.py freeze-inputs --domain water --out results/runs/diopt/water-inputs.pt
python experiments/baselines/run_diopt.py labels --domain water --split-data results/runs/diopt/water-inputs.pt --out results/runs/diopt/water-labels.json
python experiments/baselines/run_diopt.py train --domain water --split-data results/runs/diopt/water-inputs.pt --labels results/runs/diopt/water-labels.json --seed 0 --out results/runs/diopt/water-s0
python experiments/baselines/run_diopt.py eval --checkpoint results/runs/diopt/water-s0/policy.pt --split id --out results/runs/diopt/water-s0-id.json
python experiments/baselines/run_diopt.py eval --checkpoint results/runs/diopt/water-s0/policy.pt --split water-real --out results/runs/diopt/water-s0-cities.json
python tests/test_diopt_baseline.py -v
```

线性训练用 `--domain linear --linear-task suite_a_fullcover` 或项目其余三套线性任务。合成留出入口接受 `id`、`ood50`、`ood100`（按任务协议）及水网 `ood42`。真实线性评估用同一份 Suite A 权重，分别传 `--split sndlib`、`ieee`、`tokyo`。可用 `--case` 单选实例。训练标签跨种子复用，按输入指纹与目标复评分锁定。

输出包含原生设计、份额、全部候选的目标与违规、候选索引、解算失败记录、GGA 调用与累计工况、推理时间。论文采样预算与 GenFP 的 15 次材料更新各自保留原单位。水网服务和材料两者均满足才算可行。

训练参考解来自本项目的 SLSQP 标签。缓存初值按实际材料和服务可行性赋分。对已核验的可行解，评价回调按原目标从小到大排序；在非负目标上用 `1/(1+J)` 保留作者 sigmoid 的排序，避免水网大数值使多个不同的目标在浮点下同为零。自举损失仍使用作者的候选优势权重。跨机器复核使用相同的输入张量包，逐图检查训练标签，验证阶段核对检查点中的验证图指纹。
