# GenFP shared v1

单一神经适应律，两个独立种子，每次只加载其中一个完整模型。推理依赖 Python、PyTorch、NumPy、SciPy、NetworkX。实验室验收使用 Python 3.12、PyTorch 2.8、FP64；不需要旧实验路径、训练脚本、联网或数据库。主工作树中从含 src 的目录运行。独立包解压后直接从根目录运行。

## 最短示例

```python
from pathlib import Path
import torch

from src.genfp import GenFP, Task, design
from src.datasets import generate_delaunay_dataset
from src.material_coordinates import MaterialCoordinates
from experiments.transport_adapters import Linear

weights = Path("models")  # standalone release
if not weights.is_dir():
    weights = Path("archive/genfp_release_20261216/models")  # research worktree
model = GenFP.from_checkpoint(weights / "genfp_shared_seed0.pt", expected_seed=0)
g = generate_delaunay_dataset(2, 12, 12, num_scenarios=1, seed=43, dtype=torch.float64)
chart = MaterialCoordinates(g.lengths, g.budget, g.edge_mask, .5, .25, 2.)
x = chart.to_shares(torch.ones_like(g.lengths))
problem = Linear.from_batch(g, chart, x)
result = design(model, problem, Task(), steps=15)
print(result.best_at.tolist(), result.success[-1].tolist(), result.calls)
```

- 新入口是 src.genfp.GenFP。无参构造是完整架构的新初始化，推理应调用 from_checkpoint；旧 src.genfp_unified.GenFP 是历史基类。每份 .pt 都包含完整网络、数值配置、来源与权重指纹。加载时严格检查结构、精度和指纹，默认冻结。对来源不明的文件先比对发布方 SHA-256。
- 输入是已声明预算的有效材料份额，不能直接传物理直径。新路径不静默投影非法起点。设备迁移需模型与物理输入一起迁移。每个批次成员独立设计，不将多工况视为多张可独立改造的图。
- 低层单步为 y, history, info = model(task.policy_input(obs), chart, x, history)。首次 history=None。只调用一步时使用 adapter.observe(x, reference=True)，不能将末态仅评分用的省略参考场快照当成下一步输入。
- design 为独立、无梯度的推理轨迹。默认 15 次更新、16 次负载平衡，返回按步排列的 shares、原始 power、可用时的 potential、cost、无量纲 margin 和 success。最后一次只求评分需要的物理场。calls 分列满载、完整参考、参考回代和切线正向与转置列。
- feasible 表示达标；success 另要求相对初态改善。Task(recovery=True) 改用恢复达标判据，保持仍由 held 单列。best_at 在全部已评分可行结构（含初态）中取最低成本、同分取早，失败为 −1，best_shares 在失败行是 NaN。回选不改闭环。只取 result.best_at >= 0 的行执行下游操作，不要把 −1 当末态索引。

## 物理与目标

- Linear.from_batch：标准单需求电阻图；显式固定势及注入用 Linear(chart, initial, topology, fixed_values, loads, service=..., nodal=...)，nodal 为归一化源权重除以 10，配 Task(Goal.MIXED, power_weight=w)，w 为逐图向量。混合代价为 w log(P/P0) + (1−w)(u−u0)/10。单独使用 Task() 以功率评价。
- Water(batch, chart, initial, head_scale=...)：支持单需求条件、多定压源、逐点最低水头。开发面板尺度为 70 米，不能当成所有网络的默认水头。异头需要额外完整空载求解。多情景和非零事前故障权重显式拒绝。
- Microvascular(batch, initial, occlusion=...)：固定已知损伤，灌注服务位于边；是否用恢复判据由任务指定。
- Thermal(network, initial)：单图稳态导热与辐射，使用 Task(Goal.TEMPERATURE) 评价热源加权温升。初始和参考状态使用同一拓扑、非零辐射边界及相同材料。目标与任务从 src.genfp 导入，适配器从 experiments.transport_adapters 导入。

此版本只覆盖单个物理工作点的有限预算设计。未定义跨需求或事前 N−1 的公共材料更新。旧分域模型的迁移成绩不自动继承。
