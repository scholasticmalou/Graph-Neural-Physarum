# GenFP 改动 A/B 审查与下一轮交接

2026-12-07。对象：`.worktrees/phase2` 的当前工作树、[本轮报告](GENFP_DIAGNOSTICS_AND_FIRST_CHANGE_2026-12-07.md)、冻结诊断脚本与结果。本文是独立审查意见；原报告、生产代码、测试及权重保持不变。本轮只复核代码、解析已落盘结果、执行结构测试与梯度反例，没有启动重训或重跑主表。

## 1. 判断

**支持 A 优先；B 先修折点状态梯度，再重训。** 两项都针对共同优化层，不需要水网专用神经头，符合统一理论、共同模型形式和分域物理解算的主线。

| 路线 | 本轮证据 | 下一步 |
|---|---|---|
| A：共同初试步幅 `active_cap8` | 冻结水网权重下，15 步目标改善，50 步近似平衡比例提高；高残差停滞与长轨迹末态达标仍需改进。 | 接公共步幅接口，补结构测试；统一固定倍率与神经模型的选模规则，再扫 `c*`、训练五种子。 |
| B：交换参与权重归一化 | 报告中的试探数改善有明确的整体尺度解释；本地缺少该归一化干预的独立结果与入口。折点新增测试遗漏了状态梯度错误。 | 先修 VJP 并补归档，冻结干预复核后再训练 V2.1。 |

主问题仍是：在同一物理信息、材料约束和有限更新步数下，神经模型能否比同算子无学习对照以及现有学习对照交付更好的设计。A 修正所有方法共用的初试尺度，B 校准神经交换参与通道的整体尺度；后续分别测学习净增益和模型竞争力。

## 2. 必须先处理的实现问题

### P1：折点状态梯度错误，会影响多步训练

位置：[交换 VJP](../src/genfp_exchange.py#L526)、[E7 测试](../tests/test_genfp_exchange.py#L376)。

新增前向算子区分了单侧收益，但反向仍只保存 `free_mask`。它将以下两类坐标混成同一种活动约束：

- 盒界固定：`y_i = lower_i` 或 `upper_i`，界值与当前 `x_i` 无关。
- 折点固定：`y_i = x_i`，下一态随当前态一起移动。

后者必须保留状态导数。当前 `backward` 对所有非自由边使用盒界消元；没有自由边时甚至直接返回全零状态梯度。E7 只对 `W` 做 `gradcheck`，因此没有覆盖该错误。

复用 E7 三边例子：`x=(0.30,0.35,0.35)`，`g_right=(2,0.5,0)`，`g_left=(2,2.5,0)`，`eta=0.05`。用 `x=z/sum(z)` 保持预算后：

| 核验 | CPU | CUDA |
|---|---:|---:|
| 原 E1-E7 测试 | 8/8 PASS，5.814 s | 8/8 PASS，34.360 s |
| 新增混合折点状态 `gradcheck` | FAIL | FAIL |
| 状态 Jacobian 最大绝对误差 | 0.650000 | 0.650000 |

前向得到 `y=(0.3822222222,0.35,0.2677777778)`。对第二个输出，有限差分导数为 `(-0.35,0.65,-0.35)`，当前 autograd 为 `(0,0,0)`。另一个二边驻点例子前向在邻域内保持 `y=x`，状态梯度也错误地全部归零。

**修复方向：**候选显式区分自由集 F、盒界集 B、内部折点固定集 K；保留当前固定反馈/固定活动分支的训练契约。在稳定活动分支上，令 A=B∪K，`u` 为上游梯度，有

\[
\tilde u_F=u_F,\qquad
\tilde u_A=-L_{AA}^{-1}L_{AF}u_F.
\]

对 W 的伴随仍使用该消元向量；对状态的梯度则应分别为

\[
(\nabla_x\mathcal L)_F=u_F,\qquad
(\nabla_x\mathcal L)_B=\tilde u_B,\qquad
(\nabla_x\mathcal L)_K=u_K.
\]

上述消元式适用于有自由坐标且活动分支稳定的情形；全折点固定时应验证预算切向上的恒等映射。折点与盒界重合、活动集切换另做单侧测试。验收补上 `(x,W)` 联合有限差分、全折点固定、盒界/折点混合、两步链式梯度，CPU/CUDA 都过。已有 W 梯度和单侧前向测试继续保留。

### P2：固定倍率扫描尚未使用 `feas_norm`

位置：[水网固定倍率扫描](../experiments/run_genfp_factorized_water.py#L145)。当前选择条件仍为 `val_obj < best_val`，`val_feas` 只记录，不参与选择；而神经权重按达标数量优先、逐图归一化目标次优选取。

**A 接入时一并落实：**固定倍率与神经选模复用同一评分函数，归一化分母对所有候选固定，使用原训练内验证集。冻结 `c*` 后供 Fixed 与 Dyn7 共用。旧的 `parsimonious_85pct_scale` 如需保留，应另行标注，不能与实际最优 `c*` 混称。`feas_norm` 是选模规则，不应在这一轮同时修改训练损失。

### P2：B 的冻结干预尚缺可复核归档

本地 [通道定位 JSON](GENFP_EXCHANGE_V2_CHANNEL_LOCALIZATION_2026-12-07.json) 只有 `ref_only / part_only / local_only / full_v2`；[定位脚本](../experiments/diagnose_exchange_v2_channels.py) 也只有这四种模式。`x_lse_conserved` 的数值目前只见于报告，未找到对应入口、逐图输出或独立 JSON。

将实际运行脚本、命令、权重和源码指纹、逐种子逐图结果补回归档，再据此确认 `26.6 -> 22.1` 次试探及 `+0.096% -> +0.053%` 的目标差。这一步优先同步已有产物，缺失时才补冻结推理。

## 3. A 的实证读数与解释

以下直接取自[已落盘 JSON](GENFP_WATER_LINEAR_ACTIVE_SPAN_FROZEN_2026-12-07.json)。目标变化按脚本对同一模型旧 `span` 轨迹的配对相对差计算，负数更好；`best_service` 目标只在双方都找到达标解的配对项上计算。Unit/Fixed 各 24 图，Dyn7 为 5 种子乘 24 图。

| 水网对象 | T15 LAST 目标变化 | T15 BEST 目标变化 | T15 试探次数 | T50 近似平衡率 | T50 高残差停滞 | T50 LAST 达标率 |
|---|---:|---:|---:|---:|---:|---:|
| Unit | -2.293% | -2.369% | 19.54 -> 24.38 | 45.8% -> 70.8% | 4/24 -> 3/24 | 95.8% -> 91.7% |
| Fixed 1.5 | -1.276% | -1.420% | 21.04 -> 25.83 | 50.0% -> 62.5% | 4/24 -> 5/24 | 95.8% -> 91.7% |
| 冻结 Dyn7 | -1.651% | -1.175% | 21.03 -> 26.34 | 49.2% -> 64.2% | 23/120 -> 24/120 | 95.8% -> 95.0% |

T15 LAST 达标率分别保持 `95.8% / 95.8% / 95.0%`，BEST 达标率均保持 `95.8%`。因此 A 的准确结论是：**初试尺度修正改善了短步目标和多数轨迹的平衡速度，代价是多约五次候选试探；高残差尾部仍需解决，长轨迹末态服务有退化。** 这是继续 A 的依据，也是下一轮需要保留的失败观测。

线性检查总体变化很小，但原报告的“零回退”应改为实际读数：Fixed 全体相对自身 `span` 为 `+0.00962%`；Unit 密集组为 `+0.04219%`；Dyn7 全体为 `-0.00289%`。是否可接受按预设非劣界裁决，不能写成所有组严格改善。

数学上，未截断的可动收益差为

\[
\Delta_{\rm move}=\left[\max_{x_i<u_i-\tau}g_i^+
-\min_{x_j>\ell_j+\tau}g_j^-\right]_+ .
\]

在 `g^- >= g^+` 下，同一坐标的候选差非正，取正部后与合法两边交换残差一致；空集合按零处理。它使用盒界数值容差。实际代码的完整极差是 `R=max(g_left)-min(g_right)`，原报告对旧 `span` 的单侧上下标写反。

`active_cap8` 使用 `D=min(R,max(Delta_move,R/8))`。所以精确交换残差是 `Delta_move`，D 是由它构造的**有界初试尺度**；上限 8 是本轮比较 4/8/16 后选定的工程参数。结构测试需覆盖常量收益、空可动集、单条自由边、折点、边界释放、padding/重排、共同收益平移以及正尺度变换。预算和盒界仍由原候选算子执行。

## 4. B 的机制应改称“参与质量归一化”

令旧参与分数为 s，`Z=sum_i x_i exp(s_i)`，新分数 `s'_i=s_i-log(Z)`。则

\[
p_i=x_i e^{s'_i},\qquad \sum_i p_i=1.
\]

它归一化的是参与质量。即使没有局部通道，去掉对角后的交换总权重也是

\[
\sum_{i\ne j}W'_{ij}=\alpha_0\left(1-\sum_i p_i^2\right),
\]

随参与分布改变；加入局部调制后还会变化。建议展示名称使用“材料份额加权的参与归一化”，配置键可以保留 `x_lse_conserved` 兼容。

**关键的同状态恒等式：**只改这个归一化、其余读出相同时，包括局部通道在内有 `W'=W/Z^2`。因此冻结干预直接检验的是状态相关整体步幅校准；各交换对的相对比值保持。该修正很有价值，但稀疏锁边、交换几何与种子方差是否改善，需要重训后的数据回答。

无权 `mean(s)=0` 也不保证 Z 大于 1。例如 `x=(0.9,0.1), s=(-0.5,0.5)` 给出 `Z=0.7107497`。本轮“参与通道增加密集试探”的观察支持校准它，不能由无权归零直接推出必然电导膨胀。

还有一个容易混入的训练改动：[当前正则](../src/genfp_exchange.py#L664) 使用 `mean(s^2)`。旧 s 均值为零，归一化后若直接使用新分数计算，则

\[
\operatorname{mean}((s-\log Z)^2)
=\operatorname{mean}(s^2)+(\log Z)^2.
\]

为了只测归一化，保持原中心化分数的正则不变，或明确用同一方差形式；这轮不同时拆分正则系数、增加头或更换交换几何。归一化计算使用有效边上的 `logsumexp(log(x)+s)`，测试零初始化恢复、权重正性和对称性、置换/padding 不变性及 `W'=W/Z^2`。

## 5. 下一轮执行顺序

1. **A 工程接入。** 公共初试尺度函数供熵更新和交换更新调用，保留 `span` 默认复现路径。将模式穿透训练、验证、推理、检查点与运行配置，不能只在诊断脚本换公式。训练/选模/主表各阶段的 warm/cold 设置显式记录并保持原协议；同表对照使用相同设置，不在这一轮顺便改训练暖启动策略。
2. **A 选模与训练。** 用训练内验证集、共同 `feas_norm` 规则选新 `c*`，冻结后重训五种子 pointwise Dyn7。Fixed 与 Dyn7 使用同一 `active_cap8`、初值、物理适配器、T=15、容差和交付口径。分别报告学习净收益、达标覆盖、LAST/BEST 与试探成本。
3. **A 数据验收。** 24 图水网与 48 图线性已经被多轮用于诊断/方案选择，继续用于回归；另冻结同分布新合成留出图作正式候选验证。按图与种子配对，区间计算保留图/种子依赖，不能把 120 条轨迹当成 120 张独立图。BEST 目标的共同达标交集、双方独有达标与均未达标数量一起报告。T50 继续从同一条轨迹取快照，补 LAST/BEST 服务与停滞尾部；不另启硬时限或零容差实验。
4. **B 修复与归档。** 修复上述状态 VJP；前向迭代耗尽时也应显式核验 KKT，不能仅凭预算/盒界合格认定子问题精确求解。补齐 `x_lse` 冻结干预的实际产物。修复后的算子同时用于旧归一化和新归一化，冻结比较只切换参与归一化。
5. **B 五种子训练。** 保持线性 `span` 与其他训练设置固定，避免叠加 A；保留两个通道及原正则。主要比较同协议 Dyn7 的 T15 目标、稀疏种子尾部、试探次数与 T50 残差。`~22` 次是已有报告给出的目标，不是预先保证。旧 V2 权重继续用于冻结干预；若要单独归因归一化的训练效果，对照也需使用修复后梯度。与 Dyn7 比完整候选的竞争力不要求重训无关外部基线。
6. **主表。** 候选验证通过后才冻结架构和分域权重，评既有三组；真实线性继续从合成 `0.5/0.5` zero-shot。现阶段仍不新增物理域或扩展外部基线。

## 6. 反例复现与溯源

环境：项目根目录 `.venv/Scripts/python.exe`，PyTorch `2.11.0+cu128`。在 phase2 根目录执行原测试：

```powershell
& ../../.venv/Scripts/python.exe tests/test_genfp_exchange.py --device cpu
& ../../.venv/Scripts/python.exe tests/test_genfp_exchange.py --device cuda
```

下面脚本可通过该解释器的标准输入运行。只调用当前实现；把 `device` 改为 `cuda` 可复现 CUDA 失败。

```python
import runpy
import torch
from src.genfp_exchange import material_exchange_step, attach_exchange_gradient

device = torch.device("cpu")
ns = runpy.run_path("tests/test_genfp_exchange.py")
ns["_make_chart"].__globals__["DEVICE"] = device
chart = ns["_make_chart"]([0.05] * 3, [0.9] * 3)
kw = dict(dtype=torch.float64, device=device)
z = torch.tensor([[0.30, 0.35, 0.35]], requires_grad=True, **kw)
gr = torch.tensor([[2.0, 0.5, 0.0]], **kw)
gl = torch.tensor([[2.0, 2.5, 0.0]], **kw)
W = torch.tensor([[0.0, 0.4, 0.6], [0.4, 0.0, 0.5], [0.6, 0.5, 0.0]], **kw)

def f(z):
    x = z / z.sum(-1, keepdim=True)
    c = material_exchange_step(
        chart, x.detach(), gr, W, left_share_benefit=gl, eta=0.05,
    )
    return attach_exchange_gradient(
        chart, x, W, c, gr, eta=0.05, left_share_benefit=gl,
    )

# Current implementation prints False. Correct implementation must print True.
print(torch.autograd.gradcheck(
    f, (z,), eps=1e-6, atol=1e-4, rtol=1e-3, raise_exception=False,
))
```

本次审查时的 SHA256：

| 文件 | SHA256 |
|---|---|
| `src/genfp_exchange.py` | `DE0D13B6E94975F6E6A5773C526BCD6339F45F70AE48600717058BD363E246A6` |
| `tests/test_genfp_exchange.py` | `766936C64F9E5B6D531010A1FA1D2F1BF9CC7AB4CE1343FB60B32F09302304B8` |
| `experiments/test_active_span_frozen.py` | `4A1BFF6F45BD26741CAB1BFA5AC75A57DFE0967C91594EBCACDFEA22E5E6A4D8` |
| `GENFP_WATER_LINEAR_ACTIVE_SPAN_FROZEN_2026-12-07.json` | `6E9D5257929A934AFB564C9FA60B9F8DB14A4E03D0265883DD9A6EF1FBDF9FB8` |
| `GENFP_EXCHANGE_V2_CHANNEL_LOCALIZATION_2026-12-07.json` | `16BFB628B903249EDAA252BBF634B9C5F1049FA3768D39E6B1BFBBD41ADD40EA` |

证据范围：原结构测试与新增梯度反例已在本机执行；A 的整批数值来自现有 JSON，没有重复运行；B 归一化后的整批数值目前按原报告记录，等待原始产物补齐。
