# P2-X15 | 实际交换尺度控制的实现与复算

[冻结协议](../../protocols/GENFP_MICRO_RADIUS_2026-12-15.md) · [理论 §4.20](../../../docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md#420-同一方向上的比例与交换尺度) · [X14 执行层](P2_EXECUTION.md) · [结果](../../../results/GENFP_MICRO_RADIUS_2026-12-15.md)

## 运行方式

实验室 `lab:/mnt/data01/Zhangxuheng/bioai_micro_radius_20261215_EOgYCZ`。本地 `archive/micro_radius_20261215`。父模型和参照读取封存副本，逐管物理字段在实验室 `fields/`。沿用 [X12 环境变量与解释器](P2_DUAL_PATH.md#顺序与成本定义)，复制本轮协议、model、gate、fit、eval 到新目录，不在历史目录重跑。历史代码的环境包括原 X7、X9、X10、X11，并设置：

```bash
export GENFP_X12=/mnt/data01/Zhangxuheng/bioai_micro_dual_path_20261215_tip1qq
export GENFP_X14=/mnt/data01/Zhangxuheng/bioai_micro_execute_20261215_NQrz5H
export CUDA_VISIBLE_DEVICES=2
"$PY" -B -u p2_x15_gate.py
"$PY" -B -u p2_x15_fit.py
"$PY" -B -u p2_x15_eval.py
```

取回程序、协议、训练和评估摘要及其指纹，在工作树根目录复算：

```bash
python -B experiments/extensions/microvascular/p2_x15_stats.py --dest report
python -B experiments/extensions/microvascular/p2_x15_direction.py
python -B experiments/extensions/microvascular/plot_p2_x15.py archive/micro_radius_20261215
```

## 对照与核查

1. [模型](p2_x15_model.py)。从同种子 X12 L-Path 读入全套方向权重，用 X14 特征与参数初始化。12→16→1，均为 225 个参数。Ratio-10、B-State 都将总搬量和最大单管相对步幅置零，故对应 32 个输入权重无数据梯度；B-Const 将所有通道置零。实际搬量 M 始终用真实份额差算，不从压缩输入反解。尺度头的输出首先转为对数尺度，按协议算执行比例，$u<10^{-4}$ 时用 $1-u^2/3+2u^4/15$ 避免 0/0。动作选择不调用目标梯度。
2. [门控](p2_x15_gate.py)。比例组初始状态与原 X14 初始轨迹逐位相同，两个尺度组也互相逐位相同；强制原幅复现 L-Path，强制零动作返回原位。激活后复核方向翻转、边重排和填充，额外检查极小和极大位移、预算、盒、同管误差、跨拍和参数梯度。各设备 1,920 次训练批平衡，解析与自动微分的最大搬量导数误差 $1.11\times10^{-16}$。末拍读出扰动导数 0.062762649、CPU/CUDA 中心差分 0.062762651 / 0.062762646，末步功率对首步读出的最大绝对导数 0.10216。
3. [训练](p2_x15_fit.py)。沿用同一 X14 训练协议和 X9b 有界目标，完整反传时保留方向与物理对前步的依赖，仅执行头更新。沿用 X14 的共享参数视图求逐样本梯度，并同显式 VJP 验证。每条梯度限幅到 1 后在 8 条轨迹上取平均。每个进程 CPU 双精度一线程，共六进程；从同种子同批次配对，未使用评测结果选轮。目录名末位为种子，如 ratio100 是 Ratio-10 种子 0。E0 梯度是同批同初态的自检，不用来调尺度。
4. [评估](p2_x15_eval.py)。只在六份 E24 封存后抽取原 24/42 及独立 42、150、300 的三类任务。分别复核历史底图及事件、机理方程、起始提议、预算与实际运动、服务标签、目标、反馈索引和 GRU 写入。两跳响应不是精确解。按已执行点计算并在下一拍引入的误差，另以独立流量扰动公式逐拍重建；最后一次动作没有下一次误差观测。
5. [统计](p2_x15_stats.py)。X14 旧参照从同批原始路径表读取，先核验哈希，再逐条匹配种子、批次、索引、图签名、闭塞边和初始功率。按底图整簇配对重采样，固定种子 1214，5,000 次。功率表按共同达标终点的平均对数比换回百分比，avg 为三侧等权。R-Q 仅用于旧面板，Unit 单份计数。报告 T1 / T15 是同时达标且降耗，D、N 只数服务达标。

## 表头

以下 SHA-256 分别为结构门、六组训练、正式评估和首步物理界文件：

```text
9a3288d198ac3d0e1f754d1de0b2ed0b357f72cd323bc40887d9c6e33a2dde1d
9743a1e6b7c794998278ea366e142d405219b10348699a87e195af63941cd8d3
a49bec44e26479cd64eccffb203f566e9acc32cf687605a500e52c9cedce8044
1bcf4c2037461b6365d0d2ce72fc6be13febc4c6ae997ff29402eba9597932bf
```

**封存信息。** CPU/CUDA 门控末态份额最大差 $4.29\times10^{-14}$。训练 147,456 次前向平衡，评测新增 42,912 次，门控 3,840 次。首次评测入口未正确引用父模块的封存清单，导入即退出，未开任何评估轨迹。修正引用后复用全部冻结权重。90 个原始场已复读校验；评估最大守恒残差 $5.02\times10^{-11}$ 以内、反馈复算最大偏差 $8.44\times10^{-15}$，没有启用高精度替代求解。

**事后定压归因。** 在同一实验室目录执行 [p2_x15_initial.py](p2_x15_initial.py)，只读 radius 两种子的十份原始完整定压记录，取第一步。加载原图材料和血细胞比容，按实际导通公式求局部弹性。用中心差分独立核对，最大误差 $3.17\times10^{-11}$；用已执行点核对有限步能量上下界。无新平衡、无目标伴随，弹性仅作离线核查。在本地归档根目录放置初始表后执行 [p2_x15_direction.py](p2_x15_direction.py)，核对 6 组同起点采纳度，补上均匀组合方向。STAGES 是合并后的表，source、full、uniform、original、proposal 依次表示基本、边界、均匀组合、原 Soft、含 Path 候选的归一化方向导数。lower、upper 为相对初始功率比减 1，actual 为已执行点的实测变化，failed 仅判首步是否没有降耗。

- BOTH 对同一底图或闭塞事件取两种子成功交集后再配对，按底图重采样。WINDOW 限定动作前全图达标，按三个五步区间计实际搬量和失守次数，跨行平均按 n 加权。

- VERDICT 给出完整图双赢、交集及闭塞验收。PANELS 为 D、N、event 三侧单列。PATHS 是逐路径结果与 16 个状态标签，PAIR 按底图和种子将 D/N 一对一对应。CHANGE 按保持、恢复和双赢等计新增与丢失，value、lo、hi 为百分点及 95% 配对区间。
- POWER 的 n 为双方共同达标轨迹数，cheaper 是其中前者功率更低的数量。COMMON 进一步把 X14 状态头、Ratio-10、B-Const、B-State 的共同达标交集固定，统一与 X14 状态头比较，避免不同分母。条件效率不代替达标率。
- CONTROL 从每组自身轨迹按当前余量和单步事件汇总。b、plan、move 是预算百分数，alpha 是实际比例。capped 数拟议搬量大于尺度的动作（不是硬截断）。elasticity 是固定上下文的实际搬量弹性。predicted 统计前 14 步实际执行点的预演负余量，flags 则用全部 15 步的未缩放提议判断。旧 X14 的实际执行预演另见其校准表。
- STEP 记录逐动作分侧均值与失守、恢复数；TIMING 逐轨迹记录同一首次失守前一拍、本拍及后一拍。两表的 move、plan 按百分数，余量无量纲。TRAIN 的 safe/deficit 按动作前是否全图达标划分，汇总同一轮中所有训练样本；固定尺度的轮内值可能随优化器更新。COST 只计新增评估，已有参考不重复记账。
