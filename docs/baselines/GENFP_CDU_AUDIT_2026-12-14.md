# CDU | 多步图约束优化近邻的源码与预算审查

2026-12-14 · [固定提交](https://github.com/SMRhadou/CDU/tree/09d5943f834cb029c1e8e3964ff355411e0ed66f) · [静态核验程序](../../experiments/baselines/audit_cdu_sources.py) · [配置与源码指纹](../../results/GENFP_CDU_AUDIT_2026-12-14.json)

**建议有条件纳入无线分支的共同任务适配，角色为通用多步约束学习近邻。QP 分支用于原方法核查，不作为微血管、非凸线性输运或水网的直接对手。** 无线分支可以在推进时读取实际服务响应、更新逐对象乘子；与 P2 的“根据反馈重新分配资源”有实质交集。但原生代码没有共享材料预算、管流平衡与异质目标管掩码。需要明确标为 CDU 适配，单列终态与成本。这轮只审查，未运行作者代码、拟合或宣称原文复现。

## 1. 版本与原任务

- [ICASSP 2026 记录](https://doi.org/10.1109/ICASSP55912.2026.11463159)对应 *Unrolled Graph Neural Networks for Constrained Optimization*。[会议稿 §6](https://arxiv.org/pdf/2509.17156v2#page=3)中的实验是带整数来源约束的 QP **连续松弛**，n=80、m=45、r=10，原始与对偶各 14 个展开层。不能把后续无线表说成会议论文结果。
- [仓库 README](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/README.md)指向 *Unrolled Neural Networks for Constrained Optimization* 的[长文 v2](https://arxiv.org/abs/2601.17274v2)。以下按长文 §V–VI 和本次 Git 对象核查；项目中此前把两个版本合写为 ICASSP 的地方据此更正。
- 两路都是**原始网络按当前乘子给出候选，对偶网络据此更新乘子，再调用原始网络**。作者对训练过程加入逐层下降、上升或违约演化约束，和测试样本逐个满足硬服务门槛是两种命题。[长文方法](https://arxiv.org/pdf/2601.17274v2#page=3)

### QP 路线

[脚本入口](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/scripts/qp/01_data.sh)生成 n=1000 原例。目标为 $\tfrac12 x^\top P x + q^\top x$，线性不等式 $Ax\le b$。562 行基础约束加 125 对上下界，共 812 行。文件名中的 MIQP_True 与构造见证的 ±1 **不代表求解时强制定点取整**；[生成器](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/qp/exp/data/gen_1k.py#L15-L32)用连续变量和 CLARABEL 生成参考。图算子由 P、A、转置和零块组成，能直接给定变量与约束的关系；微血管的压力消元后没有同样的固定线性 A。[长文 §V](https://arxiv.org/pdf/2601.17274v2#page=8)

[Table I 入口](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/qp/exp/analysis/table1_rows.py#L23-L57)先算高精度 ADMM 参照，构图后丢掉保存参考乘子的首列，再用 no_grad 取最后输出，不做候选可行性修复。参考求解不进入网络。按[配置](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/qp/aux/config/n1000_I.toml)与[推理循环](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/qp/core/nn/gnn.py#L227-L267)，16 次乘子更新，17 次原始网络，每次 4 个原始块，共 68 块；非 68 次物理平衡。乘子默认随机初始化，Table I 固定随机种子。输出按目标差、归一违约和互补指标衡量，不是全样本可行率。

复现要额外处理两个偏差：[训练脚本](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/scripts/qp/02_train.sh#L12-L34)默认传入 100 轮，配置文件单独读为 400；[构造器工厂](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/qp/utils/utils_training.py#L11-L14)按位置传入 K_D 再传 nGNNLayers_D，而 rolloutGNN 的签名顺序相反。按该提交的调用链，对偶块实际构造为 **1 子层、3 阶滤波**，与[长文 §V 的 3 子层、1 跳](https://arxiv.org/pdf/2601.17274v2#page=9)不同。原样复现需记录这一区别，不默改源码后混为同一结果。

### 无线功率路线

[原任务](https://arxiv.org/pdf/2601.17274v2#page=11)：给定干扰信道，逐发射机 $0\le p_i\le P_{\max}$，部分接收机有最低速率，默认最大化总速率。不是固定总功率，默认也不是最小化发射功率。默认 100 对，约束比例 0.5，最低 1.5 bps/Hz；[实现](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/core/modules.py#L90-L110)按排列前缀设置阈值，其他乘子保持为 0。原始块从零起步，四次图残差与按 Pmax 缩放的 sigmoid，保证盒界而非 QoS。对偶端变量与功率等长，需注意发射机与接收机数量相同及约束前缀的假设。

[真实调用链](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/core/trainer.py#L64-L106)：乘子从随机初值开始；每轮只取原始网络的最后一组功率计算速率，记录拉格朗日量，调用对偶图网络并用 ReLU 截断。**虽然对偶 forward 第三个形参名是 p，调用点传的是 rates**。这意味着物理反馈应给实际服务量，而不是只给拟议管径。[默认参数](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/main.py#L35-L110)

| Table III 的单次 CDU 输出 | 次数 | 核算方式 |
|---|---:|---|
| 对偶图网络更新 | 6 | 每次读取候选的速率 |
| 原始网络 | 7 | 6 次内层查询及末次读出 |
| 原始更新块 | 28 | 每次原始网络 4 块 |
| 速率及拉格朗日量 | 各 7 | 前 6 个速率影响下一次选择，末次用于终态记录 |
| 测试目标反传、硬修复 | 0 | no_grad；不把后接 DA/WMMSE 的行并入 CDU |
| 外部质量复算 | 1 | 计时外再次计算同一输出速率 |

[计时程序](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/compute_study.py#L47-L107)读取最终文件，128 图同批、先预热再三次取中位。随机初值在调用内重采样，质量表用最后一次返回值，不挑三次最优。论文无线毫秒数不换算成管网求解时间。[Table III 入口](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/scripts/wireless/11_table3.sh)

## 2. 训练可承受性

按[默认入口](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/scripts/wireless/01_train.sh)、[循环](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/main.py#L250-L266)、[混合采样及分层损失](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/core/trainer.py#L137-L232)和[经典 DA 取样](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/core/modules.py#L267-L321)，若原样执行默认循环、每个问题每个乘子单计、无缓存，静态折算为：

- 对偶训练 2,000 × 2,048 × 7 = 28,672,000 份速率向量。
- 原始训练在非零的 25 倍数轮进入，共 79 遍 × 256 张图。每图收集 10 × 50 次 DA、128 × 7 次展开、128 × 5 次分层评分（包括零初值），即 2,036 份，合计 41,176,064。
- 共约 6,985 万份，是按图展开的速率向量次数，不是系统调用数或实测时长。它不含验证、反传、计时重复；平移成管网完整解的代价很高。直接缩掉采样或只留最终损失会改变方法，需命名并披露。正式投入前先测真实每批耗时和显存。

## 3. 共同任务适配建议

1. **先判别可比性。** 微血管最接近无线版，因为变量与约束都可以落到边上；水网是变量在边、服务在节点，需要异质映射；线性无局部下限的纯效率任务没有对应的逐服务乘子。不要把原生 QP 或无线数值排进 GenFP 表。
2. **保持方法身份。** 以血管为图变量，目标管掩码替代前缀，阈值按管提供。保持原始与对偶两个展开、候选灌注反馈、非负乘子更新、交替训练和分层约束。目标替换为真实耗散与逐目标流量违约。零原始隐变量解码到共同可行材料起点，使用双方可见的预算盒映射；同时明确这是新适配，不直接复用无线权重。若只保留 GNN 或只套投影，不能称作 CDU。
3. **对齐可见信息与预算。** 使用公共拓扑、材料、边界控制、可见状态和同一求解器；不读目标梯度、参考材料或闭塞真值之外的标签。六轮默认配置下，每个外层候选与末次读出各解一次，共 **7 次完整平衡**（另计初态，末态可复用）。离线复评分开；若给每个原始内块都求解，则已变更方法。和 MicroO 的 T15、16 个状态不能写成等步等时。优先列固定原生深度及完整解预算相同的截点，暴露不同的神经计算。CDU 中间功率是求解候选，不天然等同于执行过的物理状态。
4. **准入门槛。** 当前提交树 80 个文件，未发现 LICENSE/COPYING 文件或已训权重。先核实代码使用与分发条件，再选原生无线小规模校验；若不能直接复用源码则独立依论文实现并明确标注。后续须先验证静态计数、原生任务质量和可承受性，再考虑图适配。当前只有方法学审查，没有外部成绩。

## 4. 可复核入口

使用 Python 3.11+，只读取 Git blobs；Windows 的 qp/aux 是保留路径，不必检出文件。无需安装上游运行环境或执行来源脚本。输出到新文件，不覆盖本次记录。

~~~bash
git clone --no-checkout https://github.com/SMRhadou/CDU.git CDU-objects
python -B experiments/baselines/audit_cdu_sources.py CDU-objects cdu-recheck.json
~~~
