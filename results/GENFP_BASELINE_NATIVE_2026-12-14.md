# 外部方法的原生任务核验

2026-12-14 · [锁定源文件、环境、逐种子与逐配置读数](GENFP_BASELINE_NATIVE_2026-12-14.json) · [共同任务协议](../docs/baselines/GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md)

**原生核验回答的是作者算法能否在自己的问题上工作。** Πnet 完成作者一项五种子 QP 训练和原生测试；FSNet 完成三类凸问题各三种子，约束残差与原表接近，最优差未匹配；Go with the Flow 跑通一个重建的 Hanoi 改造场景。下游外部行统一写“图适配”，单列哪些条件和原题不同，不把这些运行计成主模型的胜负。

## Πnet

[ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/66ba03db7e50b5db5593fe759527a74f-Abstract-Conference.html) · [作者快照 f258b3d](https://github.com/antonioterpin/pinet/tree/f258b3d5e1b2f3732eea2d198627693b5c2ca22b)，Apache-2.0。CPU，JAX x64，W&B disabled，使用随仓库发布的数据。原生 `src/test/test_benchmarks_smoke.py` 12/12，含 QP、MPC 三轮指标、SOC 投影与小规模梯度检查。另按 [作者批脚本](https://github.com/antonioterpin/pinet/blob/f258b3d5e1b2f3732eea2d198627693b5c2ca22b/src/benchmarks/QP/run_QP_batch.sh) 的小规模凸 QP 配置完整训练：

```sh
python -m src.benchmarks.QP.run_qp --id dc3_simple_1 --config benchmark_small_autotune --seed SEED
```

- 种子 0 至 4，各 50 轮，每个结果文件含 1,024 个测试目标。按作者代码逐例计算 (预测目标 − 参考目标) / |参考目标|，再乘 100。各种子 0.4082%、0.2390%、0.8316%、0.5122%、1.1503%，平均 **0.6283%**；平均目标 −14.94294，参考 −15.03721。等式、非等式测试违反量分别为 2.51e−14、5.91e−5，单次平均训练 153.3 s。这一项是作者仓库指定配置的复跑，不代表全部任务。
- [投影与反传核验](../experiments/baselines/formal_parity.py)：相同原始向量、预算超平面和盒，内点与触界各 8 组，另有 3 条填充边。旧移植层仅检可行性，内点第 5 拍提前退出，最大偏差 4.75e−7。新入口还检验固定点残差。与 JAX 400 步解最大绝对差 2.37e−12 以内；与作者固定点反传差小于 1e−15。以解析自由集导数交叉验证，JAX 默认精度 BiCGSTAB 在触界组有 3.71e−5 偏差，高精度两端误差均在 2e−15 以内。共同任务沿用 PyTorch 隐式反传，不把二者说成逐比特一致。

## FSNet

[NeurIPS 2025 附录 B.1、C.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/3874e2be479a9d4e94d4514046c1f934-Paper-Conference.pdf) · [作者快照 826457d](https://github.com/MOSSLab-MIT/FSNet/tree/826457df85302da8c7553977ce74a4ee18d1b362)，MIT。原始入口和作者 L-BFGS 文件未经修改。按论文 100 轮覆盖 YAML 默认 500 轮，三种子 2025/2027/2029，100 变量、50 等式、50 非等式、10,000 样本，按作者随机切分 7,000/1,000/2,000。两个测试批量 256 与 512 指向同一批 2,000 题。先做两轮成本预检，再跑九个完整任务。主读数用批量 512，重算全部样本，不把两个批量当两套测试集。

| 问题 | 复跑相对最优差 % | B.1 印刷值 % | 等式 L1 | 非等式 L1 | 每次训练评测墙钟均值 s |
|---|---:|---:|---:|---:|---:|
| QP | 0.1471 | 0.015 | 1.29e−4 | 1.55e−6 | 445.4 |
| QCQP | 0.1553 | 0.035 | 1.29e−4 | 3.40e−7 | 463.4 |
| SOCP | 1.0579 | 0.159 | 1.18e−4 | 8.33e−9 | 496.3 |

[入口](../experiments/baselines/formal_native_fs.py)调用作者 `main.py --method FSNet --prob_type convex --prob_name TASK --num_epochs 100 --seed SEED`。[独立复核](../experiments/baselines/formal_verify_fs.py)从原始矩阵、导出解、参考解及每个种子的划分索引，重算目标与残差。18 组导出按批复算与作者日志最大差 5.56e−17 以内。旧执行门 `*_gate` 用比值检查数值链条，**不是论文百分数复现门**。百分数换算以[作者 notebook](https://github.com/MOSSLab-MIT/FSNet/blob/826457df85302da8c7553977ce74a4ee18d1b362/results/get_results.ipynb)为准。

B.1 的 QP 小标题印有 100 等式与 100 非等式，公开数据、默认入口均为 50 与 50。当前实验用 PyTorch 2.8.0，作者依赖表列 2.7.0；这些差异需保留，不能据此直接解释目标差。当前证据支持“复跑作者算法并核对其可行性”，不支持“复现论文最优差”。公开快照的原生入口和随附数据覆盖 QP、QCQP、SOCP，未包含可直接运行的 AC-OPF。未用输运网络替代 AC-OPF，也未将非凸、非光滑全套列作已完成。

## Go with the Flow

[论文 §5.3、§6.3](https://doi.org/10.1007/978-3-032-06129-4_3) · [作者快照 6960299](https://github.com/inaamashraf/go_with_the_flow/tree/6960299389007f472c8996737d9f6e32612d5856)。仓库提供原网、模式与权重，未见独立许可文件，未将其源代码、模型或作者数据再分发。该场景使用作者自己的 Hanoi，和项目 A1 的图、服务线、任务、权重完全分开。

[复跑入口](../experiments/baselines/formal_native_gwtf.py)直接调用生成器的 `run`，绕过 CLI 重复弹出场景参数的问题。依据作者代码中规划场景 2000 的说明，使用真实需求模式、倍数 1.5/0.5/0.5、场景号为随机种子、24 小时半小时间隔。未取得原始场景工作簿，标为**场景重建**。读取作者预训练 PI-GCN，执行原版 `planning_dia.py` 100 轮，8 个峰值时刻，压力下限 40 m。使用 CPU、WNTR 1.3.2 与本机源码编译的 torch_scatter 2.1.2；作者环境为 WNTR 1.2.0。

- 34 条管中 27 条增粗，无缩径，总绝对改径 2.16017 m、逐管均值 0.06353 m，优化约 500.6 s。对初始与末态各用 WNTR 单独复算 48 个时段，31 个用户、1,488 个用户时刻：低于 40 m 从 3 降到 0，最小压力 39.85069 → 54.51908 m。论文表 4 是多需求集合均值，不能由这一场景代替。
- 该模型使用目标城市专属权重。若每管只能增粗且初态已占满材料预算，任何非零增粗都会超预算。原生例因此不计入共同任务排名。引入跨城任务需要仅在训练拓扑拟合代理，并明确允许预算内增减管径。从目标网络加载权重不算零样本迁移。
