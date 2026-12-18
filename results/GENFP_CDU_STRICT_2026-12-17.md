# C4-H｜无线 CDU 完整训练：运行记录

2026-12-17 · [执行协议](../experiments/protocols/GENFP_CDU_STRICT_2026-12-17.md) · [前一轮外部表](GENFP_EXTERNAL_RELEASE_2026-12-17.md) · [本地启动快照](../archive/genfp_cdu_full_20261217/status.json)

**已完成并复核。** 北京时间 12 月 18 日 04:04:28 训练结束，04:06:34 自动评分结束。自首周期记录到末轮约 4 小时 49 分，包含原慢版与两次切换。最终加速段普通周期 1,799 次均值 3.97 秒，长周期 74 次均值 76.47 秒。2,000 条历史连续，对偶 16,000、原始 20,224 次；未按验证结果选轮。

## 末轮验收

[逐项结果](../archive/genfp_cdu_full_20261217/final_scores.json) · [合并矩阵](../archive/genfp_cdu_full_20261217/project_panels.csv) · [复核入口](../experiments/baselines/close_cdu.py) · [架构审阅及同预算对照](../docs/method/GENFP_ARCHITECTURE_REVIEW_2026-12-18.md#evidence)

| 已付评分点 | 512 图末次速率 | 平均正缺口 | 231 可行图末次 / 曾全达标 | 曾达标且速率 ≥3 |
|---|---:|---:|---:|---:|
| 1 | 2.69477 | 0.217263 | 0 / 0 | 0 |
| 4 | 2.97095 | 0.112817 | 0 / 0 | 0 |
| 7 | 2.98648 | 0.059924 | 1 / 1 | 1 |

发布脚本的独立 128 图末次为 2.98444 / 0.060944。项目 512 图平均质量达到 2.98 与 0.06 两个阈值；231 张可行图中，最差用户缺口中位数 0.58412，即使放宽到 0.01 也只有 1 张末次合格。平均缺口与逐图全部用户合格是不同要求。

在工作树运行 `python -B -m experiments.baselines.close_cdu`。校验两次切换、权重、原始输入、评测入口、评分数组和 C4-G 输出哈希；从功率重新计算 512 × 7 × 100 个速率，聚合值与归档在绝对误差 1e-12 内一致。保留 C4-G 原 74 行，新增 3 个截点，不算三个模型。作者论文、公开脚本、项目同批三种证据分别报告。

## 1. 哪个协议

原作者仓库主分支及本项目持有的版本均为 [09d5943](https://github.com/SMRhadou/CDU/tree/09d5943f834cb029c1e8e3964ff355411e0ed66f)。未取得配套权重。原生平均指标直接引用[论文 §VI](https://arxiv.org/pdf/2601.17274v3#page=13)。本次补充的是作者未在项目 512 张信道上提供的交付结果，采用[公开脚本](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/scripts/wireless/01_train.sh)而非拼接论文和代码两套训练方案。

| 设置 | 论文描述 | 实际锁定的公开代码 |
|---|---|---|
| 场地与保护者 | 1,500 m 随机布局、随机 50% | 2,000 m 扰动网格、前 50 位 |
| 隐层 | 64 | 原始与对偶均 256 |
| 原始训练图 | 512 | 对偶训练集前 256 张 |
| 交替 | 一次原始训练对五轮对偶 | 对偶每周期一次；原始训练只在周期编号 25、50、…、1975，编号从 0 开始 |
| 权重 | 论文原数单列 | 按作者 compute_study 取最后一对；不选验证最优 |

[启动实参](../archive/genfp_cdu_full_20261217/results/subnetwork_m_100_R_2000_Pmax_0_regular_ss_1.0_resilience_0.0_depth_3_MUmax_1.0_rMin_1.5_lr_0.0001/official/args.json)。作者默认种子 1357531，2,000 周期，完整 16,000 次对偶更新、20,224 次原始更新。对偶批量 256，原始每图 128 采样。保留作者的混采、扰动、下降约束、迭代次数、训练模式和验证流程。

**代码行为。** 在[原始损失](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/core/modules.py#L143)中，四层的下降残差形状为 (4,)，而[乘子初始化](https://github.com/SMRhadou/CDU/blob/09d5943f834cb029c1e8e3964ff355411e0ed66f/wireless/main.py#L251)为 (4,1)。首次更新广播成 (4,4)，四行相同。若各行仍相同，乘子与约束乘积的总和相当于一维对应项求和的四倍。对偶侧明确扩为列向量。门控已观察到原始 16 个数值，保留原代码不纠正此行为；没有对结果作因果推断。

## 2. 已核验的事实

- [数据封存](../archive/genfp_cdu_full_20261217/data_lock.json)：训练 2,048、验证 128、作者脚本独立测试 128。2,304 张大尺度增益矩阵互异，FP32 指纹与项目 512 图无交集；仅检查输入。对 T=1 的短期衰落批处理在两个完整 100 用户实例上核对大小尺度增益和随机数状态，逐位相同。数据缓存留在服务器。
- [成本](../archive/genfp_cdu_full_20261217/cdu_cost.json)：RTX 4090，首批之后的三次中位耗时，对偶约 1.42 秒/批，原始约 3.45 秒/图；[显存峰值](../archive/genfp_cdu_full_20261217/precheck_pass.json)约 11.32 GiB。按工作量估算约 25.7 小时，未计周期验证、写盘和共享机器波动，不是完成时间。该检查仅测量开销，未保留模型。
- [正式门控](../archive/genfp_cdu_full_20261217/gate.json)：按脚本设置两个 1e-3 元乘子步长，确认原始/对偶参数更新和非零乘子，读回优化器与乘子并验证 CUDA RNG，重新初始化开始训练。兼容替换只沿用 C4-W 一一映射下的 scatter mean；外部日志上传关闭。PyTorch 2.8.0，单卡，未缩减预算。
- [数据](../experiments/coordination/cdu_author_data.py) · [训练](../experiments/coordination/cdu_strict.py) · [评分](../experiments/coordination/cdu_final_score.py) · [测试](../tests/test_genfp_cdu_release.py)。在原 main 训练循环外加可恢复状态。每周期同时保存完整优化器、乘子、两网络和 RNG；出错保留失败现场。前 25 周期只训练对偶，初期验证损失不用于判断最终效果。

## 3. 续查（原入口历史）

**12 月 18 日更新：** 第 76 个完整周期后已交接至[加速入口](GENFP_CDU_ACCEL_2026-12-18.md)，训练会话、日志和断点恢复按新记录查；以下原入口不再并行启动。自动评分与最终验收逻辑保持原状。

实验室本轮根目录 `$RUN_ROOT/bioai_cdu_full_20261217_4vKRBz`，脚本在该目录的 `experiments/coordination/`，状态在 `archive/genfp_cdu_full_20261217/`。训练会话 `bioai_cdu_4vKRBz`，自动评分会话 `bioai_cdu_eval_4vKRBz`。工作目录沿用 `$RUN_ROOT/bioai_c4w_20261217_5qfZ5P`，解释器 `python`，绘图依赖复用 12 月 14 日的 pimat。训练仅暴露 GPU 2，末轮评分使用 CPU。

1. 先查 `status.json`、`scoring_status.json`、`driver.log` 和 `history/` 末项；若已有 `final_scores.json`，核对末轮权重及 `final_arrays.npz` 的哈希，按固定分母汇总。
2. 若中断，仅在原进程已退出后用相同环境执行 `cdu_strict.py`，自动从 `checkpoint.pt` 恢复；旧运行有排他锁。若评分进程已退出，恢复训练后再以 `cdu_final_score.py --watch` 启动评分。无需重新生成数据或选轮。
3. 评分先检查训练计数、全部 2,000 条验证记录和作者源码。分开评估作者脚本的 128 图，以及项目 512 图与其中 231 张可行图。只读末轮，单次固定随机初始化，7 份真实功率与速率。未满足条件不生成性能表。
