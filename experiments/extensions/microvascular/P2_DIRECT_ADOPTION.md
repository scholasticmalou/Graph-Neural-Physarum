# P2-X20 | 直接采纳的配对验证

[预注册协议](../../protocols/GENFP_MICRO_DIRECT_ADOPTION_2026-12-15.md) · [结果](../../../results/GENFP_MICRO_DIRECT_ADOPTION_2026-12-15.md) · [采纳和搬量的关系](../../../docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md#425-采纳比例与实际交换量的局部关系)

## 复算

实验室封存目录 `lab:/mnt/data01/Zhangxuheng/bioai_micro_direct_20261215_U3bk4k`，逐管材料、流压、提议与隐态保留在 `fields/`。本地 `archive/micro_direct_20261215/` 保存权重、训练批次、紧凑物理轨迹、对应指纹和分析结果。继承 [X19 的父目录与解释器](P2_SHARED_SHIFT.md#运行与复算)。在新的独立目录中平铺本轮原协议及 model、gate、fit、eval、motion 程序，保持 LF。原始目录不要覆写。

```bash
export GENFP_X19=/mnt/data01/Zhangxuheng/bioai_micro_shift_20261215_bYNJKw
export CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PY" -B -u p2_x20_gate.py
"$PY" -B -u p2_x20_fit.py
"$PY" -B -u p2_x20_eval.py
"$PY" -B -u p2_x20_motion.py
```

在工作树根目录从原归档重新汇总：

```bash
python -B experiments/extensions/microvascular/p2_x20_stats.py
python -B experiments/extensions/microvascular/p2_x20_retention.py
python -B experiments/extensions/microvascular/p2_x20_plot.py archive/micro_direct_20261215
```

统计和逐管读数核查绑定原始快照指纹。新的运行包含计时、序列化元数据，需要另立指纹清单。绘图使用带有 Matplotlib 和中文字体的环境。

## 参数与核验

- [策略](p2_x20_model.py)。只传入 X19 bare 的 **冻结模块**，重新初始化同一种子的输出头。初始化与冻结模块分别核对指纹，不沿用 X19 训练后的头。与 bare 同为 27,861 个参数，其中 97 个可训练。使用相同的 X17 状态摘要与原 Path 分数，输出保留系数 6。两侧各做 72 次向量二分求水位。每拍只求一次执行点的平衡，采纳比例 theta 和实际执行比例 alpha 分别记录。
- [训练前检查](p2_x20_gate.py)。正负两侧都能平移分数而不改变落点；检查反向端点、零与微容量、近饱和、排列翻转。端点、分差和 logit 方向导数的最大有限差分误差 2.71e-11。两种结算在固定预算切空间上核对反传；在 50% 初态以逆水位恢复同一动作，误差不超过 5.56e-17。禁用 E 特征、旧模型加载与单价格前向。CPU/CUDA 两种子轨迹最大份额差 5.66e-14。检查实际执行点的同管误差、整轨偏置中心差分、逐样本梯度核对和末步至首步梯度。门控 2,048 次平衡。
- [训练](p2_x20_fit.py)。CPU 双精度单线程双进程并行。两个种子各 24 轮、192 次更新、1,536 条轨迹。旧 X9b 有界目标不变。先在各样本全轨迹上反传，联合梯度范数限幅 1 后做批均值。两种子分别限幅 437、411 条，训练步计时 232.31、233.68 秒。SIGNAL 记录整轨对本拍 logit 的偏导，计入后续物理和记忆依赖，记录在各轨迹梯度限幅前。负值表示当前轨迹的损失局部希望提高采纳，不等价于当次优化器净更新。D、N 是训练批前后两半；damage 来自对应的事件表，不输入神经头。
- 第一批曾因旧日志字段 price 已移除而在写盘前退出。旧文件作为 p2_x20_fit_first.py 归档；删除该字段后从相同 E0 重启。两份首次尝试各 128 次平衡，不计为有效训练。有效训练 49,152 次，批序、事件和逐步学习率同 X19 bare，未选轮或追加训练。
- [评测](p2_x20_eval.py)。两个 E24 同时封存后才开放四批合成数据。894 条轨迹、13,410 次 GRU 写入、14,304 次完整平衡。有效评测进程计时合计 196.95 秒，不等于并行墙钟。最大平衡残差 3.50e-11，执行反馈最大误差 4.22e-15，预算最大误差 2.09e-17，无替代求解、零目标伴随。前向禁止单价格；所有动作执行后，再由配额反求等价偏移并用单价格独立重建，逐管偏差最大 2.71e-16。D 初态的离线功率方向只读取封存字段和解析导通弹性。
- [统计](p2_x20_stats.py) 与 [图](p2_x20_plot.py)。逐图复核 X19 身份、旧结果、种子、事件、初态、有效采纳与执行搬量。双赢和保持同 X19。POWER 为共同达标终点上的几何平均功率比差，COMMON 固定五组交集；按整张底图重采 5,000 次，随机种子 1214。TRANSITIONS 的 both 指同一个图种子对首、末均赢，VERDICT 的 both 则是同一底图两种子末态均赢。CONTROL 的 shift 是事后等价偏移，eta 是新头实际输出。RESPONSE 是虚拟单价格的响应系数，Direct 的 logit 对自身输出的导数恒为 1。
- [首次失守复核](p2_x20_retention.py)。从冻结轨迹重建原损失。CUTS 中 first 是首次由全图达标转失守，stable 是该拍前后均达标；两者均按动作计数。proposal_forecast 对应执行头读取的原幅预演，forecast 是实际执行点预演，后者只在 T1–14 留存供下一拍校准。shift_gap 为同一状态下 Direct 等价偏移减去旧 bare 分数偏移，不是实际搬量之差。LOST 按旧方法保持而 Direct 未保持配对。

- [固定状态局部导数](p2_x20_motion.py)。以已执行轨迹上的材料、场、两端点和分数为常数，只对配额求导。全闭塞 446 条和完整 N300 定流 48 条，共 7,410 个动作。每次重算冻结执行读出，复现真实配额、候选与实际搬量后核对解析提议导数、自动微分与中心差分。直接项和间接项之和符合链式法则。解析提议导数最大绝对误差 4.18e-15，执行搬量自动微分与中心差分的方向 7,410/7,410 相同；差分绝对误差中位数 1.58e-12，3 项超过 1e-7，最大 1.90e-5。以方向统计为主。MOTION 中 direct 和 indirect 分别为提议几何项和执行读出项。TURN 配对同一事件首次恢复动作和紧接着的一拍，排除到 T15 才恢复及从未恢复者。所有导数均不作为模型输入，不用额外平衡或目标伴随。
- 上述三项事后核对只用已存记录。MOTION 的 SHA-256 是 `a7959efd88e393d142a64bdf8d32787996d5905f7601d30695910abb820fde31`。复算说明中的运行顺序保证此表在 retention 前已经从实验室取回本地归档根目录。

## 封存指纹

```text
protocol  a10394f7e59b21b5bb2e640d7034468563381893436b0977917120412eb88479
gate      e89d5ff7c74140af63e8408afa529c0da23fe5041f1e5144eb20e26024051718
sealed    095232f93d8128be98b0d36e151e54f3e073ca93bfb90bc16f5894eec34626a0
direct0   95a1fa8237c5e306c484498066d9f3d5ef7a995ea069f7a88ed0fe184182720a
direct1   309a2cd67c16041ce3d18155c54fe73d505d82bd1464495ffe508bfdbc880f72
release   a3a19dd493684a1d92c250528340d424e6a95112ae2e619bb1d47148c30761ac
```
