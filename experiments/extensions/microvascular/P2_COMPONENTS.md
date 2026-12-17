# X16 | 冻结组件回放与复算

[协议](../../protocols/GENFP_MICRO_COMPONENTS_2026-12-15.md) · [结果](../../../results/GENFP_MICRO_COMPONENTS_2026-12-15.md) · [单价格候选](../../../docs/method/GENFP_MICRO_ONE_PRICE_2026-12-15.md)

目录 `lab:/mnt/data01/Zhangxuheng/bioai_micro_audit_20261215_N9CtQB`，本地 `archive/micro_components_20261215`。CPU 双精度单线程 / 进程，使用 [X15 环境](P2_RADIUS.md#运行方式)，再指定 X15 父目录。复制协议及前三个脚本到独立目录，不在原目录重跑。执行：

```bash
export GENFP_X15=/mnt/data01/Zhangxuheng/bioai_micro_radius_20261215_EOgYCZ
"$PY" -B -u p2_x16_closed.py
"$PY" -B -u p2_x16_same.py
"$PY" -B -u p2_x16_price.py
```

- [冻结闭环](p2_x16_closed.py)：12 个进程，各 24 个定压、24 个定流、48 个闭塞，16 次平衡、15 次写回。重建 Ratio-10 的原轨迹、固定某一候选或固定半采纳量，每拍按该组自己的实际材料与误差计算。p 与 X15 每拍服务、功率、开度、末态材料核对。无开度的原幅对照直接读取 X12 的同种子 L-Path；X15 的执行头从未更新过方向权重。各组为隔离数据流仍计算部分不使用的候选，不按删件耗时许诺部署节省。
- [同状态控制](p2_x16_same.py)：8 个进程。仅加载 X15 Ratio-10 保存的逐管、隐态和真实解，不用其他轨迹补齐。五个候选各三种幅度，额外固定半采纳及清显式 12 槽各两种幅度，每状态 19 次真实平衡。路径修正重建、Soft 结算、同拍开度和实际物理结果均与归档逐项对照。等搬量取五种原幅和实际动作中的最小值，验证投影后真实半一范数。半量与零槽只做原幅及固定开度，避免不一致的比较分母。单步完整结果在 trials，闭环完整场在 rollouts。
- [单价恒等式](p2_x16_price.py)：按已存两侧分数各反解旧水位，再用其平均值平移共同分数，单独求一个守恒价格。仅离线验证等价关系，不调用真实平衡或伴随。首次引用原打分函数的层级错误，修正导入后重做代数核查。
- [统计](p2_x16_stats.py)：取回 closed 与 same 摘要、源程序、协议、PRICE 表。依赖本地 X12 与 X15 紧凑包及 X15 的 STAGES。工作树根目录执行：

```bash
python -B experiments/extensions/microvascular/p2_x16_stats.py
python -B experiments/extensions/microvascular/plot_p2_x16.py archive/micro_components_20261215
```

## 记录与成本

有效结果包含闭环 18,432 次、同状态 45,296 次，合计 63,728 次离线平衡，0 目标伴随、0 参数更新。各块计算时间之和分别约 753.05 与 250.67 s，是多进程累计，不是墙钟。两组最大节点残差分别低于 1.03e−11 与 1.83e−11。同状态首次尝试错误复用“每条固定 16 状态”的 guard，单步候选和长回放均不符合该断言，未封存。改为核对 19 × 状态数、逐解物理与残差后完整重跑；无效尝试未保存总计数，不并入有效预算，额外平衡至多为同一轮的 45,296 次。旧入口与失败日志保留在归档。

封存清单 SHA-256：

```text
closed  fb59021d3e7cf421e4b48edce752f8ea6cbee2bd646d0220e120cd8d6e0094c1
same    b8ac8d098c24eb0c6b7469d8b5b18aaa9fa1013a349f5729d19fcc25fd2fff96
price   bb16ce2b68ebdac5b654ca8c8189d5589da1295faf3a14842aa7af5623c626d6
```

## 数据字典

- 模型名 s、f、mix、soft、path、half 分别是只取基本、只取边界、按原 θ 插值、原 Soft、完整 Ratio-10、把 θ 固定 0.5 之后的完整排序。raw 在闭环表为原幅 L-Path，在单步表为相应候选的原幅；dose 固定本状态原开度，equal 对齐实际搬量，zero 清新增局部及两向信息，保留隐态及旧观测。未使用某个量的组即使写出该量也不表示参与分配。
- CLOSED、PATHS、CURVE、SIDES 为连续回放，EFFECT 以完整组减对照计。服务单位是百分点，功率为几何平均相对百分数，功率行 gain 是完整组功率更高的数量。闭塞、种子随其底图共同重采。COST 在每次有效任务记录求解账。
- SAME 为同状态表，ok 是全体目标达标；win 另要求比动作前降耗；same_fail 以原真实执行后最弱目标为准。PAIR 是两个候选的同起点配对；log_pct 列为共同达标组对数均值转回的百分数。PAIRED 是预定整体状态及宽松子集的底图重采样，选择过的失败窗口只作归因。DECISIONS 按动作列原始份额。GEOMETRY 的 *_left 为动作向量最佳缩放残差的中位数，*_large 计大于 10% 的动作，*_p90 为第九十分位。
- B_first 指首次失守，B_exit 是全部失守，B_old 为前 14 步失守。C_urgent 为首次恢复前含恢复拍，C_safe 是当拍起点已达标，C_again 是曾达标而当下再次失守。loose 要求当前及两个端点的同管预演均在带外。子集有交集，不可累加。
