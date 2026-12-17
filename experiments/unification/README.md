# GenFP 统一实验复现入口

[整体判断](../../results/GENFP_UNIFICATION_2026-12-16.md) · [运行记录](../../results/GENFP_UNIFICATION_LOG_2026-12-16.md) · [理论](../../docs/theory/GENFP_GLOBAL_FEEDBACK_2026-12-16.md)

## 证据链

| 阶段 | 输入约束 | 运行入口 | 归档与复算 |
|---|---|---|---|
| U1 分场 | [训练](../protocols/GENFP_UNIFICATION_2026-12-16.md) / [合成](../protocols/GENFP_U1_SYNTHETIC_2026-12-16.md) | [门](drive_gate.py) / [训练](drive_fit.py) / [评测](drive_eval.py) | [启动及包校验](../../archive/genfp_unified_20261216/launch.json) / [复算](review_drive.py) |
| U2 执行 | [双臂](../protocols/GENFP_U2_EXECUTION_2026-12-16.md) | [门](execute_gate.py) / [训练](execute_fit.py) / [评测](execute_eval.py) | [启动及包校验](../../archive/genfp_execution_20261216/launch.json) / [复算](review_execution.py) |
| U3 统一 | [四域](../protocols/GENFP_U3_SHARED_2026-12-16.md) | [迁移门](common_gate.py) / [响应门](common_check.py) / [物理适配](common_domains.py) / [评测](common_eval.py) | [启动及包校验](../../archive/genfp_common_20261216/launch.json) / [复算](review_common.py) |
| U4 同步回放 | [干预](../protocols/GENFP_U4_READBACK_2026-12-16.md) | [同量替换](common_readback.py) | [启动及包校验](../../archive/genfp_readback_20261216/launch.json) / [复算](review_readback.py) |
| U5 因果触发 | [规则](../protocols/GENFP_U5_SUBSTITUTION_2026-12-16.md) | [双轨迹](common_switch.py) | [含首次异常与修正](../../archive/genfp_switch_20261216/launch.json) / [复算](review_switch.py) |
| U6 领域参照 | [配对](../protocols/GENFP_U6_ANCHORS_2026-12-16.md) / [等量](../protocols/GENFP_U6_DIRECTION_2026-12-16.md) | [W1](common_anchors.py) / [路径](common_direction.py) | [W1 启动](../../archive/genfp_anchors_20261216/launch.json) / [路径启动](../../archive/genfp_anchors_20261216/direction.json) / [复算](review_anchors.py) |
| U7 单项屏蔽 | [冻结消融](../protocols/GENFP_U7_DRIVE_ABLATION_2026-12-16.md) | [关分场](common_ablation.py) | [启动及包校验](../../archive/genfp_ablation_20261216/launch.json) / [复算](review_ablation.py) |

## 使用

本地从工作树根目录依次运行各行复算脚本，例如 `python -B experiments/unification/review_common.py`。需要现有归档、NumPy、pandas。复算脚本不启动训练，读原始张量，写入各自归档的 analysis 或 report 目录。U5 复核 U4；U6 复核 U3；U7 使用 U5 无干预组。最后用 [作图脚本](plot_common.py)（matplotlib、微软雅黑）绘图。基础单测 `python -B -m unittest discover -s tests -p test_genfp_unified.py -v`。

原始包在各 launch.json 同目录，archive 字段为 SHA-256。复现服务器执行需要相应上游实验文件与父目录变量，不要直接在已封存的目录重新启动。每次新运行用独立目录，按该阶段包中的相对层级放置脚本、协议与 src；U6 的两份 W1 从原包 W1_RUN_ARTIFACTS.tar.gz 解出 paired/probe{0,1}/e24.pt，在服务器目录下直接放 probe0 和 probe1。launch 中的命令含精确解释器、线程、GPU、GENFP_X*、GENFP_U* 和热网归档位置。旧依赖按签名检查，不要跨新旧包混用。U5 首版统计器的旧签名只允许微血管和电阻已完成包。

## 模型与费用

- 两份完整研究权重在 [local0.pt](../../archive/genfp_common_20261216/local0.pt) 与 [local1.pt](../../archive/genfp_common_20261216/local1.pt)。从工作树导入 [GenFP](../../src/genfp_unified.py)，实例化 GenFP(local=True).double()，严格加载 state_dict。每步输入 [Equilibrium](../../src/genfp_response.py)、材料坐标 chart、当前份额和 History（初始 None），返回新份额、记忆和逐边诊断。下一次真实平衡由物理适配器重建，不能反复使用上一次切线。
- U3 计费：[逐输入包](../../archive/genfp_common_20261216/report/cost.csv)。每条 15 步闭环有 16 次主物理平衡，每个决策 4 列正向与 2 列转置响应，15 步共 90 列。微血管和电阻 M 再加 15 列参考场，纯边界可直接得到。电阻网主解复用该步分解。异头水网和热网各增加 15 次非线性参考平衡，等头水网参考场解析为零。U3 实现还在末态构造了一个未用的切线分解，已计入 16 个分解。开销按实际工作量，不把回代说成没有代价；并行批时长不可直接当作在线延迟。
- U2 参考功率、U6 的 W1 同任务参照和 U3 零样本共用材料及评测标准，但不同模型所做的响应计算不同。W1 决策和末态合计 16 或 31 个 GGA 场，每轨迹再用 16 次离线核查。U4 额外 77,220 次真实状态校验，另有后三区域 19,200 次当前状态回放及其参考场。U6b 额外 512 个物理状态，水网生成器另用 64 个。U7 每配置另做两个首步同量核验。上述诊断均未参与选模。

图级概率区间按底图整簇有放回抽样 5,000 次，保持种子及重复条件，不视为种子泛化区间。U2 的原组功率参照按原 R-Q 三组等权。T15 是最后一次更新，不采用最佳时刻代替。

## U8 功能调制

[报告](../../results/GENFP_U8_FUNCTION_2026-12-16.md) · [主协议](../protocols/GENFP_U8_FUNCTION_2026-12-16.md) · [命令、日志和 SHA-256](../../archive/genfp_function_20261216/launch.json)。用同一套 U3 local 母体，各训练 97 参数。Early 和 Late 同样为 25,800 参数；不要把训练出的 end.pt 当作全模型权重。

- 服务器在独立目录使用 GENFP_U3、THERMAL_DATA、THERMAL_WITNESS 指向既有签名包，单线程 FP64。脚本与协议平铺，附 [genfp_goal.py](../../src/genfp_goal.py)。[数据构造、读出与训练路径](goal_core.py) 复用 U3 目录的签名 src、common_domains 及 local{0,1}.pt。依次 [数值门](goal_gate.py)、[训练](goal_fit.py)、[同状态验收](goal_eval.py)、[迁移](goal_transfer.py)。[精度复核](goal_precision.py) 专查 GPU 归约次序。
- [管对协议](../protocols/GENFP_U8_AXIS_2026-12-16.md) 与 [核算](goal_axis.py)、[路程协议](../protocols/GENFP_U8_DISTANCE_2026-12-16.md) 与 [核算](goal_distance.py) 只读配对轨迹，使用固定评估包的摘要签名。新运行如重新打包，时间与 SHA 不同，需单独记录新包，不能覆盖原结果。
- 本地依次运行 [review_goal.py](review_goal.py)、[plot_goal.py](plot_goal.py)。U8_release.tgz 包含训练、门、配对与迁移；U8_primary.tgz 是迁移期间取回的配对子集，不重复计数。U8_axis.tgz、U8_distance.tgz 为诊断。CPU 测试仍为 `python -B -m unittest discover -s tests -p test_genfp_unified.py -v`。
- 每个主配置 16 次主平衡、15 次参考列、60 次正向、30 次转置，此外构造阈值时单计初态，首步同量核查另算。主评测 24 份 ×160 路，128 张底图的训练/评估清单含拓扑与长度签名。等量核查为统一批形状还解了 3 个未使用的中间权重初态，共计 3,840 次离线状态，不能当策略预算。迁移共 200 份，参考与原域相同；只运行 Late 和 Early，Parent 取已核验的 U3 相同初态结果。

## U9 有限预算交付

[报告](../../results/GENFP_U9_DELIVERY_2026-12-16.md) · [事前协议](../protocols/GENFP_U9_DELIVERY_2026-12-16.md) · [执行命令与包摘要](../../archive/genfp_delivery_20261216/launch.json)。仅冻结回放，无新权重。既有任务条件固定，干预按当前调用隔离，不引入新的外部事件。

- 实验室目录沿用 U8 的环境，另指定 GENFP_U8。将 [回放核心](delivery_core.py) 和 U9 协议及脚本平铺到独立目录。依次运行 [门控](delivery_gate.py)、[端点](delivery_pair.py)、[跨域](delivery_transfer.py)、[越界读数](delivery_visibility.py)。历史来源与已封存签名绑定。主面板原轨迹和每一条变动路径都归档，截止点前的历史取自同包 base。
- 端点共 32 份，8,192 个干预记录（512 × 16）。同一配置各干预共享原始前缀，不是独立样本。计 137,216 个实际平衡（包含 16,384 次当步同量核查，另计 512 个面板初始化），112,128 个更新，每次正向 4 列、转置 2 列和参考 1 列。跨域复核 200 份，768 条 × 16 次主平衡；热网、异头水网另计 6,720 次参考平衡，电阻 M 3,840 参考列，响应 46,080 正向、23,040 转置。后补可见性单独回放 256 条，各 16 次平衡，另计阈值配置及末态余量核查各一次。[主账本](../../archive/genfp_delivery_20261216/report/paired_ledger.csv) · [跨域账本](../../archive/genfp_delivery_20261216/report/transfer_ledger.csv)。
- 本地从工作树运行 [review_delivery.py](review_delivery.py)，按上游 U8/track.csv 与三个包核算；再运行 [plot_delivery.py](plot_delivery.py)。归档目录分别是 archive/genfp_function_20261216、archive/genfp_delivery_20261216。区间为以拓扑聚类、分规模自助法 5,000 次的 2.5% 与 97.5% 分位点。相对成本只在共同合格集计算。

## U10 分场坐标

[主报告](../../results/GENFP_U10_FIELDS_2026-12-16.md) · [协议](../protocols/GENFP_U10_FIELDS_2026-12-16.md) · [事后诊断](../protocols/GENFP_U10_AUDIT_2026-12-16.md) · [启动命令、签名与五个包](../../archive/genfp_fields_20261216/launch.json)

- 使用 GENFP_U8 与 GENFP_U3 指定的冻结环境，旧模块保留源路径；[fields_core.py](fields_core.py) 只重建模型，原训练器按进程注入新的模型工厂和独立输出目录，未改旧归档。把 [坐标模块](../../src/genfp_field_coordinates.py) 与各执行脚本、协议平铺于独立目录。按 [门控](fields_gate.py)、[训练](fields_fit.py)、[多环与星形](fields_eval.py)、[微血管](fields_micro.py)、[其他三域](fields_transfer.py) 顺序复现；后三项在封权后可并行。微血管需要 U2 及其父目录变量，以 launch.json 最后成功的 micro10 命令为准。
- 六个训练包均 64 批。分组 separate/shared/signed 与种子 0、1 写入 fit。多环复用 U8 Early 文件布局，子目录名才是当前编码；独立压缩组权重和原两组评测已核对。默认主表是所有请求的第 15 步，不选种子或中途时刻。每个动作复用已有物理状态，U10 本身不追加响应或参考列。微血管本次工具在终态也计算了 M 参考列，故每臂 400×16 列；各臂 1,294×16 个主平衡，77,640 正向与 38,820 转置列。各评测文件均保存逐包账本。多环初始门、路程插值及额外对照不混入模型成本。
- [回归还原](fields_restore.py) 只在临时模型上清零末层并比较已有 U2；[路程与读出诊断](fields_audit.py) 从已核验的评测包读取路径和第一步输入。两者绑定收到的包签名，后续重新运行要在新目录按新的归档身份检查。首步和等路程对照需另算精确平衡；窗内最佳合格解只索引已经核验的原轨迹，不改变状态。
- 本地从工作树依次执行 [review_fields.py](review_fields.py)、[review_fields_audit.py](review_fields_audit.py)、[plot_fields.py](plot_fields.py)，本地归档为 archive/genfp_fields_20261216，U2、U8 依赖保留。单测见 [test_genfp_field_coordinates.py](../../tests/test_genfp_field_coordinates.py) 和 [test_genfp_unified.py](../../tests/test_genfp_unified.py)。

## U11 结构生成与交付

[结果](../../results/GENFP_U11_BUDGET_2026-12-16.md) · [事前方案](../protocols/GENFP_U11_BUDGET_2026-12-16.md) · [等路程补查](../protocols/GENFP_U11_TRAVEL_2026-12-16.md) · [运行命令与两个包的哈希](../../archive/genfp_budget_20261216/launch.json)

1. 实验室环境继承 U2、U3、U8、U10 的归档路径和热网开发数据。把事前协议、[物理接口与一阶法](budget_physics.py)、[门控](budget_gate.py)、[主回放](budget_eval.py) 平铺在独立目录。依次执行门控和主回放，216 包完成并核对 raw/complete.json。主包含全部解析轨迹、预算与两种子同起点等量干预。BT 的 x 是实际付费的试探图，接受索引见 take。
2. [补查](budget_travel.py) 与补查协议在主回放后加入，用原始签名绑定父包。只重算材料插值端点，短侧直接取归档。独立复跑时耗时字段会改变各级字节签名，应在新目录核查后绑定新的输入摘要。不要覆盖原封存文件。
3. 工作树本地依次运行 [collect_budget.py](collect_budget.py)、[review_budget.py](review_budget.py)、[plot_budget.py](plot_budget.py)。依赖 archive 下的 genfp_execution、genfp_common、genfp_function、genfp_fields、genfp_budget 五个 20261216 归档。原始录入按各自清单签名核查，配对汇总在 [report](../../archive/genfp_budget_20261216/report)。[测试](../../tests/test_genfp_budget.py) 覆盖提前读取、拒绝、同分、全不合格、梯度平移与盒内搬量界。
4. paths.csv.gz 的 t 是扣除初态后的付费候选数；last_at、best_at 指向原轨迹，−1 代表无合格保留。功率成本列存自然对数，温度列为原温度，混合列为原任务分数。effects.csv 的 both/price/p025/p975 对应共同合格样本与其区间；common/cost 限双方成功，未改善的合格原图不计成功。paid 是解析方完整平衡数。movement.csv 的 fixed_full 与 fixed_travel 仅用四方合格交集，a 指 shared，b 指 MD。

## U12 方向与搬量互换

[实验与判读](../../results/GENFP_U12_SWAP_2026-12-16.md) · [预登记](../protocols/GENFP_U12_SWAP_2026-12-16.md) · [命令和哈希](../../archive/genfp_swap_20261216/launch.json)

- 继承 U11 的原始冻结目录和环境变量，另设 GENFP_U11。独立新目录平铺协议、[反解](swap_price.cpp)、[核心](swap_core.py)、[门控](swap_gate.py)、[作业](swap_run.py)、[启动入口](swap_resume.py)。按 launch.json 的 compile 编译本地共享库；运行门控，再运行 swap_resume.py。后者在进程池启动前预载热网数据类，避免子进程解包错误。首轮进程异常前已经完成 39 份，按门控与脚本签名逐份验证后接续，最终共 432 份。重跑时编译产物和运行时间可能改变原始块签名，使用独立目录，重新核验来源。
- 局部矩阵将 NN 轨迹作为锚点。完全相同状态下神经方向和解析方向均匹配指定 TV。分数增大时先求最终受限边组，利用末位分差作为价格参考，按固定预算求带盒归一化。检查过原 BoxSoftmax 同倍率、等分、平段、上限、空动作和目标超过可达量等情况。核验两种原方法的闭环复现、末步实际执行误差回写和每次账本。
- 工作树本地运行 [review_swap.py](review_swap.py)、[plot_swap.py](plot_swap.py)，依赖 U11 的 paths.csv.gz 及原 MD 轨迹。报告中 NN/GG 来自旧封存，GN/NG 为新作业。路径成本坐标与 U11 相同。另有[来源清点](inventory_networks.py)，只解析旧元数据、输入文件和已知发布指纹，不执行策略或物理复评。

## U13 统一模型正式入口

[调用示例](../../src/genfp/README.md) · [验收](../../results/GENFP_U13_RELEASE_2026-12-16.md) · [封存协议](../protocols/GENFP_U13_RELEASE_2026-12-16.md) · [机器命令与来源](../../archive/genfp_release_20261216/launch.json)

1. 从工作树运行 python -m experiments.unification.export_genfp。使用冻结 U3、U10 的原始签名，导出两份独立文件到 archive/genfp_release_20261216/models。既有同名不同内容不覆盖。只用模型时直接用完整文件即可，不再需要源归档。
2. 历史侧 [prepare_release_replay.py](prepare_release_replay.py) 用 U11 的原始生成环境提取合成数据及 U10 真值。准备好的 216 包在实验室目录 inputs，入口只保存原生数值与张量，不保存 Python 模型类。提取包摘要见 inputs/index.json。重新序列化可能改变字节摘要；新复现需核验原始来源和等价性后在独立目录登记新摘要。
3. 干净侧 build1.tgz 包含源依赖、两个独立文件与 [replay_release.py](replay_release.py)。在同一根目录提供 models 和 inputs，并去掉旧 GENFP_* 环境变量。按 launch.json 运行三个阶段 cpu、cuda、full。前两项为正式回放的前置检查。需要断点接续时复用同一目录、代码签名和数据签名。U13_replay.tgz 收回逐包结果和输入索引。
4. 运行 [review_release.py](review_release.py) 按 U11 记录核对交付，再运行 [package_release.py](package_release.py) 生成独立可用的 zip。仅使用即选独立包，回放器和封存数据不随推理包分发。合成契约单测见 [test_genfp_release.py](../../tests/test_genfp_release.py)。
