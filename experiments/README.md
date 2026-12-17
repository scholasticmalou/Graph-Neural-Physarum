# 实验入口

[X20 直接采纳](protocols/GENFP_MICRO_DIRECT_ADOPTION_2026-12-15.md) · [代码和复算](extensions/microvascular/P2_DIRECT_ADOPTION.md) · [结论](../results/GENFP_MICRO_DIRECT_ADOPTION_2026-12-15.md)。单臂两个种子，继承 X19 bare 的冻结模块和 97 参数头的训练前初值。额外在封存场上核查首次失守与搬量导数，不增加平衡求解。

[X19 共同偏移训练](protocols/GENFP_MICRO_SHARED_SHIFT_2026-12-15.md) · [实现、保真与复算](extensions/microvascular/P2_SHARED_SHIFT.md) · [结果](../results/GENFP_MICRO_SHARED_SHIFT_2026-12-15.md)。两臂各两种子、仅 97 参数更新。分别核对独立权重加载与旧策略复现；完整评测和 0.90 单步干预单独计账。

[X18 闭塞历史与落点](protocols/GENFP_MICRO_HISTORY_CROSS_2026-12-15.md) · [复算](extensions/microvascular/P2_HISTORY_CROSS.md) · [结论](../results/GENFP_MICRO_HISTORY_CROSS_2026-12-15.md)。N300 两种前史、四格等实际搬量干预与八种后五步闭环组合。仅冻结合成审计。

[X17 单价格统一训练](protocols/GENFP_MICRO_ONE_PRICE_2026-12-15.md) · [程序与复算](extensions/microvascular/P2_ONE_PRICE.md) · [四批结果](../results/GENFP_MICRO_ONE_PRICE_2026-12-15.md)。CPU/CUDA 结构与梯度通过，两种子 24 轮同批序训练，冻结 E24 后评 894 条轨迹。仅合成。

[X16 五组件冻结审计](protocols/GENFP_MICRO_COMPONENTS_2026-12-15.md) · [代码与复算](extensions/microvascular/P2_COMPONENTS.md) · [结论](../results/GENFP_MICRO_COMPONENTS_2026-12-15.md)。2,384 个相同状态、6 种逐步执行方式和原幅封存参照。未更新任何参数。

[P2-X15 执行尺度配对](protocols/GENFP_MICRO_RADIUS_2026-12-15.md) · [实现、封存与复算](extensions/microvascular/P2_RADIUS.md) · [结果](../results/GENFP_MICRO_RADIUS_2026-12-15.md)。同一份冻结方向，两种子三组新读出，区分显式幅度、执行参数化和条件化。额外从已存初态核验定压功率界。

[P2-X14 从原位决定执行量](protocols/GENFP_MICRO_EXECUTION_2026-12-15.md) · [执行与复算](extensions/microvascular/P2_EXECUTION.md) · [合成结果](../results/GENFP_MICRO_EXECUTION_2026-12-15.md)。冻结 L-Path，原幅对照两种 225 参数的执行读出。保留原始候选及已执行点两套预演语义。

[P2-X13 冻结回放](protocols/GENFP_MICRO_MOTION_2026-12-15.md) · [执行与复算](extensions/microvascular/P2_MOTION.md) · [结果](../results/GENFP_MICRO_MOTION_2026-12-15.md)。X12 原面板的搬量分解、N300 共同历史和自身历史对照，以及事后双提议最小搬量验证。仅合成，无训练。

[P2-X12 双通路](protocols/GENFP_MICRO_DUAL_PATH_2026-12-15.md) · [设计](../docs/method/GENFP_MICRO_DUAL_PATH_2026-12-15.md) · [位置雅可比](../docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md#417-哪些协调信号能改变真实落点)。同一份 GNN-GRU 状态，基本提议与增撤料位置分别读出；冻结与开放骨干均比较无新分支、一跳与完整路径。

[P2-X11 预先锁定口径](protocols/GENFP_MICRO_PATH_SCALE_2026-12-15.md) · [复算与账本](extensions/microvascular/P2_PATH_SCALE.md) · [报告](../results/GENFP_MICRO_PATH_SCALE_2026-12-15.md)。A 固定受损管和总搬量验证 59 次交换；B 新生成 N42/150/300 各 24 张合成图，六组策略 3,168 条轨迹。离线候选和远端归因分别记账。

[P2-X10 首步替换协议](protocols/GENFP_MICRO_FIRST_SWAP_2026-12-15.md) · [执行与复算](extensions/microvascular/P2_FIRST_SWAP.md) · [结论](../results/GENFP_MICRO_FIRST_SWAP_2026-12-15.md)。固定 X9b 的 E-Soft，实验臂只在第一笔读出 O-Soft。完整 D/N 与闭塞 D 各两种子，共 636 条合成轨迹，不涉及训练和真实留出。

[P2-X9a 误差校准](protocols/GENFP_MICRO_FEEDBACK_2026-12-15.md) · [X9b 协调训练](protocols/GENFP_MICRO_COORDINATION_2026-12-15.md) · [复算、指纹与预算](extensions/microvascular/P2_COORDINATION.md) · [验收](../results/GENFP_MICRO_COORDINATION_2026-12-15.md)。先封存 4,072 个同状态选择，再检查训练梯度。冻结骨干，O/L/E/G × H/Soft × 两种子 16 组均完成 24 轮，未按留出表现选轮。

[P2-X8 协议](protocols/GENFP_MICRO_ASSESS_2026-12-15.md) · [同配额排序](protocols/GENFP_MICRO_ASSESS_ORDER_2026-12-15.md) · [余量拆解](protocols/GENFP_MICRO_ASSESS_SPLIT_2026-12-15.md) · [复算入口](extensions/microvascular/P2_ASSESS.md) · [结果](../results/GENFP_MICRO_ASSESS_2026-12-15.md)。4,072 个冻结决策，先封存比较，再核验真实结果。无训练与新候选平衡，X7 缺失文件的恢复另计。

[P2-X7 协议](protocols/GENFP_MICRO_TRACE_2026-12-15.md) · [单步端点补记](protocols/GENFP_MICRO_TRACE_ENDPOINT_2026-12-15.md) · [运行与复核](extensions/microvascular/P2_TRACE.md) · [结果](../results/GENFP_MICRO_TRACE_2026-12-15.md)。冻结 E0、P 两策略，区分首次恢复后失守、当时少采纳的余程得益、即时动作可避免的失灌。探针不参与执行。

[P2-X6 协议](protocols/GENFP_MICRO_CENTER_2026-12-15.md) · [运行与复算](extensions/microvascular/P2_CENTER.md) · [结果](../results/GENFP_MICRO_CENTER_2026-12-15.md)。独立训练底图冻结参考均值与方向，两种子、两种投放，完整与首次恢复接续分别验收。只读回放完毕，不启动训练。

[P2-X5 协议](protocols/GENFP_MICRO_PASSIVE_2026-12-15.md) · [运行与归档](extensions/microvascular/P2_PASSIVE.md) · [结果](../results/GENFP_MICRO_PASSIVE_2026-12-15.md)。实验室与本机对照结构零流证书，实验室冻结 15 步单拍及批次扰动；未更新权重。B 从文档指定的续接入口运行。

[P2-X4b/c 事前协议](protocols/GENFP_MICRO_FACTORS_2026-12-15.md) · [运行与复算](extensions/microvascular/P2_FACTORS.md) · [同机合成结果](../results/GENFP_MICRO_FACTORS_2026-12-15.md)。已完成 O/P × H/Soft × 两种子，另复评 X3 四份权重。时序目标只做 E0 体检，T、PT 未启动。

[P2-X4a 时序主检](protocols/GENFP_MICRO_SUFFIX_2026-12-15.md) · [稳定起点补记](protocols/GENFP_MICRO_SUFFIX_COMPANION_2026-12-15.md) · [复算入口](extensions/microvascular/P2_SUFFIX.md) · [离线证据](../results/GENFP_MICRO_SUFFIX_2026-12-15.md)。6,504 条历史合成轨迹和定流功率纠错核查；未更新权重、未运行新平衡。

[P2-X3 采纳学习协议](protocols/GENFP_MICRO_LEARN_2026-12-15.md) · [实现与复现](extensions/microvascular/P2_LEARN.md) · [合成裁决](../results/GENFP_MICRO_LEARN_2026-12-15.md)。冻结同一单骨架，两种子各训练均匀与多目标软分配两个 433 参数采纳头，完整 15 步反传。四份权重已归档，未过联合验收。

[P2-X2 连续采纳与多目标交换](protocols/GENFP_MICRO_X2_2026-12-15.md) · [可用选择空间和隐函数](../docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md#43-采纳量限制落点选择的空间) · [复核与成本](extensions/microvascular/P2_X2.md) · [结果](../results/GENFP_MICRO_X2_2026-12-15.md)。五项冻结对照完成，X-Q 额外求解单列。

[P2-X 材料交换协议](protocols/GENFP_MICRO_EXCHANGE_2026-12-15.md) · [冻结回放、闭环与独立复算](extensions/microvascular/P2_X.md) · [结果](../results/GENFP_MICRO_EXCHANGE_2026-12-15.md)。R 使用当前物理场和有限传播，无新增平衡；X 额外求解两个候选与转置响应，单列物理参照。未重训或复评真实网。

[P2-G 逐管调节协议](protocols/GENFP_MICRO_GATE_2026-12-15.md) · [四份新权重、合成验收与投影复算](extensions/microvascular/P2_GATE.md) · [结论](../results/GENFP_MICRO_GATE_2026-12-15.md)。新增 gated 与 damage_gated 各两种子，均值门与仅共享项是同状态单拍干预。没有新增真实图评测。

[P2 三阶段训练协议](protocols/GENFP_MICRO_P2_TRAIN_2026-12-14.md) · [训练、封权、压力测试与离线复核](extensions/microvascular/P2_TRAIN.md) · [结果](../results/GENFP_MICRO_P2_TRAIN_2026-12-14.md)。真实解剖评测已完成，后续从归档复核。

[P2 前置核查](protocols/GENFP_MICRO_P2_PRECHECK_2026-12-14.md) · [冻结回放与复算](extensions/microvascular/P2_PRECHECK.md) · [结果](../results/GENFP_MICRO_P2_PRECHECK_2026-12-14.md) · [CDU 静态源审查](baselines/audit_cdu_sources.py)及[版本、适用性与调用计数](../docs/baselines/GENFP_CDU_AUDIT_2026-12-14.md)。均未开训。

[P1e 水网单变量收口](protocols/GENFP_PRESSURE_SCALE_2026-12-14.md) · [执行与复核](pressure_scale/README.md) · [结果](../results/GENFP_PRESSURE_SCALE_2026-12-14.md)。[P2 同压流起点的边界对照](protocols/GENFP_MICRO_P2_2026-12-14.md) · [有限交换代数验算](extensions/microvascular/check_boundary_pair.py)。

[P1d 冻结 Sec-y 闭环与梯度](protocols/GENFP_SEC_Y_LOOP_2026-12-14.md) · [执行及复算](sec_y_loop/README.md) · [结果](../results/GENFP_SEC_Y_LOOP_2026-12-14.md)。两种子七组闭环和零更新梯度核查已完成。

[P1c 对象与供料路径绑定](protocols/GENFP_PATH_BINDING_2026-12-14.md) · [重建、拟合与独立复算](path_binding/README.md) · [结果](../results/GENFP_PATH_BINDING_2026-12-14.md)。已完成离线配对与修正后预演复核。

[P1 事前协议](protocols/GENFP_FUNCTIONAL_HOLD_P1_2026-12-14.md) · [P0 与 P1 复现](absolute_service/README.md) · [P1a 持有对照](../results/GENFP_FUNCTIONAL_HOLD_P1A_2026-12-14.md) · [P1b 标量查询对照](../results/GENFP_FUNCTIONAL_HOLD_P1B_2026-12-14.md)。两轮已完成，事前协议按原哈希保留。

[归档预演协议](protocols/GENFP_SERVICE_PREVIEW_2026-12-14.md) · [预演、割线和 GRU 重建](audit_service_preview.py) · [去重与汇总](summarize_service_preview.py) · [结果及命令](../results/GENFP_SERVICE_PREVIEW_2026-12-14.md)。

[五城 A1-v3 只读协议](protocols/GENFP_WATER_A1_V3_2026-12-13.md) · [封权与验收](evaluate_genfp_water_a1_v3.py) · [交付、失压与供料核验](summarize_genfp_water_a1_v3.py) · [结果及命令](../results/GENFP_WATER_A1_V3_2026-12-13.md)。

[路径外等搬量干预协议](protocols/GENFP_OFFPATH_TRANSFER_2026-12-13.md) · [定向、随机与 D 重叠](audit_offpath_transfer.py) · [配对汇总](summarize_offpath_transfer.py) · [结果及命令](../results/GENFP_OFFPATH_TRANSFER_2026-12-13.md)。

[N352 再失压协议](protocols/GENFP_SERVICE_RELAPSE_2026-12-13.md) · [样本封存](freeze_service_relapse.py) · [冻结动作](audit_service_relapse.py) · [源流量与绕流](audit_relapse_flow_split.py) · [出力核对](check_relapse_sources.py) · [汇总](summarize_service_relapse.py) · [结果与复现](../results/GENFP_SERVICE_RELAPSE_2026-12-13.md)。

[分辨率与规模协议](protocols/GENFP_SERVICE_RESOLUTION_2026-12-13.md) · [等价拆管](audit_service_resolution.py) · [新规模](screen_service_scale.py) · [统计](summarize_service_resolution.py) · [完整观测复核](check_service_resolution_tail.py) · [结果与复现](../results/GENFP_SERVICE_RESOLUTION_2026-12-13.md)。

[T15 续跑与顺流对偶协议](protocols/GENFP_SERVICE_CARRY_DAG_2026-12-13.md) · [冻结诊断](audit_service_carry_dag.py) · [分层与配对](summarize_service_carry_dag.py) · [结果与复现](../results/GENFP_SERVICE_CARRY_DAG_2026-12-13.md)。使用旧广域挑战和封存风险验证集，不更新策略。

[满刺激首步与换位协议](protocols/GENFP_SERVICE_ALLOCATION_2026-12-13.md) · [两侧等量干预和水头分解](audit_service_allocation.py) · [分组统计](summarize_service_allocation.py) · [匹配补检](check_service_allocation_match.py) · [报告与复现命令](../results/GENFP_SERVICE_ALLOCATION_2026-12-13.md)。只读旧五批合成图。

## 服务路径反馈与复核

[候选动作风险离线门控](protocols/GENFP_ACTION_RISK_GATE_2026-12-13.md) · [封图](freeze_action_risk.py) · [特征与反事实标签](extract_action_risk.py) · [训练与冻结验证](fit_action_risk.py) · [分数复算](audit_action_risk_scores.py) · [结果与执行顺序](../results/GENFP_ACTION_RISK_GATE_2026-12-13.md)。未通过，不进入闭环。

[预警与恢复诊断协议](protocols/GENFP_WARNING_RECOVERY_2026-12-13.md) · [首动作和记忆](audit_warning_recovery.py) · [独立新图](confirm_warning_recovery.py) · [下一步风险](probe_warning_risk.py) · [恢复回放](audit_recovery_transfer.py) · [汇总](summarize_warning_recovery.py) · [结果](../results/GENFP_WARNING_RECOVERY_2026-12-13.md)。

[留存与竞争门协议](protocols/GENFP_RETAIN_AUTHORITY_2026-12-13.md) · [门控与训练](train_service_gates.py) · [冻结评测](evaluate_service_gates.py) · [配对统计](summarize_service_gates.py) · [结果](../results/GENFP_RETAIN_AUTHORITY_2026-12-13.md)。

[直接服务读出协议](protocols/GENFP_DIRECT_SERVICE_2026-12-13.md) · [保真门控](check_direct_service.py) · [实验室入口](direct_service_lab.sh) · [冻结评测](evaluate_direct_service.py) · [位置换位](audit_direct_witness.py) · [自主状态同拍回放](audit_direct_release.py) · [门值上限](audit_service_authority.py) · [结果](../results/GENFP_DIRECT_SERVICE_2026-12-13.md)。

[UD 首步交叉协议](protocols/GENFP_UD_FIRST_CROSS_2026-12-13.md) · [首步四格与闭环](audit_ud_cross.py) · [第二步同状态回放](audit_ud_second_cut.py) · [离线混合](audit_ud_dilution.py) · [结果与归档](../results/GENFP_UD_FIRST_CROSS_2026-12-13.md)。

[冻结 W1 两臂协议](protocols/GENFP_CONDITIONAL_SERVICE_2026-12-13.md) · [预封面板](prepare_conditional.py) · [门控](check_conditional.py) · [训练](train_conditional.py) · [交付和出带回放](evaluate_conditional.py) · [换位](swap_conditional.py) · [汇总](summarize_conditional.py) · [归档复核](audit_conditional_archive.py) · [结果](../results/GENFP_CONDITIONAL_SERVICE_2026-12-13.md)。

[四臂配对协议](protocols/GENFP_SERVICE_PAIR_2026-12-13.md) · [独立图](freeze_service_pair.py) · [物理见证](seal_service_witness.py) · [前史](prepare_service_opportunities.py) · [门控](check_service_pair.py) · [训练](train_service_pair.py) · [固定末轮评测](evaluate_service_pair.py) · [换位回放](audit_service_pair.py) · [近端](audit_service_inlets.py) · [全程屏蔽](audit_service_mask.py) · [汇总](summarize_service_pair.py) · [结果与归档](../results/GENFP_SERVICE_PAIR_2026-12-13.md)。

[首轮逆流判据](../docs/method/GENFP_REVERSE_SERVICE_2026-12-13.md) · [冻结轨迹回放](audit_reverse_service.py) · [离线汇总](summarize_reverse_service.py) · [双向可达性与差分核对](audit_service_reach.py) · [结果和复现](../results/GENFP_REVERSE_SERVICE_2026-12-13.md)。原始等余量见证来自[冻结回放](../results/GENFP_FROZEN_CHECKS_2026-12-13.md)。

[Πnet 与 FSNet 双域图适配](../results/GENFP_TOP2_EXTERNAL_BASELINES_2026-12-13.md)及[微血管数据与物理预检](../docs/protocols/GENFP_MICROVASCULAR_DATA_PROTOCOL_2026-12-13.md)单列。常态验收按下节统一条件读数。

## 五城 A1-v2 冻权验收（已完成）

2026-12-13 单独授权的常态复评已完成。[协议](protocols/GENFP_WATER_A1_V2_2026-12-13.md) · [评测](evaluate_genfp_water_a1_v2.py) · [汇总](summarize_genfp_water_a1_v2.py) · [历史逐比特核验与制图](plot_genfp_water_a1_v2.py) · [五城结果与运行记录](../results/GENFP_WATER_A1_V2_2026-12-13.md)。以下各阶段的停走状态按当时记录保留。

## 全局服务状态对照（已完成）

[冻结协议与运行口径](protocols/GENFP_GLOBAL_SERVICE_2026-12-12.md) · [机制理论](../docs/method/GENFP_GLOBAL_SERVICE_2026-12-12.md) · [结果报告](../results/GENFP_GLOBAL_SERVICE_2026-12-12.md)。两臂同起点、同数据顺序、12 轮 192 次更新、种子 0/1；检查脚本为 [check_global_service.py](check_global_service.py)、[梯度审计](audit_global_gradients.py)，训练为 [train_global_service.py](train_global_service.py)，评测与汇总为 [evaluate_global_service.py](evaluate_global_service.py)、[summarize_global_service.py](summarize_global_service.py)，远端反事实附加统计为 [global_service_contrasts.py](global_service_contrasts.py)。服务器运行目录、哈希、门控和测试摘要见结果报告末尾；本阶段未评真实五城。

[首次越界诊断与 E24 收敛结果](../results/GENFP_GLOBAL_CONVERGENCE_2026-12-12.md)。协议、冻结反事实及 24 轮执行入口见 [GENFP_GLOBAL_CONVERGENCE_2026-12-12.md](protocols/GENFP_GLOBAL_CONVERGENCE_2026-12-12.md)、[audit_global_boundary.py](audit_global_boundary.py)、[train_global_convergence.py](train_global_convergence.py)、[audit_global_convergence.py](audit_global_convergence.py)、[evaluate_global_convergence.py](evaluate_global_convergence.py)、[summarize_global_convergence.py](summarize_global_convergence.py)。四批常态均至少一格超限。后续单独完成上节的只读 A1-v2。

**封存数据复核：**[逐种子交付与常态尾部核对](audit_global_delivery.py)直接读取 `archive/water_global_service/GLOBAL_CONVERGENCE.tar.gz`，不训练或访问城市数据。[研究盘点](../docs/method/GENFP_READAPTATION_STATUS_2026-12-11.md) · [水网 W1 双任务与在线恢复](protocols/GENFP_WATER_W1_DUAL_AND_ONLINE_PLAN_2026-12-11.md) · [线性切换与水网分流协议](protocols/GENFP_READAPTATION_PLAN_2026-12-11.md)。

## 既有实验与复现

[服务条件自适应](protocols/GENFP_CONDITION_2026-12-12.md)：[训练](train_condition.py)、[验收](evaluate_condition.py)、[主表](summarize_condition.py)、[同图联合交付](summarize_condition_pairs.py)、[首达后放宽](audit_condition_release.py)。

[常态与压力闭环差额](protocols/GENFP_CLOSEDLOOP_2026-12-12.md)：[训练](train_closedloop.py)、[验证选模](validate_closedloop.py)、[评测队列](queue_closedloop.sh)、[模块归因](audit_closedloop_blocks.py)、[同状态门槛反事实](audit_closedloop_threshold.py)。

[从 M 恢复常态效率的位移对照](protocols/GENFP_ALIGNMENT_PROJECTION_2026-12-12.md)：[训练](train_alignment_projection.py)、[评测](evaluate_alignment_projection.py)、[队列](queue_alignment_projection.sh)。

[原 P 评分与梯度对齐](protocols/GENFP_PRESSURE_ALIGNMENT_2026-12-12.md)：[压力边界](audit_alignment_frontier.py)、[全训练集梯度](audit_alignment_gradients.py)、[二因素训练](train_pressure_alignment.py)、[评测](evaluate_pressure_alignment.py)、[共享回放](protocols/GENFP_SHARED_REPLAY_2026-12-12.md)。

[竞争强度与过程监督](protocols/GENFP_COMPETITION_SCALE_2026-12-12.md)：[训练前门控](check_competition.py)、[独立面板](freeze_competition.py)、[同序训练](train_competition.py)、[验证集倍率和闭环测试](evaluate_competition.py)、[统计裁决](summarize_competition.py)。

[紧压头合成四臂](../results/GENFP_DEMAND_RELEASE_2026-12-12.md)：[协议和复现命令](protocols/GENFP_DEMAND_RELEASE_2026-12-12.md)、[结构测试](check_demand_release.py)、[面板](freeze_demand_release.py)、[训练](train_demand_release.py)、[评测](evaluate_demand_release.py)、[配对统计](summarize_demand_release.py)。

水网 [冻结压力归因](../results/GENFP_PRESSURE_PATH_2026-12-12.md)：[局部与广域配对口径](protocols/GENFP_PRESSURE_PATH_DETAIL_2026-12-12.md)、[状态干预和等搬量回放](diagnose_genfp_pressure_path.py)、[分层汇总](summarize_genfp_pressure_path.py)。

独立动作直连对照：[协议](protocols/GENFP_WATER_REFLEX_PATH_2026-12-12.md)、[初始化验证和续训](train_genfp_water_reflex.py)、[只读队列](queue_genfp_water_reflex.sh)、[配对统计](summarize_genfp_water_reflex.py)。

水网 [A3 同起点状态与历史对照](../results/GENFP_WATER_A3_2026-12-12.md)：[事前协议](protocols/GENFP_WATER_A3_2026-12-12.md)、[复现命令](protocols/GENFP_WATER_A3_REPLAY_2026-12-12.md)、[重放与冷训](train_genfp_water_a3.py)、[复评](evaluate_genfp_water_a3.py)、[统计](summarize_genfp_water_a3.py)、[欠压范围核查](audit_genfp_water_a3.py)。

水网 [A2 标准 GRU 断管续训](../results/GENFP_WATER_A2_2026-12-12.md)：[事前协议](protocols/GENFP_WATER_A2_2026-12-12.md)、[续训入口](train_genfp_water_a2.py)、[复评队列](queue_genfp_water_a2_eval.sh)。原训练与真实五城结果分别保留。

W1 常态／预设故障单变量配对已完成，见 [D0/D1 报告](../results/GENFP_WATER_W1_DUAL_2026-12-12.md)。训练入口 [train_genfp_water_w1_dual.py](train_genfp_water_w1_dual.py)，冻结评测 [assess_genfp_water_w1_dual.py](assess_genfp_water_w1_dual.py)，执行与汇总用 [队列](queue_genfp_water_w1_dual.sh) 和 [配对复核](summarize_genfp_water_w1_dual.py)。

相同故障信号的[拼接与动作读出协议](../docs/method/GENFP_FAULT_READOUT_COMPARISON_2026-12-10.md)使用 [queue_fault_readout_comparison.sh](queue_fault_readout_comparison.sh) 与 [summarize_fault_readout_comparison.py](summarize_fault_readout_comparison.py)，见[短配对结果](../results/GENFP_FAULT_READOUT_E35_2026-12-10.md)。

PhysProp 的故障响应对齐为[独立候选](../docs/method/GENFP_FAULT_RESPONSE_PROP_SPEC_2026-12-10.md)，默认常态流读出不变。冻权入口：[diagnose_physprop_fault_alignment.py](diagnose_physprop_fault_alignment.py)，[初验记录](../results/GENFP_FAULT_RESPONSE_PROP_INITIAL_2026-12-10.md)。

GenFP-PhysProp 的[方法规范](../docs/method/GENFP_PHYSPROP_SPEC_2026-12-10.md)、[执行门控](protocols/GENFP_PHYSPROP_GATE_2026-12-10.md)和[运行记录](../results/GENFP_PHYSPROP_STAGE0_TO_2_2026-12-10.md)。Stage 0 用 [diagnose_np_water_equal_tv.py](diagnose_np_water_equal_tv.py)，Stage 2 用 [queue_physprop_stage2.sh](queue_physprop_stage2.sh)，只运行两域两种子合成门控。

2026-12-10 `NP-GNN-GRU + BoxSoftmax` 水网切线/精确 N-1 观测因果诊断已完成，五种子 E35/E105 与 T10 同状态动作探针结论见[完整结果](../results/NEURAL_PHYSARUM_V2_WATER_CAUSAL_2026-12-10.md)，训练入口为 [train_np_water_anchors.py](train_np_water_anchors.py)，协议见[水网因果诊断门](protocols/GENFP_NP_WATER_CAUSAL_GATE_2026-12-10.md)。训练在 `lab` 上运行，两臂共用 `feas_norm` 选模和数据参考。冻结权重的 T10 动作利用诊断入口为 [diagnose_np_water_sensor_action.py](diagnose_np_water_sensor_action.py)。响应交换与状态收益交换支线保持冻结，历史记录保留。

下列主评测 ID 复现首版共同更新和逐边头；可加 `legacy-` 复现更早的模型。12 月 7 日的[统一模型设计](../docs/method/GENFP_MODEL_SPEC.md)和[历史主表](../results/GENFP_MAIN_RESULTS_TABLE.md)采用 **UniversalDyn7**，其冻结实验从专用入口复现：Suite A 用 [run_genfp_factorized.py](run_genfp_factorized.py) 与 [eval_genfp_factorized_main.py](eval_genfp_factorized_main.py)，其他线性参数组用 [run_genfp_linear_tasks.py](run_genfp_linear_tasks.py)，水网用 [run_genfp_factorized_water.py](run_genfp_factorized_water.py) 与 [eval_genfp_factorized_water_main.py](eval_genfp_factorized_water_main.py)。配置和权重来源见[结果归档](../results/GENFP_UNIVERSAL_DYN7_FULL_MATRIX_2026-12-07.md)。

| 分组 | 任务 | 命令 ID | 已有证据 |
|---|---|---|---|
| 主评测 | 合成线性，含规模 OOD | `linear-synthetic` | [历史合成线性结果](../outputs/phase2_3_unified/phase2_3_unified_results.md) |
| 主评测 | 真实线性迁移：SNDlib、IEEE、东京地理 | `sndlib-transfer`、`ieee-transfer`、`tokyo-transfer` | [真实线性主表](../results/GENFP_MAIN_RESULTS_TABLE.md#3-真实线性迁移) |
| 主评测 | 水网：合成规模 OOD、Hanoi 与真实五城 | `water-synthetic-hanoi`、`water-real` | [水网主表](../results/GENFP_MAIN_RESULTS_TABLE.md#4-非线性水网) |
| 内部对照 | 旧图级策略，联合和分域训练；联合等时验收 | `shared-graph-training`、`shared-graph-timing` | [冻结协议](protocols/SHARED_NEURAL_POLICY_PLAN.md)、[正式结果](../results/MAIN_TABLE_EXECUTION_2026-12-05.md#phase-b-正式验收未通过) |
| 机制 | 旧符号规则的替换对照 | `symbolic-control` | [符号机制记录](history/PHASE3_RIGOR_REPAIR.md#符号刹车受控对照) |
| 外部基线 | 学习基线协议、非学习 PGMM 先导和分布式 OT 复现 | `pgmm-pilot`；分布式 OT 按其专用命令 | [学习基线](baselines/EXTERNAL_BASELINE_REVIEW_2026-12-03.md)、[PGMM](baselines/PGMM_EXECUTION.md)、[分布式 OT](baselines/PHASE3C_DISTRIBUTED_PHYSARUM.md) |

三组静态主表和外部对照的投稿规划保存在 [12 月 7 日执行方案](protocols/GENFP_ICML2027_EXECUTION_PLAN_2026-12-07.md)；运行中工况切换使用本页顶部的新方案。

重构后的响应编码与守恒交换模型使用 [线性机制试验入口](run_genfp_response_exchange.py)。训练、同状态等量转移和 T5/T15 对照的具体命令见[首轮架构与验收](../docs/method/GENFP_RESPONSE_EXCHANGE_2026-12-09.md#复现)。

外部学习对照 DiOpt 已有独立的标签、训练和冻结推理入口，适用于水网、合成线性和真实线性迁移。[执行命令与论文机制映射](baselines/DIOPT.md)

## 查入口与启动

在仓库根目录执行：

```text
python experiments/run.py list
python experiments/run.py show linear-synthetic
python experiments/run.py run linear-synthetic --name linear-s0 -- --device cuda
python experiments/run.py run sndlib-transfer --name linear-s0 -- --checkpoint results/runs/linear-synthetic/linear-s0/edge_policy.pt
python experiments/run.py run water-synthetic-hanoi --name water-s0 -- --device cuda
python experiments/run.py run water-real --name water-s0 -- --checkpoint results/runs/water-synthetic-hanoi/water-s0/edge_policy.pt
```

`list`、`show` 和 `--dry-run` 不运行实验；通过 `--` 传递任务参数。合成入口默认训练并评估，也可用 `--checkpoint` 只评估。真实迁移入口必须提供本域的冻结权重；`--case` 可限指定案例。`--smoke` 是独立的小样本协议，训练和迁移必须同时声明，不能混作正式权重。新版默认用固定 15 步同时记录单位倍率和神经倍率，水网区分终态与最佳已核验达标解；用 `--seed` 分开启动不同种子。新结果写在 `results/runs/<ID>/<name>`，同名目录已存在时拒绝启动。[数据依赖](../data/README.md)与原路径保持不变。

线性合成入口用 `--linear-task` 选择历史主表中的四套任务；真实线性入口只接默认 `suite_a_fullcover` 权重。SNDlib 默认覆盖全部 26 张归档网络。当前正式运行见[线性主实验协议](protocols/GENFP_LINEAR_MAIN_2026-12-05.md)。

共享边策略可显式开启 `--edge-history` 增加已接受步的边际收益变化观察；默认模型不变。线性 CUDA 运行可加 `--fast-cuda` 启用融合求根与材料坐标复用；加载该路径生成的权重时沿用此标记。首轮对照见[边际收益历史实验协议](protocols/GENFP_EDGE_HISTORY_2026-12-06.md)。

固定步数主表、内部等时验收和调用方硬时限交付是三件不同的事。硬时限仍按[主表附录计划](../results/GENFP_MAIN_RESULTS_TABLE.md#5-两项附录)后置。阶段名称对应的旧文档可从 [history/](history/) 和[迁移记录](../docs/history/PROJECT_REORGANIZATION_2026-12-05.md)追溯。

Neural Physarum v2 是独立于现有主表入口的新架构试验，按[定向审查与执行记录](../docs/method/GENFP_NEURAL_PHYSARUM_EXECUTION_2026-12-08.md)和[线性 MVP 协议及结果](protocols/GENFP_NEURAL_PHYSARUM_V2_LINEAR_2026-12-08.md)复现。训练和只读诊断入口分别为 [run_neural_physarum_v2.py](run_neural_physarum_v2.py) 与 [diagnose_neural_physarum_v2.py](diagnose_neural_physarum_v2.py)；它尚未替换任何主表权重或历史结果。
