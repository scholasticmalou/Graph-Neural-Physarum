# 数据与复现依赖

**[U14 分组与准入核查](../results/GENFP_U14_TRANSFER_2026-12-16.md)** · [分组表](GENFP_U14_GROUPS_2026-12-16.csv) · [签名及分组锁](GENFP_U14_FREEZE_2026-12-16.json) · [复核入口](../experiments/transfer/README.md)。历史开发 38 组，新增候选 KL、FaDu 两组，另有 9 个隔离组。candidate 不表示已开放给模型，原始来源表继续保留。

**[2026-12-16 真实来源、规模与证据边界](GENFP_REAL_DATA_AUDIT_2026-12-16.md)** · [逐例文件指纹与角色](GENFP_SOURCE_INVENTORY_2026-12-16.csv)。清单中 case、constructed、anatomy、sensor_only、unused 分列；不合计为独立实网样本。SNDlib 26 个任务中有一对共享拓扑。

合成数据由现有生成器和拆分配置产生。真实拓扑及部分历史权重不随 Git 工作树提供；本目录记录路径，不复制或重新获取实验资产。原脚本从仓库根目录查找以下位置：

| 数据 | 原始入口或路径 |
|---|---|
| 合成线性图 | [图生成器](../src/datasets.py)、[历史拆分定义](../scripts/run_phase1_6.py) |
| 合成水网 | [生成器与水力数据结构](../src/hanoi_hydraulics.py)、[历史训练与验证构造](../scripts/run_phase2_4_hanoi.py) |
| SNDlib 拓扑 | `archive/raw_data/sndlib_xml/sndlib-networks-xml/`，[读取器](../src/sndlib.py) |
| IEEE/MATPOWER 拓扑 | `archive/raw_data/ieee_matpower/`，[读取器](../src/ieee_grid.py) |
| 真实水网 | `archive/raw_data/Hanoi.inp`、`archive/raw_data/epanet_wdn/`，[读取器](../src/hanoi_hydraulics.py) |
| 东京地理案例 | [用例与候选图加载](../src/tokyo_rail_bench.py)、[复现入口](../scripts/run_phase3b_tokyo.py) |

历史参考值和结果位于 [outputs/](../outputs/)。旧运行按各自动入口要求的归档和权重目录复现；冻结后的数值文件、预算和源文件摘要保持原样。真实数据不用于新版权重的训练或选模。
