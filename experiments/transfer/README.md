# U14 输入核验与冻结记录

[研究协议](../protocols/GENFP_U14_TRANSFER_2026-12-16.md) · [FaDu 源文件核查](../protocols/GENFP_U14_FADU_2026-12-16.md) · [结果](../../results/GENFP_U14_TRANSFER_2026-12-16.md) · [实验室执行记录](../../archive/genfp_transfer_prep_20261216/launch.json)

## 复查已冻结记录

在工作树根目录执行 python experiments/transfer/lock_transfer.py。默认只读，对照 U13 发布包与两种子、签名和分组、候选原态结果及相关源代码。原始公开文件不随 Git 发布。已有清单不得再次执行 --create；新分组应另立版本。测试见 [test_genfp_transfer_lock.py](../../tests/test_genfp_transfer_lock.py)。

## 按来源重新核查

复跑使用单独目录，保留已封存材料。生成数据按原出处的访问和引用条件使用，不分发原始文件。

1. [fetch_sources.py](fetch_sources.py) 只读公开仓库固定提交的快照和 MATPOWER 文件，检查 Git 版本及归档完整性；[audit_transfer_sources.py](audit_transfer_sources.py) 只解析，不执行下载内容。输入和来源清单位于 archive/genfp_transfer_prep_20261216。导出 FaDu 保留原值的中间数组、AcubeSAT v5.2 导热连接引用及逐文件摘要。网络数据列为首端 ID、末端 ID、直径、参考流量、比容、长度、类型，按原始记录顺序排列。
2. [kl_native.py](kl_native.py) 在独立实验室目录中读取原 kl.inp、项目 src/hanoi_hydraulics.py、src/material_coordinates.py 以及校验过的 Linux x86-64 CPython 3.12 WNTR 1.3.2 wheel。该工作目录下只放这三份输入和该脚本及 wheel。仅在临时目录提取 EPANET 2.2 库，原文件保留 GPM；项目侧临时生成受限 SI 副本。核对 [EPANET 接口枚举](https://github.com/OpenWaterAnalytics/EPANET/blob/v2.2/include/epanet2_enums.h)。
3. [fadu_native.py](fadu_native.py) 使用冻结 U13 运行目录作为 PYTHONPATH，仅载入既有流变物理模块。将上一步 sources/fadu_input.npz 和 intake.json 与此脚本一起放入实验室独立目录。以稀疏组装独立核验原态，不导入权重或进行结构优化。
4. 服务器只返回 kl 和 fadu 的原态核查及日志。权重与分组由 [lock_transfer.py](lock_transfer.py) 绑定。案例名称、来源和原文件摘要以 [逐记录表](../../data/GENFP_U14_GROUPS_2026-12-16.csv) 为准。分组依据是共用标本、设备或拓扑，不能凭文件名不同拆分。实验室目录和哈希见 launch.json，正式输出仅用于输入资格审查。
