# C3 结项与 C4-R 复核

[判决](../../results/GENFP_C3_DIRECTION_GATE_2026-12-17.md) · [压力报告](../../results/GENFP_C4_STRESS_2026-12-17.md) · [协议](../protocols/GENFP_C4_REAL_STRESS_2026-12-17.md) · [补充](../protocols/GENFP_C4_SCALE_CHECK_2026-12-17.md)

**只复核已有归档。** 在活跃工作树根目录运行。前两条读取结果并重建复核 CSV，不重训或改权重。

~~~text
python -B -m experiments.coordination.verify_direction archive/genfp_c3_dist_20261217
python -B -m experiments.coordination.verify_stress
python -B -m unittest discover -s tests -p "test_genfp_c*.py"
~~~

**独立复跑。** 已用实验室源目录 `/mnt/data01/Zhangxuheng/bioai_c3_dist_20261217_GyIJL9`（D）和 `/mnt/data01/Zhangxuheng/bioai_service_stress_20261216_isRjwl`（U）。另做副本以保留原记录。D 中有原 `held/`、`distributed/`、`data/` 和原冻结源码；U 中有完整已发布 v1 包及 [U15 输入](../../archive/genfp_service_stress_20261216/launch.json)。使用 D 作为运行目录，补入本次协议、以下入口及其依赖。Python 3.12.2，NumPy 2.5.0，SciPy 1.18.0，PyTorch 2.8.0，CPU FP64，OMP/MKL/OpenBLAS 各设 1。无线和输运源码在不同根目录，输运入口需以 U 为工作目录、设置 PYTHONPATH 为点；不把两个模型目录合并。

C3 在 D 的新副本运行 `python -B -m experiments.coordination.direction_gate`，产生 `finish/`。本机放入 `archive/genfp_c3_dist_20261217/finish/`。通过首条复核和原冻结判据后，C4 使用 D 下的 `archive/genfp_c4_stress_20261217/` 作为输出 R。仅从以下地址获取输入，保存原始 ZIP、核对[固定 SHA](../protocols/GENFP_C4_REAL_STRESS_2026-12-17.md)，不要执行压缩包内的代码。

| 文件（R 下） | 来源 |
|---|---|
| `input/uji.zip` | Torres-Sospedra 等，[UJIIndoorLoc](https://archive.ics.uci.edu/static/public/310/ujiindoorloc.zip)，[DOI](https://doi.org/10.24432/C5MS59) |
| `input/indoor.zip` | Bhatt，[Wireless Indoor Localization](https://archive.ics.uci.edu/static/public/422/wireless+indoor+localization.zip)，[DOI](https://doi.org/10.24432/C51880) |

在 D 中：[小块](measured_stress.py)从原 D2 权重发起 D3、关闭、错位、同信息规则、全撤和不动；[百对](measured_large.py)沿用同一接口。

~~~text
python -B -m experiments.coordination.measured_stress
python -B -m experiments.coordination.measured_large
python -B -m experiments.coordination.reach_certificate
~~~

在 U 中：`python -B <D>/experiments/coordination/transfer_stress.py <R>/transport`。读取原开发公开输入，按原 U15 代码真实求解，不需要任何确认集。五城原负荷和解剖案例的每条原态轨迹还必须与 U15 记录一致。将 R 带回工作树的同名目录，执行上述离线核验。每份数据含分组索引，信号列和行编号从 0 开始。表中 `on/off/shift` 对应 D3、D2 与错位负控，`first=16` 表示 15 步内未达标；输运 `best` 无达标解则 `at` 留空。源码和结果指纹见 [无线](../../archive/genfp_c4_stress_20261217/wireless/lock.json)、[大组](../../archive/genfp_c4_stress_20261217/large/lock.json)、[输运](../../archive/genfp_c4_stress_20261217/transport/done.json)、[证书](../../archive/genfp_c4_stress_20261217/certificates.csv)。
