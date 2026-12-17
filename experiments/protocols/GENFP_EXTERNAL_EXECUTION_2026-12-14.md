# 外部比较执行记录

2026-12-14。这是实际执行记录，保留事后发现的偏差和修正。理论、旧方案和旧结果不变。[基线协议](../../docs/baselines/GENFP_BASELINE_AND_TASK_PROTOCOL_2026-12-09.md) · [作者任务](../../results/GENFP_BASELINE_NATIVE_2026-12-14.md) · [水网](../../results/GENFP_FORMAL_WATER_2026-12-14.md) · [线性](../../results/GENFP_FORMAL_LINEAR_2026-12-14.md)

## 输入和冻结

- 工作目录 `lab:/mnt/data01/Zhangxuheng/bioai_formal_20261214_NfCt8K`，解释器 `/home/ices204/anaconda3/bin/python`。项目代码按工作树镜像 `src` 和 `experiments`，将 [formal_* 脚本](../baselines) 同步至运行根。设置 `PYTHONPATH=$PWD:$PWD/experiments`、`PYTHONDONTWRITEBYTECODE=1`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`，OMP/MKL/OpenBLAS 单线程；原生任务依赖用分目录隔离，未更改服务器全局环境。实际环境与输入 SHA 见[原生日志](../../results/GENFP_BASELINE_NATIVE_2026-12-14.json)。
- 线性 `np/` 指向 `/mnt/data/Zhangxuheng/bioai_np_pressure_20261209_mCLEqo/linear`，使用 `sparse/seed{0,1}` 和 `accelerated/sparse/seed{2,3,4}` 完整协议，排除无完训协议的另一份 seed2。原 graph files 取同目录上一级的 `archive/raw_data`。四套历史质量参照均从 `outputs/phase2_3_unified/phase2_3_unified_results.json` 取得，SHA-256 为 `0e1b72f1606db82435d6cbc203b94eddad5e7fdebc7e8e743cdc48a3499e6750`，与旧 Suite A 实验一致。
- 水网子目录 `wa` 的 `train.pt / panels.pt / frozen.json / prior / prev / archived_w1` 只读指向 `/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD` 同名输入。Plain 来自 `/mnt/data01/Zhangxuheng/bioai_single_o_20261214_lPCuBe` 的 `sealed.json` 及对应 `plain0/1`，仅加载其参数、旧训练日志与五城原交付。A1 图指纹和原网来自 `/mnt/data/Zhangxuheng/bioai_fsnet_water_20261211_awZWQm`，分别链接为 `wa/baseline` 和 `wa/archive` 对应目录。

## 原生任务

锁定作者提交与数据后再运行。FSNet 源文件放 `fsnet_author`，Πnet 放 `pinet`，Go with the Flow 放 `gwtf_author`。原生工作目录及第三方依赖独立，W&B disabled。原始作者发布材料保留在实验室，不在交付包内分发。运行时按各子任务设置相应依赖目录：

1. FSNet 使用 `deps:fsdeps`，完整凸任务 `python formal_native_fs.py TASK SEED`，TASK 取 qp/qcqp/socp，SEED 取 2025/2027/2029，成本短跑用 `--cost`。每个组合独立目录。先完成 QP 原生审阅，再完成其余两类。运行 `python formal_verify_fs.py` 核验独立重算。原生数值与论文差异单列。
2. Πnet 使用 `deps:pinet/src`，JAX CPU x64；运行作者 `src/test/test_benchmarks_smoke.py` 导出 `pi_native.xml`，随后 `python formal_parity.py` 对齐投影和梯度。独立补跑作者 dc3_simple_1 配置，单独加 `pimat`，五个种子保存到 `pinet / pi_run_1 … pi_run_4`。
3. Go with the Flow 使用 `gwsource:gwdeps:gwtf_author`，`python formal_native_gwtf.py`。预编译的 torch_scatter 轮子与实验室 glibc 不兼容，使用系统 PyTorch 本地编译 CPU 扩展；仅 CPU 加载作者权重。最后 `python formal_sources.py` 生成来源清单。

## 共同任务

- Suite A 用 `python formal_linear.py METHOD SEED STAGE`，METHOD 取 np/pi/fs，种子 0 至 4，STAGE 为 cost/train/evaluate；np 只用 evaluate。先保留旧有界适配，后用 `--uncapped` 对 pi/fs 排除范围限制；新增 fsbox 使用 `--uncapped` 目录和全盒 sigmoid 变换。统一调用 `formal_designs.py` 和 `formal_summary.py` 的默认版及 `--uncapped` 版，核对初始适配偏差。不因后续适配重选主模型。
- 另三任务以 `python formal_suites.py TASK refs` 在替换后的 192 张训练图重新生成参考。TASK 为 suite_b_fullcover/suite_gamma1_5/suite_h1。依次运行 `python formal_suites.py TASK STAGE METHOD SEED DEVICE`，先做首轮成本与梯度检查；三组都按协议 35 轮，原生方法图适配只用 CPU，主模型单源 CPU，另两组 CUDA。未新增单源 OOD100，原切分只到 OOD50。CPU 冻评，`formal_queue.py` 按检查点落盘次序调度，`--scale` 对应 fsbox。
- `formal_gates.py` 复核旧入口、梯度、置换、全区间及零分数初值。对 suite_a_fullcover 和另三任务分别运行 `python formal_main.py TASK`，读取每个模型各图的终态材料重算物理状态，检查训练图与选模等条件；最后无参数运行 `formal_main.py` 合并。没有通过 Kirchhoff 残差校验的解保持失败，不调整容差。
- 水网以下命令在 `wa` 下执行，脚本位于上一级。先运行 `formal_water.py METHOD DEVICE`，pi/fs 的 CPU 和 CUDA 门控均检查常态、紧、广域和宽松副本及有限梯度。随后 `formal_water.py METHOD cpu --seed SEED` 完整训练两个种子，固定末轮。各段任务完全读取前史批序，计训练调用，不把主模型的教师权重给外部预测器。
- `formal_holdout.py` 以 id、ood、normal_id、normal_ood、seal 顺序生成并封存独立面板。对 plain/pi/fs 分种子用 `formal_water_score.py METHOD SEED PANEL` 跑四格，同一组的受压和宽松条件在图间保持可追溯。所有合成末态到齐才运行 city。只读 `formal_water_raw.py SEED` 比较 FSNet 修复前分配。最后 `formal_water_summary.py` 读终态份额核验每笔结果、重新配对。原单源面板补表入口 `formal_water_original.py METHOD SEED` 和 `formal_water_original.py verify`。不把含故障旧表与本次常态数字混用。
- 保存的训练室日志包含前置失败、成本预检与索引，正式汇总只读取完整模型和核验后的逐图文件。重跑时使用新沙盒，按原提交和输入重新构建目录，避免把新旧源文件写到同一个运行目录中。
