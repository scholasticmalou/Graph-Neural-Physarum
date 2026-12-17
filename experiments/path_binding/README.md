# P1c 对象与供料路径绑定

[固定协议](../protocols/GENFP_PATH_BINDING_2026-12-14.md) · [结果](../../results/GENFP_PATH_BINDING_2026-12-14.md) · [前轮](../../results/GENFP_FUNCTIONAL_HOLD_P1B_2026-12-14.md)

## 本地只读校验

在活跃工作树根目录，Python 3.10+、NumPy：

~~~powershell
python -B experiments/path_binding/verify_binding.py
~~~

依赖 archive/absolute_service_20261214、archive/functional_hold_p1b_20261214、archive/path_binding_20261214 及原协议、脚本。逐材料包核验 33,096 条有效图步，读模型哈希与分数，不反序列化模型。用按正例计数的独立公式复核并列分数及以底图为单位的配对区间。

## 实验室

目录 /mnt/data01/Zhangxuheng/bioai_binding_20261214_IAxdlv。原环境为 /mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh，使用它提供的工作目录和单线程数学库。若重放，使用新目录，以下依赖只读，禁止写入历史归档：

- 新根目录下 experiments/path_binding/ 放本目录五个脚本及 [unit_routes 的参考实现](../../src/genfp_coord_branch.py)，后者与实验室归档指纹一致。experiments/protocols/ 保留 P1c 协议原文件。
- experiments/absolute_service 指向 /mnt/data01/Zhangxuheng/bioai_p1b_20261214_Noyg6t/experiments/absolute_service，复用原训练器与统计器。archive/functional_hold_p1b_20261214 指向该次归档的同名目录。archive/absolute_service_20261214 指向 /mnt/data01/Zhangxuheng/bioai_p0_20261214_AbDi97，保留其依赖的旧缓存和解算栈。
- 新建空 archive/path_binding_20261214。Python 3.12.2、NumPy 2.5.0、sklearn 1.8.0。从新根目录依次执行；时序复核与拟合可独立运行。

~~~bash
envfile=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
dir="$PWD/experiments/path_binding"
GPU= bash "$envfile" "$dir/extract_binding.py" 8
GPU= bash "$envfile" "$dir/fit_binding.py"
GPU= bash "$envfile" "$dir/verify_online.py"
GPU= bash "$envfile" "$dir/report_binding.py"
GPU= bash "$envfile" "$dir/verify_binding.py"
~~~

replayed.json 锁定依赖与 300 个分片，paths.npz 对齐 P1b 输入顺序。fitted.json 锁定 20 份探针及各折预测。causal.json 是冻结模型内的动作前重建和错例。oof.csv 的 post 分数为负最小预估水头余量，非概率；step 为动作后的状态序号，episodes.csv 的 0 表示未发生。两种物理参照均按 1e−4 m 容差判别。summary.json 的 paired 才是种子等权主 AP 和区间。
