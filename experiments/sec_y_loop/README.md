# P1d | 冻结 Sec-y 闭环

[冻结协议](../protocols/GENFP_SEC_Y_LOOP_2026-12-14.md) · [实验报告](../../results/GENFP_SEC_Y_LOOP_2026-12-14.md)

lab：/mnt/data01/Zhangxuheng/bioai_secy_20261214_bOXpJc。保留该目录。复现请另用空根目录，按当前目录结构放置 experiments/sec_y_loop 下的脚本及 experiments/protocols 下的原协议。archive/sec_y_loop_20261214 为本次新输出目录，其他归档只读：

- archive/absolute_service_20261214 指向 /mnt/data01/Zhangxuheng/bioai_p0_20261214_AbDi97
- archive/sec_ppr_20261214 指向 /mnt/data01/Zhangxuheng/bioai_sec_ppr_20261214_AjBIfT
- archive/path_binding_20261214 指向 /mnt/data01/Zhangxuheng/bioai_binding_20261214_IAxdlv/archive/path_binding_20261214

从新根目录逐行执行。前两个入口互相独立，各自在门控通过后并发处理分片；断线恢复时会核对协议与脚本摘要。模型推理与梯度核查均使用 CPU，后者不更新参数。

~~~bash
envfile=/mnt/data01/Zhangxuheng/bioai_auth_20261213_O9RtOD/service_gates_lab.sh
dir="$PWD/experiments/sec_y_loop"
GPU= bash "$envfile" "$dir/gradients.py" 12
GPU= bash "$envfile" "$dir/loop.py" 20
GPU= bash "$envfile" "$dir/summarize.py"
GPU= bash "$envfile" "$dir/verify.py"
~~~

- locked.py 引入 P0 原环境，确认模型、缓存、代码哈希。loop.py 中 0/A/B/C 是规则，plain0 和 sec0 的尾零是无干预，种子另列。按实际候选发生的批内求解记账，前史、正式动作和终态分开。每步继续写入一次真实状态产生的 GRU 隐态。
- runs 中 pred 最后一维为首检、半、四分之一、二次协调预测最小余量，未调用处 NaN。choice 为 0 持有、1 全步、2 半步、3 四分之一、4 二次协调。第二次提议只在 C 报警时有意义。alerts.csv 的 realized 为执行结果，不是被拦动作的后果。misses.csv 限于原已达标、复核放行却失压的执行动作。
- gradients.py 在三份权重状态上调用 autograd.grad，分开保存四项损失、共享主干范数和方向。grad.csv 的 relative / absolute 分别为旧相对、新绝对压力，eff 为宽松与常态梯度和；angle 为度。index 为原训练 0 起始批号。
- runs.json、gradients.json 为输入及分片清单。summarize.py 输出配对、梯度和原始表，verify.py 独立核对并提取 first.csv 和 verified.json。两者仅需 NumPy，输出采用排他写；再次核查要在只含原分片和清单的独立副本运行。
