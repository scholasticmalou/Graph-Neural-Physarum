# P1e | 固定 0.25 压力权重

[协议](../protocols/GENFP_PRESSURE_SCALE_2026-12-14.md) · [执行报告](../../results/GENFP_PRESSURE_SCALE_2026-12-14.md) · [P1d 原评测](../sec_y_loop/README.md)

- train_scale.py 复用实验室 P0 封存源码，唯一训练差异是将双任务前向返回的第一项乘 0.25。history 中 pressure 为加权值，grads 分片保存未加权范数。分项梯度继承 P1d 入口，内部标签 p0 在这里指传入的最终权重目录，导出表用 scale 标识，校验 state 哈希。
- frozen.py 读取同一 P0 合成面板，调用 P1d 的 simulate 和梯度入口；无预演拦截的 0 与 B 各跑完整 15 步。score.py 先按分片重验实际动作，再按 P1d 的底图键合并历史 CSV。分组 groups/task/slices 的 all、seed、head、tag、size 分别表示全集、训练种子、水头、独立批次与图规模。paired 中单臂键是新权重减 P0，双臂键是右减左。终态功率只比双方都达标的交集。
- check_reference.py 以旧 P1d 分片回归测试合成判据，verify.py 从新分片的用户余量和投影后材料独立复核结果。

## 实验室

本次目录 /mnt/data01/Zhangxuheng/bioai_scale_20261214_3wPES8。复现请另建空目录，将本目录的训练、评测脚本以及原名协议放到同一层，保留 P0、P1d 及其启动器的历史路径。使用一张可用卡核对数值，正式训练按既有协议使用 CPU FP64。先运行下列第一条，再运行第二条。训练中排队时，第二条等训练锁释放且 sealed.json 存在才开始；同一路径中按训练轮末和评测分片恢复，不更改源文件。汇总输出为排他写，重复计算另用空目录。

~~~bash
GPU=3 bash run.sh
bash evaluate.sh
~~~

## 本地

工作树根目录，Python 3.10+、NumPy，保留原始归档。以下命令不重训，也不加载真实图。

~~~powershell
python -B experiments/pressure_scale/check_reference.py
python -B experiments/pressure_scale/verify.py
python -B experiments/pressure_scale/score.py archive/pressure_scale_20261214 archive/sec_y_loop_20261214 experiments/sec_y_loop archive/pressure_scale_20261214/recheck
~~~
