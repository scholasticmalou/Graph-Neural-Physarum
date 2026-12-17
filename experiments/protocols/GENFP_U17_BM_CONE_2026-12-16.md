# U17-B｜原生格网与锥规划的等价交集

扩展 [U17 §3](GENFP_U17_FAIR_2026-12-16.md) 的独立精度检查。先定换元，再读任何格网成绩。不变更原算法与 GenFP 的运行条件。

令 $A$ 为边×点关联，$q$ 为有符号流，$k$ 为导通。对 $\gamma=1,2$ 可不经训练把 [Bohn–Magnasco](https://arxiv.org/pdf/cond-mat/0607819) 给定注入的题写成下式：

$$
 \min\sum_e t_e,\quad A^\top q=b,\quad
 \|(2q_e,t_e-k_e)\|_2\le t_e+k_e,\quad
 \begin{cases}\sum k_e=B,&\gamma=1,\\ \|k\|_2\le\sqrt B,&\gamma=2.\end{cases}
$$

各锥蕴含 $k_e,t_e\ge0$、$q_e^2\le t_e k_e$，因此 $k_e=0$ 时该边必无流，最优时可取 $t_e=0$。固定 $k$ 后，最小能量流的等式乘子给出势差定律。正需求下若总预算没用完，等比放大导通、保持流不变可严格降低成本，故第二种预算在最优时取等。反向从任意原题可行平衡取各边实际耗散即得锥可行点。这两种形式有相同最优值；$\gamma=0.5$ 的预算不作该凸化。若要求标准满秩等式，删掉源那一行守恒，源注入由其余行确定。

这给出了同一优化问题与 [FSNet 原生 SOCP](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3874e2be479a9d4e94d4514046c1f934-Abstract-Conference.html) 问题族的交集。它不等于原文的随机矩阵分布或相同预测器。先用 Clarabel 0.10.0 按原题独立求解六个尺寸和指数配置。核算守恒、预算、锥超限、原对偶间隙，并用 $\gamma=1$ 的最短路精确最优值交叉校验。锥解不是 16 次平衡的基线或神经监督。
