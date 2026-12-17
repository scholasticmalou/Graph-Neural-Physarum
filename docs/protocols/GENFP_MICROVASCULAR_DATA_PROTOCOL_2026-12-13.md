# 微血管灌注候选域的数据协议与物理预检

**日期**：2026-12-13  
**协议版本**：`genfp_microvascular_protocol_v1`  
已核验数据、解算器和合成切分。M0 至 M4 是数值检查，M5 和 M6 给出工程参照的实测结果。以下补注按现有代码和清单核对，原数据指纹、事件表和读数保留。扩展域神经策略尚未训练。
**对应代码与产物**：
- 数据获取与校验脚本：[fetch_secomb_data.py](../../experiments/extensions/microvascular/fetch_secomb_data.py)
- 物理适配器与生理基线：[microvascular_physics.py](../../experiments/extensions/microvascular/microvascular_physics.py)
- 冻结切分与六门控验收脚本：[prepare_microvascular_splits.py](../../experiments/extensions/microvascular/prepare_microvascular_splits.py)
- 冻结数据指纹与基准清单：[GENFP_MICROVASCULAR_PROTOCOL_MANIFEST_2026-12-13.json](../../results/GENFP_MICROVASCULAR_PROTOCOL_MANIFEST_2026-12-13.json)
- 理论与独立性论证：[GENFP_MICROVASCULAR_DOMAIN_SPEC_2026-12-13.md](../theory/GENFP_MICROVASCULAR_DOMAIN_SPEC_2026-12-13.md)

---

## 1. 统一设计变量、物理方程与 GenFP 接口对齐

材料层复用 `MaterialCoordinates` 与 `box_softmax`。M3/M4 在合成图上核验。原解剖图的设计起点另见 §2.1。

| GenFP 抽象槽位 | 微血管域物理量与单位 | 数学形式与代码字段 |
|---|---|---|
| 原生设计变量 | 血管内径 $D_e \in [D_{\min}, D_{\max}]$（$\mu\text{m}$） | 合成：$[3.5, 60.0]\,\mu\text{m}$；真实网：$[3.5, \max(65, 1.2 D_{\max})]\,\mu\text{m}$ |
| 守恒材料坐标 | 管腔体积份额 $x_e = \frac{\pi}{4} L_e D_e^2 / B$ | `MaterialCoordinates(exponent=2.0, coefficient=pi/4)`，$\sum_{e\in E} x_e = 1$ |
| 非线性物理流阻 | **Pries et al. (1994) + Pries & Secomb (2005) 体内 Fåhræus–Lindqvist 表观黏度** $\mu_{\text{vivo}}(D_e, H_D)$ | 逐行对齐 `secomb/NetFlowV2/viscor.cpp` 与 `RheolParams.dat`（$v_{\text{plas}}=1.0466\text{ cP}, \text{MCV}=55, W_{\text{opt}}=1.1$） |
| 物理平衡求解（Tier-1） | 固定血细胞比容 $H_D$、管径相关电导 $G_e(D_e) = \frac{\pi D_e^4}{128\mu_{\text{vivo}}(D_e) L_e}\cdot c_{\text{unit}}$ | 批量 `float64` 线性系统 $L_G(D) P = q_{\text{bc}}$ |
| 主目标函数 | 耗散功率 $P$（nW）加灌注违约罚项 | $J=P+500\sum_{e\in E_{\rm cap}}[\tau\log(1+\exp(r_e/\tau))]^2$，$r_e=(Q_e^{\min}-\lvert Q_e\rvert)/\max(Q_e^{\min},0.1)$，$\tau=0.05$ |
| 服务验收 | 每条目标边的绝对流量达到下限，容差 `1e-6 nl/min` | 合成图取初态解绝对流量的 65%。真实图取文件记录绝对流量的 50%。 |
| 合成受损事件 | 非桥、非目标边，受损后最大缺口大于 `1e-3 nl/min` | 有效管径 $D_e^{\rm eff}=\max(0.05D_e,1.5)$ 微米，黏度函数另有 2 微米计算下限。 |

### 1.1 非牛顿不可约简性实测验证（Gate M2）
下表由 `effective_conductance_elasticity` 在 $H_D=0.40$ 下精确求导实测，证明局部电导对材料体积的弹性 $\kappa_{\text{eff}}(D) = \frac{\partial\log G}{\partial\log x} = 2 - \frac{1}{2}\frac{\partial\log\mu}{\partial\log D}$ 强烈偏离牛顿幂律（线性 $\gamma=0.5$ 恒等于 $2.000$）：

| 管径 $D\,[\mu\text{m}]$ | 4.0 | 5.0 | 6.0 | 8.0 | 12.0 | 20.0 | 40.0 | 80.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 体内表观黏度 $\mu_{\text{vivo}}\,[\text{cP}]$ | 12.813 | 9.597 | 7.758 | 5.523 | 3.843 | 2.660 | 2.158 | 2.348 |
| 体内有效弹性 $\kappa_{\text{eff,vivo}}$ | **2.708** | **2.599** | **2.584** | **2.529** | 2.407 | 2.295 | 2.007 | 1.911 |
| 体外有效弹性 $\kappa_{\text{eff,vitro}}$ | **3.257** | **2.603** | 2.165 | 1.951 | 1.893 | 1.879 | 1.874 | 1.885 |

---

## 2. 冻结数据集规范与真实解剖留出网

### 2.1 真实解剖只读留出网（Secomb Rat Mesentery）
- **来源**：`https://github.com/secomb/NetFlowV2`（Pries, Secomb, Gaehtgens & Gross, *Circ. Res.*, 1990），通过 `fetch_secomb_data.py` 自动下载至 gitignore 的 `archive/raw_data/microvascular/`（不向 Git 仓库再分发原始数据，完整保留学术归属与许可声明）。
- **SHA-256 指纹**：
  - `network.dat`（92,219 B）：`06adeaaee292204d4463d7eca4661b3e435925ecd848ee824440b0de31604459`
  - `RheolParams.dat`（520 B）：`0bd1087046a957e86fe35ee787112e0863b05681858973ebcc3e68e8391fe9ab`
  - `viscor.cpp`（971 B）：`022d5bce1042de4d0536212ed9c7979ef74d2b1cf74e36e81e786366621795b6`
- **解析后解剖规模与物理验证（Gate M0）**：
  - **972 节点、1,130 子段（546 逻辑血管段）**，1 个静脉压 Dirichlet 边界 + 35 个动脉/静脉流量边界，**553 条目标毛细血管**；
  - 管径范围 `[3.15, 59.19] µm`（中位数 `9.27 µm`），总管腔体积预算 $B = 4.0715\times 10^7\,\mu\text{m}^3$；
  - 实测质量守恒最大残差 **$6.57\times 10^{-11}\,\text{nl/min}$**，解剖基线全部 553 条毛细血管灌注达标。
- **起点核对。** 原文件的 `SegName` 710、711、712 均为 3.15 微米，低于代码的 3.5 微米设计下界。M0 直接读原管径解算，证明该状态下流量守恒。若用于设计对照，须先统一可行初态和总预算，记录与原解剖态的差异，重新核验初态服务。原数据保持只读，不用于训练或选模。

### 2.2 合成冻结切分（全部通过 Gate M1 质量守恒 `< 3e-13` 与初态 100% 达标）

| 切分名 | 图数 | 节点数范围 | 随机种子 | 边界压力工况 | 均边数 / 均毛细血管数 | 张量 SHA-256 前 12 位 | 角色 |
|---|---:|---|---:|---|---:|---|---|
| `train_64` | 64 | $[18, 26]$ | 9101 | 双动脉异压 + 双静脉异压（抗分流主工况） | 35.4 / 15.3 | `74401c9caa43` | 唯一训练集 |
| `val_20` | 20 | $[18, 26]$ | 9202 | 双动脉异压 + 双静脉异压 | 34.5 / 14.4 | `3de4f33cd3d2` | 唯一验证选模集 |
| `id_24` | 24 | $[18, 26]$ | 9303 | 双动脉异压 + 双静脉异压 | 36.6 / 15.5 | `8d0551891470` | 同分布留出测试 |
| `ood_42` | 16 | $[38, 46]$ | 9404 | 双动脉异压 + 双静脉异压 | 69.8 / 33.4 | `0e6c566ecf4b` | 2× 跨规模零样本测试 |
| `equal_pressure_24` | 24 | $[18, 26]$ | 9505 | 等动脉压 + 等静脉压对照 | 36.1 / 15.6 | `00ef8c0812fb` | 等/异压边界对照（对标水网等水头） |

- **微血栓闭塞在线事件库（Gate M6）**：已冻结 `id_24` 上 **47 起**、`ood_42` 上 **32 起**非桥上游供血血管血栓事件（均验证闭塞后立即引发可观测远端毛细血管缺血）。
- **冻结二进制包**（可由 `prepare_microvascular_splits.py` 13 秒位级复现）：`archive/microvascular_protocol/MICROVASCULAR_SPLITS_V1.pt`（SHA-256 `29c74d399eb2a97355c4d9be2ee091659b0bde9e1ec3ef75551e4ecaa21de86d`）。

---

## 3. 数值检查与工程适配基准

| 门控编号 | 验收项目 | 实测读数 | 状态 |
|---|---|---|---|
| **M0** | 真实大鼠肠系膜 1,130 子段求解守恒残差 | $6.57\times 10^{-11}\,\text{nl/min}$ | **PASS** |
| **M1** | 全部 5 组合成切分守恒残差与初态可行性 | $\le 2.67\times 10^{-13}$，100% 初态可行 | **PASS** |
| **M2** | 非牛顿黏度有效弹性偏离牛顿极限（2.000） | $\kappa_{\text{eff,vivo}}(4\,\mu\text{m}) = 2.708$ | **PASS** |
| **M3 / M4** | `MaterialCoordinates + BoxSoftmax` 兼容与端到端自动微分有限差分核验 | 最大相对梯度误差 **$7.98\times 10^{-10}$** | **PASS** |
| **M5** | `id_24` 组合机制对照，初态平均功率 `4.269 nW` | 见下表 | 已记录 |
| **M6** | `id_24` 事件表前 12 项的 15 步恢复 | 仅剪切 0/12，剪切加代谢与传导 0/12，`Unit(MD)` 6/12 | 已记录 |

### 3.1 `id_24` 的 15 步对照

| 方法（固定管腔总体积 $B$） | 全图达标数 | 均最大灌注缺口（`nl/min`） | 均耗散功率（`nW`） | 解读 |
|---|---:|---:|---:|---|
| 均匀管径起点 | 24 / 24 | 0.0000 | 4.269 | 全部已达标 |
| 仅剪切 | 0 / 24 | 5.2142 | 118.183 | 每张图至少一个目标管段不达标 |
| 剪切加代谢与逆流传导 | 14 / 24 | 3.2052 | 2.689 | 终态有 10 张图未达标 |
| 解析镜像下降 `Unit(MD)` | 12 / 24 | 0.4513 | 2.921 | 平均最大缺口最低 |

M5 从全部已达标的初态出发，统计终态全图服务。按[运行入口](../../experiments/extensions/microvascular/prepare_microvascular_splits.py#L138)，`k_metabolic` 由 0 变为 2，`k_conducted` 同时由 0 变为 3。因而 14/24 归于组合设置。对应清单中的 `pries_secomb_full` 是工程臂字段名。若要估计传导的独立作用，需固定代谢项再开关传导。M6 则从已受损状态检验恢复，原表只取 `thromb_id[:12]`。

---

## 4. 候选域的待验证接口

若选用本域，先说明如何将目标管段的灌注缺口编码为局部源，以及合成压力边界与真实混合边界各自允许哪些物理响应。再对齐训练、验证、受损管可搬份额与在线搬量预算。最后冻结权重，在独立合成及真实拓扑上分别报告成本、目标管段达标比例与全图服务。原数据、切分及解析预检保持不变。
