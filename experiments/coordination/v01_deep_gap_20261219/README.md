# V0.1 深缺口冻结诊断（2026-12-19）

[完整报告](../../../results/GENFP_V01_DEEP_GAP_DIAGNOSIS_2026-12-19.md)。独立于现有 P0 工作；研究基线为 `c88151cde5aa1e44c35fdaa1c82d86379169b48f`，不随 main 前移。成组协作不足仍是假说，未完成原生事件级归因。

## 运行

两个 Python 文件保持原交付字节不变。构造例依赖 NumPy：

```bash
python -B genfp_deep_gap_diagnostic.py selftest
python -B genfp_deep_gap_diagnostic.py demo --out toy_results.json
```

原生探针需要独立干净的 detached checkout（HEAD 为上述完整 SHA）、PyTorch、原公开合成开发任务包、冻结 candidate.json 和两种子微血管权重。将本目录的脚本复制到该 checkout 外的同一目录，不改动基线源码。用既有可信归档身份填充模板，禁止真实留出；也可用 `python genfp_frozen_probe.py --example-manifest` 生成模板。

```bash
python -B genfp_frozen_probe.py --manifest manifest.json --out frozen_records.json
python -B genfp_deep_gap_diagnostic.py analyze --records frozen_records.json --out frozen_analysis.json
```

可选 `--linear-audit` 增加离线实际位移响应列，不提供给策略。原基线须对齐 223 事件及 187/182 恢复。若有原始 84 个深缺口事件的已归档 ID，可填 `deep_event_ids` 和 `expected_deep_event_count: 84`，不可事后选择。没有名单时不得宣称复现该分层。

## 验证边界

2026-12-19 同步时再次实际运行 selftest：9/9 通过。此前 NumPy 构造例、语法与 CLI 检查通过。原生回放、干预闭环未验证；无训练、无真实留出读取。相邻边对只是组代理；完整路径/切割集与闭环等搬量仍属方案。额外候选核验不得用于策略选择。

本次 Git 同步包含完整报告、两份原脚本、配置模板与本运行说明。原 Library ZIP 的独立数学附录、C5–C9 审阅附件、原始 JSON 验证与校验清单仍保留在原交付包中，不将它们冒称为已提交文件。
