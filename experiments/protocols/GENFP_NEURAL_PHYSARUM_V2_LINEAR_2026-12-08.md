# Neural Physarum v2: linear MVP

**Date:** 2026-12-08
**Branch:** `phase2/sndlib-transfer`, worktree `.worktrees/phase2`
**Scope:** Phase 0 N1-N7 structural gates, followed by Phase 1 four-rung synthetic-linear MVP. Water Phase 2 has not started.

## Gate status

N1-N7 passed on lab CPU and CUDA. The final runs reported CPU 7/7 and CUDA 7/7. The gates cover bounded-simplex feasibility and fixed-branch gradients, objective-free rollout, Twin-Rung separation, node/edge relabeling and padding invariance on linear and hydraulic batches, linear and water objective-gradient finite differences, water tangent fixed-head assembly and near-bridge taper finite differences, and the material-versus-physics detach boundary.

An independent reference audit replayed all 192 Suite A training graphs. Every per-graph GenFP Unit T15 objective matched the frozen denominator; each reference completed 15 accepted updates.

## Protocol

- Task: Suite A full-cover, \`gamma=0.5\`, \`lambda_fail=0.5\`, uniform failure weighting, absolute residual-conductance floor ratio 0.001.
- Data: existing 192/32 train/selection split; two frozen 48-view holdout sets, \`regression_48\` and \`fresh_iid_48\`. Each contains 24 base graphs with paired dense/sparse views.
- Neural policies: seeds 0-4; AdamW, 35 epochs, batch 8, learning rate 0.0025, weight decay 0.0001, gradient norm clip 1.0; 15-step discounted log-relative objective.
- Select each seed/rung by mean T15 task score on the frozen 32-graph selection split, including epoch zero.
- Rung 0 validation selection: Physarum-MN \`alpha=1.5, mu=1.0\`; Physarum-Perturb-MN \`alpha=1.5, mu=2.0\`. These are mean-normalized, budget-projected mechanistic controls; they are not canonical Tero-rule reproductions.
- Each T5/T10/T15 neural evaluation is a separate rollout and includes terminal task scoring. Historical T10 entries are blank because the frozen comparison archive contains no T10 measurements.
- Latency includes scoring and was recorded under shared-GPU load. Treat it as observed wall time, not an exclusive-hardware benchmark.

## T15 results

The training and selection graphs have 18-24 nodes. Each diagnostic holdout has 12 base graphs of 18-24 nodes and 12 of 48-52 nodes, with both density views evaluated for each base graph. The historical main-table ID N20, OOD N50 and OOD N100 use separate graph splits. Phase 1 covers one material/failure setting and two graph-size strata.

Lower objective is better. Paired intervals resample base graphs within size strata and seeds, preserving the dense/sparse pairing.

| Holdout | Method | Mean objective | Median | P90 | Maximum | Median latency |
|---|---|---:|---:|---:|---:|---:|
| Regression | NP-State | 0.348934 | 0.097917 | 0.866523 | 4.020876 | 131.8 ms |
| Regression | NP-Perturb | 53.150226 | 0.073183 | 3.231477 | 1158.345038 | 325.5 ms |
| Regression | NP-GNN-GRU | 0.300719 | 0.073354 | 0.857239 | 3.246548 | 387.3 ms |
| Regression | Physarum-Perturb-MN | 0.301946 | 0.079063 | 0.730300 | 3.208996 | 252.9 ms |
| Regression | Exchange V2.1 | 0.299540 | 0.074263 | 0.859219 | 3.208523 | archived |
| Fresh IID | NP-State | 0.286485 | 0.104414 | 0.725697 | 1.740325 | 131.6 ms |
| Fresh IID | NP-Perturb | 58.766278 | 0.116392 | 24.383275 | 1517.639569 | 322.3 ms |
| Fresh IID | NP-GNN-GRU | 0.233364 | 0.089526 | 0.567946 | 1.319734 | 383.4 ms |
| Fresh IID | Physarum-Perturb-MN | 0.234125 | 0.092215 | 0.532311 | 1.314289 | 257.7 ms |
| Fresh IID | Exchange V2.1 | 0.231725 | 0.089482 | 0.568056 | 1.312844 | archived |

The training graphs are generated as dense Delaunay candidates. Each 48-view holdout contains 24 base graphs at two size strata, with a dense view and a connected sparse view retaining `floor(1.5 N)` edges. The sparse views are therefore a deliberate topology shift, not just a different edge count.

## Horizon x density interaction

Paired mean relative objective change for NP-GNN-GRU against the frozen in-project controls; negative favors NP-GNN-GRU. Each cell gives mean change and graph wins out of 24. The paired 95% intervals are stored in the summary JSON.

| Holdout | Density | T5 vs Fixed / Dyn7 / Exchange V2.1 | T15 vs Fixed / Dyn7 / Exchange V2.1 |
|---|---|---|---|
| Regression | Dense | -26.177% (24) / -28.061% (24) / -21.476% (24) | -2.075% (22) / -1.117% (19) / -1.087% (18) |
| Regression | Sparse | -1.601% (22) / -2.139% (22) / -1.960% (23) | +0.628% (1) / +0.732% (0) / +0.738% (0) |
| Fresh IID | Dense | -27.084% (24) / -29.043% (24) / -22.132% (24) | -3.168% (23) / -1.633% (20) / -1.797% (21) |
| Fresh IID | Sparse | -1.984% (22) / -2.148% (22) / -1.834% (22) | +1.176% (1) / +1.234% (0) / +1.285% (0) |

All listed T5 paired intervals are below zero. At T15, all six dense intervals are below zero and all six sparse intervals are above zero. The pooled interval crossing zero is thus a cancellation of two distinct density-stratum outcomes. On the two holdouts, NP-GNN-GRU has a robust early-step advantage; at T15 it improves on the controls on dense views and underperforms them on sparse views. These comparisons are against frozen project controls, not external published baselines or the in-house L2O model.

Additional GenFP Unit, Fixed 1.5 and Dyn7 results are in the compact Markdown/JSON summary and raw comparison archive.

## Paired comparisons

| Comparison, NP-GNN-GRU relative to | Regression: mean change [95% CI] | Fresh IID: mean change [95% CI] |
|---|---:|---:|
| Physarum-Perturb-MN | -3.909% [-4.612, -3.225] | -4.079% [-4.951, -3.230] |
| GenFP Unit | -1.583% [-2.125, -1.027] | -1.655% [-2.400, -0.931] |
| GenFP Fixed 1.5 | -0.724% [-1.221, -0.216] | -0.996% [-1.786, -0.231] |
| Dyn7 | -0.193% [-0.664, +0.280] | -0.200% [-0.800, +0.433] |
| Exchange V2.1 | -0.175% [-0.641, +0.279] | -0.256% [-0.810, +0.328] |

## Failure trace and interpretation

NP-Perturb's mean is dominated by seven seed-1 sparse holdout views: four regression and three fresh IID graphs rise to T15 objectives between 391 and 1518. On those same graphs, the paired NP-GNN-GRU rollouts finish between 0.38 and 3.25. The trace shows increasing nominal dissipation, fault loss, 7-10 lower-bound material hits and actions approaching the configured limit. The complete stepwise records and exact graph/checkpoint fingerprints are in the sparse-trace JSON.

This isolates a stability difference between Rung 2 and the combined Rung 3 package. Rung 3 adds two-hop edge-node communication, service/demand node channels and GRU memory together, so this comparison does not attribute the recovery to a single one of those additions.

NP-GNN-GRU improves significantly on GenFP Unit, Fixed 1.5, and the mean-normalized Physarum perturbation control on both holdout sets. Its paired interval against Dyn7 and Exchange V2.1 crosses zero on both sets. Phase 1 establishes competitive synthetic-linear performance and a concrete Rung 2 instability that the full GNN-GRU package avoids; it does not show a significant win over the strongest frozen learned baselines.

## Cost accounting

At T15 the primary path makes 15 adaptation-state solves and one terminal score solve. Across the regression holdout views, mean matrix right-hand-side columns per graph are 499 for NP-State and 1,031 for NP-Perturb / NP-GNN-GRU. Perturbation policies append N tangent-transfer columns at each adaptation step; terminal scoring also appends N resistance columns. Exact task adjoint solves are zero. Median observed latency is in the table above; shared GPU occupancy varied during collection.

## Proposed next steps (discussion draft, 2026-12-08)

The immediate question is how a learned adaptation law converts perturbation observations into stable material redistribution. Rung 2 has a severe sparse-graph tail, while Rung 3 recovers those cases. The density-stratified results above show that Rung 3's T5 gain spans both densities, but its T15 relative gain is confined to dense views. A separate review of the feature ranges and finite-fault observation contract is recorded in [the sparse-response review](../../docs/method/GENFP_NEURAL_PHYSARUM_V2_REVIEW_2026-12-08.md).

1. **Close the observation diagnosis.** On the seven seed-1 Rung 2 failures and matched Rung 3/successful controls, trace the first action and state divergence. Check every edge and node channel against the training-rollout support. Add a specific audit of whether the linear perturbation observation represents the same positive residual-conductance fault used by the task scorer, including topological bridges. Use frozen feature interventions only as sensitivity diagnostics; they cannot establish that retraining with a changed encoding will work.
2. **One bounded-observation change.** If the channel audit confirms support/conditioning problems, implement a shared monotone bounded encoding for the dimensionless physical observations, retaining domain-specific physics generation and the existing exact task scorer. Rerun N1-N7 on CPU and CUDA, including the water gradient tests. Retrain only Rung 2 and Rung 3 with five paired seeds each. Evaluate T5/T10/T15, dense and sparse strata separately, tail metrics and solve/RHS counts. Both inspected holdouts are development evidence; use the established Suite A splits or a newly frozen untouched split for the formal test.
3. **Two mechanism tests after the encoding gate.** Compare parameter-matched pointwise+GRU and GNN+GRU with identical information at their inputs; the pointwise control must receive the same local endpoint demand information so the contrast isolates multi-hop learned message passing. Then compare the selected structure with and without `--detach-physics-obs`. In the linear domain pressure-service channels are zero, but node demand is active. Keep five paired seeds and the same task/loss/horizon; do not turn either ablation into a broad feature toggle grid.
4. **Main-table evaluation.** Freeze the candidate and evaluate Suite A ID N20 / OOD N50 / OOD N100, the other material/failure configurations, and real-linear transfer. Reuse GraphGPS+RRWP, FSNet-style and in-house L2O only where graph fingerprints, weights and scores match. Report density and horizon strata wherever both views are part of the protocol.
5. **Water Phase 2 gate.** After the linear candidate decision, benchmark exact hydraulic objective supervision at steps 5/10/15, rerun the water structural/gradient gates for the changed observation encoder, and record a full-epoch cost estimate. Proceed to the five-seed water training only with those checks passed. Preserve terminal and best-service scores, pressure feasibility, and physical-observation costs.

Existing external learning comparisons and the in-house L2O control are recorded in [the historical three-group main table](../../results/GENFP_MAIN_RESULTS_TABLE.md) and [the L2O mechanism table](../../results/GENFP_L2O_MECHANISM_CONTROL_2026-12-07.md). Neither FSNet-style, GraphGPS+RRWP nor in-house L2O ran on the two Phase 1 diagnostic holdouts. Historical tables report reference-normalized percentages on different instances; do not rank those percentages against Phase 1's raw objectives. The historical water main table also has an open slot for a task-matched independent learning comparator.

## Artifacts

- Compact table and paired statistics: [summary Markdown](../../results/NEURAL_PHYSARUM_V2_LINEAR_SUMMARY_2026-12-08.md) and [summary JSON](../../results/NEURAL_PHYSARUM_V2_LINEAR_SUMMARY_2026-12-08.json)
- Per-step paired sparse traces: [trace JSON](../../results/NEURAL_PHYSARUM_V2_LINEAR_SPARSE_TRACES_2026-12-08.json)
- Frozen denominators and independent replay audit: [audit JSON](../../results/NEURAL_PHYSARUM_V2_LINEAR_UNIT_REFERENCE_AUDIT_2026-12-08.json)
- Full checkpoints, histories and logs: [artifact archive](../../results/NEURAL_PHYSARUM_V2_LINEAR_ARTIFACTS_2026-12-08.tar.gz)
- Phase 0 technical decisions and implementation boundaries: [execution note](../../docs/method/GENFP_NEURAL_PHYSARUM_EXECUTION_2026-12-08.md)

