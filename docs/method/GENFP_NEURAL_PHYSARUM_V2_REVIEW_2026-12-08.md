# Neural Physarum v2: sparse-response review

2026-12-08. This review checks the feedback against the frozen Phase 1 results, source and traces. It records evidence and a proposed next gate; it does not authorize code changes or training.

## Decision

Accept the feedback's main empirical correction: Phase 1 must be reported by both horizon and density. NP-GNN-GRU is consistently strong at T5, and at T15 it wins on dense views but loses on sparse views. Do not describe the pooled T15 comparison as a tie without showing this interaction.

Revise the proposed root-cause statement. The `-9.21` channel is a finite, clipped out-of-training-support value, not an infinite singularity. The `-18.42` relative-log value is finite too; on the seven seed-1 Rung 2 failure traces it appears late as the state deteriorates. A separate and more direct contract mismatch is that the perturbation observation models admissible complete closures, while the scored task lowers every failed edge to a positive residual-conductance floor. This mismatch includes bridge edges and deserves first-priority diagnosis.

## Phase 1 evidence by horizon and density

Relative change is the paired per-graph objective change for NP-GNN-GRU against the frozen project control. Negative favors NP-GNN-GRU. The compact table is also in the [linear MVP report](../../experiments/protocols/GENFP_NEURAL_PHYSARUM_V2_LINEAR_2026-12-08.md#horizon-x-density-interaction).

| Holdout | Density | T5 vs Fixed / Dyn7 / Exchange V2.1 | T15 vs Fixed / Dyn7 / Exchange V2.1 |
|---|---|---|---|
| Regression | Dense | -26.177% (24/24) / -28.061% (24/24) / -21.476% (24/24) | -2.075% (22/24) / -1.117% (19/24) / -1.087% (18/24) |
| Regression | Sparse | -1.601% (22/24) / -2.139% (22/24) / -1.960% (23/24) | +0.628% (1/24) / +0.732% (0/24) / +0.738% (0/24) |
| Fresh IID | Dense | -27.084% (24/24) / -29.043% (24/24) / -22.132% (24/24) | -3.168% (23/24) / -1.633% (20/24) / -1.797% (21/24) |
| Fresh IID | Sparse | -1.984% (22/24) / -2.148% (22/24) / -1.834% (22/24) | +1.176% (1/24) / +1.234% (0/24) / +1.285% (0/24) |

Every listed T5 interval is below zero. At T15 the six dense intervals are below zero and the six sparse intervals above zero. Every seed's sparse mean is worse than Dyn7 and Exchange V2.1; versus Fixed 1.5, four seeds are worse and one is effectively tied/slightly favorable in each holdout. In particular, the fresh-IID sparse seed-0 difference is +0.014% versus Dyn7 and -0.030% versus Fixed 1.5; this does not alter the five-seed sparse result.

The Phase 1 evaluation ran no FSNet-style, GraphGPS+RRWP or in-house L2O on these holdouts. Thus “beats gradient methods” is too broad: the direct matched evidence is against Fixed 1.5, Dyn7 and Exchange V2.1. N2 supports an objective-gradient-free and Armijo-free **inference** path; training still differentiates the multi-step task loss.

The 23 Rung 3 traces were selected from the worse sparse trajectories for diagnosis, not sampled uniformly. Six of those 23 have a higher T15 than T5 score. In the complete checkpoint evaluations, after averaging seeds per graph, T15 is worse than T5 on 3/24 regression sparse graphs and 4/24 fresh-IID sparse graphs; mean relative scores improve by 0.398% and 0.255%, respectively. Dense scores improve at T15 on all 24 graphs in each set, by 4.995% and 5.119% on average. The trace subset reveals a tail pattern; it does not estimate its prevalence.

## Feature and physical-observation audit

### What is and is not singular

- `ell` is clamped into `[0, 1]`; `log(max(1-ell, 1e-4))` bottoms at `log(1e-4) = -9.21034`. At an exact bridge this channel is finite and, below the clamp, has zero local derivative with respect to its input. Just above the clamp its derivative with respect to `1-ell` reaches `1e4`, so the kink and near-threshold gradient deserve testing. The bridge value itself is an out-of-training-support sentinel, not an infinite value. See [`closure_response` and feature assembly](../../src/physical_observables.py#L155).
- All 23 inspected Rung 3 sparse traces have this `-9.21034` value at step 0, including trajectories that remain stable. Therefore the bridge channel alone is not a sufficient explanation for Rung 2 seed-1 collapse.
- The training generator creates Delaunay triangulations and does not apply edge deletion; the sparse holdout builder first retains a spanning tree and then caps the graph at `floor(1.5 N)` edges. Generic planar triangulations are bridgeless, while the derived sparse support deliberately contains bridges. The exact bridge count for the 192 frozen training inputs should be included in the channel-support audit before reporting a numeric count.
- `_relative_log` adds a relative floor of `1e-8` of the graph mean. For a zero-valued edge with positive graph mean it returns approximately `-18.42068`; if the whole vector is zero it returns zero. It is finite. The upper value for nonnegative entries is bounded by the log of the number of valid entries, but the lower floor and its derivative can create large scale disparities. At seed-1 Rung 2 failure step 0, the minimum fault-density relative logs are between `-1.02` and `-2.01`; by T15 they reach `-17.87` to `-18.42`, alongside lower-bound accumulation and objective explosion. This timing makes the feature a plausible late feedback amplifier, not the demonstrated initial trigger. Also, `fault_density` divides by share `x`, so shrinking `x` alone would increase it; the observed negative log requires the numerator/graph-relative response to fall faster.
- Other edge channels are not uniformly bounded by a graph-independent constant: `log(fault_rms/q_rms)`, `log(peak/q_rms)`, and `xlog` are finite on each feasible instance but can have broad support and steep derivatives near their physical floors. `position`, `ell`, masks and boundary indicators are bounded. In the water node features, `asinh(margin)` and `softplus(-margin)` have unbounded value ranges, although their scalar derivatives are bounded. A full audit must include them before calling the encoder bounded.
- The linear tangent solve and transfer matrix differentiate through a grounded Laplacian inverse. Positive material floors prevent exact zero conductance on valid edges, but sparse weak cuts can still make the solve poorly conditioned. N5/N6 on small fixtures do not establish a condition-number or gradient bound on sparse OOD graphs. Log the smallest grounded-Laplacian eigenvalue/condition estimate, solve residual, and per-channel action/loss gradients on the frozen sparse cases.

### Timing within the seven seed-1 Rung 2 failures

Recomputed from the [archived per-step trajectories](../../results/NEURAL_PHYSARUM_V2_LINEAR_SPARSE_TRACES_2026-12-08.json). At the state that produced the first worsening action, the minimum fault-density log across valid edges was between `-2.83` and `-1.19`. The objective reached twice its initial value two to four steps before that minimum crossed `-15`. This ordering rules out the near-floor values as the initial trigger in these cases. `-15` is a diagnostic threshold used for this timing comparison.

| Sparse split and index | First objective rise at state | Minimum fault-density log before rise | First state with J >= 2 J0 | First state with minimum log <= -15 | Rung 2 / Rung 3 T15 objective |
|---|---:|---:|---:|---:|---:|
| Regression 4 | 2 | -2.18 | 5 | 7 | 1158.34 / 0.383 |
| Regression 10 | 2 | -2.83 | 7 | 11 | 391.42 / 3.247 |
| Regression 11 | 1 | -1.19 | 5 | 8 | 894.51 / 0.525 |
| Regression 9 | 1 | -1.42 | 6 | 9 | 783.91 / 1.458 |
| Fresh IID 9 | 2 | -2.51 | 5 | 8 | 1517.64 / 1.034 |
| Fresh IID 11 | 2 | -1.55 | 5 | 8 | 1173.96 / 0.476 |
| Fresh IID 1 | 2 | -2.54 | 6 | 10 | 399.22 / 1.320 |

Each paired Rung 3 trace has the same seed label, graph input fingerprint, initial objective, and initial minimum redundancy log (`-9.21034`). All seven Rung 3 final objectives improve on their initialization. The pairs show that the clipped bridge value can coexist with stable updates.

### Frozen single-channel interventions

Replayed both seed-1 checkpoints on CPU in float64 on the seven matched graph pairs. Verified the archived source and weight hashes, the 192 training graph fingerprints, and each replay input fingerprint. The maximum relative objective error against the archived traces was `4.09e-7`. All 192 training graphs were bridgeless. Across the frozen training rollouts the minimum redundancy log at step 0 was `-1.2781` and the minimum relative fault-density log was `-1.9618`. [Per-case intervention results](../../results/NEURAL_PHYSARUM_V2_FROZEN_CHANNEL_INTERVENTIONS_2026-12-08.json).

At each rung's state before its first objective increase, kept the material state and incoming hidden state fixed. For edge feature 6 (redundancy log) and feature 9 (relative fault-density log), applied `max(feature, train_min[rung, step, feature])` on valid edges, one feature at a time and then jointly. The minima came from the corresponding frozen checkpoint's rollouts on the 192 training graphs, in batches of 8. Also replayed the full 15-step trajectory with the same per-step intervention. These are diagnostic clamps applied to the frozen checkpoints. The redundancy intervention holds leverage fixed even though leverage and redundancy are physically related.

| Intervention | Rung 2 first increase reduced / reversed | Rung 2 T15 vs unmodified replay | Rung 3 T15 vs unmodified replay |
|---|---:|---|---|
| Redundancy only | 6/7 / 3/7 | 6/7 improve by 30.5% to 61.6%. One worsens by 2.5%. | All 7 improve by 0.40% to 1.57%. |
| Fault density only | 0/7 / 0/7 | All 7 improve by 16.0% to 33.0%. | Largest absolute change is 0.00039%. |
| Both | 6/7 / 3/7 | All 7 improve by 12.8% to 65.8%. Final objectives still range from 135.84 to 949.64. | All 7 improve by 0.40% to 1.57%. |

Redundancy changed the Rung 2 centered action by a maximum of 0.304 to 0.405 across edges on each first-rise state. Fault density left that action exactly unchanged on all seven cases. The perturbations support a direct contribution from the redundancy channel to the first worsening action and a later contribution from the fault-density channel to the collapse. Both changes leave the seven Rung 2 T15 objectives far above their initial range of 0.40 to 3.36. The results apply to the selected seed-1 failure cases and the matched Rung 3 cases.

At the Rung 2 states immediately before the first objective increase, leverage and redundancy were outside their step-matched training ranges on all seven cases. Other channels exceeded those ranges less consistently: position on 3/7, nominal drop, fault RMS ratio and peak ratio on 2/7 each, and `xlog` on 1/7. This support check uses valid edges and a `1e-7` numerical tolerance.

### A task-observation mismatch at bridge edges

The linear scorer uses `D_after = min(D, ratio * D_unif)` with a positive absolute floor, then rank-one downdates or direct solves (`src/physics.py`, `failure_downdate`). `closure_response` forms a complete edge closure and masks topological bridges from its closure-pair observations (`src/physical_observables.py`, `PreparedTopology.admissible_closure`). The perturbation observation omits the scored bridge failure. With fixed injections, reducing the conductance of a true bridge leaves every edge flow unchanged. It increases the bridge's potential drop and dissipation when the bridge carries nonzero flow. `ell=1` flags the bridge. Its own fault-case potential drop or dissipation provides the missing response. The effect of supplying that information on policy behavior remains unmeasured.

For the linear adapter, the same grounded transfer matrix can represent the **finite** scored failure without the bridge singularity. Let `w_e = D_e/L_e`, `C_ef = a_e^T L_g^{-1} a_f`, `D_f+ = min(D_f, ratio * D_unif)`, and `alpha_f = (D_f-D_f+)/D_f`. Then `0 <= alpha_f < 1`, and for `e != f`:

```text
q_e^(f) = q_e + alpha_f * w_e * C_ef * q_f / (1 - alpha_f * ell_f)
ell_f = w_f * C_ff
q_f^(f) = (1 - alpha_f) * q_f / (1 - alpha_f * ell_f)
```

Because `ell_f <= 1`, the denominator is at least `1-alpha_f = D_f+/D_f > 0`, including a topological bridge. In the bridge case, `ell_f=1` and `C_ef=0` for `e != f`. For each commodity the fault-case potential drop is `q_f^(f)/w_f+` and dissipation is `(q_f^(f))^2/w_f+`, with `w_f+ = D_f+/L_f`. An independent four-node fixture used edges `(0,1),(1,2),(2,3),(1,3)`, conductances `(1.0,0.8,1.1,0.6)`, unit injection from node 0 to node 3, and a 90% reduction of bridge `(0,1)`. The flow formula matched a direct solve to maximum absolute error `1.44e-15`. Verify the bridge's potential drop and dissipation against the scored solve when testing the observation. Including zero-rerouting bridge fault columns in the existing flow aggregates would also change their normalization, so the first cost-observation probe should preserve those aggregates. The nonlinear water adapter needs its own tangent or exact-fault observation under the shared encoder interface.

### Candidate bounded encoding

Keep physical observation generation separate from the shared encoder. A parameter-free, dimensionless monotone contrast for nonnegative values is

```text
C(a, b) = (a - b) / (a + b),  if a + b > 0; otherwise 0.
```

It lies in `[-1, 1]` and equals `tanh(0.5 * log(a/b))` for positive inputs, so it preserves ordering of ratios while bounding their encoded value and derivative with respect to log-ratio. Apply it consistently to:

- `Mx` versus `1` for graph-relative material share;
- each nonnegative edge or node quantity versus its valid-graph mean, replacing `_relative_log`;
- fault RMS and peak RMS versus nominal RMS, replacing their log ratios;
- the redundancy margin `d=1-ell` versus `1`, replacing the clipped log. Keep raw `ell` or `d` as the bounded physical channel.

Keep `position` as-is. For the signed, already normalized water service margin `m`, use `m / sqrt(1+m^2)`. For positive violation severity `s=softplus(-m)`, use `s/(1+s)`. All-zero input vectors return zero relative contrast. The encoding preserves the feasible material chart, physical solver, task score, action bound and update map. The tests cover the encoder and full-model gradients on the gate fixtures.

### Execution contract for the bounded encoding

The paired experiment keeps the observation layout, physical fields, BoxSoftmax update, task score, loss, 35 epochs, reference fingerprints and existing train/selection splits. The two models differ from their archived versions only at the encoding boundary. Both adapters share the same contrast `C(a,b)=(a-b)/(a+b)` for ratios with positive denominator. Graph-relative features use `(v-mean)/(v+mean+2*max(1e-4*mean,1e-30))` over valid edges or nodes. Redundancy uses `C(1-ell,1)` directly, including at a bridge. The bounded encoding is recorded in each checkpoint. Historical checkpoints resolve to the legacy encoding.

Before training, run N1-N7 and dedicated bounded-encoder tests on CPU and CUDA. A fake constant encoder must fail the Twin-Rung and scale-contrast tests. The bridge and zero-flow tests must reject singular features, loss of distinction and nonfinite local derivatives. After the gates, train Rung 2 and Rung 3 for five paired seeds. Record T5/T10/T15 by density, tail regressions and comparison to frozen project controls. Use the development splits for diagnosis. Evaluate the candidate on untouched main-table splits after model selection.

Use two mechanism controls after the bounded-encoder comparison. Compare GNN+GRU with a parameter-matched pointwise+GRU that receives the same edge and endpoint observations. Then compare the selected structure with physics observations detached under the same seed, inputs, model size and loss. The bridge fault-cost observation is a separate intervention.

## Why late sparse degradation is not yet a step-size diagnosis

The T15 training loss uses `rho=0.8` weights normalized over all 15 steps: approximately 0.91% on step 1, 2.23% on step 5 and 20.73% on step 15. The loss favors later steps, so “the discount overweights early progress” is not supported by the implementation. The selection score is also T15.

Rung 3's `action_abs_max` near 2.6 is a large logit increment: it multiplies an individual pre-normalized share by about `e^2.6 ~= 13`, and an action difference across two edges changes their odds by `e^(a_i-a_j)`. But the logged maximum is not the effective step: constant action offsets cancel in the bounded-simplex normalization, and the output is not near the hard `|a|=3` limit at 2.6. With `a=3*tanh(z)`, the output derivative at `a=2.6` is still about 0.75; the trace's hard saturation fraction is zero. Report centered action spread, pairwise action differences, actual share movement and per-step objective changes before calling this saturation or over-pruning.

The implementation is an autonomous state-feedback policy: Rung 2 has no recurrent state; Rung 3 has a GRU, but neither receives an explicit step index nor enforces action decay, contraction or monotonic objective descent. `BoxSoftmax` guarantees feasible shares, not descent. Dense-only training plus bridge/fault-observation mismatch is the leading distributional explanation; persistent non-decaying feedback and material reallocation are plausible dynamics mechanisms. The current evidence does not isolate either. Also, because dense T15 objectives improve while relative sparse performance worsens, “T5-to-T15 oscillation” is not the whole result: sparse T15 more precisely plateaus relative to the incumbent, with a small selected tail that actually rises.

The archived selected Rung 3 traces show actual late reallocation. For updates from states 10 through 14, median material displacement `0.5 * sum(abs(x_next - x))` was 7.83% on the six T15 regressions and 3.35% on the other 17 traces. Median cosine between successive material displacement directions was -0.897 and -0.974, respectively. On the six regressions, the edge with largest absolute raw action moved by less than `1e-12` on all 30 late updates. Use actual share movement and reversal frequency to assess the bounded model.

## Revised next gate

1. The frozen replay establishes where the redundancy and fault-density channels affect this failure set. Use the same cases to separate a jointly consistent leverage/redundancy encoding from the fault-cost observation in step 2.
2. Audit whether finite-floor bridge-failure responses are missing or mis-ranked in the linear perturbation channels. For linear, compare the formula above against the scorer's direct failed-network solve on a deterministic bridge/non-bridge fixture; for water, specify the corresponding tangent/exact observation before training.
3. If the range/mismatch findings support an encoder change, implement the shared bounded maps, update positive and negative tests, and rerun N1-N7 on CPU and CUDA. Only then retrain Rung 2 and Rung 3, five paired seeds each. Track dense/sparse T5/T10/T15, paired intervals, tails, centered actions, material movement and solve/RHS costs. No broad 25-run architecture grid.
4. After this gate, run only two planned mechanism comparisons: parameter-matched pointwise+GRU versus GNN+GRU with identical input information, then the selected structure with versus without physics-observation gradients. Freeze margins and the selection rule before looking at the two now-developed holdouts. Use the established main-table splits as the next formal candidate evaluation.
5. Proceed to water Phase 2 after the linear candidate decision: benchmark exact objective anchors at steps 5/10/15, rerun the affected water structural/gradient gates, estimate full-epoch cost, then train five seeds. If bounded encoding leaves sparse T15 loss, first compare a topology-balanced training augmentation against the dense-only training protocol and inspect closed-loop stability; do not add damping or an optimizer acceptance patch without evidence.

## Execution record

The bounded encoder and pointwise GRU control passed N1-N7 and two focused tests on local CPU, local CUDA and lab CPU (9/9 on each). The added tests cover a loaded bridge, zero and near-zero flow, unchanged physical fields, exactly matched learnable parameter count and neighbor-edge isolation in the pointwise control.

The paired five-seed retraining uses the original references and the lab server's CPU because all eight server GPUs had active compute processes at dispatch. The archive used CUDA. Training budgets, graph fingerprints, checkpoint selection and paired scoring are matched. Outputs and logs are in `/mnt/data/Zhangxuheng/bioai_np_bounded_20261208_2eXi7m`. The [follow-up runner](../../experiments/run_np_bounded_followups.sh) makes pointwise training depend on all five bounded seed protocols, then selects the detach parent by the two structures' mean T15 objective on the original 32 selection graphs.

All five bounded Rung 2 seeds finished. The seven original failures on seed 1 now have T15 objectives between 0.368 and 3.218. Across all five seeds, the maximum sparse T15 score moved from 1158.35 to 3.276 on Regression and from 1517.64 to 1.313 on Fresh IID. Against Dyn7 at T15, bounded Rung 2 is 0.88% and 1.24% better on dense views, and 2.06% and 4.17% worse on sparse views, respectively. All four paired intervals exclude zero.

All five bounded Rung 3 seeds also finished. The table shows paired relative objective changes versus Dyn7. The Fresh IID sparse T15 interval is `[+0.16%, +2.85%]`. The overall intervals cross zero on both splits. [Full T5/T10/T15 comparison](../../results/NEURAL_PHYSARUM_V2_BOUNDED_LINEAR_2026-12-08.md).

| Split | Density | Bounded Rung 3 T5 | Bounded Rung 3 T15 |
|---|---|---:|---:|
| Regression | Dense | -27.78% | -1.37% |
| Regression | Sparse | -2.57% | +1.01% |
| Fresh IID | Dense | -28.69% | -1.62% |
| Fresh IID | Sparse | -2.74% | +1.32% |

Across all five seeds on each sparse split, the number of seed-graph views where T15 is worse than T5 by more than 0.1% rises from 14/120 to 48/120 on Regression and from 18/120 to 49/120 on Fresh IID. Median displacement per late step rises from 1.38% to 3.75% of total material and from 2.71% to 4.58%, respectively. Median cosine between consecutive displacements in the bounded model is -0.956 and -0.972. Median active-set changes per late step are zero in all four cases. [Fingerprint-verified late trajectories](../../results/NEURAL_PHYSARUM_V2_SPARSE_MOTION_2026-12-08.json).

The late-gain probe kept both checkpoints and the first five updates fixed, then multiplied actions by 0.5 for updates 6 through 15. On sparse views, T15 improved by 1.12% on Regression (paired 95% CI [-2.45%, -0.13%]) and by 1.42% on Fresh IID ([-2.86%, -0.32%]). Late material movement fell from 3.75% to 0.27% and from 4.58% to 0.29%, respectively. Dense T15 worsened by 0.36% and 0.19%. The paired changes isolate action gain with fixed weights and provide a target for learning state-dependent responses. The probe was evaluated on the development splits. [Raw probe results](../../results/NEURAL_PHYSARUM_V2_LATE_GAIN_2026-12-08.json).

The parameter-matched pointwise GRU comparison also finished for all five seeds. The pointwise model was 1.21% and 1.50% worse than the GNN on sparse T5 (paired intervals [0.28%, 2.23%] and [0.43%, 2.69%]). Sparse T15 differences were -0.29% and -0.15%, with both intervals crossing zero. The GNN had the lower mean T15 objective on the original 32 frozen selection graphs, 0.053668 versus 0.053780, and was used for the detach experiment. Pointwise seed 4 reached validation objectives above 900 after the second epoch and selected its epoch-1 checkpoint.
