# Graph-Neural-Physarum (GenFP)

**Structured Constrained Learning-to-Optimize (L2O) under Finite Feedback: From Bio-Inspired Transport Networks to General Coupled Resource Coordination**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Overview

**GenFP (Generalized Neural Physarum)** originates from a bio-inspired question: *how can a distributed system coordinate its structure and behavior under finite resources using local functional feedback?* Over the course of theoretical and empirical development, this work has matured into a general machine learning framework for **coupled resource coordination under finite system feedback**:

> **Core Problem.** Given a finite interaction budget $B$ with a coupled system (e.g., wireless interference networks, implicit physical transport networks), what decision information must a parameter-shared neural policy preserve—and how should it coordinate simultaneous and cross-step resource adjustments—to deliver solutions that satisfy **strict per-object functional constraints** while maintaining high **overall efficiency**?

Rather than claiming inner convex-solver speedup or unbounded global optimality, GenFP focuses on the **finite-budget [hard feasibility × efficiency] frontier** measured via fixed-denominator attainment curves $A_B^\pi(q)$ alongside native task metrics and explicit information/computation ledgers.

---

## Current Research Progress (2026-12-19)

**V0.1 P0 Diagnostic & Controls (2026-12-19)** ([Report](results/GENFP_V01_P0_2026-12-19.md) · [Protocol](experiments/protocols/GENFP_V01_P0_2026-12-19.md)):
- **Resource-wise vs. graph-shared readout:** Per-resource conditioning beats fully shared coefficients on packing LP (91/100 and 97/100 wins) and reduces jointly feasible microvascular power (D −2.66%/−3.32%, N −5.88%/−9.05%, M −4.07%/−7.01%, occlusion −5.98%/−2.85%), while fully shared coefficients remain competitive on covering LP.
- **Same-permission wireless retraining:** Compared with base-readout retraining, adding the explicit utility/service direction coefficients trades short-budget recovery for long-budget high-rate delivery (7 evals: 202 vs 212 reaching rate ≥3; 16 evals: **328 vs 307**, +22/−1 paired).
- **Deep-deficit occlusion (>80%):** Of 29 jointly failed cases, 15 defeat all six reference baselines; on the 9 cases solved by `shared v1` (both seeds) but missed by MD, V0.1 already boosts the primary target edge on step 1 (8/9, 8/9) but moves less net mass (5.87%/6.78% vs 13.92%/12.77%) and drifts off the top initial-service edges.

**GenFP V0.1** uses one [5,115-parameter neural policy](src/genfp/aligned.py) with task-specific weights and [native response and feasibility operators](src/genfp/resource_frames.py). The policy learns how strongly each resource should respond to the current utility gradient and service needs, while retaining the earlier proposal feedback and cross-step requests. Wireless reuses the previous policy with both new coefficients set to zero.

[Architecture and equations](docs/method/GENFP_RESOURCE_COORDINATION_2026-12-16.md#unified-first) · [Experiments C9 and U1–U5](results/GENFP_UNIFIED_FIRST_2026-12-18.md) · [Protocol](experiments/protocols/GENFP_UNIFIED_FIRST_2026-12-18.md)

| Evaluation | Two-seed results | Comparison |
|---|---|---|
| Wireless, 7 evaluated points | 90 and 84 of 231 feasible instances reached rate ≥3 | CDU and WMMSE-ADMM: 1 each. A predictor with an additional exact QP reached 140 and 138. |
| Packing / covering LP, new instances | Lower optimality gap on 798 of 800 paired comparisons | Same inputs with fixed coefficients; 200 matrices × 2 problems × 2 seeds. |
| Linear transport, 128 development cases | Mean power 19.95% and 21.55% lower | Mirror descent (MD), 16 evaluated states. |
| Microvascular occlusion, 96 new graphs | Recovered 76 and 75 vs 80 for MD | Power 8.64% and 6.79% lower on jointly recovered cases. |

Transport uses three transpose columns and one forward column per update vs one transpose for MD. Equal evaluations do not imply equal computational cost. These results cover synthetic tasks; V0.1 has not been evaluated on the withheld real networks.

### 1. Theory & Formalization
- **Decision Information vs. Equivariance Bounds** ([`GENFP_DECISION_INFORMATION_2026-12-16.md`](docs/theory/GENFP_DECISION_INFORMATION_2026-12-16.md)): Separates representation-merging loss $D_{\mathrm{info}}$ from deterministic equivariance constraints $D_{\mathrm{eq}}$ (Propositions 1–3), proves continuation-dependent action value reversal, and defines the **fixed-denominator attainment curve** $A_B^\pi(q)$ (`#attainment`).
- **Conditional Object-to-Resource Feedback** ([`GENFP_CONDITIONAL_FEEDBACK_2026-12-16.md`](docs/theory/GENFP_CONDITIONAL_FEEDBACK_2026-12-16.md)): Establishes why object-aligned consequence propagation $K^\top w(m + Kd)$ resolves resource placement conflicts invisible to anonymous summaries.
- **Cross-Step Help Relay & Simultaneous Release Reachability** ([`GENFP_RESOURCE_EFFECT_2026-12-17.md`](docs/theory/GENFP_RESOURCE_EFFECT_2026-12-17.md)):
  - Proves finite-action impact accounting ($\sum_j c_j = \sum_i v_i$) and a monotone remaining-step infeasibility certificate $T^k(x)$ (`#deadline`).
  - Generalizes cross-step help-intent relay to arbitrary action-constraint incidence matrices $C=[-A]_+, B$ (`#incidence`).
  - Proves **simultaneous-release reachability** (`#joint-release`): on 100-pair full-power wireless networks with per-step L1 cap $L=10$, allowing same-step margin compensation makes any feasible target reachable in $\le 10$ release-only steps.
- **Physical Transport Theory** ([`GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md`](docs/theory/GENFP_FUNCTIONAL_DYNAMICS_2026-12-14.md) · [`THEORY_FOUNDATION.md`](docs/theory/THEORY_FOUNDATION.md)): Dual-clock functional dynamics and the finite-exchange boundary duality theorem $P_D(y)P_N(y) \ge P_0^2$ proving that no single resource exchange can strictly reduce dissipation under both fixed-pressure (Dirichlet) and fixed-flux (Neumann) boundaries simultaneously.

### 2. Coupled Resource Coordination — Wireless Power Control (C1–C4)
Evaluated on 100-pair 2,000 m wireless interference networks (512 fresh development channels: 231 feasible, 281 infeasible; top-50 protected receivers requiring $\ge 1.5\text{ bit/s/Hz}$ at $10^{-8}$ tolerance):

| Method | Eval Budget | Hard Feasibility (231 Feasible) | All-512 Rate / Avg Shortfall | CPU Time / Graph | Report |
|---|---:|---:|---:|---:|---|
| **C3-D3 (Cross-Step Relay, 5,065 params, 2 seeds)** | 16 | **201 / 196** (87.0% / 84.8%) | 2.961 / 3.011; 0.016 | 5.61 ms | [C3-D3](results/GENFP_C3_DELAYED_2026-12-17.md) · [C4-W](results/GENFP_C4_WIRELESS_EXTERNAL_2026-12-17.md) |
| **C3-D2 (Same Weights, Relay Off)** | 16 | 175 / 168 | 3.034 (mean); 0.018 | — | [C4-W](results/GENFP_C4_WIRELESS_EXTERNAL_2026-12-17.md) |
| **Author WMMSE-ADMM (Cold Start)** | 16 / 51 | 1 / 3 | **3.208** / 3.164; 0.028 / 0.020 | 1,935 ms (15 BCD) | [C4-W](results/GENFP_C4_WIRELESS_EXTERNAL_2026-12-17.md) |
| **Graph Predictor + Exact QP (Control)** | 1 + QP | 231 / 231 *(solver)* | Feasible-only 3.057 / 3.055 | 3.83 ms | [C4-W](results/GENFP_C4_WIRELESS_EXTERNAL_2026-12-17.md) |
| **Same Predictor + Author Πnet Split (100/400)** | 1 + Split | 3, 2 / 11, 10 | 12/231 pass box at 400 iters | — | [C4-G](results/GENFP_EXTERNAL_RELEASE_2026-12-17.md) |

- **Causal Proof of Cross-Step Relay**: Turning on zero-retrain help-intent relay (D3 vs. D2, identical 5,065 parameters) yields **+54 net recovered graph-seed pairs with 0 regressions** (42/54 provably unreachable by T14 without earlier relay). Under a shared final exact QP projection (`15+1`), D3+QP still outperforms D2+QP by **+0.01501** (wins 178/231, halving L1 projection correction).
- **Clear Diagnostic Target for C5**: Against WMMSE-ADMM+QP (`15+1`), D3+QP is near parity on mean rate (−0.00132) with a sharp split: it wins decisively on hard graphs where D3 had not yet reached feasibility (**+0.150 / +0.144**, winning 28/32 & 34/38), while trailing slightly on easy graphs already feasible under release-only bounds (−0.041 / −0.014). This directly motivates opening simultaneous release and bidirectional updates in C5.
- **C4-H wireless CDU reproduction:** The completed 2,000-cycle run reached rate ≥3 with all service requirements met on 1 of 231 feasible project cases at the seven-point cutoff. [Run report](results/GENFP_CDU_STRICT_2026-12-17.md) · [Acceleration](results/GENFP_CDU_ACCEL_2026-12-18.md).

### 3. External Baseline Fidelity & Release Audit (C4-B / C4-L / C4-F / C4-G)
- Audited and separated **published paper tables** (25 rows), **author-task reruns**, **4-domain graph adaptations** (20 frozen checkpoints across 7,594 trajectories and 42,488 candidate points replayed bit-exactly), **author algorithm checks** (WMMSE-ADMM, Πnet JAX projection layer, Bohn–Magnasco), and **numerical controls** ([C4-F](results/GENFP_EXTERNAL_FIDELITY_2026-12-17.md) · [C4-G](results/GENFP_EXTERNAL_RELEASE_2026-12-17.md)).
- Retracted invalid 8-epoch LP short-run rankings ([C4-L](results/GENFP_LP_EXTERNAL_2026-12-17.md)) and separated fixed-budget cutoffs from full solver stops (e.g., FSNet 16-eval vs. full L-BFGS up to 543 solves).

### 4. Unified 4-Domain Transport Reference (`GenFP shared v1`, Historical Asset)
- Single 25,800-parameter shared neural policy (`src/genfp/`) covering linear transport, microvascular networks (D/N dual-boundary **224/224**, mixed-boundary **396/400**, sustained occlusion recovery **414/446** vs. FSNet 16-eval 361/446 & PDL 78/446), conductive-radiative thermal networks, and water distribution networks, with exact CPU replay over 3,342 trajectories ([U13 Release](results/GENFP_U13_RELEASE_2026-12-16.md) · [U18 Matrix](results/GENFP_U18_MATRIX_2026-12-16.md)).
- Independent real-world confirmation sets (KL 936 water network, FaDu tumor microvascular graphs) remain strictly frozen ([U14 Freeze](results/GENFP_U14_TRANSFER_2026-12-16.md)).

---

## Repository Structure

```text
Graph-Neural-Physarum/
├── src/                        # Core models, physical solvers, & GenFP shared v1 package (src/genfp/)
├── experiments/
│   ├── coordination/           # C1–C9 coordination and V0.1 training, diagnostics and evaluation
│   ├── baselines/              # C4-B/L/F/G cross-task external baseline audits, LP checks & release pipeline
│   ├── unification/            # U1–U18 4-domain transport unification & external comparison matrix
│   ├── extensions/             # Microvascular, thermal, water & linear domain physics and experiments
│   └── protocols/              # Formal pre-registered experimental protocols
├── docs/
│   ├── GENFP_RESEARCH_OUTLINE_2026-12-15.md  # Master research outline & stage boundaries
│   ├── theory/                 # Decision information, conditional feedback, resource effects & transport theory
│   ├── method/                 # General coordination architecture, single-backbone designs & status logs
│   ├── baselines/              # L2O literature surveys (ICML/ICLR/NeurIPS) & task-baseline mapping
│   ├── paper/                  # Paper core drafts & related work notes
│   ├── protocols/              # Data & measurement protocols
│   └── figures/                # Architecture diagrams (HTML/PDF/PNG)
├── results/                    # Mainline experiment reports (.md) & summary figures (.pdf/.png)
├── data/                       # Frozen dataset splits & real-data source inventories (metadata only)
├── tests/                      # Unit & regression test suite
└── requirements.txt            # Python environment specification
```

> **Artifacts:** The repository includes code, protocols and reports. Checkpoints, the inference bundle, local run archives and raw trajectories are excluded. Structural tests run without them; archive replay and export require the original artifacts. `$RUN_ROOT` denotes a local experiment directory.

---

## Key Entry Points

- **Master Research Outline:** [`docs/GENFP_RESEARCH_OUTLINE_2026-12-15.md`](docs/GENFP_RESEARCH_OUTLINE_2026-12-15.md)
- **General Coordination Architecture & C5 Hypotheses:** [`docs/method/GENFP_RESOURCE_COORDINATION_2026-12-16.md`](docs/method/GENFP_RESOURCE_COORDINATION_2026-12-16.md)
- **Research Progress Log:** [`docs/method/GENFP_READAPTATION_STATUS_2026-12-11.md`](docs/method/GENFP_READAPTATION_STATUS_2026-12-11.md)
- **Results Index:** [`results/README.md`](results/README.md)
- **Unified Transport Package (`shared v1`):** [`src/genfp/README.md`](src/genfp/README.md)

---

## Installation & Verification

```bash
pip install -r requirements.txt
```

Run core unit tests for the theoretical bounds, coordination operators, and policy interfaces:

```bash
python -B -m unittest tests.test_genfp_decision_information tests.test_genfp_coordination_c3 tests.test_genfp_c3_refresh tests.test_genfp_c4_wireless tests.test_genfp_c7_equal tests.test_resource_coordination
```

---

## Current scope

1. Keep V0.1 as the unified reference. The earlier transport-only `shared v1` remains a separate control.
2. Investigate failures under deep initial service deficits. Report coverage separately from efficiency on common feasible cases.
3. Heat and water remain extensions for V0.1. Real-world confirmation sets remain withheld.

---

## License

This project is released under the [MIT License](LICENSE).
