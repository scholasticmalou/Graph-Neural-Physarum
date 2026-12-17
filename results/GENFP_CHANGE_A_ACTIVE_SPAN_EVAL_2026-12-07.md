# Change A Evaluation Report: Bounded KKT Active-Movable Initial Step Scale (`active_cap8`) & Water Unified `feas_norm` Retraining

**Date**: 2026-12-07 / 2026-12-08  
**Branch / Worktree**: `phase2/sndlib-transfer` (`.worktrees/phase2`, root `master` verified 100% clean)  
**Review Spec Followed**: [GENFP_AB_REVIEW_2026-12-07.md](GENFP_AB_REVIEW_2026-12-07.md) (§3, §5.1, §5.3)  
**Confounder Control**: Kept Water training loss (`terminal_objective(res.last) / unit_denom`), `var_reg=0.02`, `warm_start=False`, `service_tol_m=1e-4`, and physics/backtracking unchanged; explicitly separated **operator change** (`active_cap8` vs `span`) from **learning gain** (`dyn7_ac8` vs `fixed_ac8`).

---

## 1. Implementation & Structural Verification

- **Shared Step Scale (`src/genfp_rollout.py`, SHA-256 `ff987676bf7e...`)**:
  - Added `compute_initial_step_scale(..., mode="span" | "active_cap4" | "active_cap8" | "active_cap16")` shared by both `run_genfp` and `run_exchange_genfp` (default `"span"` preserves legacy reproducibility).
  - Under `active_cap8`: computes the exact KKT movable-edge span $\Delta_{\text{move}} = \max_{i \in E_{\text{inc}}} g_i^+ - \min_{j \in E_{\text{dec}}} g_j^-$ (excluding upper-bound-pinned edges from $E_{\text{inc}}$ and lower-bound-pinned edges from $E_{\text{dec}}$), then bounds it as $D = \min(R, \max(\Delta_{\text{move}}, R/8))$ where $R$ is the full-graph benefit range, giving $\eta_0 = c_0 / D$.
- **Unified Water Validation Selection (`P2` fix, `experiments/run_genfp_factorized_water.py`)**:
  - Both `_mode_sweep_fixed` and `_mode_train_relative` now share `_is_better_water_val(..., selection_mode="feas_norm")` (20-graph train-val feasibility count first, `Unit`-normalized objective tie-breaker), keeping legacy `parsimonious_85pct_raw_scale` logged separately.
- **Structural Tests (`tests/test_genfp_step_scale.py`, `S1–S6`)**:
  - **6/6 PASS on `lab` CPU (2.56s) and CUDA (4.32s)** (constant benefit, empty movable set, single free edge, boundary exclusion & release, one-sided kink, padding/permutation, shift invariance, positive scale equivariance, end-to-end mirror & exchange rollouts).
  - Legacy rollout & factorized regression tests (`tests/test_genfp_rollout.py`, `tests/test_genfp_factorized.py`): **5/5 OK**.

---

## 2. Linear Non-Inferiority Verification (`active_cap8` vs `span`)

**Archive**: [GENFP_A_LINEAR_NONINF_2026-12-07.json](GENFP_A_LINEAR_NONINF_2026-12-07.json) (`warm_start=False`, frozen Linear `Dyn7` / `Fixed 1.5` / `Unit` on `regression_48` `9fc91025...` and brand-new `fresh_iid_48` `89fe67c7...`):

| Policy (`active_cap8` vs `span`) | `regression_48` T15 (`dense / sparse / all`) | `fresh_iid_48` T15 (`dense / sparse / all`) | T15 Trials | T50 Trials (`warm_start=False`) | `fresh_iid_48` T50 `eq%` (`P90_exch`) |
|---|---|---|---|---|---|
| **`Dyn7`** | `-0.0098% / +0.0025% /` **`-0.0036%`** | `-0.0033% / +0.0011% /` **`-0.0011%`** | `23.6v22.6` / `23.8v22.7` | `168.5v93.0` / `167.3v94.0` | `97.5% vs 96.2%` (`0.012v0.011`) |
| **`Fixed 1.5`** | `+0.0106% / +0.0091% / +0.0099%` | `-0.2034% / +0.0083% / -0.0975%` | `23.2v22.7` / `22.7v22.1` | `149.1v91.4` / `149.5v92.1` | `85.4% vs 91.7%` (`0.221v0.029`) |
| **`Unit`** | `+0.0422% / -0.1855% / -0.0717%` | `+0.0321% / -0.1053% / -0.0366%` | `16.1v15.6` / `16.5v15.8` | `138.8v70.5` / `136.4v70.8` | `91.7% vs 91.7%` (`0.033v0.024`) |

- **T15 Verdict**: **PASSES** pre-registered non-inferiority (`≤ +0.10%` across all strata on both splits; `Dyn7` CI95 `[-0.0266%, +0.0199%]` on `fresh_iid_48`, `+1.0–1.1` trials).
- **Honest T50 Cost**: Under `warm_start=False`, once Linear graphs approach equilibrium (`k > 25`), $\Delta_{\text{move}} \to 0$ triggers the $R/8$ floor, inflating $\eta_0$ up to $8\times$ and roughly **doubling T50 trials** (`~1.8×`), and reducing `Fixed 1.5` T50 `eq%` by `6.3 pp` on `fresh_iid_48` (while `Dyn7` T50 `eq%` rose `+1.3 pp` with `0/240` stalls).

---

## 3. Water `active_cap8` Sweep (`feas_norm`) & 5-Seed `Dyn7` Training

- **Fixed-Scale Sweep Archive**: [GENFP_A_WATER_AC8_SWEEP_2026-12-07.json](GENFP_A_WATER_AC8_SWEEP_2026-12-07.json).
  - On the 20-graph Water train-val split under `active_cap8` + `feas_norm`: `c=0.5/1.0/4.0` achieved `13/20`; `c={1.5, 2.0, 2.5, 3.0, 5.0}` tied at `14/20`; **`c* = 2.5`** had the lowest normalized objective (`val_norm = 1.008252`, vs `1.0403` for `1.5`, `1.0394` for `2.0`, `1.0659` for `3.0`; legacy raw best was `3.0`).
- **5-Seed Retraining (`runs/water_ac8_pw/seed{0..4}`)**:
  - Config: `c* = 2.5`, `universal_dyn7`, `pointwise`, `selection_mode="feas_norm"`, `step_scale_mode="active_cap8"`, `var_reg=0.02`, 25 epochs, CPU.
  - All 5/5 seeds reached `15/20` feasible on the 20-graph train-val split (exceeding every fixed scale's `14/20`).
  - Weight SHA-256 (seeds 0–4): `0a3ee7251f4b`, `0f1e5c843a7f`, `95aa979421bb`, `11bc18c2c2ff`, `7b2ead7eb461`.

---

## 4. Strict §5.3 Dual-Split Water Candidate Validation (Separating Operator Change vs. Learning Gain)

**Archives**: [GENFP_A_WATER_VAL_T15_2026-12-07.json](GENFP_A_WATER_VAL_T15_2026-12-07.json), [GENFP_A_WATER_VAL_T50_2026-12-07.json](GENFP_A_WATER_VAL_T50_2026-12-07.json)  
**Splits**: `regression_24` (`11c4a3b2f962a40a`) and brand-new untouched `fresh_iid_24` (`c7ebfcdde9e85bfe`, seeds `712071/712072`, `warm_start=False`, 2-way seed × size-stratified graph bootstrap CI95).

### 4.1 Effect 1 — Pure Operator Change (`active_cap8` vs `span`): **STRONG REPRODUCIBLE WIN (WITH ~1.9× TRIAL COST)**

| Comparison (T15) | Split | `BEST_SERVICE` Joint (`j_g`) Mean & CI95 | `BEST` Wins | `LAST` Joint (`j_g`) Mean & CI95 | `LAST` Feas 2×2 (`both / cand / base / none`) | T15 Trials | T50 `eq%` (`ac8` vs `span`) |
|---|---|---|---:|---|---|---:|---:|
| **`unit_ac8` vs `unit_span`** | `regression_24` | **`-2.335%`** `[-3.808%, -0.932%]` (`23/24`) | `21/23` | **`-2.335%`** `[-3.808%, -0.932%]` (`23`) | `23 / 0 / 0 / 1` | `32.6 vs 21.9` | `70.8% vs 45.8%` |
| **`unit_ac8` vs `unit_span`** | `fresh_iid_24` | **`-1.233%`** `[-2.381%, -0.346%]` (`21/24`) | `17/21` | **`-1.296%`** `[-2.477%, -0.359%]` (`20`) | `20 / 0 / 1 / 3` | `40.3 vs 24.5` | `58.3% vs 45.8%` |
| **`fixed_ac8(2.5)` vs `fixed_span(1.5)`** | `regression_24` | **`-1.317%`** `[-2.350%, -0.406%]` (`23/24`) | `18/23` | **`-1.450%`** `[-2.484%, -0.551%]` (`22`) | `22 / 0 / 1 / 1` | `45.7 vs 25.0` | `70.8% vs 50.0%` |
| **`fixed_ac8(2.5)` vs `fixed_span(1.5)`** | `fresh_iid_24` | **`-0.779%`** `[-1.568%, -0.138%]` (`21/24`) | `15/21` | **`-0.830%`** `[-1.644%, -0.162%]` (`20`) | `20 / 1 / 0 / 3` | `54.6 vs 28.4` | `70.8% vs 50.0%` |
| **`dyn7_ac8` vs `dyn7_span`** | `regression_24` | **`-1.161%`** `[-2.055%, -0.399%]` (`23/24`) | `14/23` (`5/5`) | **`-1.249%`** `[-2.203%, -0.474%]` (`22`) | `111 / 2 / 2 / 5` | `46.1 vs 25.1` | `72.5% vs 49.2%` |
| **`dyn7_ac8` vs `dyn7_span`** | `fresh_iid_24` | **`-0.594%`** `[-1.291%, -0.031%]` (`21/24`) | `13/21` (`5/5`) | **`-0.710%`** `[-1.534%, -0.038%]` (`17`) | `100 / 2 / 3 / 15` | `55.5 vs 28.6` | `64.2% vs 50.8%` |

- Across **all 3 policies** and **both splits**, `BEST_SERVICE` feasibility is **100% preserved** (`cand=0, base=0`), jointly-feasible `BEST_SERVICE` and `LAST` objectives strictly improve (`CI95 < 0` on all 6 comparisons), and T50 equilibrium rate rises by `+12.5 to +25.0 pp` (with `regression_24` `Dyn7` `stalled_hi` cut from `24/120 → 11/120`, though `fresh_iid_24` `stalled_hi` is `32/120 vs 26/120`).
- **Cost & Caveat**: T15 trials roughly double (`25 → 46` on `regression_24`, `28 → 55` on `fresh_iid_24`; T50 `115 → 240` / `140 → 280`), and on `LAST(all)` including the 1–3 infeasible graphs, single-graph penalty swings create wide unconditioned CIs (`+0.155%` on `regression_24` because `fixed_ac8` flipped 1 graph infeasible under `c*=2.5`).

### 4.2 Effect 2 — Neural Learning Gain (`Dyn7` vs `Fixed(c*)`): **FAILED CANDIDATE VALIDATION**

| Comparison (T15) | Split | `LAST(all)` Mean & CI95 (`wins`) | `LAST` Joint Feas (`j_g`) | `LAST` Feas 2×2 (`both / cand / base / none`) | `BEST_SERVICE` Joint (`j_g`) Mean & CI95 | `BEST` Wins (Graph / Seed) |
|---|---|---|---|---|---|---:|
| **`dyn7_ac8` vs `fixed_ac8(2.5)`** | `regression_24` | `+0.062%` `[-0.101%, +0.463%]` (`8/24`) | `-0.015%` (`22`) | `110 / 3 / 0 / 7` (`94.2% vs 91.7%`) | `-0.032%` `[-0.121%, +0.059%]` (`23`) | `8/23` / `4/5` |
| **`dyn7_ac8` vs `fixed_ac8(2.5)`** | **`fresh_iid_24`** | `-1.393%` `[-5.766%, +1.092%]` (`5/24`) | **`+0.096%`** (`18`) | **`102 / 0 / 3 / 15`** (`85.0% vs 87.5%`) | **`+0.138%`** **`[+0.016%, +0.330%]`** (`21`) | **`4/21` / `0/5`** |
| `dyn7_span` vs `fixed_span(1.5)` | `regression_24` | `-0.036%` `[-2.317%, +2.428%]` (`16/24`) | `-0.226%` (`22`) | `113 / 0 / 2 / 5` (`94.2% vs 95.8%`) | `-0.198%` `[-0.436%, -0.037%]` (`23`) | `16/23` / `4/5` |
| `dyn7_span` vs `fixed_span(1.5)` | **`fresh_iid_24`** | `+1.321%` `[-0.664%, +6.281%]` (`10/24`) | `-0.069%` (`20`) | `100 / 3 / 0 / 17` (`85.8% vs 83.3%`) | `-0.052%` `[-0.197%, +0.074%]` (`21`) | `9/21` / `4/5` |

### 4.3 Root-Cause Diagnosis of Why Water `Dyn7` Failed vs `Fixed(c*)`
Per-graph inspection of `fresh_iid_24` reveals a clean, unmistakable **training-layer mismatch** (matching Part 8 of [GENFP_ARCH_AUDIT_2026-12-07.md](../docs/method/GENFP_ARCH_AUDIT_2026-12-07.md)):
- On **`g=11 (small)`** (an infeasible graph with `fix_def = 6.194 m`, `fix_obj = 27,071.8`), `dyn7_ac8` reduced the penalty objective by **`-41.57%`** (`dyn_def = 4.212 m`), which alone generated the entire `LAST(all) = -1.393%` (`-41.57% / 24 = -1.73%`).
- Meanwhile, on the **21 jointly-feasible graphs**, `dyn7_ac8` **strictly lost** to `fixed_ac8` on `BEST_SERVICE` (`+0.138%`, `CI95 = [+0.016%, +0.330%]`, `4/21` wins, `0/5` seeds) and slipped `LAST` feasibility on 3 trajectories (`g=4`, `g=5`, `g=18` by `0.004–0.037 m`).
- **Mechanism**: Water training optimizes raw `terminal_objective(res.last) / unit_denom`, where infeasible graphs (`obj ~ 10^4–10^6`, Softplus pressure-deficit penalty) produce `40–80×` larger relative gradient swings than feasible graphs (`obj ~ 10^3`, smooth headloss). Because universal 7-channel `Dyn7` has **no explicit pressure-deficit / feasibility-margin observation**, the gradient from a handful of infeasible graphs dominates the entire 7-channel response head and slightly degrades normal feasible headloss.

---

## 5. Retain / Stop Decision

1. **OPERATOR LEVEL (`active_cap8`) — CONDITIONAL RETAIN AS DIAGNOSTIC / OPTIONAL SCALE**:
   - Proved on both `regression_24` and fresh `fresh_iid_24` that removing bound-pinned edges from the initial step denominator yields a statistically significant **`-0.59% to -2.34%`** Water `BEST_SERVICE` gain and **`+12.5 to +25.0 pp`** T50 equilibrium gain, while passing T15 Linear non-inferiority (`-0.001%` on `Dyn7`).
   - **Open cost to resolve before making it a universal default**: ~1.9× trial count on Water (`T15` & `T50`) and ~1.8× trial count on Linear `T50` (`warm_start=False`) due to the `R/8` floor triggering near equilibrium.
2. **WATER MAIN TABLE GATE — STRICT STOP (DO NOT RUN 7-ROW WATER HOLDOUT MAIN TABLE)**:
   - Under `active_cap8 + c*=2.5`, `Dyn7` **failed** to beat `Fixed(c*)` on fresh `fresh_iid_24` (`BEST_SERVICE +0.138%`, `0/5` seeds; `LAST` feas `85.0% vs 87.5%`). Even under `span + c=1.5`, `Dyn7`'s edge on `fresh_iid_24` shrank to a null `-0.052%` (`9/21` wins).
   - **Next Single-Variable Diagnosis (Training Layer)**: Do NOT touch the 7-row Water holdout or add new domains; investigate **training-layer gradient/target alignment on Water** (e.g., capping/log-compressing infeasible penalty dominance or aligning training loss with `feas_norm` / feasible headloss vs deficit separation, and testing whether universal `Dyn7` observation lacks service-margin visibility).
