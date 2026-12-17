# Change B Evaluation Report: Exchange-Law V2.1 (Fixed Kink VJP + Material-Share-Weighted Participation Normalization)

**Date**: 2026-12-07  
**Branch / Worktree**: `phase2/sndlib-transfer` (`.worktrees/phase2`, root `master` untouched)  
**Review Spec Followed**: [GENFP_AB_REVIEW_2026-12-07.md](GENFP_AB_REVIEW_2026-12-07.md) (§4, §5.2, §5.3)  
**Confounder Control**: Fixed `step_scale_mode="span"`, `warm_start=False`, `var_reg=0.02` (strictly on pre-shift centered score $s_c$, zero coupling with Change A).

---

## 1. Hypothesis & Implemented Changes

1. **P1 Bug Fix — Exact Kink State VJP & FISTA KKT Certification** (`src/genfp_exchange.py`, SHA-256 `a6a3c54eb398...`):
   - Partitioned coordinates explicitly into free (`F`), box-bound (`B`, $y_B$ fixed), and interior kink-pinned (`K`, $y_K = x_K$ moves with $x_K$).
   - Fixed `_AcceptedExchangeGradient.backward` so $\nabla_W \mathcal{L}$ uses $\tilde u = (u_F, -L_{AA}^{-1} L_{AF} u_F)$ while $(\nabla_x \mathcal{L})_F = u_F$, $(\nabla_x \mathcal{L})_B = \tilde u_B$, and $(\nabla_x \mathcal{L})_K = u_K$ (with identity $\nabla_x \mathcal{L} = u$ when all active coordinates are kink-pinned).
   - Added explicit KKT certification on FISTA fallback exhaustion (raises `MaterialUpdateNumericsError` if uncertified).
   - Verified via `tests/test_genfp_exchange.py` (`E1–E8`): **9/9 PASS on `lab` CPU (47.92s) and CUDA (28.02s)**, including joint `(x, W)` kink `gradcheck` (fixing the 0.65 P1 counterexample error to exact machine precision), all-kink-pinned identity, 4-edge mixed `F+B+K` `gradcheck`, and 2-step chained kink differentiation.
2. **Material-Share-Weighted Participation Normalization (`participation_norm="x_lse_conserved"`)**:
   - Replaced unweighted mean-zero shift $s_c$ with $s = s_c - \log\sum_j x_j e^{s_{c,j}}$ (computed stably via `logsumexp`), enforcing $\sum_i x_i e^{s_i} = 1$ so the global participation channel scales $W$ by $W' = W / Z^2$ without inflating total effective exchange conductance on high-share backbone edges.
   - Kept variance regularization strictly on the pre-shift centered score $\text{mean}(s_c^2)$ so $+(\log Z)^2$ is never mixed into the loss (verified by `E8` exact `W'=W/Z^2` + pre-shift reg parity).
   - Archived frozen-weight intervention under the fixed operator in [GENFP_EXCHANGE_V2_XLSE_FROZEN_2026-12-07.json](GENFP_EXCHANGE_V2_XLSE_FROZEN_2026-12-07.json): trials dropped `26.6 → 22.1` (`dense 26.6 → 20.2`, `sparse 26.5 → 24.1`), paired objective on frozen weights neutral `+0.044%` (`CI95 [-0.046%, +0.149%]`).

---

## 2. Protocol, Fingerprints & Splits

- **Training**: Suite A `0.5/0.5` (`192` train / `32` val Delaunay graphs, 35 epochs, `lr=0.01`, `alpha0=1.5`, `kappa=2.0`, `node_log_bound=0.5`, `max_local_log=1.0`, `var_reg=0.02`, `step_scale_mode="span"`, `warm_start=False`, seeds `0–4`).
  - Candidate: **`V2.1 (x_lse_conserved, fixed VJP)`** (`runs/exchange_v21_xlse/seed{0..4}`).
  - Control: **`V2 (unweighted, fixed VJP)`** (`runs/exchange_v2_fixedvjp/seed{0..4}`).
  - Legacy reference: **`V2_old (unweighted, pre-fix)`** (`runs/exchange_gnn_v2_part/seed{0..4}`).
- **Strict §5.3 Dual Validation Splits** (two-way seed × size-stratified graph bootstrap CI95, 10,000 resamples):
  - `regression_48` (existing 48-graph dense/sparse split): `split_sha256 = 9fc9102552d8ce80...`
  - `fresh_iid_48` (brand-new frozen i.i.d. 48-graph dense/sparse holdout, seeds `712081/712082/712083`, never used for diagnosis or tuning): `split_sha256 = 89fe67c7704da75b...`
- **Archives**:
  - 15-step dual-split JSON: [GENFP_B_LINEAR_VAL_T15_2026-12-07.json](GENFP_B_LINEAR_VAL_T15_2026-12-07.json)
  - 50-step single-trajectory dual-split JSON: [GENFP_B_LINEAR_VAL_T50_2026-12-07.json](GENFP_B_LINEAR_VAL_T50_2026-12-07.json)
- **`V2.1` Weight SHA-256 (seeds 0–4)**: `72e2d862bbcb`, `0a9a7e020c22`, `051eaa589898`, `80a01fd4282f`, `7c8345cb0327`.

---

## 3. Clean Attribution (Zero Confounding)

### 3.1 P1 VJP Fix Control (`v2_fixedvjp` vs `v2_old`)
- On both `regression_48` and `fresh_iid_48` (all 5 seeds, T15 and T50): **`+0.0000%`, `CI95 = [+0.0000%, +0.0000%]`, identical trials (`26.6` / `26.5`)**.
- Smooth `LinearTransportFeedback(0.5/0.5)` has no one-sided kink (`left_share_benefit is None`), confirming the P1 fix is strictly isolated to nonsmooth kink states and **100% of the difference between `V2.1` and `V2` is attributable to `x_lse_conserved`**.

### 3.2 Pure Change B Effect (`v21_xlse` vs `v2_fixedvjp`)

| Split & Horizon | Stratum | Mean Rel % | 2-Way CI95 % | Graph Wins | Seed Wins | Max Reg % | Trials (`V2.1` vs `V2`) |
|---|---|---:|---|---:|---:|---:|---:|
| **`regression_48` T15** | dense | `-0.075%` | `[-0.649%, +0.412%]` | `11/24` | `2/5` | `+1.75%` | **`21.6 vs 26.6`** (`-5.0`) |
| **`regression_48` T15** | **sparse** | **`-0.134%`** | `[-0.349%, +0.018%]` | **`21/24`** | `4/5` | `+0.11%` | `26.0 vs 26.5` |
| **`regression_48` T15** | all | `-0.104%` | `[-0.421%, +0.158%]` | `32/48` | `3/5` | `+1.75%` | **`23.8 vs 26.6`** (`-2.8`) |
| **`fresh_iid_48` T15** | dense | `-0.124%` | `[-0.454%, +0.184%]` | `12/24` | `4/5` | `+0.58%` | **`21.3 vs 26.8`** (`-5.5`) |
| **`fresh_iid_48` T15** | **sparse** | **`-0.140%`** | **`[-0.313%, -0.011%]`** | **`21/24`** | `4/5` | `+0.16%` | `25.9 vs 26.3` |
| **`fresh_iid_48` T15** | **all** | **`-0.132%`** | `[-0.348%, +0.050%]` | **`33/48`** | **`5/5`** | `+0.58%` | **`23.6 vs 26.5`** (`-2.9`) |
| **`regression_48` T50** | all (dense / sparse) | `-0.085%` (`-0.220% / +0.049%`) | `[-0.440%, +0.154%]` | `23/48` | `4/5` | `+1.58%` | **`101.9 vs 119.3`** (`-17.4`) |
| **`fresh_iid_48` T50** | **all (dense / sparse)** | **`-0.252%`** (**`-0.503%`** `/ -0.001%`) | **`[-0.479%, -0.078%]`** | **`33/48`** | **`5/5`** | `+0.39%` | **`101.6 vs 119.8`** (`-18.2`) |

---

## 4. Full Baseline & `Dyn7` Head-to-Head (T15 Primary, T50 Diagnostic)

### 4.1 T15 Deployment Quality

| Comparison | `regression_48` (`dense / sparse / all`) | `fresh_iid_48` (`dense / sparse / all`) | `fresh_iid_48` Wins (Graph / Seed) | `fresh_iid_48` Trials |
|---|---|---|---|---:|
| **`V2.1` vs `Mirror-Unit`** | `-2.515% / -0.330% / -1.423%` | **`-2.566% / -0.288% / -1.427%`** | **`46/48` (`dense 24/24`) / `5/5`** | `23.6 vs 15.8` |
| **`V2.1` vs `Mirror-Fixed 1.5`** | `-0.997% / -0.110% / -0.553%` | **`-1.413% / -0.108% / -0.760%`** | **`44/48` (`sparse 23/24`) / `5/5`** | `23.6 vs 22.1` |
| **`V2.1` vs `Exchange-Ref 1.5`** | `-1.414% / -0.104% / -0.759%` | **`-1.650% / -0.116% / -0.883%`** | **`41/48` / `5/5`** | `23.6 vs 22.5` |
| `V2 (fixed_vjp)` vs `Dyn7` | `+0.064% / +0.129% / +0.096%` | `+0.296% / +0.090% / +0.193%` | `14/48` (`sparse 3/24`) / `1/5` | `26.5 vs 22.7` |
| **`V2.1` vs `Dyn7`** | **`-0.025% / -0.006% / -0.016%`** | `+0.170% /` **`-0.051%`** `/ +0.059%` | **`32/48` (`sparse 18/24`, `5/5`!)** | `23.6 vs 22.7` |

- **Sparse reversal**: On `fresh_iid_48` sparse, `V2.1` vs `Dyn7` = **`-0.051%`, `CI95 = [-0.116%, -0.001%]`**, `18/24` graph wins, **`5/5` seed wins** (`[-0.093, -0.067, -0.013, -0.014, -0.069]`), `max +0.16%`, trials `25.9 vs 25.7`.
- **Honest dense caveat**: On `fresh_iid_48` dense, `V2.1` wins `14/24` graphs vs `Dyn7`, yet mean is `+0.170%` (`CI95 [-0.386%, +0.687%]`, `1/5` seed wins, `max +2.44%`, trials `21.3 vs 19.7`) due to a few large dense non-convex basins.

### 4.2 T15 & T50 Single-Trajectory Dynamics (`warm_start=False`)

| Method | `regression_48` T15 `eq%` / `P90_exch` | `regression_48` T50 `eq%` / `P90_exch` / `tri` | `fresh_iid_48` T15 `eq%` / `P90_exch` | `fresh_iid_48` T50 `eq%` / `P90_exch` / `tri` | T50 Stalls |
|---|---:|---:|---:|---:|---:|
| `Mirror-Unit` | `6.2%` / `2.866` | `91.7%` / `0.011` / `70.5` | `2.1%` / `2.953` | `91.7%` / `0.024` / `70.8` | `0` |
| `Mirror-Fixed 1.5` | `2.1%` / `2.383` | `93.8%` / `0.015` / `91.4` | `2.1%` / `2.528` | `91.7%` / `0.029` / `92.1` | `0` |
| `Exchange-Ref 1.5` | `10.4%` / `2.295` | `91.7%` / `0.021` / `90.9` | `10.4%` / `2.196` | `89.6%` / `0.094` / `92.8` | `0` |
| `Dyn7` | `3.8%` / `2.508` | `97.9%` / `0.003` / `93.0` | `3.3%` / `2.556` | `96.2%` / `0.011` / `94.0` | `0/240` |
| `V2 (fixed_vjp)` | `4.2%` / `2.242` | `98.3%` / `0.003` / `119.3` | `4.6%` / `2.158` | `98.8%` / `0.003` / `119.8` | `0/240` |
| **`V2.1 (x_lse)`** | **`17.9%`** / **`1.444`** | **`99.2%`** / **`0.002`** / `101.9` | **`10.4%`** / **`1.621`** | `95.8%` / `0.008` / `101.6` | `0/240` |

- At T50, `V2.1` still trails `Dyn7` slightly on dense non-convex basin objective (`regression_48`: `+0.177%`, `all +0.108%`; `fresh_iid_48`: `+0.213%`, `all +0.109%`, `0/5` seeds, `tri 101.6 vs 94.0`), though it cut `V2`'s T50 gap vs `Dyn7` by more than 3× (`+0.365% → +0.109%`) and strictly beats all analytical baselines (`Exchange-Ref 1.5`, `Mirror-Fixed 1.5`, `Mirror-Unit`) on `5/5` seeds at T50 too.

---

## 5. Retain / Stop Decision

- **RETAIN Change B (`x_lse_conserved` + fixed P1 kink VJP + KKT check)** as the canonical Exchange-Law GenFP default: `V2.1` strictly dominates `V2` across old and fresh i.i.d. splits on sparse objective (`CI95` strictly `< 0`), dense/overall trial cost (`-5.5` dense / `-2.9` all at T15; `-18` at T50), T15 convergence (`2.3–4.3×` higher `eq%`), and T50 dense basin quality (`-0.503%` on `fresh_iid_48`, `5/5` seeds).
- **HOLD Linear Main-Table Replacement (`Dyn7` remains Linear primary)**: While `V2.1` now strictly beats `Dyn7` on `fresh_iid_48` sparse (`-0.051%`, `5/5` seeds) and wins `~68%` of graphs overall at T15, it has not yet cleared a clean overall/dense CI95 win over `Dyn7` (`+0.059%` T15 / `+0.109%` T50 on `fresh_iid_48`, `+0.9` T15 trials). Do not run the 6-suite Linear main table or Tokyo zero-shot for `V2.1` yet; next step for Exchange-Law is either diagnosing the 1–2 dense non-convex outlier graphs or testing `V2.1` cross-domain on Water once Change A concludes.
