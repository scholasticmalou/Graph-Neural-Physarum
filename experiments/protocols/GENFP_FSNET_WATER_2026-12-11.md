# FSNet graph adaptation on the common water design task

Authorized development comparison: synthetic train64 / validation20,
synthetic ID24 / OOD42(16), and real Hanoi, Pescara, ZhiJiang, Modena and
Balerma. Only synthetic train and validation may fit or select weights.
The reference is the frozen NP-GNN-GRU tangent E35 policy, seeds 0 and 1.
Unit and Fixed(0.75) retain their original analytic rules and are scored
under the same task. Keep the former pressure tolerance of 1e-4 m.

## Method Fidelity

- Pin MIT-licensed upstream FSNet at
  `826457df85302da8c7553977ce74a4ee18d1b362`. Execute the unmodified author
  L-BFGS functions (hybrid for training, nondifferentiable for deployment),
  not FSNet-style gradient steps. The native gate is one constrained QP
  solver/gradient check, not a full reproduction of the author's tables.
- Replace the example fixed-slot MLP by a width-32 masked two-hop graph
  predictor so one checkpoint can see all sizes. It sees the same public
  bounded physical field at the uniform-native initial design as NP, and
  outputs an initial logit vector, once. No GenFP learned step or recurrence
  is used by the baseline. Label the result **FSNet (graph-adapted)**.
- Eliminate material constraints by the common BoxSoftmax chart and
  hydraulic equality by the exact GGA root. Repair the remaining nominal
  pressure inequality: sum of squared positive normalized head deficits.
  Use exact original GGA values; recover the first and second derivative
  of the root with two differentiable Newton maps at that root. On a stable
  box active set, use the closed-form free-share softmax for both derivatives.
  Preserve the default GenFP solvers and all existing policies.
- Proposed development setting: 50 author repair iterations at most for
  training/evaluation, 5 differentiable iterations in the hybrid training
  solver, author memory 30 and Armijo settings, normalized residual scale 1,
  `val_tol=1e-13`, `grad_tol=1e-9`. Terminal task objective is
  `log(J / J_Unit,T15)` (frozen train reference), plus author
  projection-distance weight 5 in logit coordinates and the original
  large-violation guard. Use Adam at author LR 0.0005 for 35 epochs and the
  same 8-graph batches / seeds as the reference. Select lexicographically by
  validation service count then mean log normalized objective, including
  epoch zero. Log initial and repaired objective/deficit and failures.
- The learned baseline may use nominal pressure gradients in repair (its
  own algorithm); both methods know the public task, material and physics.
  N-1 is scored exactly for all models. The standard real cases retain their
  historical failure weights; Modena and Balerma use nominal only. FSNet
  outputs its repaired terminal design, not a post hoc best-of trajectory.

## Verification gates

| Gate | Pass condition | Reject |
|---|---|---|
| Author implementation | Source hash and stock QP repair, hybrid backward and endpoint check | Missing/tampered upstream; hand-written replacement |
| Physics and chart | Exact values, first-order comparison, HVP against centered differences on stable active sets | Detached/first-order-only Hessian; wrong units; budget or box violation |
| Learning interface | Mask/permutation equivariance, actual nonlinear repair improvement on an infeasible synthetic chart, connected task-plus-distance gradient | Invalid repair counted as feasible, silent predictor-only substitution |
| Prospective evaluation | Frozen training/selection fingerprints and checkpoints, exact paired scores and explicit failed rows on all declared synthetic and real graphs | Test weights/data served as training/selection; old real values pasted under new models; N-1 scores for nominal-only cases |

Run preflight then matched short training on lab. Report full terminal quality
and service, not efficiency. Repair/backprop budgets are architectural run
settings, not an equal-time claim. No full original-paper replication,
formal five-seed run or expansion task in this stage.
