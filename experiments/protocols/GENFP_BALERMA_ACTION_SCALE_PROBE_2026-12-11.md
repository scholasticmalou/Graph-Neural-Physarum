# Balerma: freeze the action direction, vary the moved material

Use the two archived NP-GNN-GRU tangent E35 checkpoints and the real
Balerma graph from the [external comparison](../../results/GENFP_FSNET_WATER_2026-12-11.md).
Keep the nominal-only objective, material box, budget, and 1e-4 m service
tolerance. This is an offline diagnostic on an already examined graph.

1. Reproduce all archived score anchors at their original material states.
   Record the complete original T0--T15 path. Inspect every step whose
   starting design qualifies and whose full step either loses service or
   increases the objective beyond the numerical threshold.
2. At that same start state and memory, keep the realized proposal
   direction `d = x_next - x`. Score `x + alpha * d` for
   `alpha in {0, 1/1024, 1/256, 1/64, 1/16, 1/4, 1/2, 1}`.
   Check endpoint scores and actual material moved, not just logit norm.
   Each candidate must keep the exact material ledger and box bounds.
   Compute the exact nominal objective's directional derivative offline
   and compare its sign against the smallest positive probe.
3. Log separate categories: a smaller proposal is feasible and improves
   on staying; the direction is locally uphill and no sampled scale
   improves on staying; or the scale probe is inconclusive. Report service
   retention separately. Require score changes beyond
   `max(1e-8, 1e-8 * abs(start_objective))` for sampled decisions.
4. Only for locally uphill proposals, compare the original direction
   with zeroed GRU memory and with the direction toward the archived
   `Unit` terminal design. Each pair is scaled to the same actual moved
   material, preserving the original physical inputs at the source state.
   The Unit design is an offline feasibility/alternative-direction
   witness, not a learned model input. Store same-state slopes and exact
   paired candidate scores.

No optimization of policy weights or rollout with oracle-selected steps.
If scaled steps improve the relevant failures, prioritize move intensity.
If locally uphill steps persist and an alternative direction improves,
prioritize the response-to-direction pathway; use the memory intervention
to decide whether memory contributes. Keep contradictory instances and
do not infer cross-network performance or convergence from Balerma.
