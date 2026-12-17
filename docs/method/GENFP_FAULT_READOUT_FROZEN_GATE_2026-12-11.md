# Frozen-base fault-readout gate

The E35 joint-training comparison and the closed-loop mute intervention are
archived unchanged. Neither established that the new signed fault response
improves a fixed water-network policy. This gate tests that question before
choosing a candidate for joint model development.

## Contract

- Input: the original nominal PhysProp E35 checkpoint for each of seeds 0 and
  1, including its original GRU, propagation scales, and BoxSoftmax update.
  Both arms start from the same checkpoint within each seed.
- Readout: existing `concat` and `action` branches consume the same signed
  fault response. The former appends it to the final edge MLP input; the latter
  adds a learned response to the pre-tanh action logit. Each optimizer sees
  only a separate 384-element, zero-initialized tensor. No gradient masking,
  optimizer update, or parameter replacement of the frozen base is allowed.
- Invariants: zero signal recovers the nominal actions, states and scores
  over the deployed closed loop. Check this after training as well as testing
  the zero-initialized parameterization. Freezing parameters still permits
  backpropagation through the trajectory, recurrent state, and physical
  observations. Tangent N-1 observation, exact evaluation, and the original
  material chart and score are unchanged.
- Fit: original synthetic-water train64/validation20, seed-specific fixed
  batch order, original anchor loss and optimizer, at most 35 epochs (280
  updates per arm). Validation uses `feas_norm`, ranking terminal service
  count and then mean log objective relative to the frozen Unit references.
  Epoch zero is selectable. Splits and references must match the archive.
- Evaluate: locked synthetic ID24 and OOD42(16), per seed, no real held-out
  networks. Compare active and muted closed loops, record T5/T10/T15 and
  BEST_SERVICE, and report service transitions, paired objective and N-1
  objective changes, and T11-T15 behavior. Compare descriptively with the
  frozen Unit and Fixed references; these are project controls.
- Decision: service coverage and objective quality drive candidate selection.
  Runtime, memory and solver overhead are deferred until synthetic linear,
  real linear zero-shot and nonlinear water results are stable. This experiment
  is for attribution, not a requirement to freeze the mainline model. A
  two-seed result is a development decision, not a formal superiority claim.

Run structural and negative tests, validate epoch-zero rollouts against the
nominal archive, fit both arms on lab, then verify the selected checkpoints and
archive the paired closed-loop results. No new architecture or formal
five-seed evaluation is in this gate.
