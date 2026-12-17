# Fault-event weighting: fixed vs learned

Follow-up to the [frozen readout result](../../results/GENFP_FAULT_READOUT_FROZEN_2026-12-11.md).
This stage tests whether assigning weight to the right event, before event
aggregation, improves material allocation on held-out synthetic water graphs.
Both arms are diagnostic variants; the archived PhysProp and readout paths
remain available unchanged.

| Component | Input and output | Fixed arm / attention arm |
|---|---|---|
| Event observation | Current material and existing tangent physics -> bounded signed rerouting vector z, severity s, rerouting RMS r, valid mask | Shared. The event index is demand scenario x admissible failed pipe. s is the mean of softplus(-normalized emergency margin) / (1 + softplus(-normalized emergency margin)) on valid free nodes; r is the RMS of z across valid edges. |
| Event weighting | Per-event (s, r) and mask -> nonnegative weights summing to one when events exist | Fixed: score log(1+s). Attention: the same score plus an 8-unit tanh MLP residual. Zero initialize its final weights, so the two arms start with the same weights even when s is nonconstant. |
| Aggregation and allocation | C = sum over events of alpha z z^T -> existing PhysProp aligned readout -> append 12 channels -> GRU/action -> BoxSoftmax | Shared. At most the 384 new concat weights and, for attention, its 32 extra gate parameters enter AdamW. All pre-existing nominal weights remain byte-identical. |

## Obligations

- Valid events are normalized over the same support as the old uniform
  covariance. A graph without events returns a zero matrix. Padding and
  invalid events carry zero mass; constant logits recover the old matrix.
  The matrix is PSD; reversing edge orientation conjugates it by the flip
  matrix, and event permutation with all associated data leaves it unchanged.
- Swapping severities alone must distinguish two nonidentical outer products.
  Reject the shortcuts of pooling before the gate, weighting edges rather
  than events, feeding exact N-1 scores or objective gradients during
  inference, or changing the action and material chart. The fixed and learned
  arms both consume the same event observations; the frozen base and original
  nominal / old uniform readouts are left intact.
- A full service-severity mismatch replay cyclically reassigns the s values
  across valid events of each graph, keeping rerouting, masks, r, model
  weights, and the rest of the observations intact. A separate mute replay
  must recover the nominal trajectory. A shuffle that also permutes z is
  only a permutation test, not this intervention.

## Evidence and execution

1. Validate the masks, constant-logit identity, severity-swap witness, edge
   equivariance, full-rollout restore/mute, and nonzero task-path gradients.
   Stop for any structural or reference mismatch.
2. Run two new arms x seeds 0 and 1 at the original E35 (280 updates), on lab.
   Start from the same per-seed nominal checkpoint. Keep train64/validation20,
   anchor loss, `feas_norm` (including epoch zero), and the exact evaluation
   score and tolerance. Reuse the archived equal-weight concat outcomes after
   checking input and checkpoint fingerprints; do not retrain that arm.
3. Report active, mismatched and muted closed loops on ID24/OOD42(16). Cover
   T15 pressure service, total and N-1 targets, late reversals, and separate
   T5/T10/BEST_SERVICE process evidence. Prefer learned attention only if its
   incremental delivery quality over the fixed rule is consistent, with
   OOD42 and service coverage taking priority. If the fixed rule explains
   the gain, keep it as the candidate. A coupled-versus-mismatched difference
   is needed to attribute a gain to the severity / rerouting correspondence.
   No runtime gate, real holdout, or formal five-seed run in this stage.
