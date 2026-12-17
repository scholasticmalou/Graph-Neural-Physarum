# Edge-conditioned fault attention: local vs shared

The [previous gate](../../results/GENFP_FAULT_EVENT_GATE_2026-12-11.md)
learned a different graph-wide fault ranking without improving held-out
delivery. Here we test whether the same events should have different
priorities for different receiver edges. Nothing changes after the appended
12-channel response. The earlier nominal, fixed, and global attention
checkpoints remain separate.

## Exact dataflow

For receiver edge e, source edge f, grouped transport kernel T, normalized
signed rerouting z and event sigma, keep the per-event dipole response

```text
R[e,g,sigma,c] = z[e,sigma] * sum_f T[g,e,f] * w[f] * z[f,sigma] * psi[g,f,c].
```

The original event severity s and global rerouting RMS r are reused. A
shared 8-dimensional query maps the encoded receiver edge h[e]; the key
maps [s, r, abs(z[e,sigma]), bounded_RMS(R[e,:,sigma,:])]. The signed vector
R, without magnitude compression, is the value. The masked logits are
`log(1+s) + dot(tanh(query), tanh(key))/sqrt(8)`. Initialize the query to zero.

- **Edge:** softmax over the original admissible event support for each
  receiver. Aggregate the per-event response with its own weights.
- **Shared:** same parameters and inputs. Mean-pool the per-edge residual
  logits over valid receiver edges **before** softmax, then use the resulting
  single distribution for all receivers. This ablates the assignment, not
  the access to physics or gate capacity.

Both initialize to the exact fixed-severity response and the nominal action
policy. A failed edge contributes zero to its own event's response via z,
while event normalization uses the unchanged graph support. Padding edges
and invalid events carry no mass; no-event graphs produce a zero response.
No exact scoring, objective gradient, adjoint, or change to BoxSoftmax is
introduced into inference. The raw per-event solve uses the existing
transport factorization and the existing tangent observations.

## Obligations And Counterexamples

| Obligation | Required evidence and rejection case |
|---|---|
| Preserve the event axis up to edge readout | With two receivers needing opposite events, the edge arm can pick opposite events; the shared arm cannot. A globally pooled covariance supplied as input to the new gate is invalid. |
| Reduce exactly to prior contraction with shared weights | Sum of per-event dipoles equals the fixed weighted Gram contraction, including gradients. Missing source or receiver factor z, unsigned values or a second normalization fail this check. |
| Respect orientation, permutation and support | Reversing edges conjugates T and changes z signs; the two signs at the receiver cancel. Joint event permutation, edge permutation and padding preserve live outputs; all-invalid graphs give zero mass. |
| Freeze the nominal model and fail closed | Use existing independent concat weights and train only them plus the 304 attention parameters. Reject missing event data, simultaneous Gram and event readouts, and incompatible checkpoint arms. Muting a trained policy must reproduce the nominal closed loop. |
| Demonstrate useful learning, not just a working head | Verify gradient through the task rollout and non-identical event weights across edges. Evaluate the trained edge model with its logits pooled, without retraining. A performance gap without a pooled-weight intervention effect cannot establish local assignment as the cause. |

## Execution And Decision

Run the structural checks and existing regressions first, then train the
edge/shared pair for seeds 0 and 1 at E35 on lab. Reuse the original frozen
nominal seed checkpoints, train64, validation20, exact score and
`feas_norm` selection including epoch zero. Both new arms train 688
parameters in total. Report ID24/OOD42(16) T15 coverage, paired total and
N-1 objectives, BEST_SERVICE and late N-1 changes. Reuse the previous fixed
reference by fingerprint. Do not start the real or five-seed evaluation.

Evidence for promotion requires a consistent advantage over shared pooling
and the fixed reference on final design quality, without sacrificing
coverage. If localized attention only alters weights or trajectories, keep
the incumbent and record where the effect stopped. This is a developmental
test of an assignment mechanism, not a cross-domain or convergence claim.
Computational overhead is not a performance gate.
