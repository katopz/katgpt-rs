# Calibration — Probes, Gates, and Confidence Calibration

> **What we sell here.** The primitives that make a frozen model's outputs
> trustworthy: confidence calibration, causal head-importance fusion, injected-
> memory faithfulness probing, per-tick emit gating, and the sigmoid-not-softmax
> design principle that runs through all of them.

## Fusion map — calibration composition

```
   universality_class_escape.md (sigmoid-not-softmax: the shared gate design)
        │
        ▼
   cce_moderator.md (calibrated confidence at the token level)
        │
        ├── causal_head_importance.md (which attention heads carry causal signal)
        ├── conformal_predictive_intervals.md (coverage-guaranteed UQ + the "Report the Floor" rule)
        └── faithfulness_probe.md (did the injected memory actually change the answer?)
              │
              ▼
        salience_tri_gate.md (per-tick Speak / Silent / Delegate)
```

| Doc | Role |
|---|---|
| [`cce_moderator.md`](cce_moderator.md) | CCE Moderator — API reference & worked examples |
| [`causal_head_importance.md`](causal_head_importance.md) | CausalHeadImportance — causal head-importance calibration + scale-normalized fusion |
| [`conformal_predictive_intervals.md`](conformal_predictive_intervals.md) | Conformal Predictive Intervals — modelless UQ overlay + the canonical "Report the Floor" rule (Plan 340 + Plan 468 promotion, DEFAULT-ON) |
| [`faithfulness_probe.md`](faithfulness_probe.md) | FaithfulnessProbe — causal-intervention diagnostic for injected memory (Plan 278) |
| [`interpolation_geometry.md`](interpolation_geometry.md) | iMAUVE + 5-way intervention probe for committed latent substrates (Issue 158, Research 445) |
| [`latent_confounder_audit.md`](latent_confounder_audit.md) | LatentConfounderAudit — CD-LAM §III-B confounder-purity diagnostics (Issue 194, opt-in) |
| [`salience_tri_gate.md`](salience_tri_gate.md) | Salience Tri-Gate — per-tick `Speak` / `Silent` / `Delegate` (Plan 303) |
| [`universality_class_escape.md`](universality_class_escape.md) | Sigmoid-not-softmax: the universality-class escape (Research 315, Liu & Gore 2606.25008) |

## See also

- [`../03_memory/engram.md`](../03_memory/engram.md) — the memory primitive that `faithfulness_probe.md` diagnoses
- [`../10_audits/claim_rubric_audit.md`](../10_audits/claim_rubric_audit.md) — audit tying calibration claims to `Claim` fixtures

## Held-out pair scores

Plan 583 follow-up (Issue 1281, c0d2cfabf). Under the opt-in diagnostics
feature, `mi::perm::PermTest::run_score_table` accepts an n by n row-major
table of finite f32 scores. Freeze the scoring function before seeing the
held-out pairings. Entry (i,j) scores x_i against y_j. Shuffling just the
diagonal would preserve the median. Choose an exchangeable null and use
compact stratum labels. The caller owns the quadratic table. The test uses
the same seeded draws, statistics and tie handling as the fixed critics.

With only one full block and a fixed tail, no nonidentity draw is possible.
The former path reused stale indices. The fixed path gives p = 1 for this
case, which has no power. No trained-detector or speed claim follows.
