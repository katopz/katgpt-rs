# Issue 1258: geometry target constructors + linear-CKA relation scorer (poc substrate — consumers riir-train 729 + riir-infer 1270)

**Status:** open — poc per the ungoat discipline (tier Gain; NOT a GOAT plan — promotion talk deferred to the first consumer cell). From riir-train Research 509 (arXiv:2611.38504 "Manifold Pretraining Engineering"). Two consumers, both already depending on this crate: riir-train Issue 729 (the differentiable prior loss — target side + forward scorer for eval) and riir-infer Issue 1270 (target-geometry census — target side + scorer). Consume, never fork: this issue exists because the DRY law forbids both consumers re-implementing the same closed-form trig and the same centred-Gram scorer.
**Claimed:** zed-i1258@m3, 1796230213, expires 2026-12-04T16:50:13+00:00

## What

1. **`crates/katgpt-core/src/geometry_targets.rs`** — deterministic closed-form target constructors (pure f64, fixed orders, no RNG, no deps):
   - `helix3_into(x, periods, out)` — `[cos 2πx/T, sin 2πx/T]_{T∈{2,5,10,100}} ⊕ x/100` (the paper's Eq. 3), period set + place scale as parameters; `helix_n` variant for operands reaching 999 (adds T=1000, x/1000).
   - `circle_into(v, n, out)` — `[cos 2πv/n, sin 2πv/n]` for cyclic concepts (months, weekdays, hours).
   - `line_into(v, lo, hi, out)` — standardized scalar line for ordered concepts.
   - `lattice_into(idx, k, out)` — integer lattice coordinates for {-1,0,1}^k-class domains.
   - `digit_onehot_into(x, out)` — place-value one-hot code (the paper's digit target; the input-encoding sibling of FoNE).
2. **`linear_cka_into`** beside `src/data_probe/cca.rs` — linear CKA(H, F) = ⟨K_H, K_F⟩_F/(‖K_H‖_F‖K_F‖_F); O(n·d²) via the cross-covariance form (never materialize n×n when d ≪ n), f64 sequential folds per Issue 940, reusing `cca.rs`'s centering conventions and scratch discipline. **Substrate reconciliation (verdict round 1, blocking — verified):** a Gram-form linear CKA ALREADY ships in-tree — `riir-train/crates/riir-train-engine/src/drift_thermometer.rs:50` `pub fn linear_cka(a, b, n)` (Kornblith over n×n row-major Grams, symmetric-kernel column centering; tests L289–330 pin identity + permutation invariance 1.0 ± 1e-9, aligned-vs-disjoint separation, degenerate-kernel → 0 not NaN). The reconciliation, in order of preference: (a) **hoist** that function into katgpt-core as the reference Gram-form implementation and re-point `drift_thermometer` to consume it (riir-train already deps katgpt-core — the hoist is the DRY-correct move, drift_thermometer becomes the parity-locked consumer); (b) if the hoist is refused at review, keep both and state the difference exactly: the existing one is the Gram form (n×n, f32 in / f64 folds), the new one the FEATURE-SPACE cross-covariance form O(n·d²) for d ≪ n — and make the existing `drift_thermometer::linear_cka` the **G1 parity arm** (same inputs, |difference| < 1e-9 on Gram-feasible inputs). **Take the degenerate→0 (not NaN) convention into the fixtures either way.** `cca.rs` (SVCCA) stays the CCA-side instrument and the documented shape-DEGENERATE control (a learned read-out fits any target when n ≤ rank — the paper's regression-loss law; document the law beside the scorer, not as code).
3. **Feature posture:** **KEYLESS** — the constructors + scorer ride the `diagnostics` umbrella (the Issue-959/`ane_m2_numerics` instrument posture: no new feature key; katgpt-core's feature-count ratchet, Plan 635 Tranche 2 Q4, forbids a new top-level key for a measurement-grade primitive — the ratchet ceiling binds, not the 300 cap headroom). Measurement-grade posture: never a serving forward, no sync-crossing claim.

## Gates (the proof path — pre-registered)

- **G1 known-answer fixtures:** helix at x=0, x=T/4, x=T/2 → exact (1,0)/(0,1)/(−1,0) rows at 1e-12; wraparound identity x vs x+T bit-identical; circle unit-norm columns; digit one-hot exact indices; line standardization endpoints.
- **G1 scorer fixtures:** CKA(H,H) = 1; rotated / isotropically-scaled / translated copies of H each read ≥ 1 − 1e-9 (all three invariances PINNED as separate arms); permutationally-identical kernels read 1.0 ± 1e-9 (the `drift_thermometer` L290 convention, parity-locked); shuffled item→point pairing reads strictly < 1 (floor arm — the canary that proves the metric discriminates); planted-on-helix states ⇒ 1.0 ± 1e-9 (shared fixture shape with riir-infer 1270); degenerate (zero centred energy) input reads **0.0, never NaN** (the `drift_thermometer` L324 convention, taken either way of the hoist decision).
- **G4:** zero-alloc steady state on the scorer (counting allocator, the cca.rs g4 pattern).
- **G2:** micro-bench n=1024, d=512 — bar vs the naive n×n-Gram baseline (the cross-covariance form must win or tie; a loss demotes the implementation, not the primitive).
- **Falsifier:** n ≤ rank case must be FLAGGED (the shape-degeneracy warning) — silently returning ~1.0 on a degenerate input is the defect class the paper's own Appendix B documents.

## Route

Unowned; claims with a lease. Implement-to-unblock rides the first consumer cell (729 T0 or 1270 T1); CPU-only, m3 fine. Provenance: riir-train Research 509 → this issue.

Session: zed-m3-research-lane (m3), epoch 1796352000
