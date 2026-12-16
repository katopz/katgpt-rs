# Issue 1277: Shaping Monitorability Audit — L1→L4 Refit Ladder + Degree-2 Companion Arm

**Date:** 2026-12-16
**Status:** Open — poc/proof, first consumer identified (riir-train Plan 763's gates)
**Claimed:** zed-1c9427ba@amo, 1797399015, expires 2026-12-18T05:30:00Z
**Source:** katgpt-rs/.research/714 (Mechanistic Shaping, arXiv:2611.07071 §1.4–1.5 — the five-level monitorability hierarchy, the product-code theorem, the degradation law)
**Routed:** riir-train Plan 763 Phase 2 (T2.1 `shaping_monitor.rs` is the training-side invocation; every Plan-763 cell's F-MON falsifier invokes this audit); the linear-instrument caveat rows (`readout-screen`) land with the first audit run. No lease held at filing — implementer = any claiming lane; the route is stated per the filing-is-not-routing law.

## Problem

The workspace's concept probes are linear instruments with no survival contract: `FutureBehaviorProbe` (linear dot), the Plan 320 indicator bank (thresholded projections), and `riir-infer/src/bin/readout-screen.rs` (weights-only LINEAR logit lens). The paper proves a class these cannot see BY CONSTRUCTION: under training pressure (any pressure that touches scored activations — including indirect post-training adjustment), a concept re-encodes as a degree-2 product code `h_odd ≈ x_•·B·x_c/‖x‖` whose covariance with `x_•` is exactly zero (the odd part of ReLU carries `m(a,b) = ab/max(|a|,|b|)`; Hermite-2), so **linear probes and linear erasure are structurally blind while behavior persists** (measured: original probe 0.98→0.57 under attached gradients; refit-linear recovers 0.97–0.98; product code present at initialization, grows under K≤10-class refit cadences). The paper's empirical law: gradient-flow-through-the-probe — not training pressure per se — is the degradation trigger. No instrument in the tree tracks probe degradation, refit recovery, or nonlinear hiding; "the probe reads X" claims have no post-training survival discipline (Research 287 grades claim evidence; nothing grades probe recovery).

## Task

A report-only audit lane (offline, no serving-path cost) over activation captures × fitted probes:

- [ ] **T1** L1/L2 arms — frozen-probe score on current-activation captures; on drift past a typed tripwire, closed-form ridge refit (Issue 1276's machinery) with held-out AUROC/R² reported per checkpoint. Paper's degradation/recovery figures are reference anchors, never bars.
- [ ] **T2** The degree-2 companion arm (L3, closed form — no SGD): augment features with degree-2 products `{h_j · x_c}` over ≤64 bounded candidate contexts (the probe bank's direction vectors; `indicator_similarity.rs` already computes the bank's cosine matrix for candidate pruning), fit linear on the augmented map. The theory says the rebuild IS degree-2, so a linear solve on the augmented map sees exactly the nonlinearity that hides.
- [ ] **T3** Growth-not-presence discipline — the product code exists at initialization, so the signal is TRAJECTORY: per-checkpoint coefficient magnitude of the degree-2 arm; flat = STABLE, rising = REBUILD, typed verdicts, never pooled.
- [ ] **T4** L4 arm — per-layer probe scan (the migration detector: L4-fires-while-L1-flat = the relocation signature).
- [ ] **T5** Mapping table into Research 287's claim rubric (composable ladders: the audit emits claim rows, the rubric grades them; trap: rubric-L1 demands `LinearProbeCalibration`, so a monitorability-L1 claim maps to evidence-L1 only with calibration reported). Mapping self-test: every level resolves to a non-empty item subset; no level maps to L0 silently.
- [ ] **T6** GOAT gates (hermetic): (a) the `m(a,b)` blind-spot fixture — planted compressed-product code into a synthetic head: linear probe R²≈0, degree-2 arm recovers (the R² gap is the measured cell); (b) planted-rebuild refit-recovery fixture; (c) growth classifier fixture (flat trace = STABLE, rising = REBUILD, both pinned); (d) report-only exit-0 on every successful read, exit 2 on build-without-feature (the corpus-gap shape); (e) zero serving-path cost when unarmed.

## Consumers

1. riir-train Plan 763 — every shaping/blocking cell's F-MON falsifier invokes this audit (`shaping_monitor.rs` is its training-side invocation).
2. The standing caveat on the linear instruments: `readout-screen` and any future linear census gain the typed `NonlinearSuspect` row (orthogonality signature `cov(h, x_•) ≈ 0` ∧ behavior present ⇒ suspect, never a silent pass) — the riir-infer doc-line lands with the first audit run that exercises it.
3. Probe-bank claims (Plan 320) gain the post-training survival contract.

## Notes

- L5 (separate-model judge) is out of scope here — external-model measurement, loud-skip where no second model is available.
- The K-regime classifier (which detector fires first across a checkpoint trace) rides the same lane as a typed report row; ties type `Undetermined`, never pooled.
