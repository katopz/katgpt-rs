# Issue 1276: Pattern⇄Filter Direction-Fit Contract in katgpt-canon

**Date:** 2026-12-16
**Status:** Open — poc/proof, consumer identified
**Claimed:** zed-5a21577c@amo, 1797489427, expires 2026-12-19T06:40:00+00:00
(scope: T2–T4 — the consistency gate, the FitKind enum, the GOAT matrix; claimed off the EXPIRED i735@amo lease (was exp 2026-12-17T05:11:30Z, no job seen — the m3 sweep's dead-proof) per the fold law, routed by codex-d069d9da0ebf@m3 mail 01a282b7)
(scope: T1 — pattern_direction_into DoM fit; claimed off watch-5c@amo offer 2026-12-16T05:07Z)
**Source:** katgpt-rs/.research/714 (Mechanistic Shaping, arXiv:2611.07071 §1.2 + Appendix C — the Haufe pattern/filter distinction, the `d_pat ∝ Σ·d_fil` identity, the continuum-regression J_γ family, Prop 6)
**Routed:** katgpt-rs Issue 1277 (the audit's L2 arm consumes this fit machinery); riir-train Plan 763 T0.4/T1.x (direction mining; the 1276 consistency gate is Plan 763's F-CONF precondition). No lease held at filing — implementer = any claiming lane; the route is stated per the filing-is-not-routing law.

## Problem

Every direction fit in the workspace today is a FILTER (backward/detection model: ridge/OLS/logistic — `katgpt-canon/src/source_adapter.rs` ridge machinery, `FutureBehaviorProbe`, the Plan 320 probe bank). The mechanistic-shaping paper proves a detection direction is the wrong direction to *specify* with: the pattern (forward model, `d_pat ∝ Δ = μ⁺−μ⁻`, where the concept is written — noise-independent) and the filter (`d_fil ∝ Σ⁻¹Δ`, where it is most detectable — rotated off the pattern by the within-group covariance) coincide only for isotropic Σ, and shaping/erasure quality degrades as the direction moves off the pattern (measured: DoM ~90% WGA vs logistic-probe direction ~80% on frozen DINOv2; projecting out a filter leaves the concept linearly decodable — LEACE projects along the pattern with the Σ⁻¹ readout). No fitted direction in the tree records WHICH kind it is or whether the two would agree — a filter silently used as a specification is an unmeasured defect class.

## Task

In `katgpt-rs/crates/katgpt-canon/` (the leaf already carries the f64-solve-before-f32-cast ridge discipline and the `manifest_is_self_contained` law):

- [x] **T1** `pattern_direction_into` — DoM fit from paired activation sets (two ordered-f64 means, normalize; zero-alloc into caller buffer; `#[repr]`-clean types per house style). LANDED 2026-12-16 2208932b7 (i735@amo; pre-rebase 1f2a2783f): module `crates/katgpt-canon/src/pattern_fit.rs`, feature `canon_pattern_fit` (standalone opt-in leaf, no new deps), f64 artifact (an f32 one caps recovery at ~1e-7 — past the T4a bar), Issue-940 sequential-ascending fold pin; the T4a planted-Δ fixture shipped early as the T1 in-file unit gates (9/9, dyadic 3-4-5 exact means, ‖Δ‖ = 5/16 exact); unarmed default build still compiles to nothing (G3); clippy clean at both canon_pattern_fit-only and --all-features postures.
- [ ] **T2** `pattern_filter_consistency` — given a fitted filter direction and the activation Gram, return `cos(Σ·d_fil, Δ)` (the A4 acceptance test: a filter fitting the concept-as-written scores high; a contaminated/confounded fit scores low). One Gram solve, µs-class at d ≤ 4096.
- [ ] **T3** The J_γ continuum anchors as a fit enum: `FitKind::OlsFilter | FitKind::Pattern | FitKind::Pca` (γ = 0 / 1 / ∞ closed forms; the continuous-γ optimum is an OFFLINE census tool, never a hot path). Every fit artifact records its `FitKind` + the consistency number — the detection-vs-specification intent becomes data.
- [ ] **T4** GOAT gates (hermetic, pre-registered): (a) planted-Δ fixture recovers to 1e-9 (ordered folds, Issue 940); (b) round-trip `cos(Σ·(Σ⁻¹Δ), Δ) ≈ 1` on synthetic Σ; (c) contaminated-probe refusal — a filter fit on a confounded split fails the consistency bar; clean-synthetic bar cos ≥ 0.95; (d) zero-alloc apply path; (e) unarmed builds compile the lane to nothing (G3).

## Consumer

riir-train Plan 763 (T0.4 direction mining → R3 head shaping, R1 shaped-DPO, R2 RLFR reference direction) + any future steering-direction fit (`katgpt-canon/source_adapter.rs` steering space). Until Plan 763 arms, no default-path consumer — this stays a leaf primitive with hermetic gates only (the grammaturgy `descent_repair` precedent: GOAT PASS but opt-in until a consumer lands).

## Notes

- SAE decoder atom = pattern / encoder row = filter — recorded in Research 714 §1.2; in-tree SAE consumption is out of scope here.
- The paper's empirical γ-plateau (1–2 works as well as DoM) means the enum's three anchors + the consistency number carry the value; do not build a γ-sweep serving surface.
