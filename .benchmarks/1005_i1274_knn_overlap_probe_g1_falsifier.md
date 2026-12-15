# Bench 1005 — Issue 1274 kNN-overlap probe: G1 fixtures + T3 binding falsifier (PASS)

**Status:** PASS — G1 fixtures 6/6, G4 zero-alloc, T3 binding falsifier PASS ×3 seeds (+2-seed report-only sweep, worst margin 0.205 ≥ bar 0.05 ×4). The probe is NOT redundant against per-item Procrustes residual on the unconstructed fixture — the consumer lane (T5) is pull-gated as written.

## What ran

`cargo test -p katgpt-core --features diagnostics --lib data_probe::knn_overlap` (6 fixtures)
`cargo test -p katgpt-core --features diagnostics --test i1274_knn_overlap_gates` (4 gates)

amo, M5 Ultra, AC, load ~5-7 (sibling lanes active), debug profile (count/count fixtures; no timing claim — the probe has no G2 latency bar by design, `O(n²·(d_a+d_b))` pairwise cost documented in-module).

## T3 — the binding falsifier (the pre-registered decision arm)

Fixture (fixed by design rationale BEFORE any run — the issue's honest-construction law):
`n=256, d=16, k=10`; `B = normalize(A·M + noise_S)` with `M` a RANDOM NON-ORTHOGONAL
map gain-normalized to ≈1 (plain Procrustes cannot undo it — neither readout wins by
construction) and `noise_S` seeded unit-scale×0.6 noise on a deterministic random
32-item (12.5%) subset. Positive class = corrupted items. Competing per-item scores:
probe anomaly `1 − overlap` vs fitted-Procrustes residual `‖b_i − Rᵀa_i‖/‖b_i‖`
(fit = test-local column-centered Newton-Schulz polar, the i1258 test-local
precedent — katgpt-core does not dep katgpt-spectral). Bar: probe AUC > residual
AUC + 0.05 (fixture-relative, pinned in the gate).

| seed | probe AUC | residual AUC | margin |
|---|---|---|---|
| 0x1274_b1a7 (gate) | 0.8654 | 0.5325 | 0.333 |
| 0x2 (gate) | 0.9277 | 0.4185 | 0.509 |
| 0x3 (gate) | 0.8723 | 0.6676 | 0.205 |
| 0x4 (report-only) | 0.8682 | 0.6376 | 0.231 |
| 0x5 (report-only) | 0.8269 | 0.4358 | 0.391 |

The margin mechanism: with a random non-orthogonal `M`, the fitted orthogonal `R`
leaves a large SHARED floor in every item's residual (the map's non-orthogonal
part is not removable), so corrupted items do not stand out — residual AUC reads
0.42–0.67. Neighbor structure shifts locally and names the corrupted items
(probe AUC 0.83–0.93). The gate asserts the pre-registered 0.05 bar on 3 in-test
seeds; 2 further seeds were read report-only at authoring (the readout example
was scratch and removed — this table is the record).

## G1 fixtures (the lib battery)

identical → mean overlap exactly 1.0 · known 90° rotation pair → ≥ 0.99 · seeded
row-permutation derangement → near chance (|z| < 8 pinned) · independent random →
near chance (|z| < 5) · planted corruption ladder ε ∈ {5,10,20,30}% → mean
overlap declines monotonically at every step AND the per-item vector names ≥ half
the corrupted items below half the clean median (the instance-level property the
spectrum instruments cannot carry).

## G4

`KnnOverlapScratch::with_capacity(n, k)` once; steady-state
`knn_overlap_into` (summary + per-item sink) = 0 allocations (counting
allocator, Issue-714 liveness canary armed).

## Determinism contracts carried

f64 folds pinned ascending at every accumulation site (Issue 940) · strict
first-index top-k tie rule (`select_top_into` semantics) · no RNG in the
production path (the chance null is analytic hypergeometric — the z-score's
independence approximation is documented in-module).

## Verdict

T3's binding arm did NOT fire: the probe is not redundant. T6 (the negative
path) is not exercised. T5 (drift cell vs `drift_thermometer` on a real
checkpoint pair) stays CONSUMER-PULL-GATED per the issue — no promotion claim;
the module is measurement-grade `diagnostics`-umbrella, never a serving forward.

Landing: T1–T4 `[x]`; module `crates/katgpt-core/src/data_probe/knn_overlap.rs`;
gates `tests/i1274_knn_overlap_gates.rs` (required-features `diagnostics`, no
`#![cfg]` — the green-zero rule).

## Null correction (Issue 1275, `3a9a3239b`)

The eligible population has n−1 rows. This changes the chance and z-score
outputs, leaving the overlap fractions used in the AUC comparison intact.
For n=5 and k=2 the six equally likely pairs give fractions 0, ½, ½, ½, ½, 1.
Their mean is ½ and population variance is 1/12. Identical spaces therefore
score √15 on the independent-row reference scale. Full neighborhoods give
zero variance, including the two-row case. Eight unit and four integration
tests passed using an isolated build of the module and its original gates.
