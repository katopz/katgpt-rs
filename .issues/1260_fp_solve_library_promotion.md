# Issue 1260: Promote Issue 1248's FP-Solve loop-depth repair from test support to a library module

**Status:** OPEN — claimed 2026-12-04 by zed-81-idle@amo; T1–T4 in flight.
**Claimed:** zed-81-idle@amo, 1796319123, expires 2026-12-03T23:32:03Z

> **Source:** Issue 1248 T8 (deferred, consumer-gated — record in HISTORY `## Issue 1248`, closed `4f536e653`, code `440e82543`/`7840516b0`). **Consumer:** riir-train Issue 713 T3 (the bonus-vs-no-bonus ablation harness — its baseline arm IS this repair; its "T3 blocker" section names this promotion as the unblock).

## Why

The closed-form repair (capture → protected-ridge solve → rank-r overlay apply) exists only in `crates/katgpt-core/tests/common/loop_depth_ood.rs`, wired to the constructed toy fixture. A sibling crate cannot depend on another crate's `tests/common`. riir-train needs a library surface generic over a captured `(X_keep, X_edit, dY)` triple so it can capture on its own looped forward and call the solve.

## Scope

- Generic parts move to the library: the loop-as-label capture rows (keep rows from passes 1..d, edit rows + `dY = y_d − y_{d+1}` labels at d+1) + capture digest, the protected-ridge solve + thin-SVD rank-r truncation + envelope digest, the unmerged overlay apply. Rectangular control matrices (`d_in ≠ d_out`) supported.
- Fixture-specific parts stay in tests: the toy forward, the per-pass capture loop over the fixture, every census/instrument.
- No behavior change: the solve and apply are moved verbatim (no FMA kernel swap — `linalg::cholesky_f64` uses `mul_add`, which would move the bits), so the t5/t6/t7 assertions pass unchanged and the envelope digest is byte-identical.

## Tasks

- [ ] **T1** — `katgpt_core::fp_solve` module behind opt-in feature `fp_solve` (no new deps).
- [ ] **T2** — the fixture's `capture_edit` / `fp_solve_edit` / `layer2_overlay` call the library; t5/t6/t7 gated with `required-features` + file-level `#![cfg]`.
- [ ] **T3** — gates: envelope digest byte-identical before/after; 1248 tests + crate lib tests green; clippy (feature on/off) zero new warnings.
- [ ] **T4** — close-out: HISTORY row, this file removed, riir-train 713 told what to import.
