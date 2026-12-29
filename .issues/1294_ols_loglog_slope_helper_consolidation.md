# Issue 1294 — shared `ols_slope_r2` / log-log fit helper: consolidate the duplicated hand-rolled slope sites (POC)
**Status:** OPEN — filed 2026-12-29 (research 725 consumer cell, rewritten at verdict round 1 — the original curve-portfolio POC had no confirmed valid site — and census-corrected at round 2). Claimed 2026-12-30.
**Claimed:** katgpt-rs-1b@amo, 1798574913, expires 2026-12-31T19:08:33Z

## Premise

Hand-rolled ordinary-least-squares slope / log-log fit code is duplicated across ≥ 6 plain-OLS sites (coordinator-verified census, research 725 §2):

| site | form | notes |
|---|---|---|
| `tests/cce_convergence.rs:~171` | sum-form log-log slope | prints + paper-bound compare |
| `tests/heterogeneous_g3.rs:~199` | same sum form | singular-fit assert |
| `benches/funcattn_scaling_bench.rs:128` | `fn ols_slope(xs, ys)` mean-centered, f64 | compare both formulas on the SAME captured vectors, never across runs |
| `crates/katgpt-core/tests/bench_703_qsg_scaling_laws.rs:123–138` | slope + R², f64 | four-point HYPOTHESIS test (slope ∈ [1.85, 2.15], R² ≥ 0.98): hypothesis asserts stay LOCAL, only the fit math moves |
| `../riir-train/crates/riir-train-engine/src/diagnostic_llc.rs:281` | `fn ols_slope_r2(x, y) -> (slope, intercept, r²)`, f64 | "the fit is the OUTPUT; f32 here would eat the R² digits" |
| `../riir-train/crates/riir-train-engine/src/compute_multiplier.rs:207` | `fn ols_ln(ln_x, ln_y) -> Option<(f64,f64,f64)>` | private; becomes the CONTRACT MODEL, migrated onto the helper |
| optional | `crates/katgpt-attn/tests/bench_612_pyramid_goat.rs:~872` (f64 mean-centered closure); `tests/bench_294_ict_g10.rs:160` (`fn linreg(&[f32],&[f32])`, f32 — migrate only if its asserts are tolerance-based, agreement via f32→f64 cast) | |

**Out of scope, verified (round 2):** `examples/plan404_rank_selection_ab.rs` has NO OLS code (it calls `katgpt_core::slt::sweep::noise_sweep_lambda`; the "slope fit" text is comments only); `crates/katgpt-core/src/slt.rs:~308` is WEIGHTED least squares ("weights ∝ count (Poisson)") — an unweighted helper cannot replace it; `../riir-train/crates/riir-train-engine/src/rosetta/early_stop.rs:50` `pub fn linear_slope(&[f32])` is an evenly-spaced-x slope — out of scope; `acceptance_forecast.rs` (f32, shipped) left out — output bits would change.

No shared general (x, y) OLS helper exists (grep verified; the two named helpers above are the near-misses). `riir-train` already consumes katgpt-core by path, so one helper serves both repos.

**Scope note (round 1):** this is a CONSOLIDATION helper, not a curve-fitting primitive. The symbolic-portfolio idea is recorded UNRESOLVED in research 725 §7 (extend-or-build on the shipped `SymbolicExpressionFitter`, numeric re-open bar pre-registered there) — no portfolio code belongs in this issue.

## Tasks

- [ ] P1: `ols_slope_r2(x: &[f64], y: &[f64]) -> Option<OlsFit>` in katgpt-core (typed refusal — the `ols_ln` contract model, NOT a bare struct): `None` on n < 2, length mismatch, NaN/non-finite input, or a degenerate denominator with the NaN-caring `is_nan()` guard (`ols_ln`'s comment explains why the plain `<= 0.0` rewrite silently drops NaN-rejection). Mean-centered two-pass form, sequential ascending fold order pinned per Issue 940, f64 throughout. R² convention PICKED and documented: `r2 = 0.0` when y is constant (the diagnostic_llc behavior); a site that currently produces NaN for that case maps locally. No scale-dependent epsilon (the sum-form `denom.abs() > 1e-12` cutoff means n·Sxx while the mean-centered form means Sxx — different meaning, different scale dependence; "no x spread" is the refusal condition, not a threshold). Tiny ungated pure fn — no feature flag, no deps. Unit tests: known-answer fixtures (perfect line, noisy line, constant y, singular x, n = 2 edge, NaN input).
- [ ] P2: migrate ≥ 3 sites from the six f64 rows above. **Migration gate (able to FAIL — no tolerance widened anywhere):** a site migrates only if (a) every existing assertion is UNCHANGED and passes, and (b) slope, intercept and R² (where the site computes them) agree within 1e-9 RELATIVE on identical inputs — compared on the site's own captured data (for `funcattn_scaling_bench`, both formulas run on the same captured vectors, never across two runs). Otherwise the site does NOT migrate and is recorded as resisting with its measured disagreement. bench_703 keeps its hypothesis asserts local (they are tolerance-based and must keep passing with the helper's numbers).
- [ ] P3: close-out — census re-checked with a WIDER grep set: `fn ols_slope`, `n_pts * sum_x2`, `sum_x2`, `sxx`, `linreg`, `ols_ln`, `linear_slope`, `log-log.*slope` — then READ the hits (many are Pearson correlations or weighted fits, not OLS — classify by reading, never by name); each migrated site's duplicate deleted; research 725 §2 row updated with the landing commit hash. **Close rule: FEWER THAN 3 SITES MIGRATE → close NEGATIVE and remove the helper** (a resisting site is a reason to keep its local code, never to widen a tolerance). Cross-repo law: land the katgpt-rs helper commit FIRST, then the riir-train migration commit, and cite the riir-train commit hash in the close-out (each repo commits its own work; a record claiming a sibling fix cites the sibling commit).

## Proof path

P2 IS the gate — pre-registered above (≥ 3 sites, hard per-site agreement bar, asserts unchanged, resisting sites recorded, no tolerance widened). No promotion question arises (ungated pure helper); the falsifier is the migration itself. This issue claims no novelty — it removes duplication.

## Provenance

Census + verdict corrections: research 725 (verdict session `56fa902f`, round 1 REVISE → round 2 AGREE-with-conditions; reviewer identified the real duplication class, the invalid original P3 sites, and the round-2 census corrections — plan404/slt out-of-scope, `ols_ln` the contract model, `linear_slope` the near-miss; coordinator re-verified every site at the named paths). EqFind is NOT consumed by this issue — the helper's math is textbook OLS; no external code, no license surface.
