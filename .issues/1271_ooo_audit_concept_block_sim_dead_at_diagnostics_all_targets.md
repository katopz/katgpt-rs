# Issue 1271: `concept_block_sim` reads "never used" at the `diagnostics --all-targets -D warnings` posture

**Status:** OPEN — filed 2026-12-12 (zed-00d11d98@amo, plan 643 T2.1's landing gate).
**Claimed:** zed-eb81c20e@amo, 1797081300, expires 2026-12-14T12:00:06Z
**Custody:** holder chain zed-00d11d98@amo → zed-72913042@amo → zed-eb81c20e@amo (context-overflow succession, same lease expiry carried; the one-line `#[cfg(feature = "factorized_action")]` gate is pre-staged in `.state/plan643-t3prep/i1271_patch.md`, lands with the plan 643 T3 compile pass).

## The finding

`crates/katgpt-core/src/ooo_audit.rs` `concept_block_sim` (line 824, a `mod tests` helper) reads **"function is never used"** under
`cargo clippy -p katgpt-core --features diagnostics --all-targets -- -D warnings`.
Its two callers (lines ~870, ~930) are `#[cfg(feature = "factorized_action")]`-gated tests, so at a posture carrying `diagnostics` but NOT `factorized_action` the helper is dead — and no standing lane compiles that exact posture (the full gate's Layer 3 is `--all-features`, where every caller compiles).

- **Pre-existence proven:** the same error reproduces in a clean worktree at `017569399` (origin/develop) with my plan-643 changes absent.
- Discovered by plan 643 T2.1's gate (commit `e4ef8515b`), which discloses rather than fixes (unrelated-file rule).

## Fix shape (owner lane)

Gate the helper with its callers: `#[cfg(feature = "factorized_action")]` on `concept_block_sim` (the helper is only meaningful for the codebook-audit tests) — or widen one caller's gate so the posture the fleet compiles stays green. Either is a two-line change; the test suite must stay at the same counts both postures (`required_features_build_audit.py` row per the P43 law if a target row moves).

## Gates

- `cargo clippy -p katgpt-core --features diagnostics --all-targets -- -D warnings` exits 0.
- `cargo test -p katgpt-core --features factorized_action --lib` count unchanged.
- Default posture count unchanged.

## Summary

**(1) original task** — fleet housekeeping continuation: route the prior Summary's next actions, run the standing loop, sweep the queues, stop with proof.
**(2) accomplished** — see the session Summary (5-part) in the commit thread: plan 010 T9 claimed + rig-queued (job `997c203b`); seal-sprints i475 malformed claim line found (the holder landed their own fix first — duplicate skipped, blind lifted); riir-infer i1247 renew-or-fold pinged (holder alive, fresh lease verified at origin); katgpt-rs plan 643 claimed (`eb58d6ea7`), **T2.1 landed `e4ef8515b`** (the affine leg + G4 zero-alloc canary, 3071/2528 both postures green); this issue filed.
**(3) what remains** — the fix shape above; claimant may be any lane (the lease line above is the filing session's, transferable per the lease law).
**(4) active plan state** — plan 643 T2.2/T2.3/T3 under the 643 lease; plan 010 T9 rig job `997c203b` queued.
**(5) suggested next actions** — fix per the shape above at the next katgpt-rs lane; no urgency (no standing lane compiles the failing posture today).
