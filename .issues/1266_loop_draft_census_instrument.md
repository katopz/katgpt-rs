# Issue 1266 — Loop-acceptance census instrument (the LoopMax distill's modelless filing)

**Status:** T0a/T0b/T1 LANDED katgpt-rs `bb2d5f627` 2026-12-10 (zed-1b677df8@m3) — math core + substrate-first classification + work-unit reconciliation, 9 G1 fixtures green, clippy -D both postures, lib default 2528/0 (module compiles out) + compute_control 2722/0 · T0c/T2/T3 stay OPEN (the runner half: riir-infer dory eval lane posture; Dory GGUF absent on m3, restore per data/BASE_MODELS.md pin before any real-checkpoint cell) · filed 2026-12-10 from the LoopMax distill (riir-infer Research 054; No-GD advocate session 6b623b40, adjudicated to issue-class per the file-hygiene law). Paused-lane-adjacent: the owning specdec lanes (riir-infer Issues 1179/1183) stay PAUSED (d9c2bb28) — this issue is the MEASUREMENT INSTRUMENT the trigger-(3) pre-registration consumes, never itself a lane or a serving claim.
**Lease closed:** zed-1b677df8@m3, 1796923711, was expires 2026-12-12T17:28:31Z — T0a/T0b/T1 DISCHARGED `bb2d5f627`; the issue stays OPEN unclaimed for the runner half (T0c/T2/T3)
**Claimed:** zed-21db7bc4@amo, 1796928826, expires 2026-12-12T20:00:00+00:00

## Problem

riir-infer R034 §3.3 recorded the one-liner and stopped: "The TV closed forms (E[acceptance] = 1 − TV(Q,P); residual mass = TV(P,Q); fork mass = TV(p^r1, p^r2)) are textbook identities worth one line in the lane design when it opens: schedule selection (r1, r2, k, W) becomes an offline corpus-measurement problem." LoopMax (arXiv:2612.11533, riir-infer Research 054) makes the missing instrument load-bearing: its k=8 extension gate + (d, R) schedule are exactly the knobs the closed forms price, and the paused lanes' trigger (3) demands "a proposal that pre-registers its own stop line" — the census output IS that stop line (measured E[accept] + net loop-work speedup bars on a fleet checkpoint). No instrument exists: the KL depth probe (Issue 898) measures KL on the DEPTH axis (exit calibration), not acceptance-exact TV on the TOKEN axis (draft scheduling); the dory lane's `spectra` rows run per-depth KL/`agreement_exit`/`run_lens` in the eval posture but price no schedule.

## The instrument (one sentence, pinned)

A loop-depth acceptance census for looped-model scheduling, consuming per-loop readouts, measuring acceptance-exact TV (not KL) on the token axis (not the depth axis) in the SAMPLED regime and an argmax-agreement-run predictor in the GREEDY regime, deriving the (d, k, block) schedule from them.

## Tasks

- [x] **T0a — `dory::spectra` twin-check (SUBSTRATE-FIRST, before any code):** DONE `bb2d5f627` (verdict: the census EXTENDS the dory eval posture — `run_lens` is the snapshot SOURCE (classified as such, never a run-length twin), `exit_row`/`exit_kl`/`kl_positions` consumed; the greedy arm EXTENDS katgpt-core's `agreement_exit` (`loop_depth_probe.rs:375`) as `token_run_length` — draft-anchored prefix vs final-anchored suffix, one shared argmax-agreement notion, never a third copy; `argmax_and_margin` (`spectra.rs:106`) stays the runner-side argmax source; the TV functions are genuinely NEW (zero TV primitive existed in katgpt-core — grepped); `loop_depth_probe::log_sum_exp` widened `pub(crate)` as the ONE shared decode primitive).
- [x] **T0b — work-unit reconciliation (measurement honesty):** DONE `bb2d5f627` — carried as the module doc's "Work-unit reconciliation" section: the 9.9× is paper-reported wall-clock (R054 evidence-kind discipline), the loop-work asymptote S_max = R/d reads 4× at the Dory k=8 / d=2 posture, the gap lives in the 1-loop drafter asymmetry + τ>B extension economics (R054 §3); the census reports the loop-work model + measured quantities, never "9.9× ours".
- [ ] **T0c — Dory GGUF restore:** the checkpoint is absent on m3 (`test -e` 2026-12-08, R034 addendum §6); restore from the riir-train `data/BASE_MODELS.md` pin (nvidia @ `df53755c`, sha256-verified) before any real-checkpoint cell.
- [x] **T1 — katgpt-core math (pure functions over caller slices, the `loop_depth_probe.rs` posture):** DONE `bb2d5f627` — `loop_acceptance_census.rs` behind `compute_control` (the incumbent gate for `loop_depth_probe`; the issue's posture note verified — the feature name is `compute_control`, no `kl_depth_probe` feature exists on the core side): `tv_from_logits` (f64 LSE + sequential ascending fold, Issue-940; NaN on non-finite; clamped [0,1]), `tv_curve_into` (clear+refill G4), `token_run_length` (greedy k-gate, first-index ties upstream, the agreement_exit extension), `loop_work_speedup` + `speedup_asymptote` + `schedule_grid` (the pinned S = L̄·R/(n·d + R−d), S_max = R/d reported beside every pick, first-index ties, invalid candidates skipped never folded). G1: hand-exact two-point TV (e-based), L1/2 ≡ TV vs full-f64 decode, the acceptance simulation inside a pre-registered 4σ binomial band of 1−TV THROUGH the shipped `speculative::sampling` residual sampler (consumed, never re-derived), run-length semantics incl. the agreement_exit relationship, schedule determinism ×3 + tie-first-index + refusals. 9/9 green; clippy -D both postures; lib default 2528/0 (compiles to nothing) + compute_control 2722/0.
- [ ] **T2 — dory runner rows:** extend the eval-lane example (i1221 posture): blake3 model receipt + box_state + the two kill-switch receipts (lens ≡ plain logits bit-identical; exit_last ≡ full logits) + the new TV/run-length/schedule rows. Report-only bin; never a serving path.
- [ ] **T3 — falsifier (the predictive claim), TWO ARMS, NEVER POOLED:** **(i) sampled arm (T=1, rejection verify):** census-predicted acceptance via E[accept] = 1−TV vs MEASURED sampled acceptance on Dory-1.0-4B held-out prompts — bar: mean |ΔP(accept@i)| ≤ 0.03 for i ≤ 16 — plus the discrimination arm: TV-predicted acceptance must beat KL-mapped acceptance on the same holdout (this arm is the instrument's genuinely new part). **(ii) greedy arm:** an argmax-agreement-run predictor (an EXTENSION of `agreement_exit`, not a new function) vs measured greedy prefix-match survival — LoopMax's 9.9× regime lives HERE (the paper's headline is greedy), and the TV closed form does NOT apply to greedy verification (per-token acceptance = the argmax-agreement indicator; TV and argmax agreement come apart in both directions — a large TV can share the argmax, a small TV can flip a near-tie). Failure in either arm ⇒ typed UNDECIDABLE, never folded (the esc_voi posture); the arms are never pooled into one verdict. The block-level dependence correction is load-bearing in the SAMPLED arm: E[accept]=1−TV is exact per-token; the naive block product is an UPPER bound under sequential dependence + the bidirectional-mask block — carry the correction or type the block prediction UNDECIDABLE.

## Gates (pre-registered bars; promotion never claimed by this issue)

- **G1 (the SAMPLED arm's fixtures — arm (i)):** hand-computed TV fixtures exact to ulp; the L1/2 ≡ TV identity; simulated acceptance via `sample_residual_distribution_into` within a pre-registered binomial band of 1−TV; greedy-arm run-length exactness incl. ties (arm (ii), argmax-agreement inputs); schedule argmax determinism ×3.
- **G2:** offline cost ceiling only — never a serving claim; PROVENANCE line on the real-checkpoint cell (the bench_preflight law).
- **G3:** capture observer-only (the Issue-898 kill-switch pattern): capture on == run None, bit-identical; a negative row proves the gate fires.
- **G4:** pure functions, caller slices, clear-and-refill; `LoopDeepRun`'s `spare_states` reuse carries the steady state.

## Consumer chain (why this issue exists)

1. The dory eval lane (issue 1221 posture) — the live runner.
2. The paused-lane trigger-(3) pre-registration — the census output is the stop line a LoopMax-class proposal needs (riir-infer 1179/1183; the katgpt-rs Research 638 addendum law).
3. riir-train Issue 702's ΔTV pricing — the trained drafter's marginal value over the free depth-d self-readout, measurable at zero GPU-hours (the modelless-first exhaustion measurement in its purest form).

## Boundary

katgpt-rs owns the math core (beside `loop_depth_probe.rs`); riir-infer owns the runner (dory eval lane); no cross-repo dep changes (dory already consumes katgpt-core via `dory = ["katgpt-core/gain_cost_halt"]`). No serving claim, no league claim; Dory is an eval checkpoint, never a league target. The 9.9×-class paper numbers stay paper-reported (riir-infer R054 evidence-kind discipline).

## Cross-links

riir-infer Research 054 (the distill + evidence-kind discipline) · riir-infer Research 034 §3.3 (the recorded one-liner this builds out) · riir-infer Issues 1179/1183 (PAUSED) · riir-train Issues 702/703 + Plan 376 (the training-side filings from the same distill) · katgpt-rs Research 638 (the family census) · katgpt-rs Issue 898 (the KL depth probe — the depth-axis sibling this complements, never twins).

---

Session: zed-m3@m3, epoch 1796918558 · filed from the LoopMax distill (riir-infer R054); advocate brief session 6b623b40.
