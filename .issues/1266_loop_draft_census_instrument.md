# Issue 1266 — Loop-acceptance census instrument (the LoopMax distill's modelless filing)

**Status:** T0a/T0b/T1 claimed 2026-12-10 (zed-1b677df8@m3) — math core this pass; T0c/T2/T3 stay open (runner lane) · filed 2026-12-10 from the LoopMax distill (riir-infer Research 054; No-GD advocate session 6b623b40, adjudicated to issue-class per the file-hygiene law). Paused-lane-adjacent: the owning specdec lanes (riir-infer Issues 1179/1183) stay PAUSED (d9c2bb28) — this issue is the MEASUREMENT INSTRUMENT the trigger-(3) pre-registration consumes, never itself a lane or a serving claim.
**Claimed:** zed-1b677df8@m3, 1796923711, expires 2026-12-12T17:28:31Z

## Problem

riir-infer R034 §3.3 recorded the one-liner and stopped: "The TV closed forms (E[acceptance] = 1 − TV(Q,P); residual mass = TV(P,Q); fork mass = TV(p^r1, p^r2)) are textbook identities worth one line in the lane design when it opens: schedule selection (r1, r2, k, W) becomes an offline corpus-measurement problem." LoopMax (arXiv:2612.11533, riir-infer Research 054) makes the missing instrument load-bearing: its k=8 extension gate + (d, R) schedule are exactly the knobs the closed forms price, and the paused lanes' trigger (3) demands "a proposal that pre-registers its own stop line" — the census output IS that stop line (measured E[accept] + net loop-work speedup bars on a fleet checkpoint). No instrument exists: the KL depth probe (Issue 898) measures KL on the DEPTH axis (exit calibration), not acceptance-exact TV on the TOKEN axis (draft scheduling); the dory lane's `spectra` rows run per-depth KL/`agreement_exit`/`run_lens` in the eval posture but price no schedule.

## The instrument (one sentence, pinned)

A loop-depth acceptance census for looped-model scheduling, consuming per-loop readouts, measuring acceptance-exact TV (not KL) on the token axis (not the depth axis) in the SAMPLED regime and an argmax-agreement-run predictor in the GREEDY regime, deriving the (d, k, block) schedule from them.

## Tasks

- [ ] **T0a — `dory::spectra` twin-check (SUBSTRATE-FIRST, before any code):** read the dory lane's spectra module (the i1221 T3a exports: per-depth KL spectra, `effective_depth`, `agreement_exit`, `argmax_and_margin`, `monotone_fraction`, `run_lens`, `verify_resume_lineage`) and classify each census function extend-vs-twin. The census consumes/extends the dory eval posture; a parallel KL-class instrument is the exact substrate-first violation this T0 exists to prevent. `agreement_exit` already ships TWICE (`katgpt-core/src/loop_depth_probe.rs:375` + `riir-infer/src/dory/spectra.rs:148`, with `argmax_and_margin` at `spectra.rs:106`) — the greedy arm MUST extend one of them, never a third copy. ⚠ `run_lens` (`spectra.rs:23`) is a LENS RUN (prefill with per-pass snapshots) — the snapshot SOURCE the census consumes, not a run-length twin; never classify it as one.
- [ ] **T0b — work-unit reconciliation (measurement honesty):** reconcile the paper's 9.9× wall-clock against the loop-work model asymptote S_max = R/d = 4× before ANY number is quoted (the resolution lives in the 1-loop drafter asymmetry + τ>B extension economics — riir-infer R054 §3). The census reports the loop-work model + measured quantities; never "9.9× ours".
- [ ] **T0c — Dory GGUF restore:** the checkpoint is absent on m3 (`test -e` 2026-12-08, R034 addendum §6); restore from the riir-train `data/BASE_MODELS.md` pin (nvidia @ `df53755c`, sha256-verified) before any real-checkpoint cell.
- [ ] **T1 — katgpt-core math (pure functions over caller slices, the `loop_depth_probe.rs` posture):** `tv_from_logits` (f64 LSE, Issue-940 fold order), `tv_curve_into` (per-depth TV(p^d, p^R) over `LoopDeepRun` snapshots), `token_run_length(candidate, readout)` (the GREEDY-arm k-gate fn — consumes argmax AGREEMENT between the depth-d readout and the draft, never TV; an extension of the `agreement_exit` semantics, not a new quantity; first-index ties), `schedule_grid` (closed-form argmax over measured curves × the loop-work model S = L̄·R/(n·d + R−d); the S_max = R/d asymptote reported beside it), fit/holdout split per `fit_threshold`'s convention. Feature-gated opt-in (the `kl_depth_probe` posture); unarmed builds compile to nothing.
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
