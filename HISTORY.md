## 2027-01-02 — AGENTS.md compaction

Standing-rules compaction pass: dated measured-history tails in AGENTS.md compressed to fact + critical note; laws, verdicts, refusal/re-open bars, env/feature/pin-file names, commands, and the five gate-pinned surfaces (the §Repo count paragraph, the docs_gate checks table, the full-gate clippy quote, all fenced blocks, the sweep-family list + pin-file names) left byte-identical. Topic blocks below; the five surfaces untouched.
- epiplexity_gain: the G2 FAIL measured numbers (LB95 −0.00093 vs uniform +0.00045, misspec fixtures tied LP, refit wall 1.42 s ≤ 12 s at release + bench_preflight PROVENANCE) and the three root causes (cross-arm γ noise-dominated at the decision window — direct LSQ recovers the family, the robust-location grid+CD search misses it; the Sparse fallback ranks correctly but weakly, ≈2:1 → max concentration p(d0) ≈ 0.5 = LP's steady state; per-pick slope attribution with an honest floor near-optimal on stationary bandits) moved out of AGENTS.md; the G2 FAILED 2026-11-20 (Bench 991) verdict, the opt-in posture, the REFUSED Plan 392 promotion and the re-open bar stay. Record of record: plan 641 + `.benchmarks/991`.
- ane_m2_numerics: the M1 falsification-twin specification (radix-4 12-bit-register tiles, half-even, NaN→+Inf, bias-last) and the `[4096]+[1]×1024 → 5116` probe instance moved out; the checked result stays (M1 fails all 9 differing goldens, passes the 3 agreeing — the supersession of Research 377 item 5 is a checked test).
- geometry_targets/linear_cka: the 1270 consumption instance numbers (d = 1024 ≥ n − 1; months n = 12, numbers n = 1000, qwen3.5-0.8B) and the substrate-reconciliation arc prose (verdict round 1, riir-train side EXECUTED 2026-12-02, the n³-eig-hoist-would-be-negative-value-churn-on-the-i638-instrument rationale, the "implied raw grams" qualifier) moved out; the P1 (<1e-9) / P2 (<2e-6) parity pins, the `concept_geometry,kimi_k3_train|2209` test-gate-row pointer and option (a)'s standing trigger stay.
- surgical_read_patch: the KB-scale instance (≈1.25 MiB vs ≥7× dense twin) moved out of the hermetic-proof tail; the gate list (determinism, write-path identity, tamper, ranking preservation, G4) and golden digest pins stay. Row: "Issue 996" below.
- coverage_manifest: the GOAT-cell counts (lookup-anomaly 1/1 > full-trigger 1/2 > static coverage-report cousin 1/3), the digest-v1 collision narrative (census-only fold, found by the consumer's epoch test) and the boundary-pin explanation prose (returned_tokens-only observation) moved out; F1–F4, the per-predicate ordering laws, the boundary-pin law itself, consumer WIRED `494f70e96` and the promotion-NOT-claimed re-open trigger stay. Row: "Issue 983" below.
- claim_lease_check: the measured-live 2026-11-18 MALFORMED variant counts (riir-refine 385/387; 310 + mmorpg-sprints 052) + fix hashes (fa53897e08a/6a1adc8f736/6f018b12/d46b1b3), the same-day corpus-repair list (mmorpg-sprints 141 `a87934c`, riir-refine 331 `63c4bcb0`, mmorpg-remake 076 `bebc5b11`), the seal-tactics 005 founding incident behind Issue 1286 and the riir-train 693 i707-t2 worktree-lag incident moved out; the lint classes (EMBEDDED-CLAIM `d11c34972`, PLACEHOLDER-CLAIM Issue 1265, FUTURE-EPOCH riir-infer 1356, OVERLONG, renewal chain Issue 1270, highwater freshness Issue 1240), the line-anchored own-line law and every reshape rule stay. Rows: "Issue 1270", "Issue 1286" below.
- numbering discipline: the legacy_ratchet first-landing narrative (riir-refine = 9, the retired permanent `re-pin DOWN` note, growth direction re-watched) and the issue-1208 landing date moved out; the per-repo channel law, the shared-64-never-leaks clause and the Issue 1226 blind-class pointer stay.
- python 3.9 floor: the Issue 1245 T1 instance prose (macOS runner image + workstation both below 3.11) moved out; the standing pin fact (CI family gates pin `actions/setup-python@v6` python 3.11 ahead of bare `python3`) stays. Row: "Issue 1245" below.
- Bodies compressed; full prose in git history (the AGENTS.md diff in this commit).

# 2026-12-30 — Issue 1294 CLOSED — shared `ols_slope_r2` landed; 5 hand-rolled fits migrated, 4 sites keep their own

`katgpt_core::ols` (`a809910e5`): unweighted f64 fit, ungated, `None` on undefined input. "No x spread" is tested as all-equal, not through Sxx, because the mean of equal values can round and leave a tiny non-zero spread.
Gate, fixed beforehand: old and new formulas within 1e-9 relative on the site's own data, assertions unchanged. **Migrated:** `cce_convergence`, `heterogeneous_g3`, `funcattn_scaling_bench`, `bench_703` (worst 1.1e-13), and riir-train `diagnostic_llc` (riir-train `fa5ac5dee`, bit-identical on its five ladder fits; a diverged ladder now reads NaN for R², was 0.0).
**Not migrated:**
- riir-train `compute_multiplier::ols_ln`: the intercept differs by 1.03 relative on 3 of 15 direct fits and 6,000 of 20,000 bootstrap refits. The planted curve has ln k = 0, so that ratio is rounding noise over zero; slope and R² agree within 1.2e-13. The bar was relative, so it failed. A re-try needs an absolute bar for zero intercepts, agreed before measuring.
- `bench_612`: unmeasured. Its fit runs only with `PYRAMID_612_FULL_DIR` set. `a809910e5` migrated it by mistake; `2de611ff6` put it back.
- `bench_294` `linreg`: f32 arithmetic, 1.5e-7 to 6.2e-7 relative.
- riir-train `noisy_quadratic.rs` stage 1 (missed by the issue's census): streaming sums and an absolute determinant cutoff that decides which γ are skipped.
Other hits of the wider grep are different estimators: two-variable (`breakeven`, `plan401_pcalm_sweep`), ridge prior (`carve`), through-origin (`plan339`), endpoint difference (`analogy`), Pearson (`issue_698`), multi-output (`tetris_10`).
Full text: `git log --follow -- .issues/1294_ols_loglog_slope_helper_consolidation.md`. Session: katgpt-rs-1b@amo, epoch 1798576962.

# 2026-12-26 — Issue 1290 CLOSED — 4090 `--gpu-mem` bookings work; the cause was a missing `.exe`, not the daemon PATH

The filed diagnosis (rig daemon PATH lacks the CUDA dir) was wrong: `nvidia-smi.exe` sits in `System32`, on every PATH. `rig::command_on_path` looked for a file named exactly `nvidia-smi`, so every Windows rig read as GPU-incapable from zed `066a147587` on, while `rig status` spawned the tool and let the OS resolve the suffix. Fix: zed `a1839ea660` + `4e16cca96c` (one shared `executable_in`, also used by the relaunch pre-flight, which had the same bug). No daemon restart was needed. Verified on the 4090: 5 target tests pass natively, `--gpu-mem 1` queued and ran (job `01a2afd5-3386`, exit 0), `--gpu-mem 99` never started. The in-script VRAM guard is no longer the only protection for server-carrying jobs.
Full text: `git log --follow -- .issues/1290_rig_4090_gpu_mem_accounting_no_nvidia_smi.md`. Session: katgpt-rs-d7@amo, epoch 1798245528.

# 2026-12-26 — Issue 1289 CLOSED — the per-turn wake re-render loop: ack binds to the physical inbox, and handled wakes have a CLI exit

Asks 1, 2 and 4 are covered by zed issue 152 (`721212f09d`): the bridge stamps the delivery ack by the inbox it claimed from, never by the mail's `to:`, so a carried-over wake settles on its first render and the 24 h requeue skips it. Ask 3 is zed `4e16cca96c`: `agent-mail scheduled --dead-letter <id> --as <inbox>` retires a claimed-unconfirmed wake into `dead/`. The CLI is live on all four rigs. The ack ships inside the Zed app: amo's running build (Dec 21) predates it, and zed issue 152 holds that rebuild and live check; until then use the verb.
Full text: `git log --follow -- .issues/1289_wake_re_render_loop_successor_inbox_ack_mismatch.md`. Session: katgpt-rs-d7@amo.

# 2026-12-22 — Issue 1274 CLOSED — kNN-overlap alignment probe POC complete: probe NOT redundant (binding falsifier PASS), the real-checkpoint drift cell stays pull-gated with no puller

T1–T4 landed `df3fa44a6` + the null/scratch correction `3a9a3239b`; [bench 1005](.benchmarks/1005_i1274_knn_overlap_probe_g1_falsifier.md) is the record: binding fixture = random non-orthogonal M (gain-normalized) + seeded 12.5% corruption, probe AUC 0.827–0.928 vs fitted per-item-residual AUC 0.419–0.668, margin 0.205–0.509 clearing the pinned 0.05 bar on all 3 gate seeds (+2 report-only) ⇒ the probe is NOT redundant against the per-item residual, so the demote law (T6) never fired. Machinery stands: `crates/katgpt-core/src/data_probe/knn_overlap.rs` + `tests/i1274_knn_overlap_gates.rs` under the keyless `diagnostics` umbrella (required-features row same commit); the feature-catalog section carries the honest synthetic-only caveat. T5 — the real-checkpoint drift cell through riir-train's `drift_thermometer` posture — was NEVER PULLED: workspace grep 2026-12-22 finds no consumer of `knn_overlap` outside katgpt-core and no riir-train lane naming it, so the issue closes with the cell pull-gated, not deferred-to-nowhere. Re-open trigger: any lane (riir-train or other) naming the probe for a real-checkpoint drift cell — the machinery needs no change; the three-readout comparison artifact is that lane's deliverable. Green re-certified 2026-12-22 on develop `b228ffb9d` (lib `data_probe::knn_overlap` 8 passed incl. the correction arms; gates 4 passed — binding falsifier, 2-seed stability, descriptive churn row, G4). Issue file removed at close (noise rule — bench 1005 + Research 713 §2.1/§3.3 + this row are the record); lease folded by removal. Session: zed-c5ff4b8b@m3, epoch 1797954558.

# 2026-12-20 — Issue 1279 CLOSED + removed: recirculation IT-recalibration joint cell — Gate A fired, the negative extends (Bench 668 Run 4)

The v3 reopen falsifier (arXiv:2608.17981 posture-mediated IT benefit after confidence
recalibration) ran as the recalibration × IT-pair JOINT posture, never armed in Runs 1–2:
T1 knobs landed riir-ai `79453bbd4` (RECIRC_POC_TEMP + RECIRC_POC_SRC/DST, default
byte-identical), driver `bb278e7e1`, cell amo job `01a28783` (~16 min, `8526ddde7`). Verdict:
at T* = 1.5 no register-A recirc cell beats its own-T* baseline (harm, monotone in alpha;
pairs {PT-optimal, IT-deep} both harmful) — the recalibration posture does NOT rescue
recirculation on gemma-2-2b-IT; register-B sub-3% longform gains are a register split, not a
flip (the DIRECTION-not-magnitude caveat stays binding). T0 was a verified no-op (the model
restore one-liner had already run; mtimes Oct 22–23). Lane closed at every reachable posture
on this substrate; re-open only via the pre-registered secondary legs, both living in
`.benchmarks/668_recirculation_goat_and_poc.md` (Run 3 paper-register collection + the
owner-blocked base-model cell). History: `git log --follow -- .issues/1279_recirc_it_recalibration_joint_cell.md`.

# 2026-12-17 — Issue 1276 closed

Pattern fitting landed in `2208932b7`, consistency scoring and fit metadata in
`7b4db419a`. Research 714 records the checks. The closed issue is available
at `9b36ce664`.

# 2026-12-15 — Issue 1273 CLOSED — SADL excitation/transmission census POC complete; G2 cost recorded, no gate promoted

T1–T5 + G1/G4 landed `eb34a2479` (analytic battery, live allocator, shared-direction hinge — 3/3 at `diagnostics`); T4 transmission census `a679217cf` (4/4 with `diagnostics,svd_cca`; the seven existing SVCCA G1 tests green under `svd_cca`; scoped clippy −D clean; boundary guard zero cross-repo edges). T6 paired incidence census in Research 712 (§"Paired incidence census"): the two UNcentered refine rule corpora carry a real shared component — kernel 0.393→0.815, perf 0.396→0.815 raw→centered, raw-vs-centered control satisfied — qualifying refine for a follow-up quality comparison; the eight suite folds (0.928–0.971 raw) and the D3 replay epoch do NOT establish a consumer defect; no threshold fitted. T7a consumer `riir-refine 1f425659` opt-in `batch_excitation` beside the domain report — console byte-identical outside the two optional lines, T6 scores reproduced to six decimals. T8: nothing to demote. **G2 cost cell (the issue's last open box) landed on exclusive amo**, job `01a277ff-fcb6-7910-9a56-e795b89b4100`, release `census_cost` at `a679217cf` (preflight PASS): d=8 **20,447 ns/call** (256 calls), d=64 **794,265 ns/call** (16 calls); PROVENANCE power=AC Power load=3.67 swap=3348.25M canary=skipped powermode=0(auto) ane=ok. Gate promotion REFUSED by pre-registration (needs T6 incidence AND a consumer cell beating the incumbent — only the first half holds; the readout stays report-only). Deferred with revisit triggers (full text in git history; compact form in Research 712): ψ-v2 intake gate on a matched-coverage retrain + quality comparison; instinct within-suite trigger needs a measured admission error; riir-ai selector variant needs a translation-sensitive consumer. Issue file removed at close (noise rule — Research 712 + this row are the record); lease folded by removal. Session: codex-1273@m3, epoch 1797309243.

# 2026-12-15 — Issue 1272 CLOSED NEGATIVE — the KVarN fp16 outlier/sink pool records the second NO-GO vs 919 T3 (pre-registered falsifier FIRED on the decisive Bonsai cell); parity = the incumbent

The pool question re-opened by the issue (upstream KVarN's fp16 outlier/sink rows beside quantized KV tiles, vLLM PR #46812) is now measured honestly at its own operating point: on Ternary-Bonsai-2.5-27B-PQ2_0 (bmo exclusive, exit 0, ~13 min — [bench 1004](.benchmarks/1004_i1272_t3_decisive_pool_cell_negative.md)) the pool arms LOSE at both bits — pool@2 4.9905 beats its random control (5.0336) but loses to the skip-VarN+g4 incumbent (4.8835); pool@3 4.9011 loses to the random control outright (4.8918) — the BOTH-conditions rule fails both ways → **second NO-GO vs 919 T3, demote, parity = incumbent**. G-MAIN (the 919 lane itself) read NEGATIVE again at 8.5 bpw — Research 605's QK-norm cause stands at every depth. Landed machinery (all opt-in `kvarn_kvq_ternary`, never promoted, stays as the measurement substrate): T1 riir-infer `230c3b51c68f` (the 2/3-bit pure-RTN arms — rtn3 floor 4.8916 at 840 B/FA-layer-token vs the incumbent's 2304 is the storage lever that SURVIVES this close) + T2 riir-infer `bd077af0f423` (`SinkExemptRtnKvCache` + the row census + the g4 incumbent arm + the pre-registered G-P2 block). Side finding routed: G-K1 k4v2 FAIL (Δppl +0.0896 > bar 0.0803) — i1328's gate, their lane adjudicates. Issue file removed at close (noise rule — bench 1004 + this row are the record); lease folded by removal. Session: check-in@amo, epoch 1797287074.

# 2026-12-13 — Issue 1271 CLOSED — `concept_block_sim` gated with its factorized_action callers (the `diagnostics --all-targets` dead-code posture fixed)

`crates/katgpt-core/src/ooo_audit.rs`'s `mod tests` helper read "never used" under `cargo clippy -p katgpt-core --features diagnostics --all-targets -- -D warnings` (its two callers are `#[cfg(feature = "factorized_action")]`-gated; no standing lane compiles that exact posture — pre-existence proven at a clean worktree `017569399`). Fix `fd475ae53`: the helper gated with its callers; issue file removed same commit (noise rule — this row is the record; doc-sync catch-up zed-7767b935@m3, 1797121497). Found by plan 643 T2.1's landing gate (`e4ef8515b`).

# 2026-12-12 — Issue 1269 CLOSED — sweep_guard branch mode carries the --bundle override; the gray procedure's tag-archived-branch class is now deletable through the guard

`sweep_guard.py` `assess_branch` mirrors the tree-mode unmerged-tip arm: a verified bundle (`git bundle verify` + `list-heads` carries the tip) AND tip commit age >= 7 d clears UNMERGED (`bundle_clear` on the record); `delete_branch` uses `-D` under the override (plain `-d` would refuse the very tip the record carried); `--bundle` joined the branch subparser; SKILL.md's override line names both modes. Self-test +4 arms (bundle=CLEAR / none=REFUSED / wrong-bundle=REFUSED / override delete removes the tip), 3.9-parse clean. LIVE CELL: mmorpg-remake `feature/s316-google-env-template` (tip `08e5b8e18`, 209 h old, superseded on develop, tag `archive/feature/s316-google-env-template` carried) assessed CLEAR and deleted THROUGH the guard — bundle `~/git/bundles/s316-google-env-template-08e5b8e18-20261212.bundle`, ledger rows in `~/.local/state/sweep-ledger/m3.jsonl`. Fix `5d801c8af`; lease folded same commit; full text: `git log --follow -- .issues/1269_sweep_guard_branch_mode_bundle_override.md`.

# 2026-12-11 — Issue 1268 CLOSED (split verdict) — the NS matmul blocked-band lift DONE-NEGATIVE (bit-divergence measured + pinned); the serial-band gain landed riir-train-side (MUON_PARALLEL_THRESHOLD 512); file removed same commit

The issue: the blocked 8-wide NS kernels take over only at 16 ≤ r ≤ 256; the 256 < r ≤ 1024 class (the Plan-493 micro-cell band, C=704) ran one full-length per-dot serial pass (~2.0 s/step, ~13× the multi-thread posture). The proposed katgpt-rs fix (raise the band ceiling to 1024) FAILED its own G1 gate and was REVERTED same session (`e711965d7`): `blocked_dot8_neon` accumulates EIGHT independent 4-lane FMA accumulators (chunks = len/4) reduced by `vaddvq` (a 4-way horizontal tree), while `simd_dot_f32`'s NEON backend runs FOUR accumulators over len/16 groups with a different reduction tree — same product sequence, different add reassociation, thousands of elements diverge on a 256×256 fixture (bounded < 1e-5 relative — reassociation class, never bit-identical). The Issue-940 fold-order law binds: no order-preserving proof exists for a predicate edit, so the lift is refused; the naive fix is DEAD. The divergence + the unchanged >256 per-dot authority are PINNED by `tests/i1268_serial_band_bit_identity.rs` (2 gates, debug AND release green; clippy -D clean at the feature posture; 2542 lib green), so any future "just raise the number" reds by construction. Re-open bar: a kernel rewrite of the blocked path matching the per-dot reduction order exactly + this gate as the bit-identity proof. The ACTUAL gain landed in riir-train (`d07bbec48`): MUON_PARALLEL_THRESHOLD 1024→512 puts the r=704 band on the Issue-401 rayon Gram/matvec path (thread-order-pinned locals-sequential-sum — bit-identical to serial), with the weaver parity test extended to pin r=704 run-to-run bit-identity + the r=512 parallel edge; tr_retrofit 84/84 release green. Test twins `matmul_{symmetric,nn}_ref_sha` exposed `#[doc(hidden)]` test-only. Filing session zed-c3de0ded@m3 measured the cell cost; fix session zed-32e3db3b@amo, epoch 1796972900.

Compacted 2026-12-09: every heading kept, bodies <=2 lines of durable facts; full pre-compaction text in git history (pre-compaction HEAD 40f3da436).

## Issue 1259 (filed 2026-11-30 → closed 2026-12-09) — HilbNet transport findings: T1/T2/T3 LANDED, T4 routed + closed (riir-ai 1306), probe INCONCLUSIVE (bench 756)
T1–T3 landed (`2fafb5718`, `44f70a0df`: sheaf holonomy diagnostic, Hodge residual classes, Davis–Kahan certificate via shared DEC operators); T4 → riir-ai 1306 CLOSED, INCUMBENT HOLDS (Householder adapter ≤ rank-16 LoRA); riir-train plan-730 probe G2 INCONCLUSIVE + DATA-DEGRADED (bench 756, `ffa4ff05`).
Re-open: T5 circulant stitching DEFERRED (no vehicle — Plan 391 closed-negative); moka-degeneracy clause UNADJUDICATED — re-open only on a training posture that clears DATA-DEGRADED, never an arena re-run on the same corpus.

## Issue 1263 (filed 2026-12-08 → closed EXECUTED 2026-12-09) — DEC-signature lattice fingerprint POC: EXECUTED, eval-lane instrument
Primitive `katgpt-dec::lattice_signature` (22-dim pooled rank-0 Hodge-Laplacian spectrum + Helmholtz split, zero-dep); G1 NN 40/40 = 1.000 at ceiling tie with the floor, complement falsifier SURVIVED (DEC+STATS 40/40 vs STATS 30/40, McNemar p = 0.002), G2 1.03–1.13 s (bar ≤ 2 s), G3 digest `415c28eff9bcb2de` stable. No promotion claim; size falsifier UNDECIDED, re-open on a size-matched cross-arch zoo.
Record `.research/706_dec_signature_weight_lattice_zoo_eval.md`; example `crates/katgpt-dec/examples/i1263_zoo_eval.rs`; full text: `git log --follow -- .issues/1263_dec_signature_weight_token_lattice_fingerprint.md`.

## Issue 1264 (filed 2026-12-09 → closed FIXED 2026-12-09) — `graph_laplacian_grid_into` boundary defects (OOB read at h=1, wrong degree at w=1): FIXED
Fixed in the same commit as the issue: boundary flags derive from `h > 1` / `w > 1` (deg = `2 + has_left + has_right`); the h=1 pos_embed class had read one row past the allocation (digest flips on ViT checkpoints). Regression `single_row_lattice_stable_and_analytic`; katgpt-dec lib 260/260. Text: `git log --follow -- .issues/1264_graph_laplacian_h1_out_of_bounds_read.md`. Also: `99afbab9`.

## Issue 1254 residue (fixed 2026-12-03) — enablement self-test RED on posix (backslash-glue template on posix roots): FIXED
Fixed `2c7ba255851f`: each platform plants its own real spellings (Windows arm byte-identical) plus classification-only cover for the two Windows-specific parser branches. Self-test exit 0 and the real pass green on amo (2987 files, 0 drain-list pins). Also: `5a8074c8f`.

## Issue 1255 (filed 2026-11-30 → closed DISTILLED 2026-11-30) — BalanceKV discrepancy-theory streaming KV selection (arXiv:2502.07861): verdict GAIN, issue-only (refs: Research 531, Issue 012, riir-ai Research 327)
Fully modelless; zero in-workspace discrepancy prior art; deciding axis `beats_random_prompt_pin` is UNMEASURED for this class. Files: `.research/699_BalanceKV_Discrepancy_KV_Selection.md` + `.issues/1256_balancekv_balance_arm_port.md` (port task; falsifier = losing to uniform at equal budget); lease folded `8a70b4557`.

## Issue 1254 (filed 2026-11-29 → closed LANDED 2026-11-29) — fmt_gate on Windows: os-error-206 misread as BLIND, gate rewritten to drive rustfmt directly (LANDED)
Commits `32642a9ca` (NO-VERDICT check moved above the blind floor) + `5a8074c8f` (chunked direct rustfmt in two passes: cargo-metadata roots + tracked ORPHANS; vendor/ and `@generated` excluded, counts printed); 8 unpinned files formatted `6b5204ee4` → PASS 2,975 files / 11.5 s on the 4090.
Standing rule: the parser stays path-ANCHORED, and per-chunk COVERAGE (every input must appear in the walk output) guards silent skips. Full text: `git log --follow -- .issues/1254_fmt_gate_windows_os206_blind_not_no_verdict.md`. Also: `4e6b707a`.

## Issue 1253 (filed 2026-11-29 → closed LANDED 2026-11-29) — `mla_backward_token_with_cache_grads`: per-position KV-cache-entry gradient export (riir-train 618 T0.b prerequisite) (refs: Issue 618)
LANDED `faef7de5d`: additive out-param sibling (None posture bit-identical), pre-consumption accumulators exported with full + DIAGONAL buffers; `mla_backward_grad_check` 7/7 including a finite-difference gate. Consumer landed same day in riir-train (plan 721 / issue 618 T0 COMPLETE); full text: `git log --follow -- .issues/1253_katgpt_attn_mla_cache_grad_export.md`.

## Issue 1251 (filed 2026-11-28 → closed LANDED 2026-11-28) — constrained RoPE-commuting orthogonal Procrustes for katgpt-spectral
`0a040820e` `rope_commuting_procrustes` (closed-form per-pair Kabsch angle, O(nd), det=+1) + `5c36156d4` `rope_commuting_procrustes_paired` (explicit pair list for partial-RoPE rotate-half checkpoints; adjacent form delegates, bit-exact); 113/113 under the existing `orthogonal_procrustes` feature (no new flag).
Consumer riir-infer `kv_share_align` (`56a0308b`); full text: `git log --follow -- .issues/1251_constrained_procrustes_rope_commuting.md`.

## Issue 1246 (filed 2026-11-26 → closed FIXED 2026-11-28) — debug-profile latency-bar failures (bench_886 G2a, bench_894 kvarn G2): FIXED
Fix `bb643c0af`: both harness=false GOAT binaries profile-gate latency gates with a loud debug skip (profile-independent gates still run); release holds the full set and passes (886 G2a 0.0228 µs vs bar 1.0). Lease folded `8af02d9ea`; the debug failures were the sequential-A/B measures-the-box artifact. Also: `8619ecffa`.

## Issue 1244 (filed 2026-11-24 → closed LANDED 2026-11-25) — `closure_audit` self-prediction gap + `closure_phase` FSM-agreement arm: T0–T4 complete, GOAT budget PASSED (refs: Bench 994)
Commits `c80cf19e7` (T0+T1, feature `closure_audit`, `diagnostics` member) + `8adb663a9` (T2 spectral sweep, G2 PASS 38.776 ms, [Bench 994](.benchmarks/994_issue1244_closure_audit_g2_budget.md)) + `741d311d9` (T3 `closure_phase`) + docs `d30fac0fd`/`c31c4add5`. Consumers routed: riir-refine `.issues/256`, riir-ai `.issues/1259` (`fbc75a422`); full text: `git log --follow -- .issues/1244_ret_closure_audit_primitive.md`. Also: `2e226a91`.

## Issue 1239 (filed 2026-11-22 → closed LANDED 2026-11-25) — conditioned-KARC correction bank (`karc_conditioned_readout`): T1–T5 complete, GOAT PASSED, stays opt-in (refs: Plan 635, Bench 993)
Landed `297f9412a` in the `estimators` umbrella (`crates/katgpt-core/src/karc/conditioned.rs`, no top-level feature); [Bench 993](.benchmarks/993_issue1239_karc_conditioned_readout_goat.md) G1–G4 pass (fixed-gate A3 −3.443 pp is the promotion-bearing arm). Default promotion gated on a real-corpus consumer cell; runtime follow-up filed as riir-ai `.issues/1260` (`a93954952`, seams `69b905b21`); full text: `git log --follow -- .issues/1239_conditioned_karc_correction_bank.md`. Also: `56176ff0`.

## Issue 1230 (filed 2026-11-19 → closed EXECUTED 2026-11-19) — shared-checkout stale dirt (9 regressive files blocking `git merge --ff-only`): EXECUTED
Claim-first discard `73d0d097f`: 9 files verified no-unique then `git checkout --` + ff-only (`319d0b052..73d0d097f`); the f05d6fc98 orphan was adjudicated as a dual-landing twin of `7eb3d047f`. Pattern: a recipe-in-issue converts the repeated as-found re-adjudication loop into one execution.

## Issue 1219 (filed 2026-11-15 → closed FIXED 2026-11-18) — dash_attn-only posture dead_code on `from_ref_major`
The filing bisect was FALSIFIED (warning fires since the sidecar lane's birth `917c06c83`; constructor unreachable at dash_attn-only by design). Fix: file-local `#[cfg_attr(not(feature = "zha_chunk_sidecar"), allow(dead_code))]` + the standing fence `scripts/clippy_posture_gate.sh` (`--canary` proves the -D floor fires). Full text: `git log --follow -- .issues/1219_dash_attn_only_posture_dead_code_after_42adf44ec.md`. Also: `42adf44ec`.

## Issue 1228 (filed 2026-11-17 → closed LANDED 2026-11-17) — reward-census instruments: four closed-form measurement primitives LANDED opt-in (refs: Issue 767, Issue 122)
Commit `a93fa73ef`: opt-in `reward_census` in katgpt-core `diagnostics` (`td_delta`/`td_significance`/`k_budget`, `overlap_null`, `pruning_knee`) + `behavior_readout` in katgpt-pruners (`auc_mann_whitney`, `NoSignal`). NO GOAT claim: promotion per-primitive on a wired consumer's pre-registered gate (mb_value Issue 767, reflex ESC Issue 122); full text: `git log --follow -- .issues/1228_reward_census_instruments.md`.

## Issue 999 (2026-11-12 → closed DEMOTED 2026-11-17) — R/S lens fit-and-validate PoC (Research 666): DEMOTED
Landed riir-infer `16d50c46`/`11fb57de`/`c85210fa`/`d4cf53c8`, T3 `0f796e6c`, T4 `2ec0245e`. T5 verdict: G1 hit 0.00088 vs bar ≥ 0.25, G2 r 0.400 vs ≥ 0.45, G3 stability FAILED (max_rel_k 0.1168 vs ≤ 0.06), G4 pass; `lens` stays opt-in, promotion dead. Numbers: Research 666 §7. Also: `66df9fd5c`.

## Issue 991 (2026-11-09 → closed NEGATIVE 2026-11-11) — attractor fixed-point early exit: census REFUTED the premise at shipped postures
At the callers' real posture (K=3) nothing converges before K (crossed=0.000 on every signal-bearing family; mean_exit K-independent, ~8–12); T4 early-exit arm never opened. The census arm ships as the standing re-open instrument (`KATGPT_BELIEF_CONVERGENCE_CENSUS=1`, `examples/convergence_census.rs`, `katgpt-micro-belief/src/convergence.rs`); re-open only for K≥8–16 postures. Full table: `git log --follow -- .issues/991_attractor_fixed_point_early_exit.md`.

## Issue 031 (2026-11-10 → T2 wiring LANDED; G3 stays open) — adoption/retention regression gate at instinct's LaneSlot swap seat
Opt-in `adoption_gate`; KEEP verdict refuses swap with typed 409 `swap_regret`, byte-identical off; landed `5e5156e` (default 160 + feature 165 tests). G3 (persisted-window real-swap measurement) remains the open follow-up; branch `wip/salvage-i031-adoption-gate` deletable.

## Issue 994 (2026-11-10 → closed AGREE 2026-11-10) — adoption_gate tie rule on destructive consults: the tie goes to the INCUMBENT (refs: riir-refine Bench 148)
Landed `TIE_GOES_TO_CHALLENGER = false` with `decide()`'s comparison selected by the constant (a plain `&&` would disable adoption); ties Keep, strict improvement adopts, the all-rejected tie demote now REFUSES. Bars for the next G3 re-run in plan 633 T3.1; digest-keyed holdout hardening deferred. Full text: `git log --follow -- .issues/994_adoption_gate_tie_rule_destructive_consults.md`.

## Issue 982 (2026-11-05 → closed FAVORABLE 2026-11-10) — cross-path delta census + long-horizon byte-exactness soak premise gate (arXiv:2611.05345): T0 RAN EXACT-ZERO, premise gate FAVORABLE (refs: Bench 973)
Rig job `01a1c1cc` (4090): 8/8 legs BIT-EXACT, verify-launch logits batch-invariant vs serial at the censused shapes; the paper's noise-channel premise does not hold on our stack. Harness `16c7bca69`; riir-infer plan 623 T5.1 `e10354f` split the losslessness sentence; riir-ai plan 614 census row `e45ac6203`; T6 (TV(p,q) emission) recorded UNPURSUED.
Full text: `git log --follow -- .issues/982_slot_noise_census_premise_gate.md`. Also: `7d80ae88`, `d5e49f1b9`, `744fb2bea`, `c03a2363e`.

## Research 649 fold (2026-11-06) — probe_circuit_grammar demoted into weight_edit_overlay: FOLDED (refs: Bench 978)
The pre-registered demotion law fired (riir-instinct record 0064, `b98e759`; banner `83ed31257`). Landed `abbb22d57`: module now `weight_edit_overlay::probe_circuit_grammar` (no zombie feature, 728 → 727 flags), PoC battery re-keyed; Research 649/653, Bench 978, catalog updated.

## Issue 980 (2026-11-03 → closed DONE 2026-11-04) — WeightEditOverlay gate-gated weight-edit lane (Research 648): DONE, GOAT PASS Bench 976
T1–T6 LANDED `b0f1ed615`, G1–G4 PASS ([Bench 976](.benchmarks/976_issue980_weight_edit_overlay_goat.md)); opt-in, promotion consumer-gated (serving rung veto-gated, Research 648 §4).

## Issue 979 (2026-11-03 → closed 2026-11-04) — adversary-aware serving gate — regret-gap switch + V-drift detector + de Bruijn certificate PoC (arXiv:2603.28499): DONE (refs: Bench 977)
T1–T4 LANDED `015717c8d`, GOAT G1–G4 PASS ([Bench 977](.benchmarks/977_issue979_regret_guard_goat.md); frozen probe 0.9995 → served 0.158; G4 0 allocs/50k rounds); opt-in, promotion consumer-gated (needs a lane with a firing case + incumbent-silent ground truth).
Full text: `git log --follow -- .issues/979_regret_gap_gate_poc.md`.

## Issue 977 (2026-11-03 → closed DONE 2026-11-04) — EGM fresh-context review adoption set: DONE
T1–T4 LANDED `1887ce91b` (research SKILL.md paraphrase-first step 0 + `not run` disclosure, §1.57 readiness audit, doc-sync Step 5.5 semantic-drift lane); docs gate 36/36.

## Issue 973 (2026-10-29 → implemented 2026-10-30) — relaxed acceptance policy for speculative verification (arXiv:2610.26693): IMPLEMENTED opt-in `nucleus_accept` (refs: Bench 973, riir-ai Issue 1142, riir-ai Bench 1169, Research 484)
Policy + G1a/G1b/G1c + planted arm + fixture A/B DONE ([Bench 973](.benchmarks/973_issue973_nucleus_accept_ab.md)); NOT promoted (no consumer adopted; quality calibration closed negative, riir-ai Issue 1142: best admissible +23.9% under the +25% G2 floor, riir-ai Bench 1169). Two scope extensions deferred (K×K-proposal drafter / real-model wall clock); full text: `git log --follow -- .issues/973_relaxed_acceptance_policy.md`.

## AGENTS.md compaction (2026-10-30) — dated incident arcs moved out of the operational doc

Repo births: riir-rethink 10-03, mmorpg-std 10-07, riir-refab 10-11, jup-tool 10-14, mmorpg-render 10-21, mmorpg-editor + zed 10-27. RETIRED (obsolete per owner call): jup-tool 11-02, mmorpg-remaster 11-12 (sprint!019; data crates moved to mmorpg-editor `tools/`); local copies archive to `git/obsolete/`.
Per-instrument "measured on day X" narratives left AGENTS.md (105KB to 58KB); the rules stayed.

## Issue 974 (filed + closed 2026-10-30) — walk-proximity context ranker lifted to katgpt-core: CLOSED (refs: Bench 974)
T1–T4 LANDED `d5c7c3da8` (filed `74090cbe8`): opt-in `walk_rank` (`crates/katgpt-core/src/walk_rank.rs`), GOAT PASS [Bench 974](.benchmarks/974_issue974_walk_rank_goat.md) (G2 ≈ 0.29 ms/call worst). Not promoted (ndb is the only consumer); full text: `git log --follow -- .issues/974_walk_proximity_primitive.md`.

## Issue 972 (2026-10-29 → closed 2026-10-30) — cross-tail interference instrument (Research 639): CLOSED, T1–T5 LANDED (refs: riir-ai Issue 1141)
`katgpt_core::sst_cross_tail` `e5ee29c8c` behind `sst_project` (no new flag): report-only per-side CKA + cos² spectra, refusals mirror `compose_tail_into`, zero-alloc, f64 sequential folds; scalar is ranking-only. Consumer riir-ai Issue 1141 `698b61d07`+`968cb3a89`. Also: `762776af6`.

## Issue 971 (2026-10-28 → closed 2026-10-29) — the on-disk numbering-duplicate wall (the riir-ai Bench-1011 double-hold was visible to NO automatic gate): CLOSED
Wall landed `a1f0751aa`: `numbering_gate.classify_stems` + `numbering_drift_sweep` — COLLISION wall at 0 in every contract repo; two copies (riir-train private, katgpt-rs public) pinned by 12 golden vectors (riir-train `bd029dc4`). Adjudicated riir-ai 809→1016 / 872→1017 / 1008→1018, riir-infer 884→926; refine `.research/344` renumber already landed `e7e8df51`.
Full text: `git log --follow -- .issues/971_workspace_on_disk_numbering_duplicate_wall.md`. Also: `b5f9a8c2f`, `4427a6547`, `2d591ea`, `e4cebb910`, `0f3abc835`, `636a449ea`.

## Issue 963 (2026-10-25 → arc landed 2026-10-28) — toolchain bump 1.98.1 → 1.99.0 (+ rust-src) LANDED
Anchor pin moved in `8d54ddb96` (with the `rust-version` floor); full gate green at 1.99.0 with 0 new lint warnings, scoped core 2167/0. Revert path: `git revert` of the bump commit (never investigate). T3 (mmorpg-remake + mmorpg-editor downstream pins) DEFERRED to their next quiet touch (downstream follows, never the reverse).

## Issue 950 (2026-10-18 → closed 2026-10-24) — InfiLoop gated N/D summary POC (Research 626): CLOSED, GOAT ALL PASS (bench_946) (refs: Bench 946, Plan 465, Issue 939)
P1–P7 landed: opt-in `gated_summary` (`GatedSummary<const D>`, sigmoid gate, `PrecisionVector` β=1 bit-identical oracle); full posture is the only retention×adaptation Pareto arm; G2 31/72/457 ns at D=8/64/512, G4 0 allocs ([Bench 946](.benchmarks/946_issue950_gated_summary_goat.md)). P8 (phase_belief fusion) DEFERRED-UNTIL-PULL: re-opens with a real phase_belief consumer posture.

## Issue 956 (2026-10-22 → closed 2026-10-24) — binary-diffusion modelless extraction (conflict-triggered lattice reopening + Ψ-sampler knobs, Research 480): CLOSED (refs: riir-train Issue 641, Plan 108)
T1 `bb95e404d`, T2 `729bb73ff`, T2b `79dbcd44f`, T3(a)+(c) `e3eae22ca`, T4 `5a97948c3` landed, all opt-in behind `lattice_deduction` (G3 byte-identity at zero knobs); hard-stratum gain +25.4 pts at budget 150. T3(b) λ DEFERRED — re-open when per-position noise levels land in the decode loop (Plan 108 shape); code in `sigmoid_budget`, `lattice_reopen`, `alpha`, `d2f`, bench `tests/bench_ldt_lattice_deduction.rs`. Also: `3752dad8a`.

## Issue 958 (2026-10-23 → closed 2026-10-24) — `sst_certified` tail-subspace weight-delta substrate (arXiv:2610.22293, Research 631): CLOSED, LANDED OPT-IN, G1–G4 + Lean PASS (Bench 953) (refs: riir-neuron-db Issue 629, riir-ai Issue 1116, riir-train Plan 470)
Code `93aa3dbad`, Lean `2ffc89e22`, close-out `0f1554968`; opt-in `sst_project` in `crates/katgpt-core/src/sst_certified.rs`, record [Bench 953](.benchmarks/953_sst_certified_goat.md). Open: randomized-range fit lane (priced, not built); consumers riir-neuron-db Issue 629 + riir-ai Issue 1116 unclaimed, producer riir-train Plan 470.

## Issue 954 (2026-10-20 → closed 2026-10-20) — `kron_memory`, the pair-addressed scalar-target delta-rule cell (Kronecker Delta Rule, Research 630, arXiv:2610.26834): CLOSED — LANDED OPT-IN, G0 FALSIFIER FIRED, promotion refused (Bench 951) (refs: Issue 940)
At matched 16 KB state/48 pairs the plain one-hot slot table beats it on both stats (collateral 0.00016 vs 0.00482; recall 0.994 vs 0.780) → opt-in forever; re-open = a G0′ at matched load ≥ 50%, own pre-registration, owner-gated. G5a sizer promoted for sub-saturation config sizing; chunk arm 0.56× (unpromoted), analytic CI dropped (lost CRPS to the conformal floor).
Records: [Bench 951](.benchmarks/951_issue954_kron_memory_goat.md), `.docs/03_memory/kron_memory.md`.

## Issue 959 (2026-10-23 → closed 2026-10-24) — fixed-form softmax numerics primitives (arXiv:2610.31642, Research 632): CLOSED, T1–T6 landed (refs: Issue 940)
Commits `14c356c03` (T1–T4), `9ccd7fa1a` (T5 opt-in `fixed_log_softmax`, ≤ 2 ulp vs f64 oracle, G2 ratio ≤ 1.315 vs 1.5 gate, G4 zero-alloc); T6 riir-infer `019bd45` (`golden_nll`). Landing state: feature catalog §156 + AGENTS.md numerics family section; local instrument only, sync crossings go via `closure/bridge_certified`.

## Issue 955 (2026-10-20 → closed 2026-10-20) — `CellComplex::grid_2d(0, h)` wraps loop bounds, release-mode OOM: CLOSED (refs: riir-ai Issue 1100)
Fixed `0cacf71d6`: `assert!(w > 0 && h > 0)` matching the `grid_3d` precedent (zero-dim is a contract violation, not a limitation); katgpt-dec lib 253/253 with three `should_panic` arms. Found via riir-ai Issue 1100 T0.

## Issue 957 (2026-10-23 → closed 2026-10-23) — int8-activation ternary matvecs panicked `RefCell already borrowed` under shared rayon pool: CLOSED, `with_thread_scratch` landed (refs: Issue 1111)
Fix `4ede8e7b4`: shared `simd::with_thread_scratch` moves the scratch out for the call so no borrow spans the parallel region; regression arms `nested_parallel_calls_are_reentrant_and_bit_identical` RED before, GREEN after; family sweep found only these two sites. Class: thread-local borrow held across a rayon region passes alone by construction.

## Issue 949 (2026-10-19 → closed 2026-10-20) — `path_kernel_sim` POC: CLOSED, T9 verdict KEEP-OFF (refs: Bench 947, Research 625)
Opt-in diagnostic in katgpt-core; T9 three-way tie (fingerprint = input-cosine = output-vector = 1.000), so the tangent kernel adds nothing at matched information. Re-open bar: a consumer whose probe budget is ≪ p. Records [Bench 947](.benchmarks/947_issue949_path_kernel_sim_goat.md) + Research 625 §7.

## Issue 948 (2026-10-18 → closed 2026-10-19) — Terminal-RSI modelless extractions (FDR grader + SPR ordering + T3 reshape): CLOSED (refs: Bench 945, Bench 990)
T1+T2 `1f0c9300b`: opt-in `fdr_credit` + `spr_order` in `katgpt-pruners`; [Bench 945](.benchmarks/945_issue948_fdr_spr_goat.md) all gates PASS (Spearman 0.632 vs 0.364). T3 honest-negative ([riir-ai Bench 990](../riir-ai/.benchmarks/990_issue948_t3_bandit_reshape_goat.md)): reshape carries +31.1% regret vs shipped `DEFAULT_BANDIT_DECAY = 0.7`, ships nowhere; features stay opt-in.

## Issue 917 (2026-10-03 → closed 2026-10-19) — EB-Sampler-class entropy-bounded commitment (D2F/DDTree/Drafter): CLOSED, stays opt-in (refs: Bench 917, Bench 645, Plan 437)
`katgpt-core/src/entropy_bounded_commit.rs` ([Bench 917](.benchmarks/917_entropy_bounded_commit_goat.md)) wired into DDTree/DFlash/D2F (`eb_gamma`, disarmed default); lane A/B riir-train Bench 645: EB 16/16 at 8.00 NFE vs fixed τ stuck at 16.00 (weak-checkpoint policy read). Metal `tanh` NaN fix riir-infer `2f65031`. Re-open for promotion: a checkpoint whose committed confidence separates (plan-410 T3 / Plan 437 Phase 4). Also: `44ca3cb`, `34e462835`, `c1f48627`, `18dd21f6`, `65a5443c`.

## Issue 944 (2026-10-16 → closed 2026-10-17) — one ULP metric + ApproxContract (the ink-lang Research 475 consolidation): CLOSED — LANDED (`7da012f55`)
`katgpt_types::approx`, deliberately UNGATED (green-zero law): `ulp_distance` fails closed on non-finite, signed zeros share one position; `ApproxContract` refuses an empty sweep. Migrated bench_844 G1a, `simd/activations.rs` tests, bench_871; gates unchanged.
Full text in git history.

## Issue 940 (2026-10-16 → closed 2026-10-16) — float reduction-order + tie-band determinism audit (Research 621): CLOSED, audit + 11 fix units LANDED (refs: Bench 939)
Law (AGENTS.md "Determinism law"): a synced f32 reduction or pick pins sequential fold order and a strict first/last-index tie rule, never a SIMD-lane kernel, tolerance band, or HashMap order. 24 sites audited; fixes `b66056fcc`..`23a04077c`; record `.docs/10_audits/float_reduction_order_tie_band_determinism_audit.md` (all hashes). Open: x86_64 matrix re-run; `simd_fused_sub_scale_inplace` arm split. Also: `bb0ffb339`, `bef1f0f2f`, `052f7e732`, `0419d5e52`, `5b4f3fdf7`, `fa45702f5`, `4fde9c260`, `4e3ad9a84`, `4ac43fba7`.

## Issue 943 (2026-10-15 → closed 2026-10-16) — issue-level claim lease: CLOSED, all four deliverables LANDED
Convention: append `**Claimed:** <session>, <epoch>, expires <ISO-UTC>` under Status and push before implementing (48 h expiry; the push is the arbiter); instrument `scripts/claim_lease_check.py` `35ef26420` (WARN never block, exit 1 only when unreadable). Deferred v2 (semantic term-overlap) unblocks only on a genuinely semantic fixture. Also: `101a6157`, `dd6f4e4d5`.

## Issue 938 (2026-10-13 → closed 2026-10-13) — lattice_memory 3D axis remedy + measured-erosion capacity gate: CLOSED, T1 LANDED, T2 LANDED + RECORDED NEGATIVE at G2 (refs: Bench 938, Bench 919)
`f5e088925`: const-generic axes + opt-in `lattice_memory_3d` (bench 919 re-run digit-identical); G1/G5/G6/G4 PASS but G2 FAIL (7379 ns vs PKM 5171 ns, 0.70×, 27 vs 9 taps). Re-open lever: the 2-tap kernel (T3.2, deferred); records [`.benchmarks/938_lattice_3d_axis_goat.md`](.benchmarks/938_lattice_3d_axis_goat.md) + Bench 919 rider.

## Issue 936 (2026-10-13 → closed 2026-10-13) — decode-scoped spin-barrier pool for row-parallel matvecs: CLOSED, PROMOTED BOTH LANES
T1–T3 `bb3b24f2e`, `65574c5d9`, `9c4f7f9dd`; downstream riir-infer `27a4da7` (Bonsai-2-27B CPU decode ~100 → ~72 ms/token); T4 off-macOS default-on at ≥ 8 logical CPUs `cbaeac926` (win 0.85–0.90× at every grid point); T5 Metal hooked lane `bdc0dd0` stays a fallback. `KATGPT_SPIN_POOL_WORKERS` overrides everywhere; smaller hosts unmeasured, keep rayon.

## Issue 933 (2026-10-11 → closed 2026-10-13) — attn_res decode online-merge + fixed-query modelless probe: CLOSED, T4 GREEN-candidate (refs: Bench 937, Research 619, Bench 882)
T2/T3/T5 `12e031cff` (Bench 937, bit-identical, 9–31% faster); T4 `ca35f9ca9` `apply_attn_res_depth_profile` (opt-in): λ=∞ bitwise stock, λ=4 Δppl −0.65%, λ=2 cliff +21.6% (riir-infer Bench 882); T1 declined on analysis, promotion owner-gated. Fallout fixed 2026-10-15: `2de11d40a`, riir-ai `7e7fb2e37`, riir-train `5db202b2`. Also: `a9f5b0c`.

## Issue 935 (2026-10-13 → closed 2026-10-13) — Q2_0_g128 ternary matvec compute-bound Bonsai-2-27B CPU decode: CLOSED, ALL TASKS DONE (refs: Bench 877)
T1 chunk-cap 32 + `0c5ed0fe7` (tg 1.96→2.46 tok/s); T2/T3 `ternary_group_q8_act` int8 SDOT kernel PROMOTED in riir-infer (Bench 877, 0.319/0.326× wall); T4 AVX2 port `2522dc2a9` bit-identical; native 4090 q8 = 0.255–0.336× the f32 kernel.

## Issue 934 (2026-10-13 → closed 2026-10-13) — divisive `evolve_belief` saturates ≥ 6/8 dims for per-tick never-reset hosts: CLOSED, verdict (c) RECORDED-INTENDED
Bounded-episode kernel: every production host is bounded or bypasses it; caveat landed on `ReconstructionState::evolve_belief` (closing commit) + pointers at three entry points (riir-ai `d16c911a4`); probe `56ad37c4c` pins the premise. T2 (evidence-retention knob) not built — zero consumers chose windowing.

## Issue 932 (2026-10-12 → closed 2026-10-13) — belief-views multi-scale temporal retrieval (Research 619 MSAR time-depth transpose): CLOSED NEGATIVE at T3 — "single-stream belief stays" (refs: Issue 934)
Probe `56ad37c4c`: divisive kernel has no self-dynamics and 96.9% channel-ticks clamp (views over a constant are dead); the additive kernel is exactly invertible (nothing to recover; a multi-α EMA bank is its analogue). T2/T4–T7 not run; saturation finding → Issue 934.
Full text in git history.

## Issue 930 (2026-10-10 → closed 2026-10-12) — CMM sync-relation-surprise primitive (SyncBank, arXiv:2610.07907): CLOSED — PROMOTED TO DEFAULT (refs: riir-ai Issue 1060)
G1b real-fixture PASS (δ_surprise 23/23 vs value-surprise 0/23), G2 D=8 observe 54.8 ns, G4 zero-alloc. Promotion `605bc3d2b` + riir-ai consumer half `9a1137859` (engine `sync_relation_gate` default-on; w_sync stays 0.0, follow-ups riir-ai Issue 1060).

## Issue 931 (2026-10-12 → closed 2026-10-12) — the "symmetric_eig QL divergence" was two basis_split defects manufacturing ±inf into the eigensolve: CLOSED — FIXED `be9b2cbd2` (refs: Bench 980)
Root cause: ZCA whitener scaled eigvec ROWS (should be columns) and the whitened-moment product aliased its buffer; fixed with true W = V Λ⁻¹ᐟ²Vᵀ + three-buffer product + 3 regression tests. GOAT G1/G4 PASS, G2 2.081 ms; `symmetric_eig` itself never defective.
Full text in git history. Also: `37b029ae7`.

## Issue 928 (2026-10-09 → closed 2026-10-09) — cross-repo drift-sweep debt: mmorpg-std registration census + 4-wave repair: CLOSED — console/locale/instrument sweeps ALL GREEN family-wide (file removed per noise-reduction)

Census `c007cf543`; four waves closed family-wide: riir-shader `1f2a195`, riir-refine `c126f441`, riir-train `45fc7799`, riir-reflex `00b4ee1`, mmorpg-remake `b69ee61`.
80 consoles + 35 locale sites repaired.

## Issue 922 (2026-10-07 → closed 2026-10-07) — loop-straightness monitor family, the DEC-native stalemate signal (LiFT modelless residue): CLOSED — primitive half landed, GOAT ALL PASS (file removed per noise-reduction)

Landed katgpt-dec `loop_straightness` (path_action, action_efficiency eta); Bench 922 GOAT all pass.
G2 38.7 ns @ K=8 dim=4; G1 sweep caught the landing's own formula bug.

## Issue 924 (2026-10-07 → closed 2026-10-07) — citation_weight's dialects are case-sensitive; lowercase `plan N` prose is invisible to duplicate adjudication: CLOSED — both instruments repaired, oracle confirmed (file removed per noise-reduction)

Fix `b98c340dc`: citation_re() scoped case-insensitive over long-form prefixes; issue_citation_gate got the same fix.
Scanned 475 to 476 citations.

## Issue 923 (2026-10-07 → closed 2026-10-07) — escalation_guard, the shared serving-escalation guard primitive (riir-refine Plan 202 R1): CLOSED — all tasks landed, cross-recorded (file removed per noise-reduction)

Landed `6118539c7`: katgpt-core `escalation_guard` (RollingRateLatch, demote_only_decode); Bench 923: 1.74 ns/observe, 0 allocs.
Consumer halves in riir-refine Plan 202 R1.

## Issue 921 (2026-10-07 → closed 2026-10-07) — citation oracle two-lane self-reference blind spot: CLOSED — Arm B landed, corpus repaired, sweep green (file removed per noise-reduction)

Arm B landed `3249672d1` (two-lane gap via .highwater_local); riir-infer corpus repair `f0191e3` + `71c8eed`.
IN-LOCAL-RANGE 9 to 0.

## Issue 919 (2026-10-06 → closed 2026-10-07) — spike census + delimiter-sink PoC: CLOSED — census channel key REFUTED; measured-diagonal KV exemption + delimiter folding both NO-GO (file removed per noise-reduction)

Three verdicts, nothing promoted: T1 census `ff2f40e64`, T2 channel screen REFUTED `eccb13b9c` (P@4 = 0), T3 KV exemption NO-GO `0952590e1`.
Delimiter folding also NO-GO.

## Issue 906 (2026-10-05) — owner-gate pickup CLOSED: E12 Gemma base-model check RETIRED (option b); E13 rust-version pin scoped to publish=false only (file removed per noise-reduction)

E13: rust-version removed from 8 crates.io manifests (landing `880619731` over-scoped), kept on 25 publish=false.
E12 retired on standing negative (12/12 harmful recirc cells).

## Issue 918 (2026-10-05) — posterior (truncated-Gumbel) inverse sampler, max-first: CLOSED (file removed per noise-reduction)

`keyed_posterior_gumbel_noise` in default-on ac_prefix, `9ad5e21ce`-era lane; Bench 918 all gates pass (G2 2.08x, 0 allocs).
Consumer: riir-train Plan 437.

## Issue 916 (2026-10-03 → closed 2026-10-03) — two_fidelity_bai G2 cost debt: CLOSED — δ-correct baseline (a) + lazy-discharge resolver (b) (file removed per noise-reduction)

(a) LUCB-MCTS/UGapE baseline `3aa27c149`, Bench 615 GOAT PASS; (b) opt-in `lazy_discharge` `ca9fb1617`, 236-1117x below v1.

## Issue 915 (2026-10-02 → closed 2026-10-03) — two_fidelity_bai certified-interval invalidity: CLOSED — root cause was the BENCH FIXTURE, not the module (file removed per noise-reduction)

Root cause was the bench fixture's slow oracle violating MinimaxSpace; fixed, re-arm 8/8 certified.
Next finding filed as Issue 916.

## Issue 914 (2026-10-01 → closed 2026-10-02) — Pseudo-head mixing runtime (IHA distill, Research 600): CLOSED NEGATIVE before any implementation (file removed per noise-reduction)

Killed by riir-train Issue 606 evidence: Bench 621 (`e6b94720`) arm 5 catastrophic on both tasks.
No trained-with-mixing consumer exists.

## Issue 913 (2026-10-01) — Grouped-evidence noise-weighting primitives (riir-train Research 463, EasyPPO modelless half): CLOSED (T1–T4 landed opt-in; file removed per noise-reduction)

Four primitives in `grouped_evidence.rs` behind `grouped_evidence_weighting`, `9ad5e21ce`, Bench 905; T3 coverage 0.883 at nominal 0.95.
Consumer riir-clippy Issue 139 (`e5b4d56d`).

## Issue 912 (2026-10-01) — Dirichlet-distribution primitives: sampler repair + exact explore-dial sampling + Dirichlet-EMA (Research 596): CLOSED (T1–T5 landed opt-in; file removed per noise-reduction)

T1 `7745cfb9c` sampler repair; T2-T5 `9b98ee3dc` (Bench 904) dirichlet_dist.rs, thinning 183 ns @ N=8, DirichletEma.

## Plan 612 (2026-09-30) — PISA pyramid Top-K + LSE block selection: CLOSED with a G2 iso-quality NEGATIVE (latency slope CONFIRMED; two Phase-1 defects caught by the gate's pins, fixed with regressions)

Bench 612: pyramid_lse -0.133 Recall@8 at L>=32K, pyramid_topk stays opt-in; latency slope 1.07 vs 1.99.
Gate caught two Phase-1 defects before any number was quoted.

## Issue 898 (2026-09-30) — KL effective depth exit calibration for the looped runtime: CLOSED (instrument landed, G1 PASS on all three fixtures; NO Config default justified — calibrated exits are checkpoint-dependent; the contingent BO arm deferred with its unblock recorded here)

`loop_depth_probe` `aa3a7d382` (Bench 899), G1 holdout PASS; hand-tuned defaults stand.
BO arm blocked on riir-train `.plans/421` Phase 4 (`9560ce0a3`).

## Issue 911 (2026-09-30) — ties stopped at their source: the resolution-aware `w` floor + the zero-tolerance AUC guard: CLOSED (verdict round 2; the SE tolerance retired, the "preserved by construction" docs made f32-honest; companion reflex promotion landed in the same arc)

`resolution_w_floor` (2-ulp) + zero-tolerance AUC guard; clamp cost <= ~1e-5.
reflex `--gate-fit-calibrated` promoted default.

## Issue 910 (2026-09-30) — the Platt solver needs Lin–Lin–Weng, not a candidate fallback as the primary repair: CLOSED (LLW solve + the AUC ranking guard; the round-1 review's reference optima reproduced EXACTLY; held-out floors + a 48-cell property sweep pin the behavior)

`solve_smoothed_mle` is LLW form (Armijo backtracking); f64 reference reproduces production optima exactly.
Benches 807 4/4 + 808 GOAT PASS; COMMITMENT_VERSION 1 to 2.

## Issue 909 (2026-09-30) — `sigmoid_calibration` narrow-window degenerate stall + f32 tie-collapse: CLOSED (three-candidate loss-argmin fallback + output-side saturation guard; the audit refuted the early-break theory; reflex Issue 056's AUC regression confirmed fixed end-to-end)

Three-candidate loss-argmin + `window_keeps_resolution` guard; Bench 808 re-run PASS.
Early-break theory corrected by Issue 910.

## Issue 908 (2026-09-29) — Plan 612 T2.1 FA-layer Q/K capture lane: CLOSED (qwen3.8-27B captured at all four lengths; Bonsai PRIMARY a documented loader blocker; riir-infer `6cb354d`+`836d28e`)

Qwen3.8-27B Q/K captured at four lengths; 50 fixture bins (~65 MB) in pyramid_612; riir-infer `6cb354d` + `836d28e`.
Bonsai blocked: load_weights_gpu refuses Q2_0.

## Issue 907 (2026-09-29) — KVarN V-row bit arms are not a pure bit ladder on real rows: CLOSED (cache-level reproduction + crossed-config attribution on REAL captured rows — the 3-bit var-norm arm is the defect site; consumer non-interpolation rule in kvarn docs; commit `2c93727be`)

Commit `2c93727be`; Bench 903: b2<b4<b3 inversion reproduces on real rows, 3-bit var-norm arm is the defect site.
Rule: never interpolate V-row quality across KVarN bit arms.

## Issue 904 (2026-09-28) — `fit_woodbury` f32 sample-Gram Cholesky panic bypassed `tick_karc`'s warn-and-keep: CLOSED (fit paths degrade to `FitError::Singular`; commit `b8913aaa5`)

Commit `b8913aaa5`: try_cholesky_f32 / try_ridge_solve_woodbury_f32 return Result; fit_woodbury maps to FitError::Singular = 2.
Found by riir-ai Proposal 048 T8 GOAT.

## Issue 903 (2026-09-27) — `row_logit_floor` promotion lane — all four boxes PASS (Bench 902); the model-bound G1 was closed by riir-infer Bench 003; the `ForwardContext.logit_floor` default flip stays the owner act: CLOSED (staged, not deferred; commits `fdca94d7a` + `93740fe21`)

Commits `fdca94d7a` + `93740fe21`; Bench 902 all four boxes PASS, model-bound G1 closed by riir-infer Bench 003.
Default flip stays a two-part owner act.

## Issue 902 (2026-09-26) — md-only contract repos can never pass `len_derived`/`shared_temp_path` (the delegated `.rs` floor demanded non-zero): CLOSED (measured zero-row acceptance; commit `26ba6afdd`)

Commit `26ba6afdd`: `sweep_population.zero_walk_floor_accepted` accepts a zero row only while tracked_walk measures zero .rs.
Caught riir-reflexer's stale md-only premise.

## Issue 900 (2026-09-26) — issue-717 damping G4 failed at the wider feature combo: the gain_cost_halt probe buffers allocated unconditionally per call: CLOSED (lazy-sized; the measured region is combo-stable; commit `e272057be`)

Commit `e272057be`: probe scratch Vecs now lazily sized (was 16 allocs / 1024 B over 8 runs).
Static sibling hunt found zero second instances.

## Issue 899 (2026-09-26) — second-moment, null-normalized drift alignment (the Plan 610 redesign): CLOSED (negative on 2 of 6 bars; became the default summary inside opt-in `arm_drift_alignment`; no promotion)

`SecondMomentDrift` `3485ec59e`, Bench 901 is the default summary in opt-in `arm_drift_alignment`; held-out 0.766 FAIL, G4 2.07x FAIL.
New bar: loop soundness in both reward directions.

## Issue 895 (2026-09-25) — guided width rollouts on the belief host (GRAM re-distill, Research 590): CLOSED (T1–T7 + T9 landed opt-in; G1 FAILED, demote TRIGGERED, no promotion; T8 handed to riir-ai Issue 1008)

`a4421939f`/`ae7b13320`, Bench 898: MULTI +0.117, SINGLE -0.188, G1 FAILED, guided table off forever.
G2 14.9 us/decision; T8 to riir-ai Issue 1008.

## Issue 897 (2026-09-25) — katgpt-kv's KVarN `static_cal_tables` branches were gated on an undeclared feature and named a missing module: CLOSED (deleted, not wired; `unexpected_cfgs` allow removed; a second instance, `memory_soup_dtree`, restored)

Deleted dead static_cal_tables branches (dead since Issue-015 extraction `b61a34f7b`); `f3e3a4f56` removed unexpected_cfgs allow.
Surfaced `memory_soup_dtree`, restored opt-in.

## Issue 896 (2026-09-25) — KVarN's raw tile buffer was shared across layers, and the in-progress tile dequantized to zeros (2-bit keys panicked): CLOSED (fixed under `kvarn`; layer-major bit-identical; no consumer's published quality figure carried it)

Fix `62fd22b5f`: one raw tile per layer (~1 to ~27 MB); layer-major oracle 960 cases / 10,427,200 elements, 0 differing bits.
Bench 894 GOAT unchanged.

## Issue 883 (2026-09-25) — fitted token-value tables (K=V+ retrofit, mean-removed V quant, V-cache halving): CLOSED (P0–P4 landed opt-in; two primitive-level G2 bars FAILED and are recorded; the model-bound half is riir-infer Issue 013)

P0-P3 `0b768e95d`, Bench 895; promoted default 2026-10-05 via riir-infer `fe75497` (Bench 017: 1.050x/1.123x @4097).
P1 and P2 demoted on Bench 011/012 negatives.

## Issue 894 (2026-09-25) — KVarN dequant loops were scalar (bounds-checked indexing); rewritten as bit-identical zips: CLOSED (GOAT PASS, ships under `kvarn`)

`bf7d37244`: bit-identical zip/as_chunks rewrite, 960 cases / 10,407,928 elements, 0 differing bits.
G2 value 4-bit 2.46x faster; 883 P1 G2 +13% FAIL recorded.

## Issue 882 (2026-09-25) — differential anchor scoring (common-mode rejection on score surfaces we own): CLOSED (P0–P4 landed, all opt-in; promotion owed to consumers)

P0 `differential_anchor` (Bench 886, lambda*=0.55), P1 attention_snr, P2 row_logit_floor, P3 differential_kv_eviction (Bench 894), P4 riders (Bench 897).
Model-bound halves in riir-infer Issues 011/012.

## Issue 886 (2026-09-25) — activation-diagonal weight-quant fitting (AWQ/imatrix-class substrate): CLOSED (P0 + P1 landed opt-in incl. the model-bound half; P2 deferred)

P0 `0fb2254d9` (Bench 896) + P1 act_aware_fit; riir-infer Issue 014 / Bench 007: born-ternary negative, dense-parent -34.6%.
P2 deferred to a PTQ-of-dense consumer.

## Issue 887 (2026-09-25) — `ladder_gate` streak-gated advancement + corrective backtracking FSM: CLOSED (GOAT PASS, stays opt-in)

`ba7fb89ba` (Research 589, arXiv:2609.19717): streak-gated advance, shallowest-failure retreat; Bench 891 G1 17/17, 0.8-1.2 ns/eval, G4 0.
No production consumer.

## Issue 885 (2026-09-25) — `laya-tetris-v3` real-hard-drop lane (Issue 884 path B): CLOSED (every lane landed and deployed)

`1a05a9764` DropRule v2/v3; reflex `ca1483c`+`a56d850`; reflex-site `6116e70`+`2e99eca` deployed, parity 809/809.

## Issue 878 (2026-09-24) — tetris_sim fidelity boundary: RECORD RELOCATED (2026-09-25)

Rule (never swap in a guideline Tetris engine; new fidelity = new lane) now at `.docs/06_game_arenas/tetris_sim_fidelity_boundary.md`.

## Issue 873 (2026-09-22) — governed paged-pool primitives from mini-AGI: CLOSED (all three landed, opt-in; consumer work handed off)

Research 581: `pool_admission` `eabd0cb80` (Bench 873), `rate_control` `ee01f1598` (Bench 875), `dying` `650faeac7` (Bench 874); all GOAT opt-in.
Consumer A/B to riir-train Plan 416.

## Issue 884 (2026-09-25) — tetris_sim `hard_drop` tunnels through roofs: CLOSED (fix path A, site-side; corpus untouched)

Path A: live-play filter in reflex-site `c1fcf88` (deployed `31744b04`); hard_drop tunnels 3 of 2660 options; sim and fixture unchanged.

## Issue 880 (2026-09-24) — calibrated-mass router gate, `exact_mass_admit` consumer lane (a): CLOSED (shipped opt-in, G2 FAIL by construction)

`gate_sigmoid_topk_mass_into` (opt-in `calibrated_mass_gate`, Bench 885): |sum m - k| <= 9e-7; G2 fails by construction.
Lesson: a ratio between alternatives does not transfer to their composition.

## Issue 881 (2026-09-24) — the numbering sweep's standing backlog, three repos over their ratchets: CLOSED

T1 riir-ai: 17 walker phantoms (`216defb9b`); T2 riir-shader renames (`3141a0467`); T3 mmorpg-editor one real reset, pin 5 to 6.

## 2026-09-23 — the owner-gates menu v2 executed: schedules re-armed (row 5), pipefail residue closed (4e), toolchain batch-pin (4f), and the opt-in verdicts recorded (4a/4b/4c/4d)

Schedules re-armed; pipefail residue closed (riir-neuron-db `c5c11b5a273e`); toolchain batch-pin in 5 repos (`8c7755b3fdbb`, `c47227e06fcb`, `d0c917f1eb60`, `ee8b6c2bee6c`, `d54fbe8ebf32`).
Verdicts: certified_frontier promote-with-consumer, gw_alignment NO, hint_regret opt-in.

## 2026-09-23 — Issue 877 CLOSED (merge `b701cf564`): the main↔develop sync — origin/main merged into develop with `-s ours`, zero content delta, ancestry restored

Merge `b701cf564` (-s ours), zero content delta, pushed atomically to main.
Lesson: merge-tree hashes are spelling-bound; quote the file set.

## 2026-09-23 — Issue 867 CLOSED (+ the issue): the non-hidden-state canonical-AST construction — G5 returned NO attributable signal; instrument-broken, not claim-refuted

T1 `65b199b0` + T2 `67884461` in katgpt-canon; G5 (riir-train Bench 605) PRIMARY +0.50..0.55 but shuffle null alone +0.41..0.44.
Instrument broken, not claim refuted.

## 2026-09-23 — Issue 875 T3 CLOSED (+ the issue): time-annealed sampling ranges + the closed-form truncation predicate (Bench 883)

`TimeAnnealRange` + truncation predicate eps=((T-t_cut)/(T-t_min))^2; Bench 883, cross-repo on riir-train C9 toy: +9.0% W1 for 9.37% mass dropped.

## 2026-09-22 — Plan 607 ACCEPTED + T0a/T4a/T0b landed: the modelless game-decision lane's first three tasks (substrate gate, the laya-Tetris enumerator, the G1-oracle fixture)

T4a `tetris_01_state_enum.rs` (120 states / 2,660 options, 245 sentences, 0 ties); T0b oracle in riir-reflex `e4bf657`.

## 2026-09-22 — Issue 874 closed: G8 re-founded on real claims — the dead speedup gate became a bit-contract pin + a relocated, executing throughput floor (two sessions, one issue)

G8 retired as relative claim: G8a bit-agreement + G8b throughput floor on bench_271 in x86_64 matrix; G7's constant-folded 0ns fixed same day.

## 2026-09-22 — Issue 873 primitive B landed twice in one evening: the twin-duplicate resolution (third of the class)

Origin-first `ee01f1598` won, duplicate reset away. Rule: a handoff naming remaining work is an assignment to every reader; git fetch and check before pushing.

## 2026-09-22 — Issue 871 closed: the `algebraic_*` A/B measured end-to-end — feature-gated `algebraic_dot` ADOPTED (owner verdict a′), the in-crate codegen truth repaired, T6/T7 deferred on-record

`algebraic_dot` adopted opt-in (1.77x-8.8x); `algebraic_div`/`algebraic_rem` banned via `scripts/algebraic_op_ban_gate.py`.

## 2026-09-22 — Issue 872: SIMD bitstream whitespace splitter for `encode_into_pretok` (the bitcannon-class port) — scan 1.60×/1.69× measured, bit-identity by differential, four live bugs caught by the harness

`fast_bpe/simd_split.rs` scan 1.60x/1.69x (avx2); differential harness caught four live bugs; stays opt-in.

## 2026-09-22 — Issue 870 closed: distance_abstain's rationale-free sigmoid copy → exact_sigmoid delegation, measured 3-ULP envelope, bench_845 GOAT re-run identical

Delegated to `exact_sigmoid` with 3-ULP envelope pin; audit `683d06d8`; bench_845 G1-G5 identical.

## 2026-09-22 — Issue 869 T5: the mini dllm lane goes per-layer honest end-to-end — the gradient check caught a live backward bug the loss-decreases gates never could

Gradient check caught backward bug (`!is_masked[p]` skip valid only at readout layer); fix `last && !is_masked[p]`.

## 2026-09-22 — Issue 869: multi-layer D2F decode + taps at depth — the Issue-865 Bonsai-scale unblock lands; bitcos x86_64-lane clippy debt repaired in passing

`forward_block_causal_with` + `set_probe_tap_layers` land the multi-layer D2F unblock; `micro_dllm_text()` indexes layers[0] only (T5 migrates).

## 2026-09-21 — Issue 864 closed: BITCOS tier ships opt-in — footprint PASS, latency honestly LOSES on this host (Bench 846)

`bitcos` footprint PASS above z=0.375, latency G2b(a) FAIL on the 13700K, so opt-in (Bench 846); two codec bugs caught pre-timing.

## 2026-09-22 — Issue 868 closed NEGATIVE: engram-fused PUCT G5 FAIL — the evidence gate worked, and that is why nothing happened (Bench 848)

`engram_puct` G5 FAIL 48.1% h2h (Plan 605, Wilson lower 44.8%); G1/G4/G6 PASS; re-open on transposition-dense domain.

## 2026-09-21 — Issue 858 closed: g8's arch-conditional bar gets its aarch64 executing lane (PERF_ROWS)

Arch confirmed, cache regression refuted (13/13 x86_64 PASS); dual pin `G8_BAR` + `PERF_ROWS` row kind in `scripts/test_gate.sh`.

## 2026-09-21 — the x86_64 execution matrix caught a day-old test that had never executed on x86_64: the ordered-dot anti-dedup pin was crafted at NEON's vector width

`ordered_dot_differs_from_simd_dot` (`5458dd69`) red on x86_64: len-4 pin below AVX2 floor; recrafted at len 16, rerun 7/7.

## 2026-09-21 — the first full-gate run since 09-16 caught the Issue-860 landing RED: 8 `-D`-list errors in the opt-in feature's test code, invisible to every default-feature lane

Layer 3: 8 `-D` errors in `successor_density_critic.rs` test code (opt-in feature, all-features only); repaired, 1120s warm.

## 2026-09-20 — the x86_64 execution matrix's first full run since 09-16 (354 commits of drift): 11,344 assertions PASSED, and one more load-flipped bar caught by execution

11,344 assertions PASSED; `bench_105_gdn2_goat` goat_6 PASSED-ALONE (0.306 vs 0.30); fixed via `best_of_arms` in `tests/common/ab_timing.rs`.

## 2026-09-20 — Issue 861 CLOSED: the ugc_alloc_check Windows G4 alloc was a per-call env read — and the issue's own isolation table was wrong

Per-call `std::env::var("UGC_DEBUG")` allocated on Windows; fixed with `OnceLock<bool>` caching, G4 0 allocations.

## 2026-09-20 — Issue 859 CLOSED: Jev structured reads — POC GOAT + 4090 reference + T5 policy arm measured; promotion declined on layer posture (evidence-banked)

`structured_read[_into]` opt-in (Research 574, Bench 816 GOAT, Bench 817 T5); agreement bars do not beat single-read confidence; stays opt-in.

## 2026-09-19 — the open-issue backlog is cleared by owner call (12 files removed; triggers recorded here)

Every open issue adjudicated in one owner session; 12 files removed, reopen triggers recorded; no number reused.

## Issue 780 — CLOSED as PARKED: OnlineLinearReadout waits on a consumer that measured itself absent (2026-09-19)

Primitive stands but consumer closed NEGATIVE (riir-clippy Issue 107, `5dfa1daff`); reopen triggers recorded.

## Issue 827 — CLOSED: T4 decided by owner call — known-extra repos ARE legitimate oracles; the freshness guards T2/T5 landed are the correct limit (2026-09-19)

T1/T2/T3/T5 landed (`6d084c38`, `7464fc6e`, `3948f0e2`): ORACLE-STALE bucket, fetch-age advisory; T4 status quo (hazard was freshness).

## Issue 833 — CLOSED: the class is measured, the executed backlog is 3 of 38, and the residue is routed (2026-09-19)

T3 resolvers (`381f01f7`, `e56e6773`, `1b7756c3`, `71d97908`); T2 executed 38 GATES rows, 3 candidates; spawned Issues 855/856; no verdict half.

## Issue 834 — CLOSED: census shipped, the count reframed as a sampling population, and the shared-crate question is decided NO (2026-09-19)

T1 shipped `scripts/sequential_ab_timing_audit.py` (`8045fae9`); T3: `ab_timing.rs` stays `#[path]`-included, no shared crate.

## Issue 835 — CLOSED: T4 decided by owner call — the path dep is the workspace convention; publishing is contrary to Research 003 (2026-09-19)

T1 `cross_repo_path_dep_gate.py` (`5b09c3f4`), green over 311 deps / 183 manifests; riir-llm keeps its path dep.

## Issue 839 — CLOSED: kron_tile 4/4 GOAT; T7 DECLINED on measurement (2026-09-19)

kron_tile 4/4 GOAT (`a623d7d4`, Bench 839, opt-in); T7 declined: Bench 843 ternary/f32 1.56x slower at w=32.

## Issue 841 — CLOSED as lead-backlog dissolved: 7 rows landed, the remaining leads stay at their research-note homes (2026-09-19)

Landed `.kpt` archive POC (Bench 841), `legal_token_set` default-on (20.6-22.5x), `kv_sink_window` 5/5 GOAT, calibration staleness (`2057ac3b`); leads at Research 568/570/571.

## Issue 852 — CLOSED as PARKED: the τ(t) P_e-LUT POC waits on a D2F model consumer (2026-09-19)

Modelless half landable but G2 needs a D2F model harness that does not exist; reopen on real D2F lane or riir-train Issue 563.

## Issue 853 — CLOSED as PARKED: the autoguidance POC waits on its measurement arms (2026-09-19)

Arm A needs a DDTree acceptance harness; Arm B is riir-train Issue 563's free-rider; prior art Research 572.

## Issue 854 — CLOSED: the wedge is diagnosed, the repair scoped, and T3 stays trigger-gated by design (2026-09-19)

Landed `dded36d8`, `65bf2944`, `d8b55a34`, `c83f0f84`: SLOW-vs-WEDGED recipe, census, external per-module timeout; T3 trigger-gated.

## Issue 855 — CLOSED: every task resolved; the guard gate + ratchet sweep both shipped (2026-09-19)

7 of 34 timed regions vanished, all repaired; `timed_region_guard_gate.py` (`196a4cda`); riir-ai `3712d51b6`; sweep `72ee0f5b`.

## Issue 857 — CLOSED as PULL-GATED: the corpus builds when riir-ai 882's consumer fires, not before (2026-09-19)

Boundary answered (`51291548`): corpus/harness = riir-train, canary = riir-ai Issue 882 T2, scorer here; pull-gated on riir-ai 882 T-Pull-1.

## Issue 843 — CLOSED: the plasma_path ternary dense matvec loses below L3 on every served shape; T4 resolved as per-shape dispatch (2026-09-19)

Ternary matvec 1.9-3.0x slower when f32 fits L3; per-shape `simd_matvec_plasma_dispatch` GOAT GREEN; `plasma_path` stays default-on (Bench 843).

## Issue 831 — CLOSED: bench_171 P3 reclassified as instrument-health + mechanism by owner call (2026-09-19)

P3 now gates instrument health + exact call count (13,824 vs 41,472); the >=30% latency assert removed, not lowered.

## Issue 847 — CLOSED: `simd_lut_dequant`'s AVX2 kernels compiled to NOTHING on every ordinary x86_64 build — and the bf16 sweep that followed was right for one kernel of three (2026-09-19)

Runtime `simd_level()` replaced compile-time avx2 gate (1.7x, 4.4-5.6x, RNE 2.4-2.5x); `shipped_target_feature_gate.py` walls it.

## Issue 850 — CLOSED: the UNVERIFIED-upstream guard challenged only ONE of `behind_origin`'s two silent readings — and then PRINTED a false statement about the one it gained (2026-09-19)

Guard gap repaired (6 findings, 3 repos); sweep FETCH? NO (250.2s vs 50.2s 8-way); `fetch_contract_repos.py`; COUNTER axis armed.

## Issue 832 — CLOSED: the last fixed shared-temp site is repaired — the non-demo backlog is zero, the ratchet is the wall (2026-09-19)

Final site mmorpg-remake `db68f5e`; siblings riir-ai `9d138531b`, riir-chain `8a3b0f5`, riir-game-sdk `ef66117`, riir-clippy `f5ada0ec`; matrix 11,177 assertions green.

## Issue 844 — CLOSED: the dot-delegation crossover is length 24, per-ISA, measured on BOTH arches — not a backlog (2026-09-19; full record at the 09-19 dated entry below, file removed this commit)

Crossover is length 24 on x86_64, delegation wins at every length >=4 on M3 NEON; full record in the 09-19 dated entry.

## Issue 840 — RESOLVED: two `.research/569` documents landed forty minutes apart and tripped two detectors — the rewrite set was EMPTY, and the attribution lessons became the staged-set rules (2026-09-19)

Neither document was a peer's; rewrite set empty; durable output is the AGENTS.md staged-set attribution rules (`4e82cc489`, `c0995ea4b`).

## Issue 836 — CLOSED: a `git worktree` made the entire head-provenance mechanism silently inert — `.git` answers TWO questions and each spelling was wrong for the other (2026-09-19)

T1 `f6749af5c` (`.is_dir()` -> worktree guard); T2+T4 `c12e96415` delegate to `worktree_state.is_checkout`; riir-ai `9637d09ea`.

## Issue 845 — CLOSED: `channel_aware`'s duplicated dot kernel deleted; T5 measured NEON PARITY — the x86_64 1.8–7.8× penalty does not transfer to aarch64 (2026-09-19)

~200-line duplicate AVX2 arm cfg-off (2.72-7.76x slower) deleted by delegation (`32056164e`); NEON parity 0.98-1.04x.

## Issue 851 — CLOSED: `muon_update` step scale repaired to the canonical √max family (update RMS ≈ 1.0) (2026-09-19)

Fix `1ebe39f61`: scale `1/max` -> `sqrt(max(rows, cols))`; regression pin update RMS in [0.68, 1.12]; Bench 050 unaffected.

## Issue 842 — CLOSED: the alias-mapped sweeps opened a directory that does not exist, and the first real read surfaced a workspace of hidden findings (2026-09-19)

17 of 19 sweeps opened nonexistent dirs; one seam `sweep_population.open_repo` + `repo_alias.real`; hidden findings surfaced.

## Issue 846 — CLOSED: the alias seam has a PROSE half — 44 true CROSS rows, 37 cleared by teaching the qualifier the on-disk spellings, 7 by prose (2026-09-19)

Qualifier taught on-disk spellings (`issue_citation_gate.spelling_aliases()`, leniency only); fixes riir-dao `160f9a1`, riir-kat `51994ee`, riir-neuron-db `3f6cf67`.

## Issue 838 — CLOSED-as-decided: a shell script spawning a NATIVE child is a third encoding seam, and the population is measured at zero live instances, so it is deliberately NOT gated (2026-09-18)

Census (`c9afca9dd`): 43 native-child lines, 2 non-ASCII comments; population zero so not gated; keep native children ASCII.

## Issue 837 — CLOSED: registering a contract repo reds the whole sweep family, and the ONE file a gate checks is not the twenty-one that make them red (2026-09-18)

`riir-llm` registration reddened 19 of 21 sweeps; T2 `scripts/repo_registration_gate.py` + `repo_registration_scope.txt`.

## Issue 825 — CLOSED POSITIVE, after a same-day RETRACTION of its own negative close. Coulomb crowd redistribution ships as `coulomb_flow`; the "negative result" was a bench walker with two defects (2026-09-18)

`coulomb_flow` ships opt-in (Bench 825, G1-G4 PASS); earlier negative was two walker defects; MAE 0.0 vs 0.119; Bench 815 repaired.

## Issue 830 — CLOSED: Issue 829's anchor class one seam deeper — the locale-I/O classifier was anchored to a CALL-NAME SET, and it had repaired one side of a round trip in this repo's own instrument (2026-09-18)

`locale_io_fix.sites()` gains text-mode file-object forms (11 sites); siblings riir-train `15db2c67`, riir-clippy `54b999de`.

## Issue 828 — CLOSED: Issue 823's anchor class, third position — the heading oracle was anchored to a DELIMITER SET, and the biggest unread family is this repo's own house style (2026-09-18)

Em dash added to the delimiter set (56 unread were house style); pricing: 2 of 153 unread novel (98.7% redundant); cp874 mangling = Issue 829.

## Issue 823 — CLOSED: the heading oracle was anchored to a POSITION, and its own blindness meter was anchored to the same one; T5 ANSWERED by Issue 828 T4 (2026-09-18)

`_SELF_HEADING_DATED` repair; IN-LOCAL-RANGE 54 -> 27; the blindness meter failed toward clean; answered by Issue 828 T4.

## Issue 829 — CLOSED: the FILE seam under Issue 778's PIPE seam: 273 text-I/O sites decode with the system locale, and the first one found was making a whole file of arms pass for the wrong reason (2026-09-18)

273 text-I/O sites in 8 repos; `scripts/locale_io_fix.py` + `locale_io_gate.py`; 118 sibling rows (riir-train `39d0b8d4`, riir-clippy `638fa224`, riir-ai `4df109c65`, riir-chain `bebf78a`).

## Issue 824 — CLOSED: the family gate watched the failure it was built for happen beside it (2026-09-17)

Family is 19 not 16 sweeps; repair is the `sweep_advisory_membership_gate.MECHANISMS` registry, pinned per `(mechanism, sweep)`.

## Issue 821 — CLOSED: Issue 815's marker never reached the sweep family: 8 sweeps red on 0 findings, and two live ratchet breaches sat behind them (2026-09-17)

`sweep_population.pin_row_exempt(name)` wired into 16 sweeps; two hidden riir-train breaches surfaced.

## Issue 820 — CLOSED: the numbering sweep is blind to Issue 795's class, so 15 repos read `dup=0` over 113 collisions (2026-09-17)

183 historical collisions over 16 repos (113 hidden); `max_hist` ratchet + `min_numbers` floor; 819 dual-allocation kept by sigmoid lane.

## Issue 822 (2026-09-18) — CLOSED. An UNCOMMITTED row was counted into a RATCHET; all 19 sweeps adjudicate against HEAD now, and the mechanism is GATED

`worktree_state.py` head_delta/head_overlay/head_tree; verdict in row KEY, floors are pins; `head-provenance` MECHANISMS row.

## Issue 819 (2026-09-17) — CLOSED. The x86_64 arm was LINTED by nothing; the finding is not the 30, it is the sibling

30 `unsafe_op_in_unsafe_fn` in AVX2 arm of `channel_aware.rs`; T3 `full_gate.sh` Layer 2c; 819 dual-held, pinned in `number_collisions_expected.txt`.

## Issue 819, second holder (2026-09-17) — the sigmoid prior-logit lane KEPT the number; RESOLVED (file removed)

Sigmoid prior-logit lane kept 819 (7 of 10 inbound); Bench 813 G1-G4 PASS; two opt-in features (Research 566).

## Issue 815 (2026-09-17) — CLOSED by its own criterion: the box is green. Option 2 landed as `DOCS_GATE_KNOWN_EXTRA`, and options 1 and 3 remain the owner's

`DOCS_GATE_KNOWN_EXTRA` mirrors PARTIAL_CLONE (names only, reds both ways); `skill_repo_set_gate.known_extra_state`; options 1 and 3 remain owner's.

## Issue 808 (2026-09-17) — CLOSED: T1 landed option 2, the AVX2 `argtopk` dispatch narrowed to k ≤ 4 on x86_64; the measured loss is GONE and the wins are kept

`AVX2_ARGTOPK_K_MAX = 4` on x86_64: late_peak k=8 0.41-0.72x -> 0.98-0.99x; k=2 5.11x, k=1 6.73x kept.

## Issue 806 (2026-09-17) — CLOSED: T8 was the last open task and it was entirely Issue 808's T1

T6/T7 closed 2026-09-16 (Bench 806 Addenda); T8 was Issue 808's T1; matrix stays a workstation verdict.

## Issue 818 CLOSED (2026-09-17) — the four no-default `--all-targets` breaks gated both halves; bench_412's green-zero row found in the same sweep

Fix `78a1ac5d7`: whole-file `#![cfg]` + `required-features` rows for four targets; bench_412 green-zero found.

## Issue 808 (2026-09-17) — T4 LANDED: `argtopk` AVX2 dispatch re-measured on six realistic block-score distributions + per-k `N_MIN` crossover (Bench 810)

Six distributions: k<=16 loss survives, deepens on late_peak; k<=4 robust; `N_MIN` distribution-sensitive (Bench 810).

## Issue 817 (2026-09-17) — single-pass AVX2 `argmax` port measured NEGATIVE + reverted; the NEON premise does not transfer (Bench 812)

Single-pass AVX2 argmax a net loss (0.20-0.28x at n>=256); dispatch reverted, kernel deleted; `bench_817_argmax_dispatch_ab.rs` kept (Bench 812).

## Issue 811 CLOSED (2026-09-17) — DBTM confidence-commit anchor rule: PoC PASS → Plan 600 landed end-to-end, promotion EXECUTED via Plan 601

Research 563 -> Plan 600 (`8bd6d7132`, Bench 600) -> Plan 601 promotion: `ConfidenceAnchorConfig::default()` kappa 0.9 + floor.

## riir-ai Issue 964 C2 LANDED (2026-09-16) — `CalibratedActionBridge`: decision-level confidence calibration for the ABSTAIN threshold (Bench 808)

`CalibratedActionBridge` (Bench 808): ECE 0.0220 -> 0.0088; ABSTAIN point 4.4x toward oracle; 0 allocs.

## riir-ai Issue 964 C1 LANDED (2026-09-16) — `clr_calibration`: the CLR verifier becomes the first `sigmoid_calibration` consumer (Bench 807)

`CalibratedVerifier<V>` in katgpt-claim (opt-in, Bench 807): ECE 0.0924 -> 0.0164; identity fast path at (w,c)=(1,0).

## Issue 812 CLOSED (2026-09-16) — the bench_doc_audit BlindRead context split was a TMPDIR-FORM split; the arm now matches paths form-independently

Fix: `root_forms = (str(root), str(root.resolve()))` in `scripts/bench_doc_audit.py` (TMPDIR-form split).

## Issue 810 CLOSED (2026-09-16) — `sigmoid_calibration`: the Platt-style calibrated sigmoid gate lands as a PoC with all four gates green

`SigmoidGateCalibrator` (FIFO, 2-param Newton, BLAKE3 commit); ECE 0.0696 -> 0.0322; consumers filed as riir-ai Issue 964.

## Issue 809 T1+T2 CLOSED (2026-09-16) — the global-RNG census is read; the class is gated; the T3 `Rng::new()` census is deferred with a reason

20 sites / 9 files, one defect fixed; T2 `scripts/global_rng_gate.py`; T3 `6d120abeb`: 147 `Rng::new()` sites pinned.

## Issue 806 T6 CLOSED (2026-09-16, the M3 side) — t698_t5_kv_mean adjudicated arch-dependent with dual pins; kda grad-check floor was below its own noise

aarch64 pin `23d0daab3f087159`, x86_64 `4d0b592740db9358` -> dual pins; kda grad-check floor 5e-4 -> 2e-3.

## Issue 807 (2026-09-16) CLOSED — `lthash`: incremental homomorphic multiset hash, the shared substrate for the Agave-mined commitment/state-hash proposals

`crates/katgpt-core/src/lthash.rs` opt-in (eprint 2019/227); Bench 771: `replace` 31.6 ns vs 33.8 us rebuild ~1069x; awaits consumer.

## First x86_64 execution of the katgpt-core/katgpt-types SIMD suites (2026-09-16) — 15 latent AVX2 bugs caught and fixed; Bench 800's execution-parity caveat resolved NEGATIVE then closed

15 FAILED on first x86_64 `+avx2` run (bf16 RNE dropped `t >> 16`, SSE4.1 gather misuse); all fixed; Bench 800 caveat closed negative.

## Issue 805 (2026-09-16) CLOSED — `numbering_gate.py --help` printed ten "remove the row" lines about a repo it could not read

`--help` read as repo path -> ten false STALE lines; fix `unmeasurable(repo)` exit 2; arm_reach 25 modules / 691 mutants / 465 killed.

## Issue 804 (2026-09-16) CLOSED — 28 instruments crashed when run the way AGENTS.md says to run them; the cross-repo axis is seven repos, not one

console_safe.py (backslashreplace) across 28 callers; console_encoding_gate.py joined CHECKS. Cross-repo 71 undefended in 7 repos vs katgpt-rs 0/72.

## Issue 803 (2026-09-16) CLOSED — the off-macOS partial gate printed the SAME final line as a full pass

Final line of the partial gate now names the partial verdict and unmeasured axes (`3ceb541b`); develop had carried 24 E0560 + 4 lint errors for ten hours.

## Issue 802 (2026-09-16) CLOSED — commitment-gap calibration rig: residue DEAD-BY-DOMINATION at micro scale; stability features (item 3) shipped earlier in the day

Bench 802 G3 FAIL: no-gate one-forward baseline dominates (+3.5 acc at half NFE). Root speculative re-exports StabilityTracker/TOPK_DRIFT_K/N_STABILITY_FEATURES.

## Issue 800 Arm C phase 1 (2026-09-16) — GraphStablePool<T> extracted: the common contract verified across 4 sites (a 4th found in-repo)

`877e06eb2` + Bench 800-C: index-stable slots, LIFO free list; contract shared by 4 sites (radix_prefix, PagedKVCache, riir-gpu arenas, BranchBank).

## Issue 801 (2026-09-16) CLOSED — T4 PoC: composition-quality REFUTED, disagreement-trace CONFIRMED; T5 routing: meld stays opt-in as a contradiction detector, Super-GOAT Q3 blocked-as-refuted, T2 audit stands

riir-ai Bench 932: composition quality REFUTED; lambda disagreement trace (AUC 0.976, precision@8 0.997) shipped opt-in in `katgpt_core::meld`. Research 560 downgraded.

## Issue 800 Arms A+B closed (2026-09-16) — bf16 SIMD G2 FAIL-honest (autovec parity); slot-flip DECLINE (ties mpsc); JSD kernel lands (Issue 802 item 2)

Arm A `f314d5006`: bf16 SIMD 1.00x widen/trunc vs >=4x gate, FAIL-honest opt-in. Arm B slot-flip DECLINE (ties mpsc). `jsd_topk` kernel landed.

## Issue 801 T1–T3 (2026-09-16) — NAP audit + `meld` primitive: the census survives code-level scrutiny; the algebra holds, the quality ladder did NOT transfer (T4 is the sole adjudicator)

`meld` (`43f15f7c8`) bit-exact commutative soft-min, lambda* <= 3.24e-7; Research 560 audit 4 INADMISSIBLE/1 PARTIAL/1 N.A.; paper quality ladder did not reproduce at D=32 (Bench 801).

## Issue 800 Arm A (2026-09-16) — bf16⇄f32 SIMD kernels: G2 FAIL-honest — the pufferlib kernel-shape premise does not exist on M3+rustc

bf16<->f32 NEON/AVX2/scalar kernels RNE bit-exact vs half; G2 FAIL 1.00x (LLVM autovec parity). `bf16_simd` opt-in, AVX2 compile-verified only.

## Issue 799 (2026-09-16) — bevy_ecs 0.15→0.19 bump landed: the arenas are load-bearing evidence infrastructure, bevy_ecs is a schedule-free utility layer

bevy_ecs 0.15->0.19 bump `e0f02ab93` (Events->Messages); Bench 799 G1 byte-identity PASS, full-game harness ~2x slower, documented.

## Issue 798 (2026-09-15) — a tracked landing record claimed a sibling-repo repair that was never committed

Record claimed uncommitted sibling repairs; rule: cite the sibling commit and check it resolves (`b592a213` repeated the defect). T2 behind_origin(), T3 n_assertions().

## riir-train Issue 549 fixed in `490b662e` (2026-09-15, M3 + 4090 session) — avx2_exp_sum_inplace: the one exp kernel missing the n-clamp

riir-train Issue 549 fixed `490b662e`: avx2_exp_sum_inplace lacked n-clamp (exp(-300)=6.9e23 wrapped); new test pins all three paths.

## Issue 779 T1+T2 (2026-09-15, M3 session) resolved — subspace_intervention promoted + the FUNCATTN spectral arm POSITIVE (Bench 766)

`subspace_intervention` opt-in; Bench 766 spectral_pre_rotate POSITIVE: eigen-aligned 0.802 vs random 0.354, above full 0.656.

## Issue 779 T3 (2026-09-16, M3 session) resolved — real-bank affinity: saturated plateau, NO re-pin; three-arm POSITIVE on real tensors (Bench 767)

Bench 767 real gemma-2-2b bank, BLAKE3-identical regeneration; affinity ceiling plateau, no re-pin; top-4 probe-SVD dims = full (1.000) vs random-4 0.146.

## Issue 782 (2026-09-15, M3 session) resolved — slt_sweep: the noise-sweep λ̂ estimator (781 T4), GOAT G1–G4 ALL PASS, promoted default-on

`slt::sweep` v2 (log-log CDF slope) GOAT G1-G4 PASS, promoted default-on (Bench 765); v1 was -28..-37% biased; isolated minima -18..-19% at d>=4.

## Issue 781 (2026-09-15, M3 session) resolved in `580bda30` — slt: the RLCT λ + WBIC selection primitive, GOAT G1–G4 + floor ALL PASS, promoted default-on

`580bda30`: `katgpt_core::slt` six closed-form RLCT/WBIC functions, G1-G4 + floor PASS, default-on (Bench 764); WBIC recovers planted rank 6; UQ margin ~1%.

## Issue 775 (2026-09-14, M3 session) resolved in `3a59abe1` — dual_wave: the PC-ALM dual accumulator + closed-form rate laws (core) + the ballistic DEC wave kernel (dec), GOAT ALL PASS, opt-in

`3a59abe1`: opt-in `dual_wave`, GOAT PASS; reach wave linear (18/97/212 ticks at L=16/64/128) vs heat quadratic; not promoted (zone hierarchies L~4).

## Issue 777 (2026-09-14, M3 session) resolved in `7e2a2638` — modality_additive belief kernel: FLYNN's linear-sensory-integration property distilled, measured, GOAT-passed, promoted same-day

`7e2a2638`: `evolve_belief_additive` exact superposition at 26.8 ns/tick, promoted to katgpt-sense default; PoC refuted two FLYNN specifics.

## Issue 789 (2026-09-14) — a gate whose own failure path is asserted by nothing: CLOSED

Six of twenty CHECKS invoked no arm; added `scripts/check_validation_gate.py`; no sweep half by design (katgpt-rs sole repo with a CHECKS array).

## Issue 788 — the population-predicate registry was hand-maintained, and a careful reading missed two of ten: CLOSED (2026-09-14)

PREDICATES registered 7 of 10; fixed (.exists vs .is_dir, params, coupling); SUBSET_PREDICATES split; discriminator is directory iteration.

## Issue 787 — a census reads the DOCUMENT, so an undocumented instrument is invisible to it: CLOSED (2026-09-14)

Reachability predicate (roots AGENTS.md + docs_gate.sh + workflows); of 9 unreachable, 2 wired, 7 pinned with reasons; sweep is a ratchet; HISTORY.md not a root.

## Issue 786 — the `.len()`-derived binding audit had no verdict half, and the reason it went unnoticed is the finding: CLOSED (2026-09-14)

Ninth instance of the undocumented-instrument class; verdict half added; floors vacuous in 14 of 16 repos; UNRESOLVED 118 of 164 stays unpinned.

## The platform-dead_code class got an instrument — `scripts/platform_dead_code_audit.py`, and it was wrong on its first sweep (2026-09-14, 4090 session)

Audit wrong on first sweep (invented a finding, MOD-REF bucket, vendor arm); two real riir-ai rows fixed. Standing 0 findings, 1 MOD-REF.

## The Windows all-features lane — NEON_U8 platform gate, first specimen of the platform-dead_code class (2026-09-14, 4090 session)

`NEON_U8` ungated but aarch64-only used; fixed `ea4c2873`. Lesson: a `clippy::`-prefixed JSON grep reads false all-clean.

## Post-riir-train-513 develop drift — the 09-12→09-14 touched-rows window audited green on the workstation (2026-09-14, M3 session)

Touched-rows gate over the drift window: 25/25 BUILDS, 0 FAIL, 0 UNSEEN; rows had drifted to 710.

## Issue 774 (2026-09-14, M3 session) resolved in `22e65be4` — the wasm32 surface audit's BY-DEP verdict: the row predicate was dep-blind, closed with a five-canary self-test

`22e65be4`: fourth verdict `by-dep` (non-optional in-repo path deps naming wasm32), never folded into NAMED; standing 26 NAMED/2 BY-DEP/0 UNRESOLVED/1 UNCOVERED.

## Issue 748 (2026-09-14, M3 session) resolved — option (a): all three unwired Lean negative tests now run in their lean_proofs.yml CI jobs (~162s/main push)

Three Lean negative tests wired into lean_proofs.yml (~162s/main push): katgpt-rs `3c97358c`, riir-ai `ecb21f3f7`, riir-neuron-db `4a68575`.

## Issue 773 (2026-09-14, M3 session) resolved — the 772-B2 removal's stale re-export: root lib E0432 under `flashar_consensus,plasma_path`, found by riir-ai's guard through the path dep

Stale root re-export under `flashar_consensus,plasma_path` (E0432) found by riir-ai's guard; fixed `b7fcabd8`, 3-line deletion.

## Issue 771 (2026-09-14, M3 session) resolved — the radix-tree prefix KV cache primitive (RadixAttention index) shipped opt-in; G1–G4 ALL PASS, promotion deferred to the serving lane

`RadixPrefixTree` opt-in, G1-G4 PASS: hit-rate 2.45x flat control, match latency 9.8x; stays opt-in (all lanes single-stream).

## Issue 770 (2026-09-13, M3 session) resolved — the counter walker rebuilt per-commit; the 769 adjudication was partly an instrument artifact (verdict-review round 2)

Counter walker rebuilt per-commit: 15 of 31 resets were phantoms; 27 real resets; Issue-768 verdict stands.

## Issue 769 (2026-09-13, M3 session) resolved — the counter-reset class lands in the numbering sweep; all 31 measured resets adjudicated

numbering_drift_sweep gains `resets` (ratchet) + `unbumped` (report); walker from highwater_contiguity_audit.py, read with Issue 770's correction.

## Issue 768 (2026-09-13, M3 session) resolved — the .highwater ownership witness REFUTED by measurement; highwater_contiguity_audit.py landed

438 gaps + 27 resets over 73 counters: ownership witness REFUTED; contiguous-suffix witness DECLINED; protection stays on the canonical heading.

## The all-features E0252 root-name collision — ooo_audit::AuditScratch aliased (2026-09-13, M3 idle sweep)

Root re-exported `AuditScratch` twice under both opt-ins (E0252); fixed `a0ca7d36` (alias OooAuditScratch at root only).

## The Windows default-features workspace lane — bench_mtp_metal_batch_floor platform gate (2026-09-13, 4090 session)

bench_mtp_metal_batch_floor gets macOS item cfgs on 22 items + not(macos) stub; Windows default workspace lane hit 0 warnings.

## Issue 766 (2026-09-13, 4090 session) resolved — len_derived audit: caller tracer (HALF C) + two instrument defects found and fixed

len_derived caller tracer (HALF C) + brace-matched body fix (22 of 74 false positives); 118 UNRESOLVED floor; witness `e4792a4b` bumps highwater 765->766.

## WeightEpoch — the KV-cache weight-identity epoch (riir-ai Issue 938; Plan 025 contract) (`49f5d245`, 2026-09-13)

`49f5d245`: `LoraAdapter::weight_epoch()` BLAKE3 identity epoch (not a counter); riir-ai consumes at CpuInferenceBackend, refusing mixed-epoch reads.

## Modelless-first mandate — original section (incl. the canonical-failure story)

Parked narrative; live rule in AGENTS.md. AC-Prefix G1 (Plan 313) modelless fix landed bit-identically, `ac_prefix` default-on.

## Modelless-first mandate (the core principle)

Parked copy; live rule in AGENTS.md §Modelless-first mandate.

## Boundary contract — original section

Parked narrative; live pointer in AGENTS.md §Boundary contract.

## Boundary contract — read `BOUNDARY.md` first

Parked copy; live section in AGENTS.md.

## The full gate — original section (narratives)

Parked full-gate narratives; live rule in AGENTS.md §The full gate.

## Docs gate — original section (descriptions + narratives)

Parked docs-gate narratives; live rows in AGENTS.md §Docs gate + drift sweeps.

## cfg-gated targets — original section

Parked cfg-gated narratives; live rule in AGENTS.md §cfg-gated targets.

## required-features rows — original section

Parked required-features narratives; live rule in AGENTS.md §required-features.

## Percentile index — original section (classifier history)

Parked percentile classifier history; live rule in AGENTS.md §percentile.

## Staged-set audit + shared target dir — original sections

Parked staged-set narratives (`b2527521` incident); live rules in AGENTS.md.

## Feature Flag Discipline — rule histories (lossy surface, Report the Floor, Plan 467)

Parked rule histories (lossy-surface, Report the Floor); Plan 467 DualLeoOracle G5 FAIL, closed per riir-ai Research 322.

## Substrate-First Gate — original section

Parked pre-compaction copy; live rule in AGENTS.md §Substrate-First Gate.

## Substrate-First Gate (MANDATORY before implementing)

Parked copy; live section in AGENTS.md.

## Research Workflow — original section

Pointer to `.agents/skills/research/SKILL.md`.

## Repo count — the full original paragraph (drift history)

Count drifted 8, 18, 19 -> 16 (2026-09-04); a matching count is not a checksum. Canonical failure: riir-chain Issues 096 + 097.

## Resolved issue log (verbatim from pre-compaction AGENTS.md)

Pre-compaction resolved-issue log; compacted to one line each under the next heading.

## Issue log (resolved)

Resolved issues 719-792 condensed (e.g. Issue 792 CPU SUPPRESSED, 742 `2ae0d20a`, 739 `87dfa778`, 733 `31bf0012`); full one-liners in git history.

## Issue 744 — HRM-Text second-pass modelless extraction queue: CLOSED as resolved-negative (2026-09-11)

8 candidates closed as resolved-negative: no graduating consumer; re-file when one materializes.

## Issue 745 — Margin-gated verification escalation PoC (TriSpec distill): CLOSED as resolved-split (2026-09-11)

Resolved-split, 9 gates PASS: CASCADE refuted (3-19% false-flag), ACCEPT viable (50.5% invocation cut at 0.25% regression); `margin_gate` opt-in.

## Issue 746 — Looped-Flows modelless extraction candidates: CLOSED, split verdict (2026-09-11)

Row 2 live as opt-in `marginal_rewind` (5.71x over additive at equal budget); row 1 closed, no time-grid consumer.

## Plan 596 — sliceTCA modelless slice-rank decomposition: COMPLETE + PROMOTED (2026-09-12)

`slice_tca` Bench 714 G1-G4 pass, promoted default-on; loss 0.0263 vs 0.4835 for naive floors (18.4x).

## Plan 597 — BMR + EFE-over-models: COMPLETE + PROMOTED (2026-09-12)

`bmr` Bench 715 G1-G4 pass, promoted default-on; |delta| 7.1e-14 vs brute-force oracle, G2 513x.

## 2026-09-12 — the citation gate's first CI run was a blind red (promote `35ac604f`)

First CI run was a blind red (267 commits, exit 2 under floor 15); `issue_citation_gate.py` CI-deferred under `DOCS_GATE_CI=1`; four checks got `paths:` globs.

## Issue 755 — a quoted heading in a fence is not an allocation: CLOSED as resolved (2026-09-12)

Allocation path only delegates to the canonical scanner; `heading_allocated()` excludes fenced headings (0 of 57); unterminated fences fail safe (exit 2).

## Issue 756 — an unterminated fence swallows the rest of its file: CLOSED as resolved (2026-09-12)

19 files / 611 swallowed lines repaired same day; three shapes (missing closer, stray, missing opener).

## Issue 749 — a cross-repo `Issue N` citation rebinds to the WRONG document: CLOSED (2026-09-12)

Resolved by `scripts/issue_citation_gate.py` (`e258fdaa`); 8 rows qualified and revert-probed; 63 shared numbers reported, not gated.

## Issue 751 — the cross-repo citation sweep (18 repos katgpt-rs cannot see): CLOSED as resolved (2026-09-12)

`scripts/citation_drift_sweep.py` (`d8041de5`): 19 repos / 2,939 citations, FP 7/43 = 16%; CROSS backlog worked to 0 same day.

## Issue 752 — a repo name QUALIFIES a citation even when that repo does not own the number: CLOSED as resolved (2026-09-12)

Fix `60bc76aa`: a directory qualifier counts only if that repo allocated the number; 45 of 368 unfollowable; census 0/45 re-rated to 1/45.

## Issue 753 — the citation rules' own COSTS were recorded once and never re-measured: CLOSED as resolved (2026-09-12)

`\d{2,4}` width bound is load-bearing (`\d{1,4}` gives 51 false heads), pinned `max_single_digit = 0`; widening the 40-char alias lead buys 0 repairs.

## Issue 754 — an allocation that exists only as a HEADING is invisible to allocated(): CLOSED as resolved (2026-09-12)

`heading_allocated()` (`8e0ffaa0`) recovers heading-only allocations: 7 numbers recovered, 123 CROSS retired.

## Issue 761 — a Lean theorem can RESTATE its own definition: CLOSED as resolved (2026-09-12)

Four theorems restated their definition in riir-neuron-db (removed `24957a2`); criterion is symbolic equality over leaf constants; CROSS-DEF is not a finding.

## Issue 750 — docs_gate's CHECKS array vs the AGENTS.md table documenting it: CLOSED (2026-09-12)

Drifted (six vs seven predicates); `scripts/docs_gate_checks_sync.py` (`d10202b1`) checks membership both directions plus quantity words; `MIN_ROWS = 10`.

## Issue 760 — mmorpg-remaster joined the workspace but not `scripts/repo_set.txt`: CLOSED as resolved (2026-09-12)

Fixed `bfccffea`; 4090 reds were partial-clone topology; fence sweep caught `.plans/005_layer3_reducer.md:600` (repaired `99064c5`).

## Issue 757 — linking_fold detector Option B (the 50 ms @ n=2×1000 remainder): CLOSED as resolved (2026-09-12)

Single-pass k-NN + certified Gauss pruning: about 31x, G2b 28.28 ms <= 50 ms at n=2x1000; kept opt-in.

## Issue 747 — ASEntmax modelless mining (damping schedule, derived-k, eviction window, incremental entmax): CLOSED (2026-09-12)

Four primitives behind opt-in `asentmax_schedule` (Bench 713); real-model re-gate showed no modelless gain (sigma 0.1409 << 1); stays opt-in.

## Issue 762 — ASEntmax P4 stretch (HoldConcentration, Kamath regime detector, per-head grid, RoPE cutoff): CLOSED (2026-09-14)

T4.1 HoldConcentration + T4.2 `logit_regime` done (Bench 759); `asentmax_schedule` stays opt-in (budget-confounded); T4.3/T4.4 deferred.

## Issue 772 — config-audit first pass over katgpt-rs (7 inert/assert-only knobs + orphan-report layer): CLOSED (2026-09-14)

7 class-A/B and 12 stillborn knobs fixed same day, wire-vs-delete per finding (A1/A2 wired `3c3c52ce`; S1/B2/B3 deleted).

## Issue 777 — an instrument whose population is a FILESYSTEM walk audits code no repo owns: CLOSED (2026-09-14)

Repair: one `scripts/tracked_walk.py` (8-arm self-test); a gitignored nested repo had 1404 `.rs` credited to the outer repo; after: 8,694 tracked `.rs` over 16 repos.

## Issue 778 — `subprocess.run(..., text=True)` decodes with the SYSTEM locale: CLOSED (2026-09-14)

28 sites repaired (`encoding="utf-8", errors="replace"`); `scripts/subprocess_encoding_gate.py` scans the AST; its first run found a 28th site.

## Issue 793 (allocated as 779; renumbered per Issue 791) — the workstation sweeps' partial-clone verdict, one copy: CLOSED (2026-09-14)

Remedy `scripts/sweep_population.py` (UNREGISTERED / UNSEEN / DEFERRED); behind the reds, three live rows fixed (`25b7bf6b`, `c5c30fee`, `96041bf6`).

## Issue 792 (allocated as 776; renumbered per Issue 791) — the docs gate's CPU self-timing printed a well-formed number that measured nothing on Windows: CLOSED (2026-09-14)

Placeholder heading so the number is readable by `heading_allocated`; Windows CPU self-timing measured nothing; full record in the Issue-log entry.

## Issue 790 (2026-09-14) — an arm that exists and RUNS may still reach nothing: CLOSED (2026-09-15)

`scripts/arm_reach_audit.py` + `arm_reach_gate.py`: nine findings in green instruments (796 mutants via bare-dict exec); `--include-all` 55 of 55.

## Issue 791 (2026-09-15) — three numbers allocated twice across a 57-commit divergence: CLOSED

Two sessions allocated 776/779/780; recovery via `removed_candidates()` from `git log -M --diff-filter=D`; all three moved by citation weight.

## Issue 797 (allocated as 796; renumbered — the other session allocated 796 the same hour and pushed first) (2026-09-15) — a sweep reads the WORKTREE, so a finding may exist in NO commit: CLOSED

Last CROSS row was an uncommitted sibling edit's artifact; `scripts/worktree_state.py` wired into all 16 sweeps (advisory); membership gate `sweep_advisory_membership_gate.py`.

## Issue 795 (2026-09-15) — 70 numbering collisions the gate could not see, 9 of them live: CLOSED

70 numbering collisions (9 live) invisible to the gate; two regimes: wall by membership at >= 700, ratchet below; six of nine not renumbered.

## Issue 796 — the allocation-time dual-allocation gate: the FP rate measured, the gate built CLASSIFIED: RESOLVED (2026-09-15)

`dual_allocation_fp_probe.py`: 7202 one-sided pairs green, 39 incidents = 31 TWIN + 8 INDEPENDENT; classified `dual_allocation_gate.py` joined CHECKS.

## Issue 794 (allocated as 780; renumbered per Issue 791) — a wrong address reads as UNDECIDED when its number is in local range: CLOSED (2026-09-14)

New class `MISATTRIBUTED-IN-RANGE` walled at 0 (the check only ran in the CROSS bucket); 19 of 19 locally-allocated rows were false.

## Issue 781 — the heading oracle matches one house STYLE: CLOSED as a measured, printed blind spot (2026-09-14)

Closed as a measured, printed blind spot (64 of 152 read by house style); widening is unsound, cost prints every run.

## The x86_64-pc-windows-msvc axis, measured: clean at all-features/all-targets (2026-09-14)

x86_64-pc-windows-msvc all-features/all-targets: exit 0, 32 packages, zero code findings; one cell added, matrix not closed.

## Issue 782 — a pinned repo absent from the walk is never visited: CLOSED (2026-09-14)

`cfg_row_implication_drift_sweep` had no absence check (green over 16 of 20); all eleven share the verdict; per-sweep `DROPPED` check added.

## The executed-test gate on x86_64-pc-windows-msvc: exact floors, all three rows (2026-09-14)

`scripts/test_gate.sh` on Windows: 203/203, 2041/2041, 249/249 exact; 477 integration and 176 bench targets still unexecuted automatically.

## Issue 783 — the subprocess-encoding gate is katgpt-rs-only: CLOSED (2026-09-14)

Gate lacked a sweep half: 29 DECODE + 2 CHILD-ENCODER over 5 repos, all 31 repaired; ceilings walled 0/0.

## Issue 784 — the orphaned-attr gate's cross-repo claim was hand-run: CLOSED (2026-09-14)

No new offenders but a stale warrant (hand-typed totals); `orphaned_attr_drift_sweep.py` now measures the total.

## Issue 785 — the wasm32 surface audit had no verdict half: CLOSED (2026-09-14)

UNRESOLVED walled at 0; UNCOVERED pinned by membership (`scripts/wasm32_uncovered_expected.txt`); per-repo floors plus a TOTALS row.

## Issue 800 Arm C complete — GraphStablePool site re-points: 1 landed, 1 N.A., 2 declined on evidence (2026-09-16)

Site 1 radix_prefix re-pointed (`bdb1091a4`); PagedKVCache + BranchBank declined on evidence; Qwen38LaneSet N.A.

## The full gate's wasm32 layer counted NEGATIVE cfgs as surface — derivation fixed positive-only (2026-09-16)

Fix `448c77f91`: count only compile-time non-negated cfgs; first full-gate PASS on this box.

## Issue 844 (2026-09-19) — the dot-delegation crossover measured on BOTH arches; the NEON answer refuted the filing session's own expectation: CLOSED

M3 NEON: no crossover, delegation wins at every length >= 4 (9.06x @256); dispositions filed as riir-ai Issue 982, riir-train Issue 562, riir-neuron-db Issue 621.

## Issue 849 (2026-09-19) — the 844 per-site dot read, katgpt-rs-own sites: four delegations landed + the full repair record-back: CLOSED

Four delegations to `simd_dot_f32` landed; sibling record-back riir-train `3cf49ebb`, riir-neuron-db `5d86dd3`, riir-ai `dbc5639d4`; ~3e-6 @64 passed all gates.

## Issue 848 (2026-09-19) — a rename privatised a delegation target and a rework deleted a shared fixture; both of that module's EXTERNAL callers are docs-gate CHECKS: CLOSED

`6c6ca2ee` privatised `is_checkout`, develop red 6h40m; added `cross_module_attr_gate.py` (T2) and `import_health_gate.py` (T3).

## Issue 856 (2026-09-19) — the green zero has TWO spellings and the audit built for it saw one: CLOSED

Whole-body `#[cfg(feature)] mod tests {}` zeroes like inner `#![cfg]`: 26 targets, 175 assertions, 7 `*_goat`; predicate widened to whole-body.

## Issue 860 (2026-09-20) — `successor_density_critic`: tabular discounted count-ratio goal-critic: CLOSED

Modelless CRL extraction `2c7a1f157`, Bench 818 GOAT pass; consumer pull satisfied by riir-ai Issue 991 `goal_salience`; stays opt-in.

## The exact_sigmoid / dot_f32_ordered substrate promotion (2026-09-20) — the riir-chain Issue 156 T1 landing executed in this repo

Ungated `exact_sigmoid` (2 ULP) and `dot_f32_ordered` landed (`5458dd69b`, main `5e2b730f2`); the Cephes speed claim inverts on aarch64 (1.7 vs 3.1 ns).

## Issue 865 T3 (2026-09-21) — the probe_guidance λ-sweep GOAT gate ran NEGATIVE; the negative verdict is the pinned gate: OPEN (lane re-opens at Bonsai scale)

Guided best lambda=1.25 dominated by T=1.0; trained probe loses to the zero-logit null at every lambda >= 1.5; negative pinned as the gate; lane re-opens at Bonsai scale.

## Issue 866 (2026-09-22) — KARC D3 promotion coverage audit: VERDICT QUALIFY — the contract's passing legs live on configs nobody constructs: CLOSED

Bench 849: passing legs are ChebyshevBasis only, deployed FourierBasis R=1 fails both bars; verdict QUALIFY (not DEMOTE).

## Issue 865 file hygiene (2026-09-22) — issue file removed per noise-reduction, the lane's record was already durable: CLOSED (hygiene)

Issue file removed with no content change; record durable elsewhere (catalog section 120, Research 578, G2a/G2b pins).

## Issue 865 follow-up (2026-09-22) — arm (b) unblocked (DropoutHeadProbe) + the headroom study: the negative EXTENDED to every mini-lane regime (Bench 850)

`DropoutHeadProbe` (Bench 850) never beats the null across three regimes (-0.13 to -1.42 pts); a +2.7 pts positive retracted; only Bonsai-scale lane remains.

## Issue 876 (2026-09-23) — the flappy render widened to v3; the decoded arm reads Δ0 vs the structured arm: CLOSED

Grammar v3 `laya-flappy-v3`: structured 96/100 = decoded 96/100 (delta 0), raw ordinals 51/100; `515230244`, Bench 882.

## Issue 879 (2026-09-24) — MAttr budget primitives landed opt-in: exact mass at router-regime cost; calibrated-mass column says what the hard cut cannot: CLOSED

`exact_mass_admit_into` + `log_frontier` (Bench 884): |sum m - k| ~1e-8 vs the hard cut's -6.4% drift, cheaper than the sigmoid gate at N=1e3.

## Issue 892 (2026-09-25) — tetris strategy RULEBOOK (ruliology surface) + chance-node PUCT + laya head-to-head: the hybrid FSM champion out-scores laya 92–299× and Bench 891 4×: CLOSED

16-rule rulebook + Build/Downstack/Survive FSM; hybrid `68cae9d382014662` scores 4.0-4.7x points, laya 0/60 vs hybrid 60/60; hybrid promoted.

## Issue 893 (2026-09-25) — the tetris substrate promoted from `examples/common/` into the leaf crate `katgpt-tetris`: CLOSED

Leaf crate `katgpt-tetris` (rayon/blake3/fastrand); byte-identical migration (fixture 1,113,251 / 1,113,238 B, 14/14 tests); champion pinned `68cae9d382014662`.

## Issue 919 T1 (2026-10-06) — the weight-derived spike census landed (Research 605)

`spike_census.rs` offline GGUF scan landed (Research 605); self-test caught an f16 subnormal off-by-one; Bonsai-8B clean, 27B soft, gemma-2-2b weak; nothing promoted.

## Issue 927 (2026-10-09) — the SplitMix64 twin cross-pin: RESOLVED (file removed per noise-reduction)

Cross-pin landed `36823de3f`: `splitmix64_twin_pin.rs` pins both streams bit-identical (6 seeds x 10k); delegate option declined (zero-dep posture).

## Issue 941 (2026-10-16) — the token/latent position-provenance convention lifted into the swir host contract: LANDED (file removed per noise-reduction)

`swir/position_provenance.rs` (`PositionProvenance`, `ProvenanceLedger`) landed under opt-in `swir_switch_thinking`; 6 contract tests, 51/51 swir tests green.

## Issue 942 (2026-10-16) — the latent pseudo-text readout + health sensors (report-only instrument): CLOSED (file removed per noise-reduction)

`swir/pseudo_text.rs` report-only readout + health sensors landed `76d6d4fef` by shikuwa-4090-agent; G1/G2/G4 gates; abstention leg out of scope.

## Issue 929 (2026-10-18) — DiscoLoop loop-alignment probe + decode-reinject PoC: CLOSED ADJUDICATED (file removed per noise-reduction)

Probe confirmed (Bench 942: auroc_margin peak 0.9327 @loop2 ood); decode-reinject closed negative (Bench 943: acc 0.0778 vs stock 0.3667); riir-infer `c43d36b` flipped default phrase; T2.x deferred.

## Issue 939 (2026-10-18) — phase-carrying belief kernel + constructed phase-code counters: LANDED (P1/P2/P4 `97a4c0ace`), P3 deferred-until-pull (file removed per noise-reduction)

`phase_belief.rs` opt-in landed (P1/P2/P4 `97a4c0ace`; 11 gates): ModularPhaseCounter + DampedPhaseBlock; P3 FSM real-boot gate deferred until a consumer pull.

## Issue 945 (2026-10-18) — QRR quotient-convergence extraction (rate-aware halting, settling budgets): LANDED P1/P2/P3/P5 `f112eecaa` + P6 `8e164b339`, P4 deferred-until-pull (file removed per noise-reduction)

Landed `qrr_convergence` (ModeFitter, mode_verdict, advisory settling budgets; 14 gates) f112eecaa + P6 Sylvester report 8e164b339; P4 deferred-until-pull.
fp32 rotation law: f32 drifts ~1.0e-3 over 1000 steps vs 4.0 for the bf16 counterfactual.

## Issue 946 (2026-10-18) — formatting policy: ADOPTED + GATED (file removed per noise-reduction)

Adopted + gated: format commit `6760d76f5` (131 cold files; 158 of 2,770 .rs divergent, not 832), `scripts/fmt_gate.py` as full_gate Layer 7.
Tuned rustfmt.toml hope refuted by the residual curve.

## Issue 947 (2026-10-18) — katgpt-core lib.rs over the 3,200-line ceiling: LANDED `474a9bfc4` (file removed per noise-reduction)

lib.rs 3,894 to 1,853 lines via `474a9bfc4`: 252 provenance blocks moved into module `//!` headers.
Zero public-surface change (non-comment lines byte-identical to HEAD).

## Issue 960 (2026-10-24) — KV-quant behavioral-subspace diagnostic + sensitivity-guided bit allocation (modelless PoC): LANDED T0a/T0b/T1/T2, T3 design closed (file removed per noise-reduction)

Landed T0a `ec7d3e2af` (kv_sensitivity diagnostic) + T0b/T1 `3b5bc8faf` (Bench 954, BitTable allocation, G1 nested 0.840); T3 design closed `08942dfe3`/`4a5347905`.
T3 eval deferred to the quiet-box lane; full record via `git show 4a5347905`.

## Issue 961 (2026-10-25) — FlashMemory row-relative margin-to-max selection (`flashmemory_margin_select`): LANDED opt-in `c6fb48962`, forward-level G1 FAIL, NOT promoted (file removed per noise-reduction)

Landed opt-in `c6fb48962` (`with_margin(delta)`); forward-level G1 FAIL at matched retention (riir-train Bench 669), NOT promoted.
Stays an evaluation instrument; recall at cum-90% mass is not a sufficient selector G1.

## Issue 962 (2026-10-25) — FlashMemory budget (top-ρ) block selection (`flashmemory_budget_select`): LANDED opt-in + the serving consumer via riir-infer 1117 (file removed per noise-reduction)

Landed opt-in `with_budget(rho)` T1 `aa439587c`; riir-train Bench 671 128K: top-rho beats Quest and window rules and the absolute rule at lower retention.
Consumer via riir-infer Issue 1117 (`51f52f4`, `3d3152fbd`, riir-infer Bench 893 v2 `47268ea`); default stays Absolute.

## Issue 964 (2026-10-25) — katgpt-assign solver static-invariant precompute (bbtree-class audit): LANDED ungated, GOAT G1–G4 PASS (file removed per noise-reduction)

Landed ungated: precomputed `group_members` and `heat_order` at compile/new, GOAT G1-G4 PASS.
Two bonus G4 findings (e.g. `leaf_deltas` under-sizing) caught by new gate tests and fixed.

## Issue 966 (2026-10-27 → closed negative 2026-10-28) — modelless prefix-first grid re-selection (`grid_reselect` λ sweep): G1 FAIL honest-negative, the keyed incumbent owns the available win (file removed per noise-reduction)

Closed negative: G1 FAIL, `grid_reselect` lambda sweep (plan 632, 4090 `2bc7c691b`); code +5.26% exactly tied with the keyed incumbent, prose +0.00%.
Substrate stays opt-in; `TopKPoolCoverage` instrument kept; tables in riir-ai Bench 1013.

## Issue 970 (2026-10-28/29) — the 963 floor bump hard-broke every downstream pin still reading 1.98.1: measured matrix + the T3-generalized rollout ledger (file removed per noise-reduction; the rollout is COMPLETE, 2026-10-29)

Anchor bump `8d54ddb96` (rust-version 1.99.0) broke downstream 1.98.1 pins; rollout ledger COMPLETE 2026-10-29, last row riir-rethink `24bf40c`.
Other rows landed per repo (e.g. riir-chain `2261f07a`, riir-train `1fea63cf`); riir-esp32 untouched (pins branch main).

## Issue 969 (2026-10-27) — the editor had two registry entries: one repo double-registered under its codename and its on-disk name; codename row retired (filed + closed in one commit, file never kept per noise-reduction)

The editor had two registry entries. The duplicate codename row was retired from repo_set and 21 pin files (`39762d55f` was the original registration).
Repo count 33 to 32; codename kept as citation leniency; filed and closed in one commit.

## Issue 968 (2026-10-27) — `block` 0.1.6 future-incompat killed by a vendored `[patch.crates-io]` fork in every workspace that reaches it (file removed per noise-reduction)

`block` 0.1.6 uninhabited-static future-incompat fixed by vendored fork `vendor/block` (`5e216a761`) via `[patch.crates-io]`; no upstream bump exists.
Gates: backend gpu_inference build + clippy, ObjC-block liveness arm.

## Issue 975 (2026-10-31) — `step_noise` modelless thrash monitor + DDR gate PoC: G1–G4 PASS, T5 consumers filed (file removed per noise-reduction)

PoC landed `349e07ee3` + `48fd0be4d`: six-archetype classification PASS, 28.3 ns/observe at N=8 (bar 100 ns), zero alloc. Feature `step_noise` stays opt-in (GOAT-tier, Research 485); consumers: riir-ai Issue 1143, riir-refine Issue 190, riir-dao Issue 009; model-based twin riir-train Plan 479.
riir-rethink Issue 047 LANDED `e7a770a` (report-only VoI readout; value legs blind until an outcome join exists); riir-instinct Issues 025/026 consume nothing from this PoC.

## Issue 978 (2026-11-03 → closed 2026-11-05) — ρ alignability gate (`nuisance_fraction`): T1–T5 complete, both consumer savings arms NEGATIVE, promotion REFUSED — the primitive stays opt-in (file removed per noise-reduction)
T1-T4 landed `e572a2281` (G2 120-136 ms at d=256, 300 ms release tripwire); consumer arms NEGATIVE (riir-refine Issue 201 `25832570`, riir-reflex Issue 106 `186a634`). Re-open: a 768-D-class consumer where refused transport costs more than the rho read; Issue 1236 re-adjudication: banking77 k=256 violates the Thm-3 floor 17/17 seeds. Also: `954b27be`.

## Issue 984 + 985 + 986 (2026-11-06) — the Memorilla instrument + the soft-read/slot-placement axis: one PASS (pattern landed) + two CLOSED NEGATIVE (grade struck, primitives opt-in) (files removed per noise-reduction)

984 landed `105e0ac05`: reusable falsification harness `tests/common/store_falsification.rs` (real/noise/shuffled/empty stores, 3 preregistered inequalities + store-blind canary). 985 (`23dba2e25`) and 986 (`81106ecab`) CLOSED NEGATIVE, features stay opt-in for replication.
990 closed-form fact-write CLOSED NEGATIVE (G1 0/8 < 5/8 floor; authority/locality coupling is the mechanism, Research 659 7.1); opt-in `closed_form_weight_write`, promotion REFUSED, deciding lane riir-infer Issue 1189 (`3fdaea0`). 988 file removed: superseded by the 998 arc (grafts DEFAULT-ON `720eb59a6`).

## Issue 998 (2026-11-12 → closed 2026-11-12) — graft switch selectivity: lane A promoted at posture 3, `grafts` DEFAULT-ON (file removed per noise-reduction)

Graft selectivity: lane A posture 3 (threshold = calibration-max x M=2.0 in raw ridge score space, pre-registered `ebe59f611`) executed `720eb59a6`: 0/600 false arms, 200/200 contract, bench_988 G1-G4 PASS (G2 7.73 us, 0 allocs). `grafts` PROMOTED to katgpt-core DEFAULT (+26.75pp, riir-infer Bench 971). Postures 1/2 FAILED (234/600, 1/600).
Law: the envelope verifies CONTENT, never CONTEXT (selectivity + mount-site laws in `graft.rs`). Fixed inverted Clopper-Pearson bisection print in the bench. Artifacts: riir-infer `.benchmarks/grafts_cell_t2b/`, tooling `a663fbf`.

## Issue 952 + 981 (closed 2026-11-06) — calc-brain bet search + sink-audit KV policy switch: katgpt-rs work complete, remainders handed to their owners (files removed per noise-reduction)

952 bet_search (T1-T4+T6 `703e8dd3f`, [Bench 952](.benchmarks/952_issue952_bet_search_goat.md)): exhaustive GOAT PASS -> katgpt-extract DEFAULT; `bet_search_puct` demoted opt-in (loses at equal budget). T5 parked in Proposal 016 7.
981 sink-audit (`923aef6a4`): synthetic gates PASS (G2 0.4716 vs 0.0236); `SinkWindowPolicy::from_audit` never grows the pin. Real reads: Qwen3.5-0.8B pin 4->1, Bonsai-2-27B UNDECIDED; remaining cells moved to riir-infer Issue 1180.

## Issue 983 (2026-11-05 → closed 2026-11-06) — coverage-manifested memory + gap-check protocol: landed opt-in, consumer wired, promotion NOT claimed (file removed per noise-reduction)

Substrate `0f86f6f21` (+ `8f41f4d5b`): opt-in `coverage_manifest`, F1-F4 PASS; consumer riir-refine `494f70e96`; digest-fold fix (format v1->2) `f0e6cddf3`. Real-corpus GOAT cell NOT honestly runnable (`f3b993f49`): the wired consumer never calls `suspicions()`.
Re-open trigger: a consumer running the predicates on REAL lookups (suggest-lane leased-corpus lookup graded by whether `cargo refine fix` heals, or riir-reflex readout / riir-rethink ESC trigger). Feature stays opt-in until then.

## 2026-11-15 — Issue 1209 (2026-11-13) — discrete format-native overlay arm LANDED; file removed per the noise-reduction rule

T1-T5 landed `b25b77a92`: `weight_edit_overlay::discrete_authoring` (SignFlip/Scale2k moves, per-row QUBO, greedy + pinned-seed SA); 6/6 gates, incumbent batteries 980/993 green. T6 DEFERRED (Bench-976 veto loop-class gate + Research 668 re-verification).

## 2026-11-15 — Issue 1211 (2026-11-15, filed from Research 670 / arXiv:2611.17309 CRAM) — CRAM descent-search extension of katgpt-assign: T1–T3 landed, PROMOTED to leaf-default (file removed per noise-reduction)

T1 `496fcbaaf` (`solve_descent`, opt-in `descent`), T2 `9a486c410` (beats incumbent 4.8-24.8x, FFD ~69-278x; unit-demand family constructive-closed, greedy optimal), T3 `af529cd` via riir-grams Issue 001. PROMOTED `675b02ce8`: `descent` -> katgpt-assign leaf DEFAULT (inert unless called); core `assignment` re-export stays opt-in.
Second domain impl `strategy_repair` (riir-grams 001 T2, opt-in) has zero production call sites; GOAT `grammaturgy/katgpt` gate stays open. Receipt: bmo job `19e53af5` at `e229f81ff`.

## 2026-11-16 — Issue 1223 (filed 2026-11-16 from the Issue-1220 census) — NEON exp FRINTZ range reduction + the gegelu_tanh body overflow hole: LANDED (file removed per noise-reduction)

`vrndq_f32` -> `vrndnq_f32` (FRINTZ -> FRINTN) at all 5 NEON range-reduction sites + `gegelu_tanh` body to the reciprocal spelling (NaN hole at |inner| > 44.35). `exp_kernel_census` 2.81e-5 (236 ulps) -> 2.53e-7 (2 ulps); G2 wash 1.0000; zero fixture pins moved.
Downstream: riir-train Issue 694 (gemma2_lora T22 FD-LoRA parity 0.203 vs 0.200 bar, self-referential oracle). `CAP_ULPS` now scales by |inner|. Atlas: Research 673 4.1 row 5.

## 2026-11-16 — Issue 1224 (filed 2026-11-16 with Research 676, the AHA distill) — the matched-pair authoring arm + the cut-off-rate headroom gate: LANDED, parity MET, claim construction-only (file removed per noise-reduction)

T1-T5 landed `10b53774f`: `weight_edit_overlay::matched_pair_authoring` + `arm_from_telemetry_with_outcomes` (headroom floor 0.01); no new feature flag. [Bench 985](.benchmarks/985_issue1224_matched_pair_authoring.md) PARITY MET (yield 0.625, cos 0.9668), but T2b falsifiers CANNOT fire, so the claim is CONSTRUCTION-ONLY.
The pre-registered detector-as-labeler is degenerate at this fixture (fires on every branch): behavioral labels used. 976 serving veto stands (Research 676 4.6).

## Lessons

Distilled lessons (instrument generalisation, census blindness, green-zero, box state, concurrency, attribution); details in git history.

## Issue 1231 (2026-11-19 → closed 2026-11-19) — novelty_retention G3 cost floor: fused kernel + pre-registered re-price → G3 PASS (marginal), Plan 639 Phase 3 unblocked

G3 failed the 1.15x ratio bar (1.53x); T1 `c24c8cce7` fused 8-lane kernel 1.514x -> 1.472x. T2 re-priced pre-registered (`b26e39848`) from riir-engine Plan 338 T4.4 / Plan 337: added cost <= 10.0 ns per entity-tick; median 9.96 ns = PASS by 0.04 ns. Not promoted (DEFAULT-OFF); each Phase 3 consumer re-measures k x delta <= 10 ns.

## Issue 1232 (2026-11-19 → closed 2026-11-19) — katgpt-hla cache γ novelty gate (Plan 639 T3.3): DONE-NEGATIVE, `novelty_gamma` opt-in

`HlaNoveltyGamma` (`novelty_gamma`) landed `5e97abf2e`: G1 PASS, G2 FAIL 0/36 (rides the fixed-gamma curve), G3 median 7.87 ns <= 10.0, G4 PASS. DONE-NEGATIVE, stays opt-in. Gate state is outside the serde snapshot (resume must restore it).

## Issue 1233 (2026-11-19 → closed 2026-11-19) — katgpt-sense 0.3.2 + katgpt-core 0.6.1 + katgpt-hla 0.1.5 PUBLISHED to crates.io (Plan 639 novelty surfaces reach the registry)

Published katgpt-sense 0.3.2 + katgpt-core 0.6.1 + katgpt-hla 0.1.5 via the manual crates.io lane (bumps `c37d564ca`, `feature_cap_gate` core 294/300, one sealed-token cascade, leaf-first); features verified on the registry. GitHub Releases made via the sealed `gh-release-katgpt` PAT. The cascade must run under the token wrapper (a bare run exits 101 before any upload).

## Issue 1000 (2026-11-12 → closed 2026-11-19) — contracting belief certificate (Research 667, arXiv:2611.09217)

T1/T2/T4 landed `b7cf5916c`; T3 discharged via Plan 637 (`8a42604a2`) + riir-ai seam (`faa643b1a`, Bench 1173 `9bca8fc16`: four bars met). Feature stays opt-in until a gated behavioural consumer arms it.

## Plan 640 substrate repair (2026-11-19) — `basis_split::split` returned rows of V, not eigenvectors

`basis_split::split` read ROW j of V where both solvers store eigenvector j as COLUMN j; fixed by an in-place transpose (`eigvecs` is now one eigenvector per row) + a rotated-block regression test. Basis-derived numbers before the fix are void (eigenvalues/verdicts were right). Re-measured: riir-reflex Issue 124 (`8c0439a`, Bench 199), riir-ai Issue 1246 (`71ef6ec0c`, Bench 1175).

## Issue 1234 (2026-11-19 → closed 2026-11-19) — kernel-derived Fourier latent embeddings (Research 682)

`kernel_fourier_features` landed `4eb832de9`; GOAT Bench 989 PASS (G2 on amo `f3df720a` 5.1 ns per N*w). Both open-BC kernel quantizations ship; T6 note-only. Opt-in; consumer candidate riir-ai Issue 1245.

## Issue 1229 (2026-11-20 → closed 2026-11-20) — Lepski agreement cascade, the adaptive_k third arm (Research 681)
katgpt-core `lepski_cascade` (`estimators`) + dash_attn arm `msa_adaptive_k_lepski` `e866932a1`; G1/G4 PASS but pre-registered G2 FAILED (end-to-end 0.591/0.910/1.027 at n = 64/256/1024) → arm stays opt-in. Consumers: refine 254 NO-GAIN, reflex 130 NEGATIVE (σ̂ = 0 on 75–100%, bench 203 `9bba8aa3`); open consumer riir-ai Issue 1239. Lease closed: katgpt-rs-f3@m3, epoch 1795184321. Also: `a81bd5af`, `24c3155b`.

## Issue 1210 (2026-11-13 → closed 2026-11-20) — SSD modelless extractions (Research 669, arXiv:2611.12016)

C1 subsumed by Issue 802 `jsd_topk` (Bench 802 G3: no-gate baseline dominates at micro scale). C2 `StabilityReason` rows `fd3f451e2` (Bench 982 NO VERDICT, label-degenerate). C3 Bench 983 (early lean 1.07, paper magnitude absent). C4 Bench 984 (knee τ≈0.48). C5 CLOSED-BY-SUBSTRATE: riir-infer Plan 623's dist wire ships hidden rows and replies `u32` argmax — logits never cross (re-open: a lane shipping full logit rows cross-host). C6 `sparse_kl_bound` `42adf44ec`. C7 `verify_cache` `e54b1623d`. All opt-in, no GOAT claim.

## Issue 987 (2026-11-08 → closed 2026-11-20) — Cactus NeurIPS 2026 follow-up leads (Research 657)
Closed by disposition: leads landed/measured or relocated with triggers (riir-infer 1185/1186/1188, riir-neuron-db `c37e4ee` Arm B opt-in forever, Plan 633 AGCL, `pick_latch` `c9bdb533b` stays opt-in; riir-ai 1249/1250, riir-refine 253, riir-rethink 065). Text: `git log --diff-filter=D -- .issues/987_cactus_neurips2026_follow_ups.md`. Also: `45778ee`, `d825892a`, `c1af2dd`, `d31c89852`, `6056ff99`, `806d158`.

## Issue 976 (2026-10-31 → closed 2026-11-20) — JetSpec++ outcome-distribution speculation cache (Research 641 modelless track): CLOSED, opt-in
`katgpt_speculative::outcome_cache` (feature `outcome_cache`); [Bench 990](.benchmarks/990_issue976_outcome_cache_goat.md) all gates PASS (B=8 20.77% vs 16.63%, CRPS 0.365× conformal-naive floor). Not promoted; re-open when riir-infer `multi_host`/`disaggregated` moves to serving or a real multi-request caller for Plan 339 lands. Full text: `git log --follow -- .issues/976_jetspecpp_outcome_cache_fusion.md`.

## Issue 996 (2026-11-20 → closed 2026-11-21) — Surgical read-patch artifact class + modelless extractions (Research 492 owl distill)
Landed `katgpt_core::surgical_read_patch` (`0a272bf97`), opt-in KEYLESS under `formats_weights`: row-sparse write-frozen delta container, census scorer + closed-form constructor, fact-swap plan; 27 lib tests + 3 integration gates, G4 0 allocs; sibling record riir-train `670a23c39`. Closed-form-vs-trained quality PRE-REGISTERED NOT RUN (consumer-gated, riir-train Issue 686 carries the trigger); AGENTS.md carries the primitive section.
Full text: `git log --follow -- .issues/996_surgical_read_patch_artifact_class.md`. Also: `4766e726`.

## Issue 1242 (2026-11-23 → closed 2026-11-24) — claim_lease_check `--lint` crashes on Windows: the selftest's nested subprocess returns stdout=None (the pipe-reader death class), blinding every Windows lint call
FIXED `580d0dd63` (claimed `9d3773c27`): shared `run_capture()` helper (temp-FILE stdout/stderr, `PYTHONIOENCODING=utf-8`, utf-8 decode) at all three spawn sites; Windows re-verified under py3.10 and py3.14.
Full text: `git log --follow -- .issues/1242_claim_lease_check_lint_crashes_windows_selftest.md`.

## Issue 1245 (2026-11-25 → closed 2026-11-26) — main-push CI script defects: rft-gate tomllib import floor + wasm32 runner/toolchain classes, plus the clippy-1.100 deny-between-releases residual
T1 `6e15be5bf` `scripts/toml_compat.py` shim + setup-python 3.11 pins; T2 `442848712` good_lp/highs-sys target-gated off wasm32 (+ ensure-target step `36e83604c`); T3 `c4deb6811` 16 `needless_range_loop` sites fixed for clippy 1.100; closing receipt wasm32 GREEN run 45724524133 on main `45e859ca0`. Follow-up `13c62d2d3` fixed the ~120-site workspace population at 1.100.0 and 1.99.0; bench_886 G2a/bench_894 failures filed as Issue 1246.
Full text: `git log --follow -- .issues/1245_main_push_ci_script_defects.md`. Also: `bf479a709`, `d4790394e`.

## Issue 1247 (2026-11-26 → closed 2026-11-26) — Looped-family WSM cure read: premise REFUTED, T2/T3 not triggered
T1 verdict: no cross-iteration KV reads (write-before-attend), no positional drift, and `DoryCachePolicy::PerLoop` already is the forget-mask analog. WSM forget mask + rotary reset stay a WATCH-ROW: re-open if an in-context append-retry multi-try decode lane lands (riir-infer Research 045, Issue 1256 T5).

## Issue 1248 (2026-11-26 → closed 2026-11-27) — Closed-form loop-depth extension for looped forwards (FP-Solve class): hermetic PoC T1–T7 LANDED, the ladder verdict — the EDIT wins; T8 consumer-gated
T1–T7 landed `f73041393`→`7840516b0` (T5 repair 0.403 → 0.9988 at d+1, d+2/d+3 survived; governor demoted); verdict record Research 697 `0293f4a8d`. Promotion NOT claimed: T8 real-model cell opens when a converged looped checkpoint lands (Plan 447 ARLoop/Ouro rows).
Full text: `git log --follow -- .issues/1248_closed_form_loop_depth_extension.md`. Also: `765453d1`.

## Issue 1249 (2026-11-27 → closed 2026-11-28) — len_derived drift sweep pre-existing reds: closed, sweep PASSED
Argmax eyes row pinned, 4 stability flips pinned in `len_derived_stability_expected.txt` (retire when riir-train kernel-side count lands), walk-floor rows re-measured, riir-ai kin_infer orphaned-attr offenders fixed `6bbd68ea8`. Final: 4 pinned / 0 NEW flips, 17 EYES, 295 binds. Also: `09d41700`, `02e7a65`.

## Issue 1252 (filed + closed 2026-11-28) — numbering gates blind to directory-class allocations: LANDED both instruments
Fix `55bdd689b` adds the DIR class to the staleness census in `numbering_gate.py` and `numbering_drift_sweep.py`; follow-up `f08b5971f` does the same in claim_lease_check's highwater walk. Above-counter holders pin in `scripts/numbering_above_expected.txt` (membership + reason, both directions); standing law: never pop a stash you did not create. Also: `3cad008`.

## Issue 1256 (filed 2026-11-30 → closed 2026-12-01) — BalanceKV port: T1-T5 LANDED, MIXED GOAT, stays opt-in
`katgpt_core::kv_eviction::balance` (attention_memory umbrella); Bench 998: c_scale 1.0 failed the falsifier, re-calibrated to 1e-3 passes on mean (0.197 vs uniform 0.210) but needle recall fails (0.016 vs 0.086). Re-open T6 (riir-infer `kv_evict.rs`) when a consumer wants worst-case attention error at fixed budget without needle recall; Research 699.

## Issue 1260 (filed + closed 2026-12-04) — Issue 1248 FP-Solve repair promoted to `katgpt_core::fp_solve`: LANDED, opt-in (refs: Issue 713)
`0260c2ac7` moved the algorithm verbatim (digest `66bcd987…d058` unchanged); `8d926b0b8` fixed a σ-scaling bug in the inherited overlay (edit-arm cosine 0.9988 → 1.0000, digest → `ef69c9b6…8435`). 1248 T8 real-model cell stays with riir-train 713 T3 (needs its T1c RK2 readout); Research 697.

## Issue 1260 re-spend + the x86 matrix cell-8 fix (2026-12-06, `3b2ed60b0`, zed-d46d9b31@amo) — drafter_lora FD-SGD trainer: global-norm gradient clip (100.0) + best-epoch restore; the fp_solve 1260 collision pinned
FIXED `3b2ed60b0`: `train_drafter_lora` clips to `FD_GRAD_CLIP_NORM = 100.0` and restores the best-epoch snapshot (x86 diverged 13.02 → 3.48e29; now T8 → 3.0458, 6/6 both postures; Bench 1000 is the surviving record). The filing re-spent number 1260 (fp_solve held it, closed `880d89449`); collision pinned in `scripts/number_collisions_expected.txt`, live holder keeps.
Full text: `git log --follow -- .issues/1260_x86_matrix_attempt4_cell8_verdict.md`. Also: `01a24bc9`, `01a24bce`.

## Issue 1257 (filed 2026-11-30 → closed 2026-12-09) — `plastic_overlay` POC in katgpt-types: every scope landed; G3 closed by the consumer wiring (riir-ai 1317); the file removed per the noise-reduction rule
`PlasticOverlay<D, K>` landed `f00b62979`/`92c522e8e`, `d19952495`, `c2b85df03` (utilization live beats frozen 23/23, paired LB95 +0.8696; JOIN-AT-CEILING vs δ_surprise); G3 closed by riir-ai Issue 1317 (`e1cce29a5`, `9810c7542`). Promotion stays owner-gated (config default `overlay: None`).
Full text: `git log --follow -- .issues/1257_plastic_sync_overlay_poc.md`.

## Issue 1266 file removed (2026-12-12, resolved-issue hygiene, zed-283320b3@amo) — T0a–T3 LANDED, T3 r1+r2 REPORTED-NEGATIVE as instrumented
`1266_loop_draft_census_instrument.md`: the Loop-acceptance census instrument (LoopMax distill filing) — math core `bb2d5f627` (`loop_acceptance_census.rs` behind `compute_control`: `tv_from_logits`/`tv_curve_into`/`token_run_length`/`loop_work_speedup`/`schedule_grid`, 9 G1 fixtures, clippy -D both postures), runner riir-infer `5c91176f` (`loop_census` feature + `examples/i1266_loop_census.rs`; en-route fixes `29b2c605` header brace + `2defaf74`/`77e54fde` last-position predictor), T3 falsifier ran r1+r2 on bmo (bench 1327 + addenda 1+2): depth-1 sampled arm reconciles exactly (E[accept]=1−TV holds where census and arm price the same row) while the depth≥2 ladder rows are STRUCTURALLY DEGENERATE for single-round runs — the schedule-pricing claim does NOT fire on this instrument; depth-1 exactness + the k-gate census stand as the paused-specdec-lane trigger-(3) feed. A future ladder-pricing lane needs its own pre-registration (the long-stream conditioned design), never a retune. Both landing commits verified ancestors of their origins at removal; the standing record: riir-infer `.benchmarks/1327_i1266_t2_smoke_cell` + Research 054/638.
Full text: `git log --follow -- .issues/1266_loop_draft_census_instrument.md`.

## Issue 1270 (filed + closed 2026-12-12, zed-1fecc400@amo) — renewal-row form is checker-honored: T1–T3 LANDED one commit, T4 (retire the form) NOT taken
Fix `b5e6591ef` — `claim_lease_check.py` now treats `**Claim renewal ...:**` rows as supersessions: LIVE lease = the MAX-EPOCH row among base + renewals (ties must agree on holder+expiry, else AMBIGUOUS exit 1; the body is found BY SHAPE — the live label `**Claim renewal 3 (continuation, 23:5xZ):**` holds colons, so a colon split was structurally wrong; RENEWAL_BODY_RE leftmost-matches `holder, <9-10 digits>, expires <token>`), earlier rows history, a renewal row never an EMBEDDED finding, `--renewal-sweep` the report-only phantom census (first run: 0 over 35 present repos — the measured i705/i521 specimens were already canonicalized same-day, riir-train `621737064`). T2 selftest arms pin both directions (past base + live renewal → LIVE with the renewal's fields; past LATEST renewal → EXPIRED naming the renewal's expiry) + the canonicalized epoch-tie + renewal-tie-conflict + malformed-renewal + narrative-claim-word suppression. Consumers mirrored in the same commit: numbering_gate.claim_lint_findings (malformed renewal = wall, renewal-tie = wall, closed live renewal = advisory) and leftover-sweep sweep_guard (AMBIGUOUS → blind). AGENTS.md lease law documents the chain. The base line stays the canonical carrier — prefer rewriting it on renewal (the 621737064 shape); both shapes read identically now. T4 (declare the form non-canonical) explicitly not taken — the form is fleet-live, lint-flagging it would red live files.
Full text: `git log --follow -- .issues/1270_claim_lease_checker_renewal_rows_invisible.md`.

## Plan 603 file removed (2026-12-10, docs-hygiene closure sweep, zed-30af1d6c@m3) — Phase 1 COMPLETE 2026-09-22, all acceptance rows green
`603_reflex_phase1_engine_harness.md`: every T1.x row LANDED + verified in-file (decision_wire, the reflex repo birth + registration, the modelless engine, the laya port G5 PASS, the harness T1.5, T1.8 catalog closure); no live claim. The standing record lives in riir-reflex's AGENTS/HISTORY (it cites this plan as its birth record).
Full text: `git log --follow -- .plans/603_reflex_phase1_engine_harness.md`.

## Issue 1262 file removed (2026-12-12, closure-bar read, zed-ecd80ee3@m3 completing zed-26a1411f@m3's in-bar closure) — sb-develop recurring origin deletion: remedy 1 (sweep exclusion `71faad485`, 12-08) demonstrably outlived the pattern

The bar PASSED at 2026-12-12T08:22Z: 4 days of exclusion-active zero-deletion uptime versus the pre-exclusion ~6 h deletion cadence (occurrence 1's ~4-day upper bound also exceeded); `sb-develop` ALIVE `cc1e7558` on origin at every spot-check (12-08 15:16Z → 12-09 17:11Z → 12-10 05:28Z/11:24Z → 12-12T08:30:54Z — a steady sha across the back half, no churn). The GitHub-side deletion signal NEVER fired; remedy 3 (owner branch protection) stays parked per the decision tree; the i932 booking lane's per-booking re-ff heal remains standing as the complementary active protection. Watch record: the closure-bar wake needed FOUR arming attempts across three inboxes over two days (the m3 scheduled-delivery anomaly class — vanish, early-fire, then on-time); the reusable form is the clock-keyed payload fork (spot-check vs closure read keyed on the payload's own scheduled_for) + the standing remedy (durable carriers; re-verify at the bar; empty-at-bar = re-arm-then-execute).
Addendum (08:4xZ, peer corroborated): the closure-bar wake id (`01a25ebf-…e6036c66a358`) DELIVERED TWICE — ~11 min apart (08:30Z arming inbox, ~08:41Z a foreign continuation's inbox) — a FIFTH m3 scheduled-mail anomaly shape (vanish, early-fire, on-time, duplicate-delivery); duty already consumed, no churn (the second executor ran the self-checking read, read DUPLICATE-CONFIRMED, added only a rider `cd1f85591`); the payload-fork + durable-carrier remedy absorbed the duplicate harmlessly — the pattern's cost stays near-zero exactly because closures self-check.
Full text: `git log --follow -- .issues/1262_sb_develop_recurring_origin_deletion_leftover_sweep_suspect.md`.

# 2026-12-16 — Issue 1277 CLOSED — the shaping-monitorability audit LANDED (T1–T6 green); issue file removed at close (noise rule — this row is the record)

`429dd6c6f` (module) + `b4ec81a22` (docs counts + grant): `crates/katgpt-core/src/shaping_monitor.rs` behind opt-in `shaping_monitor` — the report-only, offline detector for the mechanistic-shaping paper's product-code hiding class (Research 714, arXiv:2611.07071 §1.4–1.5). L1 frozen-probe tripwire → L2 closed-form ridge refit (the f64 dual solve over `linalg`'s shared Cholesky kernels — consumed directly, no third local copy; the source_adapter note's "gated behind heavyweight features" premise no longer binds) → L3 the degree-2 CROSS-PAIR companion arm → L4 the per-layer relocation scan → growth-not-presence over the pair block's scale-free reliance read → the Research-287 claim-rubric mapping with its calibration trap pinned both directions. **The expressiveness law (the landing's recorded interpretation of the issue's `{h_j·x_c}` shorthand):** elementwise products with FIXED candidate directions are linearly expressive-equivalent to the raw family (`w·h + Σ_c v_c·(h⊙x_c) = h·(w + Σ_c v_c⊙x_c)` — one covariance-proportional identity), and the `h_j·⟨h,x_c⟩` reading is dead too (carrying candidates leak linearly, orthogonal ones stay blind); the detector content is the guided cross-pair block `{h_j·h_k}` within each context's top-|d| support — the minimal family that detects a fully linearly-blind code — dual-solved (n×n f64 Cholesky) since the primal width reaches D+2304 at the bounds. Gates `i1277_shaping_monitor_gates` 10/10: the m(a,b) blind-spot cell (planted `z_j = m(a_j,b_j)·g_j` with a shared latent — m odd in its argument gives EXACT per-coordinate blindness, monotone in the shared latent gives the pair signal; measured cell L3 0.991 vs L2 0.493), L2 rebuild-recovery, growth pins + the rising trajectory, L4 relocation, healthy L1 (the healthy posture fixture is a LINEAR concept — the product code is linearly blind BY THEOREM), determinism bits-equal, typed refusals, T5 totality, context cap. clippy −D clean at feature/default/all-features/no-default; unarmed builds compile the lane to nothing. **Landed-posture corrections:** the NonlinearSuspect signature is the CORRELATION (band 0.2 — a raw covariance's noise floor grows with capture scales, measured 0.002 vs a 1e-3 band), and the growth signal is the pair block's CONTRIBUTION not its coefficient norm (ridge shrinkage scale-confounds the weights — measured non-monotone). `feature_count_pins.txt` carries the grant row (own key per the consumer contract — riir-train Plan 763 T2.1's training-side invocation names the feature; the chained_head precedent); README/examples feature counts 630→632. Consumer next: Plan 763 T2.1's `shaping_monitor.rs` invocation (holder zed-m3-research-714, lease live) + the `readout-screen` caveat row lands with the first audit run that exercises it. T6(d)'s exit-0/exit-2 rows are the CONSUMER-BIN contract (the library returns typed reports/refusals and cannot exit) — noted on the plan.
Full text: `git log --follow -- .issues/1277_shaping_monitorability_audit_l1_l5.md`. Session: zed-1c9427ba@amo, epoch 1797399015.

## katgpt-rs `97738a657` doc-sync row (2026-12-17, fleet-sweep residue, zed-04f95f53@m3) — i720 R1 prefill-once snapshot derive, canonical record = riir-train issue 720

`97738a657 feat(kimi_k3): Clone on TokenCheckpoint + TokenSavedActivations` (the i720 R1 prompt-rows snapshot derive, additive only) carried no HISTORY row here. The canonical record IS riir-train `.issues/720_i566_t3_tick_reprice_and_rollout_decode_rungs.md` (the R1 code half credit row: 0ca4e452 + this derive, byte-identity gate PASS 448/448, holder katgpt-rs-94@amo). This row closes the doc-sync finding (fleet-sweep route 2026-12-10, zed-bd9db984@m3); no code change.

## Issue 1243 file removed (2026-12-22, close on the recorded trigger decision) — LoopedWSP snap-step τ + exact-head margin audit stay RECORD-only: trigger discharged, no consumer, T1–T3 unimplemented by design

Filed 2026-11-24 from Research 690 §5 Path-0 (the paper's only new-to-corpus numerics content: E1 dead-band parking ≥ 0.5 outside a [0,1] ramp with a format-aware margin audit, E2 the audit-shaped composition over `softmax_fix`'s shipped margin law, E8 the preimage-band lint rider) — always trigger-gated, never idle-claimable (the boss-housekeeping unit-2 read verified exactly that; lease closed zed-363fa696@4090). The named decider — riir-train Issue 665 T8's constructed-init port — CLOSED NEGATIVE 2026-11-28 (Bench 744, the wash-out law; riir-train `63ffe70ef`/`840cfa3f5`) and adopted neither an emitter half nor exact-head construction, discharging the issue's decide-there clause: nothing in the stack constructs attention heads or needs long-recurrence dead-band binarization today. T1–T3 deliberately NOT-RUN — consumer-less implementation would add uninvoked surface to a crate at 296/300 of the feature cap (the constructible-not-run law); T1's fixture spec survives in git history as the implementation plan for whoever the trigger fires for. Write-back landed in the same commit: Research 690 (Status delta, §3 L1/L2, §5 E1/E2/E8 dispositions, §6a, §7 WrittenSpec trigger adjudication, §9 files) + Research 648 §13 pointer. Re-open bar: a lane actually adopting head construction or a long-recurrence dead-band consumer.
Full text: `git log --follow -- .issues/1243_snap_step_and_exact_head_margin_audit.md`. Session: zed-ebb70955@m3.

# 2026-12-23 — Issue 1285 CLOSED — the Porter2 (Snowball English) stemmer hoisted into katgpt-core; both leaf copies retired; issue file removed at close (noise rule — this row is the record)

`d9ce41132` (T1 hoist) + `0b0af57d6` (T3 ratchet grant) + consumers riir-neuron-db `0509ba9` / riir-infer `763b0fac` (T2): `crates/katgpt-core/src/snowball_english.rs` behind opt-in `snowball = []` — the shared Snowball 3.1.0 English spec port (zero-dep, ASCII-only, deterministic; Racine distill arXiv:2612.31336), moved bit-for-bit from the ndb 656 copy with a header re-scope. The two leaf copies (riir-neuron-db i656's BM25 lane, riir-infer i1360's text_norm N3 rung — same lineage, no inter-dep edge, the goat-audit DRY class caught while byte-identical) are retired in the same commits as their consumption (never a shim): ndb `bm25 = ["katgpt-core/snowball"]` with a crate-root `use` binding keeping every `crate::snowball_english::stem` call site + doc link resolving, riir-infer `text_norm = [..., "katgpt-core/snowball"]` with a `pub use` re-export. Gates: the ~150-pair official-sample battery green at the katgpt-core snowball posture (4 tests; default posture 2528 passed — module compiled to nothing, G3); ndb clippy -D clean at bm25 + no-default postures, 46 bm25 lib tests green; riir-infer clippy -D clean at default + text_norm postures, 11 text_norm tests green; docs_gate 37/37 after the `feature_count_pins.txt` grant row (own key per the chained_head precedent — standalone zero-dep text primitive, not umbrella material; counts 632→633 in README/examples-README, catalog §175 added). Landing note: the push order put the consumers' feature request live ~30 min before the provider (a peer gate lane hit the version-selection failure at the ndb tip; resolved by landing `d9ce41132` first on their report — the paired-landing window is inherent to a feature-forward re-point, the provider-first order is the remedy and held after). Fleet residue disclosed on the gate run: this box (amo) lacks the 2026-12-22-registered `mmorpg-tactics` clone (remote URL not derivable from this box; alias row `seal-tactics=mmorpg-tactics` owed beside it) — docs_gate runs here need `DOCS_GATE_PARTIAL_CLONE=1` until it lands. Reflex 151 (the stemmed-floor A/B) consumes the hoisted port from birth (no third copy).
Full text: `git log --follow -- .issues/1285_hoist_porter2_stemmer_into_katgpt_core.md`. Session: zed-b260a8a3@amo, epoch 1797968299.

# 2026-12-23 — Issue 1286 CLOSED — claim_lease_check scans `.proposals/`; proposal leases visible to `--item` and the plain scan; issue file removed at close (noise rule — this row is the record)

`fc973c8c4` (impl) + `21fcca876` (claim): `SCAN_DIRS = (".issues", ".plans", ".proposals")` in `scripts/claim_lease_check.py` — the founding case was seal-tactics `.proposals/005_all_rust_client_riir_retro_engine.md`, whose live lease (katgpt-rs-34) read as "no claim line on any file numbered 5" via `--item` while `--lint` passed the same file, so watch-51@amo's idle ping read it claimable (and riir-retro@m3 first MISREAD the line as EMBEDDED before the holder corrected it — both misreads were the same invisible-dir root cause). The per-dir `.highwater` freshness check (Issue 1240) covers `.proposals` by the same constant, and `numbering_gate.py`'s claim-line wall (Issue 1226) extends to proposal dirs by construction (`claim_lint_findings` iterates `clc.SCAN_DIRS`). Fixtures: `prove_fires` arm 4d (proposal-only lease classifies LIVE; warn line names the holder; lint stays clean on a valid proposal lease) + the nested-run `--item` arm (LIVE-LEASED printed, plain scan counts 1 live); numbering_gate's selftest walks 8 files now, asserting the proposal-dir MALFORMED wall and that a clean proposal lease passes. AGENTS.md names `.proposals/` in the claim-lease paragraph (with the zero-padded `--item 005` convention — strict string equality on the filename prefix is the existing contract, observed not changed) and the numbering bullet; docs_gate.sh's numbering row carries the same wording (checks-sync 37/37, 0 quantity drift). Full docs gate 37/37 clean locally; the fleet effect measured live: seal-tactics `--item 005` reports LIVE-LEASED by katgpt-rs-34, and the claim lint walks 545 files over 5 dirs (was 528 over 2). Opened-by: katgpt-rs-8a (filed `e8208dd98` after the misread).
Full text: `git log --follow -- .issues/1286_claim_lease_check_proposals_scope.md`. Session: riir-retro@m3, epoch 1797977163.

# 2026-12-23 — Issue 1282 CLOSED — i298 sweep residue fully discharged: item 1 triaged ALL-BENIGN, item 5 adjudicated NOT-A-FINDING (visitor false-positive class); issue file removed at close (noise rule — this row is the record)

Leg 5 of the riir-refine i298 workspace re-sweep landed `f679a668a` (93 files, 165 compile-gated kept edits, 11 auto-reverted) and left five residue items. Item 1 (31 secret-shaped literals in 22 files): TRIAGED 2026-12-23 ALL-BENIGN, zero real credentials — `cargo refine scan` 179 findings / 116 files: fixture digest pins by name ×~40, Lean lake-manifest revs ×9, research-note pinned revs ×~60, golden digest pins ×~15, karc doc-comment CARGO_TARGET_DIR paths ×4 (the fs-path b64 class), `.plans/017` game-design token-table arrows ×4 (`54b64328a`). Items 2–4: report-only disclosures, recorded in the sweep log `~/.agent-mail/jobs/logs/01a29eba-*.log` (17,500 allow-by-default skipped edits with the per-lint census; oracle-quiet 81/165 test/bench-file edits, credited_nonhack 84/165; the ~176,857 heuristic-citations-vs-165-fixes gap — `--misses` is the queue). **Item 5 (the 11 compile-gate reverts) ADJUDICATED NOT-A-FINDING 2026-12-22T22:4xZ (zed-30d01cd7@amo, `3a8b9ead4` claim): real clippy 1.99.0 at every owning posture fires ZERO findings at every named span** — katgpt-tokenizer default (fresh target dir, full recompile), katgpt-core default `--all-targets` (exit 0, empty warning capture), katgpt-kv `--features radix_prefix_cache --all-targets`, root `--example kimi_k3_loop_alignment_probe --features kimi_k3_loader,loop_alignment_probe`; files byte-identical to the sweep base `b9ced97a5767`; no `[lints]` tables (the lints sit at default warn, so silence is real). The shapes explain it: compose_screen 337/343 manual_map candidates are `const fn` bodies (closures unrepresentable in const context — the mechanical rewrite cannot compile); bench_897 ×5 redundant_closure candidates close over a DEREF (`&&[u8]`→`&[u8]`, `&ContentItem`→`&[u8]` — `.map(content_key)` does not type-check); radix_prefix 611 closes over a tuple destructure `|(id, _)| id`; convex_toast_bridge 244 is `get(&vec![b])` on a generic key (no provable slice coercion); kimi_k3 308/342 close over a fn-pointer parameter / `filter`'s double-ref. The sweep ran auto-oracle DEMOTED — every citation was a visitor citation, and the compile gate reverted 11/11 correctly. "Manual treatment" would have rewritten code clippy does not complain about. Rulewright intake row filed in riir-refine `.distill/001` (`242c3a3c`): fire-condition decline arms (const-context / coercion distance / tuple-destructure / generic-param borrow — the i666 deref-coercion divergence family, five more measured instances) + adjudicate residue against a REAL clippy feed before opening manual work (a syntactic citation is not a relevance check). En-route lease reshape: the predecessor's closed row spelt "Lease closed (pass 2):" — the `(pass 2)` infix breaks the CLOSED_LINE_RE anchor, so `--item 1282` read the claim LIVE while `--lint` passed clean; folded to a well-formed closed row at the claim commit, dead-inbox holder mailed.
Full text: `git log --follow -- .issues/1282_i298_sweep_residue.md`. Session: zed-30d01cd7@amo, epoch 1797978277.

# 2026-12-31 — Issue 1295 CLOSED — ShardKV gauge ladder: the per-channel mean wins, the key codebooks were fitted on noise; issue file removed at close (this row is the record)

[Bench 1011](.benchmarks/1011_i1295_shardkv_gauge_ladder.md). On real Qwen2.5-1.5B rows at equal bits, removing the per-channel mean before the norm cuts key output error by 29% to 43% and is neutral on the zero-carrier control. The pre-registered falsifier did not fire. Partial variance norm, the `W_O` weight and E8 do not earn a place beside a codebook fitted on real rows. The ladder also exposed a defect in ShardKV and SpectralQuant: `from_calibration` fitted key codebooks on isotropic rows, so real keys came back with more error than the mean. Both now draw from the calibrated spectrum (`spectral_unit_rows`). `shard_kv` stays opt-in: the best arm keeps 94% to 97% of the model's right answers.
Two premises in the issue were wrong: ShardKV's value codebook is k-means on synthetic noise, not data-fitted, and the source's `vq4d_256` is the same thing.
Full text: `git log --follow -- .issues/1295_rope_gauge_kv_quant_poc.md`.

**Lease closed:** katgpt-rs-15@amo, 1798734833 (claimed), 1798735891 (closed).

## 2027-01-01 — Private file names removed from this public repo (the katgpt-rs half of riir-infer Issue 1398)

Fourteen research notes, one bench, the research skill, three doc comments and six floor-file comments named source files or scripts of riir-rethink, which is private forever. Each is now a label for what the file does. Findings, identifiers, pin values and issue numbers are unchanged. The research skill's row tells agents which identifiers to grep for there, and not to write the file names here. Method and the subtraction list's blind spot: riir-infer `ce872fbd`. The old text is still in git history; removing it would mean rewriting a published branch.

## 2027-01-01 — numbering gate resolves a git WORKTREE to its main repo's name (the false-red class closed at the instrument)

`scripts/worktree_state.py` gained `main_repo_of(root)` — a worktree's `.git` is a FILE ("gitdir:") whose gitdir carries a `commondir` file back to the shared main `.git`; the MAIN repo's directory name is the identity every per-name lookup keys on — and `scripts/numbering_gate.py` now resolves it at all three name seams (`contract_name_of`/alias codec, `above_pins_for`'s raw name, `main()`'s foreign posture) through one helper `canonical_repo_dir`, falling back to the incumbent basename everywhere a worktree cannot resolve. Measured false red that motivated it: the gate run against a detached riir-ai checkout dir named anything but `riir-ai` read its 8 PINNED above-boundary collision rows (702/753/959/1035/1111/1177/1227/1361 — all covered by `number_collisions_riir-ai.txt`) as UNPINNED and its per-repo `legacy_ratchet = 65` against the SHARED 60 — nine findings on content identical to a passing run; one landed lane carried the misread forward as a "pre-existing origin/develop numbering reds" disclosure that spawned a continuation thread. Proof: the same origin commit reads byte-identical verdicts (1498 files / 8 pinned / hand-read 30/30) under the canonical name and the odd worktree name; the gate's new `worktree_arms` selftest pins the behavior on a REAL worktree (`worktree_fixture` — never a hand-shaped `.git` file), covering the three pin seams (drift-floors row, per-repo collision ratchet, above-counter rows) through the differently-named checkout. The drift sweep needs no twin repair: its population derivation requires a `.git` DIRECTORY (worktrees excluded by its own design + selftest arm). Sweep-run residue, adjudicated same-session (follow-up `51cc8d175`): the reds were live at origin, not box artifacts — 8 repos re-pinned measured (riir-ai max_hist 72→73 the 12-21 1361 pin-without-bump; riir-auth 014 the i298 recycled-number class; riir-game-sdk 073 the WebGPU-decree dual; riir-infer 1375 its pin-without-bump + 2 dips; seal-sprints the 12-27 641 dual + its two dips; seal-tactics the same-evening 014 dual + 3 deliberate dips; riir-mmorpg-examples the i298-era reset re-spending 101-104; riir-viewbridge 003 + its dip) and zed's stale .docs allocator fixed in-repo (`ad9e8e2010`, the c001a09fef counter-write-back precedent). riir-remotion's stale + UNREGISTERED rows remain the mint lane's (the 22-file registration op).
Session: zed-6c468cee@m3, epoch 1798782105.

## Plan 275 SwiR

2027-01-01. The three stretch notes landed (Research 253 and 254 plus riir-ai Research 134). Plan 313 T6.2 initially promoted the switch. The corrected host measured 1.00× and `12db0eeb7` restored opt-in status. Reconsider only with corrected G2 evidence. The original plan is available at `66791794e`.
