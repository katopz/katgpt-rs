Compacted 2026-11-20: every heading kept verbatim, bodies <=2 lines of durable facts; full pre-compaction text in git history (pre-compaction HEAD 3017bee90).

## Issue 1259 (filed 2026-11-30 → closed 2026-12-09) — HilbNet transport findings: T1/T2/T3 LANDED (`2fafb5718`, `44f70a0df` — sheaf holonomy diagnostic, Hodge residual classes, Davis–Kahan certificate, all through the shared DEC operators); T4 routed → riir-ai 1306 (CLOSED, INCUMBENT HOLDS — Householder adapter ≤ rank-16 LoRA); the riir-train plan-730 probe G2 INCONCLUSIVE + DATA-DEGRADED (bench 756, `ffa4ff05`).
Re-open: T5 circulant stitching DEFERRED (no vehicle — Plan 391 closed-negative); the moka-degeneracy clause stays UNADJUDICATED — re-open the probe only on a training posture that clears DATA-DEGRADED, never an arena re-run on the same corpus.

## Issue 1263 (filed 2026-12-08 → closed EXECUTED 2026-12-09) — DEC-signature fingerprint over the weight-token lattice POC, executed to its pre-registered gates by zed-ae43be0d@amo (claim epoch 1796765767 folded at removal): primitive `katgpt-dec::lattice_signature` (Theta 256-weight tokenization → per-layer rank-0 Hodge-Laplacian top-8 spectrum + the documented rank-0 closed-form Helmholtz split, parity-pinned vs the CG solver + dispersion; pooled to a fixed 22-dim vector, sequential ascending folds, zero-dep). Zoo eval on WSL's four released eval zoos (40 final checkpoints, ~1.1 GB finals-only — the zoos save every epoch, the ViT zoo alone 86 GB; the gated eval is over the zoo's MODELS): G1 family+domain NN **40/40 = 1.000** JOIN-AT-CEILING (floor also 1.000 — the corpus cannot separate arms; the ≥ bar met exactly), complement falsifier **SURVIVED** (DEC+STATS 40/40 vs STATS 30/40, McNemar exact p = 0.002 — structural signal beyond aggregate stats; the raw concat read 0/0 via a block-scale artifact, disclosed — per-block L2 is the protocol of record), size falsifier UNDECIDED (family ≡ size in this corpus, collinear — re-open on a size-matched cross-arch zoo), G2 PASS 1.03–1.13 s per 25M-param equiv single-core release (bar ≤ 2 s), G3 digest `415c28eff9bcb2de` bit-stable ×6 (after the 1264 fix), G4 token-scan alloc-free into caller scratch / DEC-op scratch disclosed. Verdict: eval-lane instrument, no promotion claim (ceiling tie; the 40-model corpus cannot establish headroom over the floor at benchmark scale). Record: `.research/706_dec_signature_weight_lattice_zoo_eval.md` (highwater 705→706 rode the allocation, dual-allocation + numbering gates GREEN). Eval example `crates/katgpt-dec/examples/i1263_zoo_eval.rs` (hand-rolled safetensors reader — F32/F16-exact-widen/I64-loud-refuse; JSON-subset header parser; katgpt-dec stays zero-dep) + cross-process pin test. File removed per noise-reduction; full text: `git log --follow -- .issues/1263_dec_signature_weight_token_lattice_fingerprint.md`.

## Issue 1264 (filed 2026-12-09 → closed FIXED 2026-12-09, same commit as the fix) — `graph_laplacian_grid_into` boundary defects found by the 1263 eval's G3 gate: (1) **OOB read (memory safety)** — the top/bottom boundary rows hardcoded `has_up`/`has_down = true`; at h = 1 (the pos_embed class: `[1, N, D]` → `grid_2d(C, 1)`) both entries are the same row and the flags read one full row PAST the allocation (y=0's down) and one BEFORE it (y=h−1's up) — ASLR-dependent garbage, the SAFE-fn-reads-OOB class of the 2026-09-11 katgpt-types simd fixes (`99afbab9`); surfaced as ~30%-of-runs cross-process digest flips on exactly the two ViT checkpoints carrying pos_embed, isolated per-layer to tensor ti 151. Fix: flags derive from `h > 1` (degree arithmetic already follows the flags — the row degenerates to the correct path-graph Laplacian). (2) **wrong degree at w = 1 (correctness, silently wrong Laplacian)** — the left/right column branch hardcoded `deg = 3.0`, true only when both x-neighbors exist; found by the orientation pin (one-row vs one-column path spectra disagreed, column read λmax 5.85 vs analytic 3.99). Fix: deg = `2 + has_left + has_right` from the same flag pattern (`w > 1`); behavior change confined to w=1 grids. Regression: `single_row_lattice_stable_and_analytic` (bit-stability + the analytic path ladder BOTH orientations — the flip class cannot pass it). Post-fix: katgpt-dec lib **260/260**, clippy −D clean all-targets, 4 consecutive full-eval runs bit-identical. File removed per noise-reduction; full text: `git log --follow -- .issues/1264_graph_laplacian_h1_out_of_bounds_read.md`.

## Issue 1254 residue (fixed 2026-12-03, `2c7ba255851f`, zed-79331213@amo) — the enablement's self-test was RED on posix since `5a8074c8f`: the os.name branch reused the Windows backslash-glue template on posix roots, where `\` is a filename character (`r\a.rs` != root component `r`, relpath climbs `../`) — every Layer-7 invocation on macOS/Linux exited 2 before the real pass ran. Fix: each platform plants its OWN real spellings (Windows arm byte-identical), plus the two Windows-specific parser branches (`\\?\` strip + drive-letter regex) carry classification-only cover from any box. Measured: selftest exit 0 + the real pass green on amo (PASS 2987 files, 0 drain-list pins); no Windows re-run owed (win-arm strings compute identical).

## Issue 1255 (filed 2026-11-30 → closed DISTILLED 2026-11-30) — distillation lead: Streaming Attention Approximation via Discrepancy Theory (arXiv:2502.07861, BalanceKV, NeurIPS 2025): read + cousin-swept + verdict **GAIN, issue-only**. BalanceKV = discrepancy-balanced streaming KV selection: SoftmaxBalance partitions the cache into exp(⟨k,q⟩/√d)-balanced halves via the Self-Balancing Walk (Alweiss 2021) on the exponential feature map (kernel trick, φ never materialized), MergeAndReduce for streaming, value-norm bucketing + softmax-denominator twin (v≡1) + key mean-shift preconditioning; ε-guarantee (Thm 3.1) + space lower bound Ω(min{1/ε², d·e^{2r²/√d}}) (Thm 3.2, INDEX). Fully modelless (Path 0 clean — every component closed-form; no riir-train deferral). Cousin sweep instrument-checked (rg unavailable in this shell — the Plato's Key trap — all sweeps via the workspace grep tool, flashmemory canary first): ZERO discrepancy-math prior art in-workspace; the KV-selection slot is the repo's most crowded (13 katgpt-kv backends + usage-rate/differential/sink-window policies + FlashMemory + the REGISTERED rand_keystone null, Research 531); BalanceKV is the only geometry-only (no attention signal, query-agnostic) selector and the only one carrying an approximation guarantee. Deciding datum: the paper's own NIAH 0.99 vs uniform 0.90 at MATCHED keystone protection vs LongBench only +0.1..+0.7 over unpinned uniform — the `beats_random_prompt_pin` comparison is the deciding axis and is UNMEASURED for this class. Consumer seat exists but unpulled: riir-infer `src/deltanet/kv_evict.rs` (Issue 012, measurement-only, live-verified this session); riir-ai 882 record closed+removed 2026-11-05. Files: `.research/699_BalanceKV_Discrepancy_KV_Selection.md` + `.issues/1256_balancekv_balance_arm_port.md` (the port task: katgpt-core `kv_eviction::balance` under the `attention_memory` umbrella — no new feature key, the feature-cap law — seeded-SBW determinism (local-only classification; pinned for bench reproducibility), pre-registered proof path — null ∧ differential ∧ balance at matched budget+protection on the needle gate + runaway_gate + relative-error-vs-uniform, falsifier = losing to uniform at equal budget → demote same-commit). Research 327 (riir-ai) + 608 redirect lines re-pointed 1255→699/1256; Research 531 carries the one-line redirect. Lease zed-m3-research (epoch 1796055550, pushed `8a70b4557`) folded at removal. File removed per noise-reduction; full text: `git log --follow -- .issues/1255_streaming_attention_approx_distill_lead.md`.

## Issue 1254 (filed 2026-11-29 → closed LANDED 2026-11-29) — fmt_gate on Windows misread the cargo-fmt os-error-206 crash as BLIND, then the gate was REWRITTEN to work on Windows at all: `cargo fmt --all` passes the whole workspace file list through ONE command line and 2,978 tracked `.rs` blow the 32K CreateProcess limit (rc=1, empty stdout — a crashed instrument the old branch order read as BLIND; per-crate `cargo fmt -p` no rescue: katgpt-core alone is 1,105 files ≈ 77 KB of args inside cargo-fmt's internal rustfmt invocation, and files after `--` are OPTIONS so no sub-crate chunking exists). NO-VERDICT half `32642a9ca` (the rc=1-empty-listing check moved ABOVE the blind floor). Windows enablement `5a8074c8f` — the gate drives rustfmt DIRECTLY, chunked (16K-char / 128-file budget), in TWO PASSES: (1) roots = workspace target `src_path`s from `cargo metadata --no-deps` — the exact cargo-fmt population, so prior cargo-walk verdicts (macOS tier-1 PASS) stay comparable; (2) ORPHANS = tracked `.rs` − vendor/ − `@generated` − seen — the files cargo fmt never visits (include!-ed neighbors, unreached modules) that could drift forever under the old instrument; the bucket count is PRINTED on every verdict as the measured delta. Exclusions counted+printed: vendor/ (tracked_walk) and `@generated`-header files (measured: katgpt-device-verify `vectors_data.rs`, include!-ed, the generator would revert a hand-format; its `gen_vectors.rs` example NOT excluded — the marker sits in its emit template, not its header; a generator emitting default-styled output is an OPTIONAL follow-up, never filed). Per-chunk NO-VERDICT classes: a stderr `Error` line (measured silent-skip shape: rc=1, "Error writing files: failed to resolve mod", other files still listed, the broken input never reported — caught by the per-chunk COVERAGE check, every input must appear in the walk output), rc not in (0,1), rc=1-empty-listing, missing input. Guards: `rustfmt --version` printed on the verdict line (rustup proxy at cwd=ROOT keeps the toolchain pin), workspace editions != {2024} → NO VERDICT. Parser is path-ANCHORED (stripped `\\?\`, `/`, or drive letter; never ".rs-suffixed") because rustfmt -v prints a `Using rustfmt config file ... for <file>.rs` line PER INPUT ROOT that a suffix predicate misreads (verdict round-1 finding). Verdict lane: Claude REVISE round 1 (all findings measured on this box, revisions landed), session `4e6b707a`. First real Windows verdict same day: 8 UNPINNED — `swizzle_lookup.rs` (48d69999b rescue) + 7 `loop_depth_ood*` fixtures (f73041393, i1248 T1), all landed on Windows-side sessions under the blind gate — formatted `6b5204ee4` (blame-ignore row this commit) → **PASS 2,975 files / 11.5 s** (4090 box, 16-core i7-13700K, AC, load <8/16, GPU busy with another lane's exclusive job — CPU-only gate; the chunked walk costs the same as the old cargo walk because rustfmt walks mod-trees itself). macOS re-measure: any amo housekeeping pass over the same population. File removed per noise-reduction; full text: `git log --follow -- .issues/1254_fmt_gate_windows_os206_blind_not_no_verdict.md`.

## Issue 1253 (filed 2026-11-29 → closed LANDED 2026-11-29) — `mla_backward_token_with_cache_grads`: the per-position KV-cache-entry gradient export (riir-train Issue 618 T0.b's blocking prerequisite): `faef7de5d` — the additive out-param sibling over `mla_backward_token` (the `_with_input_grad` precedent; None posture bit-identical delegate): armed, the PRE-consumption accumulators (`d_c_kv_normed_all` pre-rmsnorm, `d_k_r_all` pre-inverse-RoPE — exactly dL/d(cache entry), the cache storing post-rmsnorm latent + post-RoPE key) fold into caller slots with `+=`; `kimi_k3_backward_sequence_with_cache_grads` pass-through with `MlaCacheGradsExport` slots per MLA layer (forward layer order) — full buffers (all readers) + DIAGONAL buffers (call-t's self-read only; the split a cross-iteration writer routing needs, full−diag = context reads). Gates: mla_backward_grad_check 7/7 (slot nonzero/shape at the riir-train toy dims kv8/q8/2heads/nope; None bit-identity exact-f32 across every grad + all_dh; `cache_grad_export_matches_finite_difference` — central differences on `cache.latent_kv[j]`/`cache.rope_key[j]` injected after token j, exported slot matches within the 3e-2 band, ctx-nonzero counter-proof). Existing batteries untouched-green (spec-match 8, kimi_k3_backward lib 244, default 213). Consumer LANDED same day: riir-train `ouro_looped_backward_capture_cache` + the writer-routed compose (writer identity CENSUS-CORRECTED — surviving entries are the LAST iteration's writes, not iteration 0's; pinned bitwise) + the KV-entry FD gate on the exact two-term identity fd = ctx + dot(d_iters, Δinjected) — record: riir-train plan 721 / issue 618 (T0 COMPLETE). File removed per noise-reduction; full text: `git log --follow -- .issues/1253_katgpt_attn_mla_cache_grad_export.md`.

## Issue 1251 (filed 2026-11-28 → closed LANDED 2026-11-28) — constrained (RoPE-commuting) orthogonal Procrustes for katgpt-spectral (the 1250 arm-B T6 substrate gap): the lawful KV-sharing family is the per-frequency 2×2 block-diagonal subgroup — planar rotations commute with RoPE exactly at every position/frequency. `0a040820e`: `rope_commuting_procrustes`, closed-form per-pair Kabsch angle `atan2(m₁₀−m₀₁, m₀₀+m₁₁)` (O(nd), cheaper than the unconstrained O(nd²); det=+1 always; exact-zero off-blocks; `OddDim`/`DegenerateAnchors` refusals; Issue-940 ordered folds). `5c36156d4`: `rope_commuting_procrustes_paired` — the real consumer checkpoint (Ternary-Bonsai-2.5-27B `qwen35` arch: partial RoPE 64/256, pairs (i, i+32), the NeoX/llama.cpp rotate-half convention) exposed that the adjacent-only form cannot express it, so the generalization takes an EXPLICIT pair list (`EmptyPairs`/`OverlappingPairs`/`PairOutOfRange` refusals; odd `d` legal — unlisted dims stay exactly identity); the adjacent form delegates with the adjacent list, pinned bit-exact (G8). Commutation pinned BIT-EXACT at the 2×2 block level (two-term sums of commutative products) + 1e-4 on real vectors (sequential application rounds intermediates — the structure test is the carrier). 113/113 under the EXISTING `orthogonal_procrustes` feature (no new flag, the cap law); clippy −D ×3 postures; rustfmt clean. Consumer: riir-infer `kv_share_align` (`56a0308b`, the 1250 arm-B T5 harness) consumes the landed solve, never forks it. File removed per noise-reduction; full text: `git log --follow -- .issues/1251_constrained_procrustes_rope_commuting.md`.

## Issue 1246 (filed 2026-11-26 → closed FIXED 2026-11-28) — two debug-profile latency-bar suites failed on amo (bench_886 G2a axpy + bench_894 kvarn zip G2 gates): pre-existing, proven at clean HEAD `8619ecffa`; the release-posture adjudication (same day) closed the measurement questions — bench_886 ALL PASS at release (G2a 0.0228 µs vs bar 1.0), bench_894 ALL PASS at release (value 4-bit 2.28× faster; the debug "4× key-arm regressions" were the sequential-debug-A/B measures-the-box artifact in full). Fix-shape LANDED `bb643c0af` (zed-25331aaa@amo, re-claim after the zed-9b1c8276 lease expired unworked): both harness=false GOAT binaries now profile-gate their latency gates with a LOUD debug skip line — debug keeps the profile-independent gates executing (886: G4a/b/c allocs + substrate readout; 894: G3 12/12 bit-identity + G4 3/3 allocs — no green-zero) and exits 0, release holds the full gate set (the x86 matrix's own "a perf GOAT in debug measures the wrong binary" doctrine; `cfg!(debug_assertions)` branch — no dead_code/unreachable at any posture, clippy -D clean both targets). Verified on amo: debug both suites green-with-skip, release both suites ALL GATES PASS (886 G2a 0.0358 µs / G2b 1.0027; 894 all six G2 gates green). No test_gate floor moves owed (no pinned row runs these targets). Lease folded `8af02d9ea`. File removed per noise-reduction; full text: `git log --follow -- .issues/1246_debug_profile_latency_bars_886_894.md`.

## Issue 1244 (filed 2026-11-24 → closed LANDED 2026-11-25) — `closure_audit` matched-capacity self-prediction gap + the `closure_phase` FSM-agreement arm: T0–T4 complete, GOAT budget PASSED, consumers routed. T0+T1 LANDED `c80cf19e7` (feature `closure_audit`, `diagnostics` umbrella member; fixtures — identity/noise/injection/degenerate plants with TWO earlier Closed-reading plants replaced after the audit explained them: a coupled chain and an equal-ρ mixture are genuinely closed systems; FLAT row-major recordings with EXPLICIT dim/micro_dim — the inferred-dim shape collapsed to zero windows; Cholesky back substitution reads `L[i][j]` — the `L[j][i]` spelling reads the STALE pre-Cholesky upper triangle, found by fixtures printing R² = −8311). T2 spectral sweep `8adb663a9`: the pre-registered 50 ms bar failed twice on implementation waste before passing (gram/rhs rebuilt per λ 142.7 ms → hoisted 60.7 ms → the SPECTRAL sweep via the crate's own ungated deterministic `linalg::symmetric_eig` — gram = V·diag(δ)·Vᵀ, held-out SSE through the trace expansion, per-λ cost O(d²)) — **G2 PASS 38.776 ms median-of-3** at T=10⁴ D=64 release on amo `2e226a91` preflight-clean, [Bench 994](.benchmarks/994_issue1244_closure_audit_g2_budget.md); spectral == direct per-λ Cholesky within 1e-9 on every grid λ (cross-check test); kNN budgets disclosed (full 3.7 s / capped 1.5 s at the G2 corpus — the filing's 0.3–2 s estimate was optimistic at D=64; cap available in-config). T3 phase arm `741d311d9` (`closure_phase` module, same opt-in feature — closure_audit.rs sat at its line budget): runtime-dim/k Lloyd's (k-means++ D² walk first-crossing, strict-< assignment, farthest-point revival + Issue-997 refresh; FIRST-index ties per the task's pin — codebook's deliberate last-max revival divergence documented), average-linkage agglomerative over its own lower cap, pairwise NMI across every pair of ≥5 pinned seeds typed Stable/StochasticBelow on the MINIMUM (never promoted on one seed), `normalized_mutual_information` public (arithmetic-mean normalization, clamped), `phase_agreement` typed Agrees/Disagrees/StochasticBelow with a loud DegenerateReference refusal; fixtures 8/8 (planted Stable+Agrees at the 0.8 floor, noise StochasticBelow, identical-states collapse all-tie-to-0 and refuse Stable, bit-identical reruns, stride disclosure, NMI units, refusal battery); closure_audit suite 15/15 unchanged. T4 hand-off: riir-refine `.issues/256` claimed by its own lane (zed-8895fce6@m3); riir-ai `.issues/1259` stale blocked-on-T1+T2 line updated to UNBLOCKED + names the phase surface (`fbc75a422`, unclaimed — pickable). Lease katgpt-rs-m3-zed@m3, closed inside its window. Commits `c80cf19e7` + `8adb663a9` + `741d311d9` + docs `d30fac0fd`/`c31c4add5`; Session: zed-closure-t3@m3. File removed per noise-reduction; full text: `git log --follow -- .issues/1244_ret_closure_audit_primitive.md`.
## Issue 1239 (filed 2026-11-22 → closed LANDED 2026-11-25) — conditioned-KARC correction bank (`karc_conditioned_readout`, rank-1 readout corrections keyed by an exogenous condition): T1–T5 complete, GOAT PASSED, feature stays opt-in, runtime consumer routed to riir-ai. Implementation LANDED `297f9412a` inside the `estimators` umbrella in katgpt-core (NO top-level feature — the 296/300 cap law; no `implies karc_forecaster` — Plan 635 baked it always-on; `crates/katgpt-core/src/karc/conditioned.rs`, 7 unit tests; ascending-sequential fold order per the Issue-940 law). `c` source PINNED pre-run: an EXOGENOUS regime label, schedule-derived — independent of the residual σ-gate by construction (the degenerate-into-A2 design-failure clause never fired); `g_b` an EWMA relative-gain σ-gate on each correction's own keyed residual (split-conformal in SHAPE — disclosed, the full calibrator never wired). GOAT cell PASSED [Bench 993](.benchmarks/993_issue1239_karc_conditioned_readout_goat.md) (amo `56176ff0`, release): G1 true (A4 keyed σ-gate WIN −1.894 pp; A5 honest-wide not-WIN — the branch claim survives the wide control), G3 both abstention legs, G2 1.420×/1.139× ≤ 1.5×, G4 alloc-free 2/2; attribution caveat HONEST — the σ-gate win ties the A1c keyed-bias control (+0.75 pp), so the FIXED-gate A3 (−3.443 pp) is the promotion-bearing arm; no bench_preflight PROVENANCE line in the suite output (disclosed, mitigated by the interleaved-median wall + the independent m3 dev-loop agreement). Promotion ceiling honored: DEFAULT promotion gated on the real-corpus consumer cell, so the DEFAULT-proposal was NOT filed — the RUNTIME follow-up filed instead as riir-ai `.issues/1260_karc_bridge_condition_keyed_corrections.md` `a93954952` (KarcCell condition-keyed corrections beside `npc_directions`, opt-in `karc_conditioned_runtime`, unarmed boot byte-identical; consumer seams `expand_into` + `replace_correction` landed `69b905b21`). Lease zed-c1eaccc4@m3, closed inside its window. Commit this one; Session: zed-c1eaccc4@m3. File removed per noise-reduction; full text: `git log --follow -- .issues/1239_conditioned_karc_correction_bank.md`.

## Issue 1230 (filed 2026-11-19 → closed EXECUTED 2026-11-19) — shared-checkout stale dirt: 9 regressive files (mtimes 11-17 22:50 .. 11-18 23:29, nothing newer) blocked `git merge --ff-only` while duplicating landed content — boundary-guard/SKILL.md held the 511th-era run table (committing the dirt would have reverted the 512th–519th landed rows), doc-sync/SKILL.md a MIXED buffer matching no blob (census hunks current, 4 landed 11-18 run rows missing), vocab.md + 5 research notes missing later-landed PASS-Redirect/vocab lines. Verified no-unique by two independent adjudications (the i932 + plan-019 T4p lanes); the hazard survived ~20h across multiple as-found passes because the sibling-WIP rule bars an adjudicating lane from reverting tree state — the recipe-in-issue pattern converts that re-adjudication loop into one execution. Executed claim-first by the third lane (zed-plan019t4p-hygiene@amo): lease `73d0d097f` pushed BEFORE the discard; shapes re-verified at execution time (upstream had moved once inside the paths — the 520th row, never on disk, ff-borne); step-0 buffer source verified DORMANT (mtimes stable 7.5h+ of multi-lane activity, zero re-dirty in the post-discard watch) then `git checkout --` the 9 + ff-only `319d0b052..73d0d097f` (4 upstream landings + the landed run rows back on disk); the owed i932 riir-ai scoped run (exit 0, 89 edges, ~06:3x +07) recorded post-hoc as the boundary-521st, this unit the 522nd + doc-sync pairing row; numbering gate PASSED fresh. The f05d6fc98 orphan adjudication (dual-landing twin of upstream `7eb3d047f`, never published) rides the issue's git history — recorded so no lane re-adjudicates it. Commit this one; Session: zed-plan019t4p-hygiene@amo. File removed per noise-reduction; full text: `git log --follow -- .issues/1230_shared_tree_stale_dirt_regressive_run_rows.md`.

## Issue 1219 (filed 2026-11-15 → closed FIXED 2026-11-18) — dash_attn-only posture dead_code on `from_ref_major`: the 11-15 evidence addendum FALSIFIED the filing bisect (two lanes, direct execution + structural — the warning fires at EVERY commit since the sidecar lane's birth `917c06c83`, not a `42adf44ec` regression; the constructor is genuinely unreachable at dash_attn-only by design, its sole caller `chunk_summary_sidecar.rs:240` gated behind `zha_chunk_sidecar` since birth). Fix = the addendum's direction (2)+(3): file-local `#[cfg_attr(not(feature = "zha_chunk_sidecar"), allow(dead_code))]` on the constructor naming its one caller + posture (comment-guarded, never a crate-level allow), + the standing fence `scripts/clippy_posture_gate.sh` (narrow-posture rows `pkg|features` — dash_attn + zha_chunk_sidecar at -D warnings; `--canary` compiles a scratch unused-fn crate and asserts the -D floor FIRES, so a future inert-clippy/toolchain change cannot turn the rows vacuous-green; no errexit/EXIT-trap by design — no abort window to launder). Adversarially validated: attribute temporarily removed in-tree → dash_attn-only clippy exit 101 with exactly the i1219 error → restored → gate exit 0 both rows + canary live. Tests: dash_attn-only 168/0, zha 178/0 (floors, receipt 165/36 + adds since), rustfmt clean. Commit this one; Session: shikuwa-4090-i1219fix. File removed per noise-reduction; full text: `git log --follow -- .issues/1219_dash_attn_only_posture_dead_code_after_42adf44ec.md`.

## Issue 1228 (filed 2026-11-17 → closed LANDED 2026-11-17) — reward-census instruments: the four closed-form measurement primitives landed as opt-in `reward_census` joining katgpt-core's `diagnostics` family (amo-zed, 1794956551). I1 `td_delta` (general Bellman form, `RewardSpec::SparseTerminal` the DEFAULT instance — per-step consumers must name rewards) + `td_significance` (z_α·σ̂/√K gate) + `k_budget` (the inverse); I2 `overlap_null` (exact hypergeometric tail over the SHARED `special_fn::ln_gamma` — the implementer note RESOLVED: the module is ungated pub(crate), the comment overstated; f64 p-value kept — f32 would quantize the 1e-3..1e-12 tail; the exhaustive 8-choose-3×4 fixture pins < 1e-12); I3 `pruning_knee(_sorted)` (max-distance-to-chord, typed `NoKnee` at the 0.05-prominence floor; the DRY read VERIFIED no knee/elbow detector existed in log_frontier/subspace_phase_gate — new first-of-kind substrate); I4 `behavior_readout` beside the shipped constructor in katgpt-pruners (same `future_probe` gate, no new feature): `auc_mann_whitney` (ties ½, first-index) + `ReadoutError::NoSignal` — the no-signal arm WIDER than ZeroNormDirection (a non-zero direction ranking in-chance on its own samples refuses; 512-sample falsifier — small samples flatter in-sample directions). Fixtures: Bayes-bound (AUC ≥ Φ(d′/2) − 0.05), planted-8-of-64 knee recovery, dense/flat NoKnee, K-budget identity, both refusal batteries — 8 core + 10 pruners green, clippy −D clean at the touched postures, rustfmt clean. NO GOAT claim (ungoat discipline): promotion per-primitive on a wired consumer's pre-registered gate (mb_value Issue 767, reflex ESC Issue 122, future capture lanes). Feature row joins the `diagnostics` aggregate (no new top-level flag — the feature_cap law; count 292→293 keys). Commit `a93fa73ef`; file removed per noise-reduction; full text: `git log --follow -- .issues/1228_reward_census_instruments.md`.

## Issue 999 (2026-11-12 → closed DEMOTED 2026-11-17) — R/S lens fit-and-validate PoC (neuron-lens distill, Research 666): the pre-registered verdict DEMOTED the primitive for our stack. T1–T2d LANDED riir-infer `16d50c46`/`11fb57de`/`c85210fa`/`d4cf53c8` (RelP hand-rule op maps + attention/GDN TRUE-derivative maps + doc-level stack fit/reads/G1–G4 gate harness, feature `lens` = ["deltanet_inference"]; the T2d parity pin found + fixed a real T2c conv-tap-order flip). T3 real-corpus fit LANDED `0f796e6c`, completed 40/40 docs (Qwen3.5-0.8B f32-dequant, blake3 `cf5915f5…`; G3 stability FAILED at fit time: max_rel_k 0.1168 / j 0.4756, bar ≤ 0.06). T4 gates cell LANDED `2ec0245e` with a REAL read-orientation fix (`s_scores_into`/`r_read_delta_into` transposed vs the production store; identity fixtures transpose-blind; the running fit unaffected). T5 verdict (zed-amo-i999verdict@amo, collected from the lapsed lens3 lane's artifacts after its 13:44Z lease expiry): **G1 hit 0.00088 vs bar ≥ 0.25 (masked 0.0646 vs the random-K null 0.309 — the real fit is ~5× WORSE than random once the frequency confound is removed); G2 mid-band pooled r 0.400 vs bar ≥ 0.45 with control 0.047 vs ≤ 0.04 — both legs fail (honest positive: monotone depth gradient 0.11→0.69, late layers alone clear the bar — one line for any future re-scope, not a rescue); G3 fail above; G4 PASS (library)**. Disposition per the issue's own law: `lens` stays opt-in, promotion dead, the riir-infer-laya stability lane's deferred "headful lens variant" REFUTED-BY-VERDICT. Raw numbers + the reading: Research 666 §7 PoC Addendum. Artifacts: `~/lens_t3_run_backup/` (fit + `t4_gates.json` + `t4_g1_poles_L0.json`; box state PROVENANCE AC, amo M5 Ultra). En-route: the lens3 session's cond_geometry.rs residue adjudicated formatting-only (rustfmt-canonical, landed `66df9fd5c`); a stray untracked `NUL` junk file (61 B agent-mail error, redirect accident) removed. Session: zed-amo-i999verdict@amo. File removed per noise-reduction; full text: `git log --follow -- .issues/999_rs_lens_fit_validate_poc.md`.

## Issue 991 (2026-11-09 → closed NEGATIVE 2026-11-11) — attractor fixed-point early exit: the census REFUTED the premise at the shipped postures. T1 census arm LANDED (`KATGPT_BELIEF_CONVERGENCE_CENSUS=1`, exact-literal arming; residual ‖s_{t+1}−s_t‖ observed per inner iteration inside the K>1 loop; armed path BIT-IDENTICAL to disarmed — micro_belief_demo stdout diff empty; `ConvergenceDetector` + `residual_l2` + `CensusSnapshot` in `katgpt-micro-belief/src/convergence.rs`; re-open instrument `examples/convergence_census.rs`, root `[[example]]` row, required-features `micro_belief`). T2 fixture gate PASS: contraction fixture fires at the analytically-predicted step 22±1, non-contracting never fires, window-2 semantics pinned, cost bar 0.8 ns/call at dim 32 (release, M3 Max AC, load 2.74) vs the ≤500 ns bar. T3 verdict: **mean_exit is K-independent everywhere defined** (coherence 9.98, sine_dim32 8.33, rand_dim32 12.67, const 1.02 — stable across K=16/32/64) but **at the callers' real posture (K=3) NOTHING converges before K** — crossed=0.000 on every signal-bearing family (coherence seq, sine, uniform-random, both dims); crossing begins only at K=8–16 postures no caller sets. The one exception is the degenerate constant-input bench posture (converges at iteration 1, mean_exit 1.02) — a static world is exactly where deliberation does nothing; not a rescue of the lever. Per the issue's own pre-registered T3 law: negative recorded, issue closed, T4 (early-exit arm) never opened. The instrumentation ships as the standing re-open census (one command re-runs it). Session: zed-m3-idle-991. File removed per noise-reduction; full text + the full census table: `git log --follow -- .issues/991_attractor_fixed_point_early_exit.md`.

## Issue 031 (2026-11-10 → T2 wiring LANDED; G3 stays open) — the adoption/retention regression gate at instinct's LaneSlot swap seat: opt-in `adoption_gate` forwards katgpt-core/adoption_gate; per-suite 32-entry decision windows captured at /decide (post-response, single-question form); the swap seat probes the loaded challenger over the outgoing window, a KEEP verdict refusing with typed 409 `swap_regret` (force bypasses; A2's epoch check untouched — the gate can only KEEP); promote-only `INSTINCT_ADOPTION_GATE` + calibration envs; byte-identical off (G2). Landed `5e5156e` (default 160 + feature 165 tests, clippy -D both postures). Resumed from the takeover-salvage branch `wip/salvage-i031-adoption-gate` per the claim's own resume point; the branch can be deleted post-landing (content landed; the fix deltas are in the landing commit message). G3 = the persisted-window real-swap measurement, that issue's own follow-up.

## Issue 994 (2026-11-10 → closed AGREE 2026-11-10) — adoption_gate tie rule on destructive consults: the tie goes to the INCUMBENT. Filed from riir-refine Bench 148's G3-b FAIL (the α=1 zero-rejection endpoint degeneracy: 5 α-flips, all the exact-tie class) + the delegated owner's default-α widening (riir-instinct demote PROCEEDED on 0.97059 = 0.97059, demoting a rule carrying an accepted fix on a no-evidence window). Landed: `TIE_GOES_TO_CHALLENGER = false` with `decide()`'s comparison SELECTED by the constant (`>` / `>=`) — the delegated-owner verdict's correction (session `4f46f545-8eb9-433f-a10a-e775957bff06`, AGREE round 1): a plain `&&` on the constant would disable adoption entirely; the reshaped fixture's strict-improvement arm guards that class. Ties Keep (no-evidence windows decline, decline-first); strict improvement adopts; consumers (riir-refine demote/readmit/seat-swap) — only `demote_verdict` maps the decision; the all-rejected tie demote now REFUSES. Pre-registered bars for the next G3 re-run in plan 633 T3.1. Digest-keyed holdout hardening deferred. File removed per noise-reduction; full text: `git log --follow -- .issues/994_adoption_gate_tie_rule_destructive_consults.md`.

## Issue 982 (2026-11-05 → closed FAVORABLE 2026-11-10) — cross-path delta census + long-horizon byte-exactness soak premise gate (arXiv:2611.05345): T0 RAN EXACT-ZERO — the premise gate DECIDED favorable. Rig job `01a1c1cc`/run `7d80ae88` (4090 EXCLUSIVE lane, exit 0, test 153.01 s; qwen38-27b dbirks Q4_K_M; harness `16c7bca69`'s chained `plan614_phase2_t0_batch_invariance_census`, widths 6/8 alternating, positions 2048→2096): **8/8 legs BIT-EXACT ⇒ the verify launch's logits are batch-invariant vs serial for these shapes on this GPU/driver** — the paper's noise-channel premise does NOT hold on our stack at the censused space. Per the issue's own pre-registration: the "lossless by construction" sentence SPLIT in riir-infer plan 623 T5.1 (`e10354f` — per-step losslessness = structural AT THE CENSUSED SPACE; whole-trajectory identity = Bench 973's 2048-token bar, confirmatory-only beyond); riir-ai plan 614 census row `e45ac6203`; T1 dead-as-motivated, T4 confirmatory-only, T2 subsumed by G-determinism's on-box pin, T3/T5/T7/T8 unmotivated/moot; T6 (TV(p,q) emission + the Plan-200 E[TV] EMA) recorded UNPURSUED (cheap independent, recoverable via this file's git history). En-route same lane: the expired m3 lease folded + the claim cycle (`d5e49f1b9`/`744fb2bea`), the 4090's missing `riir-grams` sibling healed via the bundle lane + `sync-repos.cmd` updated (`c03a2363e`), boundary-guard 362nd/363rd rows. Session: amo-idle-i1191mid@amo. File removed per noise-reduction; full text: `git log --follow -- .issues/982_slot_noise_census_premise_gate.md`.

## Research 649 fold (2026-11-06) — probe_circuit_grammar demoted into weight_edit_overlay: the lane's own pre-registered demotion law fired (the twinarm consumer PoC's G1 value claim failed — riir-instinct record 0064, instinct `b98e759`; FOLDED banner `83ed31257`). Mechanical half LANDED `abbb22d57`: module → the carrier submodule `weight_edit_overlay::probe_circuit_grammar` (no zombie feature; 728 → 727 total flags), PoC battery re-keyed to `weight_edit_overlay` as the attribution record (9 module tests + 6 PoC tests green, clippy clean, count/comment/label/required-features gates green); record surfaces updated (Research 649/653, Bench 978 fold note, catalog §weight_edit_overlay).

## Issue 980 (2026-11-03 → closed 2026-11-04) — WeightEditOverlay — reasoning-authored, gate-gated weight-edit lane (Research 648 modelless half): DONE — T1–T6 LANDED `b0f1ed615`, GOAT G1–G4 PASS [Bench 976](.benchmarks/976_issue980_weight_edit_overlay_goat.md); opt-in per the no-default-consumer rule (metabolic_gate precedent), promotion consumer-gated (the serving rung is veto-gated, Research 648 §4). Lease zed-agent@m3, landed inside the window. File removed per noise-reduction; full text: `git log --follow -- .issues/980_weight_edit_overlay_lane.md`.

## Issue 979 (2026-11-03 → closed 2026-11-04) — adversary-aware serving gate — regret-gap switch + V-drift detector + de Bruijn certificate PoC (arXiv:2603.28499): DONE — T1–T4 LANDED `015717c8d`, GOAT G1–G4 PASS [Bench 977](.benchmarks/977_issue979_regret_guard_goat.md) (deterministic-BR probe frozen 0.9995 → served 0.158; G2 18.8–31.9 ns/round via ab_timing; G4 0 allocs/50k rounds; honest negative-class battery −0.12..−0.19); opt-in, promotion consumer-gated (needs a lane with a firing case + incumbent-silent ground truth; T5 consumers recorded per repo). Lease zed-agent@amo, landed inside the window. File removed per noise-reduction; full text: `git log --follow -- .issues/979_regret_gap_gate_poc.md`.

## Issue 977 (2026-11-03 → closed 2026-11-04) — EGM fresh-context review adoption set (paraphrase gate, not-run disclosure, plan readiness, semantic drift): DONE — T1–T4 LANDED `1887ce91b` (research SKILL.md §5 paraphrase-first step 0 + reviewer-failed `not run` disclosure; §1.57 implementation-readiness audit with worked proof on plans 632/626; doc-sync Step 5.5 semantic-drift lane; skill-size compression rode the same commit, research SKILL.md 80,754 B ≤ 81,920 gate; docs gate 36/36). Lease zed-agent@amo, landed inside the window. File removed per noise-reduction; full text: `git log --follow -- .issues/977_egm_fresh_context_review_adoption.md`.

## Issue 973 (2026-10-29 → implemented 2026-10-30) — relaxed acceptance policy for speculative verification (arXiv:2610.26693 adoption): IMPLEMENTED — opt-in `nucleus_accept`; policy + G1a/G1b/G1c + planted arm + fixture A/B DONE ([Bench 973](.benchmarks/973_issue973_nucleus_accept_ab.md)). Two scope extensions deferred (need a K×K-proposal drafter / a real-model wall clock). Not promoted: no consumer lane has adopted it yet; the quality calibration closed measured-negative 2026-11-09 (riir-ai Issue 1142: best admissible ρ=0.8/ε=∞ +23.9%, under the +25% G2 floor, math-family-vetoed above — riir-ai Bench 1169). Modelless track of riir-train Research 484. File removed per noise-reduction; full text: `git log --follow -- .issues/973_relaxed_acceptance_policy.md`.

## AGENTS.md compaction (2026-10-30) — dated incident arcs moved out of the operational doc

Repo births: riir-rethink 10-03, seal-std 10-07, riir-refab 10-11, jup-tool 10-14, seal-render 10-21, seal-game-editor + zed 10-27. RETIRED (obsolete per owner call): jup-tool 11-02, mmorpg-remaster 11-12 (sprint!019; data crates moved to seal-game-editor `tools/`); local copies archive to `git/obsolete/`.
Per-instrument "measured on day X" narratives left AGENTS.md (105KB to 58KB); the rules stayed.

## Issue 974 (filed + closed 2026-10-30) — walk-proximity context ranker lifted to katgpt-core (riir-neuron-db issue 640 T7 ledger): CLOSED — T1–T4 LANDED `d5c7c3da8` (filed `74090cbe8`); opt-in `walk_rank` (`crates/katgpt-core/src/walk_rank.rs`): `WalkGraphView` trait + stage-1 visit-count ranker + stage-2 budgeted context, BLAKE3 per-walk seeds, as-of guard before sampling. GOAT PASS [Bench 974](.benchmarks/974_issue974_walk_rank_goat.md): G2 ≈ 0.29 ms/call worst (36× under bar), G1 identity asserted every timed iteration, G4 alloc gate green. ndb `walk_rank` re-exports at the same paths. Not promoted — ndb is the only consumer. File removed per noise-reduction; full text: `git log --follow -- .issues/974_walk_proximity_primitive.md`.

## Issue 972 (2026-10-29 → closed 2026-10-30) — cross-tail interference instrument (Nestor forgetting law × sst_certified, Research 639): CLOSED — T1–T5 LANDED, `katgpt_core::sst_cross_tail` `e5ee29c8c` (behind the SAME `sst_project` gate, no new flag; re-export beside sst_certified): `cross_tail_interference[_into]` over two same-anchor `TailFactor`s, refusal classes mirroring `compose_tail_into` VERBATIM (anchor digest / shapes / tail bases → `ComposeMismatch`, never a silent re-factor) + non-finite/zero-payload guards; outputs per-side, never pooled — uncentered-linear-CKA scalars over the input/output Grams (Gram-normalized: the raw-norm form reaches 1.0 only at rank 1) + cos² principal-angle spectra on σ-truncated eigenbases (cutoff 1e-6 σ-relative, recorded in the report beside below-floor energy fractions); zero-alloc over caller-owned `CrossTailScratch`, f64 sequential folds + sorted canonical eigenbases + `karc` jacobi (the Issue-940 law). Gates in C-coordinates (exact f32-representable Givens family, never trig): spectra 1e-12, monotone in θ, EXACT 0.0 at 90°, equal-payload identity, the full-rank separation arm (the trivial-angles killer), five refusal arms; predictor-vs-measured with pinned units and claims SPLIT (spectrum = hard bound with the truncation term ε₁; scalar = RANKING only — the rank-1-vs-identity counterexample is why it carries no upper-bound guarantee); determinism double-runs bit-identical; rotation invariance 1e-12 exact / 1e-5 general (f32 wire floor, honest deviation recorded — the issue's 1e-10 assumed f64 payloads). T5 report-only API law: the instrument prices, never refuses beyond input guards — no gate behavior ships. **Consumer half LANDED same day riir-ai-side** (riir-ai Issue 1141 `698b61d07`+`968cb3a89`: `SstAdmissionReport::record_cross_tail` + sidecar digest-pair comparability + four count-pinned gates; pointer discharge `762776af6`). Gates: clippy −D clean (default / sst_project / --all-targets), 11/11 instrument + 15/15 sst_certified at posture, default lib 2167 passed. Claimed zed-m3-972-instrument, landed same session. File removed per noise-reduction; full text: `git log --follow -- .issues/972_cross_tail_principal_angle_interference.md`.

Outcome as headed; full text in git history.

## Issue 971 (2026-10-28 → closed 2026-10-29) — the on-disk numbering-duplicate wall (the riir-ai Bench-1011 double-hold was visible to NO automatic gate): CLOSED — detection gap landed same-cycle. Wall: katgpt-rs `a1f0751aa` (riir-train's duplicate classifier ported into the shared scanner `numbering_gate.classify_stems` + `numbering_drift_sweep` extended — COLLISION wall at 0 in every contract repo, rename/hand ratchets, min_bench floors; SUBSTRATE DEVIATION from the issue's one-copy proposal AGREED by the filer lane: two copies (riir-train private, katgpt-rs public) pinned to agree by 12 golden vectors encoding the gate's arms incl. the four founding collisions — a subprocess-over-the-sibling lane would silently degrade on public CI, and the vectors make cross-copy drift loud; cross-copy notes both docstrings, riir-train `bd029dc4`). Adjudications (first-allocation, citations moved in-commit): riir-ai 809→1016 / 872→1017 / 1008→1018 (`b5f9a8c2f`+`4427a6547`), riir-infer 884→926 (`2d591ea`); dual_allocation complement pointer `e4cebb910`. Routing pass (the filer lane, m3 housekeeping): refine max_hist 5→6 + riir-ai max_resets 9→10 ratchets `0f3abc835`; riir-ai `.issues/.highwater` 1134→1136 live-hazard repair `636a449ea` (the issue-1134 arc's stale-counter filing had 1135/1136 live-collideable). Close-out verification: the issue's last open item (the refine `.research/344` renumber) was ALREADY LANDED at `e7e8df51` (citation-weight 59:1, both instruments agree, citations moved, highwater 345) — the resolution block's "stays open for the renumber" was stale; pin stays 6 (measured post-renumber; the walk did not collapse this pair). File removed per noise-reduction; full text: `git log --follow -- .issues/971_workspace_on_disk_numbering_duplicate_wall.md`.

Outcome as headed; full text in git history.

## Issue 963 (2026-10-25 → arc landed 2026-10-28) — toolchain bump 1.98.1 → 1.99.0 (+ rust-src): the anchor pin moved (`8d54ddb96` + `rust-version` floor raised in the same commit per the pin's own discipline). Full gate GREEN at 1.99.0 on macOS with real evidence — the gate's own loud-zero defense first fired INCONCLUSIVE on the warm cache left by the `RUSTUP_TOOLCHAIN=stable` rot-gate posture (stable = 1.99.0 on this box), discharged by wiping `target/debug/.fingerprint` and re-running: Layers 2/2b/2c (wasm32 both simd128 arms, x86_64-apple-darwin both avx2 arms) + Layer 3 (347 units compiled, **0 warnings — no new 1.99 lint fires on this tree**, the `-D` list unchanged with zero unknown-lint errors) + Layers 6/6b release profiles + Layer 7 fmt (2832 files, 0 drift) all ✓; scoped core 2167/0. T4 revert path: a bad 1.99.0 surface is `git revert` of the bump commit (pin + floor move together, one commit — never investigate, roll back). **T3 (seal-remake + seal-game-editor downstream pins) DEFERRED, not forgotten:** both repos had a live sibling session mid-flight at claim time (seal-remake writes at 02:41, sge at 01:51–02:28, 2026-10-28) — flipping a toolchain under a running guard would run half its layers per rustc and corrupt the verdict; the pins follow on their next quiet touch, per the anchor semantics (downstream follows, never the reverse). riir-refine's `AHEAD_OF_PIN_1_99` registry is NOT this arc — it empties at RIIR-REFINE's own pin bump (batch 230's discipline), and its probes were already verified at an isolated 1.99 toolchain.

Outcome as headed; full text in git history.

## Issue 950 (2026-10-18 → closed 2026-10-24) — InfiLoop gated N/D summary modelless extraction POC (Research 626, arXiv:2610.11570): CLOSED — P1–P7 LANDED, GOAT ALL PASS (bench_946), P8 deferred-until-pull by its own gate. Opt-in `gated_summary` in `crates/katgpt-pruners/src/posterior/gated_summary.rs`: `GatedSummary<const D>` — two-counter normalized running summary (`N_t = β·N_{t−1} + e_t·z_t`, `D_t = β·D_{t−1} + e_t`, β ∈ (0,1) refused loud outside; sigmoid step view γ = σ(s − ln(β·D)), never softmax) with the `PrecisionVector` substrate consumed as the β=1 + fixed-w BIT-IDENTICAL oracle (never forked), the t=1 γ≡1 edge pinned as bits, ±8 score clip overflow-proof, convex-hull + never-decays-to-zero invariants tested, four-control GOAT battery (PV posture / decay-only / content-only / full) — the full posture is the only retention×adaptation Pareto arm (mid-burst retention 0.060 inside the pinned 4× tax, post-jump adaptation 0.0355 = 21–30× the controls; per-delta clean: gate owns retention, decay owns adaptation); G2 31/72/457 ns/write at D=8/64/512, G4 0 allocs. Scope findings on record in [Bench 946](.benchmarks/946_issue950_gated_summary_goat.md): the β-decay forget horizon `e_adv/(1−β)` under sustained rejection (~10 writes at β=0.55) and decay-only = no defense (`w/(1−β)` equilibrium admits everything). No promotion claim — consumers unwired; riir-train Plan 465 consumes the kernel. P8 (phase_belief two-signal commit fusion) stays DEFERRED-UNTIL-PULL: re-opens when a real phase_belief consumer posture exists (Issue 939's shape). File removed per noise-reduction; full text: `git log --follow -- .issues/950_infiloop_gated_summary_poc.md`.

Outcome as headed; full text in git history.

## Issue 956 (2026-10-22 → closed 2026-10-24) — binary-diffusion modelless extraction — conflict-triggered lattice reopening + Ψ-sampler knobs (arXiv:2610.28543, Research 480; training track = riir-train Issue 641): CLOSED — T0–T4 all LANDED, one defer with a structural re-open trigger. T1 (`bb95e404d`): `bench_ldt_hardness_stratified_reporting` — 480 deterministic instances, validation-fixed easy/mid/hard bins, `MassScreener` making θ LIVE — the pooled read misrepresents the hard stratum by ~20 pts (LDT hard 15.5 < mid 34.9 < easy 54.2 at budget 500); en-route: the Plan-088 T4 proof never ran `screening_threshold` binding (the bench is the first live θ read). T2 (`729bb73ff`): conflict-triggered targeted candidate reopening — `lattice_reopen.rs` + `ConflictClauseDB::implicated_positions`, elimination-time screener replay at chain context, singleton clause learning, `score^β`-ranked revival at relevance 1.0 (the screening penalty REMOVED so revived candidates compete on their own LLM mass), re-propagation through the same `TreeBuilder`; α-propagator monotonicity untouched; termination = max_rounds + empty-restoration + monotone ledger + no-cycle filter; G3 default-off node-exact; hard +5.6 pts at budget 500, chain read 0 → 2.8/9.6%; the tight-budget regression (−5.6 at 150) named the budget law. T2b (`79dbcd44f`): expected-reopen-count preservation — `eta`/`gamma`/headroom drive with pool-spacing γ normalization (the shipped absolute γ=20 measured ZERO reopens — the loud-zero gate caught it; a distribution-blind fixed slope is the recurring calibration lesson), the deterministic count-above-cut; tight budget 150 hard +25.4 pts (the regression inverted into the bench's largest gain), anti-thrash asserted (134 vs fixed-b 1920 reopens). T3(a)+(c) (`e3eae22ca`): the κ confidence-budgeted commit arm on the d2f decode core (`kappa_eta`/`kappa_gamma`, disarmed byte-identical, EB precedence); the capped-mean bisection LIFTED to the shared `katgpt_core::sigmoid_budget` leaf (305 speculative tests green); T3(b) λ DEFERRED — the decode loop has NO per-position noise level (the whole block shares the step's t); re-open = per-position noise levels land in the decode loop (Plan 108's shape). T4 (`5a97948c3`, probe-first, test-only): flip-move pricing — closed-form reverse rates over the fixture μ — flip-parsimony preserves hard-instance evidence at finite budgets (K=1 pooled 13.3% vs resample 0.0% everywhere) with TWO named production preconditions: set-conditioned scoring (fixed μ starves the flip chain's ADD side) + a set-size floor (T2b's η·headroom shape); the GOAT gate, if pursued, reads a set-conditioned flip lane at the lattice's real verification budget. G2 honest-cost: reopen wall fixed-b 6.45× / η 5.59× (five-run ambient re-pin 2026-10-23 `3752dad8a`, load 2.4–3.5/16 disclosed, absolutes ms-class) — the +10% gate reads DISCLOSURE, the replay + re-propagation genuinely cost it; machinery all opt-in behind `lattice_deduction`, G3 byte-identity at every knob's zero. File removed per noise-reduction; the landing state lives in the code citations (`sigmoid_budget`, `lattice_reopen`, `alpha`, `d2f`) + the four bench targets in `tests/bench_ldt_lattice_deduction.rs`.

Outcome as headed; full text in git history.

## Issue 958 (2026-10-23 → closed 2026-10-24) — `sst_certified`, the tail-subspace weight-delta substrate (arXiv:2610.22293 adoption, Research 631): CLOSED — LANDED OPT-IN, G1–G4 + Lean ALL PASS (Bench 953). Six lanes in one session (claim `zed-m3-sst958`, epoch 1792784038, code `93aa3dbad`, Lean `2ffc89e22`, close-out `0f1554968`): `crates/katgpt-core/src/sst_certified.rs` — `fit_anchor` (Gram on the smaller side via karc `jacobi_eigen`, f64 sequential folds, sorted eigenpairs paired with σ — the σ-order bug class caught by the roundtrip test before landing), `anatomy`/`anatomy_factored_into` (two-positive-terms `‖P_lΔ‖² + ‖P_⊥lΔP_r‖²`, never the cancelling three-term form; rank-r path via r×r Grams, never m×n), `factor_tail` (`ΔW = U_⊥CV_⊥ᵀ`; the wide-side tail is the σ-propagated σ-visible truncation ≤ min−k with dropped energy REPORTED — full wide-tail needs the wide Gram, infeasible, documented), `certify_decoded_tail` (relative-tolerance band [1e-5, 1] = the f32 resolution floor), `compose_tail` (same-anchor + bit-identical bases; leak bounds additive), and the rotation-invariant anchor digest (BLAKE3 over the projector's 64-probe action — exactly invariant under basis sign flips, refit-deterministic; the Lane-6 stale-cert gate `verify_against`). G1: the isotropic-rounding negative — dense-project-then-quantize FAILS the certifier at a noise budget the factored arm PASSES (non-vacuity proven); thin_svd oracle subspace agreement < 1e-4; planted-leak refusal MEASURED (α=1/3 → fraction 0.1±0.05). G2 honest-cost (the issue's µs-class round-1 target was wrong at rank, as it predicted): anatomy Θ(mnk) — 9 ms dense at 128×512, 8.6 s at (1024,4096); factored rank-8 575 µs → 81 ms at (1024,4096) — the issue's 0.7–5 GFLOP figure confirmed on the factored path; fit is Jacobi-sweep-dominated calibration-time (137 s at (1024,4096); the 4k² Gram is hours-class — a randomized-range fit lane is future work, priced not built). G4 zero-alloc 1000 cycles over all armed paths. Lean pair (`.proofs/KatgptProof/Sst/`): the diagonal no-leak scalar arm + level-set instance + the 2×2 `diag(1,0)` counterexample + the leak read (4 theorems, proof_gate 53→57, axiom budget clean; en-route: `Mathlib.LinearAlgebra.Span.Basic` alone does NOT pull the ℝ instances on this pin — the Sigmoid import carries them). Opt-in `sst_project` (implies `subspace_phase_gate` + `karc_forecaster`, the basis_split precedent); feature count 710→711 re-pinned at every claim site; AGENTS.md substrate section; consumer sides stay in riir-neuron-db Issue 629 + riir-ai Issue 1116 (unclaimed); producer riir-train Plan 470. Records: [Bench 953](.benchmarks/953_sst_certified_goat.md). File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 954 (2026-10-20 → closed 2026-10-20) — `kron_memory`, the pair-addressed scalar-target delta-rule cell (Kronecker Delta Rule, Research 630, arXiv:2610.26834): CLOSED — LANDED OPT-IN, **G0 FALSIFIER FIRED, promotion refused** (Bench 951). The full cell shipped in one session: fixed-size `[[f32; DV]; DK]` Pod + pair registry, Newton-step writes under a contraction governor, exact-zero write elision (the frozen-state identity fixed point hash-pinned over 64 replayed writes — the Issue 940 `dot_f32_ordered` law end to end, `KRON_READ_ORDER v1`), the pre-write interference audit into caller scratch (zero alloc, loud truncation), audited surgical unlearning with closed-form repair, single-level tolerance-pinned undo (`EPS_UNDO = 1e-5`) + bit-exact touched-rows snap undo, analytic health gauges (λ̂_min over EMA marginal Grams, half-life, the norm-budget envelope, measured independence-violation — all lower-bound heuristics with the caveats on their face), LS-snap consolidation over the tracked moments (shipped `symmetric_eig`, ridge-regularized), and the `kron_chunk_wy` chunked form (Gram Hadamard product + unit-LT solve). 19/19 G1 property tests; G4 zero-alloc; G2 write 1017 ns / read 1010 ns / audit 2867 ns (all PASS). **The negatives, honestly:** G0 (the pre-registered falsifier) — at matched 16 KB state and 48 pairs (1.2% slot load) the plain one-hot slot table wins BOTH statistics (collateral 0.00016 vs 0.00482, paired LB95 −0.00494 < 0; recall 0.994 vs 0.780) → the flag stays opt-in forever; the double gate IS real against the vector contract (17× more surgical, LB95 +0.081 > 0) but loses to the table at low load; re-open = a G0′ at matched load ≥ 50%, own pre-registration, owner-gated. G2 chunk arm 0.56× (SLOWER than sequential — unpromoted; re-open = blocked-GEMM Grams via kron_tile/simd_matmul, priced not attempted). G5b: the analytic CI dropped (lost CRPS to the conformal-naive floor 2.156 vs 2.036 despite winning coverage 0.896 vs 0.203 and Winkler 2.62 vs 11.64 — all three required) → ships signal-only (`residual_signal()`). **What validated (G5a PROMOTED):** the self-consistent interference-envelope sizer `MSE(P) ≈ σ²_c/(1 − P·β²/(d_k·d_v))` held the [0.5, 2] band at x = 0.0625/0.25 — promoted for NEW-config sizing in the sub-saturation regime; the measured mechanism (no-decay erosion SATURATES at ≈ σ²_c — an interference floor, not a retention cliff) is the durable finding. En-route fairness fixes to the bench itself before recording: the floor observes the cal slice (a starved floor is not the canonical floor) and the first envelope draft's missing base-variance term (a derivation error, fixed pre-verdict). Records: [Bench 951](.benchmarks/951_issue954_kron_memory_goat.md) + [`.docs/03_memory/kron_memory.md`](.docs/03_memory/kron_memory.md) + feature catalog §154 + negative_results §47. Feature count 703 → 705 (README + examples/README re-pinned, docs gate 35/35). Claimed `katgpt-rs-kron-m3`, landed same session. File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 959 (2026-10-23 → closed 2026-10-24) — fixed-form softmax numerics primitives (arXiv:2610.31642 adoption, Research 632): CLOSED — T1–T6 all landed. T1–T4 (`14c356c03`, session epoch 1792774280): `crates/katgpt-core/src/softmax_fix.rs` — FloatFormat + PRECISION_CLIFF_NATS + precision_cliff(_bits) (ungated, the c_d = p·ln2 law is ours — the paper states numbers), margin_equilibrium (the Slingshot golden 18.42 > 16.64 HAZARD; CLI scripts/margin_equilibrium_audit.py — its console_safe defense landed with T5 after the console-encoding gate caught it), the −σ(−m) doctrine citation + the cliff-band fast_sigmoid property test (caught the issue's garbled expm1 reference — it is −tanh(m/2), not −σ(−m)), and opt-in logspace_diff(_f64) (anchored expm1, exact +0.0 at equality, overflow-safe). T5 (`9ccd7fa1a`, epoch 1792776198): opt-in fixed_log_softmax — fixed_log_softmax(_f64) + fixed_log_softmax_target(_f64) (the NLL-oracle shape, bit-identical to the full form's slot); the argmax-excluded-LSE softplus form log p_i = (z_i − z_a) − ln_1p(R), R = Σ_{j≠a} e^{z_j − z_a} — the target slot resolves from the cliff c_d to exponent underflow (~103 nats f32) instead of saturating at exactly 0.0; overflow-free by construction; branch-free hot loop + the argmax-slot overwrite (also fixes a lone +inf max); feature count 709→710 at all claim sites. G1: 207-rung ladder 0..103, both slots ≤ 2 ulp of the f64 oracle (the f32 libm composition budget — expf ≤ 1 ulp + log1p ≤ 1 ulp — disclosed; the issue's aspirational 1-ulp holds at most rungs); the incumbent's exact-0.0 saturation witnessed at the cliff in both f32 and f64. TEST-SUITE FINDING worth keeping: the G1 oracle's naive ln(1.0 + e^{−m}) close reproduced Softmax Collapse INSIDE the test — on this box at m = 28.5, ln(1.0 + 4.1938e-13) returns 4.19442e-13, a 1.5e-4 relative corruption of ε (the add round's half-ulp of 1.0 is 2.65e-4 of ε) — the oracle reads ln_1p and the incident is documented at the test. G2: benches/softmax_fix_log_softmax_goat (interleaved A/B ×9, median, black_box'd; M3 Max AC 94% mem free load 4.4–6.3, epoch 1792777601): ratios 0.562 (n=2, fixed FASTER) / 1.212 (n=64) / 1.315 (n=1024), gate ≤ 1.5 PASS ×3 — the branch-free loop took n=1024 from 1.472 to 1.315. G4: tests/softmax_fix_g4_alloc, 0 allocs/1000 mixed calls. G3: default lib 2167/0 unchanged. Determinism-law seam: first-index argmax + sequential ascending-j += fold pinned at the site (Issue 940 class); LOCAL instrument — sync crossings go through closure/bridge_certified. T6 (riir-infer `019bd45`, same epoch): opt-in golden_nll (forwards katgpt-core/fixed_log_softmax) — riir_infer_core::golden_nll (GoldenNllScratch::read_target: widen-once scratch → per-token NLL via fixed_log_softmax_target_f64 + the top-2 margin coordinate) + si_zero_shot_ppl --golden-nll (base-only reference mode, pooled Δ, the fp32/f64 confidence bands, the disagreement census; loud refusal without the feature). Module tests: golden ≈ incumbent f64-lse 1e-12 at ordinary margins; at a 100-nat margin the incumbent f64 form reads EXACTLY 0.0 while golden resolves ~e^-100 (the gate-relevant delta). Real-model smoke (league PQ2_0, 65 scored): pooled Δ +1.3e-15 nats/token, max |Δ| 6.7e-14 — f64-composition noise on a healthy model; the PQ2_0/GDN_STATE_HALF lossy gates diff THEIR variant checkpoints through this readout in their own lanes. Validation T5: 12 gated + 5 ungated module tests, lib 2167/0, clippy -D ×3 postures, all-features check, fmt clean, docs_gate 35/35. Validation T6: clippy -D ×3 postures, bin at both golden postures, release smoke green, refusal verified. Files removed per noise-reduction; the landing state lives in the feature catalog §156 + AGENTS.md numerics family section.

Outcome as headed; full text in git history.

## Issue 955 (2026-10-20 → closed 2026-10-20) — `CellComplex::grid_2d(0, h)` / `(w, 0)` wraps its loop bounds and pushes forever (release-mode OOM): CLOSED — one-branch guard landed (`0cacf71d6`). `grid_2d` computed `w-1`/`h-1` on `usize` for the counts and loop bounds; with a zero dimension the counts stayed zero (`usize::MAX * 0`) so the `reserve_exact`s pre-allocated nothing and nothing looked wrong, while the B₂ face loop's outer bound wrapped to `usize::MAX` and pushed 4 triplets per iteration forever → realloc → unbounded growth → OOM-kill in release (measured ~8 s on M3 Max, ~87% of profiler samples in `RawVec::finish_grow` under `grid_2d`); debug builds panicked on the overflow — the release shape (silent hang) was the dangerous one. Found from the consumer side wiring riir-ai Issue 1100 T0 (a caller reading a not-yet-allocated field naturally has dims `(0,0)`); this issue owned the substrate half. Fix: `assert!(w > 0 && h > 0)` — the contract, not a limitation (a 0-dim grid has no cells of any rank, no operators apply; a silent empty complex would resurface the same silence one layer later in the laplacian edge-list path), matching the `grid_3d` precedent in the same file. All shipped callers pass w,h ≥ 1 (benches 3×3..256×256; `grid_coarsen_2x2` asserts `> 0` upstream) — no caller changes. Gates: katgpt-dec lib 253/253 including the three `should_panic` zero-dim arms + the `grid_2d(1,1)` keeps-working pin; clippy `-D warnings` clean; fmt clean. The first full run's `bench_hodge_decompose_256x256` latency-bar red passed alone at 110.8 s vs its ~120 s bar (load-class, PASSED-ALONE — the change is one branch at construction). No GOAT implications (no perf surface; one branch on a constructor). File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 957 (2026-10-23 → closed 2026-10-23) — the int8-activation ternary matvecs panicked `RefCell already borrowed` when two forwards shared the rayon pool: CLOSED — shared `simd::with_thread_scratch` landed (`4ede8e7b4`). `simd_ternary_q2_matvec_q8_parallel[_n]` and `simd_ternary_group_matvec_q8_parallel` ran their row-parallel rayon region INSIDE a `thread_local! RefCell::with_borrow_mut` over the activation scratch; a worker waiting in that region work-steals, and a stolen job that is another forward calling the same matvec re-entered the borrowed cell on the same thread. Found from riir-infer Issue 1111 T3: one more concurrent-forward test in `bonsai2_rotation_load` turned that binary red ~1 run in 100, a different victim each time, never alone — the shared-state concurrency class that passes alone BY CONSTRUCTION (backtrace `with_q2_activations` → `on_rayon_worker`). Fix: move the scratch out for the call and back after (no borrow spans `f`; a re-entrant call allocates its own — only on actual re-entry; steady state still zero-alloc, a `Vec` move allocates nothing). Family sweep over every tracked `*.rs` in katgpt-rs/riir-infer/riir-train/riir-ai with `thread_local!` + a borrow + a parallel construct: these two sites; riir-infer-gpu `weight_buffer_cache` STAGING and `ATTN_TAP` hold no borrow across one. Regression arms `nested_parallel_calls_are_reentrant_and_bit_identical` in both modules (64 outer rayon tasks × the parallel matvec, 8 rounds, bit-identical to serial) — RED before (both panic), GREEN after; katgpt-types lib 204 / 212 / 196 pass (`ternary_q2_q8` / `+decode_spin_pool` / `ternary_group_q8_act`), clippy clean both sets; downstream riir-infer `bonsai2_rotation_load` ≈4/435 red before → 0/600 after. No GOAT surface moves (two `mem::replace`s of 2–4 empty-or-moved `Vec`s per call vs a µs-scale matvec — not re-benched, the box was under sweep load). File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 949 (2026-10-19 → closed 2026-10-20) — `path_kernel_sim` POC (sensitivity-fingerprint response-space kernel): CLOSED — T1–T9 LANDED, T9 verdict **KEEP-OFF**. Feature `path_kernel_sim` opt-in in katgpt-core: `SensitivityFingerprint` (p ≤ 64 knob-gradient at w0, scratch-buffer API) + closed-form σ'-arm / pinned-h central-difference arm + normalized kernel + Spearman ρ + Gram PR/effective-rank (substrate reuse: `linalg::symmetric_eig` + `subspace_phase_gate::participation_ratio` — no new solver). Near-zero-norm fingerprints ABSTAIN (sentinel, never NaN). G1 7/7 lib tests (T5a the linear-in-knobs collapse identity PROVEN — kernel ≡ input-feature cosine to 1e-5; T1 stationary-point + NaN abstain; T4 rank-1 Gram end-to-end) · G2 79–132 ns/call + 49–52 ns/pair at p=64 (bars 5 µs / 1 µs, black_box args+receiver) · G3 default suite untouched (2157 passed, purely additive feature) · G4 zero-alloc hot path (counting allocator, 0 allocs/100 pairs at p=64). **T9: the planted-class battery (independent labels, pure-cross-term exponent, release) read a THREE-WAY TIE — fingerprint 1.000 · input-cosine 1.000 · output-vector 1.000 — and T5d's own law fires: the tangent kernel adds nothing over gradient-free response probing at matched information → promoted nowhere, ships opt-in as a diagnostic instrument.** Structural finding: Ŝ(x) is a deterministic transform of x, so a full-rank probe battery (m ≥ p) is at-least-as-informative; the residual edge regimes (probe coverage m ≪ p, probe degradation) are consumption-side — re-open bar = a consumer whose probe budget is genuinely ≪ p. Records: [Bench 947](.benchmarks/947_issue949_path_kernel_sim_goat.md) + Research 625 §7 + feature catalog §153. File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 948 (2026-10-18 → closed 2026-10-19) — Terminal-RSI modelless extractions (FDR grader + SPR ordering + T3 reshape): CLOSED — ALL THREE LANDED/EXECUTED. **T1+T2** (`1f0c9300b`, 2026-10-18): `fdr_credit` + `spr_order` opt-in features in `katgpt-pruners` (family-calibrated partial-credit `delta_absorb` hinge + success-offset lexicographic ordering; 13 tests, flag-OFF compiles to nothing; feature catalog §151). **T1 GOAT + T2 paired read ALL GATES PASS** ([Bench 945](.benchmarks/945_issue948_fdr_spr_goat.md), 2026-10-19: G1a FDR ordering dominance Spearman 0.632 vs raw-P 0.364 (15/16 seeds), G2 bootstrap stability (divisor CV 0.043 mean, ordering τ 0.878), G3 top-3 never-worse 16/16, G4 zero-alloc; T2 = honest no-op, 0 flips — the tie-group guard ships as the drift guard; honest scope: synthetic adjudicated harness, estimator saturates at small K). **T3 EXECUTED same day — honest-negative for promotion** ([riir-ai Bench 990](../riir-ai/.benchmarks/990_issue948_t3_bandit_reshape_goat.md), `bench_990_bandit_reshape_vs_decay_goat`, riir-engine, feature `cgsp_runtime`): the SPR `P/(P+D')` reshape read as a bandit priority collapses to the sample-average estimator; under the SHIPPED CDF-sampling consumer law it carries +31.1% post-shift regret (cap-regime shift) / +8.0% (demotable shift) vs the shipped `DEFAULT_BANDIT_DECAY = 0.7` — the reshape ships nowhere (G3 structural: zero production delta). Recorded nuances: the reshape is variance-free and wins the cap-regime p90 tail (623.6 vs 703.9) + adoption 16/16 vs 6/16 — the shipped posture's cap-regime lock-out tail (10/16 seeds) is the drift-guard datum; its loss is partly an exploration tax under CDF sampling (entropy 0.97 vs 0.24). Deterministic (frozen seeds, re-run byte-identical). Features stay opt-in (no wired consumer). File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 917 (2026-10-03 → closed 2026-10-19) — EB-Sampler-class entropy-bounded commitment (D2F/DDTree/Drafter commit paths): CLOSED — the full arc landed opt-in and the lane A/B EXECUTED. T1 primitive `katgpt-core/src/entropy_bounded_commit.rs` (2026-10-03, catalog §141, [Bench 917](.benchmarks/917_entropy_bounded_commit_goat.md): oracle PASS — no-stall everywhere, EB needs 5–19% fewer NFE than the floored τ=0.9 incumbent at equal validity); T3 DDTree + DFlash wiring (10-07); T2 D2F decode wiring + cousins flashar/set-diffusion (10-08, `D2fDecodeConfig.eb_gamma ≥ 0` arms / −1.0 disarmed default, two-level flag gate, flag-off byte-identical); the riir-side `gemma2_d2f` GPU model-forward lane wired 10-16 (riir-infer `44ca3cb` + riir-gpu `34e462835`, `Gemma2D2fConfig.eb_gamma` disarm-default). **Lane A/B (riir-train Bench 645 = Plan 437 T0.2, 2026-10-18, M3 Metal — the 4090 was busy, a same-device relative read is valid): EB converges 16/16 at 8.00 NFE vs every τ ∈ {0.5, 0.7, 0.9} stuck at 16.00 — the near-uniform ~0.02 committed confidence of the barely-trained head never crosses any fixed τ — at matched confidence (0.0202 vs 0.0199) and the same 0/128 quality floor; a POLICY-BEHAVIOR read on the weak Phase-0 0.4B checkpoint, priced as such by the 2026-10-08 owner-gate verdict (3-round Claude → AGREE: Phase 0 first, relative quality only, never an absolute claim).** The §7 parity gate's first real-checkpoint run caught the Metal `tanh` NaN negative-tail defect (cubecl's safe_tanh guards only x > 43; the trained adapter pushed masked-token scores to raw/softcap ≈ −177) — fixed by the ±42 clamp in all four softcap kernels, `tanh(±42) = ±1.0` exact in f32 (riir-infer `2f65031` + regression test; clean parity 3.3e-3 rel, cos 1.000000). En-route the Phase-0 trainer revival itself: riir-train `c1f48627` (621 filed, `WIRING-ARCH: gemma2-04b` named) → 621 CLOSED 10-18 (smoke `18dd21f6`, the 4090 10k-step window, T0.3 AR control arm `65a5443c`, T0.2 parity + A/B). Stays OPT-IN: promotion needs a checkpoint whose committed confidence actually separates (plan-410 T3 / Plan 437 Phase 4, owner-gated) re-running the A/B with the quality axis live; the γ dial stays uncalibrated for production until that lane. File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 944 (2026-10-16 → closed 2026-10-17) — one ULP metric + ApproxContract (the ink-lang Research 475 consolidation): CLOSED — LANDED (`7da012f55`). `katgpt_types::approx`, deliberately UNGATED (the green-zero law: a feature here would compile every migrated gate to a silent `ok. 0 passed`; test/bench-only, zero hot-path) — the issue pre-authorized the ungated alternative as "the simpler law". `ulp_distance(f32, f32) -> Option<u32>` settles the semantics the three copies punted on: signed zeros share ONE position (the raw map's ~2³¹ artifact retired), non-finite FAILS CLOSED (`None`, never a bit-distance over NaN payloads), finite same-sign domains bit-identical to the raw two's-complement map (deterministic-stride test pin, no RNG). `ApproxContract` is the declarative half (measure-across-sweep + assert-within), fail-closed on all three silent-pass shapes: non-finite poisons, an EMPTY contract refuses to assert (an unrun sweep is not a pass — the repo's loud-zero law at contract granularity), a violation names the worst pair. Migrated all three: bench_844 G1a (two named contracts; verdict identical — exact max 2 ULP), `simd/activations.rs` exact_sigmoid tests, bench_871 (`ulp_delta` now a one-line `expect` wrapper; its "same-sign finite" precondition subsumed by the shared law; gates ≤1/4/5/18/55 unchanged; root `Cargo.toml` gains the `katgpt-types` dev-dep). Gates: 169 katgpt-types lib + 2 doctests, 2157 katgpt-core lib, docs gate 35/35, clippy clean on every touched target, both benches re-run green. Declined: the optional Lean face (the analytic bound has no decision riding on it; the Rust pins are the contract). File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 940 (2026-10-16 → closed 2026-10-16) — float reduction-order + tie-band determinism audit (handwired distill, Research 621): CLOSED — AUDIT + ALL 11 FIX UNITS LANDED, one working day, 13 commits. The law (AGENTS.md §"Determinism law"): an f32 reduction or pick whose result crosses the sync/quorum boundary (committed, exported, hashed, replay-compared) pins its reduction order and tie rule — the sequential fold (`dot_f32_ordered`, plain `+=`/`.sum()`, never a platform-lane SIMD kernel) and one fixed strict tie rule (first-index or documented last-index — never a tolerance band, never HashMap iteration order); anything else reclassified local-only with the decision at the site. T1 census: 24 committed-state reduction sites across 9 crates (headline: the certified `dot_f32_ordered` pattern existed in exactly ONE lane; every other committed lane used platform-lane kernels). Part C fix queue 11/11: ① MB-1/2 micro-belief bridge+attractor → ordered (`b66056fcc`); ② PE-1 personality drift → ordered, the synced BLAKE3 commitment's cross-node stability pinned (`bb0ffb339`); ③ MB-4 bom_arena RNG-seed dot → ordered (`bef1f0f2f`); ④ HL-1/2/3 + the missed fourth site — HLA committed-moments dots → ordered, G2 discharged FIRST (Bench 939, +36.7 ns = +0.8%/step) (`052f7e732`); ⑤ SE-2/3/4/7 sense SIMD names DELEGATE to the pinned scalar cores + two census-missed matrix paths pinned, the `simd_fused_sub_scale_inplace` per-cell hole recorded (`0419d5e52`); ⑥ SP-2/3 + CL-1/2/3 ordered folds + the census-missed procrustes residual arm + the KERNEL repair: `simd_fused_scale_acc{,_f16}` tails were two-op vs FMA bodies (unit-⑤ class, inverted; procrustes' KG-committed M flows through it) — four tails fixed to single-rounding `mul_add` at the root (`5b4f3fdf7`); ⑦ DE-2 canonical mass order: `boundary_flux_mass_indexed` CANONICAL, scan paths DIAGNOSTIC (1e-4 envelope, zero production consumers — pure documentation) (`fa45702f5`); ⑧ NaN-hardened calibration sorts → `total_cmp` (`4fde9c260`); ⑨ UNST ×4: all collection-order ties → lowest-key determinism (ruliology promoted_winner lower arm index — was a run-to-run random winner; best_elo/sorted_by_elo/sampler/trial_log lower id/arm) (`4e3ad9a84`); ⑩ TOL ×4: brevity band KEPT+documented (the module doc's false "never changes which answer wins" corrected; pins both sides), percepta hard-attention 1e-9 band → BIT-EQUALITY (matches hull + the law; ~4M-ulp leniency retired), tournament EPSILON band → exact equality (rates differ ≥ 1/total — the band only ever fired on ties), α-grid fallthrough documented+executable-pinned, interpolation declined (`4ac43fba7`); ⑪ 41 LAST-index pin comments across the 22 audit-named files + the `usize::MAX` sentinel guard in `complexity_prior::top_k` (all-`-inf` round → lowest unchosen index, never the sentinel) (`23a04077c`). ~25 load-bearing pins + 3 module-doc false-claim corrections + the per-platform craft-search technique (squares can't cancel — divergence found at the 2³⁰ ulp boundary, s = 32768). ⚠ One-time committed-bits changes recorded per unit (hla_moments h/n, attractor beliefs, bridge scalars, personality w + snapshot BLAKE3s, sense activations, procrustes/rewire/CLR/fused-scale-acc-tail lanes). Gated-posture discipline re-proven twice (spectral procrustes/rewire + induced_cwm_tournament — the default lib runs compile both to nothing). Known-remaining (recorded, not fixed): `simd_fused_sub_scale_inplace` scalar-vs-SIMD arm split (tolerance-domain callers only); the x86_64 execution matrix re-run over the new pins is the next quarterly hygiene pass. Durable record: [`.docs/10_audits/float_reduction_order_tie_band_determinism_audit.md`](.docs/10_audits/float_reduction_order_tie_band_determinism_audit.md) (§"The fix commits" carries every hash). File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 943 (2026-10-15 → closed 2026-10-16) — the issue-level claim lease: CLOSED — ALL FOUR DELIVERABLES LANDED. The convention: a session starting work on an `.issues/NNN_*.md`/`.plans/NNN_*.md` item appends `**Claimed:** <session>, <epoch>, expires <ISO-UTC>` under the Status line and pushes BEFORE implementing (48 h expiry; the mining-queue claim-marker shape extended to the surfaces concurrent sessions actually allocate against; re-claim after expiry is a normal re-read). The instrument `scripts/claim_lease_check.py` (`35ef26420`): cross-repo callable (`git fetch origin && py ../katgpt-rs/scripts/claim_lease_check.py --item <NNN> [--epoch N]`), never fetches (observers, not ref writers) — FETCH_HEAD age DISCLOSED every run so a stale fetch cannot read as a clean scan; scans `.issues/`+`.plans/`, prints every live/expired lease; target live-leased by a foreign epoch = a loud WARN, NEVER a block (the push stays the arbiter — the private-lane yield proved post-hoc arbitration correct); exit 0 clean/own-epoch/warned, exit 1 only when the instrument cannot read (malformed claim line, ambiguous multiple leases, unreadable dirs, self-test failure). Grammar: exact-shape, case-sensitive, colon required — the first cross-repo run caught the wrapped-prose false-positive class (`claimed. Reopen condition: …`, riir-refine .plans/019) and the defense is pinned as a self-test arm; template placeholders (`<...>`) ignored so a spec quoting the convention cannot red its own repo. `--prove-fires` replays the Issue-825 second-session posture over temp trees (no epoch → WARN; own epoch → clean; expired → clean re-claim posture; malformed → loud; FETCH_HEAD age resolves on a real fetched clone and only there). Wire: AGENTS.md beside the substrate-first gate (`35ef26420`) + the riir-refine loop skill (`101a6157`). Claim-first dogfooded on this very issue (`dd6f4e4d5`). Deferred v2 (semantic term-overlap search) stays deferred — unblocks ONLY on a genuinely semantic fixture (different numbers AND different vocabulary); building it speculatively is the §1.55 "validates-our-design" trap. File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 938 (2026-10-13 → closed 2026-10-13) — lattice_memory 3D axis remedy + measured-erosion capacity gate (the μLattice distill): CLOSED — T1 LANDED (gates PASS), T2 LANDED + RECORDED NEGATIVE at G2. T2.1/T2.2 (`f5e088925`): the lattice is const-generic over the axis count (`LshAxes<A>`/`LatticeConfigG<A>`/`LatticeMemoryG<A>`; `LatticeMemory`/`LatticeConfig` stay the A=2 aliases — bench 919 re-run DIGIT-IDENTICAL G1 0.9830@10⁶ + identical verdicts + N_max 63,336, the G3 no-regression evidence); `lattice_memory_3d` (opt-in, implies `lattice_memory`); the G6 pricing pinned BEFORE the build (76³ = 438,976 cells × 4096 B = 1.674 GiB at d_v=32, under the 2 GiB bar; d_v=64 the recorded boundary row); `capacity_per_cell_eroded` (defaults bit-for-bit `0.35·d_k`, asserted d_k 1..128) + `sized_eroded` (same-cell E[cos²] from the fit corpus, fit-time only) + `read_direct` (the exact positional-copy lane, T4). T2.3–T2.5 (Bench 938, release, PROVENANCE AC/load 2.49/high): at the cell 2D cannot size (10⁶/0.05σ, λ=2.28) — G1 recall 0.9345 PASS, G5 graded recovery 0.184 vs Engram 0.004 PASS (curve 0.934→0.917→0.766→0.186 through the support), G6 857 MB PASS, **G2 FAIL: 7379 ns vs PKM 5171 ns (0.70×)** — cause measured by the cell-matched tap arm (27 vs 9 taps = 2.90× kernel MACs, the predicted ≈3×); G4 0 allocs both arities. The negative is Bench 919 rider #4 — the envelope's SECOND measured remedy (widen d_k breaks key=embedding; widen AXES clears recall+memory, not latency); the 2-tap kernel (8 vs 27 taps) is the named re-open lever (T3.2, deferred). T1.3 (G1, `lattice_memory_gates::erosion_survival_brackets_the_predicted_curve`): random keys bracket the aggregate law (promise 0.723 ≥ 0.5 at λ=11); clustered keys (ê=0.184) SATURATE above it (0.30 vs predicted 0.131 at λ=11) and track the exact key-recursion algebra k_eff ← k_eff − (k_effᵀkw)kw ± 0.08 — the eroded surface is CONSERVATIVE for parallel keys (the safe direction); mLattice's 0.083 never adopted (hypothesis input in one unit-test arithmetic pin). Records: [`.benchmarks/938_lattice_3d_axis_goat.md`](.benchmarks/938_lattice_3d_axis_goat.md) + Bench 919 rider. File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 936 (2026-10-13 → closed 2026-10-13) — decode-scoped spin-barrier pool for the row-parallel matvecs: CLOSED — ALL TASKS DONE, PROMOTED BOTH LANES. T1–T3 (bb3b24f2e, 65574c5d9, 9c4f7f9dd): thread-local SpinPool (idle-spin ≤ 100 µs then condvar park), opt-in `decode_spin_pool`, bit-identical; promoted downstream into riir-infer `deltanet_ternary_inference` (27a4da7): Bonsai-2-27B CPU decode ~100 → ~72 ms/token on the M3. T3b: the 11-worker macOS default measured in-model (11 < 10 < 9 < 7 ms/tok, 4 interleaved rounds, 0 mismatches; katgpt-rs-21, issue 937 T4 closed c47a1dffd). T5 Metal hooked lane (riir-infer `decode_spin_pool_gpu_goat` bdc0dd0): G1 0/24 bit-identity, G2 no-harm median 0.994 (pool 218.3 vs rayon 220.0 ms/tok) — the idle window parks workers through the ~2 ms Metal dispatches exactly as designed; the hooked lane stays a fallback posture (CPU 72 ms/tok). T4 off-macOS PROMOTION (cbaeac926): the two prior sessions' 0.97–3.93× losses predated the idle window; the worktree-isolated re-measure on the 4090 i7-13700K (the box's main katgpt-core manifest was sibling-WIP-dirty — dual worktrees + repointed path deps, never touched the WIP) reads a WIN at every grid point WITH the idle window — 0.862 @ 23 / 0.851 @ 15 / 0.866 @ 11 / 0.902 @ 7 workers, G1 bit-identical ×4, flat plateau 23/15/11 → default-on off-macOS at ≥ 8 logical CPUs (n−1 workers; the boundary IS the measurement floor — smaller hosts unmeasured, keep rayon via the 0-worker refusal), confirmed env-free on the box (default 23 engaged, 0.870, G1 clean); `machine_default` test re-pins the contract; KATGPT_SPIN_POOL_WORKERS overrides everywhere. Files removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 933 (2026-10-11 → closed 2026-10-13) — attn_res decode online-merge + the fixed-query modelless probe: CLOSED — T1 DECLINED on analysis (single-token decode has no reuseable online state — the (sublayer, summary) pair is used exactly once), T2/T3/T5 DONE (`12e031cff`, Bench 937: push-time Σv² cache + prepared score weight, bit-identical, live path 9–28% / prepared 21–31% faster at N=2/8/32) + **T4 GREEN-candidate** (the E5 probe, Research 619 MSAR): substrate `apply_attn_res_depth_profile` (`ca35f9ca9` — score[i] = −λ·age[i], a deterministic exponential-depth profile replacing the learned `score_weight`; gated by the EXISTING `transformer_attn_res`, no feature-count change; λ=∞ the disarmed byte-identity posture, pinned bitwise by test) + the riir-infer probe fork (`issue933_attn_res_probe`, `a9f5b0c`: the gemma-2 f16 forward re-forked at the three Kimi-semantics wiring points) + the frozen-read ppl A/B (riir-infer Bench 882, chat_probe 4096 tok paired): **λ=∞ bitwise-identical to stock (4096/4096 positions ΔNLL≡0); λ=4 Δppl −0.65% (BETTER than base); λ=3 −0.01%; λ=2 +21.6% (the cliff)** — the pre-registered |Δppl|≤1% bar met twice ⇒ the modelless fixed-query posture is VIABLE (opt-in, default-off); the improvement direction UNCONFIRMED (single corpus/offset; confirm reads recorded in the bench — second slice, λ∈[3.5,5] sweep, benchmark read; promotion owner-gated). Consumer honesty stands: the only `apply_attn_res` consumer is `src/kimi_k3/` (test-arch-only) — substrate hygiene throughout. File removed per noise-reduction.

T3 fallout closed 2026-10-15: residuals() reads fixed in 16 sites; here `2de11d40a`, riir-ai `7e7fb2e37`, riir-train `5db202b2`.
Found latent stale_residual sum_sq cache bug that silently no-oped attn-res mix.

## Issue 935 (2026-10-13 → closed 2026-10-13) — the Q2_0_g128 ternary matvec is the whole Bonsai-2-27B CPU decode (compute-bound ~25×): CLOSED — ALL TASKS DONE. T1 chunk-cap 32 (0.67–0.72× wall, work-stealing over 12P+4E) + T1b real-model (`0c5ed0fe7`: tg 1.96/2.03→2.46/2.47 tok/s, pp +32%, 65/65 greedy identical) + T2 `ternary_group_q8_act` int8-activation SDOT kernel (~7 ops/16 weights, NEON bit-identical to the scalar integer reference) + T3 real-model GOAT (top-1 256/256 + 510/512, confident 165/165 + 348/348, NLL Δ −0.003/−0.019, wall 0.319/0.326×; PROMOTED in riir-infer — `deltanet_ternary_inference` implies `ternary_q8_act`; e2e tg 7.86 tok/s, Bench 877) + T4 AVX2 port `2522dc2a9` (`avx2_q8_row_range`, runtime-probed `is_avx2_fma_available`, psignb+pmaddubsw+pmaddwd, integer inner sum ⇒ bit-identical to the same scalar reference ⇒ the aarch64 real-model GOAT transfers to x86_64 exactly; Rosetta-verified 21/21 + `saturated_extremes` + mutation canary, clippy clean both triples) + T4b native 4090 wall (this close; synced via the `gitsync` schtask per the task's own instruction, after the Plan-620 session released the box): q8 = **0.266/0.324/0.255/0.336×** the shipped f32 kernel on the four Bonsai-2 decode shapes (462.6/580.3/440.4/232.8 µs vs 1745.0/1767.2/1708.3/691.3 µs; i7-13700K, 24 rayon threads, idle box — 0 compute procs, GPU 1%) — beats the Rosetta-translated 0.467–0.482× indication AND every f32 chunk arm (best 0.69–0.75×; q8 ≈ 0.38× of chunk-16 on the big shapes); the `twt_perf_tg_pp` e2e leg artifact-blocked on this box (`--collapsed` GGUFs + `audition_calib.txt` are M3-side, parser requires both — indicative only, no promotion rides on it). File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 934 (2026-10-13 → closed 2026-10-13) — divisive `evolve_belief` saturates ≥ 6/8 dims for per-tick never-reset hosts: CLOSED — verdict (c) RECORDED-INTENDED (bounded-episode kernel). Consumer census: every production host is bounded (riir-engine `sense/brain` `reconstruct` builds a fresh state per call; riir-games `multi_hypothesis` reloads per K-step branch) or already bypasses (riir-ai mmorpg `sync_relation_lane` feeds its channels directly — it had measured the same saturation independently); the three per-tick entry points (`sense_tick`, `observe_reconstruction`, `maybe_evolve_belief`) have no game-loop caller. Landed: the full caveat on `ReconstructionState::evolve_belief` (this repo, closing commit) + one-line pointers at the three entry points (riir-ai `d16c911a4`). T2 (a substrate evidence-retention knob) NOT built: zero consumers chose windowing. The probe (`56ad37c4c`) pins the premise. File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 932 (2026-10-12 → closed 2026-10-13) — belief-views multi-scale temporal retrieval (Research 619 MSAR time-depth transpose): CLOSED NEGATIVE at T3 — "single-stream belief stays". Probe `56ad37c4c` (real `route → accumulate → evolve_belief`, 16 seeds × 2000 ticks): the divisive kernel has NO self-dynamics (δ reads evidence only; interior map a pure translation, drift 1.6e-7) and cumulative evidence pins ≥ 6/8 dims at −1 for ANY stream (96.9% channel-ticks clamped, 96/128 channels constant) → views over a constant are dead (failure mode 2) and the clamp destroys only a zero-information signal; the additive kernel never clamps and is exactly invertible (b_{t-1} = (b_t − (1−α)d_t)/α) → nothing destroyed for retrieval to recover, and its multi-view analogue is a multi-α EMA bank (`temporal_deriv` already ships fast/slow). T2/T4–T7 not run (gated on T1+T3). The saturation itself was a new substrate finding → Issue 934 (consumer-side, riir-ai). File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 930 (2026-10-10 → closed 2026-10-12) — CMM sync-relation-surprise primitive (SyncBank, arXiv:2610.07907): CLOSED — PROMOTED TO DEFAULT. All measurable tasks landed: T1b accessor, T3 property tests, T4 G1a PASS, T5 G1b real-fixture PASS (δ_surprise 23/23 warm events at EVERY matched FP budget vs value-surprise 0/23; Wilson 95% intervals disjoint; McNemar 23-0-0; AUC 0.72 vs 0.55 — the pinning test re-measures per run), T6 G2 quiet-box (D=8 observe 54.8 ns, readouts 59.8 ns/pair, D=64 observe 2354.1 ns; load 2.15/16, AC), G4 zero-alloc, unarmed-per-instance path byte-identical (γ=0). Promotion = owner GO (do-as-suggest): katgpt-rs `605bc3d2b` (root+core default arrays, comments, README counts, catalog §147) + the riir-ai consumer half `9a1137859` (engine `sync_relation_gate` DEFAULT-ON per the 1049 Defense-3 shape; mmorpg forward + LTM stay opt-in; w_sync stays 0.0 — follow-ups filed at riir-ai Issue 1060). File removed per noise-reduction.

Outcome as headed; full text in git history.

## Issue 931 (2026-10-12 → closed 2026-10-12) — the "symmetric_eig QL divergence" was two basis_split defects manufacturing ±inf into the eigensolve: CLOSED — root cause round 3: the ZCA whitener built the wrong matrix (scaled eigvecs ROWS; eigenvectors are COLUMNS — ≈Σ⁻¹ only on the diagonal sigmas every test used) and the whitened-moment product aliased (M' written into the buffer still read as T, compounding W row-on-row to f64 overflow ~row 41 at d=64). Fixed at `be9b2cbd2`: true W = V Λ⁻¹ᐟ²Vᵀ (column convention) + three-buffer M' product + 3 two-sided regression tests (WΣWᵀ=I on rotated graded σ; moment_scratch == naive W M Wᵀ; graded style-shard e2e d=64) + the g4 alloc canary serialized (latent parallel-test race on the shared allocator counter) + 3 mechanical lint fixes in the T1/T2 tests. GOAT re-run: G1 PASS, G2 2.081 ms (<10 ms; the corrected whitener costs ~8% over the defective 1.923), G4 PASS ×5, adversarial PASS. T3 ai-half: the basis_purity_audit re-run via the riir-ai Bench-980 lattice (ai `37b029ae7` / riir-ai Bench 980 Addendum 2) — affect A1-fear SURVIVES (0.295→0.264 identity mass; robust, not an artifact); style's FIRST complete run reads S1 0/77 (no block structure — ai-1056 finding). symmetric_eig itself was never defective — its round-2 guards caught the poison exactly as designed (file removed per noise-reduction).

Outcome as headed; full text in git history.

## Issue 928 (2026-10-09 → closed 2026-10-09) — cross-repo drift-sweep debt: seal-std registration census + 4-wave repair: CLOSED — console/locale/instrument sweeps ALL GREEN family-wide (file removed per noise-reduction)

Census `c007cf543`; four waves closed family-wide: riir-shader `1f2a195`, riir-refine `c126f441`, riir-train `45fc7799`, riir-reflex `00b4ee1`, seal-remake `b69ee61`.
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

Final site seal-remake `db68f5e`; siblings riir-ai `9d138531b`, riir-chain `8a3b0f5`, riir-game-sdk `ef66117`, riir-clippy `f5ada0ec`; matrix 11,177 assertions green.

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

## Issue 969 (2026-10-27) — mmorpg-editor was seal-game-editor: one repo double-registered under its codename and its on-disk name; codename row retired (filed + closed in one commit, file never kept per noise-reduction)

mmorpg-editor was seal-game-editor: double-registered repo; codename row retired from repo_set and 21 pin files (`39762d55f` was the original registration).
Repo count 33 to 32; codename kept as citation leniency; filed and closed in one commit.

## Issue 968 (2026-10-27) — `block` 0.1.6 future-incompat killed by a vendored `[patch.crates-io]` fork in every workspace that reaches it (file removed per noise-reduction)

`block` 0.1.6 uninhabited-static future-incompat fixed by vendored fork `vendor/block` (`5e216a761`) via `[patch.crates-io]`; no upstream bump exists.
Gates: backend gpu_inference build + clippy, ObjC-block liveness arm.

## Issue 975 (2026-10-31) — `step_noise` modelless thrash monitor + DDR gate PoC: G1–G4 PASS, T5 consumers filed (file removed per noise-reduction)

PoC landed `349e07ee3` + `48fd0be4d`: six-archetype classification PASS, 28.3 ns/observe at N=8 (bar 100 ns), zero alloc. Feature `step_noise` stays opt-in (GOAT-tier, Research 485); consumers: riir-ai Issue 1143, riir-refine Issue 190, riir-dao Issue 009; model-based twin riir-train Plan 479.
riir-rethink Issue 047 LANDED `e7a770a` (report-only VoI readout; value legs blind until an outcome join exists); riir-instinct Issues 025/026 consume nothing from this PoC.

## Issue 978 (2026-11-03 → closed 2026-11-05) — ρ alignability gate (`nuisance_fraction`): T1–T5 complete, both consumer savings arms NEGATIVE, promotion REFUSED — the primitive stays opt-in (file removed per noise-reduction)

T1-T4 landed `e572a2281` (G2 corrected by measurement: 120-136 ms at d=256, ships a 300 ms release tripwire). Both T5 savings arms NEGATIVE (riir-refine Issue 201 `25832570`, riir-reflex Issue 106 `186a634`), so T4 promotion REFUSED; only the ranking rows measure cleanly. Re-open: a 768-D-class consumer where refused transport costs more than the rho read.
Re-adjudication 2026-11-20 (Issue 1236, CLOSED): on the true encoder output (riir-reflex Bench 201; riir-infer Issue 1239 fix `954b27be`) banking77 k=256 VIOLATES the Thm-3 floor on 17/17 seeds (structural: independence premise fails); the earlier "HELD" was the post-head residual. Primitive stays opt-in.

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

- **Primitives:** katgpt-core `lepski_cascade` (`estimators` umbrella).
- **G1:** A = 4.5 falsified as a serving constant (cell 1); A = 1 PASS on fresh seeds (cell 2).
- **G4:** zero allocations.
- **dash_attn arm:** `LepskiKRouter` + `compute_lepski_k` behind `msa_adaptive_k_lepski`, with the new `sigma_hat_bulk_mad_f32` (ranked-score σ̂; the NN-MAD collapses τ̂ on ranked values) — `e866932a1`. Consumer-half G4: arm allocations == inner router.
- **G2 (pre-registered in the test header, amo bd6baf63): FAIL.** End-to-end Lepski/fixed-K_max = 0.591 PASS / 0.910 PASS / 1.027 FAIL at n = 64 / 256 / 1024. Route-only overhead is +6.7–11%; at n = 1024 the scattered k̂ = 32 saves nothing. The bar killed it — not re-tuned; the arm stays opt-in.
- **Routed:** G3 + the reflex consumer → riir-reflex Issue 130 (`a81bd5af`); refine fan-out → riir-refine Issue 254 (`24c3155b`).
- **Consumer outcomes (2026-11-21):** refine 254 CLOSED NO-GAIN (watch row; re-open triggers in its record). reflex 130 CLOSED NEGATIVE — the compression-scoring premise REFUTED (riir-reflex bench 203 @ `9bba8aa3`: P-A 8/8 FAIL no depth headroom; σ̂ = 0 on 75–100% — LZ4 per-doc deltas are step functions, the noise scale the cascade needs does not exist; in-domain grids inert 160/160 at the ≤64-doc corpora; G3 never read — the pre-registered gates decided). Primitives UNHARMED (G1/G4 stand); the remaining open consumer is riir-ai Issue 1239 (DEC belief-field surface).
- **Lease closed:** katgpt-rs-f3@m3, epoch 1795184321, expires 2026-11-22T14:18Z.

## Issue 1210 (2026-11-13 → closed 2026-11-20) — SSD modelless extractions (Research 669, arXiv:2611.12016)

C1 subsumed by Issue 802 `jsd_topk` (Bench 802 G3: no-gate baseline dominates at micro scale). C2 `StabilityReason` rows `fd3f451e2` (Bench 982 NO VERDICT, label-degenerate). C3 Bench 983 (early lean 1.07, paper magnitude absent). C4 Bench 984 (knee τ≈0.48). C5 CLOSED-BY-SUBSTRATE: riir-infer Plan 623's dist wire ships hidden rows and replies `u32` argmax — logits never cross (re-open: a lane shipping full logit rows cross-host). C6 `sparse_kl_bound` `42adf44ec`. C7 `verify_cache` `e54b1623d`. All opt-in, no GOAT claim.

## Issue 987 (2026-11-08 → closed 2026-11-20) — Cactus NeurIPS 2026 follow-up leads (Research 657)

Consolidation issue; closed by disposition, every lead landed/measured or relocated (deferred, with its trigger) to its owning repo. ε-width census CLOSED (riir-infer 1185, Benches 957/958: width budgets are a census table, not a policy — keep the sink pin). CQ3 league cell → riir-infer Issue 1186 (4090 lane). Arm B recall LOSS (riir-neuron-db `c37e4ee`; opt-in forever; plan 338). Sensitivity ranking COMPLETE (riir-infer 1188, `45778ee` + `d825892a`). AGCL gate + sidecar → Plan 633 (T0–T3.4 landed, T4 promotion deferred, issue 994 tie-rule `>` closed). `pick_latch` T0 `c9bdb533b`; both consumer GOATs NEGATIVE (riir-reflex 116 / Bench 176 — bounded cosine scores hold forever at the defaults; riir-instinct 032 `c1af2dd` — structural no-op on evict-on-consult); primitive stays opt-in. Lineage check: NO COLLISION — cite `Ternary-Bonsai-2-27B-PQ2_0` vs "Cactus Bonsai (1-bit QAT)", never bare "Bonsai-27B". Relocated deferred leads: adoption-gated engram delta → riir-ai 1249, limelight-keyed brain residency → riir-ai 1250 (`d31c89852`), temporal-residency kernel_opt rule → riir-refine 253 (`6056ff99`), transfer probe → riir-rethink 065 (`806d158`). Removed issue text: `git log --diff-filter=D -- .issues/987_cactus_neurips2026_follow_ups.md`.

## Issue 976 (2026-10-31 → closed 2026-11-20) — JetSpec++ outcome-distribution speculation cache (Research 641 modelless track)

Owner directive "claim and fin" (katgpt-rs-3c@m3). This landing shipped `katgpt_speculative::outcome_cache`, opt-in feature `outcome_cache`:
- P(k,a) is built from a cumprodsum chain over drafter confidences and BLAKE3-committed `BonusHistogramPod` freeze/thaw, KL-gated.
- Bonus rows come from the drafter residual, with Katz backoff onto the Pod.
- Selection is top-B or split-conformal λ, compared against two fixed baselines.
- Recalibration is histogram-binning: counted, not fitted.

[Bench 990](.benchmarks/990_issue976_outcome_cache_goat.md) ran every pre-registered gate on a frozen, BLAKE3-pinned, teacher-forced Austen bigram trace, and all PASS:
- Prop 2b dominance at B 1..16 (B=8: 20.77% vs 16.63%);
- coverage 0.906;
- CRPS 0.365× the conformal-naive floor;
- G4 0 B;
- determinism.

The gates also measured two negatives: the context-free Pod alone loses at B=16, and the residual without backoff loses at B≥8. Not promoted (no serving caller). **Re-open/promotion trigger:** the riir-infer `multi_host`/`disaggregated` lane moves to a serving posture, OR a real multi-request batch caller for Plan 339 lands. On either, re-run the battery on that caller's frozen trace. The repo-prose corpus question was answered NO (self-referential). The stranded ref `refs/wip/i976-stranded` was superseded and deleted. Full issue text: `git log --follow -- .issues/976_jetspecpp_outcome_cache_fusion.md`.

## Issue 996 (2026-11-20 → closed 2026-11-21) — Surgical read-patch artifact class + modelless extractions (Research 492 owl distill)

Owner directive "finish this" (m3). Landed `katgpt_core::surgical_read_patch` (feat `0a272bf97`) — opt-in KEYLESS under the `formats_weights` umbrella (Issue-1222 cap-era ride; feature count 296/300 unchanged): (b) row-sparse WRITE-FROZEN weight-delta container — canonical bytes (KSRPT v1) + BLAKE3 `SurgicalPatchArtifact` + `SurgicalPatchSlot` monotonic mount (GraftSlot A2 law), merge `W[idx] += scale·b_i @ a` with the Issue-940 fold pinned and atomic refusal, `projection_to_lora` → dense-b `LoraAdapter` riding the EXISTING `lora_apply` (no new kernel), ternary models take the side-patch shape only; (a) census scorer `census_scores_into` + Issue-940 `select_top_into` + closed-form `construct_from_census_into` (typed `NoSeparation` abstain); (c) `plan_fact_swaps` (BLAKE3 manifest; control = same artifact on the UNmutated corpus). PROVEN hermetically: 27 in-module tests (split to `surgical_read_patch/tests.rs` per the ~2048-line soft limit) + 3 integration gates ([[test]] required-features — never green-zero; thread-local counting allocator G4 merge-path 0 allocs; byte-lane e2e bit-identity; KB-scale ≈1.25 MiB vs ≥7× dense twin). Golden pins: canonical `999984132f31ee15f6ca24d9e682d27861ac8d74b2a1f79129146b2896f6a982`, fact-swap `770230988ce3ae438697aa96ae7de2d2864962c5dcf891ba912b45371fd9fca1`. PRE-REGISTERED NOT RUN (owl artifacts absent on disk; consumer-gated — riir-train Issue 686 carries the trigger): closed-form-vs-trained fusion quality (in-character within 5 points; val loss within +0.02), census-vs-trained-L0 ranking, attribution-vs-causal gap. Claude verdict round 1 AGREE (session 998e88b2; its five conditions executed: tests split, rebase on 2cdfff31d, lease noted here — the issue never carried a `**Claimed:**` line, it was owner-directed same-session, refine dry-run 0 oracle-anchored findings at the armed posture, sibling commit). Sibling record: riir-train Research 492 Path 0 rows updated `670a23c39` (Issue 798 law; first-pushed as `4766e726`, rebased onto upstream 973caf0a2 the same session). AGENTS.md carries the primitive section (docs commit, this one). No lease row existed on the issue file — owner-directed work, closed same session. Full issue text: `git log --follow -- .issues/996_surgical_read_patch_artifact_class.md`.

## Issue 1242 (2026-11-23 → closed 2026-11-24) — claim_lease_check `--lint` crashes on Windows: the selftest's nested subprocess returns stdout=None (the pipe-reader death class), blinding every Windows lint call

Filed by zed-989683dc@4090 from the live reflex-132 lint calls on shikuwa (reproduced every invocation under py3.10 AND py3.14): `selftest()`'s nested `sp.run(..., capture_output=True, encoding="utf-8")` dies when the child's fast exit tears the pipe down under the Windows reader thread — `stdout` lands `None` and the unguarded `"REFUSED" not in refused.stdout` TypeErrors. Because every `--lint`/`--item` invocation runs the selftest preamble FIRST, no Windows lane could run the tool at all (the file verdicts themselves parsed fine). `fetch_head_age`'s `git rev-parse` (the LIVE lint/item path) and `prove_fires`' `git init`/`clone` shared the same class. Fix `580d0dd63` (claimed `9d3773c27`, zed-b175c253@m3): one shared `run_capture()` helper — temp-FILE stdout/stderr (no reader thread to lose), `PYTHONIOENCODING=utf-8` pinned on every child (the cp874 Thai-console encoding class the fleet's other Windows scripts hit), explicit utf-8 decode with errors=replace; all three spawn sites converted; callers check `rc` + text, never stream presence. m3-verified (selftest PASS, `--lint` clean, `--item 1242` adjudicates, docs_gate 37/37 fresh at the fix); Windows re-verify PASS on shikuwa by zed-989683dc@4090 under BOTH py3.10 and py3.14 (the exact reproducer, no traceback, no Thread-1 death). En-route lesson re-paid: the fix lane's own claim line went MALFORMED at birth (the mid-line-split glued-prose trap — replacing a Status line's prefix left the old prose glued after the expiry token, the Issue-1226 blind class live) — caught by the tool's own lint on the first `--lint` call, reshaped in the fix commit. Full issue text: `git log --follow -- .issues/1242_claim_lease_check_lint_crashes_windows_selftest.md`.

## Issue 1245 (2026-11-25 → closed 2026-11-26) — main-push CI script defects: rft-gate tomllib import floor + wasm32 runner/toolchain classes, plus the clippy-1.100 deny-between-releases residual (found by the Plan-635 main ff, first main CI run in 1904 commits since 2026-10-07)

Found by amo-idle-i635-gatemerge on the develop→main ff `bf479a709`: three red lanes, two runner-env classes + one real-content class (the latter fixed before this issue existed, `d4790394e` — the 12 `-D` lint-floor residuals since 10-07). **T1 `6e15be5bf`** — the tomllib floor: shared shim `scripts/toml_compat.py` (stdlib tomllib → tomli backport → loud refusal naming both remedies; `ModuleNotFoundError` deliberately so existing lazy-import guards keep working), 11 direct `import tomllib` sites swapped (the first grep census was `head`-truncated — the untruncated sweep found 3 more through import chains: cfg_gated_target_audit, feature_cap_gate, all_ignored_target_audit), 4 workflow `actions/setup-python@v6` python-3.11 pins ahead of the bare-`python3` lanes (runners don't carry uv; setup-python is the platform-standard pin; uv stays the dev-box remedy named in the shim). Docs gate green on main. **T2 `442848712`** — good_lp/highs-sys structurally unreachable from wasm32: the "install a wasm32 cmake toolchain" option REFUTED first (cmake-rs passes the target OS literally; cmake has no `Platform/unknown.cmake`, so "System is unknown to cmake" is by construction — unfixable in any runner env); dep rows target-gated (`cfg(not(target_arch = "wasm32"))`) in katgpt-tokenizer + katgpt-percepta with the good_lp-bearing surfaces compounded to the moka-wasm native-gate shape — 29 cfg sites, no plain-feature cfg remains; immunity proof: `cargo tree --target wasm32` with features FORCE-ENABLED shows 0 good_lp/highs rows — no feature combination can pull highs-sys into any wasm32 plan; `Cargo.lock` untouched (target-gating changes membership, not the lock). The CI activation trigger root-caused separately and is trigger-independent by design: `RUSTUP_TOOLCHAIN=stable`'s wasm32 target was never installed by the dtolnay action's `targets:` input (action/runner drift since the 10-07 green) — explicit self-sufficient ensure step (`rustup target add wasm32-unknown-unknown --toolchain "${RUSTUP_TOOLCHAIN:-stable}"` + presence grep) landed in both wasm32-lane workflows `36e83604c`. **T3 residual `c4deb6811` (2026-11-26, zed-2d6d439c@amo — root-caused WITHOUT the auth-gated log, which was the issue's stated unblock):** run-21's 9-second wasm32 lane fast-fail is clippy **1.100's** (CI stable moved to 1.100 on 2026-11-12; the boxes ride 1.99.x) stricter `needless_range_loop` firing on 16 lib sites the pin reads clean — the deny-between-releases rot class. Forensics without auth: the public jobs API (ensure step 0 s PASS, lane step 9 s FAIL) + a local `RUSTUP_TOOLCHAIN=1.100.0` run of the exact lane command reproducing the failure in shape (11 katgpt-core errors); run-19's 54 s = post-bump Swatinem cache-key MISS (rustc rides the auto-key) vs runs 20/21's cache-on-failure HIT — all three runs one cause; the earlier "corrupt cache registry" hypothesis RETIRED. Fix 17 files +86/−80, semantics-preserving (visit order/early-exits/index arithmetic pinned): percepta legacy/mod.rs ×7, core ×9, pruners ×4, spectral ×1, forward prefill ×2, attn dash_attn ×1, root tf_loop ×1. Verified BOTH postures (exact lane at 1.100.0 isolated + at the pin, both simd128 arms + 2 GOAT targets), native clippy `-D warnings` 0 on touched crates, pin all-features deny-list sweep 0, lib tests core 2523 / pruners 126 / percepta 40 / spectral 85 / forward 131 all 0-fail, narrow postures (dash_attn + zha) 0, rustfmt clean. **Closing receipt: the wasm32 gate's GREEN run 45724524133 on main `45e859ca0`** (third ff `c4deb6811`→main; docs commit is this fold). **Named follow-up (not a block):** ~55 further 1.100-new `needless_range_loop` findings at `--workspace --all-targets` — tests/benches/examples (bench_337/711/454/778, sheaf_admm_goat, manifold_bandit, qmc tests) + lib sites the wasm32 `--lib` lane never lints (hmm_control/solve, mux_latent/inject, region_subspace, subspace_phase_gate, subspace_steering, katgpt-dec heat_kernel/hodge, katgpt-tetris rulebook, katgpt-sleep consume, katgpt-extract estimate) + one `collapsible_if` (lifted.policy) — rides the next deliberate full-gate run (Layer 3, weekly): fix the set there or the weekly reds as designed rot-detection. Also noted pre-existing: `scripts/clippy_posture_gate.sh` is committed with CRLF endings and cannot run as-is on this tree (the dash_attn/zha postures were verified by their direct commands). Session record: the whole adjudication ran on the UNAUTHENTICATED API ceiling (no token on box) — the root cause was reached via public jobs/step data + local reproduction. Full issue text: `git log --follow -- .issues/1245_main_push_ci_script_defects.md`. **Follow-up DISCHARGED same day (`13c62d2d3`, zed-riir-refine-idle@amo):** the "fix the set there" branch taken before any weekly red — the ~55-site census was itself cascade-truncated (each fixed crate unblocked its dependents' findings), true population ~120 sites in 119 files across 13 crates + root, all hand-fixed semantics-preserving; verified at BOTH 1.100.0 and the pinned 1.99.0 (`--workspace --all-targets --all-features`, full deny list, exit 0 both), rustfmt 2024 clean, core lib 2523/0; the two workspace-test failures surfaced by the sweep (bench_886 G2a, bench_894 kvarn gates) proven PRE-EXISTING at clean-HEAD worktrees and filed as Issue 1246. Full issue text: `git log --follow -- .issues/1245_main_push_ci_script_defects.md`.

## Issue 1247 (2026-11-26 → closed 2026-11-26) — Looped-family WSM cure read: T1 refutes the premise — no copy-through/positional-drift pathology exists in the shipped looped lanes; T2/T3 not triggered

Filed from riir-infer Research 045 §5 T5 (the WSM "Weight-Space Micromachines" forget-mask + rotary position reset as candidate cures for the looped lanes' "copy-through pathology"). Claimed and T1-executed same day by zed-m3-wsm-followup on m3 (interactive lane, read-only — no builds). **T1 verdict: the gap is NOT real; the issue's premise was wrong about our code.** The code evidence: (1) **No cross-iteration KV reads anywhere** — `forward_looped` (src/transformer/variants.rs) and `forward_training_free_loop` Block/Layer modes (src/transformer/tf_loop.rs) both run write-before-attend: each iteration's K/V for the current token is written to its own-layer slot `[pos]` BEFORE `attention_head` runs, and `attention_head`'s window `0..t_n` (`t_n = pos+1`, katgpt-forward/src/forward.rs L72) therefore reads the CURRENT iteration's freshly-written K/V — iteration k never attends iteration k−1's KV. The cross-iteration information channel is the residual stream ONLY, which the shipped stability stack already manages extensively (Plan 428 `LoopStabilityMode::{InterLoopNorm,FixedAnchor,StateNoise}` + Issue 698 FixedAnchor/Mean-cache + Issue 717 damping + Issue 731 residual-exit + Plan 617 guidance/settle + Issue 929/Research 614 DecodeReinject). (2) **No per-iteration positional drift** — positions are absolute and fixed across iterations (wpe added once OUTSIDE the loop, variants.rs L254-261; the riir-infer dory lane pairs rope per absolute position for every loop), so WSM's rotary position reset has no target in the depth-loop shape. (3) **Iteration isolation already ships where trained semantics want it** — riir-infer `DoryCachePolicy::PerLoop` (dory/forward.rs: "loop `t` of position `p` attends loop-`t` keys/values of positions `≤ p`", k slots per recurrent attention block) IS the forget-mask analog, as a trained cache layout; `LastLoop` is the serving compression (QRR i1241 `CacheVerdict`-certified `CacheStrategy::Last`). (4) Research 414's cross-iteration attention fixes (FLA / Attention Injection — the only taxonomy members that would CREATE iteration-to-iteration attention) never shipped (414 §2.2 gap table ❌); the premise had inverted the gap. (5) WSM's actual target shape — multi-try appended as tokens in ONE call, later tries copying earlier tries through attention at growing rotary distance (their GSM8K 8-tries datum) — is a decode posture this stack does not use: the house retry strategy is rollback-and-rewrite (`speculative_step_rollback` KV snapshot; dory `truncate`), which keeps neither failed tries in context nor drifting positions. T2 (cell pre-registration) and T3 (implementation) were gated on "only if T1 shows the gap is real" → not triggered; the WSM mechanisms stay a WATCH-ROW: if an in-context multi-try decode lane ever lands (append-retry, not rollback-retry), the forget mask + WPR are the named cures — recorded in riir-infer Research 045 §2 row 8 / §4 / §5 T5 and Issue 1256 T5 (premise corrections landed in that repo's closing commit). Lease claim folded into closure (claimed 1795673675, zed-m3-wsm-followup). Full issue text: `git log --follow -- .issues/1247_looped_family_wsm_forget_position_reset.md`.

## Issue 1248 (2026-11-26 → closed 2026-11-27) — Closed-form loop-depth extension for looped forwards (FP-Solve class): hermetic PoC T1–T7 LANDED, the ladder verdict — the EDIT wins; T8 consumer-gated

From Research 697 (rse_looper FP-Solve distill @ `765453d1`): an iterated computation at depth d supervises its own extension to d+1 — per control matrix a protected-ridge solve (edit Gram + pass-domain keep Gram + ridge, f64 solve / f32 apply) → rank-r `QuantErrorLora` overlay pair on the looped layers' control tensors, base artifact unmoved (the overlay law), zero per-request cost in the MERGED posture. The loop is the only label source — no facts, no teacher, no gradient (the §3.5 path-2 class). The `loop_depth_ood` fixture (constructed pass-indexed gate, PINNED continuous pass-indicator encoding — never one-hot: G0 would pass trivially and bar (b) would fail for the wrong reason; geometry REVISED at implementation with the revision note — the round-1 two-axis geometry could not satisfy its own G0 bar). T1–T7 landed `f73041393`→`7840516b0`: R2 fault localizer (site = (layer 1, d→d+1)), R3 gate alarm (fires exactly at d+1, kept passes bit-identical), R4 governor LANDED then DEMOTED by the ladder (γ-lag cannot arm before the fault pass; the projection deletes healthy content — demote-not-poison, honest mechanism note kept), T5 edit arm REPAIR 0.403 → 0.9988 at d+1 with bar (b) d+2/d+3 extrapolation SURVIVED (0.9989/0.9989; two transcription bugs — solve-side transpose + thin-SVD U-row — caught by the fit census, not by review), T6 ladder verdict the EDIT wins over baseline/damping-incumbent/governor (one frozen read), T7 cost census (artifact 4.00× smaller than dense at r=D/8; unmerged chain ~9.1% over base, disclosed). Promotion NOT claimed — T8 (the real-model cell, the GOAT gate) is `- [-]` consumer-gated: opens when a converged looped checkpoint lands (Plan 447's ARLoop/Ouro rows), under Plan 447's own status line. Research 697 carries the verdict record (`0293f4a8d`). Full issue text: `git log --follow -- .issues/1248_closed_form_loop_depth_extension.md`.

## Issue 1249 (2026-11-27 → closed 2026-11-28) — the len_derived drift sweep's pre-existing reds: argmax eyes row pinned, 4 cross-repo stability flips adjudicated (riir-train's late_state_loop lanes are the decisive callers), the 2 walk-floor delegation rows re-measured, plus the orphaned sweep's 2 committed kin_infer offenders fixed in riir-ai

Filed alongside the i1245 residue landing (riir-infer `09d41700`); executed next session by the same lane (zed-68667e1d@m3). Step 1's fetch disproved the stale-checkout hypothesis — riir-train ff'd 30 commits (2b72e032f→b9cdbcb42) + riir-reflex 3 (1dae2a31→6e7b1c08) and all three classes survived, so they are real. **(1) Argmax eyes row** — `sampling_cubecl.rs argmax_f32_last` input: provenance read per the sweep's own law; the handle is the resident lane's `logits` field (created `vec![0.0f32; vocab]`, ternary_deltanet_gpu_forward.rs:3883) and the launch declares `self.config.vocab_size` explicitly, so the kernel body's `input.len()` reads the declared size — exact by construction, persistent field, eyed not fixed. **(2) The 4 stability flips adjudicated** — mechanism verified in the audit's reason strings: riir-train's `late_state_loop_gpu/backward.rs:563/564` + `mod.rs:655` are the ONLY PERSISTENT-UPSTREAM callers of the guard-only `add_bias_row_f32` (x+bias) / `relu_f32` (x) / `add_f32` (b) wrappers (every other caller site UNRESOLVED or EXACT), so dropping riir-train leaves a caller set that is not provably clean → UNRESOLVED. Direction conservative; pinned in `len_derived_stability_expected.txt` (first rows since the 928-wave-4 retirement) with the root fix named (kernel-side element count via the explicit params idiom, the sigmoid/silu retirement precedent riir-infer `02e7a65`) — each row retires when that lands; deferred while riir-infer's GPU tree is hot. **(3) Walk-floor delegation rows** — `orphaned_attr_drift_floors.txt` re-measured 2026-11-28 via the sweep's own counter: riir-ledger 7 .rs / 1 cfg site → `4 1 0`, seal-sprints 1 .rs / 0 cfg sites → `1 0 0` (min_rs 1 = the walk-blindness floor at measured 1); both registration notes updated (they had rotted: "3 serde-only files" and "docs-only"). **(4) Bonus class found en route** — the orphaned sweep itself read **2 committed offenders in riir-ai** (`quest_combat/state.rs:1154/:1695`, `#[cfg(feature = "kin_infer")]` + blank line + `kin_bonds` init — the attribute already bound across the blank line, whitespace-only defect): fixed in riir-ai `6bbd68ea8` (2 deletions, semantics byte-identical, attr-adjacent-item the rustfmt-stable shape), pushed; the sweep's MASKED verdict half did exactly its job (worktree read orphaned=0 while HEAD still carried 2, refusing the pass until the commit landed). Final receipt: len_derived sweep **PASSED** (4 pinned / 0 NEW flips, 17 EYES addresses, 0 joined findings, 295 binds); orphaned sweep green at the post-commit re-run. Lease folded into closure (claimed 1795814641, expires 2026-11-29T21:30Z — closed early with all four steps landed). Full issue text: `git log --follow -- .issues/1249_len_derived_sweep_preexisting_reds.md`.

## Issue 1252 (filed + closed 2026-11-28) — numbering gates blind to directory-class allocations: LANDED both instruments (file removed per noise-reduction)

The reflex bench-208 incident class: the i135 closure landed `.benchmarks/208_i135_posture_root_cause/` without its
highwater bump and no instrument saw it — both `numbering_gate.py` and `numbering_drift_sweep.py` census allocated
numbers from numbered .md files only. Fix `55bdd689b`: DIR class added to the staleness census in BOTH instruments
(worktree `is_dir()`, HEAD via head_listing's trailing-path projection; sweep hoisted above the serial-dir continue —
the gate's scope, one record two instruments); `.docs` excluded (measured false-positive: instinct `05_resources` vs
hw 1 — the docs book's numbered folders are a sort scheme); non-md FILE holders deliberately out (plan-tagged
artifacts: riir-ai `932_10k10_sb.sh`, riir-refine `234_*.jsonl`); the duplicate classifier stays .md-only
(`040_doc.md` + `040_datadir/` is not a COLLISION). Known-legitimate above-counter holders pin in
`scripts/numbering_above_expected.txt` (membership + reason, BOTH directions — unpinned walls, STALE pins wall);
reflex `.benchmarks/617_openthai_exl3_4090` pins as the raw-home shape its own landing `3cad008` documents.
Follow-up `f08b5971f`: claim_lease_check's Issue-1240 highwater freshness walk had the same blindness — the dir
class added there too (non-md files stay out, selftest arms added). Fleet:
28 repos PASS, 6 empty-walk refusals pre-existing (exit 2 old and new), reflex 0 with the pin, the pre-change
baseline (git archive HEAD) reproduces the same standing sweep reds — zero new findings. The incident replays as the
selftest's positive arm. En-route incident, self-caused and repaired in-session: a `git stash pop` after a FAILED
pathspec push consumed the stack's foreign top entry (`wip: katgpt-rs 1239...`, 2026-11-24) into the shared tree
with conflicts — repaired to the pre-pop state (checkout HEAD + rm stash-recreated files), the stash entry itself
intact for its owner. Lesson recorded: never pop a stash you did not create; verify with `git stash show` first.

## Issue 1256 (filed 2026-11-30 → closed 2026-12-01) — BalanceKV port: T1-T5 LANDED, MIXED GOAT, stays opt-in

`katgpt_core::kv_eviction::balance` (attention_memory umbrella, no own key): SoftmaxBalance (Self-Balancing Walk over the exp-kernel feature space via the kernel trick, φ never built) + MergeAndReduce levels + value-norm octave buckets; the denominator twin rides as an appended `1` coordinate; per-batch key mean-shift; seeded SplitMix64 signs, f64 fixed-order folds, 0-alloc steady state. GOAT Bench 998: the issue's pre-registered c_scale 1.0 FAILED the falsifier (0.336 vs uniform 0.210 — the theory-sized walk is a near-coin and coin-halving trees lose ~2.7× ESS to a fixed-size draw); c_scale re-calibrated on held-out seeds to 1e-3 (pinned default, gate-asserted) then passes on the MEAN (0.197 vs 0.210) by tail robustness (worst seed 0.236 vs 0.405) while the median favours uniform and needle recall FAILS the null bar (0.016 vs rand_keystone 0.086). Verdict KEEP OPT-IN; T6 (riir-infer `kv_evict.rs` arm) stays pull-gated — re-open trigger: a consumer wanting worst-case attention error at fixed budget with no needle-recall need, re-calibrated on its own KV geometry. Research 699 carries the closure note.

## Issue 1260 (filed + closed 2026-12-04) — Issue 1248's FP-Solve repair promoted to `katgpt_core::fp_solve` (feature `fp_solve`, opt-in) for riir-train Issue 713 T3; a σ-scaling bug in the inherited overlay fixed

Issue 1248's deferred, consumer-gated T8 opened its library half: riir-train 713 T3 (the bonus-vs-no-bonus ablation, whose baseline arm IS this repair) could not depend on a sibling's `tests/common`. `0260c2ac7` moved the generic algorithm verbatim — `FpSolveCaptureBuilder` (the loop-as-label capture rows: keep rows on passes 1..d, `dY = y_d − y_{d+1}` at d+1; BLAKE3 capture digest), `fp_solve_edit` (protected-ridge f64 solve, no FMA so the bits hold, thin-SVD rank-r, envelope digest), `overlay_add_into` + `OverlayScratch` (unmerged apply, empty overlay structural identity); rectangular `d_in ≠ d_out`; typed `FpSolveError` replaces the asserts. The fixture keeps its forward and calls the library; t5–t7 are `required-features = ["fp_solve"]`. Proof of no behavior change: envelope digest byte-identical `66bcd987…d058`, ladder unchanged. The new rectangular unit test then caught a 1248 T5 defect no cosine bar could see — U rows were `Δ·v/σ` (unit), so the overlay applied `Σ u·vᵀ`, every direction rescaled by 1/σ. `8d926b0b8` folds σ into U: edit arm 0.9988/0.9989/0.9989 → 1.0000/1.0000/1.0000 (d+1/d+2/d+3), keep drift unchanged 0.999998, all 1248 assertions green; envelope → `ef69c9b6…8435`. 1248 T8's real-model cell stays with the consumer (riir-train 713 T3, which also still needs its T1c RK2 readout). Research 697 carries the note. Full issue text: `git log --follow -- .issues/1260_fp_solve_library_promotion.md`.

## Issue 1260 re-spend + the x86 matrix cell-8 fix (2026-12-06, `3b2ed60b0`, zed-d46d9b31@amo) — drafter_lora FD-SGD trainer: global-norm gradient clip (100.0) + best-epoch restore; the fp_solve 1260 collision pinned

The attempt-4 x86 matrix adjudication (Bench 1000) reds `test_drafter_lora_training_converges` deterministic ×3 alone on the 4090: initial 13.0191 → final 3.48e29. Fix `3b2ed60b0`: `train_drafter_lora` (a) clips every pair-update to `FD_GRAD_CLIP_NORM = 100.0` (far above the healthy FD regime — ordinary trajectories never clipped) and (b) restores the BEST-epoch snapshot on return (the loop tracked best_loss but returned the last epoch's weights — the worst state on a diverging trajectory; returned loss ↔ returned weights now agree). Root cause corrects the filing's note: a ~1-ulp Box-Muller init difference (Windows MSVCRT vs macOS libm — the t698/806 class) lands x86_64 on a sibling trajectory where the unbounded `eps=1e-3` FD-SGD step compounds a steep surface patch exponentially; amo's trajectory descends. Evidence: amo aarch64 6/6 green both postures (T8 → 3.4280; T9 0.062 vs baseline 0.005 — keep-best improved it over the unclipped 0.045); katgpt-forward lib 131/131; riir-examples `recfm_cross` 5/5; 4090 x86_64 at the fixed tip 6/6 BOTH postures (T8 → **3.0458**, best_epoch 3.1853; T9 0.058 vs 0.005; job `01a24bd5-87d5`; pre-fix repro cells `01a24bc9`/`01a24bce` proved only T8's strict assert ever caught it). `scripts/x86_64_matrix_expected.txt`'s recorded-exception row left (stale-pin rule) with a RESOLVED note. En-route finding: the f7e9b5fcf filing RE-SPENT issue 1260 (fp_solve held it 2026-12-04, closed+removed `880d89449` with its own HISTORY row) — the highwater bump raced the closed holder and the gate walked an UNPINNED above-boundary collision; pinned in `scripts/number_collisions_expected.txt` (citation_weight WEAK +3 fp_solve, 8 UNRESOLVED — declined, live holder keeps). The duplicate `.issues/1260` home removed per the fixed-issue law; Bench 1000 is the surviving record. Lease zed-d46d9b31@amo (epoch 1796567839) folded at removal. Full removed-issue text: `git log --follow -- .issues/1260_x86_matrix_attempt4_cell8_verdict.md`.

## Issue 1257 (filed 2026-11-30 → closed 2026-12-09) — `plastic_overlay` POC in katgpt-types: every scope landed; G3 closed by the consumer wiring (riir-ai 1317); the file removed per the noise-reduction rule

The bounded self-referential SyncBank overlay (`PlasticOverlay<D, K>`, katgpt-types ungated module beside `sync_bank.rs`, the sync_bank consumer-side-gating precedent) landed across four sessions: T1+T2+G4-early `f00b62979`/`92c522e8e` (the primitive + G1 five-fixture gate + the alloc gate), T3 utilization + T7 saturation-tripwire `d19952495` (the paper's REQUIRED utilization arm — live beats frozen-P̃ 23/23 vs 0–1/23 at every matched FP budget, paired LB95 +0.8696; the saturation tripwire proven live by the first-draft negative), T5 detector-vs-incumbent `c2b85df03` (JOIN-AT-CEILING vs the δ_surprise lane, 23/23 everywhere, McNemar p = 1.0), T4 demote-the-loser + G2 in the same gates. The last open row was **G3 (consumer-side feature-off bit-identity)** — closed by the consumer wiring it gated on: riir-ai Issue 1317 (`e1cce29a5` the wiring, `9810c7542` the close) landed `sync_overlay` on the `sync_relation_gate` lane with the G3 runtime pin `overlay_is_a_second_channel_the_incumbent_bits_do_not_move` (per-tick to_bits() on the incumbent channel's scalars, armed vs disarmed, disarmed rows carry the zeroed overlay scalars) + the feature-off posture compiling the whole module to nothing by construction. Promotion talk stays owner-gated per T4's law (the config default stays `overlay: None`). The 2026-12-09 close pass (amo idle lane zed-12c3d570@amo) verified the landed state on origin and removed the file; no prior HISTORY row existed — this row is the record. Full issue text: `git log --follow -- .issues/1257_plastic_sync_overlay_poc.md`.
