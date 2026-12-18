# Plan 644 — Fused chained conditional head primitive (the byte-patch output head, fused)
**Status:** BytePatch follow-up closed 2026-12-18. SPLIT VERDICT LANDED 2026-12-15 — decode CLOSED NEGATIVE final, scoring GOAT-PASS
→ the scoring-only rescue lane OPENS (Bench 1006; delegated verdict session `34a36959` r1
AGREE executed in full: asm check → GEMV arm → gates → G2 ×2). T9 rescoped by riir-ai
1329's 2026-12-15 re-homing amendment: post-C2-freeze the port-side hand-rolled shape is
retired — the fused head lands in the C4 runtime crate `riir-infer-bytepatch` (riir-infer
Issue 1330), port-side cells measurement-only. **T9 EXECUTED + G2 MISSED at the pinned
m=32 shape on BOTH boxes (m3 0.891 / amo 0.927 vs ≥ 1.15 — riir-infer bench 1342) →
the scoring promotion DEMOTED per this plan's law; the module stays opt-in-additive
(correctness green, zero runtime path); the m=64–128 mid-band (6/6 cells ≥ 1.15
two-box) recorded as the named re-scope candidate — a NEW pre-registration, never a
retune.**

**Lease closed:** distillation@m3, 1797354794, expires 2026-12-17T17:26:34Z — closed 2026-12-15 with T9 executed end-to-end and the G2 verdict recorded (riir-infer bench 1342; the decode line stays DEAD; the re-scope candidate is claimable by any lane via a fresh pre-registration).

- **Decode (m=1) — demote FINAL, on a sound record at last.** The asm check proved the
  original miss was never a missing-NEON story (the old scalar remainder loop was
  auto-vectorized register-resident broadcast-FMA — refuting BOTH the c92ce4beb
  "fused-without-NEON" wording AND the verdict round's aliasing suspicion). The explicit GEMV
  arm still landed (same machine shape made explicit + the per-lane ascending-kk FMA chain as
  a pinned contract): fused decode cost dropped 21,676 → 13,297 ns/iter (−39%) and the ratio
  flipped sign 0.73 → 1.1168 / 1.1142 — but the ≥ 1.25 bar MISSES reproducibly. Mechanism of
  record: **both arms vectorized; equal MACs; the fused path pays more elementwise work
  (zero-fill + bias + gathers) than staged's conditioning; no algorithmic edge at m=1** (the
  naive allocating reference sits at 13.5 µs — all three forms within ~11%). The miss ladder:
  0.73/0.73 m3 + 0.68 bmo pre-fix, 1.12 m3 post-fix — the bar was never reached in any form.
- **Scoring (m=32) — GOAT-PASS, first-ever measurement of the arm.** 3.8493 (3.7440..4.0452)
  / 4.0151 (3.8892..4.0891) vs the ≥ 1.15 bar — fused 34.6 µs vs staged 133.4 µs per 32-row
  forward (tiles engage, groups=8; one stacked GEMM replaces K conditioned GEMVs). The
  restructured cell runs the scoring arm unconditionally, so this number exists.
- **Rescue lane opened:** T9 re-scoped to scoring/eval postures ONLY (the decode gate line
  dies; the ports' decode path stays staged); riir-ai Issue 1329 row 1 resurrects scoped to
  the ports' scoring path, claimable. The `chained_head` feature stays opt-in; no decode
  promotion; the scoring promotion claim belongs to the rescue lane's cells at the consumers'
  real shapes. Battery at --release: 10 passed / 0 failed (the new
  `g1_remainder_arm_matches_tile_rows_bit_identically` gate green on both shapes incl. a
  nb=0/partial-tail fixture); clippy -D clean; refine dry 0 oracle-anchored findings; the
  optimize-rust checklist walked (#7/#8/#2) — Bench 1006 §Discipline ledger.
**Lease closed:** zed-06578544@m3 (Research 710 continuation), 1797351539, expires 2026-12-17T16:19Z — closed 2026-12-15 with the split verdict landed (decode demote + scoring rescue lane filed); the rescue execution is claimable by any lane, the 1329-row-1 homework holder (zed-987f9a46@amo) notified.

**History:** verdict CLOSED AGREE (session fcd94f68 r3) → Phase 1 (T1–T4) landed `f626ea032`
(the `chained_head` module + 9/9 hermetic battery; NEON 4×16 pre-packed projection + scalar
fallback; typed bounds MAX_STAGES 8 / MAX_ALPHABET 4096 / MAX_TABLE_BYTES 16 MiB → typed
Staged fallback; T2b clone-free staged comparator; T3 Gumbel-max SplitMix64 strict->
first-index; T4 CE instrument; BLAKE3 freeze/thaw cache; feature-cap grant row, cap 200/300)
→ Phase 2 G2 MISS-DEMOTES ×2 on preflight-clean m3 windows (Bench 1002, `e13fe2234`; ratio
0.7288 / 0.7241 vs ≥ 1.25) → cross-box confirm bmo 0.6776 (Bench 1003, `e64fc68ed`) →
mechanism correction `c92ce4beb` (the m=1 arm never engaged the explicit NEON path;
`cargo refine` verified 0 oracle-anchored clippy findings; optimize-rust checklist disclosed
as not-walked) → re-open under verdict `34a36959` (asm check + explicit GEMV arm + re-run)
→ this split verdict (Bench 1006, `1006_plan644_reopen_round_split_verdict.md`). Prior
leases: Pixel-rs@m3 (epoch 1797149435, the Phase-1 holder, absent from live threads) →
zed-06578544@m3 epoch 1797178459 (the demote round) → zed-06578544@m3 epoch 1797351539
(this round).
**Status:** Phase 1 (T1–T4) LANDED — f626ea032, 2026-12-13. The `chained_head` module behind
the opt-in `chained_head` key (grant row rides feature_count_pins.txt, cap 200/300); NEON 4×16
pre-packed projection + scalar fallback; typed bounds (MAX_STAGES 8 / MAX_ALPHABET 4096 /
MAX_TABLE_BYTES 16 MiB → the typed Staged fallback); T2b clone-free staged comparator in both
modes; T3 Gumbel-max (SplitMix64, strict-> first-index); T4 CE instrument; BLAKE3 freeze/thaw
cache (verified adopt or loud refusal; adopt strictly cheaper than rebuild, gate-asserted).
Hermetic battery 9/9: G1 band ROW-MAX-normalized (pure per-logit rel is ill-posed at
cancellation zeros — measured abs diff 1.4–3.8e-6 at row scale 9–16, reassociation class,
printed per shape) + the chi-square Gumbel GoF bar p > 1e-3/stage vs the EXACT analytic
marginal (stage 0 softmax(l0); stage 1 the mixture Σ_r p0(r)·softmax(l1(r))); G4 zero-alloc
both postures; decode bit-identical run-twice; CE parity; greedy argmax agreement; bound
fallback + validation + cache-mismatch battery. Clippy -D clean both postures; feature-cap
docs gate 37/37; numbering gate green. Phase 2 ran 2026-12-13 and MISS-DEMOTED — the top
Status line carries the verdict (Bench 1002); Issue 1329 Row 1 died with the gate, never
claimed.

Consumes: Research 710 (the distillation; per-idea verdicts + homes), Proposal 067 Part C
(riir-ai-qualified — the byte-patch engine cells; this plan is the katgpt-rs-side primitive the
engine consumes), the chain-rule head as it ships in `pixel-rs/src/model.rs`
(`p(R)·p(G|R)·p(B|R,G)`, three 256-way heads, conditioning via byte-embedding adds).

## The primitive

The fused primitive (the exact algebra — the adds are LINEAR, so the fusion is a stacked GEMM +
row-gather tables, not three fused GEMMs):

```
ChainedHead<K, A>  — K chained stages, A-way alphabet each (the ports: K=3, A=256, h=64)
  precompute (weight-derived, at construction/freeze, BLAKE3-pinned):
    T[c][c'][class] = E_{c'}[class]·W_cᵀ      for every c' < c   (PAIR-indexed — stage c
                                               conditions on EVERY earlier channel)
    → K(K−1)/2 tables, NOT K−1 (verdict round 2: B needs both E_r·W2ᵀ and E_g·W2ᵀ)
  fused forward from h_0 (ONE GEMM + sequential pair-gather adds):
    logits_c = W_c·h_0 + b_c + Σ_{c'<c} T[c][c'][class_{c'}]
```

By linearity (nothing non-linear sits between the adds and the heads in the port's own code —
`gh = xn + E_r[r]` goes straight into `gemm_nt + bias`): `logits_G = W1·xn + b1 + T[1][0][r]` and
`logits_B = W2·xn + b2 + T[2][0][r] + T[2][1][g]`. So the fused form is ONE sample-independent GEMM
of the hidden against the stacked `[W_0; W_1; W_2]` ((K·A)×h), then sequential A-wide row-gather
adds from the pair tables — **no hidden-state clone, no per-stage logit allocation, no
h-dimensional work after the GEMM**. Table cost: K(K−1)/2 · A² · 4 B — 768 KiB at the ports' K=3,
A=256 (three tables; that figure is a K=3 coincidence, not a K−1 count — the K=5/A=128 G1 fixture
needs 10 tables); vs ~196 KB of head weights at h=64. The tables are weight-derived: rebuilt (or
BLAKE3-verified against a cache) whenever the weights freeze/thaw; the build amortizes over
forward calls and counts in G2's cache-fit arm. **Table-memory bound (typed)**: a pinned
`MAX_TABLE_BYTES` cap (16 MiB) — above it the constructor returns the typed
`ChainedHeadMode::Staged` fallback (the clone-free staged path below) or refuses loud; never a
silent 1.9 GB table block (the K≤8/A≤4096 bound arithmetic).

The MAC total is EQUAL (verdict round 2 — the round-1 "3× MAC cut" retracted): the stacked GEMM
computes the same 768×h MACs the three staged GEMVs do, plus the gathers on top. The fused form's
real advantages: the GEMM no longer depends on R's sample, so it runs as ONE wider dispatch that
loads the hidden once with no inter-stage stall; there are no clones; there are no per-stage logit
allocations. The ≥1.25× G2 bar is a PRE-REGISTERED GUESS on those grounds with MISS-DEMOTES.
- **Sample path**: Gumbel-max per stage — `argmax(logits_c + Gumbel_noise)` — the exact categorical
  draw of softmax sampling, seeded and deterministic (SplitMix64 stream, first-index strict tie,
  Issue-940 law). Kept for EXACTNESS + determinism, not speed (two logs per logit vs softmax's one
  exp — it is not a perf lever); an optional cheaper exact arm is inverse-CDF sampling over the raw
  logits with a single uniform draw (ascending cumulative fold, order pinned per Issue-940).
  Softmax exists only inside the CE instrument for upstream parity.
- **Deterministic**: noise from a caller-supplied `SplitMix64`-keyed stream; same seed + same
  logits → same triple, bit-identical cross-run.
- **Generic**: K=1 degenerates to a plain A-way head; A is const-generic-bounded
  (`MAX_ALPHABET = 4096` loud refusal above); h is runtime.

## Phases

### Phase 1 — core primitive (katgpt-core)

- [x] T1 `chained_head` module behind feature `chained_head` (opt-in; KEYLESS in no other feature's
      default chain — count guard: katgpt-core feature cap 198/300, +1 fine). Zero-dep, no std-math
      beyond f32; fixed-size staging for K ≤ 8 (`[f32; 8]` scratch), loud refusal above.
- [x] T2 fused forward: ONE GEMM of the hidden against the stacked weight matrix ((K·A)×h), then
      sequential per-stage A-wide row-gather adds from the PAIR-indexed tables
      (`T[c][c'][class] = E_{c'}[class]·W_cᵀ`, K(K−1)/2 of them) — no hidden-state clone, no
      per-stage logit allocation, no h-dim work after the GEMM. Typed table-memory bound:
      `MAX_TABLE_BYTES` (16 MiB) — above it, typed `Staged` fallback mode or loud refusal (never a
      silent 1.9 GB block at K=8/A=4096). Scratch pre-allocated at construction (G4); NEON 4×16
      tile path for the stacked projection (the port's tile shape) with a scalar fallback lane;
      table build + BLAKE3 cache pin at construction (rebuild on weight freeze/thaw, cache verify
      on thaw).
- [x] T2b clone-free STAGED comparator (G2's honest baseline, verdict round 2): three GEMVs into
      pre-allocated scratch, each conditioned hidden written into ONE reused buffer (no clones, no
      allocations) — the fused form gates against THIS arm; the naive reference's gap (which still
      allocates five Vecs per forward) is reported alongside as CONTEXT ONLY, never as the win.
- [x] T3 `sample_chained` Gumbel path (exact + seeded, NOT a perf claim): SplitMix64-seeded,
      first-index strict tie rule (Issue-940: pinned reduction order + fixed tie rule). Optional
      inverse-CDF arm: single uniform draw over the raw logits, ascending cumulative fold.
      (Inverse-CDF arm DEFERRED with T11 — the module doc carries it.)
- [x] T4 CE instrument (`chained_cross_entropy`) for parity testing: softmax-based, exact upstream
      math (teacher-forced pick semantics: stages condition on OBSERVED classes when provided —
      the port's training behavior — vs sampled classes at decode).

### Phase 2 — GOAT gates (all pre-registered; `--release` at G2; quote bench_preflight PROVENANCE)

- [x] T5 **G1 exactness**: GREEN at `--release` (battery 9/9, 2026-12-13): fused vs staged
      within the ROW-MAX-normalized 1e-5 band at K=3/A=256/h=64, K=2/A=64, K=5/A=128; decode
      bit-identity run-twice (fused-vs-fused only, as pre-registered); Gumbel chi-square GoF
      p > 1e-3/stage vs the exact analytic marginal.
- [x] T6 **G2 latency**: **MISS — DEMOTES** (Bench 1002, 2026-12-13). Decode m=1: ratio b/a
      0.7288 / 0.7241 on two preflight-clean m3 windows vs the ≥ 1.25× bar (fused 21,676 ns/iter,
      staged 15,693 — staged wins ~27%); the assert failed loud per the pre-registration. The
      scoring arm never ran (decode asserts first). Mechanism: NEON 4×16 tiles unamortized at
      m=1 + the gather adds; three plain GEMVs win. Feature stays opt-in.
- [x] T7 **G3 no-regression**: GREEN — the CE instrument vs the reference CE within the fp32
      band (battery) + feature-off compile clean (`cargo check -p katgpt-core
      --no-default-features`, 2026-12-13).
- [x] T8 **G4 alloc-free**: GREEN at `--release` (zero-alloc hot paths, both postures, in the
      9/9 battery).

### Phase 3 — consumption rows (re-scoped by the split verdict, 2026-12-15: scoring postures only)

- [-] T9 port-adoption row (re-opened, SCORING-SCOPED — Bench 1006): **EXECUTED 2026-12-15 under the 1329 re-homing — the code landed in `riir-infer-bytepatch` `chained_head` (riir-infer `2aea8818`; the C4 runtime crate, the lawful post-freeze home; port-side hand-rolled shape retired)**. Correctness legs GREEN: forced-picks band ≤ 1e-5 row-max-normalized at 4 scoring shapes (measured 2.4–5.4e-7), 0 pick flips after the picker fix (near-tie-disclosure discipline), omni greedy posture green, Token untouched, determinism ×2 + THREADS neutrality, digest round-trip; whole-crate battery + frozen-port parity goldens bit-exact; zero-dep fence intact; clippy -D clean (riir-infer bench 1342). **G2 VERDICT: MISSED at the pinned m=32 shape on BOTH boxes (m3 0.891 load-disclosed / amo 0.927 quiet PROVENANCE-quoted vs ≥ 1.15) → promotion DEMOTED per this plan's law; the module stays opt-in-additive, decode stays DEAD; the m=64–128 mid-band (6/6 cells ≥ 1.15 two-box, mechanism = the wide dispatch amortizing past the small-m materialization tax) recorded as the named re-scope candidate — claimable only via a NEW pre-registration.** Record: riir-ai issue 1329 row 1 + riir-infer bench 1342.
- [-] T10 ANE/Metal lever note: the fused head is the first "fewer, bigger calls" step toward the
      resident posture (Proposal 067 C7, riir-ai-qualified). NOT a task — a pointer; the whole-block
      ANE program is the 10M-stack re-arm and stays unmeasured until that posture exists.
- [-] T11 engine consumption (DEFERRED): when Proposal 067 C4 opens the riir-infer runtime
      issue, the engine consumes this primitive (or the port's hand-rolled twin) — never a fork;
      katgpt-core stays the substrate home.
- [-] T12 depthwise-before-head arm (OPTIONAL, from Research 710 idea-3 absorption — verdict
      round 1 note: a position-mixing depthwise pass breaks the per-position linearity the table
      form relies on, so this arm exists ONLY on the staged path, OR the stacked GEMM consumes the
      ALREADY-MIXED hidden as its input — never inside the table form). Gate: G1 band unchanged;
      quality judged ONLY on the ports' held-out bpb in the T9 row — no standalone quality claim
      at katgpt-core (synthetic fixtures prove math, not LM quality).

## What this plan is NOT

- Not a depthwise-conv primitive — that ships (`katgpt-attn::gdn2::short_conv`); the stem ablation
  lives in riir-ai issue 1329 row 3 on the ports.
- Not a spec-decode lane — the intra-pixel ladder closed by inspection (Research 710 §6a).
- Not a GPU ingest lane — the resident-posture levers live in issue 1329, gated on 067 C7.

## Demotion path

G2 miss → feature stays opt-in + the verdict line in this plan flips to CLOSED NEGATIVE with the
measured numbers + the fixture name; T9–T12 die with it. No silent keep.

## 2026-12-18 scoring follow-up

- [x] riir-infer Issue 1340 (claim `aa140edd`, runtime `005aaf62`) adds
  opt-in ordered blue fusion and a separate token classifier readout.
  The m3 debug suite passed 83 tests, including bitwise comparison with the
  incumbent on seeded fixtures. Borrowed 3, 4 and 16-byte views retain
  record tails without converting stored data.
- [x] Evaluate the exclusive amo run `01a28751-16c3-7a43-855e-b33d9724e0e5`
  for paired release ratios and parity. The token test uses synthetic
  48-position inputs. Require consumer replay before serving changes.
  Decode remains unchanged.

The amo run passed 4/4. Token forward won 24/24 synthetic pairs
(median candidate/base 0.89918). Keep the incumbent RGB path
(13/24 wins with one thread, 10/24 with three). On the frozen 300-row
riir-ai classifier split all 76,800 logits matched bitwise on m3.
The opt-in vibe consumer now selects the token readout in riir-ai
`f7cd7578c`. The earlier decode verdict stands.

- [x] Confirm consumer release gates on isolated amo job `01a28755-7e7e-7413-8ed0-fee776b57d50`.
  Shared compilation overlapped `01a28754-5a39-7ac2-bc0f-8488d044c448`. Exclude its timings.

riir-infer Issue 1340 closed in `e238cb25`. The isolated release replay
passed 5/5 with riir-infer `005aaf62` and riir-ai `f7cd7578c`.
Zed activity ended by 04:18:51 UTC. Preflight passed before the 0.31 s
test run ending at 04:20:31 UTC. The first job stopped at preflight.

    PROVENANCE: power=AC Power load=4.34 swap=3536.81M canary=skipped powermode=0(auto) ane=ok

Median pick latency was 186.708 µs (1 ms budget), with 100 allocations
per pick (ceiling 103). This run measured the candidate alone. The paired
ratio above applies only to the synthetic forward. Frozen rows yielded
294 correct picks, six abstentions and 195 grammar resolutions with zero
wrong resolutions. All 300 original lines still missed grammar. Fresh rows
yielded 292 correct picks and eight abstentions. Abstention preserved byte
identity. Keep raw storage and use borrowed views.

## Direct NEON register comparison (2026-12-18)

- [x] riir-infer Issue 1342 closed in `9a3a9475`. Probe `a5f8b389` and
  sweep `5691b049` isolate the NT tile, including the 32-row pin. The
  ordered table-add test above addressed a separate question.
- [x] Keep 4×16. Both 2×2 layouts, four-position lanes and 4×4 matched
  854,232 output floats bitwise per arm across 17 cases. All four had
  higher median paired latency in every timed case on M3 Max. At 192
  rows and one thread, wide 2×2 took 1.371× and 1.367× the incumbent
  time in two runs. Both wide kernels already issue 16 four-lane FMAs
  per reduction step. The 2×2 layout adds operand shuffles. This is
  a teacher-forced scoring result only. See riir-infer Bench 1346
  (`.benchmarks/1346_bytepatch_neon_tiles.md` and adjacent raw CSV).

## Reuse the NT pack across RGB scores (2026-12-18)

- [x] riir-infer Issue 1343 landed in `d2bb9a6f`, closed in `f22ee1cc`.
  Bench 1347 keeps the 4×16 tile and packs its weights once per frozen
  model. Prepared scoring won 48/48 pairs in each repeated-use case
  on M3 Max. Paired time fell 16–19% at 32 rows and 5–8% at 192 rows.
  Cold build plus one call was a tie. The additional weight copy costs
  192 KiB at width 64. Keep this AArch64 path opt-in under
  `projection_probe`. No token classifier or decode change.
