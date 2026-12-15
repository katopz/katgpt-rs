# Plan 644 — Fused chained conditional head primitive (the byte-patch output head, fused)

**Status:** CLOSED NEGATIVE — Phase 2 G2 MISS-DEMOTES (Bench 1002, 2026-12-13). The pre-registered
decode bar (fused ≥ 1.25× vs the clone-free staged comparator T2b; m=1, K=3/A=256/h=64) measured
ratio b/a = **0.7288 / 0.7241** on two preflight-clean m3 windows — fused 21,676 ns/iter vs
staged 15,693: the STAGED comparator wins by ~27% — and the assert failed loud exactly as
pre-registered (`chained_head_gates::g2_fused_vs_staged_timing_bars`, PROVENANCE quoted per run
in the bench record). Mechanism (CORRECTED 2026-12-13 — the original "tiles unamortized" read
was wrong): at m=1 `nt_packed_neon`'s `groups = m / 4` is 0 — the explicit NEON tile path never
executes and the row runs the scalar remainder loop, while the staged comparator's `dot_row` is
explicit NEON — the MISS measured fused-without-NEON vs staged-with-NEON, so the ≥1.25× guess
was never tested at its own posture; the m=1 NEON GEMV arm (the recorded re-open bar) is the
obvious completion, with an honest estimate of ~parity (1.0–1.1×) and the m=32 scoring posture
genuinely unmeasured (tiles DO engage there). MAC-equal either way (verdict round 2's own
correction). The other gates ran GREEN at
--release (9 passed / 0 failed: G1 band ≤ 1e-5 on all three shapes, Gumbel chi-square vs the
exact analytic marginal, decode bit-identity run-twice, CE parity, greedy argmax agreement,
G4 zero-alloc both postures, bound/validation/cache battery) — the primitive is correct and
allocation-clean, simply not faster at the posture that mattered. Per the plan's demotion path:
the `chained_head` feature STAYS opt-in, no promotion, no consumer wiring, and T9–T12 die with
the plan — riir-ai Issue 1329 rows 1/2 (the port-adoption twins) died with the gate, unclaimed
(the amo lane held row 1 pending this verdict and stood down on the mail). Phase 1 (T1–T4,
f626ea032) stays landed: the module + gates are correctness instruments and the demote-evidence
vehicle. Re-open bar: a CLASS change in the fused kernel (an m=1 scalar dispatch arm, or a
different decode posture), never a bar retune.
**Lease closed:** zed-06578544@m3 (Research 710 continuation), 1797178459, expires 2026-12-15T23:34Z — closed 2026-12-13 with the demote; prior holder Pixel-rs@m3 (epoch 1797149435) renewed into this line same day, owner-directed takeover, holder absent from live threads.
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

### Phase 3 — consumption rows (DIED with the T6 demote, 2026-12-13 — never opened)

- [ ] T9 port-adoption row (pre-freeze contribution): a recorded hand-rolled variant of the same
      fusion (stacked GEMM + conditioning tables) in `pixel-rs`/`pixel-omni-rs` (they cannot dep
      katgpt-core — zero-dep ports; the technique ports, not the code). Gate (verdict round 1 —
      the Byte/BPE gate was VACUOUS, they are `Kind::Token` and never touch the chained head):
      **RGB-mode** held-out logits within the 1e-5 band vs the staged reference + greedy argmax
      agreement rate pinned on the eval set with near-tie flips counted and disclosed; a separate
      G3 line asserts Token kinds untouched. Head-phase ≥ 1.25× re-measured at the port's real
      shapes. Record: riir-ai issue 1329 row 1.
- [ ] T10 ANE/Metal lever note: the fused head is the first "fewer, bigger calls" step toward the
      resident posture (Proposal 067 C7, riir-ai-qualified). NOT a task — a pointer; the whole-block
      ANE program is the 10M-stack re-arm and stays unmeasured until that posture exists.
- [ ] T11 engine consumption (DEFERRED — `- [-]`): when Proposal 067 C4 opens the riir-infer runtime
      issue, the engine consumes this primitive (or the port's hand-rolled twin) — never a fork;
      katgpt-core stays the substrate home.
- [ ] T12 depthwise-before-head arm (OPTIONAL, from Research 710 idea-3 absorption — verdict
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
