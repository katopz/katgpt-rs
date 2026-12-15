# Bench 1002 — Plan 644 Phase 2: the chained-head G2 demotion (MISS-DEMOTES, confirmed ×2)

**Status:** VERDICT — G2 MISS, the primitive DEMOTES per plan 644's pre-registered demotion path.
Two clean-window runs, both `bench_preflight` PASSED on m3, reproducible: the fused chained
conditional head is ~27% SLOWER than the clone-free staged comparator (T2b) at the decode
posture against the ≥1.25× bar. The feature stays opt-in; T9–T12 die with the plan (plan text:
"T9–T12 die with it. No silent keep."). riir-ai Issue 1329 rows 1/2 (the port-adoption twins)
die with the gate — they were explicitly gated on this G2 result.

## The cell of record

`chained_head_gates::g2_fused_vs_staged_timing_bars` (`#[ignore]`d timing cell — the Phase-1
authored, verdict-reviewed vehicle): `ab_timing::ab_median_ratio` interleaved (a, b) chunk
pairs, 15 rounds × 200 iters/arm (decode m=1), a = the FUSED path, b = the clone-free STAGED
comparator; the bars are loud asserts (a MISS fails the test — that failure IS the demote
evidence). Invocation:

```bash
cargo test -p katgpt-core --release --features chained_head \
  --test chained_head_gates g2_ -- --ignored --nocapture
```

wrapped by `../riir-reflex/scripts/bench_preflight.sh` (the launch gate certified the box ONCE
per run; the cell is 0.12 s).

## Measured (decode posture m=1, K=3/A=256/h=64, the ports' shape)

| run | box state (PROVENANCE) | fused (a) ns/iter | staged (b) ns/iter | ratio b/a median | rounds | verdict |
|---|---|---|---|---|---|---|
| 1 | power=AC load=5.17 swap=3973.75M canary=skipped powermode=2(high) ane=ok | 21,676.4 | 15,693.3 | **0.7288** (0.6859..0.7625, 15/15 survived) | 15×200 | MISS (−27.1%) |
| 2 | power=AC load=3.41 swap=3973.75M canary=skipped powermode=2(high) ane=ok | — | — | **0.7241** (0.6995..0.7562, 15/15 survived) | 15×200 | MISS (−27.6%) |

Bar: ratio ≥ 1.25 (the pre-registered MISS-DEMOTES guess). Measured: 0.72–0.73 — the staged
comparator wins by ~27% instead of losing by ≥25%. A ~52-point shortfall in the wrong
direction, twice, on preflight-clean windows. The scoring arm (m=32, bar ≥ 1.15×) never ran —
the test asserts decode first and the decode MISS ends the cell; per the plan the decode bar is
the primary and the demotion stands on it alone.

The other gates ran GREEN at `--release` the same session (`chained_head_gates`, 9 passed /
0 failed / 1 ignored = the timing cell itself): G1 band (ROW-MAX-normalized ≤ 1e-5 at
K=3/A=256/h=64, K=2/A=64, K=5/A=128), Gumbel chi-square GoF vs the exact analytic marginal
(p > 1e-3/stage), decode bit-identity run-twice, CE parity, greedy argmax agreement, G4
zero-alloc both postures, bound fallback + validation + cache-mismatch battery. The primitive
is CORRECT and allocation-clean — it is simply not FASTER at the posture that mattered.

## Mechanism (why the guess missed — CORRECTED 2026-12-13, same session)

⚠ The original line here ("the tile machinery never amortizes at m=1") was WRONG — found by
re-reading the kernel after the owner challenged the ditch: `nt_packed_neon` computes
`groups = m / 4`, and at the barred decode posture m=1 that is **0** — the explicit NEON 4×16
tile path NEVER EXECUTES. The single row falls through to the scalar row-remainder loop
(chained_head.rs ~L1110, per-block `*cv += av * wv` over the packed layout; compiler
auto-vectorization of that loop unverified). The staged comparator's `dot_row` IS explicit
NEON (4-lane `vfmaq` chains). So the G2 MISS measured **fused-without-NEON vs
staged-with-NEON** — the fused arm never ran the hardware the primitive is named for, and the
≥1.25× guess was never actually tested at its own posture.

The honest fix shape (the plan's own recorded re-open bar): an m=1 NEON GEMV arm — `dot_row`
over the raw stacked weights (the kernel already exists in the module) dispatched on m, tiles
for m ≥ 4. Analysis says that closes the gap to ~parity (1.0–1.1×) but likely still misses
1.25× — the fused form has no algorithmic advantage at m=1 decode (equal MACs, both NEON dot
loops; the staged path's cond-copy/axpy overhead is smaller than the fused path's gather+bias
adds). The genuinely unmeasured posture is m=32 scoring, where the tiles DO engage (groups=8).
Adjudication of re-open-now vs demotion-stands: delegated verdict session `34a36959` round 1
AGREE — the re-open RAN (see [Bench 1006](1006_plan644_reopen_round_split_verdict.md)): the
asm check REFUTED the without-NEON reading here too (the old remainder loop was ALREADY
auto-vectorized register-resident broadcast-FMA — LLVM contracted the 16-wide axpy), the
explicit GEMV arm landed anyway as the pinned-contract form (−39% decode cost, bit-identity
gate added), and the final split verdict is: decode demote FINAL (1.12 post-fix vs the 1.25
bar — both arms vectorized, no algorithmic edge at m=1), scoring m=32 GOAT-PASS at
3.85×/4.02× vs the ≥ 1.15 bar (first-ever measurement of that arm) → scoring-only rescue
lane opened.

## Consequences (executed same session)

- Plan 644 flips **CLOSED NEGATIVE** with these numbers (the plan's own demotion path); the
  `chained_head` feature stays opt-in, no default promotion, no consumer wiring.
- T9–T12 die: no port-adoption row (riir-ai Issue 1329 row 1), no ANE lever note, no engine
  consumption, no depthwise arm. The amo lane that held row 1 pending this verdict stood down
  on the mail (no claim was ever filed — the gate held).
- riir-ai Issue 1329 rows 1/2 noted dead with a ref to this record.
- The gates file and the `chained_head` module stay landed (correctness instruments + the
  demote evidence vehicle); the ignored timing cell keeps its assert — a future re-open starts
  from a CLASS change in the fused kernel (e.g. an m=1 scalar dispatch arm or a different
  decode posture), never a bar retune.

## Honest caveats

- Swap 3.97 GB used on both runs (preflight WARN, not a refusal); the interleaved ratio is
  load-symmetric and the two runs agree within 0.7 pp.
- The canary arm was SKIPPED (the sgemm_shape_timing example not built) — disclosed in both
  PROVENANCE lines; the load gate carried the verdict.
- The demotion's stated mechanism was corrected same-session (the m=1 arm never engaged the
  explicit NEON path — see the corrected Mechanism section); the measured numbers and the
  verdict (bar missed ×2) stand unchanged. Re-open-now vs demotion-stands adjudication:
  delegated verdict requested 2026-12-13.
