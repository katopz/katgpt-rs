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

## Mechanism (why the guess missed)

The fused form is ONE sample-independent stacked GEMM ((K·A)×h = 768×64 through the NEON 4×16
packed-tile kernel) + per-stage pair-table gather adds; the staged comparator is three plain
256×64 GEMVs (`dot_row` over h=64) with ONE reused conditioned-hidden buffer. MAC total is
equal (verdict round 2's own correction). At m=1 the tile machinery never amortizes: the 4×16
NEON tile pipeline is built for ≥4-row samples, so a single-row forward pays the packing/ag
scratch and tile-loop overhead without the width win, and the gather adds
(`add_table_row` × 2–3 tables × A=256) sit on top. Three narrow GEMVs with a reused buffer win
the regime. The "one wider dispatch, no inter-stage stall, no per-stage allocations" premises
were all true — none of them is worth ≥25% at m=1 on this silicon.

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
- One box (m3, M-series laptop), one posture (m=1 decode). The m=32 scoring posture is
  UNMEASURED — the demotion does not claim fused loses everywhere; it claims the primitive
  failed ITS pre-registered bar, which is the only claim the plan licensed.
