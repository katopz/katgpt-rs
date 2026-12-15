# Bench 1006 — Plan 644 re-open round: the asm truth + the split verdict (decode demote FINAL, scoring GOAT-PASS → rescue lane)

**Status:** SPLIT VERDICT, both halves measured ×2 on preflight-clean m3 windows. (a) The
**decode (m=1) claim demotes FINAL**: the re-written GEMV arm moves fused from −27% to
**+11–12%** but stays under the pre-registered ≥ 1.25 bar — and the asm check proves the
original miss was NEVER a missing-NEON story (the old "scalar" loop was already
auto-vectorized register-resident), so the decode mechanism of record is "both arms
vectorized; the fused form has no algorithmic edge at m=1". (b) The **scoring (m=32) posture
is a GOAT-PASS by 3.3×** — the first measurement of that arm ever (the decode assert fired
first in every prior run): ratio 3.8493 / 4.0151 vs the ≥ 1.15 bar → per the verdict's outcome
semantics (session `34a36959-df26-4798-bcee-561793634c3b` r1), the scoring-only rescue lane
OPENS.

## The asm check (verdict-mandated before the final mechanism wording)

Disassembly of `gemm_nt_packed` (which had inlined `nt_packed_neon`) at release, pre-fix tree
`c92ce4beb` (`cargo rustc --release --emit asm`, aarch64):

- The m%4 "scalar" remainder loop compiled to **exactly the register-resident broadcast-FMA
  GEMV** the verdict's fix prescribed: accumulators zeroed in v-regs (`movi.2d #0`), per kk a
  pair-load of the 16 packed weights (`ldp q2, q3`) + scalar loads of `a[kk]`/`a[kk+1]` +
  `ld1r.4s` broadcasts + **8× `fmla.4s` per kk step** (24 `fmla.4s` sites in the region, zero
  `fmla.2s`), and ONE store per 16-block (`stp q1, q0`) AFTER the kk loop — no store inside
  the loop.
- This **refutes both prior narratives**: my `c92ce4beb` wording ("the m=1 arm never engaged
  the explicit NEON path … fused-without-NEON") and the verdict round's aliasing suspicion
  ("the accumulator goes back to memory every kk" — the inner zip's orow stores were hoisted;
  LLVM contracted the 16-wide axpy into broadcast-FMA chains). The explicit-intrinsic GEMV arm
  is nonetheless LANDED and kept: it is the same machine shape made explicit, it carries the
  per-lane ascending-kk FMA chain as a pinned contract (bit-identity gate below), and it moved
  the measured decode cost −39% (21,676 → 13,297 ns/iter; the auto-vec emit had block-boundary
  overheads the explicit form avoids — 4× `ldp s4,s5` scalar loads per kk and partial-block
  spills at block edges).
- **The honest final mechanism for the ORIGINAL miss (Benches 1002 + 1003):** both arms were
  vectorized all along; at m=1 the MACs are equal and the fused path pays MORE elementwise
  work (zero-fill + bias add + pair-table gathers ≈ 2,300 extra float ops) than the staged
  path's conditioning (copy + 2 axpys ≈ 192) — there is no algorithmic edge at m=1 decode, so
  the fused form measured 21.7 vs 15.7 µs pre-fix. The fix recovered the elementwise overhead
  but the remaining 1.12 vs 1.25 gap is structural, not a kernel defect.

## The landed class change (verdict Option B)

`nt_packed_neon`'s m%4 rows now run a **packed register-resident GEMV arm**: per 16-block, 4
`float32x4_t` accumulators held across the whole kk loop; per kk, `vdupq_n_f32(arow[kk])`
broadcast + `vfmaq` against the contiguous packed stream at `(j·h+kk)·16`; ONE `vst1q` group
per block; 8-wide tails likewise (partial-tail stores via a temp). Same per-lane ascending-kk
FMA chain as the tile path — **`g1_remainder_arm_matches_tile_rows_bit_identically` (NEW gate)
passes on both shapes**: the ports' K=3/A=256/h=64 (nb=48, no tails) and a K=2/A=12/h=4
fixture with nb=0 + a partial tail (nw=4), each row alone (m=1, arm) byte-equal to the same
row in a tile batch (m=4) and in a mixed batch (m=5, rows 0-3 tile + row 4 arm). Full battery
at `--release`: **10 passed / 0 failed** (the 9 prior + this new gate), including G1 band,
Gumbel chi-square GoF, decode run-twice bit-identity, CE parity, G4 zero-alloc.

## The G2 re-run (both postures, `--release`, PROVENANCE per run)

| run | box state | decode m=1 ratio | scoring m=32 ratio |
|---|---|---|---|
| 1 | power=AC load=2.86 swap=548.19M canary=skipped powermode=2(high) ane=ok | **1.1168** (1.0907..1.1541, 15/15) — fused 13,296.7 ns vs staged 14,848.9 ns | **3.8493** (3.7440..4.0452, 15/15) — fused 34,556 ns vs staged 133,376 ns |
| 2 | power=AC load=3.40 swap=548.19M canary=skipped powermode=2(high) ane=ok | **1.1142** (1.1023..1.1318, 15/15) | **4.0151** (3.8892..4.0891, 15/15) |

- **Decode**: fused now WINS ~11–12% (the fix flipped the sign from −27%) but the ≥ 1.25 bar
  MISSES reproducibly → **the decode claim demotes FINAL** (the miss-ladder: 0.7288/0.7241 m3
  pre-fix, 0.6776 bmo pre-fix, 1.12 m3 post-fix — across two boxes and both kernel forms, the
  bar was never reached; the post-fix numbers are the sound ones). Context: the naive
  allocating reference measured 13,473 ns/iter — all three decode forms sit within ~11% of
  each other; there is nothing left at m=1.
- **Scoring**: the arm was NEVER measured before this round (the decode assert fired first in
  every prior run — the restructured cell guarantees it now runs unconditionally). **3.85× /
  4.02× vs the ≥ 1.15 bar** — the structural advantage the verdict suspected (tiles engage at
  m=32, groups=8; one stacked GEMM replaces K conditioned GEMVs) is real and large.
- Cache-fit: table build ~3.35 ms; at N=10⁴ decode forwards the build share is 2.5%.

## Consequences (executed same session)

- Plan 644: **decode posture CLOSED NEGATIVE final** (sound mechanism at last); **scoring
  posture GOAT-PASS → the scoring-only rescue lane OPENS** — T9 (port adoption) re-scoped to
  scoring/eval postures only, the decode gate line dies, riir-ai Issue 1329 row 1 resurrects
  scoped to the ports' scoring path (their decode path stays staged). The `chained_head`
  feature stays opt-in; no decode promotion; the scoring promotion claim belongs to the
  rescue lane's own cells at the consumers' real shapes.
- The asm finding supersedes the mechanism lines in Bench 1002 (pointer added there).

## Discipline ledger (the owner's challenge, answered)

- `cargo refine`: dry run on the touched files post-arm — **0 oracle-anchored clippy
  findings**; the rulewright declined the two `needless_range_loop` mechanicals (the index is
  shared with the packed-pointer arithmetic — documented divergence class) → manual
  `enumerate` fix; the rulewright's own `vec-with-capacity` probe at the build fn was
  compile-gate-reverted by its own verify lane (the auto-revert working as designed).
- optimize-rust checklist walked on the touched kernel: #7 (SIMD chunked loops — the arm IS
  the chunked broadcast-FMA pattern), #8 (precompute — the pair tables remain construction-time),
  #2 (allocations — none in the hot path; G4 green), "measure before micro-idioms" — honored
  by this round's shape (asm first, then the arm, then the bars).
- Gates before the G2 claim: clippy `-D` clean at `--features chained_head --all-targets`;
  rustfmt on both touched files; the battery green at `--release` (above).

## Honest caveats

- One box for the re-open cells (m3); the bmo 0.68 was pre-fix and is not comparable to the
  post-fix arm — a bmo post-fix cell is optional confirmation, not owed (the m3 runs are
  preflight-clean, reproducible ×2, and the scoring margin is 3.3× the bar).
- The scoring sweep is the booked m=32 posture only; other batch sizes (m=8/128) are the
  rescue lane's to measure at the consumers' real shapes.
- Swap 548 MB (preflight warn, not a refusal); the canary arm stayed SKIPPED (disclosed in
  both PROVENANCE lines).
