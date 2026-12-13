# Bench 1003 — Plan 644 G2: CROSS-BOX CONFIRMATION of the demote (bmo Exclusive)

**Verdict: the G2 decode MISS CONFIRMED INDEPENDENT-BOX.** Bench 1002
(`1002_plan644_chained_head_g2_demote.md`, zed-06578544@m3) closed plan 644 NEGATIVE on two
preflight-clean m3 windows (ratio 0.7288 / 0.7241). THIS cell re-ran the same pre-registered
cell on a DIFFERENT box (bmo Exclusive, worktree-pinned at the T6 harness commit) and measured
the same miss, decisively: **speedup median 0.6776** (fused 21,787.6 ns/iter vs staged T2b
14,702.2 — the honest baseline wins by ~32% here; rounds 0.5973..0.8089, 15/15 survived —
never near the 1.25 bar at any round). Three windows across two boxes, same direction, no box
artifact explains the miss: the demote is robust, not a rig fluke.

The fused chained conditional head (`katgpt-core/chained_head`, feature `chained_head`) demotes
per the plan's pre-registered path: the feature stays opt-in (never promoted), T9–T12 died with
the plan, and riir-ai issue 1329 Row 1 (port adoption) died per its own gate ("Row 1 gates on
plan 644's G2 result") — the gate resolved NEGATIVE in 1002; this record confirms it cross-box.

## The run

- **Where:** bmo (Exclusive lane, quiet box), rig job `01a27065-df0a-7215-b57d-435b516139c2`,
  worktree `katgpt-rs@b3a6488a1f33cf17a80dd694f6897406d0490d42` (the T6 harness landing; the
  fleet's later commits cannot reach a pinned worktree).
- **PROVENANCE** (the run's own preflight leg, same shell):
  `power=AC Power load=2.35 swap=18883.88M canary=skipped powermode=0(auto) ane=ok`
  — swap pressure disclosed (18.9 GB used; the preflight's own warning "paging can masquerade as
  a slow kernel" is noted, but both arms page symmetrically under the interleaved design and the
  miss is 2× the bar in the wrong direction); canary skipped (reflex-lane canary binary absent on
  bmo — the load/power/ANE/settle gates all passed); one `mds_stores` housekeeping blip
  TOLERATED-under-60s per the sprint!326 T6 class, recorded by the rig, never poison.
- **Invocation:** `sh -c 'bench_preflight.sh && CARGO_TARGET_DIR=/tmp/plan644g2 cargo test -p
  katgpt-core --release --features chained_head --test chained_head_gates -- --include-ignored
  --nocapture'` — the full battery + the timing cell in one PROVENANCE-bracketed run.
  (The first queue attempt `01a26f5a-bbfc` executed only the preflight segment — the runner
  truncates a bare `&&` compound; the `sh -c` wrapper is the fix. That dead job is NOT a record.)
- **Log:** `/Users/katopz/.agent-mail/jobs/logs/01a27065-df0a-7215-b57d-435b516139c2.log` (bmo).

## The numbers (release, K=3/A=256/h=64 — the ports' shape; fixture
`chained_head_gates::g2_fused_vs_staged_timing_bars`)

| posture | arm | ns/iter | verdict |
|---|---|---|---|
| decode m=1 | fused (a) | 21,787.6 | **MISS** |
| decode m=1 | staged T2b (b) | 14,702.2 | the honest baseline WINS |
| decode m=1 | speedup b/a (median of 15 interleaved pairs) | **0.6776** (rounds 0.5973..0.8089, 15/15 survived) | bar ≥ 1.25 — failed at every round |

The staging verdicts in the same run, all GREEN (they close T5/T7/T8 honestly):
- G1 band rows printed per shape: K=3/A=256/h=64 max_abs_diff 3.8e-6 @ row scale 16.1
  (normalized 2.4e-7); K=2/A=64/h=32 1.9e-6 @ 9.5 (2.0e-7); K=5/A=128/h=16 1.4e-6 @ 9.0
  (1.6e-7) — all inside the row-max band.
- G1's chi-square Gumbel GoF (p > 1e-3/stage vs the exact analytic marginal): PASS.
- G4 zero-alloc both postures + the adopt<rebuild cache gate: PASS.
- decode bit-identical run-twice, CE fused-vs-staged parity, greedy argmax agreement,
  cache roundtrip + mismatch refusals: PASS (`9 passed; 1 failed` — the one failure is the
  timing bar itself).

**Scoring arm (m=32, bar ≥ 1.15): NOT EXECUTED** — the decode assert fires first inside the one
test fn, and the plan's demotion path attaches to the decode miss ("Bar ≥ 1.25× at the decode
posture … it demotes on a miss"). The instrument is fixed (same commit) so the scoring arm
reports on any future run; re-running it now could not change the verdict, and a re-run chasing
a different answer after a pre-registered miss is the anti-pattern the ungoat law exists for.

## The mechanistic read (honest, one paragraph)

At m=1 the fused projection takes the tile kernel's SCALAR remainder (groups = m/4 = 0 — the
NEON 4×16 path never engages), walking packed rows per output block, while the staged
comparator's `dot_row` is a tight NEON 4-lane vfma dot per output with a 64-float L1-resident
vector. The "one wider dispatch" advantage is real only where tiles engage (m ≥ 4); at the decode
posture the fused form pays the packed-layout indirection without the tile win. The MAC total is
equal (verdict round 2 said so) — the measurement confirms the structural guess was wrong about
which kernel shape wins it.

**Named re-open lever (a CLASS change, per the ungoat law — never a retune):** a GEMV-shaped
stacked kernel for the m=1 fused projection (dot-based, hidden loaded once, all K·A outputs in
NEON dots) would combine the fused structure with the kernel shape that just won. That is a new
pre-registration in a reopened plan, not a tweak of this one.

## Consequences (the closure executed in e13fe2234/Bench 1002; this commit carries the
## instrument fix only)

- `chained_head` stays opt-in in katgpt-core — the module is exactness-proven and alloc-free;
  it is a correct primitive that measured slower than its honest baseline at decode. Grant row
  stays (feature count 200/300). No promotion, no default, no consumer rewiring.
- Plan 644 CLOSED NEGATIVE (1002's status row + lease fold stand; this record adds the
  cross-box confirmation line).
- riir-ai issue 1329 rows 1/2: the gate resolved NEGATIVE — the rows never open, no port
  hand-roll, C2 freeze banners unblock (the last port-touching row died).
- The timing cell's decode assert converts to the recorded-negative report (this commit — the
  instrument stays runnable for re-opens; incidental `--include-ignored` runs stop redding on
  a closed plan).
