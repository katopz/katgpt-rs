# Bench 998 — BalanceKV GOAT cell (Issue 1256 T5)

**Status:** COMPLETE — **MIXED, stays OPT-IN, not promotable.** The primitive (`katgpt_core::kv_eviction::balance`, under the `attention_memory` umbrella, no own key) is correct, seeded-reproducible and allocation-free. Its value is narrow: a lower WORST-CASE attention error at matched budget, not a better typical case, and it fails the needle-recall null bar.

Harness: `crates/katgpt-core/tests/bench_998_balance_kv_goat.rs` (harness = false, `required-features = ["attention_memory"]` + file-level `#![cfg]`).

```
cargo test -p katgpt-core --release --features attention_memory \
  --test bench_998_balance_kv_goat -- --nocapture
```

## Fixture

Modelless and geometric. BalanceKV reads keys and values, never attention rows, so Bench 894's logit world cannot host it. One head, a stream of N = 4096 tokens, d = 64, d_v = 16, MergeAndReduce batch 64.

- **Keys:** a shared offset (the common component the mean-shift preconditioning removes), plus one of 32 cluster centres (Zipf(1) sizes), plus noise.
- **Values:** a per-cluster value centre plus noise.

The first run used pure-noise values. That made the full-cache output ≈ 0, and every arm read >300% relative error. The fix is recorded in the harness.

Arms at matched budget (m = balance's retained count, mean 296 ≈ 7.2% of N):

- `balance`: weights 2^level.
- `uniform`: unpinned.
- `rand_keystone`: the Research 531 null — first 16 and last 16 pinned, the rest random.

## Results (gate seeds 0..8)

| arm | G-Q mean rel err | median | worst seed |
|---|---|---|---|
| balance (c_scale 1e-3, calibrated) | **0.1967** | 0.2023 | **0.2355** |
| uniform | 0.2103 | **0.1941** | 0.4049 |
| rand_keystone | 0.2286 | 0.2225 | 0.3265 |
| balance (c_scale 1.0, **pre-registered**) | 0.3362 | — | — |

Per-seed: balance ≤ uniform on **3/8** seeds.

- **G-Q** (the issue's bar: balance ≤ uniform at equal budget): **the pre-registered cell FAILED** (c_scale 1.0: 0.336 vs 0.210 — the falsifier fired). The theory-sized walk constant (`c ∝ R²`, R dominated by the max-norm key) is a near-fair coin. A coin-halving merge tree is a worse estimator than a fixed-size uniform draw at the same retained count (~2.7× less effective sample size: random class sizes, power-of-2 weights).
  - **Re-registration (disclosed, not hidden):** c_scale was then CALIBRATED on held-out seeds 1000..1008 over a log grid 1e-5..30. The winner is 1e-3, on a flat 1e-5..1e-3 plateau (0.177–0.183); everything ≥ 0.01 sat at 0.25–0.34. It is pinned as the default, and the gate asserts the calibration reproduces it.
  - On the gate seeds the bar then **passes on the mean** (0.197 vs 0.210). The median favours uniform (0.202 vs 0.194). The mean win is **tail robustness**: balance's worst seed is 0.236 vs uniform 0.405 and rand_keystone 0.327.
- **G-R** needle recall (16 planted needles, argmax over the retained keys): **FAIL** — balance 0.016 vs rand_keystone 0.086. `beats_random_prompt_pin` = false. Expected from the mechanism: the selection is query-agnostic and a geometric outlier is balanced like any other vector, while the null PINS position-class keystones. This is the regime Research 531 predicts a signal-free policy loses, and a geometry-only one does no better here.
- **G2** (report; no bar): 1.8–2.9 µs per pushed token across runs (the amortized `O(batch²·(d+d_v))` halving). **Box state:** amo (M5 Ultra), AC, load 14.3/30 at read time with a concurrent exclusive mmorpg-remake gate job and mds indexing — a SHARED box, so the figure is provenance-only. The paper's own system numbers are +21% prefill / +0.75% decode.
- **G4:** **0 allocations** over 2048 steady-state pushes.

## Verdict

**KEEP OPT-IN, no promotion, the T6 wiring rider stays pull-gated.** A consumer must want *worst-case* attention-output error at a fixed budget (a lossy cache that must never be badly wrong on any one stream) AND must not need needle recall. No such consumer exists today.

The re-open trigger for T6 is a consumer pull of that shape. The constant must be re-calibrated on the consumer's real KV geometry (the 1e-3 is a fixture prior). Any promotion still needs the standing `runaway_gate ∧ beats_random_prompt_pin` chain, which G-R already fails.

## Findings

1. The theory walk constant is the wrong operating point for a merge tree: near-coin halvings lose to uniform. The balancing pays only near the greedy limit.
2. Scratch sizing: a halving sees up to 1.5·batch slots (the kept half of the level below lands on a level holding < batch). First run panicked out-of-bounds; buffers are now sized 2·batch.
3. Keeping a FAIR-COIN class instead of the smaller class (an unbiasedness hypothesis) measured WORSE (0.450). Reverted; the paper's smaller-class rule stands.
