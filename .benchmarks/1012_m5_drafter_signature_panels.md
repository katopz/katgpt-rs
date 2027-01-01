# Bench 1012 — M5 belief drafter timing across signing identifiers
**Status:** G8 FAIL, G2 PASS on 2027-01-01. Issue 1297, probe `4f3e6d203`.

The 64-pair hit workload was faster than MLP forward at every copy's median.
Neither prespecified panel supports a cached/uncached ratio below 0.75.
Keep the assertion. A single green binary cannot establish the M5 claim.

| Gate | IDs 1–7 | Omit one | IDs 8–14 | Omit one | Individual failures |
|---|---:|---:|---:|---:|---:|
| G8, limit 0.75 | 0.77770 | 0.76645–0.77935 | 0.76196 | 0.75376–0.78114 | 511/816 |
| G2, observed limit 10 | 1.01263 | 1.01235–1.01321 | 1.00986 | 1.00920–1.01287 | 0/816 |

Only belief_drafter_goat among the six scripts/test_gate.sh PERF_ROWS
targets compares elapsed times. G2 compares loose and tight token timing.
Its medians vary slightly across copies without a verdict change.

## Controls and limits

The original G8 median was 0.732425 (18 failures). ID 1 and its byte copy
15 measured 0.755209 and 0.748041 (30 and 19 failures). Even identical
bytes crossed the bar. These data cannot isolate a signature mechanism.
Exploratory enumeration gives 456 passing seven-ID subsets out of 3432.
Those subsets overlap. Do not select a favorable panel or interpret the
fraction as a probability. The two fixed panels agree even after any
single deletion, which protects this decision from one identifier.
Arbitrary panel selection can still change the decision.

## Reproduce

Run `python3 .benchmarks/data/1012_replay.py` on the [cell log](data/1012_cells.txt).
Exit 1 is expected for the recorded FAIL. The reader requires all 51 × 16
unique cells, matching limits, test counts and exit codes. The outer job
collected failed assertions and exited successfully after postflight.

Build job b2f7fac4 used cargo refine fix, release Clippy and
`cargo test --locked --release -p katgpt-rs --test belief_drafter_goat --no-run`.
Test blob a6e2f1a31. Binary SHA-256
`f5d61621ee394f052d6e944ee1cb4512083af6e5eabfa43d74f34e7416ee8a2e`.
The first attempt b57eeb16 stopped at signature verification before timing.
Exclusive bmo job 50302ad7 verified the binary, used disposable copies
named probe-N and signed IDs 1 through 14 with
`codesign -f -s - -i org.katgpt.probe1297.N probe-N`. ID 0 was unchanged.
Each round shuffled 0–15 with Perl List::Util shuffle seeded by 1297 plus
the round number (1–51). Each invocation set KATGPT_SIGNATURE_PROBE=1
and used `--exact g2_variable_length_control g8_cached_faster_than_uncached --test-threads=1 --nocapture`.
Take each copy's median across rounds, then the median across the panel.
Exclude both controls from panel decisions.

Apple M5 Ultra, 96 GiB, 47.12 GiB free at launch. Largest resident processes
were node (16.1 GiB), seal-viewer (1.74 GiB) and seal-bot-host (0.97 GiB).
RSS does not establish CPU activity. Commit versus limit was unavailable.
Both preflights passed, with the timing canary skipped.

```text
PROVENANCE: power=AC Power load=4.20 swap=70.00M canary=skipped powermode=0(auto) ane=ok
PROVENANCE: power=AC Power load=3.51 swap=70.00M canary=skipped powermode=0(auto) ane=ok
```
