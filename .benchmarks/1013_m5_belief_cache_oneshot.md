# Bench 1013 — M5 small belief cache keys
**Status:** PASS for both fixed panels on 2027-01-02 ICT. Issue 1298, opt-in implementation `32126f0e6`.

The small-key path passed the [Bench 1012](1012_m5_drafter_signature_panels.md)
protocol with unchanged thresholds. Both G8 panels previously failed.
Separate runs cannot isolate the contribution of the key change.
Three signed copies (4, 9, 11) still missed at their medians. The feature was opt-in during measurement.
[Follow-up checks](../.docs/10_audits/README.md#m5-belief-drafter-timing)
passed before root promotion in `535ebb60b`.

| Gate | IDs 1–7 | Omit one | IDs 8–14 | Omit one | Failed cells |
|---|---:|---:|---:|---:|---:|
| G8 < 0.75 | 0.71951 | 0.71617–0.72225 | 0.69565 | 0.68940–0.71980 | 218/816 |
| G2 < 10 | 1.02231 | 1.02224–1.02376 | 1.03341 | 1.03121–1.03382 | 0/816 |

Original and byte-copy controls (0 and 15) were excluded. G8 medians for
ID 1 and its identical copy were 0.66652 and 0.68769. The job collected
assertion failures. Replay the [cells](data/1013_cells.txt) to verify
the decision with `python3 .benchmarks/data/1012_replay.py .benchmarks/data/1013_cells.txt`.

Use Bench 1012's build and signing procedure with
`--features katgpt-speculative/belief_cache_oneshot`. Job `8e049c04`
passed release Clippy and ten cache tests per configuration, including
key parity across splits through 65 floats, signed zero and NaN payloads.
Binary SHA-256 `eb04aba493d599d3083032aa15b9df3d2f5fb3ed98bdcdb8a8ae6130061d7587`.

Excluded preflight refusals at opening (`60a76765`, `6d87f6b7`) and
closing (`2c075d1a`). Exclusive isolated bmo job `65bc5e74` passed both.
Apple M5 Ultra, 96 GiB, 47.33 GiB free at launch. Largest RSS in KiB
was node 384816, mediaanalysisd 242336 and Docker backend 226384.
Commit versus limit unavailable. Timing canary skipped.

```text
PROVENANCE: power=AC Power load=2.32 swap=534.19M canary=skipped powermode=0(auto) ane=ok
PROVENANCE: power=AC Power load=2.11 swap=534.19M canary=skipped powermode=0(auto) ane=ok
```

## Individual misses

Issue 1300 replay `95a492070` uses the captured order, identical across
both logs. Each copy and execution position appears 51 times.

| G8 misses | Bench 1012 | Bench 1013 |
|---|---:|---:|
| Per round, min / median / max | 4 / 10 / 13 | 2 / 4 / 10 |
| Per execution position, min–max | 25–37 | 9–19 |
| Per copy, min–max | 16–51 | 0–36 |
| Rounds where byte twins 1 and 15 disagree | 29 | 5 |

All 51 rounds had misses. Copies 4, 9 and 11 account for 106 of 218
(36, 34 and 36). These three also miss the median bar. The other 13
copies still contribute 112 misses. Selecting a favorable copy would
hide the variation. Even identical bytes can give different decisions
within a round, so these counts cannot attribute misses to signing.
The fixed panel rule and both original verdicts are unchanged.
