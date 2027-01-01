# Issue 1297 — g8_cached_faster_than_uncached: the aarch64 bar follows the binary's signature, not the code
**Status:** IN PROGRESS — signature sensitivity audit. Found by the riir-ai Proposal 072 consumer sweep, 1 January 2027. Not caused by the riir-games move.
**Claimed:** codex-84382924d5c3@amo, 1798815481, expires 2027-01-03T14:58:01Z

`tests/belief_drafter_goat.rs` asserts a cache-to-MLP time ratio under 0.75 on aarch64. `scripts/test_gate.sh`
failed on it at `f49b79544` (amo, ratio 0.7727). The bar was calibrated on an M3 (0.6844 to 0.7111); amo and bmo are M5.

## Evidence

- Builds of `85c5a517f` (before the move, built twice) and `a8f3e722b` are byte-identical. `c73f71a3e`, `81e6474f5` and
  `f49b79544` are byte-identical to each other. The two groups differ only in the UUID and `__LINKEDIT` (symbol names,
  signature); `__text` and the constants are the same.
- The direction flips between runs on amo, per 400 runs each: old 10 and new 57 in one job, old 348 and new 161 in another.
- Control: the `85c5a517f` binary re-signed with `codesign -f -s - -i <id>`, 300 runs per copy, random order each round.

| copy | bmo, quiet (load 1.2): fails, median | amo, loaded (load 17): fails, median |
|---|---|---|
| original signature | 16, 0.6945 | 263, 0.8085 |
| id 1 | 75, 0.7179 | 264, 0.8105 |
| id 1, second copy | 80, 0.7185 | 258, 0.8053 |
| id 2 | 145, 0.7494 | 218, 0.7869 |
| id 3 | 75, 0.7199 | 96, 0.7296 |
| id 4 | 193, 0.7682 | 86, 0.7331 |
| id 5 | 6, 0.6958 | 42, 0.7167 |
| id 6 | 30, 0.7168 | 35, 0.7177 |

Same signature, same result; new signature, new result. A rebuild can therefore move this row across the bar with no code
change, and re-running one binary does not average it out. The mechanism below the signature is NOT known.
Jobs: bmo `e8228364` and `950f2c54`, amo `4a6c8214` and `7cd33994`.

## Work

- [ ] Decide what the row should claim on M5. In every copy the cache was faster than the MLP (all medians under 0.82).
- [ ] Make the measurement independent of the signature (for example, several re-signed copies, judged together) before
  choosing any number. Do not raise 0.75 to clear this failure.
- [ ] Check whether other ratio rows in `PERF_ROWS` move the same way.

## Signature comparison protocol, 2027-01-01

Release build b2f7fac4, test blob a6e2f1a31. Only belief_drafter_goat
among the six PERF_ROWS targets compares elapsed times. Set
`KATGPT_SIGNATURE_PROBE=1` with `--nocapture` to print G2 and G8 after
each timed region, including passing runs. Both assertions remain active.

bmo exclusive b57eeb16 uses two disjoint panels of seven ad hoc signing
identifiers (1–7 and 8–14), plus the original and a byte copy of 1 as
controls. Each of 51 rounds shuffles all 16 copies. Report each copy's
median and failure count, then each panel's median of seven medians.
Check whether both panels agree at the existing G8 bar of 0.75 and
whether omitting any one identifier changes the decision. Inspect G2
relative to its own token-scaled limit. A disagreement leaves the
aggregate unvalidated. No threshold change or automatic retry on a red.
