# Issue 1281 — Single-block MI shuffle retains previous pairings
**Status:** In progress. Plan 583 permutation calibration must be independent of scratch history.
**Claimed:** codex-ab8042c0ce52@m3, 1797832357, expires 2026-12-23T05:52:37Z

- [ ] Prove stale indices with exactly one complete block and an optional tail.
- [ ] Restore identity for degenerate block shuffles. Check bijections and ties.
- [ ] Reuse the same pairing and statistic machinery for frozen pairwise scores.
- [ ] Verify parity and document the calibration limits.
