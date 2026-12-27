# Issue 1293 — `solve_fast` should propagate hidden singles

**Status:** OPEN — filed 2026-12-28 (zed-b2@amo) from [Bench 1009](../.benchmarks/1009_i1292_t2_prior_search_nodes.md)
**Claimed:** zed-b2@amo, 1798398022, expires 2026-12-28T19:00:22Z

On 288 hard puzzles, adding hidden-single propagation to `Sudoku9x9::solve_fast` cut search nodes from 56,781 to 1,522 and time per puzzle from about 28-31 us to 13 us (release, amo, busy box). The code is `solve_with_arm(.., hidden_singles: true)` in `crates/katgpt-percepta/src/sudoku_prior_search.rs`, written as a measuring instrument, not tuned.

Not known: easy puzzles, where the extra scan may cost more than it saves, and Arto Inkala, the bench-334 row every sudoku number cites.

- [ ] T1 — measure Inkala, an easy set and the hard set on a quiet box, both solvers interleaved. Bar, set now: faster on the hard set and on Inkala, and at most 5% slower on the easy set.

**T1 registration (2026-12-28, before any timed run).** Harness `crates/katgpt-percepta/examples/i1293_hidden_singles.rs`.
  - Sets: Inkala alone; hard = the 288 puzzles Bench 1009 read; easy = the puzzles of `build_corpus_arm(288, 288, 1, 36, 1, None)` (36 clues left; at the usual 26 only 6 of 288 qualify) that `solve_fast` finishes in one node, so the new rule can only cost there. The whole 288 is reported without a bar.
  - Statistic: per round, both solvers run the whole set back to back in batches of at least 2 ms, order alternating; 201 rounds; the median of new/old with its order-statistic 95% interval.
  - Bars, on the interval's UPPER end: below 1.0 on Inkala and on hard, below 1.05 on easy.
  - Validity: `solve_fast` against itself must have a median within 1% of 1.0 on every set, or the run is void and repeated once.
  - One isolated run on bmo decides (binary only). If easy fails, a cheaper form of the rule may be tried under a new registration, on fresh easy puzzles.

**T1 round 1 result (bmo, `e78fe565a`, exclusive but sharing the box with one other job): FAIL on easy.** Median new/old time, 95% interval: hard 0.454 [0.454, 0.454] pass; Inkala 0.890 [0.770, 0.911] pass; easy 1.217 [0.874, 1.331] fail. Controls within 0.4%. Cause by reading, not measured: that solver rescans for hidden singles after every propagation, including on a finished board.

**T1 round 2 registration (before any timed run of it).** Challenger `Sudoku9x9::solve_fast_hidden`: scan only where the solver would otherwise guess, all 27 units in one pass, one generic body shared with `solve_fast`. Same sets, statistic, bars and validity rule, except the easy puzzles are fresh (the next 288 of the same stream) and the run is booked isolated so nothing shares the box. No round 3 on these puzzles.

- [ ] T2 — if it passes, make it the default `solve_fast` and keep the old rule reachable: Issue 1292's T0 and T2 tests replay `solve_fast`'s exact step counts, and `solve_recording` mirrors it.
- [ ] T3 — re-measure bench 334 and the bench-374 sudoku rows in the same change, since the baseline moves.
