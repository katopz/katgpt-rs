# Issue 1293 — `solve_fast` should propagate hidden singles

**Status:** OPEN — filed 2026-12-28 (zed-b2@amo) from [Bench 1009](../.benchmarks/1009_i1292_t2_prior_search_nodes.md)
**Claimed:** zed-b2@amo, 1798398022, expires 2026-12-28T19:00:22Z

On 288 hard puzzles, adding hidden-single propagation to `Sudoku9x9::solve_fast` cut search nodes from 56,781 to 1,522 and time per puzzle from about 28-31 us to 13 us (release, amo, busy box). The code is `solve_with_arm(.., hidden_singles: true)` in `crates/katgpt-percepta/src/sudoku_prior_search.rs`, written as a measuring instrument, not tuned.

Not known: easy puzzles, where the extra scan may cost more than it saves, and Arto Inkala, the bench-334 row every sudoku number cites.

- [ ] T1 — measure Inkala, an easy set and the hard set on a quiet box, both solvers interleaved. Bar, set now: faster on the hard set and on Inkala, and at most 5% slower on the easy set.
- [ ] T2 — if it passes, make it the default `solve_fast` and keep the old rule reachable: Issue 1292's T0 and T2 tests replay `solve_fast`'s exact step counts, and `solve_recording` mirrors it.
- [ ] T3 — re-measure bench 334 and the bench-374 sudoku rows in the same change, since the baseline moves.
