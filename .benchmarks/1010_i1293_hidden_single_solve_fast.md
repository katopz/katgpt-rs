# Bench 1010 — Issue 1293: hidden-single propagation in the sudoku solver

**Status:** DONE 2026-12-28 (zed-b2@amo) — `solve_fast_hidden` is much faster on hard puzzles but misses the registered easy-set bar, so `solve_fast` stays the default and the new solver is opt-in.

**Run:** `cargo run --release -p katgpt-percepta --example i1293_hidden_singles` (`--check` for answers and node counts only). Registered at `e78fe565a` (round 1) and `6dba117b8` (round 2), each before its timed run. Box: bmo; round 1 shared it with one other job, round 2 ran isolated.

Median of 201 paired new/old time ratios, 95% interval. The bar is on the interval's upper end.

| Set | Bar | Round 1: scan after every propagation | Round 2: scan only before a guess | Nodes, `solve_fast` to round 2 |
|---|---|---|---|---|
| Inkala | < 1.0 | 0.890 [0.770, 0.911] pass | 0.394 [0.393, 0.402] pass | 1,851 to 189 |
| Hard, 288 puzzles | < 1.0 | 0.454 [0.454, 0.454] pass | 0.204 [0.204, 0.204] pass | 56,781 to 1,438 |
| Easy, solved in one node | < 1.05 | 1.217 [0.874, 1.331] FAIL | 0.962 [0.926, 1.068] FAIL | 254 to 254 |
| 36 clues, all | none | 1.319 [0.954, 1.435] | 1.024 [1.003, 1.048] | 393 to 288 |

`solve_fast` against itself stayed within 0.5% on every set in both rounds, so both runs are valid. Round 1 and round 2 used different easy puzzles (240 and 254).

- **Verdict:** not promoted. The easy interval is wide (a board takes about 0.6 to 0.8 us), so round 2 shows neither a slowdown nor its absence at the 5% level. The registration allowed no third round on these puzzles.
- **When to use it:** `Sudoku9x9::solve_fast_hidden` for puzzles that need guessing: 2.5x faster on Inkala, 4.9x on the hard set.
- **What would reopen it:** a caller for whom solver time on hard puzzles matters, or a new registration with fresh easy puzzles and a tighter easy-set measurement.
- **Not re-measured:** bench 334 and the bench-374 sudoku rows, because the default did not change.
