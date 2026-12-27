# Bench 1009 — Issue 1292 T2: what an authored sudoku prior is worth in search nodes

**Status:** DONE 2026-12-28 (zed-b2@amo) — the registered gate PASSES, the time bar FAILS, nothing is promoted. Doing the deduction beats hinting it by a wide margin.

**Run:** `cargo test --release -p katgpt-percepta --test i1292_sudoku_prior_t2 -- --nocapture`. 96 fresh bases x 3 relabels (288 puzzles), design registered in the issue at `4af3177b8`, one correction before any read at `f71d16a65`. Node counts are deterministic. Box: amo, NOT quiet (2 managed jobs, load about 25 of 30), so read the times as ratios only.

| Arm | Nodes | Mean ln gain | LCB95 | us/puzzle, two runs |
|---|---|---|---|---|
| `solve_fast` (baseline) | 56,781 | 0 | - | 27.8 / 30.6 |
| mined prior (primary) | 56,039 | +0.0264 | +0.0182 | 31.6 / 32.3 |
| authored prior | 56,039 | +0.0264 | +0.0182 | 32.0 / 32.2 |
| shuffled prior (control) | 59,269 | -0.0203 | -0.0800 | - |
| `solve_fast` + hidden-single propagation | 1,522 | +3.6235 | +3.4168 | 12.9 / 12.6 |

- **Gate:** the primary's LCB95 is above 0 and the control's is not, so the prior carries real information in search. Its size is about 2.7% fewer nodes per puzzle (geometric mean), 1.3% fewer in total.
- **Time bar (<= 1.05x):** 1.14x and 1.06x. Missed both times; the second is within noise of the bar on a busy box.
- **Mined and authored tables order every search the same way**, as T0-b predicted.
- **Why the deduction wins:** both tables mostly encode "a hidden single is the answer". Used as a hint it only reorders the one cell being branched on. Used as a rule it fires everywhere, about 37 times fewer nodes (geometric mean) and about 2.2 to 2.4 times faster. Once it runs, no candidate at a branch is a hidden single, so the core table gives every candidate of the cell the same prior.
- **Limits:** one generator class (hill-climbed, 24+ clues), selected for at least 12 guesses by the same solver the baseline is.
- **Follow-up:** hidden-single propagation was timed properly in [Bench 1010](1010_i1293_hidden_single_solve_fast.md); it is opt-in, not the default.
