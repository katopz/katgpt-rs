# Bench 334: Sudoku Speculative-Solve Perf — Arto Inkala (Hardest)

Pure perf characterization (no GOAT gate — this is a perf-truth bench, not a
primitive-promotion gate). Answers: **how fast can we solve the hardest Sudoku
the speculate way, and can it beat backtracking?**

## Setup

- **Puzzle**: Arto Inkala "World's Hardest" — 21 clues, 60 empty cells.
- **Bench**: `benches/sudoku_speculate_bench.rs` (`harness = false`, `std::time::Instant`,
  median-of-31 × batch-of-16, 3 warmup — matches `cucg_bench.rs` convention).
- **Drafter**: uniform marginals over digits 1–9 (worst case, zero signal — the
  pruner supplies all constraint information).
- **Pruner**: path-aware `SudokuPruner` (100% valid branches, cross-depth conflict
  checking).
- **Run**: `cargo bench --bench sudoku_speculate_bench --features sudoku`

## Three Modes

| Mode | What it measures |
|------|------------------|
| 1. `backtrack` | Canonical `Sudoku9x9::solve()` — ground-truth complete solver (naive: try 1-9 in order, no MRV). |
| 4. `solve_fast` | `Sudoku9x9::solve_fast()` — MRV cell selection + bitmask candidates + naked-singles constraint propagation. **The faster way.** |
| 2. `speculate_iterative` | Iterative DDTree + greedy path commit + backtrack fallback. The realistic "speculative decoding" pattern. |
| 3. `build_one_tree` | Raw DDTree primitive throughput — nodes/µs for one 8-deep build. |

## Results (macOS, release, 2026-06-27)

### Mode 1 — backtrack baseline

| Metric | Value |
|--------|-------|
| solved | ✅ true |
| steps  | 49,559 |
| median time | **2.417 ms/solve** |
| per-step | 0.05 µs |

Matches the docs baseline (49,559 steps) — bench is correct.

### Mode 4 — solve_fast (MRV + constraint propagation)  ← THE FASTER WAY

| Metric | Value |
|--------|-------|
| solved | ✅ true |
| steps  | **1,851** (vs backtrack 49,559 → **27× fewer**) |
| median time | **367 µs/solve** |
| per-step | 0.20 µs |
| speedup | **6.6× faster** wall time |

Pure modelless: MRV cell ordering + bitmask candidate tracking + naked-singles
constraint propagation. No training, no gradient descent — just deterministic
rules. This is the honest answer to "is there a faster way": **yes, and it was
hiding in plain sight** — the original `solve()` was a deliberately naive
proof-of-concept for the streaming/hull-attention demo, not a fast solver.

### Mode 2 — speculate_iterative (DDTree + greedy commit + fallback)

| lookahead | budget | solved | spec_commits | fallback_steps | tree_nodes | time |
|-----------|--------|--------|--------------|----------------|------------|------|
| 4  | 32  | ❌ false | 13 | 3   | 85  | 11.02 µs |
| 8  | 64  | ❌ false | 14 | 18  | 145 | 18.33 µs |
| 8  | 128 | ❌ false | 12 | 237 | 224 | 31.40 µs |
| 16→8 | 256 | ❌ false | 7  | 4   | 259 | 28.05 µs |

Every config falls back to backtracking (solved=false means the speculation
hit a dead-end and the fallback ran — but the bench reports pre-fallback
spec_commits and the fallback step count). The speculate phase itself is
microseconds-fast, but it never solves Inkala: uniform marginals have no
signal, so greedy commits paint into corners within ~7–14 cells, then revert
+ backtrack.

### Mode 3 — DDTree primitive throughput (lookahead=8)

| budget | nodes_built | time | nodes/µs |
|--------|-------------|------|----------|
| 64     | 64          | 6.97 µs    | 9.2 |
| 256    | 256         | 25.24 µs   | 10.1 |
| 1,024  | 1,024       | 106.81 µs  | 9.6 |
| 4,096  | 2,678       | 262.75 µs  | 10.2 |
| 16,384 | 2,678       | 270.12 µs  | 9.9 |

Steady-state ~10 nodes/µs (10 M nodes/sec). Tree saturates at 2,678 nodes —
that's the full 8-deep pruned search space for Inkala's first 8 empties
(9⁸ raw = 43M, pruned to 2,678 = 16,000× reduction by the path-aware pruner).

## Key Finding — Architectural Ceiling

**`TreeNode.parent_path: u128` packs 16-bit tokens → hard max lookahead = 8
(128/16).** The DDTree speculate primitive is a **token-level speculative-
decoding kernel**, NOT a full-puzzle search. A 60-empty Sudoku **cannot be
solved in one tree** — it physically cannot fit in the u128 path encoding.

The coupled limit: `TreeBuilder::parent_tokens_buf` is sized to
`config.draft_lookahead + 1` (= 9 by default). Exploring depth ≥ 9 panics with
`range end index 10 out of range for slice of length 9`. This is why
`Config::draft()` ships with `draft_lookahead: 8`.

## Verdict — Can speculate beat backtrack on hardest Sudoku?

**No, not with the current infrastructure + uniform drafter.** Two reasons:

1. **No signal**: With uniform marginals, the drafter contributes zero
   information — every digit it proposes is already constraint-valid via the
   pruner. Speculation at best matches backtrack; at worst it pays tree-build
   overhead (~10–30 µs/round) before falling back.

2. **8-deep ceiling**: Even with a perfect drafter, the u128 layout caps
   lookahead at 8. Solving 60 cells requires ≥8 speculate rounds, each
   paying the primitive cost, with dead-end reverts between them.

**Break-even**: speculate wins only when
`acceptance_rate × commits_per_round × per_commit_savings > tree_build_overhead`.
With `p_accept = 1/9` (uniform) on Inkala, the LHS ≈ 1 × 8 × 0.05µs = 0.4µs
<< RHS ≈ 10–30µs. Never holds.

## What Would Make Speculate Win

Per the modelless-first mandate (AGENTS.md), before deferring to riir-train:

1. **MRV cell ordering** (modelless): reorder empties by minimum-remaining-
   values so the drafter proposes forced moves first. This is a deterministic
   drafter improvement, no training needed. Could push `p_accept` from 1/9
   toward 1/1 on forced cells.
2. **Constraint propagation as the drafter** (modelless): use naked/hidden
   singles as the draft signal — any cell with 1 valid digit is committed
   without speculation. Pure deterministic rules engine.
3. **Trained digit priors** (→ riir-train, deferred): a real draft model that
   proposes the RIGHT digit, not just a valid one. Out of scope for modelless.

Options 1 and 2 are modelless and should be tried first per §3.5 of the
research skill. Filing as an optimization candidate (see `issues/`).

## Resolution (Issue 005, 2026-06-30) — Options A+B implemented, G2 FAILS

Both modelless paths were implemented behind `sudoku_mrv` + `sudoku_cp`
features (`SudokuPruner::new_mrv()` + `SudokuPruner::latent_marginals()`):

- **MRV works as designed.** It reorders the depth→cell map so naked singles
  surface inside the 8-deep DDTree window, and the CP drafter sharpens their
  marginals to `p=1.0`. `spec_commits` jumped from **7–14** (uniform/latent
  row-major) to **20–22** — the drafter correctly commits every forced cell it
  can reach.
- **But speculate still does NOT beat backtrack.** 20/60 commits isn't enough:
  once naked singles exhaust, the remaining 40 cells still need full
  backtracking, which dominates wall time. `speculate_mrv_cp` ties backtrack
  (~2.5 ms) but cannot beat it, because the primitive rebuilds a tree per
  round instead of cascading in-place.
- **Later (2026-12-28):** the opt-in `solve_fast_hidden` solves Inkala 2.5x faster than `solve_fast` ([Bench 1010](1010_i1293_hidden_single_solve_fast.md)).
- **`solve_fast` (367 µs, 1,851 steps) remains the modelless GOAT.** Its
  recursive naked-singles propagation is structurally beyond what the 8-deep
  `u128`-capped DDTree primitive can express.

**GOAT gate verdict**: G1 (correctness — unique-solution cross-check) ✅,
G2 (speculate < backtrack) ❌, G3 (no-regression — examples/tests pass) ✅,
G4 (zero-alloc drafter) 🟡 aspirational, G5 (feature isolation) ✅.

G2 failing confirms the architectural ceiling thesis: the speculate primitive
is the wrong tool for full-puzzle search regardless of drafter quality. Both
features stay opt-in (not promoted to default) since the GOAT did not pass.
Issue 005 closed — the modelless question is answered empirically. Trained-
 drafter (Option C) remains deferred to riir-train as a non-modelless path.

## Files

- `benches/sudoku_speculate_bench.rs` — the bench (380 LOC).
- `Cargo.toml` — `[[bench]]` entry (required-features = `["sudoku"]`, harness = false).

## TL;DR

Hardest Sudoku (Inkala) solves in **2.417 ms** via naive backtrack (49,559
steps), or **367 µs** via `solve_fast` (1,851 steps, **6.6× faster**) — a
pure modelless MRV + constraint-propagation solver.

The speculate way **cannot beat either** with the current DDTree infra:
(a) uniform marginals give the drafter zero signal, and (b)
`TreeNode.parent_path: u128` hard-caps lookahead at 8, so a 60-cell puzzle can
never be solved in one tree. The DDTree primitive runs at ~10 M nodes/sec —
fast for token-level speculative decoding, but the wrong tool for full-puzzle
search.

**Issue 005 (2026-06-30) update**: the modelless drafter improvements (MRV
cell ordering + CP naked-singles signal, Options A+B) were implemented behind
`sudoku_mrv`/`sudoku_cp`. They work as designed — `spec_commits` rose from
7–14 to ~20–22 — but the 8-deep ceiling still prevents beating backtrack.
speculate ties backtrack (~2.5 ms); `solve_fast` (367 µs) stays the GOAT.

**Lesson**: before asking "can speculate beat backtrack", check whether the
baseline solver itself is optimal. The 27× step reduction from MRV+CP dwarfs
anything speculation could deliver on top of a naive backtracker.
