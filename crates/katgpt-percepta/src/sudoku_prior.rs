//! Telemetry-mined authored prior families for the sudoku drafter/PUCT stack
//! (katgpt-rs Issue 1292 T0-a — the WSP proving ground).
//!
//! The prior is a DETERMINISTIC TABLE mined from solve traces of the
//! modelless `Sudoku9x9::solve_fast` engine over a seeded unique-solution
//! corpus: no training, no LLM, no runtime inference — the table is the
//! model (the WSP/weightsmith posture, Research 724). This module is the
//! authoring arm: corpus generation, trace mining, the table artifact and
//! the pre-registered held-out gate. The consumers (`SudokuPruner::
//! latent_marginals`, `chance_puct`) wire in later tasks (1292 T2/T3).
//!
//! Laws this module carries (Issue 1292, pinned 2026-12-27 before any run):
//! - **Label-source law:** labels come from SURVIVING placements only — the
//!   mining solver records placements along the successful solve path, so
//!   every sampled placement survives into the final (unique) solution.
//! - **Feature law (relabel symmetry):** every feature is a function of the
//!   board state and the candidate digit's constraint context (candidate
//!   masks, hidden-single membership, unit cell counts). No feature reads
//!   digit identity or value order; the sorted candidate list is iteration
//!   order only. A digit relabeling maps features pointwise onto themselves,
//!   so a relabel-balanced corpus cannot be memorized.
//! - **Gate law:** held-out information, not table change — the pre-registered
//!   bars live in the gate (`run_gate`) and the integration test; the
//!   shuffled-table control permutes BOTH table levels (whole-table, the
//!   issue's own wording; strictly stronger than core-only).
//! - **Determinism:** SplitMix64 seeding, fixed iteration orders, canonical
//!   table bytes; rebuild ×2 must be byte-identical (BLAKE3).
//!
//! Not for runtime serving yet: T0-a proves the information exists; the
//! marginal fusion and artifact-class wrapping are T2/T1.

// (Sudoku9x9 is imported in the test module only — the lib-side miner works
// on raw `[[u8; 9]; 9]` grids and the Puzzle struct.)
use blake3::Hasher;
use std::time::Instant;

// ── deterministic RNG (no rand dep in this crate) ──────────────────────

/// SplitMix64: tiny, deterministic, well-mixed. Used for corpus seeds only
/// (never for secret material).
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, n).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    /// Fisher–Yates shuffle (fixed order, deterministic).
    pub fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = self.below(i + 1);
            xs.swap(i, j);
        }
    }
}

// ── board helpers (candidate masks, mirrors solve_fast's semantics) ─────

/// Raw candidate mask for every cell: bit (d-1) set ⇒ d admissible by the
/// row/col/box constraints of the CURRENT grid. Filled cells get 0.
fn candidate_masks(grid: &[[u8; 9]; 9]) -> [[u16; 9]; 9] {
    let mut cands = [[0u16; 9]; 9];
    for (cand_row, grid_row) in cands.iter_mut().zip(grid) {
        for (c, cand) in cand_row.iter_mut().enumerate() {
            *cand = if grid_row[c] == 0 { 0b111_111_111 } else { 0 };
        }
    }
    // Lockstep 2D scans read grid[r][c] and derive (r, c) peers — the same
    // shape upstream solve_fast allows (legacy/mod.rs needless_range_loop).
    #[allow(clippy::needless_range_loop)]
    for r in 0..9 {
        for c in 0..9 {
            let d = grid[r][c];
            if d > 0 {
                eliminate(&mut cands, r, c, d);
            }
        }
    }
    cands
}

/// Eliminate digit `d` from the peers of `(row, col)` (mirrors
/// `Sudoku9x9::eliminate`; kept local so the miner is self-contained and
/// cannot drift with a solver refactor — the two are pinned equal by test).
fn eliminate(cands: &mut [[u16; 9]; 9], row: usize, col: usize, d: u8) {
    let bit = 1u16 << (d - 1);
    for cell in &mut cands[row] {
        *cell &= !bit;
    }
    for row_cells in cands.iter_mut() {
        row_cells[col] &= !bit;
    }
    let box_r = (row / 3) * 3;
    let box_c = (col / 3) * 3;
    for r in 0..3 {
        for c in 0..3 {
            cands[box_r + r][box_c + c] &= !bit;
        }
    }
}

/// Naked-singles propagation over `grid`/`cands` in place. Returns false on a
/// dead cell (0 candidates) — the branch is contradictory.
fn propagate(grid: &mut [[u8; 9]; 9], cands: &mut [[u16; 9]; 9]) -> bool {
    loop {
        let mut filled_one = false;
        let mut dead = false;
        'outer: for r in 0..9 {
            for c in 0..9 {
                if grid[r][c] != 0 {
                    continue;
                }
                let mask = cands[r][c];
                if mask == 0 {
                    dead = true;
                    break 'outer;
                }
                if mask.is_power_of_two() {
                    let d = mask.trailing_zeros() as u8 + 1;
                    grid[r][c] = d;
                    eliminate(cands, r, c, d);
                    filled_one = true;
                }
            }
        }
        if dead {
            return false;
        }
        if !filled_one {
            return true;
        }
    }
}

/// Count solutions up to `limit` (MRV + naked-singles propagation, the
/// solve_fast shape). Used by corpus generation to keep every puzzle
/// unique-solution so the true digit is well-defined.
pub fn count_solutions_at_most(grid: &[[u8; 9]; 9], limit: usize) -> usize {
    fn rec(grid: &mut [[u8; 9]; 9], cands: &mut [[u16; 9]; 9], limit: usize, found: &mut usize) {
        if *found >= limit {
            return;
        }
        if !propagate(grid, cands) {
            return;
        }
        // MRV cell.
        let mut best: Option<(usize, usize, u16)> = None;
        'scan: for r in 0..9 {
            for c in 0..9 {
                if grid[r][c] != 0 {
                    continue;
                }
                let mask = cands[r][c];
                let n = mask.count_ones();
                if n == 0 {
                    return; // dead cell — propagation should have caught it; belt and braces
                }
                if best.is_none_or(|(_, _, bm)| n < bm.count_ones()) {
                    best = Some((r, c, mask));
                    if n == 2 {
                        break 'scan;
                    }
                }
            }
        }
        let Some((row, col, mask)) = best else {
            *found += 1; // solved
            return;
        };
        let mut bits = mask;
        while bits != 0 {
            let bit = bits.isolate_lowest_one();
            bits ^= bit;
            let d = bit.trailing_zeros() as u8 + 1;
            let grid_snap = *grid;
            let cands_snap = *cands;
            grid[row][col] = d;
            eliminate(cands, row, col, d);
            rec(grid, cands, limit, found);
            *grid = grid_snap;
            *cands = cands_snap;
            if *found >= limit {
                return;
            }
        }
    }
    let mut g = *grid;
    let mut cands = candidate_masks(&g);
    let mut found = 0;
    rec(&mut g, &mut cands, limit, &mut found);
    found
}

// ── corpus generation ───────────────────────────────────────────────────

/// One corpus puzzle: the clue grid plus its unique solution (the labels).
#[derive(Clone)]
pub struct Puzzle {
    pub clues: [[u8; 9]; 9],
    pub solution: [[u8; 9]; 9],
}

/// Seeded complete grid: backtracking with per-cell shuffled digit order.
pub fn complete_grid(rng: &mut SplitMix64) -> Option<[[u8; 9]; 9]> {
    fn rec(
        grid: &mut [[u8; 9]; 9],
        cands: &mut [[u16; 9]; 9],
        order: &mut [u8; 9],
        rng: &mut SplitMix64,
    ) -> bool {
        let mut best: Option<(usize, usize, u16)> = None;
        'scan: for r in 0..9 {
            for c in 0..9 {
                if grid[r][c] != 0 {
                    continue;
                }
                let mask = cands[r][c];
                let n = mask.count_ones();
                if n == 0 {
                    return false;
                }
                if best.is_none_or(|(_, _, bm)| n < bm.count_ones()) {
                    best = Some((r, c, mask));
                    if n == 2 {
                        break 'scan;
                    }
                }
            }
        }
        let Some((row, col, mask)) = best else {
            return true; // complete
        };
        // Shuffled candidate order for this cell.
        let mut k = 0;
        let mut bits = mask;
        while bits != 0 {
            let bit = bits.isolate_lowest_one();
            bits ^= bit;
            order[k] = bit.trailing_zeros() as u8 + 1;
            k += 1;
        }
        rng.shuffle(&mut order[..k]);
        let order_snap: [u8; 9] = *order;
        let grid_snap = *grid;
        let cands_snap = *cands;
        for &d in &order_snap[..k] {
            grid[row][col] = d;
            *cands = cands_snap;
            eliminate(cands, row, col, d);
            if rec(grid, cands, order, rng) {
                return true;
            }
            *grid = grid_snap;
            *cands = cands_snap;
        }
        false
    }
    let mut grid = [[0u8; 9]; 9];
    let mut cands = candidate_masks(&grid);
    let mut order = [0u8; 9];
    if rec(&mut grid, &mut cands, &mut order, rng) {
        Some(grid)
    } else {
        None // unreachable: a complete grid always exists
    }
}

/// Punch-out: remove cells in seeded order while the puzzle keeps a unique
/// solution. `passes` = 1 is the v1 arm (single pass, stalls ≈45 clues);
/// `passes` > 1 repeats the removal sweep until `min_clues` clues or the
/// passes exhaust — the v2 arm's targeted shape (issue 1292 v2 prereg).
fn punch_out(
    complete: &[[u8; 9]; 9],
    rng: &mut SplitMix64,
    min_clues: usize,
    passes: usize,
) -> Puzzle {
    let solution = *complete;
    let mut clues = solution;
    let mut remaining = 81usize;
    for _pass in 0..passes.max(1) {
        if remaining <= min_clues {
            break;
        }
        let mut order: Vec<(usize, usize)> = Vec::with_capacity(81);
        // Same lockstep-2D shape as candidate_masks (see its allow note).
        #[allow(clippy::needless_range_loop)]
        for r in 0..9 {
            for c in 0..9 {
                if clues[r][c] != 0 {
                    order.push((r, c));
                }
            }
        }
        rng.shuffle(&mut order);
        for &(r, c) in &order {
            if remaining <= min_clues {
                break;
            }
            let saved = clues[r][c];
            clues[r][c] = 0;
            if count_solutions_at_most(&clues, 2) != 1 {
                clues[r][c] = saved; // removal breaks uniqueness — restore
            } else {
                remaining -= 1;
            }
        }
    }
    Puzzle { clues, solution }
}

/// The v3 difficulty metric: MRV guess-count — non-naked-single placements in
/// the surviving path (0 if unsolvable). Same quantity the corpus quality
/// gate floors at ≥12; the hill-climb optimizes it directly.
pub fn mrv_guess_count(puzzle: &Puzzle) -> usize {
    solve_recording(puzzle)
        .map(|path| path.iter().filter(|p| !p.naked_single).count())
        .unwrap_or(0)
}

/// Hard punch-out (issue 1292 v3 arm): hill-climb removals where the
/// objective is the solver's MRV guess-count. From a seeded complete grid,
/// repeat removal passes (cells in seeded order); a removal is KEPT only if
/// the puzzle stays unique-solution AND the guess-count does not decrease —
/// equal is kept (it still descends clue count). Passes repeat until no
/// single removal helps or `min_clues` is reached. The objective is solver
/// difficulty, never the gate's gain — the gate read stays frozen.
pub fn punch_out_hard(complete: &[[u8; 9]; 9], rng: &mut SplitMix64, min_clues: usize) -> Puzzle {
    let solution = *complete;
    let mut clues = solution;
    let mut remaining = 81usize;
    let mut cur_guesses = 0usize; // a complete grid needs no guesses
    loop {
        if remaining <= min_clues {
            break;
        }
        let mut order: Vec<(usize, usize)> = Vec::with_capacity(remaining);
        // Same lockstep-2D shape as candidate_masks (see its allow note).
        #[allow(clippy::needless_range_loop)]
        for r in 0..9 {
            for c in 0..9 {
                if clues[r][c] != 0 {
                    order.push((r, c));
                }
            }
        }
        rng.shuffle(&mut order);
        let mut kept_any = false;
        for &(r, c) in &order {
            if remaining <= min_clues {
                break;
            }
            let saved = clues[r][c];
            clues[r][c] = 0;
            if count_solutions_at_most(&clues, 2) != 1 {
                clues[r][c] = saved; // removal breaks uniqueness — restore
                continue;
            }
            let guesses = solve_recording(&Puzzle { clues, solution })
                .map(|path| path.iter().filter(|p| !p.naked_single).count())
                .unwrap_or(0);
            if guesses >= cur_guesses {
                cur_guesses = guesses;
                remaining -= 1;
                kept_any = true;
            } else {
                clues[r][c] = saved; // difficulty would drop — restore
            }
        }
        if !kept_any {
            break; // no single removal helps — the climb has plateaued
        }
    }
    Puzzle { clues, solution }
}

/// Fixed digit relabeling: digit i+1 maps to `perm[i]`. A relabel of a
/// unique-solution puzzle stays unique-solution and relabels the solution
/// pointwise — the structural signal is preserved, the digit identity is not.
fn relabel(p: &Puzzle, perm: &[u8; 9]) -> Puzzle {
    let map = |g: &[[u8; 9]; 9]| -> [[u8; 9]; 9] {
        let mut out = [[0u8; 9]; 9];
        for r in 0..9 {
            for c in 0..9 {
                let d = g[r][c];
                out[r][c] = if d == 0 { 0 } else { perm[(d - 1) as usize] };
            }
        }
        out
    };
    Puzzle {
        clues: map(&p.clues),
        solution: map(&p.solution),
    }
}

/// The seeded corpus: `n_base` unique-solution puzzles × `relabels` fixed
/// digit-relabel augmentations each. Split is BY BASE (twins never straddle).
pub struct Corpus {
    /// (base index, puzzle) — bases 0..n_train are train, the rest held-out.
    pub puzzles: Vec<(usize, Puzzle)>,
    pub n_train_bases: usize,
    pub n_bases: usize,
}

/// Permutation composition for augmentation: each base puzzle appears under
/// `relabel_rounds` different digit maps (round 0 = identity — the label
/// source stays the base solution mapped through the same perm).
pub fn build_corpus(n_bases: usize, n_train_bases: usize, relabel_rounds: usize) -> Corpus {
    build_corpus_arm(n_bases, n_train_bases, relabel_rounds, 26, 1, None)
}

/// The v2 corpus arm (issue 1292 v2 prereg): targeted repeat punch-out to
/// `min_clues` across `punch_passes` sweeps, plus the corpus quality gate —
/// every kept base must yield ≥ `min_mrv` non-single MRV placements in its
/// solve, else the base is regenerated (deterministic, bounded attempts;
/// fails loud if the floor is unreachable).
pub fn build_corpus_arm(
    n_bases: usize,
    n_train_bases: usize,
    relabel_rounds: usize,
    min_clues: usize,
    punch_passes: usize,
    min_mrv: Option<usize>,
) -> Corpus {
    build_corpus_with(
        n_bases,
        n_train_bases,
        relabel_rounds,
        min_mrv,
        0x1292_0000_0000_0001,
        24,
        &mut |rng| {
            let complete = complete_grid(rng).expect("complete grid always exists");
            punch_out(&complete, rng, min_clues, punch_passes)
        },
    )
}

/// The v3 regeneration budget. Corpus MACHINERY, never a prereg-pinned
/// gate bar: the measured raw floor-clearing rate of the hard generator is
/// 5/50 = 10% (the issue's correction 3), so the v2-carried 24-attempt
/// bound missed per base ~8% of the time (a 96-base corpus refusing with
/// ~99.96% probability). 64 gives a ~0.1% per-base miss — bounded,
/// deterministic, fails loud if a base still exhausts it.
pub const V3_MAX_BASE_ATTEMPTS: usize = 64;

/// The v3 corpus arm (issue 1292 v3 prereg): the SAME quality-gated
/// regeneration loop, swapped to the hard punch-out generator.
pub fn build_corpus_hard(
    n_bases: usize,
    n_train_bases: usize,
    relabel_rounds: usize,
    min_clues: usize,
    min_mrv: Option<usize>,
) -> Corpus {
    build_corpus_hard_bounded(
        n_bases,
        n_train_bases,
        relabel_rounds,
        min_clues,
        min_mrv,
        V3_MAX_BASE_ATTEMPTS,
    )
}

/// [`build_corpus_hard`] with its regeneration budget as a parameter. The
/// budget only decides when to give up, so bases a smaller one reaches are
/// identical under a larger one.
pub fn build_corpus_hard_bounded(
    n_bases: usize,
    n_train_bases: usize,
    relabel_rounds: usize,
    min_clues: usize,
    min_mrv: Option<usize>,
    max_attempts: usize,
) -> Corpus {
    build_corpus_with(
        n_bases,
        n_train_bases,
        relabel_rounds,
        min_mrv,
        0x1292_0000_0000_0003,
        max_attempts,
        &mut |rng| {
            let complete = complete_grid(rng).expect("complete grid always exists");
            punch_out_hard(&complete, rng, min_clues)
        },
    )
}

/// The shared corpus loop: per base, generate candidates until one clears
/// the MRV quality floor (bounded attempts, loud refusal), then emit the
/// relabel rounds. The generator closure is the swapped seam (v2 random vs
/// v3 hard punch-out); the seed + attempt bound pin the arm.
fn build_corpus_with(
    n_bases: usize,
    n_train_bases: usize,
    relabel_rounds: usize,
    min_mrv: Option<usize>,
    seed: u64,
    max_attempts: usize,
    generator: &mut dyn FnMut(&mut SplitMix64) -> Puzzle,
) -> Corpus {
    assert!(n_train_bases <= n_bases);
    let mut rng = SplitMix64::new(seed);
    let mut puzzles = Vec::with_capacity(n_bases * relabel_rounds.max(1));
    for base in 0..n_bases {
        let mut puzzle = None;
        for _attempt in 0..max_attempts {
            let candidate = generator(&mut rng);
            match min_mrv {
                None => {
                    puzzle = Some(candidate);
                    break;
                }
                Some(floor) => {
                    let mrv = solve_recording(&candidate)
                        .map(|path| path.iter().filter(|p| !p.naked_single).count())
                        .unwrap_or(0);
                    if mrv >= floor {
                        puzzle = Some(candidate);
                        break;
                    }
                    // Below the quality floor — regenerate.
                }
            }
        }
        let puzzle =
            puzzle.expect("corpus quality gate: a base above the MRV floor is unreachable");
        let rounds = relabel_rounds.max(1);
        for round in 0..rounds {
            let p = if round == 0 {
                puzzle.clone()
            } else {
                let mut perm = [1u8, 2, 3, 4, 5, 6, 7, 8, 9];
                // Seeded permutation derived from (base, round) — fixed corpus-wide.
                let mut prng = SplitMix64::new(0x1292_5EED ^ ((base as u64) << 32) ^ round as u64);
                prng.shuffle(&mut perm);
                relabel(&puzzle, &perm)
            };
            puzzles.push((base, p));
        }
    }
    Corpus {
        puzzles,
        n_train_bases,
        n_bases,
    }
}

// ── the recording solver (mining + eval replay) ─────────────────────────

/// One surviving placement: the grid snapshot AT placement time (post
/// propagation, pre-elimination of this digit), the placed digit and the
/// candidate set it was chosen from. Naked-single fills carry
/// `naked_single = true` (they are recorded so the surviving path rebuilds
/// the solution; the MINER still skips them — |C| = 1 is already p = 1.0).
#[derive(Clone)]
pub struct Placement {
    pub grid: [[u8; 9]; 9],
    pub row: usize,
    pub col: usize,
    pub digit: u8,
    pub cand_mask: u16,
    pub naked_single: bool,
}

/// Solve with MRV + naked-singles propagation, recording every placement that
/// SURVIVES into the final solution (backtracked placements are popped — the
/// label-source law). Naked-single fills are recorded with the flag set; the
/// miner skips them. Returns None if the puzzle has no solution.
pub fn solve_recording(puzzle: &Puzzle) -> Option<Vec<Placement>> {
    fn propagate_rec(
        grid: &mut [[u8; 9]; 9],
        cands: &mut [[u16; 9]; 9],
        path: &mut Vec<Placement>,
    ) -> bool {
        loop {
            let mut filled_one = false;
            let mut dead = false;
            'outer: for r in 0..9 {
                for c in 0..9 {
                    if grid[r][c] != 0 {
                        continue;
                    }
                    let mask = cands[r][c];
                    if mask == 0 {
                        dead = true;
                        break 'outer;
                    }
                    if mask.is_power_of_two() {
                        let d = mask.trailing_zeros() as u8 + 1;
                        path.push(Placement {
                            grid: *grid,
                            row: r,
                            col: c,
                            digit: d,
                            cand_mask: mask,
                            naked_single: true,
                        });
                        grid[r][c] = d;
                        eliminate(cands, r, c, d);
                        filled_one = true;
                    }
                }
            }
            if dead {
                return false;
            }
            if !filled_one {
                return true;
            }
        }
    }
    fn rec(
        grid: &mut [[u8; 9]; 9],
        cands: &mut [[u16; 9]; 9],
        path: &mut Vec<Placement>,
        steps: &mut usize,
    ) -> bool {
        *steps += 1;
        if !propagate_rec(grid, cands, path) {
            return false;
        }
        let mut best: Option<(usize, usize, u16)> = None;
        'scan: for r in 0..9 {
            for c in 0..9 {
                if grid[r][c] != 0 {
                    continue;
                }
                let mask = cands[r][c];
                let n = mask.count_ones();
                if n == 0 {
                    return false;
                }
                if best.is_none_or(|(_, _, bm)| n < bm.count_ones()) {
                    best = Some((r, c, mask));
                    if n == 2 {
                        break 'scan;
                    }
                }
            }
        }
        let Some((row, col, mask)) = best else {
            return true; // solved
        };
        let mut bits = mask;
        while bits != 0 {
            let bit = bits.isolate_lowest_one();
            bits ^= bit;
            let d = bit.trailing_zeros() as u8 + 1;
            let grid_snap = *grid;
            let cands_snap = *cands;
            let path_len = path.len();
            grid[row][col] = d;
            eliminate(cands, row, col, d);
            path.push(Placement {
                grid: grid_snap,
                row,
                col,
                digit: d,
                cand_mask: mask,
                naked_single: false,
            });
            if rec(grid, cands, path, steps) {
                return true;
            }
            // Backtrack: pop the dead placement (it does not survive).
            path.truncate(path_len);
            *grid = grid_snap;
            *cands = cands_snap;
        }
        false
    }
    let mut grid = puzzle.clues;
    let mut cands = candidate_masks(&grid);
    let mut path = Vec::with_capacity(64);
    let mut steps = 0usize;
    if rec(&mut grid, &mut cands, &mut path, &mut steps) {
        Some(path)
    } else {
        None
    }
}

// ── features (relabel-invariant, per candidate digit) ───────────────────

/// Number of empty cells in unit U where digit d is still a candidate.
fn cand_cell_count(grid: &[[u8; 9]; 9], unit: Unit, r: usize, c: usize, d: u8) -> usize {
    let bit = 1u16 << (d - 1);
    let mut n = 0;
    for (rr, cc) in unit_cells(unit, r, c) {
        if grid[rr][cc] == 0 && (candidate_masks_cell(grid, rr, cc) & bit) != 0 {
            n += 1;
        }
    }
    n
}

#[derive(Clone, Copy)]
enum Unit {
    Row,
    Col,
    Box,
}

fn unit_cells(unit: Unit, r: usize, c: usize) -> Vec<(usize, usize)> {
    match unit {
        Unit::Row => (0..9).map(|cc| (r, cc)).collect(),
        Unit::Col => (0..9).map(|rr| (rr, c)).collect(),
        Unit::Box => {
            let (br, bc) = ((r / 3) * 3, (c / 3) * 3);
            let mut v = Vec::with_capacity(9);
            for rr in br..br + 3 {
                for cc in bc..bc + 3 {
                    v.push((rr, cc));
                }
            }
            v
        }
    }
}

/// Candidate mask of one cell (constraint-local recompute; used per unit scan —
/// cost is fine at corpus scale).
fn candidate_masks_cell(grid: &[[u8; 9]; 9], r: usize, c: usize) -> u16 {
    if grid[r][c] != 0 {
        return 0;
    }
    let mut mask = 0b111_111_111u16;
    // Row/col/unit sweeps keep the 2D-index shape (see candidate_masks' note).
    #[allow(clippy::needless_range_loop)]
    for cc in 0..9 {
        let d = grid[r][cc];
        if d > 0 {
            mask &= !(1u16 << (d - 1));
        }
    }
    #[allow(clippy::needless_range_loop)]
    for rr in 0..9 {
        let d = grid[rr][c];
        if d > 0 {
            mask &= !(1u16 << (d - 1));
        }
    }
    let (br, bc) = ((r / 3) * 3, (c / 3) * 3);
    #[allow(clippy::needless_range_loop)]
    for rr in br..br + 3 {
        for cc in bc..bc + 3 {
            let d = grid[rr][cc];
            if d > 0 {
                mask &= !(1u16 << (d - 1));
            }
        }
    }
    mask
}

/// One candidate sample: the invariant feature buckets for candidate digit
/// `d` at cell (r, c) in `grid`, plus the label (d is the true digit).
pub struct Sample {
    /// n_cands(X), bucketed min(n, 9); callers only feed n >= 2.
    pub n_cands_bucket: u8,
    /// Hidden-single flag of d in X's row / col / box (0/1 each).
    pub hsb_row: u8,
    pub hsb_col: u8,
    pub hsb_box: u8,
    /// Fallback key: any hidden single (0/1) × min unit count clamped 1..=4.
    pub hsb_any: u8,
    pub min_cnt_bucket: u8,
    pub label: bool,
}

/// Extract samples for one MRV placement: one row per candidate digit.
pub fn placement_samples(p: &Placement) -> Vec<Sample> {
    let grid = &p.grid;
    let n_cands = p.cand_mask.count_ones();
    let mut out = Vec::with_capacity(n_cands as usize);
    let mut bits = p.cand_mask;
    while bits != 0 {
        let bit = bits.isolate_lowest_one();
        bits ^= bit;
        let d = bit.trailing_zeros() as u8 + 1;
        let cnt_row = cand_cell_count(grid, Unit::Row, p.row, p.col, d);
        let cnt_col = cand_cell_count(grid, Unit::Col, p.row, p.col, d);
        let cnt_box = cand_cell_count(grid, Unit::Box, p.row, p.col, d);
        let hsb_row = u8::from(cnt_row == 1);
        let hsb_col = u8::from(cnt_col == 1);
        let hsb_box = u8::from(cnt_box == 1);
        let min_cnt = cnt_row.min(cnt_col).min(cnt_box);
        out.push(Sample {
            n_cands_bucket: n_cands.clamp(2, 9) as u8,
            hsb_row,
            hsb_col,
            hsb_box,
            hsb_any: u8::from(hsb_row == 1 || hsb_col == 1 || hsb_box == 1),
            min_cnt_bucket: min_cnt.clamp(1, 4) as u8,
            label: d == p.digit,
        });
    }
    out.shrink_to_fit();
    out
}

// ── the table artifact ──────────────────────────────────────────────────

/// Per-bucket statistic: samples seen and hits (the candidate was the true
/// digit). The prior is P(true | bucket), Laplace-smoothed at use time.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct BucketStat {
    pub n: u32,
    pub hits: u32,
}

pub const CORE_BUCKETS: usize = 64;
pub const FALLBACK_BUCKETS: usize = 8;
/// A bucket with fewer samples abstains to its fallback / to uniform.
pub const MIN_BUCKET_N: u32 = 40;

fn core_index(n_cands_bucket: u8, hsb_row: u8, hsb_col: u8, hsb_box: u8) -> usize {
    let nc = (n_cands_bucket as usize).clamp(2, 9) - 2; // 0..8
    let hr = (hsb_row != 0) as usize;
    let hc = (hsb_col != 0) as usize;
    let hb = (hsb_box != 0) as usize;
    nc * 8 + hr * 4 + hc * 2 + hb
}

fn fallback_index(hsb_any: u8, min_cnt_bucket: u8) -> usize {
    let ha = (hsb_any != 0) as usize;
    let mc = (min_cnt_bucket as usize).clamp(1, 4) - 1;
    ha * 4 + mc
}

/// The mined prior: two-level bucket table over relabel-invariant features.
#[derive(Clone)]
pub struct PriorTable {
    pub core: [BucketStat; CORE_BUCKETS],
    pub fallback: [BucketStat; FALLBACK_BUCKETS],
}

impl PriorTable {
    pub fn empty() -> Self {
        Self {
            core: [BucketStat::default(); CORE_BUCKETS],
            fallback: [BucketStat::default(); FALLBACK_BUCKETS],
        }
    }

    /// Mine the table from a corpus slice (surviving placements only).
    pub fn mine(puzzles: &[(usize, Puzzle)]) -> Self {
        let mut t = Self::empty();
        for (_, p) in puzzles {
            let Some(path) = solve_recording(p) else {
                continue;
            };
            for placement in &path {
                if placement.cand_mask.count_ones() < 2 {
                    continue; // naked singles are not samples
                }
                for s in placement_samples(placement) {
                    let ci = core_index(s.n_cands_bucket, s.hsb_row, s.hsb_col, s.hsb_box);
                    t.core[ci].n += 1;
                    t.core[ci].hits += u32::from(s.label);
                    let fi = fallback_index(s.hsb_any, s.min_cnt_bucket);
                    t.fallback[fi].n += 1;
                    t.fallback[fi].hits += u32::from(s.label);
                }
            }
        }
        t
    }

    /// Canonical bytes: fixed-width little-endian over both tables in index
    /// order. Digest-stable across rebuilds (the weightsmith rebuild law).
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity((CORE_BUCKETS + FALLBACK_BUCKETS) * 8 + 8);
        out.extend_from_slice(&1u32.to_le_bytes()); // format version
        for b in self.core.iter().chain(self.fallback.iter()) {
            out.extend_from_slice(&b.n.to_le_bytes());
            out.extend_from_slice(&b.hits.to_le_bytes());
        }
        out
    }

    pub fn blake3(&self) -> [u8; 32] {
        let mut h = Hasher::new();
        h.update(&self.canonical_bytes());
        *h.finalize().as_bytes()
    }

    /// Smoothed P(true | core bucket), Laplace (hits+1)/(n+2).
    fn core_p(&self, idx: usize) -> f64 {
        let b = &self.core[idx];
        (b.hits as f64 + 1.0) / (b.n as f64 + 2.0)
    }

    fn fallback_p(&self, idx: usize) -> f64 {
        let b = &self.fallback[idx];
        (b.hits as f64 + 1.0) / (b.n as f64 + 2.0)
    }

    /// Prior of one candidate digit from its features: whether it is a hidden
    /// single of its row, column and box, and (read only when the core bucket
    /// is sparse) its smallest per-unit place count. `None` = abstain.
    pub fn candidate_prior(
        &self,
        n_cands: u32,
        hidden: [bool; 3],
        min_count: impl FnOnce() -> usize,
        floor_n: u32,
    ) -> Option<f64> {
        let [row, col, boxed] = hidden.map(u8::from);
        let core = core_index(n_cands.clamp(2, 9) as u8, row, col, boxed);
        if self.core[core].n >= floor_n {
            return Some(self.core_p(core));
        }
        let hidden_any = u8::from(hidden.contains(&true));
        let fallback = fallback_index(hidden_any, min_count().clamp(1, 4) as u8);
        (self.fallback[fallback].n >= floor_n).then(|| self.fallback_p(fallback))
    }

    /// Prior for one placement: returns p(d) for each candidate digit of the
    /// placement's mask, ascending digit order; None entries = abstain
    /// (both levels sparse) — the caller treats those as uniform. `floor_n`
    /// is the bucket floor (the v1 prereg used 40; the v2 arm lowers it to
    /// 15 — issue 1292).
    pub fn prior_probs_with_floor(&self, p: &Placement, floor_n: u32) -> Vec<Option<f64>> {
        let n_cands = p.cand_mask.count_ones();
        let grid = &p.grid;
        let mut bits = p.cand_mask;
        let mut out = Vec::with_capacity(n_cands as usize);
        while bits != 0 {
            let bit = bits.isolate_lowest_one();
            bits ^= bit;
            let d = bit.trailing_zeros() as u8 + 1;
            let cnt_row = cand_cell_count(grid, Unit::Row, p.row, p.col, d);
            let cnt_col = cand_cell_count(grid, Unit::Col, p.row, p.col, d);
            let cnt_box = cand_cell_count(grid, Unit::Box, p.row, p.col, d);
            let hsb_row = u8::from(cnt_row == 1);
            let hsb_col = u8::from(cnt_col == 1);
            let hsb_box = u8::from(cnt_box == 1);
            let pr = self.candidate_prior(
                n_cands,
                [hsb_row == 1, hsb_col == 1, hsb_box == 1],
                || cnt_row.min(cnt_col).min(cnt_box),
                floor_n,
            );
            out.push(pr);
        }
        out.shrink_to_fit();
        out
    }

    /// Prior for one placement: returns p(d) for each candidate digit of the
    /// placement's mask, ascending digit order; None entries = abstain
    /// (both levels sparse) — the caller treats those as uniform.
    pub fn prior_probs(&self, p: &Placement) -> Vec<Option<f64>> {
        self.prior_probs_with_floor(p, MIN_BUCKET_N)
    }
}

// ── the pre-registered gate ─────────────────────────────────────────────

/// The gate constants — pinned in the issue's T0-a pre-registration block
/// BEFORE any run (katgpt-rs Issue 1292, commit 3d63708ee).
pub const EFFECT_FLOOR_NATS: f64 = 0.02;
pub const Z95_ONE_SIDED: f64 = 1.645;
/// Prereg corpus shape: 48 bases (36 train / 12 held-out) × 3 relabel rounds.
pub const PREREG_BASES: usize = 48;
pub const PREREG_TRAIN_BASES: usize = 36;
pub const PREREG_RELABEL_ROUNDS: usize = 3;

#[derive(Debug)]
pub struct GateReport {
    pub placements: usize,
    pub abstain_rate: f64,
    pub mean_gain: f64,
    pub se_gain: f64,
    pub lcb95: f64,
    pub pass: bool,
    /// The whole-table shuffled control's LCB (must NOT pass).
    pub control_lcb95: f64,
    pub control_mean: f64,
    pub control_passes_gate: bool,
    /// Secondary rows (report-only): top-1 accuracy and the uniform baseline.
    pub top1: f64,
    pub uniform_top1: f64,
}

/// One frozen held-out read. `train` / `heldout` must be split by base.
pub fn run_gate(train: &[(usize, Puzzle)], heldout: &[(usize, Puzzle)]) -> Option<GateReport> {
    let table = PriorTable::mine(train);
    eval_table(&table, heldout)
}

/// Evaluate a table (real or control-shuffled) over held-out puzzles.
/// `floor_n` is the bucket floor (v1 arm 40; v2 arm 15).
pub fn eval_table_with_floor(
    table: &PriorTable,
    heldout: &[(usize, Puzzle)],
    floor_n: u32,
) -> Option<GateReport> {
    let mut gains: Vec<f64> = Vec::with_capacity(4096);
    let mut hits = 0usize;
    let mut uniform_hits = 0.0f64;
    let mut abstains = 0usize;
    let mut placements = 0usize;
    for (_, p) in heldout {
        let Some(path) = solve_recording(p) else {
            continue;
        };
        for placement in &path {
            let n = placement.cand_mask.count_ones();
            if n < 2 {
                continue;
            }
            placements += 1;
            let probs = table.prior_probs_with_floor(placement, floor_n);
            // Conditional normalization over the candidates with abstains as
            // uniform: p̃(d) ∝ p̂ or 1.0, floored at 1e-9.
            let mut sum = 0.0;
            for pr in &probs {
                sum += pr.unwrap_or(1.0 / n as f64);
            }
            if sum <= 1e-12 {
                continue;
            }
            // Walk candidates in ascending digit order aligned with `probs`.
            let mut idx = 0usize;
            let mut bits = placement.cand_mask;
            let abstain_here = probs.iter().all(|pr| pr.is_none());
            if abstain_here {
                abstains += 1;
            }
            let mut p_true = 0.0f64;
            let mut best_d_prob = -1.0f64;
            let mut best_is_true = false;
            while bits != 0 {
                let bit = bits.isolate_lowest_one();
                bits ^= bit;
                let d = bit.trailing_zeros() as u8 + 1;
                let raw = probs[idx].unwrap_or(1.0 / n as f64);
                let ptilde = (raw / sum).max(1e-9);
                let is_true = d == placement.digit;
                if is_true {
                    p_true = ptilde;
                }
                if raw > best_d_prob + 1e-12 {
                    best_d_prob = raw;
                    best_is_true = is_true;
                }
                idx += 1;
            }
            // Issue 1292 correction 4: the gain direction — log-loss gained
            // vs uniform. The prereg's pinned form (log(1/n) − log p̃) read
            // NEGATIVE for an informative prior and was indicted by its own
            // control (the shuffled table "passed" while a top1-0.573 vs
            // 0.50 prior failed); positive = beats uniform.
            gains.push(p_true.ln() - (1.0 / n as f64).ln());
            hits += usize::from(best_is_true);
            uniform_hits += 1.0 / n as f64;
        }
    }
    if placements == 0 || gains.len() != placements {
        return None;
    }
    let mean = gains.iter().sum::<f64>() / placements as f64;
    let var =
        gains.iter().map(|g| (g - mean) * (g - mean)).sum::<f64>() / (placements as f64 - 1.0);
    let se = var.sqrt() / (placements as f64).sqrt();
    let lcb = mean - Z95_ONE_SIDED * se;
    let report = GateReport {
        placements,
        abstain_rate: abstains as f64 / placements as f64,
        mean_gain: mean,
        se_gain: se,
        lcb95: lcb,
        pass: lcb > EFFECT_FLOOR_NATS,
        control_lcb95: 0.0,
        control_mean: 0.0,
        control_passes_gate: false,
        top1: hits as f64 / placements as f64,
        uniform_top1: uniform_hits / placements as f64,
    };
    Some(report)
}

/// Whole-table seeded shuffle (the control): permutes BOTH levels' bucket
/// values — same marginal histogram, destroyed bucket alignment. The issue's
/// own control wording ("permuted across cells/buckets"); strictly stronger
/// than core-only.
pub fn shuffled_control(table: &PriorTable) -> PriorTable {
    let mut rng = SplitMix64::new(0x1292_C0DE);
    let mut t = table.clone();
    permute_stats(&mut t.core, &mut rng);
    permute_stats(&mut t.fallback, &mut rng);
    t
}

fn permute_stats(stats: &mut [BucketStat], rng: &mut SplitMix64) {
    let vals: Vec<BucketStat> = stats.to_vec();
    for slot in stats.iter_mut() {
        *slot = vals[rng.below(vals.len())];
    }
}

/// The full T0-a cell: build the prereg corpus, mine, evaluate, run the
/// control. Returns (real report, control report, table digest).
pub fn run_t0a_cell() -> Option<(GateReport, GateReport, [u8; 32])> {
    let corpus = build_corpus(PREREG_BASES, PREREG_TRAIN_BASES, PREREG_RELABEL_ROUNDS);
    let mut train = Vec::with_capacity(PREREG_TRAIN_BASES * PREREG_RELABEL_ROUNDS);
    let mut heldout =
        Vec::with_capacity((PREREG_BASES - PREREG_TRAIN_BASES) * PREREG_RELABEL_ROUNDS);
    for (base, puzzle) in &corpus.puzzles {
        if *base < PREREG_TRAIN_BASES {
            train.push((*base, puzzle.clone()));
        } else {
            heldout.push((*base, puzzle.clone()));
        }
    }
    let table = PriorTable::mine(&train);
    let digest = table.blake3();
    let real = eval_table(&table, &heldout)?;
    let control = eval_table(&shuffled_control(&table), &heldout)?;
    Some((real, control, digest))
}

/// Evaluate a table (real or control-shuffled) over held-out puzzles at the
/// v1 arm's floor (MIN_BUCKET_N).
pub fn eval_table(table: &PriorTable, heldout: &[(usize, Puzzle)]) -> Option<GateReport> {
    eval_table_with_floor(table, heldout, MIN_BUCKET_N)
}

/// The v2 T0-a cell (issue 1292 v2 prereg, recorded before the run):
/// targeted punch-out corpus + quality gate + MIN_BUCKET_N 15 + 96 bases.
/// Everything else carries over from the v1 registration unchanged.
pub const V2_BASES: usize = 96;
pub const V2_TRAIN_BASES: usize = 48;
pub const V2_RELABEL_ROUNDS: usize = 3;
pub const V2_MIN_CLUES: usize = 30;
pub const V2_PUNCH_PASSES: usize = 3;
pub const V2_MIN_MRV: usize = 12;
pub const V2_MIN_BUCKET_N: u32 = 15;
pub const V2_BUDGET_S: f64 = 180.0;

pub fn run_t0a_v2_cell() -> Option<(GateReport, GateReport, [u8; 32], usize)> {
    let corpus = build_corpus_arm(
        V2_BASES,
        V2_TRAIN_BASES,
        V2_RELABEL_ROUNDS,
        V2_MIN_CLUES,
        V2_PUNCH_PASSES,
        Some(V2_MIN_MRV),
    );
    let mut train = Vec::with_capacity(V2_TRAIN_BASES * V2_RELABEL_ROUNDS);
    let mut heldout = Vec::with_capacity((V2_BASES - V2_TRAIN_BASES) * V2_RELABEL_ROUNDS);
    for (base, puzzle) in &corpus.puzzles {
        if *base < V2_TRAIN_BASES {
            train.push((*base, puzzle.clone()));
        } else {
            heldout.push((*base, puzzle.clone()));
        }
    }
    let table = PriorTable::mine(&train);
    let digest = table.blake3();
    let real = eval_table_with_floor(&table, &heldout, V2_MIN_BUCKET_N)?;
    let control = eval_table_with_floor(&shuffled_control(&table), &heldout, V2_MIN_BUCKET_N)?;
    let n_heldout = heldout.len();
    Some((real, control, digest, n_heldout))
}

/// The v3 T0-a cell (issue 1292 v3 prereg — the named resurrection lane):
/// the hard-punch-out corpus generator (hill-climb on solver guess-count).
/// EVERYTHING else carries over from v2 unchanged (96/48 bases × 3 relabels,
/// ≥12-MRV per-base quality floor, MIN_BUCKET_N 15, the 0.02-nat bar, the
/// whole-table control, determinism ×2).
pub const V3_MIN_CLUES: usize = 24;
pub const V3_PROBE_BASES: usize = 10;
/// The probe's pre-flight bar (the CORRECTED instrument, recorded in the
/// issue BEFORE any gate read): the 10 probe bases must build through the
/// REGISTERED posture CODE PATH ITSELF (`build_corpus_hard` — the quality
/// gate + its fresh-complete-grid-per-attempt regeneration); any base
/// exhausting the attempt budget panics loud and refuses the lane, no gate
/// read. The raw single-draw rate is a report row only: the raw hill-climb
/// clears the MRV floor on a fraction of draws, and the regeneration loop
/// (the v2-carried corpus machinery) is what makes the posture reachable.
pub const V3_BUDGET_S: f64 = 900.0;

/// The calibration probe's difficulty row (report-only — it tunes nothing;
/// every parameter is already pinned).
#[derive(Clone, Copy, Debug)]
pub struct HardProbeRow {
    pub bases: usize,
    /// Bases that cleared the MRV floor on their FIRST raw draw (report row).
    pub raw_over_floor: usize,
    /// Mean raw-draw MRV (report row).
    pub raw_mean_mrv: f64,
    /// MRV of the posture-BUILT bases (every one cleared the floor).
    pub built_min_mrv: usize,
    pub built_mean_mrv: f64,
    pub built_mean_clues: f64,
    pub wall_s: f64,
}

/// The named probe stage (the corrected instrument): the reachability half
/// calls the REGISTERED posture verbatim (`build_corpus_hard` — the second
/// correction; a hand-replicated attempt loop diverged from the posture by
/// pinning one complete grid per probe base, where the posture draws a fresh
/// grid every attempt), and the raw half reports one un-gated draw per base.
/// Never touches the gate. `Err` = the posture build panicked unreachable
/// (converted from the loud panic; the full corpus build would die at the
/// same gate).
pub fn probe_hard_generator(
    bases: usize,
    min_clues: usize,
    min_mrv: usize,
) -> Result<HardProbeRow, String> {
    let t0 = Instant::now();
    // The raw report row: one un-gated hill-climb draw per probe base (own
    // stream — the posture builder seeds itself).
    let mut rng = SplitMix64::new(0x1292_0000_0000_00BE);
    let mut raw_mrvs = Vec::with_capacity(bases);
    for _ in 0..bases {
        let complete = complete_grid(&mut rng).expect("complete grid always exists");
        let candidate = punch_out_hard(&complete, &mut rng, min_clues);
        raw_mrvs.push(mrv_guess_count(&candidate));
    }
    // The reachability half: the registered posture, verbatim.
    let built =
        std::panic::catch_unwind(|| build_corpus_hard(bases, bases, 1, min_clues, Some(min_mrv)))
            .map_err(|_| {
            format!(
                "v3 pre-flight refusal: a probe base exhausted its regeneration budget without \
             clearing the >= {min_mrv} MRV floor — the posture is unreachable, NO gate read"
            )
        })?;
    let mut built_mrvs = Vec::with_capacity(bases);
    let mut built_clues = Vec::with_capacity(bases);
    for (_, p) in &built.puzzles {
        built_mrvs.push(mrv_guess_count(p));
        let mut clues_n = 0usize;
        for row in &p.clues {
            for &d in row {
                clues_n += usize::from(d != 0);
            }
        }
        built_clues.push(clues_n);
    }
    let wall = t0.elapsed().as_secs_f64();
    let n = bases.max(1);
    Ok(HardProbeRow {
        bases,
        raw_over_floor: raw_mrvs.iter().filter(|&&m| m >= min_mrv).count(),
        raw_mean_mrv: raw_mrvs.iter().sum::<usize>() as f64 / n as f64,
        built_min_mrv: built_mrvs.iter().copied().min().unwrap_or(0),
        built_mean_mrv: built_mrvs.iter().sum::<usize>() as f64 / n as f64,
        built_mean_clues: built_clues.iter().sum::<usize>() as f64 / n as f64,
        wall_s: wall,
    })
}

/// BLAKE3 over the corpus in order (base id + clue bytes + solution bytes) —
/// the rebuild ×2 pin.
pub fn corpus_digest(corpus: &Corpus) -> [u8; 32] {
    let mut h = Hasher::new();
    for (base, p) in &corpus.puzzles {
        h.update(&(*base as u32).to_le_bytes());
        for grid in [&p.clues, &p.solution] {
            for row in grid {
                for &d in row {
                    h.update(&[d]);
                }
            }
        }
    }
    *h.finalize().as_bytes()
}

/// The full v3 cell: probe (pre-flight) → corpus (×2 rebuild pin) → split →
/// mine (×2) → ONE frozen held-out read + the whole-table control. Typed
/// Err = the named pre-flight/budget refusals; a corpus-quality-gate panic
/// is the loud unreachable-corpus refusal (the v2 shape).
pub fn run_t0a_v3_cell() -> Result<(GateReport, GateReport, [u8; 32], usize, HardProbeRow), String>
{
    let t0 = Instant::now();
    let probe = probe_hard_generator(V3_PROBE_BASES, V3_MIN_CLUES, V2_MIN_MRV)?;
    let corpus = build_corpus_hard(
        V2_BASES,
        V2_TRAIN_BASES,
        V2_RELABEL_ROUNDS,
        V3_MIN_CLUES,
        Some(V2_MIN_MRV),
    );
    let corpus2 = build_corpus_hard(
        V2_BASES,
        V2_TRAIN_BASES,
        V2_RELABEL_ROUNDS,
        V3_MIN_CLUES,
        Some(V2_MIN_MRV),
    );
    let cd1 = corpus_digest(&corpus);
    let cd2 = corpus_digest(&corpus2);
    if cd1 != cd2 {
        return Err("v3 corpus rebuild ×2 diverged".to_string());
    }
    let mut train = Vec::with_capacity(V2_TRAIN_BASES * V2_RELABEL_ROUNDS);
    let mut heldout = Vec::with_capacity((V2_BASES - V2_TRAIN_BASES) * V2_RELABEL_ROUNDS);
    for (base, puzzle) in &corpus.puzzles {
        if *base < V2_TRAIN_BASES {
            train.push((*base, puzzle.clone()));
        } else {
            heldout.push((*base, puzzle.clone()));
        }
    }
    let table = PriorTable::mine(&train);
    let table2 = PriorTable::mine(&train);
    if table.blake3() != table2.blake3() {
        return Err("v3 table rebuild ×2 diverged".to_string());
    }
    let digest = table.blake3();
    let real =
        eval_table_with_floor(&table, &heldout, V2_MIN_BUCKET_N).ok_or("v3 held-out eval empty")?;
    let control = eval_table_with_floor(&shuffled_control(&table), &heldout, V2_MIN_BUCKET_N)
        .ok_or("v3 control eval empty")?;
    let n_heldout = heldout.len();
    let wall = t0.elapsed().as_secs_f64();
    if wall > V3_BUDGET_S {
        return Err(format!(
            "v3 budget bust: {wall:.1}s > {V3_BUDGET_S} s — the read is invalid by the prereg"
        ));
    }
    Ok((real, control, digest, n_heldout, probe))
}

/// The T0-b AUTHORED arm (issue 1292): the knowledge-authored prior written
/// directly into the SAME table shape the miner fills. Rule of record
/// (authored, never mined, never tuned): a candidate d carrying a
/// hidden-single flag in ANY unit of its cell is PROVABLY the cell's digit
/// (unit U must contain d; only this cell in U admits d) — its bucket reads
/// 990/1000 (a conservative certainty statement). Every other bucket reads
/// exactly its unconditional rate (P = 1/n_cands) — post-normalization those
/// placements score exactly uniform, so the arm's ENTIRE gain comes from
/// the hidden-single deduction. Relabel-invariant by construction (the rule
/// reads flags/counts only).
pub fn authored_prior_table() -> PriorTable {
    let mut t = PriorTable::empty();
    // n = 1000 everywhere: a uniform confidence statement; the core level
    // never abstains (1000 ≥ MIN_BUCKET_N).
    const N: u32 = 1000;
    const FORCED_HITS: u32 = 990;
    for nc in 0..8usize {
        let n_cands = (nc + 2) as f64;
        for hr in 0..2usize {
            for hc in 0..2usize {
                for hb in 0..2usize {
                    let idx = nc * 8 + hr * 4 + hc * 2 + hb;
                    let hits = if hr + hc + hb > 0 {
                        FORCED_HITS
                    } else {
                        ((N as f64) / n_cands) as u32
                    };
                    t.core[idx] = BucketStat { n: N, hits };
                }
            }
        }
    }
    for ha in 0..2usize {
        for mc in 0..4usize {
            let idx = ha * 4 + mc;
            let hits = if ha == 1 { FORCED_HITS } else { N / 3 }; // fallback: inert (core never abstains), filled with the same rule shape
            t.fallback[idx] = BucketStat { n: N, hits };
        }
    }
    t
}

/// The T0-b cell: the AUTHORED table over the SAME corpus and split as the
/// v3 mined cell, ONE frozen held-out read + the whole-table control at the
/// same floor. The proposer-comparison ledger row (671 F2).
pub fn run_t0b_cell() -> Option<(GateReport, GateReport, [u8; 32], usize)> {
    let corpus = build_corpus_hard(
        V2_BASES,
        V2_TRAIN_BASES,
        V2_RELABEL_ROUNDS,
        V3_MIN_CLUES,
        Some(V2_MIN_MRV),
    );
    let mut heldout = Vec::with_capacity((V2_BASES - V2_TRAIN_BASES) * V2_RELABEL_ROUNDS);
    for (base, puzzle) in &corpus.puzzles {
        if *base >= V2_TRAIN_BASES {
            heldout.push((*base, puzzle.clone()));
        }
    }
    let table = authored_prior_table();
    let table2 = authored_prior_table();
    if table.blake3() != table2.blake3() {
        return None; // authored rebuild ×2 must be trivially identical
    }
    let digest = table.blake3();
    let real = eval_table_with_floor(&table, &heldout, V2_MIN_BUCKET_N)?;
    let control = eval_table_with_floor(&shuffled_control(&table), &heldout, V2_MIN_BUCKET_N)?;
    let n_heldout = heldout.len();
    Some((real, control, digest, n_heldout))
}

// ── tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy::Sudoku9x9;

    /// The engine parity pin: solve_fast and the recording solver must agree
    /// on solvability and final grids (the miner must not drift from the
    /// teacher it mines).
    #[test]
    fn recording_solver_matches_solve_fast() {
        // A known puzzle (row-major Inkala is in the pruner tests; use a
        // classic here to keep the module self-contained).
        let clues = [
            [5, 3, 0, 0, 7, 0, 0, 0, 0],
            [6, 0, 0, 1, 9, 5, 0, 0, 0],
            [0, 9, 8, 0, 0, 0, 0, 6, 0],
            [8, 0, 0, 0, 6, 0, 0, 0, 3],
            [4, 0, 0, 8, 0, 3, 0, 0, 1],
            [7, 0, 0, 0, 2, 0, 0, 0, 6],
            [0, 6, 0, 0, 0, 0, 2, 8, 0],
            [0, 0, 0, 4, 1, 9, 0, 0, 5],
            [0, 0, 0, 0, 8, 0, 0, 7, 9],
        ];
        let mut fast = Sudoku9x9::new(clues);
        let (solved, _steps) = fast.solve_fast();
        assert!(solved);
        let solution = fast.grid;
        let puzzle = Puzzle { clues, solution };
        let path = solve_recording(&puzzle).expect("recording solve");
        // Replay the surviving path onto the clues: must land on the solution.
        let mut replay = clues;
        for pl in &path {
            let adm = candidate_masks_cell(&replay, pl.row, pl.col);
            assert_ne!(
                adm & (1 << (pl.digit - 1)),
                0,
                "surviving placement must have been admissible at its state (r{} c{} d{})",
                pl.row,
                pl.col,
                pl.digit
            );
            replay[pl.row][pl.col] = pl.digit;
        }
        assert_eq!(replay, solution, "surviving path must rebuild the solution");
    }

    /// Determinism: the mined table rebuilds byte-identical (BLAKE3 ×2).
    #[test]
    fn table_rebuild_is_deterministic() {
        let corpus = build_corpus(6, 4, 3);
        let train: Vec<(usize, Puzzle)> = corpus
            .puzzles
            .iter()
            .filter(|(base, _)| *base < corpus.n_train_bases)
            .cloned()
            .collect();
        let d1 = PriorTable::mine(&train).blake3();
        let d2 = PriorTable::mine(&train).blake3();
        assert_eq!(d1, d2, "rebuild ×2 must be byte-identical");
    }

    /// Relabel invariance: mining the SAME base puzzles under a different
    /// relabel round must produce an IDENTICAL table (features are
    /// state-functions; digit identity never enters).
    #[test]
    fn table_is_relabel_invariant() {
        // Build one base, then two different relabels of it; mine each
        // single-puzzle corpus; the tables must match (both levels).
        let mut rng = SplitMix64::new(99);
        let complete = complete_grid(&mut rng).expect("complete grid");
        let base = punch_out(&complete, &mut rng, 26, 1);
        let mut perm_a = [1u8, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut prng = SplitMix64::new(7);
        prng.shuffle(&mut perm_a);
        let mut perm_b = [1u8, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut prng2 = SplitMix64::new(12345);
        prng2.shuffle(&mut perm_b);
        let pa = relabel(&base, &perm_a);
        let pb = relabel(&base, &perm_b);
        let t_a = PriorTable::mine(&[(0, pa)]);
        let t_b = PriorTable::mine(&[(0, pb)]);
        assert_eq!(t_a.blake3(), t_b.blake3(), "relabel-invariant mining");
    }
}
