//! `Sudoku9x9::solve_fast` with the branch order opened up (Issue 1292 T2):
//! the instrument that measures what a prior table is worth in search nodes.
//!
//! Everything except the order the MRV cell's candidates are tried in (and,
//! for the comparator, one extra propagation rule) is `solve_fast` verbatim;
//! `natural_order_is_solve_fast` pins that.

use crate::sudoku_prior::PriorTable;

type Grid = [[u8; 9]; 9];
type Masks = [[u16; 9]; 9];

#[derive(Clone, Copy)]
pub enum BranchOrder<'a> {
    /// Ascending digit, what `solve_fast` does.
    Natural,
    /// Descending prior; an abstaining bucket counts as `1/n`, ties ascend.
    Prior { table: &'a PriorTable, floor_n: u32 },
}

#[derive(Clone, Copy)]
pub struct SearchArm<'a> {
    pub order: BranchOrder<'a>,
    /// Also fill hidden singles before branching: the deduction itself,
    /// where a prior only hints at it.
    pub hidden_singles: bool,
}

/// Solves `grid` in place; returns `(solved, nodes)` with `solve_fast`'s
/// step count as `nodes`.
pub fn solve_with_arm(grid: &mut Grid, arm: SearchArm<'_>) -> (bool, usize) {
    let mut cands = [[0u16; 9]; 9];
    for (cand_row, grid_row) in cands.iter_mut().zip(grid.iter()) {
        for (cand, &digit) in cand_row.iter_mut().zip(grid_row) {
            *cand = if digit == 0 { 0b111_111_111 } else { 0 };
        }
    }
    for (r, row) in grid.iter().enumerate() {
        for (c, &digit) in row.iter().enumerate() {
            if digit > 0 {
                eliminate(&mut cands, r, c, digit);
            }
        }
    }
    let mut nodes = 0;
    let solved = search(grid, &mut cands, arm, &mut nodes);
    (solved, nodes)
}

fn eliminate(cands: &mut Masks, row: usize, col: usize, digit: u8) {
    let keep = !(1u16 << (digit - 1));
    for cell in &mut cands[row] {
        *cell &= keep;
    }
    for cand_row in cands.iter_mut() {
        cand_row[col] &= keep;
    }
    let (box_r, box_c) = (row / 3 * 3, col / 3 * 3);
    for cand_row in &mut cands[box_r..box_r + 3] {
        for cell in &mut cand_row[box_c..box_c + 3] {
            *cell &= keep;
        }
    }
}

/// The nine cells of a unit: 0 = row, 1 = column, 2 = box.
fn unit_cell(unit: usize, r: usize, c: usize, i: usize) -> (usize, usize) {
    match unit {
        0 => (r, i),
        1 => (i, c),
        _ => (r / 3 * 3 + i / 3, c / 3 * 3 + i % 3),
    }
}

/// Digits that are a candidate in exactly one empty cell of the unit.
fn single_place_digits(grid: &Grid, cands: &Masks, unit: usize, r: usize, c: usize) -> u16 {
    let (mut once, mut twice) = (0u16, 0u16);
    for i in 0..9 {
        let (rr, cc) = unit_cell(unit, r, c, i);
        if grid[rr][cc] == 0 {
            twice |= once & cands[rr][cc];
            once |= cands[rr][cc];
        }
    }
    once & !twice
}

/// Candidates of the cell in the order the prior tries them.
fn prior_order(
    grid: &Grid,
    cands: &Masks,
    (r, c): (usize, usize),
    table: &PriorTable,
    floor_n: u32,
) -> ([u8; 9], usize) {
    let mask = cands[r][c];
    let n_cands = mask.count_ones();
    let hidden = [0, 1, 2].map(|unit| single_place_digits(grid, cands, unit, r, c));
    let mut scored = [(0.0f64, 0u8); 9];
    let mut len = 0;
    let mut bits = mask;
    while bits != 0 {
        let bit = bits.isolate_lowest_one();
        bits ^= bit;
        let min_count = || {
            (0..3)
                .map(|unit| {
                    (0..9)
                        .filter(|&i| {
                            let (rr, cc) = unit_cell(unit, r, c, i);
                            grid[rr][cc] == 0 && cands[rr][cc] & bit != 0
                        })
                        .count()
                })
                .min()
                .unwrap_or(0)
        };
        let prior = table
            .candidate_prior(n_cands, hidden.map(|h| h & bit != 0), min_count, floor_n)
            .unwrap_or(1.0 / f64::from(n_cands));
        scored[len] = (prior, bit.trailing_zeros() as u8 + 1);
        len += 1;
    }
    scored[..len].sort_by(|a, b| b.0.total_cmp(&a.0));
    (scored.map(|(_, digit)| digit), len)
}

/// Fills every cell the propagation rules force; `false` on a dead cell.
fn propagate(grid: &mut Grid, cands: &mut Masks, hidden_singles: bool) -> bool {
    loop {
        let mut filled = false;
        for r in 0..9 {
            for c in 0..9 {
                if grid[r][c] != 0 {
                    continue;
                }
                let mask = cands[r][c];
                if mask == 0 {
                    return false;
                }
                if mask.is_power_of_two() {
                    let digit = mask.trailing_zeros() as u8 + 1;
                    grid[r][c] = digit;
                    eliminate(cands, r, c, digit);
                    filled = true;
                }
            }
        }
        if filled {
            continue;
        }
        if hidden_singles && fill_hidden_single(grid, cands) {
            continue;
        }
        return true;
    }
}

fn fill_hidden_single(grid: &mut Grid, cands: &mut Masks) -> bool {
    for r in 0..9 {
        for c in 0..9 {
            if grid[r][c] != 0 {
                continue;
            }
            let forced = cands[r][c]
                & [0, 1, 2]
                    .map(|unit| single_place_digits(grid, cands, unit, r, c))
                    .iter()
                    .fold(0, |all, digits| all | digits);
            if forced != 0 {
                // Two forced digits is a contradiction; filling one leaves
                // the other without a place, which the search then refutes.
                let digit = forced.trailing_zeros() as u8 + 1;
                grid[r][c] = digit;
                eliminate(cands, r, c, digit);
                return true;
            }
        }
    }
    false
}

fn search(grid: &mut Grid, cands: &mut Masks, arm: SearchArm<'_>, nodes: &mut usize) -> bool {
    *nodes += 1;
    if !propagate(grid, cands, arm.hidden_singles) {
        return false;
    }
    let mut best: Option<(usize, usize, u32)> = None;
    for r in 0..9 {
        for c in 0..9 {
            if grid[r][c] != 0 {
                continue;
            }
            let n = cands[r][c].count_ones();
            if n == 0 {
                return false;
            }
            if best.is_none_or(|(_, _, fewest)| n < fewest) {
                best = Some((r, c, n));
                if n == 2 {
                    break; // `solve_fast` leaves the row here, not the grid
                }
            }
        }
    }
    let Some((r, c, _)) = best else {
        return true;
    };
    let (digits, len) = match arm.order {
        BranchOrder::Natural => {
            let mut digits = [0u8; 9];
            let mut len = 0;
            for digit in 1..=9u8 {
                if cands[r][c] & (1 << (digit - 1)) != 0 {
                    digits[len] = digit;
                    len += 1;
                }
            }
            (digits, len)
        }
        BranchOrder::Prior { table, floor_n } => prior_order(grid, cands, (r, c), table, floor_n),
    };
    for &digit in &digits[..len] {
        let (cands_before, grid_before) = (*cands, *grid);
        grid[r][c] = digit;
        eliminate(cands, r, c, digit);
        if search(grid, cands, arm, nodes) {
            return true;
        }
        *cands = cands_before;
        *grid = grid_before;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::legacy::Sudoku9x9;
    use crate::sudoku_prior::{
        V2_MIN_BUCKET_N, V3_MIN_CLUES, authored_prior_table, build_corpus_arm, build_corpus_hard,
        solve_recording,
    };

    #[test]
    fn natural_order_is_solve_fast() {
        let corpus = build_corpus_hard(6, 6, 3, V3_MIN_CLUES, None);
        for (_, puzzle) in &corpus.puzzles {
            let mut fast = Sudoku9x9::new(puzzle.clues);
            let (solved, steps) = fast.solve_fast();
            let mut grid = puzzle.clues;
            let arm = SearchArm {
                order: BranchOrder::Natural,
                hidden_singles: false,
            };
            assert_eq!(solve_with_arm(&mut grid, arm), (solved, steps));
            assert_eq!(grid, fast.grid);
        }
    }

    /// Unique solutions, so filling a wrong digit cannot go unnoticed; and
    /// boards that naked singles finish must cost no extra node.
    #[test]
    fn hidden_single_solver_agrees_with_solve_fast() {
        let mut fewer = 0;
        for corpus in [
            build_corpus_hard(6, 6, 3, V3_MIN_CLUES, None),
            build_corpus_arm(48, 48, 1, 36, 1, None),
        ] {
            for (_, puzzle) in &corpus.puzzles {
                let mut fast = Sudoku9x9::new(puzzle.clues);
                let mut hidden = Sudoku9x9::new(puzzle.clues);
                let (_, fast_nodes) = fast.solve_fast();
                let (solved, hidden_nodes) = hidden.solve_fast_hidden();
                assert!(solved);
                assert_eq!(hidden.grid, puzzle.solution);
                assert!(fast_nodes > 1 || hidden_nodes == 1);
                fewer += usize::from(hidden_nodes < fast_nodes);
            }
        }
        assert!(fewer > 0);

        let mut unsolvable = [[0u8; 9]; 9];
        unsolvable[0] = [1, 2, 3, 4, 5, 6, 7, 8, 0];
        unsolvable[1][8] = 9;
        assert!(!Sudoku9x9::new(unsolvable).solve_fast_hidden().0);
    }

    #[test]
    fn every_arm_reaches_the_unique_solution() {
        let table = authored_prior_table();
        let corpus = build_corpus_hard(6, 6, 1, V3_MIN_CLUES, None);
        for (_, puzzle) in &corpus.puzzles {
            for hidden_singles in [false, true] {
                let arm = SearchArm {
                    order: BranchOrder::Prior {
                        table: &table,
                        floor_n: V2_MIN_BUCKET_N,
                    },
                    hidden_singles,
                };
                let mut grid = puzzle.clues;
                assert!(solve_with_arm(&mut grid, arm).0);
                assert_eq!(grid, puzzle.solution);
            }
        }
    }

    /// The search reads its features off the live candidate masks; the gate
    /// of record read them off grid snapshots. Same order, or T2 would be
    /// testing another table.
    #[test]
    fn prior_order_matches_the_gate_reader() {
        let corpus = build_corpus_hard(8, 8, 1, V3_MIN_CLUES, None);
        let mined = PriorTable::mine(&corpus.puzzles);
        for table in [&mined, &authored_prior_table()] {
            for floor_n in [1, V2_MIN_BUCKET_N, u32::MAX] {
                for (_, puzzle) in &corpus.puzzles {
                    for placement in solve_recording(puzzle).unwrap() {
                        let n = placement.cand_mask.count_ones();
                        if n < 2 {
                            continue;
                        }
                        let mut cands = [[0b111_111_111u16; 9]; 9];
                        for (r, row) in placement.grid.iter().enumerate() {
                            for (c, &digit) in row.iter().enumerate() {
                                if digit > 0 {
                                    eliminate(&mut cands, r, c, digit);
                                }
                            }
                        }
                        let mut expected: Vec<(f64, u8)> = (1..=9u8)
                            .filter(|digit| placement.cand_mask & (1 << (digit - 1)) != 0)
                            .zip(table.prior_probs_with_floor(&placement, floor_n))
                            .map(|(digit, prior)| (prior.unwrap_or(1.0 / f64::from(n)), digit))
                            .collect();
                        expected.sort_by(|a, b| b.0.total_cmp(&a.0));
                        let cell = (placement.row, placement.col);
                        let (digits, len) =
                            prior_order(&placement.grid, &cands, cell, table, floor_n);
                        let expected: Vec<u8> = expected.iter().map(|&(_, d)| d).collect();
                        assert_eq!(&digits[..len], &expected[..]);
                    }
                }
            }
        }
    }
}
