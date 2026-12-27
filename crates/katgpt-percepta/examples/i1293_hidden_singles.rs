//! Issue 1293 T1 — is `solve_fast` faster with hidden-single propagation?
//! The bars and the statistic were registered in the issue before the first
//! timed run. `--check` verifies answers and node counts without timing.

use katgpt_percepta::legacy::Sudoku9x9;
use katgpt_percepta::sudoku_prior::{
    V2_BASES, V2_MIN_MRV, V2_RELABEL_ROUNDS, V2_TRAIN_BASES, V3_MIN_CLUES, build_corpus_arm,
    build_corpus_hard_bounded,
};
use katgpt_percepta::sudoku_prior_search::{BranchOrder, SearchArm, solve_with_arm};
use std::hint::black_box;
use std::time::Instant;

type Grid = [[u8; 9]; 9];
type Solver = fn(&Grid) -> (Grid, usize);

const EASY_CLUES: usize = 36;
const ROUNDS: usize = 201;
const MIN_BATCH_US: f64 = 2_000.0;

fn current(clues: &Grid) -> (Grid, usize) {
    let mut board = Sudoku9x9::new(*clues);
    let (solved, nodes) = board.solve_fast();
    assert!(solved);
    (board.grid, nodes)
}

fn arm(clues: &Grid, hidden_singles: bool) -> (Grid, usize) {
    let mut grid = *clues;
    let arm = SearchArm {
        order: BranchOrder::Natural,
        hidden_singles,
    };
    let (solved, nodes) = solve_with_arm(&mut grid, arm);
    assert!(solved);
    (grid, nodes)
}

fn harness_only(clues: &Grid) -> (Grid, usize) {
    arm(clues, false)
}

fn hidden(clues: &Grid) -> (Grid, usize) {
    arm(clues, true)
}

fn batch_us(solver: Solver, set: &[Grid], repeats: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..repeats {
        for clues in set {
            black_box(solver(black_box(clues)));
        }
    }
    start.elapsed().as_secs_f64() * 1e6
}

/// Median paired ratio with its distribution-free 95% interval (binomial
/// order statistics), plus the baseline's median time per puzzle.
fn paired_ratio(challenger: Solver, set: &[Grid]) -> (f64, f64, f64, f64) {
    batch_us(current, set, 3);
    let once = batch_us(current, set, 3) / 3.0;
    let repeats = (MIN_BATCH_US / once).ceil().max(1.0) as usize;
    let mut ratios = Vec::with_capacity(ROUNDS);
    let mut baseline = Vec::with_capacity(ROUNDS);
    for round in 0..ROUNDS {
        let (old, new) = if round % 2 == 0 {
            let old = batch_us(current, set, repeats);
            (old, batch_us(challenger, set, repeats))
        } else {
            let new = batch_us(challenger, set, repeats);
            (batch_us(current, set, repeats), new)
        };
        ratios.push(new / old);
        baseline.push(old / (repeats * set.len()) as f64);
    }
    ratios.sort_by(f64::total_cmp);
    baseline.sort_by(f64::total_cmp);
    let middle = ROUNDS / 2;
    let half_width = (1.96 * (ROUNDS as f64).sqrt() / 2.0).ceil() as usize;
    (
        ratios[middle],
        ratios[middle - half_width],
        ratios[middle + half_width],
        baseline[middle],
    )
}

fn main() {
    let hard: Vec<Grid> = build_corpus_hard_bounded(
        2 * V2_BASES,
        V2_TRAIN_BASES,
        V2_RELABEL_ROUNDS,
        V3_MIN_CLUES,
        Some(V2_MIN_MRV),
        1024,
    )
    .puzzles
    .split_off(V2_BASES * V2_RELABEL_ROUNDS)
    .into_iter()
    .map(|(_, puzzle)| puzzle.clues)
    .collect();
    let clues_36: Vec<Grid> = build_corpus_arm(288, 288, 1, EASY_CLUES, 1, None)
        .puzzles
        .into_iter()
        .map(|(_, puzzle)| puzzle.clues)
        .collect();
    let easy: Vec<Grid> = clues_36
        .iter()
        .copied()
        .filter(|clues| current(clues).1 == 1)
        .collect();
    let sets = [
        ("inkala", vec![Sudoku9x9::arto_inkala().grid], 1.0),
        ("hard", hard, 1.0),
        ("easy", easy, 1.05),
        ("clues_36", clues_36, f64::INFINITY),
    ];

    for (name, set, _) in &sets {
        let nodes = |solver: Solver| set.iter().map(|clues| solver(clues).1).sum::<usize>();
        for clues in set {
            assert_eq!(current(clues).0, hidden(clues).0);
        }
        println!(
            "{name}: puzzles={} nodes current={} hidden={}",
            set.len(),
            nodes(current),
            nodes(hidden)
        );
    }
    if std::env::args().any(|arg| arg == "--check") {
        return;
    }
    for (name, set, bar) in &sets {
        for (arm, solver) in [
            ("control", current as Solver),
            ("harness", harness_only),
            ("hidden", hidden),
        ] {
            let (ratio, low, high, baseline) = paired_ratio(solver, set);
            let verdict = match (arm, bar.is_finite()) {
                ("hidden", true) if high < *bar => " PASS",
                ("hidden", true) => " FAIL",
                _ => "",
            };
            println!(
                "{name} {arm}: ratio={ratio:.3} ci95=[{low:.3}, {high:.3}] baseline_us={baseline:.2}{verdict}"
            );
        }
    }
}
