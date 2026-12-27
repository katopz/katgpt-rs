//! Issue 1292 T2 — does a prior-ordered search beat `solve_fast` in nodes?
//! The design was registered in the issue (commit `4af3177b8`) before this
//! file existed; the numbers below are read once and never retuned.

use katgpt_percepta::legacy::Sudoku9x9;
use katgpt_percepta::sudoku_prior::{
    Corpus, PriorTable, Puzzle, V2_BASES, V2_MIN_BUCKET_N, V2_MIN_MRV, V2_RELABEL_ROUNDS,
    V2_TRAIN_BASES, V3_MIN_CLUES, authored_prior_table, build_corpus_hard_bounded, corpus_digest,
    shuffled_control,
};
use katgpt_percepta::sudoku_prior_search::{BranchOrder, SearchArm, solve_with_arm};
use std::time::Instant;

const T2_BASES: usize = 192;
const T2_MAX_BASE_ATTEMPTS: usize = 1024;
const T95_ONE_SIDED_DF95: f64 = 1.661;

fn baseline_nodes(puzzle: &Puzzle) -> usize {
    let (solved, nodes) = Sudoku9x9::new(puzzle.clues).solve_fast();
    assert!(solved);
    nodes
}

fn arm_nodes(puzzle: &Puzzle, arm: SearchArm<'_>) -> usize {
    let mut grid = puzzle.clues;
    let (solved, nodes) = solve_with_arm(&mut grid, arm);
    assert!(solved);
    assert_eq!(grid, puzzle.solution);
    nodes
}

struct Read {
    mean: f64,
    lcb95: f64,
    total_nodes: usize,
}

/// Mean over bases of the per-base mean `ln(baseline / arm)`.
fn read(test: &[(usize, Puzzle)], baseline: &[usize], arm: SearchArm<'_>) -> Read {
    let nodes: Vec<usize> = test.iter().map(|(_, p)| arm_nodes(p, arm)).collect();
    let gains: Vec<f64> = nodes
        .chunks(V2_RELABEL_ROUNDS)
        .zip(baseline.chunks(V2_RELABEL_ROUNDS))
        .map(|(arm, base)| {
            arm.iter()
                .zip(base)
                .map(|(&a, &b)| (b as f64 / a as f64).ln())
                .sum::<f64>()
                / arm.len() as f64
        })
        .collect();
    let n = gains.len() as f64;
    assert_eq!(gains.len(), T2_BASES - V2_BASES);
    let mean = gains.iter().sum::<f64>() / n;
    let variance = gains.iter().map(|g| (g - mean).powi(2)).sum::<f64>() / (n - 1.0);
    Read {
        mean,
        lcb95: mean - T95_ONE_SIDED_DF95 * (variance / n).sqrt(),
        total_nodes: nodes.iter().sum(),
    }
}

#[test]
fn t2_cell_of_record() {
    let corpus = build_corpus_hard_bounded(
        T2_BASES,
        V2_TRAIN_BASES,
        V2_RELABEL_ROUNDS,
        V3_MIN_CLUES,
        Some(V2_MIN_MRV),
        T2_MAX_BASE_ATTEMPTS,
    );
    let (v3, test) = corpus.puzzles.split_at(V2_BASES * V2_RELABEL_ROUNDS);
    let v3 = Corpus {
        puzzles: v3.to_vec(),
        n_train_bases: V2_TRAIN_BASES,
        n_bases: V2_BASES,
    };
    assert_eq!(
        corpus_digest(&v3)[..8],
        [0x1d, 0x21, 0x8c, 0x19, 0xf6, 0xf7, 0x2f, 0xae],
        "the first bases must be T0's corpus (digest taken from a V2_BASES build)"
    );
    let mined = PriorTable::mine(&v3.puzzles[..V2_TRAIN_BASES * V2_RELABEL_ROUNDS]);
    let authored = authored_prior_table();
    assert_eq!(mined.blake3()[..4], [0xd2, 0x3f, 0x31, 0x78]);
    assert_eq!(authored.blake3()[..4], [0x7b, 0x8b, 0x78, 0x6c]);
    let shuffled = shuffled_control(&mined);

    let by_prior = |table| SearchArm {
        order: BranchOrder::Prior {
            table,
            floor_n: V2_MIN_BUCKET_N,
        },
        hidden_singles: false,
    };
    let deduction = SearchArm {
        order: BranchOrder::Natural,
        hidden_singles: true,
    };
    let baseline: Vec<usize> = test.iter().map(|(_, p)| baseline_nodes(p)).collect();
    println!("t2 baseline nodes={}", baseline.iter().sum::<usize>());
    let reads = [
        ("mined", by_prior(&mined)),
        ("authored", by_prior(&authored)),
        ("shuffled", by_prior(&shuffled)),
        ("deduction", deduction),
    ]
    .map(|(name, arm)| {
        let read = read(test, &baseline, arm);
        println!(
            "t2 {name}: mean_ln_gain={:+.4} lcb95={:+.4} nodes={}",
            read.mean, read.lcb95, read.total_nodes
        );
        read
    });
    // Verdict of record (2026-12-28), never retuned: the gate passes, and the
    // deduction the prior only hints at is worth about 37 times fewer nodes.
    let [mined_read, authored_read, control, deduction_read] = reads;
    assert!((mined_read.lcb95 - 0.0182).abs() < 1e-4);
    assert_eq!(mined_read.total_nodes, authored_read.total_nodes);
    assert!(
        control.lcb95 <= 0.0,
        "a passing control means a broken gate"
    );
    assert!((deduction_read.mean - 3.6235).abs() < 1e-4);

    if !cfg!(debug_assertions) {
        let wall = |solve: &dyn Fn(&Puzzle) -> usize| {
            (0..5)
                .map(|_| {
                    let start = Instant::now();
                    for (_, puzzle) in test {
                        std::hint::black_box(solve(puzzle));
                    }
                    start.elapsed().as_secs_f64() * 1e6 / test.len() as f64
                })
                .fold(f64::INFINITY, f64::min)
        };
        println!(
            "t2 us/puzzle best of 5: solve_fast={:.1} natural={:.1} mined={:.1} authored={:.1} deduction={:.1}",
            wall(&baseline_nodes),
            wall(&|p| arm_nodes(
                p,
                SearchArm {
                    order: BranchOrder::Natural,
                    hidden_singles: false
                }
            )),
            wall(&|p| arm_nodes(p, by_prior(&mined))),
            wall(&|p| arm_nodes(p, by_prior(&authored))),
            wall(&|p| arm_nodes(p, deduction)),
        );
    }
}
