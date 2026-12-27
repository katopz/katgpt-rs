//! Issue 1292 T0-a — the pre-registered gate reads for the telemetry-mined
//! authored sudoku prior (the WSP proving ground).
//!
//! v1 (prereg commit `3d63708ee`, result commit `5b9e265c8`): the arm DIED
//! at the gate — 153 held-out placements, mean gain −0.0007 nats, LCB95
//! −0.0012 ≤ floor 0.02. Root cause of record: the single-pass punch-out
//! corpus stalls ≈45 clues ⇒ symmetric 2-candidate MRV states dominate and
//! the hidden-single buckets never reach the 40-sample floor. This test
//! PINS that death (done-negative pattern) — a retune is refused.
//!
//! v2 (prereg recorded in the issue BEFORE the run, commit `5b9e265c8`): a
//! NEW arm — targeted punch-out (≤30 clues, 3 passes), a corpus quality
//! gate (≥12 MRV placements per base), 96 bases, MIN_BUCKET_N 15. Bar,
//! control and determinism carry over unchanged. The prereg's honesty
//! clause: a v2 miss kills the authored-prior class at T0 outright.

use katgpt_percepta::sudoku_prior::{
    GateReport, PREREG_BASES, PREREG_RELABEL_ROUNDS, PREREG_TRAIN_BASES, PriorTable, build_corpus,
    eval_table, shuffled_control,
};
use std::time::Instant;

/// The v1 cell — pins the pre-registered DEATH of record (see the module
/// doc). Never flipped in place: a re-arm lands as a new test.
#[test]
fn t0a_v1_death_of_record() {
    let t0 = Instant::now();
    let corpus = build_corpus(PREREG_BASES, PREREG_TRAIN_BASES, PREREG_RELABEL_ROUNDS);
    let mut train: Vec<(usize, katgpt_percepta::sudoku_prior::Puzzle)> = Vec::new();
    let mut heldout: Vec<(usize, katgpt_percepta::sudoku_prior::Puzzle)> = Vec::new();
    for (base, puzzle) in &corpus.puzzles {
        if *base < corpus.n_train_bases {
            train.push((*base, puzzle.clone()));
        } else {
            heldout.push((*base, puzzle.clone()));
        }
    }
    let table = PriorTable::mine(&train);
    // Determinism (the prereg pins rebuild ×2).
    let table2 = PriorTable::mine(&train);
    assert_eq!(
        table.blake3(),
        table2.blake3(),
        "table rebuild ×2 must be byte-identical"
    );
    let real: GateReport = eval_table(&table, &heldout).expect("held-out eval");
    let control: GateReport =
        eval_table(&shuffled_control(&table), &heldout).expect("control eval");
    let wall = t0.elapsed().as_secs_f64();
    println!(
        "v1: placements={} mean={:.4} lcb95={:.4} control_mean={:.4} control_lcb95={:.4} wall={wall:.1}s",
        real.placements, real.mean_gain, real.lcb95, control.mean_gain, control.lcb95
    );
    assert!(
        wall < 120.0,
        "prereg budget: ≤ 120 s debug (took {wall:.1}s)"
    );
    // Gate sanity: a passing control while the primary fails means the gate
    // itself is broken (the prereg's death clause for the gate).
    assert!(
        !(control.pass && !real.pass),
        "shuffled control PASSED while the real prior failed — gate broken"
    );
    // THE VERDICT OF RECORD (pre-registered T0-a v1, executed 2026-12-27).
    assert!(
        !real.pass,
        "T0-a verdict of record: the v1 arm DIED at the gate (issue 1292). \
         If a v2 prereg re-arms this lane, it lands as a NEW test — never a \
         flip of this pin."
    );
}

/// The v2 cell (the prereg recorded in issue 1292 BEFORE the run):
/// targeted punch-out corpus (≤30 clues, 3 passes) + corpus quality gate
/// (≥12 MRV placements per base) + 96 bases + MIN_BUCKET_N 15.
///
/// VERDICT OF RECORD (2026-12-27): PRE-FLIGHT REFUSED — the cell died at
/// the corpus quality gate, LOUD, before any eval read: the random
/// punch-out generator class cannot reach the registered corpus posture.
/// Measured (the probe of record): at 30 clues the MRV placement count is
/// 1–2 per puzzle AT EVERY pass count 1/2/3/4/6 — the generator class
/// fundamentally produces propagation-easy puzzles, so ≥12-MRV bases are
/// unreachable (24 attempts/base all refused). The prereg's honesty
/// clause applies in its pre-flight form: no eval read exists to judge,
/// the corpus ARM is dead as registered, and the resurrection path is a
/// NAMED follow-up lane (a hard-puzzle corpus generator — solver-guided
/// punch-out), never a retune of the registered bars.
#[test]
fn t0a_v2_preflight_refusal_of_record() {
    let result = std::panic::catch_unwind(katgpt_percepta::sudoku_prior::run_t0a_v2_cell);
    // The registered cell MUST refuse (its corpus quality gate is loud).
    assert!(
        result.is_err(),
        "the v2 corpus posture became reachable — the generator class moved; \
         re-register the arm in the issue before trusting any read"
    );
    let err = result.expect_err("refusal expected");
    let msg = err
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| err.downcast_ref::<String>().map(|s| s.as_str()))
        .unwrap_or("");
    assert!(
        msg.contains("corpus quality gate"),
        "refusal must be the corpus quality gate, got: {msg}"
    );
}
