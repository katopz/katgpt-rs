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
    build_corpus_hard, corpus_digest, eval_table, mrv_guess_count, shuffled_control,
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

/// v3 generator machinery gates (issue 1292 v3 prereg): the hard punch-out
/// class must clear the ≥12-MRV quality floor on a small corpus AND rebuild
/// byte-identically (corpus digest ×2). Small shape — the full prereg cell
/// runs in `t0a_v3_cell_of_record` below.
#[test]
fn v3_generator_quality_and_determinism() {
    let t0 = Instant::now();
    let corpus = build_corpus_hard(
        4,
        3,
        3,
        katgpt_percepta::sudoku_prior::V3_MIN_CLUES,
        Some(12),
    );
    for (base, puzzle) in &corpus.puzzles {
        let mrv = mrv_guess_count(puzzle);
        assert!(
            mrv >= 12,
            "base {base} below the v2-carried MRV floor (12): {mrv}"
        );
    }
    let corpus2 = build_corpus_hard(
        4,
        3,
        3,
        katgpt_percepta::sudoku_prior::V3_MIN_CLUES,
        Some(12),
    );
    assert_eq!(
        corpus_digest(&corpus),
        corpus_digest(&corpus2),
        "v3 corpus rebuild ×2 must be byte-identical"
    );
    let wall = t0.elapsed().as_secs_f64();
    println!("v3 machinery gates wall={wall:.1}s (debug)");
    assert!(wall < 300.0, "machinery gates budget: took {wall:.1}s");
}

/// The v3 cell (the prereg recorded in issue 1292 BEFORE the run, claim
/// commit `80c000a1b`; probe instrument CORRECTED before any gate read —
/// see the issue's correction block): hard punch-out (hill-climb on solver
/// guess-count, min_clues 24) + the named 10-base probe pre-flight (every
/// probe base must build through the registered posture within the
/// 24-attempt budget, or NO gate read) + the v2-carried bars (96/48 bases
/// × 3 relabels, ≥12-MRV quality floor, MIN_BUCKET_N 15, 0.02-nat primary
/// bar, whole-table control, determinism ×2, ≤900 s debug budget).
///
/// VERDICT OF RECORD (2026-12-27, the corrected-gate frozen read — never
/// flipped in place; a re-arm lands as a NEW test): the v3 arm PASSED —
/// mean gain +0.0422 nats, LCB95 +0.0381 > the 0.02 floor, over 1,881
/// held-out placements (top1 0.5726 vs uniform 0.5000, abstain 0.000,
/// corpus digest `d23f3178…`), while the shuffled control FAILED as it
/// must (mean −0.0548, LCB95 −0.0627). 16.9 s debug wall (budget 900 s).
#[test]
fn t0a_v3_cell_of_record() {
    let (real, control, digest, n_heldout, probe) =
        katgpt_percepta::sudoku_prior::run_t0a_v3_cell().expect("v3 cell of record");
    println!(
        "v3 probe: raw_over_floor={}/{} raw_mean_mrv={:.1} built_min_mrv={} built_mean_mrv={:.1} built_mean_clues={:.1} wall={:.1}s",
        probe.raw_over_floor,
        probe.bases,
        probe.raw_mean_mrv,
        probe.built_min_mrv,
        probe.built_mean_mrv,
        probe.built_mean_clues,
        probe.wall_s
    );
    println!(
        "v3: heldout={n_heldout} placements={} mean={:.4} lcb95={:.4} abstain={:.3} top1={:.4} vs uniform={:.4} control_mean={:.4} control_lcb95={:.4} digest={:02x?}",
        real.placements,
        real.mean_gain,
        real.lcb95,
        real.abstain_rate,
        real.top1,
        real.uniform_top1,
        control.mean_gain,
        control.lcb95,
        &digest[0..4]
    );
    // Gate sanity: a passing control while the primary fails means the gate
    // itself is broken.
    assert!(
        !(control.pass && !real.pass),
        "shuffled control PASSED while the real prior failed — gate broken"
    );
    // THE VERDICT OF RECORD — pre-registered bars, corrected-gate read.
    assert!(
        real.pass,
        "T0-a v3 verdict of record: PASS (see module doc)"
    );
    assert!(!control.pass, "the shuffled control must NOT pass");
    assert!(
        (real.lcb95 - 0.0381).abs() < 1e-4,
        "LCB95 of record (deterministic corpus — deterministic read), got {}",
        real.lcb95
    );
    assert_eq!(n_heldout, 144, "held-out puzzle count of record");
}

/// The T0-b cell (the knowledge-authored arm over the SAME corpus/split/gate
/// as v3 — the proposer-comparison ledger row). First run reads the verdict;
/// the pin below is written from that run and never flipped in place.
#[test]
fn t0b_cell_of_record() {
    let (real, control, digest, n_heldout) =
        katgpt_percepta::sudoku_prior::run_t0b_cell().expect("t0b cell of record");
    println!(
        "t0b: heldout={n_heldout} placements={} mean={:.4} lcb95={:.4} abstain={:.3} top1={:.4} vs uniform={:.4} control_mean={:.4} control_lcb95={:.4} digest={:02x?}",
        real.placements,
        real.mean_gain,
        real.lcb95,
        real.abstain_rate,
        real.top1,
        real.uniform_top1,
        control.mean_gain,
        control.lcb95,
        &digest[0..4]
    );
    // Gate sanity.
    assert!(
        !(control.pass && !real.pass),
        "shuffled control PASSED while the real prior failed — gate broken"
    );
    // VERDICT OF RECORD (2026-12-27 — never flipped in place): the authored
    // hidden-single arm PASSED — mean +0.0385, LCB95 +0.0348 > 0.02, top1
    // 0.5726 == the mined arm's top1 (identical argmaxes on this corpus);
    // the control reads exactly uniform (mean 0.0000, LCB 0.0000) and fails.
    assert!(real.pass, "T0-b verdict of record: PASS (see module doc)");
    assert!(!control.pass, "the shuffled control must NOT pass");
    assert!(
        (real.lcb95 - 0.0348).abs() < 1e-4,
        "LCB95 of record, got {}",
        real.lcb95
    );
    assert_eq!(n_heldout, 144, "held-out puzzle count of record");
}
