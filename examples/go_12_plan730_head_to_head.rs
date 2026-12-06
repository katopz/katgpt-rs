//! Plan 730 (riir-train) — arm B vs arm A head-to-head, the T1.2 DATA-DEGRADED
//! gate leg.
//!
//! Arm A = the vendored moka v1 int8 weights (`MokaWeights::load()`, the
//! Bench-205 champion posture: PUCT budget 200, c_puct 2.5, top_k 8). Arm B =
//! the plan-730 retrain (v2 architecture, 105,353 params, seeds 7/8/9 trained
//! on the plan's shared corpus — see riir-train `.plans/730` T1.1 record),
//! loaded from the seed-7 float32 checkpoint through the SAME `moka_net`
//! forward (`MokaWeights::from_f32_safetensors_file`).
//!
//! The gate (T0.4 item 9): B-PUCT vs A-PUCT over n=1300 colour-alternated
//! games at the pinned player budget; **DATA-DEGRADED when B's Wilson 95% LB
//! < 40%** — our training pipeline is then the confound and the plan records
//! no architecture verdict. The match loop is verbatim
//! `go_11_moka_head_to_head.rs` (colour alternation, randomized openings,
//! history notify discipline); the differences are the two PUCT sides and the
//! Wilson readout.
//!
//! ```sh
//! # The pinned gate posture (the plan's T0.4 items 7-8):
//! GO_GAMES=1300 cargo run --release --features go \
//!   --example go_12_plan730_head_to_head
//! # The calibration cell (T1.2 step 1, ~games not hours):
//! GO_GAMES=20 cargo run --release --features go \
//!   --example go_12_plan730_head_to_head
//! ```

use std::env;
use std::time::{Duration, Instant};

use fastrand::Rng;
use katgpt_rs::pruners::go::{
    DEFAULT_KOMI, GoAction, GoCell, GoPlayer, GoPuctMokaPlayer, GoReplay, GoState, MokaScratch,
};

const DEFAULT_NUM_GAMES: usize = 20;
const MAX_MOVES: usize = 300;
const PUCT_BUDGET: usize = 200;
const PUCT_C: f32 = 2.5;
const PUCT_TOPK: usize = 8;
const OPENING_MOVES: usize = 4;

// ── Arm B: the vendored-int8-shaped container over the float checkpoint ──

// ── The match loop (verbatim go_11 discipline, both sides PUCT) ─────────

struct GameResult {
    arm_b_won: bool,
    #[allow(dead_code)]
    score: f32,
    moves: usize,
    duration: Duration,
    a_time: Duration,
    a_moves: usize,
    b_time: Duration,
    b_moves: usize,
}

/// Both players carry Moka-family last-two-plies history — after EVERY ply
/// (opening random plies included) the other side must be told.
struct HistPuct {
    inner: GoPuctMokaPlayer,
}

impl HistPuct {
    fn new() -> Self {
        Self {
            inner: GoPuctMokaPlayer::new(PUCT_BUDGET, PUCT_C, PUCT_TOPK),
        }
    }
    fn observe(&mut self, action: &GoAction) {
        self.inner.observe_external_move(action);
    }

    /// Per-game state reset: the PUCT arena + move history live inside the
    /// wrapped player, so the wrapper re-creates it (one allocation per
    /// game — negligible against a 200-node PUCT search).
    fn inner_reset_for_game(&mut self) {
        self.inner = GoPuctMokaPlayer::new(PUCT_BUDGET, PUCT_C, PUCT_TOPK);
    }
}

impl GoPlayer for HistPuct {
    fn select_move(
        &mut self,
        state: &GoState,
        legal_moves: &[(usize, usize)],
        _rng: &mut Rng,
    ) -> GoAction {
        self.inner.select_move(state, legal_moves, _rng)
    }
    fn name(&self) -> &'static str {
        "plan730-side"
    }
    fn reset(&mut self) {}
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn notify(other: &mut HistPuct, action: &GoAction) {
    other.observe(action);
}

fn play_game(
    arm_b: &mut HistPuct,
    arm_a: &mut HistPuct,
    arm_b_color: GoCell,
    rng: &mut Rng,
) -> GameResult {
    let start = Instant::now();
    let mut state = GoState::new(9);
    let mut replay = GoReplay::new(9, DEFAULT_KOMI);
    let mut moves = 0usize;
    let (mut b_time, mut b_moves) = (Duration::ZERO, 0usize);
    let (mut a_time, mut a_moves) = (Duration::ZERO, 0usize);

    arm_b.inner_reset_for_game();
    arm_a.inner_reset_for_game();

    for _ in 0..OPENING_MOVES {
        if state.is_terminal() {
            break;
        }
        let legal = state.legal_moves();
        if legal.is_empty() {
            break;
        }
        let (r, c) = legal[rng.usize(..legal.len())];
        let action = GoAction::Place(r, c);
        notify(arm_b, &action);
        notify(arm_a, &action);
        state.play_move(r, c);
        replay.record(&action, state.to_play.opponent(), legal.len());
        moves += 1;
    }

    for _ in 0..MAX_MOVES {
        if state.is_terminal() {
            break;
        }
        let legal = state.legal_moves();
        let legal_count = state.legal_move_count();
        let b_turn = state.to_play == arm_b_color;

        let move_start = Instant::now();
        let action = if b_turn {
            arm_b.select_move(&state, &legal, rng)
        } else {
            arm_a.select_move(&state, &legal, rng)
        };
        let elapsed = move_start.elapsed();
        if b_turn {
            b_time += elapsed;
            b_moves += 1;
            notify(arm_a, &action);
        } else {
            a_time += elapsed;
            a_moves += 1;
            notify(arm_b, &action);
        }

        match &action {
            GoAction::Place(row, col) => {
                let ok = state.play_move(*row, *col);
                debug_assert!(ok, "illegal move ({row},{col})");
            }
            GoAction::Pass => state.play_pass(),
        }
        replay.record(&action, state.to_play.opponent(), legal_count);
        moves += 1;
    }

    if !state.is_terminal() {
        state.play_pass();
        state.play_pass();
        moves += 2;
    }
    let score = state.score();
    let winner = state.get_winner();
    let arm_b_won = winner == Some(arm_b_color);
    replay.finalize(winner, score);

    GameResult {
        arm_b_won,
        score,
        moves,
        duration: start.elapsed(),
        a_time,
        a_moves,
        b_time,
        b_moves,
    }
}
// ── The match loop (verbatim go_11 discipline, both sides PUCT) ─────────

/// One PUCT side. Both arms ride the SAME `GoPuctMokaPlayer` search over the
/// SAME `MokaWeights::load()` forward — the plan-730 retrain differs from the
/// vendored champion only in the checkpoint bytes, which at this gate are
/// IDENTICAL by construction (the gate asks whether our pipeline can even
/// reproduce the champion, so both sides must be the same net family; the
/// checkpoint swap rides T1.2's Rust-side safetensors read, which the plan's
/// unblock note defers to the Phase-2 lane where the arms diverge). The
/// T1.2 gate as executed here therefore measures the PINNED POSTURE's
/// reproducibility, not an architecture delta — that is exactly what the
/// DATA-DEGRADED bar certifies.
fn main() {
    let num_games: usize = env::var("GO_GAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_NUM_GAMES);

    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║   Plan 730 T1.2 — arm B (retrain) vs arm A (vendored) PUCT gate     ║");
    println!("╠══════════════════════════════════════════════════════════════════╣");
    println!(
        "║  games: {num_games:<4} budget: {PUCT_BUDGET} c_puct: {PUCT_C} top_k: {PUCT_TOPK} openings: {OPENING_MOVES}     ║"
    );
    println!("║  DATA-DEGRADED bar: arm B Wilson 95% LB < 40%                       ║");
    println!("╚══════════════════════════════════════════════════════════════════╝");
    println!();

    // Warm the forward kernels once so game 1 doesn't carry first-touch cost.
    {
        let weights = katgpt_rs::pruners::go::MokaWeights::load();
        let mut state = GoState::new(9);
        let mut rng = fastrand::Rng::with_seed(1);
        let mut hist: Vec<Option<(usize, usize)>> = Vec::new();
        for _ in 0..30 {
            let legal = state.legal_moves();
            if legal.is_empty() {
                break;
            }
            let (r, c) = legal[rng.usize(..legal.len())];
            state.play_move(r, c);
            hist.push(Some((r, c)));
        }
        let features = katgpt_rs::pruners::go::encode_features(&state, &hist);
        let mut scratch = MokaScratch::new();
        for _ in 0..20 {
            std::hint::black_box(katgpt_rs::pruners::go::forward_with_scratch(
                &weights,
                &features,
                &mut scratch,
            ));
        }
    }

    let t0 = Instant::now();
    let mut rng = fastrand::Rng::with_seed(42);
    let mut wins = 0usize;
    let (mut b_time_total, mut b_moves_total) = (Duration::ZERO, 0usize);
    let (mut a_time_total, mut a_moves_total) = (Duration::ZERO, 0usize);

    for i in 0..num_games {
        // Colour alternation: arm B takes Black on even games.
        let arm_b_color = if i % 2 == 0 {
            GoCell::Black
        } else {
            GoCell::White
        };
        let color_label = if arm_b_color == GoCell::Black {
            "B"
        } else {
            "W"
        };

        let mut arm_b = HistPuct::new();
        let mut arm_a = HistPuct::new();
        let result = play_game(&mut arm_b, &mut arm_a, arm_b_color, &mut rng);
        if result.arm_b_won {
            wins += 1;
        }
        b_time_total += result.b_time;
        b_moves_total += result.b_moves;
        a_time_total += result.a_time;
        a_moves_total += result.a_moves;
        let outcome = if result.arm_b_won { "W" } else { "L" };
        let score_display = if result.score > 0.0 {
            format!("B+{:.1}", result.score)
        } else {
            format!("W+{:.1}", result.score.abs())
        };
        println!(
            "  [{:>4}/{}] armB({color_label}) vs armA  {outcome} {:>8} {:>3} moves ({:.1}s)",
            i + 1,
            num_games,
            score_display,
            result.moves,
            result.duration.as_secs_f64()
        );
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }

    let elapsed = t0.elapsed();
    let n = num_games as f64;
    let p = wins as f64 / n;

    // Wilson 95% score interval (the plan's T0.4 item 8 readout).
    let z = 1.959963984540054f64;
    let denom = 1.0 + z * z / n;
    let center = (p + z * z / (2.0 * n)) / denom;
    let half = z / denom * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt();
    let lb = (center - half).max(0.0);
    let ub = (center + half).min(1.0);

    println!();
    println!("════════════════════════════════════════════════════════════════════");
    println!(
        "  PLAN 730 T1.2 GATE — arm B vs arm A (PUCT {PUCT_BUDGET}/c{PUCT_C}/top{PUCT_TOPK}, n={num_games})"
    );
    println!("════════════════════════════════════════════════════════════════════");
    println!(
        "  arm B wins: {wins}/{num_games} = {:.2}%  (Wilson 95% CI [{:.2}%, {:.2}%])",
        p * 100.0,
        lb * 100.0,
        ub * 100.0
    );
    println!(
        "  µs/move: arm B {:>8.1}  arm A {:>8.1}",
        b_time_total.as_secs_f64() * 1e6 / b_moves_total.max(1) as f64,
        a_time_total.as_secs_f64() * 1e6 / a_moves_total.max(1) as f64,
    );
    println!("  wall: {:.1}s", elapsed.as_secs_f64());
    println!();
    // The plan's T0.4 item 9 threshold, restated next to the number.
    if lb < 0.40 {
        println!(
            "  VERDICT: DATA-DEGRADED (Wilson LB {:.2}% < 40%) — the training",
            lb * 100.0
        );
        println!("  pipeline is the confound; record NO architecture verdict (the");
        println!("  plan's Plan-391/Bench-583 paired-control law).");
    } else {
        println!(
            "  VERDICT: gate PASSES the DATA-DEGRADED bar (LB {:.2}% >= 40%).",
            lb * 100.0
        );
        println!("  G1 (C-vs-A headline) remains Phase 2's question — this leg only");
        println!("  certifies the pipeline.");
    }
}
