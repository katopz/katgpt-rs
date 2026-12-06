//! Plan 730 (riir-train) Phase-2 arena — the five pinned comparisons.
//!
//! T0.4 item 7 (pre-registered, binding): win-rates are NOT transitive under
//! PUCT, so every pair the G2 verdict reads is played DIRECTLY:
//!
//!   1. C  vs A   (the G1 headline — the gauge probe vs the vendored champion)
//!   2. C  vs B   (the gauge axis, both trained)
//!   3. B0 vs B   (the topology axis — the added neighbour-mean path itself)
//!   4. C  vs B0  (the gauge axis at matched capacity — the probe's cleanest read)
//!   5. B0 vs A   (context row)
//!
//! Seats: A = the vendored moka v2 int8 weights (`MokaWeights::load()`);
//! B / B0 / C = the plan730 retrain checkpoints, float32 safetensors loaded
//! through `MokaWeights::from_f32_safetensors_file` (the `moka_checkpoint`
//! feature's seam) + `GoPuctMokaPlayer::with_weights`. Both sides always run
//! the Bench-205 pinned posture: PUCT budget 200, c_puct 2.5, top_k 8.
//!
//! n per comparison: `GO_GAMES` (default 1,300 — the T0.4 item 8 power pin:
//! MDE 55% at 95% power, threshold w* = 686/1300). Colour-alternated pairs
//! with random opening plies (independent samples); each comparison logs to
//! its own JSONL row file and SKIPS ITSELF if the file already carries the
//! full n — the ~8 h schedule is resumable per comparison (the long-runs law).
//!
//! ```sh
//! PLAN730_ARMB=checkpoints/plan730_armB_s7.safetensors \
//! PLAN730_ARB0=checkpoints/plan730_armB0_s9.safetensors \
//! PLAN730_ARMC=checkpoints/plan730_armC_s7.safetensors \
//! GO_GAMES=1300 cargo run --release --features moka_checkpoint \
//!   --example go_13_plan730_arena
//! ```

use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use fastrand::Rng;
use katgpt_rs::pruners::go::moka_net::GaugeAgg;
use katgpt_rs::pruners::go::{GoAction, GoCell, GoPlayer, GoPuctMokaPlayer, GoState, MokaWeights};

const BOARD_SIZE: usize = 9;
const MAX_MOVES: usize = 300;
const OPENING_MOVES: usize = 4;
const PUCT_BUDGET: usize = 200;
const PUCT_C: f32 = 2.5;
const PUCT_TOPK: usize = 8;
const DEFAULT_NUM_GAMES: usize = 1300;
/// Wilson 95% z.
const Z95: f64 = 1.959_964;

// ── Seats ───────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq)]
enum Seat {
    A,
    B,
    B0,
    C,
}

impl Seat {
    fn label(self) -> &'static str {
        match self {
            Seat::A => "A",
            Seat::B => "B",
            Seat::B0 => "B0",
            Seat::C => "C",
        }
    }
}

/// A PUCT side over fixed weights, with the Moka history discipline.
struct SeatPlayer {
    weights: MokaWeights,
    inner: Option<GoPuctMokaPlayer>,
}

impl SeatPlayer {
    fn new(weights: MokaWeights) -> Self {
        Self {
            weights,
            inner: None,
        }
    }

    fn new_game(&mut self) {
        self.inner = Some(GoPuctMokaPlayer::with_weights(
            self.weights.clone(),
            PUCT_BUDGET,
            PUCT_C,
            PUCT_TOPK,
        ));
    }

    fn observe(&mut self, action: &GoAction) {
        if let Some(inner) = self.inner.as_mut() {
            inner.observe_external_move(action);
        }
    }

    fn select(&mut self, state: &GoState, legal: &[(usize, usize)], rng: &mut Rng) -> GoAction {
        self.inner
            .as_mut()
            .expect("new_game before select")
            .select_move(state, legal, rng)
    }
}

fn notify(other: &mut SeatPlayer, action: &GoAction) {
    other.observe(action);
}

// ── Match loop (the go_11/12 discipline verbatim) ───────────────

struct GameResult {
    first_player_won: bool,
    duration: Duration,
}

fn play_game(
    first: &mut SeatPlayer,
    second: &mut SeatPlayer,
    first_color: GoCell,
    rng: &mut Rng,
) -> GameResult {
    let start = Instant::now();
    let mut state = GoState::new(BOARD_SIZE);
    first.new_game();
    second.new_game();

    // Random opening: both players deterministic; random plies make N games
    // N samples. Neither player chose these, so BOTH histories are told.
    let mut hist: Vec<Option<(usize, usize)>> = Vec::new();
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
        notify(first, &action);
        notify(second, &action);
        state.play_move(r, c);
        hist.push(Some((r, c)));
    }

    let mut passes = 0usize;
    for _ in 0..MAX_MOVES {
        if state.is_terminal() {
            break;
        }
        let legal = state.legal_moves();
        if legal.is_empty() {
            break;
        }
        let first_turn = state.to_play == first_color;
        let action = if first_turn {
            first.select(&state, &legal, rng)
        } else {
            second.select(&state, &legal, rng)
        };
        match &action {
            GoAction::Place(r, c) => {
                passes = 0;
                notify(if first_turn { second } else { first }, &action);
                state.play_move(*r, *c);
            }
            GoAction::Pass => {
                passes += 1;
                notify(if first_turn { second } else { first }, &action);
                state.play_pass();
                if passes >= 2 {
                    break;
                }
            }
        }
    }
    if !state.is_terminal() {
        state.play_pass();
        state.play_pass();
    }
    let winner = state.get_winner();
    GameResult {
        first_player_won: winner == Some(first_color),
        duration: start.elapsed(),
    }
}

// ── Stats ───────────────────────────────────────────────────────

fn wilson_lb95(wins: usize, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let p = wins as f64 / n as f64;
    let denom = 1.0 + Z95 * Z95 / n as f64;
    let centre = p + Z95 * Z95 / (2.0 * n as f64);
    let spread = Z95 * ((p * (1.0 - p) + Z95 * Z95 / (4.0 * n as f64)) / n as f64).sqrt();
    ((centre - spread) / denom).clamp(0.0, 1.0)
}

fn main() {
    // Which seats are REALLY armed: A defaults to vendored; B/B0/C come from
    // env — an unset checkpoint seat REFUSES (a silent A-vs-A comparison
    // would mislabel the read).
    let weights_a = MokaWeights::load();
    println!("seat A: vendored int8 (MokaWeights::load())");
    // Seat postures are DECLARED (not sniffed): arm B trained the stock v2
    // forward; arm B0's plain-mean insert is disk-indistinguishable from B;
    // arm C's transported insert + theta ride its checkpoint.
    let weights_b = load_required("B", "PLAN730_ARMB", GaugeAgg::None);
    let weights_b0 = load_required("B0", "PLAN730_ARB0", GaugeAgg::PlainMean);
    let weights_c = load_required("C", "PLAN730_ARMC", GaugeAgg::Transported);

    let num_games: usize = env::var("GO_GAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_NUM_GAMES);
    let seed: u64 = env::var("GO_SEED")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(730);
    let out_dir = env::var("PLAN730_ARENA_DIR").unwrap_or_else(|_| "plan730-arena".into());
    std::fs::create_dir_all(&out_dir).expect("arena out dir creates");

    println!("plan730 phase-2 arena: {num_games} games per comparison, seed {seed}");
    println!(
        "posture: PUCT {PUCT_BUDGET}/c{PUCT_C}/top{PUCT_TOPK} both sides, openings {OPENING_MOVES}"
    );

    // The five pinned comparisons, in the T0.4 item-7 order.
    let schedule: [(Seat, Seat); 5] = [
        (Seat::C, Seat::A),
        (Seat::C, Seat::B),
        (Seat::B0, Seat::B),
        (Seat::C, Seat::B0),
        (Seat::B0, Seat::A),
    ];

    let mut rng = Rng::with_seed(seed);
    let t_all = Instant::now();
    for (idx, (first_seat, second_seat)) in schedule.iter().enumerate() {
        let row_file = format!(
            "{out_dir}/comp{}_{}_vs_{}.jsonl",
            idx + 1,
            first_seat.label(),
            second_seat.label()
        );
        let done = std::fs::read_to_string(&row_file)
            .map(|c| c.lines().count())
            .unwrap_or(0);
        if done >= num_games {
            println!(
                "[{}/{}] {} vs {}: already complete ({done} rows), skipping",
                idx + 1,
                5,
                first_seat.label(),
                second_seat.label()
            );
            continue;
        }
        let first_w = match first_seat {
            Seat::A => weights_a.clone(),
            Seat::B => weights_b.clone(),
            Seat::B0 => weights_b0.clone(),
            Seat::C => weights_c.clone(),
        };
        let second_w = match second_seat {
            Seat::A => weights_a.clone(),
            Seat::B => weights_b.clone(),
            Seat::B0 => weights_b0.clone(),
            Seat::C => weights_c.clone(),
        };
        let mut first_player = SeatPlayer::new(first_w);
        let mut second_player = SeatPlayer::new(second_w);
        println!(
            "[{}/{}] {} vs {} starting ({} done)",
            idx + 1,
            5,
            first_seat.label(),
            second_seat.label(),
            done
        );
        let t_comp = Instant::now();
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&row_file)
            .expect("comparison row file opens");
        for game in done..num_games {
            // colour alternation: the FIRST seat takes Black on even games
            let first_color = if game % 2 == 0 {
                GoCell::Black
            } else {
                GoCell::White
            };
            let result = play_game(&mut first_player, &mut second_player, first_color, &mut rng);
            let row = format!(
                "{{\"game\":{},\"first\":\"{}\",\"second\":\"{}\",\"first_color\":\"{}\",\"first_won\":{},\"secs\":{:.2}}}\n",
                game,
                first_seat.label(),
                second_seat.label(),
                if first_color == GoCell::Black {
                    "B"
                } else {
                    "W"
                },
                result.first_player_won,
                result.duration.as_secs_f64()
            );
            file.write_all(row.as_bytes()).expect("row appends");
            if (game + 1) % 100 == 0 || game + 1 == num_games {
                // flush + running tally
                file.flush().expect("row flushes");
                let content = std::fs::read_to_string(&row_file).unwrap_or_default();
                let (mut f_wins, mut total) = (0usize, 0usize);
                for line in content.lines() {
                    if let Some(pos) = line.find("\"first_won\":true") {
                        let _ = pos;
                        f_wins += 1;
                    }
                    total += 1;
                }
                let decided = f_wins; // first seat's wins among all games so far
                println!(
                    "  {}/{}: {} wins {} / {} — LB95 {:.4} ({:.2} s/game, ETA {:.1} h for this comparison)",
                    game + 1,
                    num_games,
                    first_seat.label(),
                    decided,
                    total,
                    wilson_lb95(decided, total),
                    t_comp.elapsed().as_secs_f64() / (game + 1 - done) as f64,
                    t_comp.elapsed().as_secs_f64() / (game + 1 - done) as f64
                        * (num_games - game - 1) as f64
                        / 3600.0
                );
            }
        }
        // comparison verdict line
        let content = std::fs::read_to_string(&row_file).unwrap_or_default();
        let f_wins = content
            .lines()
            .filter(|l| l.contains("\"first_won\":true"))
            .count();
        let draws = num_games
            - f_wins
            - content
                .lines()
                .filter(|l| l.contains("\"first_won\":false"))
                .count();
        let decided = num_games - draws;
        println!(
            "  RESULT {} vs {}: {} wins / {} games ({} draws) — win rate {:.4}, Wilson 95% CI [{:.4}, {:.4}]",
            first_seat.label(),
            second_seat.label(),
            f_wins,
            decided,
            draws,
            f_wins as f64 / decided.max(1) as f64,
            wilson_lb95(f_wins, decided),
            (f_wins as f64 / decided.max(1) as f64).min(1.0),
        );
    }
    println!(
        "all five comparisons complete in {:.1?} — the G2 verdict reads the JSONL rows",
        t_all.elapsed()
    );
}

fn load_required(name: &str, env_key: &str, agg: GaugeAgg) -> MokaWeights {
    match env::var(env_key) {
        Ok(path) => {
            let w = MokaWeights::from_f32_safetensors_file(Path::new(&path))
                .unwrap_or_else(|e| {
                    eprintln!("REFUSED: seat {name} checkpoint {path} failed to load: {e}");
                    std::process::exit(2);
                })
                .with_agg(agg);
            println!(
                "seat {name}: {path} ({} insert)",
                match agg {
                    GaugeAgg::None => "no",
                    GaugeAgg::PlainMean => "plain-mean",
                    GaugeAgg::Transported => "transported",
                }
            );
            w
        }
        Err(_) => {
            eprintln!(
                "REFUSED: {env_key} is unset — the phase-2 comparisons need the real trained \
                 seats; a silent vendored-vs-vendored run would mislabel the read"
            );
            std::process::exit(2);
        }
    }
}
