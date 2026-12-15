//! Scalar-only browser adapter. The document supplies dense word IDs and lengths.
//! No linear-memory pointers, imports, model downloads or writes to base weights.
use katgpt_core::{ChebyshevBasis, KarcForecaster, karc::feature_expand, traits::ConstraintPruner};
use katgpt_speculative::{
    bigram_markov::{BigramMarginalBuffer, BigramMarkovBuilder, BigramMarkovTable, bigram_predict},
    dd_tree::build_dd_tree_pruned,
};
use katgpt_types::Config;
use std::cell::RefCell;

type Forecast = KarcForecaster<ChebyshevBasis<8>, 1, 8, 8>;
const LIMIT: usize = 8192;
const DEPTH: usize = 4;

struct LengthLimit<'a>(&'a [u32], u32);
impl ConstraintPruner for LengthLimit<'_> {
    fn is_valid(&self, _depth: usize, id: usize, _parent: &[usize]) -> bool {
        self.0.get(id).is_some_and(|&n| n <= self.1)
    }
}
struct Engine {
    table: BigramMarkovTable,
    buffer: BigramMarginalBuffer,
    model: Forecast,
    features: [f32; 64],
    current: u32,
    counts: [u32; DEPTH],
}
#[derive(Default)]
struct Demo {
    words: Vec<u32>,
    lengths: Vec<u32>,
    engine: Option<Engine>,
}
thread_local! {static DEMO:RefCell<Demo>=RefCell::default();}

// All exported names are unique in this standalone cdylib.
#[unsafe(no_mangle)]
pub extern "C" fn reset() {
    DEMO.with_borrow_mut(|s| *s = Demo::default());
}

#[unsafe(no_mangle)]
pub extern "C" fn add_word(id: u32, length: u32) -> bool {
    DEMO.with_borrow_mut(|s| {
        if s.words.len() >= LIMIT
            || id as usize > s.lengths.len()
            || length == 0
            || s.engine.is_some()
        {
            return false;
        }
        if id as usize == s.lengths.len() {
            s.lengths.push(length)
        } else if s.lengths[id as usize] != length {
            return false;
        }
        s.words.push(id);
        true
    })
}

fn scale(length: u32) -> f32 {
    length.min(24) as f32 / 12. - 1.
}

#[unsafe(no_mangle)]
pub extern "C" fn fit() -> bool {
    DEMO.with_borrow_mut(|s| {
        if s.words.len() < 10 {
            return false;
        }
        let mut builder = BigramMarkovBuilder::new();
        builder.add_sequence(&s.words);
        let mut model = Forecast::with_capacity(ChebyshevBasis::new(), s.words.len());
        for &id in &s.words {
            model.observe_and_maybe_pair(&[scale(s.lengths[id as usize])]);
        }
        if model.fit_ridge(0.05).is_err() {
            return false;
        }
        let vocab = s.lengths.len();
        s.engine = Some(Engine {
            table: builder.build(vocab, 8),
            buffer: BigramMarginalBuffer::new(DEPTH, vocab),
            model,
            features: [0.; 64],
            current: 0,
            counts: [0; DEPTH],
        });
        true
    })
}

// The eight input lengths are newest first. Word ID outside the corpus means no evidence.
#[unsafe(no_mangle)]
pub extern "C" fn infer(
    id: u32,
    cap: u32,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    e: u32,
    f: u32,
    g: u32,
    h: u32,
) -> f32 {
    DEMO.with_borrow_mut(|s| {
        let Some(engine) = s.engine.as_mut() else {
            return f32::NAN;
        };
        let delay = [a, b, c, d, e, f, g, h].map(scale);
        feature_expand(&delay, &engine.model.basis, &mut engine.features);
        let mut out = [0.];
        if !engine.model.forecast_into(&delay, &mut out) {
            return f32::NAN;
        }
        engine.current = id;
        engine.counts.fill(0);
        if (id as usize) < s.lengths.len() {
            bigram_predict(&engine.table, id, DEPTH, &mut engine.buffer);
            let rows = engine
                .buffer
                .marginals()
                .chunks_exact(s.lengths.len())
                .collect::<Vec<_>>();
            let cfg = Config {
                vocab_size: s.lengths.len(),
                draft_lookahead: DEPTH,
                tree_budget: 32,
                ..Config::micro()
            };
            for node in build_dd_tree_pruned(&rows, &cfg, &LengthLimit(&s.lengths, cap), false) {
                engine.counts[node.depth] += 1;
            }
        }
        (out[0] + 1.) * 12.
    })
}
fn read<T: Default>(get: impl FnOnce(&Engine) -> T) -> T {
    DEMO.with_borrow(|s| s.engine.as_ref().map(get).unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn feature(i: usize) -> f32 {
    read(|e| e.features.get(i).copied().unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn nodes(i: usize) -> u32 {
    read(|e| e.counts.get(i).copied().unwrap_or_default())
}
#[unsafe(no_mangle)]
pub extern "C" fn candidate(rank: usize) -> i32 {
    read(|e| {
        e.table
            .successors(e.current)
            .and_then(|(ids, _)| ids.get(rank))
            .map_or(-1, |&id| id as i32)
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn probability(id: u32) -> f32 {
    read(|e| e.table.probability(e.current, id))
}

// Frozen policy/value network. Keep scratch and weights across board resets.
// Compile the existing kernels directly to omit wasm-bindgen JS imports.
#[path = "../crates/katgpt-moka-wasm/src/board.rs"]
pub mod board;
#[path = "../crates/katgpt-moka-wasm/src/moka.rs"]
pub mod moka;
use board::{AREA, Board, Cell, SIZE};
use moka::{INPUT_ELEMENT_COUNT, MokaScratch, MokaWeights, POLICY_MOVES};
struct Policy {
    weights: MokaWeights,
    scratch: MokaScratch,
    board: Board,
    history: Vec<Option<(usize, usize)>>,
    logits: [f32; POLICY_MOVES],
}
thread_local! {
    static POLICY: RefCell<Policy> = RefCell::new(Policy{
        weights:MokaWeights::load(), scratch:MokaScratch::new(),
        board:Board::new(),history:Vec::new(),logits:[0.;POLICY_MOVES],
    });
}

// -1 starts a new position. Index AREA is pass. Illegal actions leave the board intact.
#[unsafe(no_mangle)]
pub extern "C" fn go_play(action: i32) -> f32 {
    POLICY.with_borrow_mut(|p| {
        if action == -1 {
            p.board = Board::new();
            p.history.clear();
        } else {
            let i = action as usize;
            if p.board.is_game_over() || i > AREA {
                return f32::NAN;
            }
            if i == AREA {
                p.board.pass();
                p.history.push(None);
            } else {
                if !p.board.is_legal(i) {
                    return f32::NAN;
                }
                p.board.play(i);
                p.history.push(Some((i / SIZE, i % SIZE)));
            }
        }
        let mut input = [0.; INPUT_ELEMENT_COUNT];
        moka::encode_features_into(&p.board, &p.history, &mut input);
        let (logits, value) = moka::forward_with_scratch(&p.weights, &input, &mut p.scratch);
        p.logits = logits;
        value
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn go_stone(i: usize) -> i32 {
    POLICY.with_borrow(|p| match p.board.cells.get(i) {
        Some(Cell::Black) => 1,
        Some(Cell::White) => 2,
        _ => 0,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn go_logit(i: usize) -> f32 {
    POLICY.with_borrow(|p| {
        if !p.board.is_game_over() && (i == AREA || (i < AREA && p.board.is_legal(i))) {
            p.logits[i]
        } else {
            f32::NAN
        }
    })
}
