//! Bench 1011 — the ShardKV gauge ladder on REAL key/value rows (Issue 1295).
//!
//! Which pre-quantization gauge earns its place in front of ShardKV: the
//! per-channel carrier mean, a partial or full variance norm, a `‖W_O‖` value
//! weight, or a fixed E8 value codebook? Every arm of a block spends the same
//! bits per row. Codecs are fitted on one text and scored on three others.
//!
//! Scores, all relative (lower is better), over the compressed positions:
//! - `row` — squared error over the variance around the mean, so a codec gets
//!   no credit for reproducing the shared carrier.
//! - `out` — squared error of the attention output after `W_O`, from the
//!   model's own queries, with only the lane under test compressed.
//!
//! Fixture: `.raw/shard_gauge/qwen25_1p5b.bin` (gitignored), written by
//! `scripts/kv_capture/qwen_kv_capture.py`. Without it the bench measures
//! nothing and says so.
//!
//! ```bash
//! cargo bench --bench bench_1011_shard_gauge_ladder --features shard_kv,hybrid_oct_pq
//! ```

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use katgpt_core::types::QuantizedKVCache;
use katgpt_kv::shard_kv::{
    GaugeConfig, LaneConfig, LayerSamples, RopeFreqs, ShardCalibration, ShardConfig, ShardKVCache,
    ValueCodebook,
};
use katgpt_quant::hybrid_oct_pq::{HybridOctPqConfig, HybridOctPqKVCache};
use katgpt_quant::turboquant::{TurboQuantKVCache, TurboQuantKVCacheConfig};
use katgpt_spectral::spectral::calibrate_eigenbasis;
use katgpt_spectral::spectral_kv_cache::SpectralQuantKVCache;
use katgpt_spectral::types::SpectralQuantKVCacheConfig;

const FIXTURE: &str = ".raw/shard_gauge/qwen25_1p5b.bin";
/// The capture every number in Bench 1011 comes from.
const FIXTURE_BLAKE3: &str = "ce89b90907060fbea7cec1aef68a3cfeea72b3980d3e79ef2df12c3a9c3a4993";
const FAMILIES: [&str; 3] = ["prose", "code", "cjk"];
/// Positions kept raw in every arm: the attention sink, ShardKV's own default.
const SINK: usize = 4;
/// Every `STRIDE`-th query past the first 64 positions is scored.
const STRIDE: usize = 8;

struct Seq {
    keys: Vec<f32>,
    values: Vec<f32>,
    queries: Vec<f32>,
}

/// One KV head of one layer.
struct Cell {
    layer: u32,
    head: u32,
    /// `W_OᵀW_O` over every query head reading this KV head.
    gram_all: Vec<f32>,
    /// The same for the one query head whose queries were captured.
    gram_one: Vec<f32>,
    seqs: Vec<Seq>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes(&mut self, n: usize) -> &[u8] {
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        head
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.bytes(4).try_into().unwrap())
    }
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        self.bytes(4 * n)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }
}

fn load(bytes: &[u8]) -> (usize, f32, Vec<Cell>) {
    let mut r = Reader(bytes);
    assert_eq!(r.bytes(8), b"SGAUGE01", "bad fixture magic");
    let head: Vec<usize> = (0..8).map(|_| r.u32() as usize).collect();
    let (cells, d, n_seqs) = (head[0], head[1], head[3]);
    assert_eq!(
        n_seqs,
        1 + FAMILIES.len(),
        "one calibration text + families"
    );
    let theta = r.f32s(1)[0];
    let lens: Vec<usize> = (0..n_seqs).map(|_| r.u32() as usize).collect();
    let cells = (0..cells)
        .map(|_| Cell {
            layer: r.u32(),
            head: r.u32(),
            gram_all: r.f32s(d * d),
            gram_one: r.f32s(d * d),
            seqs: lens
                .iter()
                .map(|n| Seq {
                    keys: r.f32s(n * d),
                    values: r.f32s(n * d),
                    queries: r.f32s(n * d),
                })
                .collect(),
        })
        .collect();
    assert!(r.0.is_empty(), "trailing fixture bytes");
    (d, theta, cells)
}

/// `Σ eᵀ G e` over the rows of `e`.
fn gram_energy(e: &[f32], g: &[f32], d: usize) -> f64 {
    e.chunks_exact(d)
        .map(|row| {
            let mut acc = 0.0f64;
            for (gr, &x) in g.chunks_exact(d).zip(row) {
                let dot: f32 = gr.iter().zip(row).map(|(a, b)| a * b).sum();
                acc += (dot * x) as f64;
            }
            acc
        })
        .sum()
}

/// Single-head attention outputs at the scored positions. The softmax is the
/// captured model's own read, not a gate of ours.
fn attention(q: &[f32], k: &[f32], v: &[f32], d: usize) -> Vec<f32> {
    let scale = 1.0 / (d as f32).sqrt();
    let n = k.len() / d;
    let mut out = Vec::new();
    let mut w = Vec::with_capacity(n);
    for t in (64..n).step_by(STRIDE) {
        let query = &q[t * d..(t + 1) * d];
        w.clear();
        w.extend(
            k.chunks_exact(d)
                .take(t + 1)
                .map(|key| key.iter().zip(query).map(|(a, b)| a * b).sum::<f32>() * scale),
        );
        let top = w.iter().copied().fold(f32::MIN, f32::max);
        let mut z = 0.0f32;
        for x in w.iter_mut() {
            *x = (*x - top).exp();
            z += *x;
        }
        let start = out.len();
        out.resize(start + d, 0.0f32);
        for (row, x) in v.chunks_exact(d).zip(&w) {
            for (o, r) in out[start..].iter_mut().zip(row) {
                *o += r * x / z;
            }
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq)]
enum Lane {
    Key,
    Value,
}

#[derive(Clone, Copy)]
enum Arm {
    /// `from_calibration`, the shipped constructor.
    Shipped {
        group: usize,
    },
    /// `from_samples` at the shipped arm's own bit budget.
    Gauge {
        lane: LaneConfig,
        weight: bool,
        group: usize,
        codebook: ValueCodebook,
    },
    Spectral {
        bits: f32,
    },
    Turbo {
        bits: u8,
    },
    HybridOct {
        bits: u8,
    },
}

const fn lane(center: bool, var_power: f32) -> LaneConfig {
    LaneConfig { center, var_power }
}

const fn keys(center: bool, var_power: f32) -> Arm {
    Arm::Gauge {
        lane: lane(center, var_power),
        weight: false,
        group: 4,
        codebook: ValueCodebook::Isotropic,
    }
}

const fn values(l: LaneConfig, weight: bool, group: usize, codebook: ValueCodebook) -> Arm {
    Arm::Gauge {
        lane: l,
        weight,
        group,
        codebook,
    }
}

struct Block {
    title: &'static str,
    lane: Lane,
    avg_bits_k: f32,
    arms: &'static [(&'static str, Arm)],
}

use ValueCodebook::{Calibrated, E8, Isotropic};

const KEY_ARMS: &[(&str, Arm)] = &[
    ("shipped ShardKV", Arm::Shipped { group: 4 }),
    ("fitted codebooks", keys(false, 0.0)),
    ("+ mean", keys(true, 0.0)),
    ("+ mean, var^-0.25", keys(true, 0.25)),
    ("+ mean, var^-1", keys(true, 1.0)),
];
const VALUES_2: &[(&str, Arm)] = &[
    ("shipped ShardKV", Arm::Shipped { group: 4 }),
    (
        "fitted codebook",
        values(lane(false, 0.0), false, 4, Calibrated),
    ),
    ("+ mean", values(lane(true, 0.0), false, 4, Isotropic)),
    (
        "+ mean, fitted",
        values(lane(true, 0.0), false, 4, Calibrated),
    ),
    (
        "+ mean, var^-0.25",
        values(lane(true, 0.25), false, 4, Isotropic),
    ),
    (
        "+ mean, var^-1",
        values(lane(true, 1.0), false, 4, Isotropic),
    ),
    ("+ mean, W_O", values(lane(true, 0.0), true, 4, Isotropic)),
];
const VALUES_1: &[(&str, Arm)] = &[
    ("shipped, 8-ch k-means", Arm::Shipped { group: 8 }),
    ("E8", values(lane(false, 0.0), false, 8, E8)),
    (
        "+ mean, 8-ch k-means",
        values(lane(true, 0.0), false, 8, Isotropic),
    ),
    (
        "+ mean, fitted",
        values(lane(true, 0.0), false, 8, Calibrated),
    ),
    ("+ mean, E8", values(lane(true, 0.0), false, 8, E8)),
    ("+ mean, E8, W_O", values(lane(true, 0.0), true, 8, E8)),
];
const OTHERS_K: &[(&str, Arm)] = &[
    ("ShardKV + mean", keys(true, 0.0)),
    ("SpectralQuant", Arm::Spectral { bits: 3.0 }),
    ("TurboQuant", Arm::Turbo { bits: 3 }),
    ("HybridOctPQ", Arm::HybridOct { bits: 3 }),
];
const OTHERS_V: &[(&str, Arm)] = &[
    (
        "ShardKV + mean",
        values(lane(true, 0.0), false, 4, Isotropic),
    ),
    ("SpectralQuant", Arm::Spectral { bits: 2.0 }),
    ("TurboQuant", Arm::Turbo { bits: 2 }),
    ("HybridOctPQ", Arm::HybridOct { bits: 2 }),
];

const BLOCKS: &[Block] = &[
    Block {
        title: "keys, 4 bits",
        lane: Lane::Key,
        avg_bits_k: 4.0,
        arms: KEY_ARMS,
    },
    Block {
        title: "keys, 3 bits",
        lane: Lane::Key,
        avg_bits_k: 3.0,
        arms: KEY_ARMS,
    },
    Block {
        title: "keys, 2 bits",
        lane: Lane::Key,
        avg_bits_k: 2.0,
        arms: KEY_ARMS,
    },
    Block {
        title: "values, 2 bits",
        lane: Lane::Value,
        avg_bits_k: 4.0,
        arms: VALUES_2,
    },
    Block {
        title: "values, 1 bit",
        lane: Lane::Value,
        avg_bits_k: 4.0,
        arms: VALUES_1,
    },
    Block {
        title: "other codecs, keys, 3 bits",
        lane: Lane::Key,
        avg_bits_k: 3.0,
        arms: OTHERS_K,
    },
    Block {
        title: "other codecs, values, 2 bits",
        lane: Lane::Value,
        avg_bits_k: 3.0,
        arms: OTHERS_V,
    },
];

fn rotated(rows: &[f32], d: usize, theta: f32) -> Vec<f32> {
    let mut rope = RopeFreqs::new_with_theta(d, theta);
    let mut out = rows.to_vec();
    for (pos, row) in out.chunks_exact_mut(d).enumerate() {
        rope.apply(row, pos, false);
    }
    out
}

fn shipped(config: &ShardConfig, calib: &Seq, theta: f32) -> ShardKVCache {
    let d = config.kv_dim;
    let unit: Vec<Vec<f32>> = calib
        .keys
        .chunks_exact(d)
        .map(|r| {
            let n = r.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            r.iter().map(|x| x / n).collect()
        })
        .collect();
    let c = calibrate_eigenbasis(&unit, d);
    let cal = ShardCalibration {
        k_eigenvectors: c.eigenvectors,
        k_eigenvalues: c.eigenvalues,
        head_dim: d,
        k_d_eff: c.d_eff,
    };
    ShardKVCache::from_calibration(config, &[cal]).with_rope_theta(theta)
}

/// Build the arm; the second value is the bits one row of the lane costs.
fn build(
    arm: Arm,
    block: &Block,
    cell: &Cell,
    d: usize,
    theta: f32,
    len: usize,
) -> (Box<dyn QuantizedKVCache>, usize) {
    let calib = &cell.seqs[0];
    let config = |group: usize| ShardConfig {
        kv_dim: d,
        head_dim: d,
        max_seq_len: len,
        sink_tokens: SINK,
        window_tokens: 0,
        avg_bits_k: block.avg_bits_k,
        v_vq_group_size: group,
        ..ShardConfig::default()
    };
    let lane_bits = |c: &ShardKVCache| match block.lane {
        Lane::Key => c.row_bits(0).0,
        Lane::Value => c.row_bits(0).1,
    };
    match arm {
        Arm::Shipped { group } => {
            let c = shipped(&config(group), calib, theta);
            let bits = lane_bits(&c);
            (Box::new(c), bits)
        }
        Arm::Gauge {
            lane,
            weight,
            group,
            codebook,
        } => {
            // The key budget is whatever the shipped constructor really spends.
            let budget = shipped(&config(group), calib, theta).row_bits(0).0 - 32;
            let norms: Vec<f32> = (0..d).map(|c| cell.gram_all[c * d + c].sqrt()).collect();
            let c = ShardKVCache::from_samples(
                &config(group),
                &GaugeConfig {
                    key: lane,
                    value: lane,
                    key_bits: budget,
                    value_codebook: codebook,
                },
                theta,
                &[LayerSamples {
                    keys: &calib.keys,
                    values: &calib.values,
                    value_weight: weight.then_some(&norms),
                }],
            );
            let bits = lane_bits(&c);
            (Box::new(c), bits)
        }
        Arm::Spectral { bits } => {
            let rows = |x: &[f32]| x.chunks_exact(d).map(<[f32]>::to_vec).collect::<Vec<_>>();
            let c = SpectralQuantKVCache::from_keys(
                &SpectralQuantKVCacheConfig {
                    seed: 42,
                    n_layers: 1,
                    kv_dim: d,
                    max_seq_len: len,
                    lloyd_max_iter: 60,
                    calibration_samples: calib.keys.len() / d,
                    qjl_dim: 16,
                    avg_bits: bits,
                    min_tail_bits: 1,
                    max_bits: 8,
                    wf_min_bits: 1,
                    wf_max_bits: 6,
                    use_water_fill: true,
                },
                &rows(&rotated(&calib.keys, d, theta)),
                &rows(&calib.values),
            );
            (Box::new(c), (bits * d as f32) as usize + 32)
        }
        Arm::Turbo { bits } => (
            Box::new(TurboQuantKVCache::with_config(&TurboQuantKVCacheConfig {
                n_layers: 1,
                kv_dim: d,
                max_seq_len: len,
                seed: 42,
                key_bits: bits,
                val_bits: bits,
            })),
            bits as usize * d + 32,
        ),
        Arm::HybridOct { bits } => (
            Box::new(HybridOctPqKVCache::with_config(&HybridOctPqConfig {
                seed: 42,
                n_layers: 1,
                kv_dim: d,
                max_seq_len: len,
                key_bits: bits,
                val_bits: bits,
                use_joint_rounding: true,
            })),
            bits as usize * d + 32,
        ),
    }
}

#[derive(Clone, Default)]
struct Score {
    bits: usize,
    /// Per family: (row error, row reference, out error, out reference).
    families: [(f64, f64, f64, f64); FAMILIES.len()],
}

fn score(arm: Arm, block: &Block, cell: &Cell, d: usize, theta: f32) -> Score {
    let len = cell.seqs[1..]
        .iter()
        .map(|s| s.keys.len() / d)
        .max()
        .unwrap();
    let (mut cache, bits) = build(arm, block, cell, d, theta, len);
    let mut result = Score {
        bits,
        ..Score::default()
    };
    for (s, slot) in cell.seqs[1..].iter().zip(&mut result.families) {
        let keys = rotated(&s.keys, d, theta);
        let queries = rotated(&s.queries, d, theta);
        let (frame, stored) = match block.lane {
            Lane::Key => (&s.keys, &keys),
            Lane::Value => (&s.values, &s.values),
        };
        cache.reset();
        let mut decoded = stored.clone();
        for (pos, out) in decoded.chunks_exact_mut(d).enumerate().skip(SINK) {
            let row = &stored[pos * d..(pos + 1) * d];
            match block.lane {
                Lane::Key => {
                    cache.store_key(0, pos, row);
                    cache.dequantize_key_into(0, pos, out);
                }
                Lane::Value => {
                    cache.store_value(0, pos, row);
                    cache.dequantize_value_into(0, pos, out);
                }
            }
        }
        // Reference: the spread around the family's own mean, pre-RoPE.
        let body = &frame[SINK * d..];
        let n = (body.len() / d) as f64;
        let mut mean = vec![0.0f64; d];
        for row in body.chunks_exact(d) {
            row.iter()
                .zip(&mut mean)
                .for_each(|(&x, m)| *m += x as f64 / n);
        }
        slot.1 = body
            .chunks_exact(d)
            .flat_map(|r| r.iter().zip(&mean).map(|(&x, m)| (x as f64 - m).powi(2)))
            .sum();
        slot.0 = stored
            .iter()
            .zip(&decoded)
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum();

        let exact = attention(&queries, &keys, &s.values, d);
        let lossy = match block.lane {
            Lane::Key => attention(&queries, &decoded, &s.values, d),
            Lane::Value => attention(&queries, &keys, &decoded, d),
        };
        let diff: Vec<f32> = exact.iter().zip(&lossy).map(|(a, b)| a - b).collect();
        slot.2 = gram_energy(&diff, &cell.gram_one, d);
        slot.3 = gram_energy(&exact, &cell.gram_one, d);
    }
    result
}

/// ns per row for (key store, key load, value store, value load): best of 5
/// round-robin passes, so load on the box hits every arm alike.
fn latency(arms: &[(&str, Arm, Lane)], cell: &Cell, d: usize, theta: f32) {
    println!("\n## latency, ns per row (best of 5 round-robin passes)\n");
    println!("| arm | store | load |\n|---|---|---|");
    let seq = &cell.seqs[1];
    let n = seq.keys.len() / d;
    let keys = rotated(&seq.keys, d, theta);
    let mut caches: Vec<_> = arms
        .iter()
        .map(|(_, arm, lane)| {
            let block = Block {
                title: "",
                lane: *lane,
                avg_bits_k: 4.0,
                arms: &[],
            };
            build(*arm, &block, cell, d, theta, n).0
        })
        .collect();
    let mut best = vec![[f64::MAX; 2]; arms.len()];
    let mut out = vec![0.0f32; d];
    for _ in 0..5 {
        for ((cache, (_, _, lane)), slot) in caches.iter_mut().zip(arms).zip(&mut best) {
            let t = Instant::now();
            for pos in SINK..n {
                let at = pos * d..(pos + 1) * d;
                match lane {
                    Lane::Key => cache.store_key(0, pos, std::hint::black_box(&keys[at])),
                    Lane::Value => cache.store_value(0, pos, std::hint::black_box(&seq.values[at])),
                }
            }
            slot[0] = slot[0].min(t.elapsed().as_nanos() as f64 / (n - SINK) as f64);
            let t = Instant::now();
            for pos in SINK..n {
                match lane {
                    Lane::Key => cache.dequantize_key_into(0, pos, &mut out),
                    Lane::Value => cache.dequantize_value_into(0, pos, &mut out),
                }
                std::hint::black_box(&mut out);
            }
            slot[1] = slot[1].min(t.elapsed().as_nanos() as f64 / (n - SINK) as f64);
        }
    }
    for ((name, _, _), b) in arms.iter().zip(&best) {
        println!("| {name} | {:.0} | {:.0} |", b[0], b[1]);
    }
}

fn main() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    let Ok(bytes) = std::fs::read(&path) else {
        println!("SKIP: no fixture at {FIXTURE}; nothing was measured. See the file header.");
        return;
    };
    let (d, theta, cells) = load(&bytes);
    let digest = blake3::hash(&bytes).to_hex();
    println!(
        "fixture {digest} · {} cells · head_dim {d} · theta {theta}",
        cells.len()
    );
    if digest.as_str() != FIXTURE_BLAKE3 {
        println!("NOTE: not the Bench 1011 capture ({FIXTURE_BLAKE3}); numbers will differ");
    }

    let jobs: Vec<(usize, usize, usize)> = BLOCKS
        .iter()
        .enumerate()
        .flat_map(|(b, block)| (0..block.arms.len()).map(move |a| (b, a)))
        .flat_map(|(b, a)| (0..cells.len()).map(move |c| (b, a, c)))
        .collect();
    let next = AtomicUsize::new(0);
    let done = Mutex::new(vec![Score::default(); jobs.len()]);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some(&(b, a, c)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let i = jobs.iter().position(|j| *j == (b, a, c)).unwrap();
                    let r = score(BLOCKS[b].arms[a].1, &BLOCKS[b], &cells[c], d, theta);
                    done.lock().unwrap()[i] = r;
                }
            });
        }
    });
    let done = done.into_inner().unwrap();

    let mut at = 0;
    for block in BLOCKS {
        println!("\n## {}\n", block.title);
        println!(
            "| arm | bits/row | row | out | out prose | out code | out cjk | cells better than first |"
        );
        println!("|---|---|---|---|---|---|---|---|");
        let first = &done[at..at + cells.len()];
        for (name, _) in block.arms {
            let rows = &done[at..at + cells.len()];
            at += cells.len();
            // Geometric mean over cells: layers differ by orders of magnitude.
            let geo = |f: &dyn Fn(&Score) -> f64| {
                (rows.iter().map(|r| f(r).max(1e-12).ln()).sum::<f64>() / rows.len() as f64).exp()
            };
            let sum = |r: &Score, i: usize| -> f64 {
                let pick = |f: &(f64, f64, f64, f64)| match i {
                    0 => f.0 / f.1,
                    _ => f.2 / f.3,
                };
                r.families.iter().map(pick).sum::<f64>() / FAMILIES.len() as f64
            };
            let better = rows
                .iter()
                .zip(first)
                .filter(|(r, f)| sum(r, 1) < sum(f, 1))
                .count();
            println!(
                "| {name} | {:.0} | {:.4} | {:.4} | {:.4} | {:.4} | {:.4} | {better}/{} |",
                rows.iter().map(|r| r.bits as f64).sum::<f64>() / rows.len() as f64,
                geo(&|r| sum(r, 0)),
                geo(&|r| sum(r, 1)),
                geo(&|r| r.families[0].2 / r.families[0].3),
                geo(&|r| r.families[1].2 / r.families[1].3),
                geo(&|r| r.families[2].2 / r.families[2].3),
                cells.len()
            );
        }
        // Per cell, for the first arm and the plain-mean arm.
        if let Some(mean_arm) = block.arms.iter().position(|(n, _)| *n == "+ mean") {
            let base = at - block.arms.len() * cells.len();
            let line: Vec<String> = cells
                .iter()
                .enumerate()
                .map(|(c, cell)| {
                    let f = |a: usize| {
                        let r = &done[base + a * cells.len() + c];
                        r.families.iter().map(|x| x.2 / x.3).sum::<f64>() / FAMILIES.len() as f64
                    };
                    format!(
                        "L{}h{} {:.4}->{:.4}",
                        cell.layer,
                        cell.head,
                        f(0),
                        f(mean_arm)
                    )
                })
                .collect();
            println!("\nper cell, first arm -> + mean: {}", line.join(" · "));
        }
    }

    latency(
        &[
            ("keys: shipped", KEY_ARMS[0].1, Lane::Key),
            ("keys: + mean", KEY_ARMS[2].1, Lane::Key),
            ("values: shipped", VALUES_2[0].1, Lane::Value),
            ("values: + mean", VALUES_2[2].1, Lane::Value),
            ("values: 8-ch k-means", VALUES_1[0].1, Lane::Value),
            ("values: + mean, E8", VALUES_1[4].1, Lane::Value),
        ],
        &cells[0],
        d,
        theta,
    );
}
