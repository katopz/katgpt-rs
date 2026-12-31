//! ShardKV gauge arms on a planted-carrier fixture (Issue 1295 T1/T2).
//!
//! `x = μ + A·z` with a known `μ` and a known channel spectrum, so the energy a
//! mean subtraction removes is known in closed form. The zero-carrier arm uses
//! the same noise with `μ = 0`: a codec must not win by removing structure that
//! is not there.

use katgpt_core::types::Rng;
use katgpt_kv::shard_kv::{
    GaugeConfig, LaneConfig, LayerSamples, RopeFreqs, ShardConfig, ShardKVCache, ValueCodebook,
    e8_256,
};

const D: usize = 64;
const CALIB: usize = 768;
const HELD: usize = 256;
const THETA: f32 = 10_000.0;
/// `‖μ‖² / Σλ`: the carrier holds 9/10 of a row's energy.
const CARRIER: f32 = 9.0;
/// Independent fixtures behind each reported ratio.
const SEEDS: u64 = 8;

const CENTER: LaneConfig = LaneConfig {
    center: true,
    var_power: 0.0,
};
const OFF: LaneConfig = LaneConfig {
    center: false,
    var_power: 0.0,
};

struct Fixture {
    calib: Vec<f32>,
    held: Vec<f32>,
}

/// Channel variances `0.9^c`, mixed by a Householder reflection so they are not
/// axis-aligned, plus a random-sign carrier of energy `ratio · Σλ`.
fn fixture(ratio: f32, seed: u64) -> Fixture {
    let mut rng = Rng::new(seed);
    let sigma: Vec<f32> = (0..D).map(|c| 0.9f32.powi(c as i32).sqrt()).collect();
    let total: f32 = sigma.iter().map(|s| s * s).sum();
    let level = (ratio * total / D as f32).sqrt();
    let mu: Vec<f32> = (0..D).map(|_| level * rng.normal().signum()).collect();
    let mut u: Vec<f32> = (0..D).map(|_| rng.normal()).collect();
    let norm = u.iter().map(|x| x * x).sum::<f32>().sqrt();
    u.iter_mut().for_each(|x| *x /= norm);
    let mut rows = |n: usize| {
        let mut out = Vec::with_capacity(n * D);
        for _ in 0..n {
            let z: Vec<f32> = sigma.iter().map(|s| s * rng.normal()).collect();
            let p = 2.0 * z.iter().zip(&u).map(|(a, b)| a * b).sum::<f32>();
            out.extend((0..D).map(|c| z[c] - p * u[c] + mu[c]));
        }
        out
    };
    Fixture {
        calib: rows(CALIB),
        held: rows(HELD),
    }
}

fn config(group: usize) -> ShardConfig {
    ShardConfig {
        kv_dim: D,
        head_dim: D,
        max_seq_len: HELD,
        sink_tokens: 0,
        window_tokens: 0,
        v_vq_group_size: group,
        ..ShardConfig::default()
    }
}

fn build(f: &Fixture, group: usize, lane: LaneConfig, codebook: ValueCodebook) -> ShardKVCache {
    ShardKVCache::from_samples(
        &config(group),
        &GaugeConfig {
            key: lane,
            value: lane,
            key_bits: 3 * D,
            value_codebook: codebook,
        },
        THETA,
        &[LayerSamples {
            keys: &f.calib,
            values: &f.calib,
            value_weight: None,
        }],
    )
}

/// Held-out mean squared error of (keys, values), keys stored after RoPE.
fn error(cache: &mut ShardKVCache, held: &[f32]) -> (f64, f64) {
    let mut rope = RopeFreqs::new_with_theta(D, THETA);
    let mut out = vec![0.0f32; D];
    let (mut ek, mut ev) = (0.0f64, 0.0f64);
    let sq = |a: &[f32], b: &[f32]| -> f64 {
        a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum()
    };
    for (pos, row) in held.as_chunks::<D>().0.iter().enumerate() {
        let mut key = row.to_vec();
        rope.apply(&mut key, pos, false);
        cache.store_key(0, pos, &key);
        cache.dequantize_key_into(0, pos, &mut out);
        ek += sq(&key, &out);
        cache.store_value(0, pos, row);
        cache.dequantize_value_into(0, pos, &mut out);
        ev += sq(row, &out);
    }
    (ek, ev)
}

#[test]
fn centering_removes_the_energy_the_fixture_planted() {
    let f = fixture(CARRIER, 1295);
    let rows = CALIB as f64;
    let mut mean = vec![0.0f64; D];
    for row in f.calib.as_chunks::<D>().0 {
        row.iter()
            .zip(&mut mean)
            .for_each(|(&x, m)| *m += x as f64 / rows);
    }
    let total: f64 = f.held.iter().map(|&x| (x as f64).powi(2)).sum();
    let residual: f64 = f
        .held
        .as_chunks::<D>()
        .0
        .iter()
        .flat_map(|r| r.iter().zip(&mean).map(|(&x, m)| (x as f64 - m).powi(2)))
        .sum();
    let expected = 1.0 / (1.0 + CARRIER as f64);
    let ratio = residual / total;
    assert!(
        (ratio / expected - 1.0).abs() < 0.05,
        "residual energy {ratio:.4}, planted {expected:.4}"
    );
}

/// The gain is bounded by the energy ratio (1/10 here). Fitted key codebooks
/// already absorb a constant offset, so the key lane gets part of it back
/// without the gauge; the value lane has no such help.
#[test]
fn centering_wins_with_a_carrier_and_is_neutral_without() {
    for (carrier, key_bar, value_bar) in [(CARRIER, 0.9, 0.15), (0.0, 1.02, 1.02)] {
        // Centered over uncentered error, summed over fixtures: one fixture's
        // ratio moves by a few percent with the Lloyd fits alone.
        let (mut on, mut off) = ((0.0, 0.0), (0.0, 0.0));
        for seed in 0..SEEDS {
            let f = fixture(carrier, 1295 + seed);
            for (lane, total) in [(OFF, &mut off), (CENTER, &mut on)] {
                let (k, v) = error(&mut build(&f, 4, lane, ValueCodebook::Isotropic), &f.held);
                println!("carrier {carrier} seed {seed}: key {k:.3} value {v:.3}");
                *total = (total.0 + k, total.1 + v);
            }
        }
        let (key, value) = (on.0 / off.0, on.1 / off.1);
        println!("carrier {carrier}: key {key:.4} value {value:.4}");
        assert!(key < key_bar, "carrier {carrier}, keys: {key:.4}");
        assert!(value < value_bar, "carrier {carrier}, values: {value:.4}");
    }
}

#[test]
fn key_rows_cost_exactly_the_budget() {
    let f = fixture(CARRIER, 1295);
    for lane in [OFF, CENTER] {
        let cache = build(&f, 8, lane, ValueCodebook::E8);
        assert_eq!(cache.row_bits(0), (3 * D + 32, D + 32));
    }
}

#[test]
fn edge_rows_read_back_correctly() {
    let f = fixture(CARRIER, 1295);
    let mut cache = build(&f, 4, CENTER, ValueCodebook::Isotropic);
    let mut out = vec![1.0f32; D];
    cache.dequantize_value_into(0, 5, &mut out);
    assert!(
        out.iter().all(|&x| x == 0.0),
        "unstored slot must read zero"
    );

    // Decode-streaming rows bypass the gauge on both sides.
    cache.mark_prefill_done(10);
    let row = &f.held[..D];
    cache.store_key(0, 12, row);
    cache.store_value(0, 12, row);
    for lane in 0..2 {
        match lane {
            0 => cache.dequantize_key_into(0, 12, &mut out),
            _ => cache.dequantize_value_into(0, 12, &mut out),
        }
        let err: f32 = row.iter().zip(&out).map(|(a, b)| (a - b).powi(2)).sum();
        let energy: f32 = row.iter().map(|x| x * x).sum();
        assert!(err < 1e-2 * energy, "lane {lane}: {}", err / energy);
    }
}

#[test]
fn e8_codebook_is_the_first_shell_plus_axes_at_fitted_radii() {
    let cb = e8_256(1.0);
    let points: Vec<&[f32]> = cb.as_chunks::<8>().0.iter().map(|p| &p[..]).collect();
    assert_eq!(points.len(), 256);
    let norm = |p: &[f32]| p.iter().map(|x| x * x).sum::<f32>().sqrt();
    let (r_in, r_out) = (norm(points[0]), norm(points[255]));
    assert!(points[..16].iter().all(|p| (norm(p) - r_in).abs() < 1e-4));
    assert!(points[16..].iter().all(|p| (norm(p) - r_out).abs() < 1e-4));
    // Each E8 root has exactly 56 neighbours at 60 degrees.
    for a in &points[16..] {
        let near = points[16..]
            .iter()
            .filter(|b| {
                let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
                (dot / (r_out * r_out) - 0.5).abs() < 1e-3
            })
            .count();
        assert_eq!(near, 56);
    }
    // The pinned radii are the Lloyd fixed point on Gaussian blocks.
    let mut rng = Rng::new(7);
    let (mut sum, mut count) = ([0.0f64; 2], [0usize; 2]);
    for _ in 0..8192 {
        let x: [f32; 8] = std::array::from_fn(|_| rng.normal());
        let (best, _) = points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                (
                    i,
                    x.iter().zip(*p).map(|(a, b)| (a - b).powi(2)).sum::<f32>(),
                )
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let p = points[best];
        let shell = usize::from(best >= 16);
        sum[shell] += (x.iter().zip(p).map(|(a, b)| a * b).sum::<f32>() / norm(p)) as f64;
        count[shell] += 1;
    }
    let fitted = [sum[0] / count[0] as f64, sum[1] / count[1] as f64];
    println!("fitted radii {fitted:?}, pinned [{r_in}, {r_out}]");
    assert!((fitted[0] / r_in as f64 - 1.0).abs() < 0.02, "{fitted:?}");
    assert!((fitted[1] / r_out as f64 - 1.0).abs() < 0.02, "{fitted:?}");
}
