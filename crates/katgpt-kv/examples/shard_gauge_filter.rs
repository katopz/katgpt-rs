//! Pipe filter: store + load real rows through ShardKV, for the deployed-path
//! half of Bench 1011. `scripts/kv_capture/deployed_retention.py` patches a
//! model's key and value projections to go through this process, so the numbers
//! come from the codec itself and not from a port of it.
//!
//! Little-endian protocol on stdin/stdout. Setup: `u32` cells, head_dim,
//! calibration rows, max rows; `f32` rope_theta; then per cell the calibration
//! keys (pre-RoPE, adjacent pairs) and values. Then requests until EOF: `u32`
//! cell, lane (0 key, 1 value), rows; `f32` rows. Each answer is the same
//! number of `f32` rows.
//!
//! Usage: `shard_gauge_filter <shipped|fitted|mean> <avg key bits> <value group>`

use std::io::{self, BufReader, BufWriter, Read, Write};

use katgpt_kv::shard_kv::{
    GaugeConfig, LaneConfig, LayerSamples, RopeFreqs, ShardCalibration, ShardConfig, ShardKVCache,
    ValueCodebook,
};
use katgpt_spectral::spectral::calibrate_eigenbasis;

fn u32s<const N: usize>(r: &mut impl Read) -> io::Result<[usize; N]> {
    let mut out = [0usize; N];
    for x in &mut out {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        *x = u32::from_le_bytes(b) as usize;
    }
    Ok(out)
}

fn f32s(r: &mut impl Read, n: usize) -> io::Result<Vec<f32>> {
    let mut b = vec![0u8; 4 * n];
    r.read_exact(&mut b)?;
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn build(arm: &str, cfg: &ShardConfig, theta: f32, keys: &[f32], values: &[f32]) -> ShardKVCache {
    let d = cfg.kv_dim;
    let unit: Vec<Vec<f32>> = keys
        .chunks_exact(d)
        .map(|r| {
            let n = r.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            r.iter().map(|x| x / n).collect()
        })
        .collect();
    let c = calibrate_eigenbasis(&unit, d);
    let shipped = ShardKVCache::from_calibration(
        cfg,
        &[ShardCalibration {
            k_eigenvectors: c.eigenvectors,
            k_eigenvalues: c.eigenvalues,
            head_dim: d,
            k_d_eff: c.d_eff,
        }],
    )
    .with_rope_theta(theta);
    let center = match arm {
        "shipped" => return shipped,
        "fitted" => false,
        "mean" => true,
        other => panic!("unknown arm {other}"),
    };
    let lane = LaneConfig {
        center,
        var_power: 0.0,
    };
    ShardKVCache::from_samples(
        cfg,
        &GaugeConfig {
            key: lane,
            value: lane,
            key_bits: shipped.row_bits(0).0 - 32,
            value_codebook: ValueCodebook::Calibrated,
        },
        theta,
        &[LayerSamples {
            keys,
            values,
            value_weight: None,
        }],
    )
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [arm, bits, group] = args.as_slice() else {
        panic!("usage: shard_gauge_filter <shipped|fitted|mean> <avg key bits> <value group>");
    };
    let mut stdin = BufReader::with_capacity(1 << 20, io::stdin().lock());
    let mut stdout = BufWriter::with_capacity(1 << 20, io::stdout().lock());

    let [cells, d, calib, max_rows] = u32s::<4>(&mut stdin)?;
    let theta = f32s(&mut stdin, 1)?[0];
    let cfg = ShardConfig {
        kv_dim: d,
        head_dim: d,
        max_seq_len: max_rows,
        window_tokens: 0,
        avg_bits_k: bits.parse().expect("avg key bits"),
        v_vq_group_size: group.parse().expect("value group"),
        ..ShardConfig::default()
    };
    let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..cells)
        .map(|_| Ok((f32s(&mut stdin, calib * d)?, f32s(&mut stdin, calib * d)?)))
        .collect::<io::Result<_>>()?;
    let mut caches: Vec<ShardKVCache> = Vec::with_capacity(cells);
    for batch in rows.chunks(8) {
        std::thread::scope(|s| {
            let workers: Vec<_> = batch
                .iter()
                .map(|(k, v)| s.spawn(|| build(arm, &cfg, theta, k, v)))
                .collect();
            caches.extend(workers.into_iter().map(|w| w.join().expect("build")));
        });
    }
    let (kb, vb) = caches[0].row_bits(0);
    eprintln!("{arm}: {cells} cells, first cell {kb} key + {vb} value bits per row");

    let mut rope = RopeFreqs::new_with_theta(d, theta);
    let mut out = vec![0.0f32; d];
    while let Ok([cell, lane, n]) = u32s::<3>(&mut stdin) {
        let mut x = f32s(&mut stdin, n * d)?;
        let cache = &mut caches[cell];
        for (pos, row) in x.chunks_exact_mut(d).enumerate() {
            if lane == 0 {
                rope.apply(row, pos, false);
                cache.store_key(0, pos, row);
                cache.dequantize_key_into(0, pos, &mut out);
                rope.apply(&mut out, pos, true);
            } else {
                cache.store_value(0, pos, row);
                cache.dequantize_value_into(0, pos, &mut out);
            }
            row.copy_from_slice(&out);
        }
        for v in &x {
            stdout.write_all(&v.to_le_bytes())?;
        }
        stdout.flush()?;
    }
    Ok(())
}
