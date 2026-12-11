//! Issue 1267 T-gate — the trajectory-lineage cell over the resnet18-cifar10
//! zoo's epoch checkpoints (the round-2 re-specified gate, size-matched
//! within-architecture).
//!
//! Corpus: `<root>/eval-zoo-resnet18-cifar10/models/model_NN/{epoch,step}_K.safetensors`
//! — EPOCH_ROWS × 10 trajectories (default epoch set {0, 25, 50}, env
//! `I1267_EPOCHS` overrides, comma-separated). Every row shares one
//! architecture and parameter count, so the size-only baseline is NULL by
//! construction (its distances are identically 0 → p = 1, it can never
//! reject) — the FAIL rule is therefore: the signature must reject at
//! α = 0.05 on its own, one-sided, 10,000 trajectory-label permutations,
//! seed 1267 (deterministic SplitMix64).
//!
//! Metric: cosine distance over the [`katgpt_dec::lattice_signature`] pooled
//! 22-dim fingerprint (the Issue-1263 primitive, the real DEC arm — never a
//! reimplementation). Within-trajectory score = mean pairwise cosine distance
//! over a trajectory's epoch rows; cross-trajectory score = mean pairwise
//! cosine distance over rows from DIFFERENT trajectories. Hypothesis (the
//! atlas's lineage claim on its home contrast): WITHIN < CROSS.
//!
//! One-sided permutation: shuffle trajectory labels 10,000× (seed 1267),
//! recompute mean-within − mean-cross, p = fraction of permutations with
//! statistic ≤ observed (lower = within more compact; the atlas claim needs
//! observed strictly below the permutation null at α).
//!
//! Runs the SAME safetensors F32 reader as `i1263_zoo_eval` (I64 narrowed
//! through f64 — the BN counter; F16/BF16/I8 refuse loud — the epoch corpus
//! is plain F32 per checkpoints.parquet).
//!
//! Run: `cargo run --release -p katgpt-dec --example i1267_epoch_lineage_gate -- <zoo_root>`
//! (defaults to `<repo>/.raw_i1267/eval-zoo-resnet18-cifar10`).

use katgpt_dec::lattice_signature::{
    LayerSignature, SIGNATURE_DIMS, lattice_field_into, layer_signature, pool_signature,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Shared corpus plumbing (same reader contract as i1263_zoo_eval).
// ---------------------------------------------------------------------------

include!("include/i1263_zoo_eval_reader.rs");

// ---------------------------------------------------------------------------
// Permutation machinery — deterministic, seed 1267 (SplitMix64).
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

/// Fisher–Yates using the seeded stream (sequential, deterministic).
fn shuffled(labels: &mut [usize], rng: &mut SplitMix64) {
    for i in (1..labels.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        labels.swap(i, j);
    }
}

/// Mean pairwise cosine distance (the i1263 arm's metric, f64 fold).
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..a.len() {
        dot += (a[i] as f64) * (b[i] as f64);
        na += (a[i] as f64) * (a[i] as f64);
        nb += (b[i] as f64) * (b[i] as f64);
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        ((dot / denom) as f32).clamp(-1.0, 1.0)
    }
}

/// Mean within-trajectory and cross-trajectory pairwise cosine distances over
/// the row set, given a trajectory-label assignment.
fn within_cross(dec: &[[f32; SIGNATURE_DIMS]], labels: &[usize]) -> (f64, f64) {
    let n = dec.len();
    let (mut within_sum, mut within_n) = (0.0f64, 0usize);
    let (mut cross_sum, mut cross_n) = (0.0f64, 0usize);
    for i in 0..n {
        for j in (i + 1)..n {
            let d = 1.0 - cosine(&dec[i], &dec[j]) as f64;
            if labels[i] == labels[j] {
                within_sum += d;
                within_n += 1;
            } else {
                cross_sum += d;
                cross_n += 1;
            }
        }
    }
    (
        within_sum / within_n.max(1) as f64,
        cross_sum / cross_n.max(1) as f64,
    )
}

fn main() {
    let root = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".raw_i1267/eval-zoo-resnet18-cifar10"));
    let epochs: Vec<usize> = std::env::var("I1267_EPOCHS")
        .unwrap_or_else(|_| "0,25,50".to_string())
        .split(',')
        .map(|s| s.trim().parse::<usize>().expect("I1267_EPOCHS: bad number"))
        .collect();
    let perms: u64 = std::env::var("I1267_PERMS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10_000);

    // Load: 10 trajectories × the epoch slice.
    let mut dec: Vec<[f32; SIGNATURE_DIMS]> = Vec::new();
    let mut traj: Vec<usize> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut load_errs: Vec<String> = Vec::new();
    let t_all = std::time::Instant::now();
    let mut sign_secs = 0.0f64;
    for m in 0..10usize {
        for &e in &epochs {
            let p = root
                .join("models")
                .join(format!("model_{m:02}"))
                .join(format!("epoch_{e:03}.safetensors"));
            match read_safetensors(&p) {
                Ok(tensors) => {
                    let t0 = std::time::Instant::now();
                    let mut layers: Vec<LayerSignature> = Vec::with_capacity(tensors.len());
                    let mut field: Vec<f32> = Vec::new();
                    for (_name, t) in &tensors {
                        let (rows, width) = rows_width(&t.shape);
                        let (r, c) = lattice_field_into(&t.data, rows, width, &mut field);
                        layers.push(layer_signature(&field, r, c));
                    }
                    let mut pooled = [0.0f32; SIGNATURE_DIMS];
                    pool_signature(&layers, &mut pooled);
                    sign_secs += t0.elapsed().as_secs_f64();
                    dec.push(pooled);
                    traj.push(m);
                    names.push(format!("model_{m:02}/epoch_{e:03}"));
                }
                Err(e) => load_errs.push(e),
            }
        }
    }
    println!(
        "loaded {} epoch rows ({:.1}s wall, {:.1}s signing)",
        dec.len(),
        t_all.elapsed().as_secs_f32(),
        sign_secs
    );
    for e in &load_errs {
        println!("  LOAD-ERR: {e}");
    }
    let want = 10 * epochs.len();
    if dec.len() != want {
        println!(
            "REFUSAL: corpus incomplete ({}/{want} epoch rows)",
            dec.len()
        );
        std::process::exit(2);
    }

    // Run digest (the G3-style determinism pin: FNV-1a over the pooled
    // signatures in row order).
    let mut h: u64 = 0xcbf29ce484222325;
    for x in &dec {
        for v in x.iter() {
            for b in v.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
    }
    println!("RUN digest: {h:016x} (rows: {:?})", names);

    // Observed statistic: within − cross (NEGATIVE supports the lineage claim).
    let (w_obs, c_obs) = within_cross(&dec, &traj);
    let stat_obs = w_obs - c_obs;
    println!("observed: within={w_obs:.6} cross={c_obs:.6} stat(within-cross)={stat_obs:.6}");

    // Permutation null.
    let mut rng = SplitMix64(1267);
    let mut labels: Vec<usize> = traj.clone();
    let mut ge = 0u64; // permutations with stat <= observed (within even more compact)
    for _ in 0..perms {
        shuffled(&mut labels, &mut rng);
        let (w, c) = within_cross(&dec, &labels);
        if (w - c) <= stat_obs {
            ge += 1;
        }
    }
    let p = (ge as f64 + 1.0) / (perms as f64 + 1.0); // add-one (exact Monte-Carlo p)
    println!(
        "permutation: {perms} draws, {ge} at-or-below observed, one-sided p = {p:.6} (seed 1267)"
    );

    // Verdict: the FAIL rule is the signature must reject ON ITS OWN (the
    // size-only baseline is null here — p = 1 by construction, never a
    // comparator).
    if p < 0.05 {
        println!(
            "VERDICT: GATE PASS — signature rejects at α=0.05 one-sided; the atlas's \
             lineage claim HOLDS on its size-matched within-architecture home contrast."
        );
    } else {
        println!(
            "VERDICT: GATE FAIL — p={p:.6} ≥ 0.05; the 22-dim signature does NOT separate \
             within- from cross-trajectory geometry on its home contrast. Measured FAIL of \
             the atlas's lineage claim on this contrast (closed negative per the issue's \
             pre-registered rule; the fallback cross-zoo contrast is NOT opened by a miss)."
        );
    }
}
