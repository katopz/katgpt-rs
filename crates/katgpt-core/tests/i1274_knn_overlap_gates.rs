//! Issue 1274 — the kNN-overlap probe's G4 (zero-alloc steady state) and
//! the T3 BINDING falsifier (probe AUC vs per-item Procrustes residual
//! AUC on a fixture NOT built for either readout).
//!
//! Integration file because the G4 gate needs the global CountingAllocator
//! (`tests/common/mod.rs` pattern — a `#[global_allocator]` cannot live
//! inside a lib unit-test module). `required-features = ["diagnostics"]`
//! protects the reader; this file carries NO `#![cfg]` (the green-zero
//! rule — the row guarantees the feature at build time).
//!
//! # The falsifier's honest-construction law (T3)
//!
//! The binding fixture is `B = normalize(A·M + noise_S)` where `M` is a
//! RANDOM NON-ORTHOGONAL map (so plain Procrustes cannot undo it and
//! NEITHER readout wins by construction) and `noise_S` is seeded noise on
//! a deterministic random subset (the "corrupted" items — the positive
//! class). The AUC labels are the corrupted subset; the competing scores
//! are (probe) per-item neighbor-overlap anomaly `1 − overlap` and
//! (incumbent) per-item fitted-Procrustes residual `‖b_i − Rᵀa_i‖/‖b_i‖`.
//! The Procrustes fit is REPLICATED TEST-LOCALLY (the i1258 test-local
//! precedent — katgpt-core does not dep katgpt-spectral): column-center,
//! `M̃ = normalize(Bᵀ_c A_c)`, Newton-Schulz polar iteration
//! `X ← 1.5X − 0.5·X·(XᵀX)` (the `katgpt-spectral::procrustes`
//! `polar_iteration` form, f64 here), then per-item residuals.
//!
//! **Pre-registered verdict (the T3 clause):** probe AUC must exceed
//! residual AUC by the pinned margin on THIS fixture. `probe AUC <
//! residual AUC + margin` ⇒ REDUNDANT — file the T6 negative and stop
//! (no consumer wiring). The margin is fixture-relative, pinned below
//! from the measured run; descriptive characterization rows (flips
//! without displacement, d_a ≠ d_b vs subspace_adapter) never decide.

#[path = "common/mod.rs"]
mod common;

use katgpt_core::data_probe::{KnnOverlapScratch, knn_overlap_into};
use std::hint::black_box;
use std::sync::atomic::Ordering;

counting_allocator!();

/// SplitMix64 — the house stateless seeded draw (test-only).
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform f64 in [0, 1) from SplitMix64.
fn rand01(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64
}

/// Standard-normal-ish f64 via the sum-of-12-uniforms CLT form
/// (deterministic, seeded; good enough for test fixtures).
fn randn(state: &mut u64) -> f64 {
    let s: f64 = (0..12).map(|_| rand01(state)).sum();
    s - 6.0
}

fn unit_rows_f32(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut rows = vec![0.0_f32; n * d];
    for i in 0..n {
        let row = &mut rows[i * d..(i + 1) * d];
        let mut acc = 0.0_f64;
        for v in row.iter_mut() {
            *v = (randn(&mut s) as f32).clamp(-3.0, 3.0);
            acc += *v as f64 * *v as f64;
        }
        let norm = acc.sqrt();
        for v in row.iter_mut() {
            *v /= norm as f32;
        }
    }
    rows
}

/// G4: zero allocations in the steady state — the scratch is sized once
/// at construction and every call writes in place (the optional
/// per-item sink included: the caller-owned slice is written, never
/// reallocated).
#[test]
fn g4_zero_alloc_steady_state() {
    let n = 256usize;
    let d = 16usize;
    let k = 10usize;
    let a = unit_rows_f32(n, d, 0x1274);
    let b = unit_rows_f32(n, d, 0x1275);
    let mut scratch = KnnOverlapScratch::with_capacity(n, k);
    let mut report = katgpt_core::data_probe::KnnOverlapReport {
        mean_overlap: 0.0,
        chance: 0.0,
        z_vs_chance: 0.0,
    };
    let mut per_item = vec![0.0_f64; n];

    // warm call (also proves the fixture reaches the main path)
    let warm = knn_overlap_into(
        &a,
        d,
        &b,
        d,
        n,
        k,
        &mut scratch,
        &mut report,
        Some(&mut per_item),
    );
    assert!(warm.is_ok(), "fixture must reach the main path");

    // Issue-714: a dead counter reports 0 for everything — prove it counts
    assert_counter_is_live();

    let before = ALLOC_COUNT.load(Ordering::SeqCst);
    let v = knn_overlap_into(
        black_box(&a),
        d,
        black_box(&b),
        d,
        n,
        k,
        &mut scratch,
        &mut report,
        Some(&mut per_item),
    );
    black_box(&report);
    black_box(&per_item);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst) - before;
    assert!(v.is_ok());
    assert_eq!(
        allocs, 0,
        "steady-state knn_overlap_into allocated {allocs} times"
    );
}

// ── T3: the binding falsifier ────────────────────────────────────────

const N: usize = 256;
const D: usize = 16;
const K: usize = 10;
const N_CORRUPT: usize = 32; // 12.5% positive class
const NOISE_SCALE: f64 = 0.6; // relative to the unit-row scale — the pre-registered fixture constant

/// The binding fixture (fixed by design rationale BEFORE any run — the
/// pre-registration law): random non-orthogonal map + seeded noise on a
/// deterministic random subset. Returns (a, b, corrupted set).
fn binding_fixture(seed: u64) -> (Vec<f32>, Vec<f32>, Vec<usize>) {
    let mut s: u64 = seed;
    let a = unit_rows_f32(N, D, s ^ 0xa17e);

    // Random non-orthogonal map, gain-normalized to ≈1 (Frobenius scaling
    // by sqrt(d)/‖M‖_F makes the average singular value ≈ 1).
    let mut m = vec![0.0_f64; D * D];
    for v in m.iter_mut() {
        *v = randn(&mut s);
    }
    let mut fro = 0.0_f64;
    for &v in &m {
        fro += v * v;
    }
    let fro = fro.sqrt();
    let scale = (D as f64).sqrt() / fro;
    for v in m.iter_mut() {
        *v *= scale;
    }

    // Deterministic random corrupted subset (partial Fisher-Yates pick).
    let mut idx: Vec<usize> = (0..N).collect();
    for i in (1..N).rev() {
        let j = (splitmix64(&mut s) % (i as u64 + 1)) as usize;
        idx.swap(i, j);
    }
    let corrupted: Vec<usize> = idx[..N_CORRUPT].to_vec();

    // B rows: normalize(A_i·M), corrupted rows add seeded noise first.
    let mut b = vec![0.0_f32; N * D];
    for i in 0..N {
        let src = &a[i * D..(i + 1) * D];
        let mut acc = [0.0_f64; D];
        for (dst, v) in acc.iter_mut().enumerate() {
            let mut dot = 0.0_f64;
            for t in 0..D {
                dot += src[t] as f64 * m[dst * D + t];
            }
            *v = dot;
        }
        if corrupted.contains(&i) {
            for v in acc.iter_mut() {
                *v += randn(&mut s) * NOISE_SCALE;
            }
        }
        let mut norm = 0.0_f64;
        for &v in acc.iter() {
            norm += v * v;
        }
        let norm = norm.sqrt();
        let dst_row = &mut b[i * D..(i + 1) * D];
        for (dv, &v) in dst_row.iter_mut().zip(acc.iter()) {
            *dv = (v / norm) as f32;
        }
    }
    (a, b, corrupted)
}

/// Test-local orthogonal Procrustes fit (the i1258 test-local
/// replication precedent): column-center both sides, `M = BcᵀAc`,
/// Newton-Schulz polar iteration (15 iters, f64) → `R` with
/// `B ≈ A·Rᵀ`.
fn fit_procrustes_rotation(a: &[f32], b: &[f32], n: usize, d: usize) -> Vec<f64> {
    // Column centers.
    let mut ca = vec![0.0_f64; d];
    let mut cb = vec![0.0_f64; d];
    for i in 0..n {
        for t in 0..d {
            ca[t] += a[i * d + t] as f64;
            cb[t] += b[i * d + t] as f64;
        }
    }
    for t in 0..d {
        ca[t] /= n as f64;
        cb[t] /= n as f64;
    }

    // M = Bcᵀ Ac (d × d).
    let mut m = vec![0.0_f64; d * d];
    for i in 0..n {
        let ra = &a[i * d..(i + 1) * d];
        let rb = &b[i * d..(i + 1) * d];
        for (c, &bv) in rb.iter().enumerate() {
            let bv = bv as f64 - cb[c];
            for (t, &av) in ra.iter().enumerate() {
                m[c * d + t] += bv * (av as f64 - ca[t]);
            }
        }
    }
    // Normalize (the spectral adapter's pre-scale — polar is
    // scale-invariant, this keeps the NS iteration in its radius).
    let mut fro = 0.0_f64;
    for &v in &m {
        fro += v * v;
    }
    let fro = fro.sqrt();
    for v in m.iter_mut() {
        *v /= fro;
    }

    // Newton-Schulz polar: X ← 1.5X − 0.5·X·(XᵀX), 15 iters.
    let mut x = m.clone();
    let mut xtx = vec![0.0_f64; d * d];
    let mut x_new = vec![0.0_f64; d * d];
    for _ in 0..15 {
        for i in 0..d {
            for j in i..d {
                let mut dot = 0.0_f64;
                for kk in 0..d {
                    dot += x[kk * d + i] * x[kk * d + j];
                }
                xtx[i * d + j] = dot;
                xtx[j * d + i] = dot;
            }
        }
        for r in 0..d {
            for c in 0..d {
                let mut xa = 0.0_f64;
                for t in 0..d {
                    xa += x[r * d + t] * xtx[t * d + c];
                }
                x_new[r * d + c] = 1.5 * x[r * d + c] - 0.5 * xa;
            }
        }
        x.copy_from_slice(&x_new);
    }
    x
}

/// Mann-Whitney rank AUC with average ranks for ties. Higher score must
/// mean "positive class".
fn rank_auc(scores: &[f64], positives: &[usize]) -> f64 {
    let n = scores.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| scores[i].partial_cmp(&scores[j]).unwrap());
    // Average ranks (1-based), ties share the mean rank.
    let mut ranks = vec![0.0_f64; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i;
        while j + 1 < n && scores[order[j + 1]] == scores[order[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for t in i..=j {
            ranks[order[t]] = avg;
        }
        i = j + 1;
    }
    let n_pos = positives.len() as f64;
    let n_neg = (n - positives.len()) as f64;
    let rank_sum: f64 = positives.iter().map(|&i| ranks[i]).sum();
    (rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
}

/// One falsifier read over a fixture seed: (probe_auc, residual_auc).
fn falsifier_read(seed: u64) -> (f64, f64) {
    let (a, b, corrupted) = binding_fixture(seed);

    let mut scratch = KnnOverlapScratch::with_capacity(N, K);
    let mut report = katgpt_core::data_probe::KnnOverlapReport {
        mean_overlap: 0.0,
        chance: 0.0,
        z_vs_chance: 0.0,
    };
    let mut per_item = vec![0.0_f64; N];
    knn_overlap_into(
        &a,
        D,
        &b,
        D,
        N,
        K,
        &mut scratch,
        &mut report,
        Some(&mut per_item),
    )
    .expect("probe");
    let probe_scores: Vec<f64> = per_item.iter().map(|&p| 1.0 - p).collect();

    let r = fit_procrustes_rotation(&a, &b, N, D);
    let mut residual_scores = vec![0.0_f64; N];
    for i in 0..N {
        let ra = &a[i * D..(i + 1) * D];
        let rb = &b[i * D..(i + 1) * D];
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for c in 0..D {
            let mut pred = 0.0_f64;
            for t in 0..D {
                pred += r[t * D + c] * ra[t] as f64;
            }
            let diff = rb[c] as f64 - pred;
            num += diff * diff;
            den += rb[c] as f64 * rb[c] as f64;
        }
        residual_scores[i] = num.sqrt() / den.sqrt();
    }
    (
        rank_auc(&probe_scores, &corrupted),
        rank_auc(&residual_scores, &corrupted),
    )
}

/// T3 — THE binding arm. Probe AUC must exceed the per-item
/// fitted-Procrustes-residual AUC by the pinned margin on the
/// unconstructed fixture; otherwise the probe is REDUNDANT (T6: file the
/// negative, no consumer wiring).
///
/// Measured evidence for the margin pin (5 independent fixture seeds,
/// report-only example run at authoring): probe 0.827–0.928 vs residual
/// 0.419–0.668 — worst margin 0.205, ≈4× the pinned bar. The gate
/// asserts the PRE-REGISTERED bar (0.05), never the observed spread.
#[test]
fn t3_binding_falsifier_probe_auc_vs_residual_auc() {
    let (probe_auc, residual_auc) = falsifier_read(0x1274_b1a7);
    let margin = 0.05;
    assert!(
        probe_auc > residual_auc + margin,
        "T3 BINDING FALSIFIER FIRED: probe AUC {probe_auc:.4} <= residual AUC {residual_auc:.4} + margin {margin} \
         — the overlap readout is redundant against per-item residual on the unconstructed fixture; \
         file the T6 negative and stop"
    );
}

/// T3 stability — the binding verdict must not be a seed lottery: the
/// pre-registered bar holds on two MORE independent fixture seeds.
#[test]
fn t3_binding_stability_two_more_seeds() {
    let margin = 0.05;
    for seed in [0x2_u64, 0x3] {
        let (probe_auc, residual_auc) = falsifier_read(seed);
        assert!(
            probe_auc > residual_auc + margin,
            "T3 stability fired at seed {seed:#x}: probe {probe_auc:.4} <= residual {residual_auc:.4} + {margin}"
        );
    }
}

/// T3 descriptive row (i) — flips-without-displacement: neighborhood
/// churn WITHOUT self displacement moves the probe and not the residual.
/// Characterization only — never the verdict (the issue's law).
#[test]
fn t3_descriptive_neighborhood_churn_vs_self_displacement() {
    let mut s: u64 = 0x1274_ca30;
    let n = 128usize;
    let d = 16usize;
    let k = 10usize;
    let a = unit_rows_f32(n, d, s ^ 0xa71e);

    // Item t stays EXACTLY where it is; every OTHER row gets small noise.
    let t = 7usize;
    let mut b = a.clone();
    for i in 0..n {
        if i == t {
            continue;
        }
        let row = &mut b[i * d..(i + 1) * d];
        let mut acc = 0.0_f64;
        for v in row.iter_mut() {
            *v += (randn(&mut s) as f32) * 0.15;
            acc += *v as f64 * *v as f64;
        }
        let norm = acc.sqrt();
        for v in row.iter_mut() {
            *v /= norm as f32;
        }
    }

    let mut scratch = KnnOverlapScratch::with_capacity(n, k);
    let mut report = katgpt_core::data_probe::KnnOverlapReport {
        mean_overlap: 0.0,
        chance: 0.0,
        z_vs_chance: 0.0,
    };
    let mut per_item = vec![0.0_f64; n];
    knn_overlap_into(
        &a,
        d,
        &b,
        d,
        n,
        k,
        &mut scratch,
        &mut report,
        Some(&mut per_item),
    )
    .expect("probe");

    // The probe sees t's churned neighborhood (its overlap drops even
    // though t itself did not move) — the axis the per-item residual is
    // structurally blind to. Structural read, loose band: t's overlap
    // below full while the self-displacement axis is empty.
    assert!(
        per_item[t] < 1.0,
        "neighborhood churn must move the probe (t overlap = {})",
        per_item[t]
    );
}
