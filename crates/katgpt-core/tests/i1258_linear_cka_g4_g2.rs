//! Issue 1258 — the linear-CKA scorer's G4 (zero-alloc steady state) and
//! G2 (micro-bench vs the naive n×n-Gram baseline) gates.
//!
//! Integration file because the G4 gate needs the global CountingAllocator
//! (`tests/common/mod.rs` pattern — a `#[global_allocator]` cannot live
//! inside a lib unit-test module). `required-features = ["diagnostics"]`
//! protects the reader; this file carries NO `#![cfg]` (the green-zero
//! rule — the row guarantees the feature at build time).
//!
//! G2 runs only under `#[ignore]` (a timing cell):
//! `cargo test -p katgpt-core --release --features diagnostics \
//!    --test i1258_linear_cka_g4_g2 g2 -- --ignored --nocapture`

#[path = "common/mod.rs"]
mod common;

use katgpt_core::data_probe::{LinearCkaScratch, linear_cka_into};
use std::hint::black_box;
use std::sync::atomic::Ordering;

counting_allocator!();

/// The fixture shape the G2 bar names: n=1024 items, d=512 state dims,
/// df=512 target dims — the regime where the cross-covariance form's
/// O(n·d²) beats the naive O(n²·d) Gram construction.
const N: usize = 1024;
const D: usize = 512;
const DF: usize = 512;

fn lcg_f32(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (((*state >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
}

fn make_h(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n * d).map(|_| lcg_f32(&mut s)).collect()
}

fn make_f(n: usize, df: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n * df).map(|_| lcg_f32(&mut s) as f64).collect()
}

/// G4: zero allocations in the steady state — the scratch is sized once at
/// construction and every call writes in place.
#[test]
fn g4_zero_alloc_steady_state() {
    let h = make_h(N, D, 0x1258);
    let f = make_f(N, DF, 0x1259);
    let mut scratch = LinearCkaScratch::with_capacity(N, D, DF);

    // warm call (also proves the fixture reaches the main path)
    let warm = linear_cka_into(&h, &f, N, D, DF, &mut scratch);
    assert!(
        warm.value.is_finite(),
        "fixture must reach the main path, not the guard"
    );

    // Issue-714: a dead counter reports 0 for everything — prove it counts
    assert_counter_is_live();

    let before = ALLOC_COUNT.load(Ordering::SeqCst);
    let v = linear_cka_into(black_box(&h), black_box(&f), N, D, DF, &mut scratch);
    black_box(v.value);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst) - before;
    assert!(v.value.is_finite());
    assert_eq!(
        allocs, 0,
        "steady-state linear_cka_into allocated {allocs} times"
    );
}

/// The naive baseline the G2 bar prices against: materialize both n×n
/// Grams from the raw features, symmetric-center, fold ascending. The
/// cross-covariance form must win or tie; a loss demotes the
/// implementation, not the primitive.
fn naive_gram_cka(h: &[f32], f: &[f64], n: usize, d: usize, df: usize) -> f64 {
    let mut kx = vec![0.0f64; n * n];
    let mut ky = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let mut sx = 0.0f64;
            for t in 0..d {
                sx += h[i * d + t] as f64 * h[j * d + t] as f64;
            }
            kx[i * n + j] = sx;
            kx[j * n + i] = sx;
            let mut sy = 0.0f64;
            for t in 0..df {
                sy += f[i * df + t] * f[j * df + t];
            }
            ky[i * n + j] = sy;
            ky[j * n + i] = sy;
        }
    }
    let center = |k: &[f64]| -> Vec<f64> {
        let mut c = vec![0.0f64; n * n];
        let mut row_sums = vec![0.0f64; n];
        let mut total = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let v = k[i * n + j];
                row_sums[i] += v;
                total += v;
            }
        }
        let m = total / (n * n) as f64;
        for i in 0..n {
            for j in 0..n {
                c[i * n + j] = k[i * n + j] - row_sums[i] / n as f64 - row_sums[j] / n as f64 + m;
            }
        }
        c
    };
    let ca = center(&kx);
    let cb = center(&ky);
    let mut cross = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            cross += ca[i * n + j] * cb[i * n + j];
            na += ca[i * n + j] * ca[i * n + j];
            nb += cb[i * n + j] * cb[i * n + j];
        }
    }
    if na <= 0.0 || nb <= 0.0 {
        return 0.0;
    }
    cross / na.sqrt() / nb.sqrt()
}

/// G2 micro-bench: n=1024, d=512 — the feature-space form vs the naive
/// n×n-Gram baseline. Win-or-tie bar at the PINNED shape (ratio ≤ 1.10
/// — the margin absorbs scheduler noise at the algebraic tie point; a
/// real loss demotes the implementation), plus an informational second
/// point in the win regime (n=2048, same d — where the O(n·d²)/O(n²·d)
/// MAC ratio 3d/n is the point of the form). RELEASE-only: run with
/// `--release --ignored`. Black-boxed at both ends (inputs and results)
/// so LTO cannot satisfy the bar with absent work.
#[test]
#[ignore = "release-only timing cell — cargo test -p katgpt-core --release --features diagnostics --test i1258_linear_cka_g4_g2 g2 -- --ignored --nocapture"]
fn g2_microbench_vs_naive_gram() {
    bench_shape(N, D, DF);
    bench_shape(2 * N, D, DF);
}

fn bench_shape(n: usize, d: usize, df: usize) {
    let h = black_box(make_h(n, d, 0x125A));
    let f = black_box(make_f(n, df, 0x125B));
    let mut scratch = LinearCkaScratch::with_capacity(n, d, df);

    // correctness cross-check first: both forms agree to fp noise
    let ours = linear_cka_into(&h, &f, n, d, df, &mut scratch);
    let naive = naive_gram_cka(&h, &f, n, d, df);
    assert!(
        (ours.value - naive).abs() < 1e-9,
        "forms disagree at the bench shape: {} vs {}",
        ours.value,
        naive
    );

    // interleaved arms (A/B alternating, 5 rounds) — the sequential-AB
    // discipline (a ratio of two sequentially-timed arms measures the box)
    let mut ours_us = Vec::with_capacity(5);
    let mut naive_us = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        let v = linear_cka_into(black_box(&h), black_box(&f), n, d, df, &mut scratch);
        black_box(v.value);
        ours_us.push(t0.elapsed().as_secs_f64() * 1e6);

        let t1 = std::time::Instant::now();
        let nv = naive_gram_cka(black_box(&h), black_box(&f), n, d, df);
        black_box(nv);
        naive_us.push(t1.elapsed().as_secs_f64() * 1e6);
    }
    ours_us.sort_by(|a, b| a.total_cmp(b));
    naive_us.sort_by(|a, b| a.total_cmp(b));
    let ours_med = ours_us[2];
    let naive_med = naive_us[2];
    let ratio = ours_med / naive_med;
    println!(
        "g2 linear-CKA n={n} d={d}: feature-form median {:.0} µs, naive-Gram median {:.0} µs, ratio {:.3}×",
        ours_med, naive_med, ratio
    );
    if n == N {
        assert!(
            ratio <= 1.10,
            "cross-covariance form LOST to the naive Gram baseline at the pinned shape ({:.3}× > 1.10) — demote the implementation",
            ratio
        );
    }
}
