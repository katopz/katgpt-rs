//! Plan 642 — the `ane_m2_numerics` oracle gate (separate binary:
//! `#[global_allocator]` is crate-binary-unique — `counting_allocator!()`).
//!
//! Carries three legs:
//!
//! - **G4 alloc-free** — the dot path (`m2_dot` / `m2_matmul_into` /
//!   `m2_conv_into`) allocates ZERO at steady state: pure bit math over
//!   caller slices, fixed windows, no scratch.
//! - **G2 latency** (`#[ignore]` — run at release with the box-state
//!   preflight: `cargo test --release -p katgpt-core --features diagnostics
//!   --test ane_m2_numerics_gates g2 -- --ignored --nocapture`) — per-ELEMENT
//!   ns/MAC at K ∈ {64, 1024, 16384} against the pre-registered ceiling of
//!   **≤ 5 ns/MAC** (an instrument budget: sequential integer fold, decode +
//!   grid-round + add per element; 16k → ~80 µs/dot is fine). The scalar
//!   reference IS the contract; vectorized twins are out of scope.
//! - **Golden spot checks** — the supersession pair (wide+ones and the tile
//!   probe) plus the bias-first sticky through the public API, so this
//!   binary cannot pass while the in-module battery is wrong (the count is
//!   asserted by the tests themselves, never exit-0-read).

#![cfg(feature = "diagnostics")]

#[path = "common/mod.rs"]
mod common;
counting_allocator!();

use katgpt_core::ane_m2_numerics::{
    AneGeneration, f32_to_f16_rne, m2_conv_into, m2_dot, m2_dot_epilogue, m2_matmul_into,
};

const G: AneGeneration = AneGeneration::M2H14g;

fn f16(v: f32) -> u16 {
    f32_to_f16_rne(v)
}

#[test]
fn g4_dot_path_alloc_free() {
    assert_counter_is_live();
    let x: Vec<u16> = (0..4096).map(|i| f16((i % 7 - 3) as f32)).collect();
    let w: Vec<u16> = (0..4096).map(|i| f16(((i * 3) % 5 - 2) as f32)).collect();
    // Warm any lazy state once, outside the measured window.
    let _ = m2_dot(G, &x, &w);
    let mut out = vec![0u16; 16];
    m2_matmul_into(G, &x[..64], &w[..16], &mut out, 8, 8, 2);
    let mut conv = vec![0u16; 33];
    m2_conv_into(G, &x[..64], &w[..32], &mut conv);

    let (_, allocs) = alloc_delta(|| {
        let _ = m2_dot(G, &x, &w);
        m2_matmul_into(G, &x[..64], &w[..16], &mut out, 8, 8, 2);
        m2_conv_into(G, &x[..64], &w[..32], &mut conv);
    });
    assert_eq!(
        allocs, 0,
        "the M2 oracle's dot path must be alloc-free (got {allocs})"
    );
}

/// DIFFERING golden 1 through the public API: 4096 + 1024×1.0 → 5120 (the
/// M1-model reads 5116 — the supersession the corpus battery pins).
#[test]
fn golden_wide_plus_ones() {
    let mut x = vec![f16(4096.0)];
    x.extend(vec![f16(1.0); 1024]);
    let w = vec![f16(1.0); x.len()];
    assert_eq!(m2_dot(G, &x, &w), f16(5120.0));
}

/// DIFFERING goldens 2–5: the tile probe keeps all 16 ones at and past the
/// M1 cliff (4096 / 8000 / 16000 / 30000).
#[test]
fn golden_tile_probe_cliff() {
    for b in [4096.0f32, 8000.0, 16000.0, 30000.0] {
        let mut x = Vec::new();
        for _ in 0..16 {
            x.extend([f16(b), f16(-b), f16(1.0)]);
        }
        let w = vec![f16(1.0); x.len()];
        assert_eq!(m2_dot(G, &x, &w), f16(16.0), "tile probe at B = {b}");
    }
}

/// DIFFERING golden 8 through the public API: bias-first ordering sticks at
/// +Inf (a bias-last epilogue would read 2e4 with no overflow).
#[test]
fn golden_epilogue_sticky() {
    let x = [f16(2e4), f16(-2e4)];
    let w = [f16(1.0), f16(1.0)];
    assert_eq!(m2_dot_epilogue(G, &x, &w, 2e4, 0.0, false), 0x7C00);
}

/// G2 latency: per-ELEMENT ns/MAC at K ∈ {64, 1024, 16384}, ceiling
/// **≤ 5 ns/MAC** (pre-registered in Plan 642 T1.5). #[ignore]d — a
/// measurement, run at release with the box-state preflight's PROVENANCE
/// line quoted beside any published number.
#[test]
#[ignore]
fn g2_ns_per_mac_latency() {
    fn ns_per_mac(k: usize, rounds: u32) -> f64 {
        let x: Vec<u16> = (0..k).map(|i| f16((i % 9 - 4) as f32)).collect();
        let w: Vec<u16> = (0..k).map(|i| f16(((i * 7) % 11 - 5) as f32)).collect();
        // Warm.
        let _ = m2_dot(G, &x, &w);
        let mut best = f64::INFINITY;
        for _ in 0..rounds {
            let t0 = std::time::Instant::now();
            let mut acc = 0u64;
            for _ in 0..8 {
                acc = acc.wrapping_add(m2_dot(G, &x, &w) as u64);
            }
            let wall = t0.elapsed().as_secs_f64();
            assert_ne!(acc, u64::MAX, "dead-result guard");
            let per = wall / 8.0;
            if per < best {
                best = per;
            }
        }
        best / k as f64 * 1e9
    }
    for k in [64usize, 1024, 16384] {
        let ns = ns_per_mac(k, 64);
        println!("g2 ane_m2_numerics: K = {k:>6} → {ns:.3} ns/MAC");
        assert!(
            ns <= 5.0,
            "G2 bar FAILED: {ns:.3} ns/MAC > 5.0 at K = {k} (pre-registered ceiling, Plan 642 T1.5)"
        );
    }
}
