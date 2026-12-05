//! Issue 1257 G2 — the overlay's apply latency gate (informational floor,
//! the sync_bank_goat G2b convention): ns/apply stated ABSOLUTELY beside
//! the box state (load average + cores), skipped LOUD on an oversubscribed
//! box — a contaminated number is a deferral, never a pass.
//!
//! The cost model the module docs claim: apply is one second-moment
//! unpack + two norm folds + one D×D saxpy + one re-normalization —
//! O(D²) with no allocation (the G4 gate proves the zero-alloc half).

use std::time::Instant;

use katgpt_types::plastic_overlay::PlasticOverlay;
use katgpt_types::sync_bank::SyncBank;

/// The box-state guard, verbatim posture from sync_bank_goat.rs.
fn skip_if_box_loaded(test_name: &str) -> bool {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let load = match std::fs::read_to_string("/proc/loadavg").or_else(|_| {
        let out = std::process::Command::new("sh")
            .arg("-c")
            .arg("uptime")
            .output();
        out.map(|o| {
            let text = String::from_utf8_lossy(&o.stdout).into_owned();
            text.split("load averages:")
                .nth(1)
                .and_then(|rest| {
                    rest.split_whitespace()
                        .next()
                        .and_then(|f| f.parse::<f64>().ok())
                })
                .unwrap_or(0.0)
                .to_string()
        })
        .map_err(|_| ())
    }) {
        Ok(text) => text
            .split_whitespace()
            .next()
            .and_then(|f| f.parse::<f64>().ok())
            .unwrap_or(0.0),
        Err(_) => 0.0,
    };
    if load > cores as f64 * 2.0 {
        println!(
            "SKIP {test_name}: box load {load:.2} > {} (cores×2) — a latency number under this load is a measurement of the scheduler, not the kernel. Re-run on a quiet box.",
            cores as f64 * 2.0
        );
        return true;
    }
    println!("box state: load {load:.2} / {cores} cores (quiet-enough window)");
    false
}

fn apply_ns_per<const D: usize, const K: usize>(iters: u32) -> f64 {
    let ladder: [f32; K] = std::array::from_fn(|i| [0.25f32, 0.0625, 0.015625][i % 3]);
    let mut bank = SyncBank::<D, K>::new(ladder);
    let mut w = vec![0.0f32; D * D];
    for i in 0..D {
        w[i * D + i] = 1.0;
        if i + 1 < D {
            w[i * D + i + 1] = 0.25;
        }
    }
    let overlay = PlasticOverlay::<D, K>::new(&w, 0);
    let mut z = [0.5f32; D];
    for (i, v) in z.iter_mut().enumerate() {
        *v = 0.3 + (i % 9) as f32 * 0.05;
    }
    for _ in 0..1_000u32 {
        bank.observe(&z);
    }
    let mut p = vec![0.0f32; D * D];
    let mut g = vec![0.0f32; D * D];
    let mut sink = 0.0f32;
    // warmup the apply path too
    for _ in 0..1_000u32 {
        let applied = overlay.apply_into(&bank, &mut p, &mut g, true);
        sink += applied.dose_norm;
    }
    let start = Instant::now();
    for _ in 0..iters {
        let applied = overlay.apply_into(&bank, &mut p, &mut g, true);
        sink += applied.dose_norm;
    }
    let elapsed = start.elapsed().as_secs_f64();
    std::hint::black_box(sink);
    elapsed / iters as f64 * 1e9
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "latency gate — run with --release (debug numbers are meaningless)"
)]
fn g2_apply_latency_d8_sub_microsecond() {
    if skip_if_box_loaded("g2_apply_latency_d8") {
        return;
    }
    let ns = apply_ns_per::<8, 3>(200_000);
    assert!(
        ns < 2_000.0,
        "D=8 apply {ns:.1} ns exceeds the 2 µs ceiling (observe is sub-µs; apply ≈ 2-4× observe)"
    );
    println!("plastic_overlay apply D=8 K=3: {ns:.1} ns/apply (ceiling 2000 ns)");
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "latency gate — run with --release (debug numbers are meaningless)"
)]
fn g2_apply_latency_d64_microsecond_class() {
    if skip_if_box_loaded("g2_apply_latency_d64") {
        return;
    }
    let ns = apply_ns_per::<64, 3>(50_000);
    assert!(
        ns < 20_000.0,
        "D=64 apply {ns:.1} ns exceeds the 20 µs ceiling (O(D²) over the widened repr)"
    );
    println!("plastic_overlay apply D=64 K=3: {ns:.1} ns/apply (ceiling 20000 ns)");
}
