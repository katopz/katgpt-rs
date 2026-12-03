//! Issue 1259 T1/T2 — sheaf-curvature diagnostic perf cells (config-time
//! cadence; the GOAT/promotion gates stay open until a consumer lane claims
//! them — the ungoat law).
//!
//! Cells (mean of ITERS, `--nocapture` prints; no bars asserted — this is the
//! standing latency + alloc census the consumer lane reads):
//!
//! - **T1 defect+curvature** — `restriction_defect_into` +
//!   `exterior_derivative` over grid_2d(64, 8) (504 edges, 217 faces) with a
//!   twisted edge: the config-time cost of the localization read.
//! - **T2 disagreement→triage** — `disagreement_cochain_into` +
//!   `hodge_triage` over the same complex at the ADMM state: the
//!   convergence-check cost (the `_into` path is the zero-alloc contract;
//!   the triage's internal CG allocates — disclosed, cold-lane).
//!
//! # Run
//!
//! ```bash
//! CARGO_TARGET_DIR=/tmp/i1259 \
//! cargo bench -p katgpt-dec --features sheaf_curvature \
//!   --bench bench_1259_sheaf_curvature -- --nocapture
//! ```

#![cfg(feature = "sheaf_curvature")]

#[path = "../tests/common/counting_allocator.rs"]
mod counting_allocator;

use katgpt_dec::{
    AdmmScratch, CellComplex, CochainField, LocalObjective, SheafMaps, connection_curvature,
    curvature_mass, disagreement_cochain_into, restriction_defect, restriction_defect_into,
};
use std::hint::black_box;
use std::sync::atomic::Ordering;
use std::time::Instant;

counting_allocator!();

const ITERS: usize = 200;

/// grid_2d(64, 8) with edge 0's head map twisted to −1 (identity otherwise).
fn twisted_complex() -> (CellComplex, SheafMaps) {
    let cx = CellComplex::grid_2d(64, 8);
    let mut maps = SheafMaps::identity(&cx, 1, 1);
    maps.maps[1] = -1.0;
    maps.is_identity = false;
    (cx, maps)
}

fn main() {
    println!("== Issue 1259 T1/T2 sheaf-curvature cells (grid_2d(64,8), {ITERS} iters) ==");
    let (cx, maps) = twisted_complex();
    println!(
        "complex: {} v, {} e, {} f, d_v=d_e=1",
        cx.n_vertices(),
        cx.n_edges(),
        cx.n_faces()
    );

    // ---- T1: defect + curvature ------------------------------------------
    let mut defect = CochainField::zeros(1, cx.n_edges(), 1);
    restriction_defect_into(&maps, &mut defect);
    let t0 = Instant::now();
    let mut allocs = 0i64;
    for _ in 0..ITERS {
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        black_box(restriction_defect(black_box(&maps)));
        allocs += ALLOC_COUNT.load(Ordering::SeqCst) as i64;
    }
    let per = t0.elapsed().as_secs_f64() / ITERS as f64;
    println!(
        "T1 defect:            {:>8.2} µs/call   allocs/call {:>3}   (into: zero-alloc)",
        per * 1e6,
        allocs / ITERS as i64
    );
    let kappa = connection_curvature(&cx, &maps);
    let t0 = Instant::now();
    for _ in 0..ITERS {
        black_box(katgpt_dec::exterior_derivative(
            black_box(&cx),
            black_box(&defect),
        ));
    }
    let per = t0.elapsed().as_secs_f64() / ITERS as f64;
    println!(
        "T1 curvature (d c):   {:>8.2} µs/call   mass {:.3}",
        per * 1e6,
        curvature_mass(&kappa)
    );

    // ---- T2: disagreement + triage ----------------------------------------
    // Drive a few ADMM rounds so the primal state is non-trivial.
    let total = cx.n_vertices();
    let objective = LocalObjective::DiagonalQuadratic {
        diag_q: vec![1.0; total],
        q: vec![0.0; total],
    };
    let mut primal_x = CochainField::zeros(0, cx.n_vertices(), 1);
    let init: Vec<f32> = (0..total).map(|i| ((i % 5) as f32) * 0.25 - 0.5).collect();
    let mut consensus_z = CochainField::from_vec(0, 1, init);
    let mut dual_u = CochainField::zeros(0, cx.n_vertices(), 1);
    let mut scratch = AdmmScratch::new(&cx, 1, 1);
    for _ in 0..5 {
        katgpt_dec::sheaf_admm_step(
            &cx,
            &maps,
            &mut primal_x,
            &mut consensus_z,
            &mut dual_u,
            &objective,
            1.0,
            0.05,
            20,
            &mut scratch,
        );
    }
    let mut delta = CochainField::zeros(1, cx.n_edges(), 1);
    let t0 = Instant::now();
    for _ in 0..ITERS {
        disagreement_cochain_into(&cx, &maps, &primal_x, &mut delta);
        black_box(&delta);
    }
    let per = t0.elapsed().as_secs_f64() / ITERS as f64;
    println!(
        "T2 disagreement (_into): {:>6.2} µs/call   zero-alloc",
        per * 1e6
    );
    let t0 = Instant::now();
    let mut allocs = 0i64;
    for _ in 0..ITERS {
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        let d = katgpt_dec::disagreement_cochain(
            black_box(&cx),
            black_box(&maps),
            black_box(&primal_x),
        );
        black_box(katgpt_dec::hodge_triage(black_box(&cx), &d));
        allocs += ALLOC_COUNT.load(Ordering::SeqCst) as i64;
    }
    let per = t0.elapsed().as_secs_f64() / ITERS as f64;
    println!(
        "T2 disagreement+triage:  {:>6.2} µs/call   allocs/call {:>3}  (CG allocs — cold lane)",
        per * 1e6,
        allocs / ITERS as i64
    );
}
