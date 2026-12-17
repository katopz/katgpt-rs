//! Issue 1276 T4d — G4 zero-alloc gate for the pattern-fit apply paths.
//!
//! Own test binary (the `source_adapter_alloc_check` / bench_612
//! convention): a global counting allocator cannot share a binary with
//! tests that allocate in parallel — their allocations would land inside
//! this test's delta and flake the bar.
//!
//! Both surfaces under gate: [`pattern_direction_into`] (T1) and
//! [`pattern_filter_consistency_into`] (T2) — caller-owned scratch only,
//! no `Vec` in either call path.

#![cfg(feature = "canon_pattern_fit")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use katgpt_canon::pattern_fit::{
    FilterConsistencyScratch, FitKind, PatternDirectionFit, pattern_direction_into,
    pattern_filter_consistency_into,
};

static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

const DIM: usize = 32;
const ROWS: usize = 16;

#[test]
fn pattern_fit_apply_paths_zero_alloc() {
    // Synthetic rows: class means split along a dyadic direction, rows
    // carry exact-cancelling jitter (allocation behaviour is
    // data-independent — only shapes matter; the value-level bars live in
    // the in-file T4 matrix).
    let mut pos = [0.0f32; DIM * ROWS];
    let mut neg = [0.0f32; DIM * ROWS];
    for r in 0..ROWS {
        for k in 0..DIM {
            let jitter = if r % 2 == 0 {
                1.0f32 / 1024.0
            } else {
                -1.0f32 / 1024.0
            };
            pos[r * DIM + k] = (k as f32) / 16.0 + jitter;
            neg[r * DIM + k] = -(k as f32) / 16.0 + jitter;
        }
    }

    let mut means_pos = [0.0f64; DIM];
    let mut means_neg = [0.0f64; DIM];
    let mut direction = [0.0f64; DIM];
    let before_fit = ALLOC_COUNT.load(Ordering::Relaxed);
    let fit = pattern_direction_into(
        &pos,
        &neg,
        DIM,
        &mut means_pos,
        &mut means_neg,
        &mut direction,
    )
    .expect("fixture must fit");
    let after_fit = ALLOC_COUNT.load(Ordering::Relaxed);
    assert_eq!(after_fit, before_fit, "pattern_direction_into allocated");
    assert_eq!(fit.kind, FitKind::Pattern);

    // The filter: any finite direction (the gate's allocation behaviour is
    // shape-only — use the pattern itself, the round-trip case).
    let filter = direction;
    let mut y = [0.0f64; DIM];
    let before_gate = ALLOC_COUNT.load(Ordering::Relaxed);
    let cos = pattern_filter_consistency_into(
        &pos,
        &neg,
        DIM,
        &filter,
        &direction,
        FilterConsistencyScratch {
            means_pos: &mut means_pos,
            means_neg: &mut means_neg,
            y: &mut y,
        },
    )
    .expect("fixture must score");
    let after_gate = ALLOC_COUNT.load(Ordering::Relaxed);
    assert_eq!(
        after_gate, before_gate,
        "pattern_filter_consistency_into allocated"
    );
    // The pattern-as-filter consistency is genuinely < 1 here (anisotropic
    // rows: the pattern direction is NOT its own Σ⁻¹Δ) — the honest sanity
    // bound is the cosine's range, never 1. The value-level bars live in
    // the in-file T4 matrix.
    assert!(
        cos.is_finite() && cos <= 1.0 && cos > 0.0,
        "cosine range sanity: cos {cos}"
    );

    // Stamp the consistency onto the artifact (the T3 record law) and
    // confirm no allocation rides the stamp (a Copy field write).
    let fit = PatternDirectionFit {
        kind: fit.kind,
        norm: fit.norm,
        filter_consistency: Some(cos),
    };
    assert_eq!(fit.filter_consistency, Some(cos));
    assert_eq!(
        ALLOC_COUNT.load(Ordering::Relaxed),
        after_gate,
        "record stamp allocated"
    );
}
