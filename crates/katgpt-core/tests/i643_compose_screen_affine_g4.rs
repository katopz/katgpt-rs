#![cfg(feature = "diagnostics")]
//! Plan 643 T2.1 — the G4 zero-alloc canary over the affine leg's decision
//! path.
//!
//! Separate test binary (the `#[global_allocator]` convention — crate-binary-
//! unique). The counting allocator wraps System; [`AffineScratch::new`] is
//! the ONE permitted allocation (the caller-owned scratch construction);
//! everything after it — `push_row`, `propagate_to_fixpoint`, the fixed
//! reads — must allocate ZERO. Row construction ([`AffineRow::new`]) is
//! `Copy`-only by design and is inside the tracked window too.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TRACKING: AtomicUsize = AtomicUsize::new(0);

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) == 1 {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static A: Counting = Counting;

use katgpt_core::compose_screen::{
    AffineRow, AffineScratch, AffineSense, CarrierKind, InterfaceRecord, LabelId, MAX_ROWS,
};

#[test]
fn the_affine_decision_path_allocates_zero_after_scratch_construction() {
    // Warm: any lazy one-time machinery settles OUTSIDE the tracked window
    // (the bind alone suffices — the scratch carries no Drop types).
    let warm = AffineScratch::new();
    let _ = &warm;
    ALLOC_COUNT.store(0, Ordering::Relaxed);
    TRACKING.store(1, Ordering::Relaxed);

    // The ONE permitted allocation: the scratch itself.
    let mut scratch = AffineScratch::new();
    let after_scratch = ALLOC_COUNT.load(Ordering::Relaxed);
    TRACKING.store(0, Ordering::Relaxed);
    assert!(
        after_scratch <= 1,
        "scratch construction allocates at most once, measured {after_scratch}"
    );

    // Everything after construction is inside the zero-alloc law. Build a
    // system with real work for the fixpoint: bounds extraction, pins,
    // a rational solve, contradiction and overflow arms.
    let mut box_rows = [None; 2];
    AffineRow::bounds_rows(
        &InterfaceRecord::try_new_bounded(LabelId(1), [0; 8], CarrierKind::Scalar, (0, 4))
            .expect("bounds"),
        0,
        &mut box_rows,
    )
    .expect("in range");

    TRACKING.store(1, Ordering::Relaxed);

    for r in box_rows.into_iter().flatten() {
        scratch.push_row(r).expect("under budget");
    }
    scratch
        .push_row(AffineRow::new(&[(0, 1)], AffineSense::Eq, 2, "pin").expect("row"))
        .expect("under budget");
    scratch
        .push_row(AffineRow::new(&[(1, 2), (2, 1)], AffineSense::Eq, 5, "rational").expect("row"))
        .expect("under budget");
    scratch
        .push_row(AffineRow::new(&[(3, 1)], AffineSense::Eq, 3, "x3").expect("row"))
        .expect("under budget");
    scratch
        .push_row(AffineRow::new(&[(3, 1), (4, 1)], AffineSense::Eq, 7, "sum34").expect("row"))
        .expect("under budget");
    // An overflow arm the propagation refuses typed (never wrapped).
    let huge = 1i128 << 100;
    scratch
        .push_row(AffineRow::new(&[(5, huge)], AffineSense::Eq, 1, "huge-pin").expect("row"))
        .expect("under budget");
    scratch
        .push_row(
            AffineRow::new(&[(5, 1), (6, huge)], AffineSense::Eq, 0, "huge-recv").expect("row"),
        )
        .expect("under budget");
    let _ =
        scratch.push_row(AffineRow::new(&[(7, 1)], AffineSense::Le, 1, "extra-row").expect("row"));

    let verdict = scratch.propagate_to_fixpoint();
    // The budget row landed before the cap was reached (well under
    // MAX_ROWS), so the run proceeds to the overflow arm.
    assert!(
        matches!(
            verdict,
            katgpt_core::compose_screen::PropagateVerdict::Overflow { .. }
        ),
        "the overflow arm fires inside the same tracked window: {verdict:?}"
    );
    let _ = scratch.fixed_value(3);
    let _ = scratch.rows().len();

    let allocs = ALLOC_COUNT.load(Ordering::Relaxed);
    TRACKING.store(0, Ordering::Relaxed);
    assert_eq!(
        allocs, 0,
        "the affine decision path (push/propagate/read) allocated {allocs} times"
    );

    // And the budget refusal itself is reachable + alloc-free: fill the
    // scratch to MAX_ROWS in a second scratch, all inside the window.
    TRACKING.store(1, Ordering::Relaxed);
    let mut full = AffineScratch::new();
    for _ in 0..MAX_ROWS {
        full.push_row(AffineRow::new(&[(7, 1)], AffineSense::Le, 1, "filler").expect("row"))
            .expect("within budget");
    }
    let refused =
        full.push_row(AffineRow::new(&[(7, 1)], AffineSense::Le, 1, "over").expect("row"));
    let budget_allocs = ALLOC_COUNT.load(Ordering::Relaxed);
    TRACKING.store(0, Ordering::Relaxed);
    assert!(refused.is_err(), "the cap refuses");
    assert_eq!(
        budget_allocs, 0,
        "fill-to-cap + refusal allocated {budget_allocs} times"
    );
}
