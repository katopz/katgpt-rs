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

#[test]
fn the_fm_eliminates_allocates_zero_after_scratch_construction() {
    use katgpt_core::compose_screen::{FeasibilityVerdict, MAX_ROWS};

    // Warm outside the window.
    let warm = AffineScratch::new();
    let _ = &warm;

    // One scratch, four eliminate postures, all inside the tracked
    // window: feasible (with witness extraction), infeasible (conflict
    // sink), nonlinear (omission arm), budget (pair blowup). The
    // eliminator's whole working state is fixed-capacity stack arrays.
    let mut scratch = AffineScratch::new();
    for (a, b, rhs, sense) in [
        (0i128, 1i128, 4i128, AffineSense::Ge),
        (0, 1, 9, AffineSense::Le),
        (1, 1, 7, AffineSense::Eq),
    ] {
        scratch
            .push_row(AffineRow::new(&[(a as u32, b)], sense, rhs, "fm-g4").expect("row"))
            .expect("under budget");
    }

    TRACKING.store(1, Ordering::Relaxed);
    match scratch.eliminate(&[]) {
        FeasibilityVerdict::Feasible { witness } => {
            let _ = witness.value_of(0);
            let _ = witness.value_of(1);
            let _ = witness.value_of(2);
            let _ = witness.len();
            for _ in witness.iter() {}
        }
        other => panic!("expected Feasible, got {other:?}"),
    }
    match scratch.eliminate(&["nl:quad", "nl:disjunction"]) {
        FeasibilityVerdict::UndecidableNonlinear { omitted } => {
            let _ = omitted.labels();
            let _ = omitted.total();
        }
        other => panic!("expected UndecidableNonlinear, got {other:?}"),
    }
    // Infeasible: x0 ≥ 5 against x0 ≤ 3.
    let mut bad = AffineScratch::new();
    bad.push_row(AffineRow::new(&[(0, 1)], AffineSense::Ge, 5, "lo").expect("row"))
        .unwrap();
    bad.push_row(AffineRow::new(&[(0, 1)], AffineSense::Le, 3, "hi").expect("row"))
        .unwrap();
    match bad.eliminate(&[]) {
        FeasibilityVerdict::Infeasible { conflict } => {
            let _ = conflict.labels();
        }
        other => panic!("expected Infeasible, got {other:?}"),
    }
    // Budget: the 400-pair blowup (20 upper + 20 lower on x0 with the
    // varying terms spread across x2/x3 so the pair rows stay distinct).
    let mut big = AffineScratch::new();
    for i in 0..20i128 {
        big.push_row(
            AffineRow::new(&[(0, 1), (2, i + 1)], AffineSense::Le, 10, "up").expect("row"),
        )
        .expect("under budget");
        big.push_row(
            AffineRow::new(&[(0, -1), (3, i + 1)], AffineSense::Le, 5, "dn").expect("row"),
        )
        .expect("under budget");
    }
    match big.eliminate(&[]) {
        FeasibilityVerdict::UndecidableBudget { rows, .. } => assert_eq!(rows, MAX_ROWS),
        other => panic!("expected UndecidableBudget, got {other:?}"),
    }

    let allocs = ALLOC_COUNT.load(Ordering::Relaxed);
    TRACKING.store(0, Ordering::Relaxed);
    assert_eq!(
        allocs, 0,
        "the FM decision path (feasible/nonlinear/infeasible/budget) allocated {allocs} times"
    );
}

#[test]
fn the_chain_fold_allocates_zero_after_assembler_construction() {
    use katgpt_core::compose_screen::{
        ChainAssembler, ChainNode, DimensionPowers, FeasibilityVerdict, assemble_chain,
    };

    // Warm outside the window.
    let warm = ChainAssembler::new();
    let _ = &warm;
    ALLOC_COUNT.store(0, Ordering::Relaxed);

    // The ONE permitted allocation: the assembler's scratch construction.
    let mut asm = ChainAssembler::new();
    let after_asm = ALLOC_COUNT.load(Ordering::Relaxed);
    TRACKING.store(0, Ordering::Relaxed);
    assert!(
        after_asm <= 1,
        "assembler construction allocates at most once, measured {after_asm}"
    );

    // A bounded two-node chain (the fixture's [0,2] shape): records are
    // caller-owned fixed-capacity values; the fold is intern + row-push
    // + FM — all stack-only by construction.
    let d: DimensionPowers = [0; 8];
    let bounded = |label: u16, min: i64, max: i64| {
        InterfaceRecord::try_new_bounded(LabelId(label), d, CarrierKind::Scalar, (min, max))
            .expect("ordered bounds")
    };
    let r_t1 = bounded(1, 0, 100);
    let r_t2a = bounded(2, 0, 10);
    let r_t2b = bounded(2, 0, 12);
    let r_t4 = bounded(4, 0, 5);
    let rec_a = [r_t1, r_t2a];
    let rec_b = [r_t2b, r_t4];
    let prov_a: [(&'static str, &'static str); 2] = [("g4:lo1", "g4:hi1"), ("g4:lo2", "g4:hi2")];
    let prov_b: [(&'static str, &'static str); 2] = [("g4:lo3", "g4:hi3"), ("g4:lo4", "g4:hi4")];
    let nodes = [
        ChainNode {
            records: &rec_a,
            provenance: &prov_a,
        },
        ChainNode {
            records: &rec_b,
            provenance: &prov_b,
        },
    ];

    TRACKING.store(1, Ordering::Relaxed);
    let verdict = assemble_chain(&nodes, &mut asm).expect("well-formed");
    match &verdict {
        FeasibilityVerdict::Feasible { witness } => {
            let _ = witness.value_of(0);
            let _ = witness.value_of(1);
            let _ = witness.value_of(2);
        }
        other => panic!("expected Feasible, got {other:?}"),
    }
    let allocs = ALLOC_COUNT.load(Ordering::Relaxed);
    TRACKING.store(0, Ordering::Relaxed);
    assert_eq!(allocs, 0, "the chain fold allocated {allocs} times");
}
