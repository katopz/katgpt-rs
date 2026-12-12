#![cfg(feature = "diagnostics")]
//! Plan 643 T2.3 — the soundness battery over the Fourier–Motzkin
//! feasibility leg ([`compose_screen::fm`]).
//!
//! The kernel's claim: a `Feasible` verdict never claims feasible where
//! the end-to-end constraint set is infeasible — every witness satisfies
//! every original row EXACTLY, and a planted violating chain is caught.
//! The battery pins that claim from four independent directions:
//!
//! 1. **Witness plug-in** over a deterministic corpus (no RNG): every
//!    `Feasible` verdict's witness evaluates every original row exactly
//!    (rational arithmetic, no floats).
//! 2. **Brute-force cross-check** on bounded integer grids: an
//!    `Infeasible` verdict must have NO satisfying grid point, and a
//!    grid-satisfying system must never read `Infeasible` (the two
//!    directions the grid can decide).
//! 3. **Planted violating chains** are caught with the ORIGINAL rows as
//!    the certificate.
//! 4. **Algebraic pins** (the katgpt-dec `d∘d` tradition): the verdict
//!    is invariant under variable renaming, and constraint grouping —
//!    (A,B)+C vs A+(B+C) — is verdict- and witness-invariant (the
//!    feasibility leg's associativity pin; the guarantee fold gets its
//!    own at T3).
//!
//! ⛔ No soundness claim is made for any CONSUMER-side fixture-evidence
//! leg — that stays measured-evidence at the consumer (Plan 453 G4);
//! the kernel proves only the interface + feasibility algebra.

use katgpt_core::compose_screen::{
    AffineRow, AffineScratch, AffineSense, FeasibilityVerdict, FeasibilityWitness, FixedRational,
    MAX_ROWS,
};

/// Exact rational evaluation of one row at a witness — `Σ c·x SENSE rhs`
/// over `i128` numerators/denominators (den > 0), reduced each step.
/// Test-scale magnitudes only (the corpus keeps coefficients and values
/// small); this is the battery's oracle, not kernel code.
fn row_holds_at(row: &AffineRow, w: &FeasibilityWitness) -> bool {
    let mut acc = (0i128, 1i128);
    for &(v, c) in row.terms() {
        let val = w.value_of(v).unwrap_or(FixedRational { num: 0, den: 1 });
        let n = c * val.num;
        let d = val.den;
        let num = acc.0 * d + n * acc.1;
        let den = acc.1 * d;
        let g = gcd_u128(num.unsigned_abs().max(1), den.unsigned_abs().max(1));
        acc = (num / g as i128, den / g as i128);
    }
    let rhs_scaled = row.rhs() * acc.1;
    match row.sense() {
        AffineSense::Eq => acc.0 == rhs_scaled,
        AffineSense::Le => acc.0 <= rhs_scaled,
        AffineSense::Ge => acc.0 >= rhs_scaled,
    }
}

const fn gcd_u128(a: u128, b: u128) -> u128 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn row(coeffs: &[(u32, i128)], sense: AffineSense, rhs: i128, label: &'static str) -> AffineRow {
    AffineRow::new(coeffs, sense, rhs, label).expect("test row")
}

/// Run elimination on a fresh scratch built from `rows`.
fn eliminate(rows: &[AffineRow]) -> FeasibilityVerdict {
    let mut s = AffineScratch::new();
    for r in rows {
        s.push_row(*r).expect("corpus rows stay under the cap");
    }
    s.eliminate(&[])
}

// ── 1. witness plug-in over a deterministic corpus ──

#[test]
fn every_feasible_witness_satisfies_every_row_exactly() {
    // Deterministic enumeration: 2-variable systems over small
    // coefficient/rhs values, every sense combination. No RNG.
    let mut corpus = 0usize;
    let mut feasible = 0usize;
    for &c0 in &[-2i128, -1, 1, 2] {
        for &c1 in &[-2i128, 0, 1, 3] {
            for &rhs in &[-3i128, -1, 0, 2, 4] {
                for sense in [AffineSense::Eq, AffineSense::Le, AffineSense::Ge] {
                    let rows = [
                        row(&[(0, c0), (1, c1)], sense, rhs, "r0"),
                        row(&[(0, 1)], AffineSense::Le, 6, "r1"),
                        row(&[(1, 1)], AffineSense::Ge, -6, "r2"),
                    ];
                    corpus += 1;
                    if let FeasibilityVerdict::Feasible { witness } = eliminate(&rows) {
                        feasible += 1;
                        for r in &rows {
                            assert!(
                                row_holds_at(r, &witness),
                                "witness {witness:?} violates {r:?} (c0={c0}, c1={c1}, rhs={rhs}, sense={sense:?})"
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(corpus >= 240, "corpus size {corpus}");
    assert!(
        feasible > 20,
        "the corpus must exercise the Feasible arm: {feasible}"
    );
}

// ── 2. brute-force cross-check on bounded grids ──

/// Whether any grid point in `[-2, 2]^n` satisfies every row (exact
/// integer evaluation).
fn grid_has_point(rows: &[AffineRow], n: usize) -> bool {
    let mut point = vec![0i128; n];
    loop {
        if rows.iter().all(|r| {
            let sum: i128 = r.terms().iter().map(|&(v, c)| c * point[v as usize]).sum();
            match r.sense() {
                AffineSense::Eq => sum == r.rhs(),
                AffineSense::Le => sum <= r.rhs(),
                AffineSense::Ge => sum >= r.rhs(),
            }
        }) {
            return true;
        }
        // Next grid point (little-endian odometer over [-2, 2]).
        let mut d = 0;
        loop {
            if d == n {
                return false;
            }
            point[d] += 1;
            if point[d] <= 2 {
                break;
            }
            point[d] = -2;
            d += 1;
        }
    }
}

#[test]
fn infeasible_verdicts_survive_brute_force_cross_check() {
    // Systems WITH box rows so the grid covers the interesting region:
    // Infeasible must mean NO grid point satisfies; a grid-satisfying
    // system must never read Infeasible (a real point is a witness the
    // kernel cannot contradict). Undecidable arms on this tiny corpus
    // would be a kernel bug.
    let mut infeasible = 0usize;
    for &c0 in &[-2i128, -1, 1, 3] {
        for &c1 in &[-1i128, 1, 2] {
            for &rhs in &[-4i128, -1, 1, 3] {
                for sense in [AffineSense::Eq, AffineSense::Le, AffineSense::Ge] {
                    for &cap in &[2i128, 1] {
                        let rows = [
                            row(&[(0, c0), (1, c1)], sense, rhs, "core"),
                            row(&[(0, 1)], AffineSense::Le, cap, "box0hi"),
                            row(&[(0, 1)], AffineSense::Ge, -cap, "box0lo"),
                            row(&[(1, 1)], AffineSense::Le, cap, "box1hi"),
                            row(&[(1, 1)], AffineSense::Ge, -cap, "box1lo"),
                        ];
                        let verdict = eliminate(&rows);
                        match &verdict {
                            FeasibilityVerdict::Feasible { witness } => {
                                for r in &rows {
                                    assert!(
                                        row_holds_at(r, witness),
                                        "{r:?} vs {witness:?} — params c0={c0} c1={c1} rhs={rhs} sense={sense:?} cap={cap}"
                                    );
                                }
                                // NOTE: Feasible does NOT imply a grid point
                                // exists — feasibility is over the rationals
                                // (e.g. −2x0 + 2x1 = −1 is feasible at half
                                // integers). The grid decides only the
                                // Infeasible direction below.
                            }
                            FeasibilityVerdict::Infeasible { conflict } => {
                                infeasible += 1;
                                assert!(
                                    !grid_has_point(&rows, 2),
                                    "kernel says Infeasible {conflict} but a grid point satisfies: c0={c0} c1={c1} rhs={rhs} sense={sense:?} cap={cap}"
                                );
                            }
                            other => {
                                panic!("undecidable on a tiny system is a kernel bug: {other:?}");
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(
        infeasible >= 4,
        "the corpus must exercise Infeasible: {infeasible}"
    );
}

// ── 3. planted violating chains ──

#[test]
fn planted_violating_chain_is_caught_with_original_labels() {
    // The junction gap: a producer interface bounded [0, 10] feeds a
    // consumer interface bounded [20, 30] — the composed chain's joint
    // system is infeasible and the certificate names the ORIGINAL rows.
    let rows = [
        row(&[(0, 1)], AffineSense::Le, 10, "producer:hi"),
        row(&[(0, 1)], AffineSense::Ge, 0, "producer:lo"),
        row(&[(0, 1)], AffineSense::Le, 30, "consumer:hi"),
        row(&[(0, 1)], AffineSense::Ge, 20, "consumer:lo"),
    ];
    match eliminate(&rows) {
        FeasibilityVerdict::Infeasible { conflict } => {
            let labels = conflict.labels();
            assert!(
                labels.contains(&"producer:hi") || labels.contains(&"consumer:lo"),
                "the certificate names original rows, got {labels:?}"
            );
            assert!(
                !labels.contains(&"fm:pair"),
                "generated labels never surface: {labels:?}"
            );
        }
        other => panic!("expected Infeasible, got {other:?}"),
    }
}

#[test]
fn planted_three_hop_violating_chain_is_caught() {
    // x1 = x0 (equalities), x2 = x1, then bounds that cannot all hold:
    // x0 ≤ 1, x2 ≥ 3. The chain forces x2 = x0 ≤ 1 — caught.
    let rows = [
        row(&[(0, 1), (1, -1)], AffineSense::Eq, 0, "hop01"),
        row(&[(1, 1), (2, -1)], AffineSense::Eq, 0, "hop12"),
        row(&[(0, 1)], AffineSense::Le, 1, "start:hi"),
        row(&[(2, 1)], AffineSense::Ge, 3, "end:lo"),
    ];
    match eliminate(&rows) {
        FeasibilityVerdict::Infeasible { .. } => {}
        other => panic!("expected Infeasible, got {other:?}"),
    }
}

// ── 4. algebraic pins (the d∘d tradition) ──

#[test]
fn feasibility_is_invariant_under_variable_permutation() {
    // The same system with variable indices permuted must produce the
    // same verdict class, and the witness values must follow the
    // permutation exactly. σ = (0 2 1): new[i] = old[σ⁻¹(i)].
    let base = [
        row(&[(0, 2), (1, 1)], AffineSense::Le, 8, "a"),
        row(&[(0, 1), (1, 1)], AffineSense::Ge, 2, "b"),
        row(&[(1, 1), (2, -1)], AffineSense::Le, 1, "c"),
        row(&[(2, 1)], AffineSense::Ge, -3, "d"),
    ];
    // σ: base 0 ↦ perm 2, base 1 ↦ perm 0, base 2 ↦ perm 1 — every row
    // renamed through σ, row order deliberately shuffled (elimination
    // order is order-pinned, so the two runs take different paths).
    let perm = [
        row(&[(0, 1), (1, -1)], AffineSense::Le, 1, "c'"),
        row(&[(1, 1)], AffineSense::Ge, -3, "d'"),
        row(&[(0, 1), (2, 2)], AffineSense::Le, 8, "a'"),
        row(&[(0, 1), (2, 1)], AffineSense::Ge, 2, "b'"),
    ];
    let vb = eliminate(&base);
    let vp = eliminate(&perm);
    let wp = match (vb, vp) {
        (
            FeasibilityVerdict::Feasible { witness: _ },
            FeasibilityVerdict::Feasible { witness: wp },
        ) => wp,
        (a, b) => panic!("verdict classes must agree under renaming: {a:?} vs {b:?}"),
    };
    // The pin that renaming CAN pin: the permuted witness, mapped back
    // through σ⁻¹, satisfies every BASE row exactly. (Exact witness
    // value equality is NOT pinned — the witness is the elimination
    // order's canonical pick, and renaming changes that order.)
    let mapped = |base_v: u32| wp.value_of(SIGMA[base_v as usize]);
    for r in &base {
        // Full exact evaluation with the mapped assignment.
        let mut acc = (0i128, 1i128);
        for &(v, c) in r.terms() {
            let val = mapped(v).unwrap_or(FixedRational { num: 0, den: 1 });
            let num = acc.0 * val.den + c * val.num * acc.1;
            let den = acc.1 * val.den;
            let g = gcd_u128(num.unsigned_abs().max(1), den.unsigned_abs().max(1));
            acc = (num / g as i128, den / g as i128);
        }
        let rhs_scaled = r.rhs() * acc.1;
        let holds = match r.sense() {
            AffineSense::Eq => acc.0 == rhs_scaled,
            AffineSense::Le => acc.0 <= rhs_scaled,
            AffineSense::Ge => acc.0 >= rhs_scaled,
        };
        assert!(holds, "mapped perm witness violates base row {r:?}");
    }
}

/// base var ↦ perm var.
const SIGMA: [u32; 3] = [2, 0, 1];

#[test]
fn constraint_grouping_is_verdict_and_witness_invariant() {
    // (A,B)+C vs A+(B+C): the joint feasibility leg is grouping
    // invariant — same verdict, same witness values. Row ORDER differs
    // between the two groupings; the verdict must not.
    let a = [
        row(&[(0, 1)], AffineSense::Ge, 0, "a:lo"),
        row(&[(0, 1), (1, -1)], AffineSense::Eq, 1, "a:wire"),
    ];
    let b = [
        row(&[(1, 1)], AffineSense::Le, 5, "b:cap"),
        row(&[(1, 1), (2, -2)], AffineSense::Eq, 0, "b:wire"),
    ];
    let c = [
        row(&[(2, 1)], AffineSense::Ge, 1, "c:lo"),
        row(&[(2, 1)], AffineSense::Le, 4, "c:hi"),
    ];
    let ab_c: Vec<AffineRow> = a.iter().chain(b.iter()).chain(c.iter()).copied().collect();
    let a_bc: Vec<AffineRow> = a.iter().chain(c.iter()).chain(b.iter()).copied().collect();
    match (eliminate(&ab_c), eliminate(&a_bc)) {
        (
            FeasibilityVerdict::Feasible { witness: w1 },
            FeasibilityVerdict::Feasible { witness: w2 },
        ) => {
            for v in 0..3u32 {
                assert_eq!(
                    w1.value_of(v),
                    w2.value_of(v),
                    "grouping must not move the witness on var {v}"
                );
            }
        }
        (x, y) => panic!(
            "grouping must not move the verdict: {x:?} vs {y:?} — and both groupings must agree"
        ),
    }
}

// ── 5. Eq normalization without loss ──

#[test]
fn eq_rows_normalize_without_loss() {
    // Equality-heavy systems: the witness must satisfy the Eq rows
    // EXACTLY (the two-Le normalization halves the row, the witness
    // closes it back to equality).
    let rows = [
        row(&[(0, 3), (1, -1)], AffineSense::Eq, 2, "e1"),
        row(&[(1, 1), (2, 1)], AffineSense::Eq, 7, "e2"),
        row(&[(2, 1)], AffineSense::Le, 9, "cap"),
        row(&[(0, 1)], AffineSense::Ge, -4, "lo0"),
    ];
    match eliminate(&rows) {
        FeasibilityVerdict::Feasible { witness } => {
            for r in &rows {
                assert!(row_holds_at(r, &witness), "Eq loss: {r:?} vs {witness:?}");
            }
            // And the equalities really hold at equality (spot: e1 is
            // 3·x0 − x1 = 2 → 3·x0 = 2 + x1, cross-multiplied exact).
            let get = |v: u32| witness.value_of(v).expect("var appears");
            let (x0, x1, x2) = (get(0), get(1), get(2));
            assert_eq!(
                3 * x0.num * x1.den,
                (2 * x1.den + x1.num) * x0.den,
                "e1 exact"
            );
            let _ = x2;
        }
        other => panic!("expected Feasible, got {other:?}"),
    }
}

// ── 6. the undecidable arms stay reachable (integration level) ──

#[test]
fn omission_and_budget_arms_stay_reachable() {
    // Omission: any omitted constraint refuses the joint verdict.
    let rows = [row(&[(0, 1)], AffineSense::Le, 1, "r")];
    let mut s = AffineScratch::new();
    for r in &rows {
        s.push_row(*r).unwrap();
    }
    match s.eliminate(&["nl:product"]) {
        FeasibilityVerdict::UndecidableNonlinear { omitted } => {
            assert_eq!(omitted.total(), 1);
            assert_eq!(omitted.labels(), ["nl:product"]);
        }
        other => panic!("expected UndecidableNonlinear, got {other:?}"),
    }
    // Budget: a pair blowup the row cap cannot hold.
    let mut big = AffineScratch::new();
    for i in 0..20i128 {
        big.push_row(row(&[(0, 1), (2, i + 1)], AffineSense::Le, 10, "up"))
            .unwrap();
        big.push_row(row(&[(0, -1), (3, i + 1)], AffineSense::Le, 5, "dn"))
            .unwrap();
    }
    match big.eliminate(&[]) {
        FeasibilityVerdict::UndecidableBudget { rows, .. } => assert_eq!(rows, MAX_ROWS),
        other => panic!("expected UndecidableBudget, got {other:?}"),
    }
}
