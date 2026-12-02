//! Designed closed-form concept-geometry targets (Issue 1258 — poc
//! substrate; from riir-train Research 509, arXiv:2611.38504 "Manifold
//! Pretraining Engineering").
//!
//! Deterministic, closed-form target coordinates for concept items — the
//! `F_G` side of a relation-matching cell. The consumers build each item's
//! target row from the item's own value (`x`, a digit, a month index, a
//! lattice coordinate) and match it against model states through the
//! centred-Gram linear CKA ([`crate::data_probe::linear_cka`]).
//!
//! Contracts every constructor carries:
//!
//! - **Pure f64, fixed computation order, no RNG, no deps** — same inputs
//!   produce bit-identical rows on every host.
//! - **Write into caller-owned `out`** (`*_into` convention) — zero alloc.
//!   A wrong `out.len()` refuses loud (an assumed length would silently
//!   mint a wrong target).
//! - **Exact wraparound on the trig blocks** — the phase is reduced
//!   mod the period before the trig call, so `x` and `x + T` produce
//!   bit-identical cos/sin values for integral inputs (the G1 identity;
//!   a naive `cos(2π(x+T)/T)` would not — the argument, not the value,
//!   is what differs). The place term (`x / place_scale`) is the
//!   deliberately NON-periodic coordinate and is excluded from the
//!   wraparound identity by design.
//! - **Measurement-grade posture** — never a serving forward, no
//!   sync-crossing claim (the Issue-959 instrument posture).
//!
//! # Shapes
//!
//! | constructor | dims | domain |
//! |---|---|---|
//! | [`helix3_into`] | 9 | numbers ≤ 99 (periods {2,5,10,100} ⊕ x/100) |
//! | [`helix3_n_into`] | 11 | numbers ≤ 999 (adds T=1000 ⊕ x/1000) |
//! | [`circle_into`] | 2 | cyclic concepts (months, weekdays, hours) |
//! | [`line_into`] | 1 | ordered concepts (standardized to [0, 1]) |
//! | [`lattice_into`] | k | {-1,0,1}^k grid domains |
//! | [`digit_onehot_into`] | 10·places | place-value digit code (FoNE's sibling) |

/// The paper's Eq. 3 period set for the ≤ 99 helix (months through the
/// hundreds place).
pub const HELIX3_PERIODS: [f64; 4] = [2.0, 5.0, 10.0, 100.0];

/// The `helix_N` period set for operands reaching 999 — adds T = 1000
/// (the paper's Eq. 3 extension; Research 509 §target design).
pub const HELIX3_N_PERIODS: [f64; 5] = [2.0, 5.0, 10.0, 100.0, 1000.0];

/// `2π` — the trig constructors fold with the std constant directly.
const TAU: f64 = std::f64::consts::TAU;

/// Row width a helix with `periods` needs (two trig dims per period plus
/// the place term).
#[inline]
pub const fn helix_dims(periods: &[f64]) -> usize {
    2 * periods.len() + 1
}

/// The general helix row: `[cos 2πx/T, sin 2πx/T]` for each period `T`,
/// then the place coordinate `x / place_scale` (the paper's Eq. 3).
///
/// The phase is reduced `x mod T` before the trig call — exact for
/// integral `x`/`T`, and what makes the `x` vs `x + T` wraparound
/// bit-identical. `out.len()` must equal [`helix_dims`].
pub fn helix_n_into(x: f64, periods: &[f64], place_scale: f64, out: &mut [f64]) {
    assert_eq!(
        out.len(),
        helix_dims(periods),
        "helix out width mismatch: got {}, want {}",
        out.len(),
        helix_dims(periods)
    );
    assert!(
        place_scale.is_finite() && place_scale > 0.0,
        "place_scale must be finite and positive, got {place_scale}"
    );
    for (p, &t) in periods.iter().enumerate() {
        let wrapped = x - t * (x / t).floor();
        let ang = TAU * wrapped / t;
        out[2 * p] = ang.cos();
        out[2 * p + 1] = ang.sin();
    }
    out[2 * periods.len()] = x / place_scale;
}

/// The ≤ 99 helix: periods {2, 5, 10, 100}, place term `x / 100` — 9 dims.
pub fn helix3_into(x: f64, out: &mut [f64]) {
    helix_n_into(x, &HELIX3_PERIODS, 100.0, out);
}

/// The ≤ 999 helix (`helix_N`): periods {2, 5, 10, 100, 1000}, place term
/// `x / 1000` — 11 dims.
pub fn helix3_n_into(x: f64, out: &mut [f64]) {
    helix_n_into(x, &HELIX3_N_PERIODS, 1000.0, out);
}

/// The cyclic-concept circle: `[cos 2πv/n, sin 2πv/n]` — 2 dims.
///
/// `n` is the class count (12 months, 7 weekdays, 24 hours), `v` the
/// class's value in the consumer's own indexing. Phase reduced `v mod n`
/// for the exact wraparound identity.
pub fn circle_into(v: f64, n: f64, out: &mut [f64]) {
    assert_eq!(
        out.len(),
        2,
        "circle out width must be 2, got {}",
        out.len()
    );
    assert!(
        n.is_finite() && n > 0.0,
        "circle class count must be finite and positive, got {n}"
    );
    let wrapped = v - n * (v / n).floor();
    let ang = TAU * wrapped / n;
    out[0] = ang.cos();
    out[1] = ang.sin();
}

/// The ordered-concept line: the scalar standardized to `[0, 1]` by
/// `v ↦ (v − lo) / (hi − lo)` — 1 dim.
///
/// Endpoints are exact by construction (`v = lo → 0.0`, `v = hi → 1.0`).
/// A degenerate span (`hi ≤ lo`) refuses loud — there is no
/// standardization to mint.
pub fn line_into(v: f64, lo: f64, hi: f64, out: &mut [f64]) {
    assert_eq!(out.len(), 1, "line out width must be 1, got {}", out.len());
    assert!(
        hi > lo && hi.is_finite() && lo.is_finite(),
        "line span must be finite with hi > lo, got [{lo}, {hi}]"
    );
    out[0] = (v - lo) / (hi - lo);
}

/// The {-1,0,1}^k lattice row: the integer coordinates as f64 — k dims.
///
/// A coordinate outside the domain refuses loud (a wrong-domain row would
/// silently corrupt the relation target).
pub fn lattice_into(coords: &[i64], out: &mut [f64]) {
    assert_eq!(
        out.len(),
        coords.len(),
        "lattice out width mismatch: got {}, want {}",
        out.len(),
        coords.len()
    );
    for (o, &c) in out.iter_mut().zip(coords.iter()) {
        assert!(
            c == -1 || c == 0 || c == 1,
            "lattice coordinate {c} outside the {{-1,0,1}} domain"
        );
        *o = c as f64;
    }
}

/// The place-value digit one-hot code — `10·places` dims.
///
/// Place 0 is the least significant digit; place `p` contributes the
/// block `out[p·10 .. p·10+10]` with a single `1.0` at the digit's index.
/// `x = 0` encodes as digit-0 one-hots at every place (the "000…" form).
/// An `x` that does not fit in `places` decimal digits refuses loud — a
/// silent truncation would mint a wrong target.
pub fn digit_onehot_into(x: u64, places: usize, out: &mut [f64]) {
    assert_eq!(
        out.len(),
        places * 10,
        "digit out width mismatch: got {}, want {}",
        out.len(),
        places * 10
    );
    assert!(places >= 1, "digit one-hot needs at least one place");
    out.fill(0.0);
    let mut rest = x;
    for p in 0..places {
        let d = (rest % 10) as usize;
        rest /= 10;
        out[p * 10 + d] = 1.0;
    }
    assert_eq!(
        rest, 0,
        "x={x} does not fit in {places} decimal place(s) — refusing"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// G1: helix known answers at each period's OWN quarter points —
    /// x = 0 → (1,0), x = T/4 → (0,1), x = T/2 → (−1,0) at 1e-12.
    #[test]
    fn helix_known_answers_at_quarter_points() {
        let dims = helix_dims(&HELIX3_PERIODS);
        let mut row = [0.0f64; 9];
        debug_assert_eq!(dims, row.len());
        for (p, &t) in HELIX3_PERIODS.iter().enumerate() {
            for (x, want_c, want_s) in [(0.0, 1.0, 0.0), (t * 0.25, 0.0, 1.0), (t * 0.5, -1.0, 0.0)]
            {
                helix3_into(x, &mut row);
                assert!(
                    close(row[2 * p], want_c, 1e-12) && close(row[2 * p + 1], want_s, 1e-12),
                    "helix3 x={x} period {t}: block read ({}, {}), want ({}, {})",
                    row[2 * p],
                    row[2 * p + 1],
                    want_c,
                    want_s
                );
            }
        }
    }

    /// G1: wraparound identity — the trig block of `x` vs `x + 1000` (the
    /// JOINT period of the {2,5,10,100,1000} set — every period divides
    /// it) is bit-identical for integral inputs; the phase reduction makes
    /// each block's wrap an exact integer mod. A single period's shift
    /// moves the OTHER blocks (a per-period shift is not a row identity).
    /// The place term is the non-periodic coordinate and must differ.
    #[test]
    fn helix_wraparound_bit_identical_on_trig_block() {
        let n_trig = 2 * HELIX3_N_PERIODS.len();
        let mut a = [0.0f64; 11];
        let mut b = [0.0f64; 11];
        debug_assert_eq!(n_trig + 1, a.len());
        for &x in &[0.0, 1.0, 7.0, 42.0, 128.0, 511.0, 999.0] {
            helix3_n_into(x, &mut a);
            helix3_n_into(x + 1000.0, &mut b);
            for i in 0..n_trig {
                assert_eq!(
                    a[i], b[i],
                    "wraparound x={x}: trig dim {i} differs ({} vs {})",
                    a[i], b[i]
                );
            }
            // the place term is NOT periodic — it must differ
            assert!(a[n_trig] != b[n_trig], "place term at x={x} read identical");
        }
    }

    /// G1: the place term is exactly `x / place_scale`.
    #[test]
    fn helix_place_term_is_x_over_scale() {
        let mut row = [0.0f64; helix_dims(&HELIX3_PERIODS)];
        for &x in &[0.0, 1.0, 7.0, 50.0, 99.0] {
            helix3_into(x, &mut row);
            let last = helix_dims(&HELIX3_PERIODS) - 1;
            assert_eq!(row[last], x / 100.0, "place term at x={x}");
        }
    }

    /// Wrong out width refuses loud.
    #[test]
    #[should_panic(expected = "helix out width mismatch")]
    fn helix_refuses_wrong_width() {
        let mut row = [0.0f64; 8];
        helix3_into(1.0, &mut row);
    }

    /// G1: circle known answers and unit-norm columns.
    #[test]
    fn circle_known_answers_and_unit_norm() {
        let mut c = [0.0f64; 2];
        // v=0 → (1, 0)
        circle_into(0.0, 12.0, &mut c);
        assert!(close(c[0], 1.0, 1e-12) && close(c[1], 0.0, 1e-12));
        // v = n/4 → (0, 1); n = 12 → v = 3
        circle_into(3.0, 12.0, &mut c);
        assert!(close(c[0], 0.0, 1e-12) && close(c[1], 1.0, 1e-12));
        // unit norm at a spread of values
        for v in 0..24 {
            circle_into(v as f64, 24.0, &mut c);
            let norm_sq = c[0] * c[0] + c[1] * c[1];
            assert!(
                close(norm_sq, 1.0, 1e-12),
                "circle norm² at v={v}: {norm_sq}"
            );
        }
    }

    /// G1: circle wraparound bit-identity (v vs v + n).
    #[test]
    fn circle_wraparound_bit_identical() {
        let mut a = [0.0f64; 2];
        let mut b = [0.0f64; 2];
        for &v in &[0.0, 1.0, 5.0, 11.0] {
            circle_into(v, 12.0, &mut a);
            circle_into(v + 12.0, 12.0, &mut b);
            assert_eq!(a[0], b[0]);
            assert_eq!(a[1], b[1]);
        }
    }

    /// G1: line endpoints are exact (0.0 / 1.0), midpoint reads 0.5.
    #[test]
    fn line_standardization_endpoints() {
        let mut l = [0.0f64; 1];
        line_into(-6.0, -6.0, 6.0, &mut l);
        assert_eq!(l[0], 0.0);
        line_into(6.0, -6.0, 6.0, &mut l);
        assert_eq!(l[0], 1.0);
        line_into(0.0, -6.0, 6.0, &mut l);
        assert!(close(l[0], 0.5, 1e-15));
    }

    #[test]
    #[should_panic(expected = "line span must be finite with hi > lo")]
    fn line_refuses_degenerate_span() {
        let mut l = [0.0f64; 1];
        line_into(1.0, 2.0, 2.0, &mut l);
    }

    /// G1: lattice rows are the identity mapping over {-1,0,1}^k.
    #[test]
    fn lattice_identity_mapping() {
        let mut out = [0.0f64; 3];
        lattice_into(&[1, 0, -1], &mut out);
        assert_eq!(out, [1.0, 0.0, -1.0]);
    }

    #[test]
    #[should_panic(expected = "outside the {-1,0,1} domain")]
    fn lattice_refuses_out_of_domain() {
        let mut out = [0.0f64; 1];
        lattice_into(&[2], &mut out);
    }

    /// G1: digit one-hot exact indices (place 0 = least significant).
    #[test]
    fn digit_onehot_exact_indices() {
        let mut out = [0.0f64; 30];
        digit_onehot_into(472, 3, &mut out);
        assert_eq!(out[2], 1.0, "place 0 digit 2");
        assert_eq!(out[10 + 7], 1.0, "place 1 digit 7");
        assert_eq!(out[20 + 4], 1.0, "place 2 digit 4");
        let ones = out.iter().filter(|&&v| v == 1.0).count();
        assert_eq!(ones, 3, "exactly one hot per place");
    }

    /// x = 0 encodes as digit-0 one-hots at every place.
    #[test]
    fn digit_onehot_zero_is_all_zero_blocks() {
        let mut out = [0.0f64; 20];
        digit_onehot_into(0, 2, &mut out);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[10], 1.0);
        let ones = out.iter().filter(|&&v| v == 1.0).count();
        assert_eq!(ones, 2);
    }

    #[test]
    #[should_panic(expected = "does not fit in 3 decimal place")]
    fn digit_onehot_refuses_overflow() {
        let mut out = [0.0f64; 30];
        digit_onehot_into(1000, 3, &mut out);
    }
}
