//! `pattern_direction_into` — Issue 1276 T1: the PATTERN arm of the
//! pattern⇄filter direction-fit contract (Research 714, arXiv:2611.07071
//! §1.2 + Appendix C).
//!
//! # Pattern vs filter (why this exists)
//!
//! Every direction fit in the workspace before this module is a FILTER
//! (backward/detection model: ridge/OLS/logistic — the
//! [`crate::source_adapter`] ridge machinery, the FutureBehaviorProbe bank).
//! The mechanistic-shaping paper proves the detection direction is the wrong
//! direction to SPECIFY with:
//!
//! ```text
//!   pattern  d_pat ∝ Δ = μ⁺ − μ⁻   (forward model — where the concept is
//!                                   WRITTEN; noise-independent)
//!   filter   d_fil ∝ Σ⁻¹Δ          (detection model — where it is most
//!                                   DETECTABLE; rotated off the pattern by
//!                                   the within-group covariance Σ)
//! ```
//!
//! The two coincide only for isotropic Σ, and shaping/erasure quality
//! degrades as the fitted direction moves off the pattern. A filter silently
//! used as a specification is an unmeasured defect class — the T2
//! consistency gate (`pattern_filter_consistency`, `cos(Σ·d_fil, Δ)`, not
//! yet landed) scores a fitted filter against this pattern; riir-train Plan
//! 763 T0.4 consumes the fit contract as its F-CONF precondition.
//!
//! # The construction
//!
//! Difference-of-means under the Issue 940 determinism pin:
//!
//! 1. Upcast each f32 activation to f64 (exact) and accumulate the two raw
//!    class sums, fold order pinned sequential-ascending: `chunks_exact`
//!    walks rows in ascending order and the zipped coordinate walks ascend
//!    within a row, so every accumulator sees ascending-row additions — the
//!    zips ARE the pinned order (Issue 940).
//! 2. Divide once per class at the end (raw sums, then one division) — the
//!    means are left in the caller's buffers as inspectable outputs.
//! 3. `Δ[k] = μ⁺[k] − μ⁻[k]`, staged into `out` (which holds the direction
//!    afterwards anyway — no third buffer); `‖Δ‖` accumulates via `+=` in
//!    the same ascending walk.
//! 4. Refuse zero Δ (identical class means — no direction), then scale
//!    `out` in place by one division per coordinate.
//!
//! Rust never contracts `a += b*c` into an FMA (no fast-math), so the fold
//! is bit-identical across builds and runs — same inputs, same bits.
//!
//! # Precision posture (why the artifact is f64)
//!
//! Input activations are f32 (upcast exact); every operation after the
//! upcast runs in f64 and `out` receives the normalized direction WITHOUT a
//! downcast. The Issue 1276 T4a recovery bar (1e-9) is only reachable in
//! f64 — an f32 artifact caps direction recovery at ~1e-7 (half an f32
//! ulp per component), one decade past the bar. Any f32 consumer casts at
//! its own boundary, documented, as the `source_adapter` fit→apply split
//! does.
//!
//! # Zero allocation
//!
//! No `Vec` in the call path: the two means live in caller-owned scratch
//! (cleared, never reallocated — the house `with_capacity`-once, `clear()`,
//! pass-`&mut [T]` discipline) and the direction lands in the caller's
//! `out`. Compile-to-nothing when `canon_pattern_fit` is off (G3); the
//! measured zero-alloc gate is the Issue 1276 T4 matrix's business.
//!
//! # Opt-in leaf
//!
//! No default-path consumer until riir-train Plan 763 arms — the
//! grammaturgy `descent_repair` precedent: GOAT PASS but opt-in until a
//! consumer lands. Standalone feature: pure core-slice arithmetic, no new
//! deps, does not imply `canon`.

/// A successful pattern fit: the normalized direction (written into the
/// caller's buffer) plus the pre-normalization separation scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatternDirectionFit {
    /// `‖μ⁺ − μ⁻‖` before normalization. Zero is refused by the fit — a
    /// zero Δ carries no direction. Scale-covariant: an exact power-of-two
    /// scaling of the inputs scales these bits exactly (pinned by test).
    pub norm: f64,
}

/// Fit the pattern direction from paired activation sets — Issue 1276 T1.
///
/// `pos` is `n_pos × dim` row-major (concept-present rows), `neg` is
/// `n_neg × dim` row-major (concept-absent rows); row counts are derived
/// (`len / dim`) so the arity is carried by the buffers themselves. The two
/// ordered-f64 class means are left in `means_pos` / `means_neg`
/// (caller-owned scratch — cleared first, inspectable afterwards). The
/// normalized pattern direction is written to `out` (`dim` long, f64).
///
/// Returns [`PatternDirectionFit`] carrying the pre-normalization `‖Δ‖`.
/// Returns `None` on non-finite input (scanned before any write — `out`
/// and both mean buffers are left untouched) or zero Δ (refused after
/// staging — `out` holds the all-zero Δ, the means hold the (equal) class
/// means: identical classes are a diagnostic, not a direction). Shape and
/// arity violations panic (documented contracts, the `source_adapter`
/// convention).
///
/// # Panics
///
/// Panics if `dim == 0`, either activation set is empty or not a multiple
/// of `dim` wide, or any of `means_pos`, `means_neg`, `out` is not `dim`
/// long.
pub fn pattern_direction_into(
    pos: &[f32],
    neg: &[f32],
    dim: usize,
    means_pos: &mut [f64],
    means_neg: &mut [f64],
    out: &mut [f64],
) -> Option<PatternDirectionFit> {
    assert!(dim > 0, "pattern_direction_into: dim must be > 0");
    assert_eq!(
        pos.len() % dim,
        0,
        "pattern_direction_into: pos.len() ({}) is not a multiple of dim ({dim})",
        pos.len()
    );
    assert_eq!(
        neg.len() % dim,
        0,
        "pattern_direction_into: neg.len() ({}) is not a multiple of dim ({dim})",
        neg.len()
    );
    let n_pos = pos.len() / dim;
    let n_neg = neg.len() / dim;
    assert!(
        n_pos > 0 && n_neg > 0,
        "pattern_direction_into: both classes need ≥ 1 row — a zero-row class \
         has no mean (got n_pos={n_pos}, n_neg={n_neg})"
    );
    assert_eq!(
        means_pos.len(),
        dim,
        "pattern_direction_into: means_pos.len() ({}) != dim ({dim})",
        means_pos.len()
    );
    assert_eq!(
        means_neg.len(),
        dim,
        "pattern_direction_into: means_neg.len() ({}) != dim ({dim})",
        means_neg.len()
    );
    assert_eq!(
        out.len(),
        dim,
        "pattern_direction_into: out.len() ({}) != dim ({dim})",
        out.len()
    );
    if pos.iter().any(|&v| !v.is_finite()) || neg.iter().any(|&v| !v.is_finite()) {
        return None;
    }

    means_pos.fill(0.0);
    means_neg.fill(0.0);
    // Issue 940 pin: chunks_exact ascends over rows, the zipped coordinate
    // walk ascends within a row — every accumulator sees ascending-row
    // additions, so the bits are reproducible.
    for row in pos.chunks_exact(dim) {
        for (accumulator, &value) in means_pos.iter_mut().zip(row) {
            *accumulator += f64::from(value);
        }
    }
    for row in neg.chunks_exact(dim) {
        for (accumulator, &value) in means_neg.iter_mut().zip(row) {
            *accumulator += f64::from(value);
        }
    }

    let n_pos_f64 = n_pos as f64;
    let n_neg_f64 = n_neg as f64;
    // One division per class mean, staged back into the buffers (they hold
    // the means afterwards — the documented contract), then Δ into `out`.
    let mut norm_sq = 0.0;
    for ((mean_pos, mean_neg), out_slot) in means_pos
        .iter_mut()
        .zip(means_neg.iter_mut())
        .zip(out.iter_mut())
    {
        *mean_pos /= n_pos_f64;
        *mean_neg /= n_neg_f64;
        let delta = *mean_pos - *mean_neg;
        *out_slot = delta;
        norm_sq += delta * delta;
    }
    if norm_sq == 0.0 || !norm_sq.is_finite() {
        return None;
    }
    let norm = norm_sq.sqrt();
    for value in out.iter_mut() {
        *value /= norm;
    }
    Some(PatternDirectionFit { norm })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fixture rows: `base[k]` on every row plus exact-cancelling dyadic
    /// jitter (`+a` on even rows, `−a` on odd rows — f32 sums of these are
    /// exact: 3/16 + 2⁻²⁰ = 2⁻²⁰·196609 with a 24-bit mantissa), so the f64
    /// class means are exactly `base` while the multi-row fold is genuinely
    /// exercised (not a single-row fixture in disguise).
    fn jittered_rows(base: [f32; 8], n: usize) -> ([f32; 64], usize) {
        let dim = base.len();
        let a = 1.0f32 / (1u32 << 20) as f32;
        let mut rows = [0.0f32; 64];
        for (row_index, row) in rows.chunks_exact_mut(dim).take(n).enumerate() {
            let jitter = if row_index % 2 == 0 { a } else { -a };
            for (slot, &b) in row.iter_mut().zip(base.iter()) {
                *slot = b + jitter;
            }
        }
        (rows, n * dim)
    }

    /// T4a fixture (shipped with T1): planted Δ = (3, 4, 0…)·2⁻⁴ — the
    /// dyadic 3-4-5 triple, ‖Δ‖ = 5/16 exact, Δ̂ = (0.6, 0.8, 0…). The
    /// pre-registered bar is 1e-9; the actual recovery here is ~1e-17
    /// (every value in the fold is dyadic until the final divisions).
    #[test]
    fn planted_delta_recovers_within_1e9() {
        const DIM: usize = 8;
        let (pos, pos_len) = jittered_rows([0.1875, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 6);
        let neg = [0.0f32; 64];
        let mut means_pos = [0.0f64; DIM];
        let mut means_neg = [0.0f64; DIM];
        let mut out = [0.0f64; DIM];

        let fit = pattern_direction_into(
            &pos[..pos_len],
            &neg,
            DIM,
            &mut means_pos,
            &mut means_neg,
            &mut out,
        )
        .expect("planted Δ must fit");

        // The means are dyadic-exact — assert bitwise, not within tolerance.
        assert_eq!(means_pos[0], 0.1875);
        assert_eq!(means_pos[1], 0.25);
        assert!(means_pos[2..].iter().all(|&v| v == 0.0));
        assert!(means_neg.iter().all(|&v| v == 0.0));
        // ‖Δ‖: 25/256 is a perfect dyadic square — sqrt is exact.
        assert_eq!(fit.norm, 0.3125);
        // Δ̂ = (3/5, 4/5): the divisions round at ~1e-17, bar is 1e-9.
        assert!(
            (out[0] - 0.6).abs() <= 1e-9 && (out[1] - 0.8).abs() <= 1e-9,
            "recovery past the pre-registered bar: out[0]={} out[1]={}",
            out[0],
            out[1]
        );
        assert!(out[2..].iter().all(|&v| v == 0.0));
    }

    /// Both class means nonzero: μ⁺ = (¼, 0…), μ⁻ = (0, −¼, 0…) →
    /// Δ = (¼, ¼), Δ̂ = (2^-½, 2^-½). Pins the two-sided mean arithmetic.
    #[test]
    fn split_class_means_normalize_to_unit() {
        const DIM: usize = 4;
        let mut pos = [0.0f32; 12];
        let mut neg = [0.0f32; 12];
        for r in 0..3 {
            pos[r * DIM] = 0.25;
            neg[r * DIM + 1] = -0.25;
        }
        let mut means_pos = [0.0f64; DIM];
        let mut means_neg = [0.0f64; DIM];
        let mut out = [0.0f64; DIM];

        let fit = pattern_direction_into(&pos, &neg, DIM, &mut means_pos, &mut means_neg, &mut out)
            .expect("split-class fixture must fit");

        let unit = f64::sqrt(0.5);
        assert!((out[0] - unit).abs() <= 1e-15);
        assert!((out[1] - unit).abs() <= 1e-15);
        assert!(out[2..].iter().all(|&v| v == 0.0));
        assert_eq!(fit.norm, f64::sqrt(0.125));
        assert_eq!(means_pos[0], 0.25);
        assert_eq!(means_neg[1], -0.25);
    }

    /// Identical classes → zero Δ → refused. The staged diagnostics stay
    /// readable: all-zero Δ in `out`, equal means in both buffers.
    #[test]
    fn degenerate_zero_delta_refused() {
        const DIM: usize = 4;
        let pos = [0.5f32, -0.25, 1.0, 2.0, 0.5f32, -0.25, 1.0, 2.0];
        let neg = [0.5f32, -0.25, 1.0, 2.0, 0.5f32, -0.25, 1.0, 2.0];
        let mut means_pos = [0.0f64; DIM];
        let mut means_neg = [0.0f64; DIM];
        let mut out = [7.5f64; DIM];

        let fit = pattern_direction_into(&pos, &neg, DIM, &mut means_pos, &mut means_neg, &mut out);
        assert!(fit.is_none(), "zero Δ must be refused");
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(means_pos, means_neg);
        assert_eq!(means_pos[0], 0.5);
    }

    /// Non-finite input is scanned before any write: `out` and both mean
    /// buffers keep their sentinel contents (the input-scan None contract).
    #[test]
    fn nonfinite_input_refused_buffers_untouched() {
        const DIM: usize = 2;
        let mut pos = [1.0f32, 0.0, 1.0, 0.0];
        pos[2] = f32::NAN;
        let neg = [0.0f32; 4];
        let mut means_pos = [-1.0f64; DIM];
        let mut means_neg = [-1.0f64; DIM];
        let mut out = [-1.0f64; DIM];

        let fit = pattern_direction_into(&pos, &neg, DIM, &mut means_pos, &mut means_neg, &mut out);
        assert!(fit.is_none());
        assert_eq!(means_pos, [-1.0; DIM]);
        assert_eq!(means_neg, [-1.0; DIM]);
        assert_eq!(out, [-1.0; DIM]);
    }

    #[test]
    #[should_panic(expected = "dim must be > 0")]
    fn zero_dim_panics() {
        let mut means_pos = [0.0f64; 1];
        let mut means_neg = [0.0f64; 1];
        let mut out = [0.0f64; 1];
        let _ = pattern_direction_into(
            &[1.0f32],
            &[0.0f32],
            0,
            &mut means_pos,
            &mut means_neg,
            &mut out,
        );
    }

    #[test]
    #[should_panic(expected = "both classes need")]
    fn empty_class_panics() {
        let mut means_pos = [0.0f64; 2];
        let mut means_neg = [0.0f64; 2];
        let mut out = [0.0f64; 2];
        let _ = pattern_direction_into(
            &[1.0f32, 0.0],
            &[],
            2,
            &mut means_pos,
            &mut means_neg,
            &mut out,
        );
    }

    #[test]
    #[should_panic(expected = "not a multiple of dim")]
    fn ragged_rows_panics() {
        let mut means_pos = [0.0f64; 2];
        let mut means_neg = [0.0f64; 2];
        let mut out = [0.0f64; 2];
        let _ = pattern_direction_into(
            &[1.0f32, 0.0, 1.0],
            &[0.0f32, 0.0],
            2,
            &mut means_pos,
            &mut means_neg,
            &mut out,
        );
    }

    /// Bit-identical repeats (the Issue 940 pin, exercised 1000× in the
    /// house zero-alloc smoke form — the measured G4 gate lives in the T4
    /// matrix).
    #[test]
    fn deterministic_bitwise_repeats() {
        const DIM: usize = 8;
        let (pos, pos_len) = jittered_rows([0.1875, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 6);
        let neg = [0.0f32; 64];
        let mut means_pos = [0.0f64; DIM];
        let mut means_neg = [0.0f64; DIM];
        let mut out = [0.0f64; DIM];
        let mut reference_out = [0.0f64; DIM];
        let mut reference_means_pos = [0.0f64; DIM];
        let mut reference_norm = 0.0f64;

        for iteration in 0..1000 {
            let fit = pattern_direction_into(
                &pos[..pos_len],
                &neg,
                DIM,
                &mut means_pos,
                &mut means_neg,
                &mut out,
            )
            .expect("fixture must fit");
            if iteration == 0 {
                reference_out = out;
                reference_means_pos = means_pos;
                reference_norm = fit.norm;
            } else {
                assert_eq!(out, reference_out);
                assert_eq!(means_pos, reference_means_pos);
                assert_eq!(fit.norm, reference_norm);
            }
        }
    }

    /// Exact power-of-two input scaling: dyadic scaling is exact in f32/f64,
    /// and rounding commutes with exponent shifts — the direction bits are
    /// IDENTICAL and `norm` doubles exactly.
    #[test]
    fn power_of_two_scale_invariance() {
        const DIM: usize = 4;
        let mut pos = [0.0f32; 8];
        let mut neg = [0.0f32; 8];
        for r in 0..2 {
            pos[r * DIM] = 0.1875;
            pos[r * DIM + 1] = 0.25;
            neg[r * DIM] = -0.0625;
        }
        let mut means_pos = [0.0f64; DIM];
        let mut means_neg = [0.0f64; DIM];
        let mut out = [0.0f64; DIM];
        let fit_a =
            pattern_direction_into(&pos, &neg, DIM, &mut means_pos, &mut means_neg, &mut out)
                .expect("base fixture must fit");
        let direction_a = out;

        let mut pos_scaled = [0.0f32; 8];
        let mut neg_scaled = [0.0f32; 8];
        for (scaled, &value) in pos_scaled.iter_mut().zip(pos.iter()) {
            *scaled = value * 2.0;
        }
        for (scaled, &value) in neg_scaled.iter_mut().zip(neg.iter()) {
            *scaled = value * 2.0;
        }
        let mut out_scaled = [0.0f64; DIM];
        let fit_b = pattern_direction_into(
            &pos_scaled,
            &neg_scaled,
            DIM,
            &mut means_pos,
            &mut means_neg,
            &mut out_scaled,
        )
        .expect("scaled fixture must fit");

        assert_eq!(out_scaled, direction_a);
        assert_eq!(fit_b.norm, fit_a.norm * 2.0);
    }
}
