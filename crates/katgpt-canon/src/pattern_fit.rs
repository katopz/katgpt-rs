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
//! specification is an unmeasured defect class — the T2
//! consistency gate ([`pattern_filter_consistency_into`],
//! `cos(Σ·d_fil, Δ)`) scores a fitted filter against this pattern, and the
//! T3 [`FitKind`] enum rides every artifact as data; riir-train Plan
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
///
/// Issue 1276 T3: the artifact also records WHICH kind of direction it is
/// ([`FitKind`]) and, once a paired filter has been scored against the
/// pattern ([`pattern_filter_consistency_into`]), that consistency number —
/// the detection-vs-specification intent becomes data instead of a
/// convention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatternDirectionFit {
    /// Which anchor of the J_γ continuum produced this artifact. The DoM
    /// fit of this module is always [`FitKind::Pattern`]; callers fitting
    /// ridge/OLS filters or PCA axes stamp their own kinds on their own
    /// records (the enum is the shared vocabulary).
    pub kind: FitKind,
    /// `‖μ⁺ − μ⁻‖` before normalization. Zero is refused by the fit — a
    /// zero Δ carries no direction. Scale-covariant: an exact power-of-two
    /// scaling of the inputs scales these bits exactly (pinned by test).
    pub norm: f64,
    /// `cos(Σ_w·d_fil, Δ)` for the paired filter, once scored (T2). `None`
    /// until a caller runs the consistency gate and stamps it — the fit
    /// itself has no filter to score, so the honest pre-gate value is
    /// absence, never a zero.
    pub filter_consistency: Option<f64>,
}

/// Which anchor of the J_γ continuum (Research 714 App. C, Prop 6) a fitted
/// direction came from — Issue 1276 T3.
///
/// The three closed-form anchors pin the ends and the midpoint of the
/// family; the continuous-γ optimum is an OFFLINE census tool and is
/// deliberately not built here (no γ-sweep serving surface — the issue's
/// own law). The kind rides every fit artifact so a detection direction
/// (filter) can never silently pose as a specification (pattern).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FitKind {
    /// γ = 0: the OLS/ridge filter — `d ∝ Σ_w⁻¹Δ` (up to the ridge
    /// tikhonov shift). Maximum DETECTION sensitivity; the wrong shape to
    /// specify with off isotropic Σ.
    OlsFilter = 0,
    /// γ = 1: the pattern — `d ∝ Δ = μ⁺ − μ⁻` (the difference-of-means
    /// anchor this module fits). Where the concept is WRITTEN;
    /// noise-independent.
    Pattern = 1,
    /// γ = ∞: the PCA anchor — the dominant within-group principal axis.
    /// The σ-scaled limit of the family; records an unsupervised variance
    /// direction that carries no class contrast at all.
    Pca = 2,
}

impl FitKind {
    /// The anchor's γ exponent, for census tooling and records.
    #[must_use]
    pub fn anchor_gamma(self) -> f64 {
        match self {
            Self::OlsFilter => 0.0,
            Self::Pattern => 1.0,
            Self::Pca => f64::INFINITY,
        }
    }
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
    Some(PatternDirectionFit {
        kind: FitKind::Pattern,
        norm,
        filter_consistency: None,
    })
}

/// Caller-owned scratch for [`pattern_filter_consistency_into`] — the
/// three `dim`-long f64 buffers the gate writes through (the two class
/// means it recomputes, and the `Σ_w·d_fil` product accumulator). A
/// borrow-bundle, not a buffer owner: zero allocation by construction
/// (the G4 gate pins both surfaces), and one argument instead of three.
pub struct FilterConsistencyScratch<'a> {
    /// The positive-class mean, recomputed each call (inspectable after).
    pub means_pos: &'a mut [f64],
    /// The negative-class mean, recomputed each call (inspectable after).
    pub means_neg: &'a mut [f64],
    /// The `Σ_w·d_fil` accumulator (reset each call; it holds the mapped
    /// filter afterwards — inspectable, the documented contract).
    pub y: &'a mut [f64],
}

/// Score a fitted filter against the written pattern — Issue 1276 T2: the
/// consistency gate `cos(Σ_w·d_fil, Δ)`.
///
/// A filter that fits the concept-as-written satisfies `Σ_w·d_fil ≈ Δ` (the
/// filter is the Σ⁻¹-rotated detection shape, so the covariance maps it
/// back onto the pattern); a contaminated/confounded fit lands the product
/// off Δ and the cosine drops. The number is the acceptance datum — the
/// pre-registered bars live in the T4 matrix (`clean ≥ 0.95`, round-trip
/// `≥ 1 − 1e-9`, contaminated below the clean bar).
///
/// # The construction (streamed, no Gram)
///
/// The paper's framing takes the activation Gram; the leaf streams instead
/// (same math, O(n·d) time, O(d) space — a d×d Gram at d = 4096 is a
/// 128 MiB artifact the leaf never materializes):
///
/// 1. Two ordered passes over the class rows (Issue 940 pin — every
///    accumulator sees ascending-row additions, `+=` only): pass 1
///    accumulates the raw class sums and divides once per class; pass 2
///    accumulates `s·(x − μ_c)` with `s = (x − μ_c)·d_fil` into the
///    product accumulator `y` — that stream IS `Σ_w·d_fil` (the 1/n
///    covariance scale cancels in the cosine and is dropped).
/// 2. `cos(y, delta)` folds once per coordinate, ascending.
///
/// `delta` is explicit (the caller's pattern direction — usually the
/// [`pattern_direction_into`] `out`, or the canonical concept direction
/// when scoring a fit from a DIFFERENT split, which is exactly the T4c
/// contaminated-probe shape). The class means are recomputed here into the
/// caller's scratch so the gate does not require T1 artifacts to still be
/// in scope.
///
/// Returns `None` on non-finite input (scanned before any write — every
/// buffer is left untouched), zero `‖y‖` (the filter sits in Σ's null
/// space — nothing to map back), or zero `‖delta‖` (no pattern to compare
/// against). Shape/arity violations panic (the T1 convention).
///
/// # Panics
///
/// Panics if `dim == 0`, either class empty or not `dim`-multiple, or any
/// scratch buffer not `dim` long, or `filter` / `delta` not `dim` long.
#[must_use]
pub fn pattern_filter_consistency_into(
    pos: &[f32],
    neg: &[f32],
    dim: usize,
    filter: &[f64],
    delta: &[f64],
    scratch: FilterConsistencyScratch<'_>,
) -> Option<f64> {
    let means_pos = scratch.means_pos;
    let means_neg = scratch.means_neg;
    let y_scratch = scratch.y;
    assert!(dim > 0, "pattern_filter_consistency_into: dim must be > 0");
    assert_eq!(
        pos.len() % dim,
        0,
        "pattern_filter_consistency_into: pos.len() ({}) is not a multiple of dim ({dim})",
        pos.len()
    );
    assert_eq!(
        neg.len() % dim,
        0,
        "pattern_filter_consistency_into: neg.len() ({}) is not a multiple of dim ({dim})",
        neg.len()
    );
    let n_pos = pos.len() / dim;
    let n_neg = neg.len() / dim;
    assert!(
        n_pos > 0 && n_neg > 0,
        "pattern_filter_consistency_into: both classes need ≥ 1 row (got \
         n_pos={n_pos}, n_neg={n_neg})"
    );
    for (name, buf) in [
        ("filter", filter.len()),
        ("delta", delta.len()),
        ("means_pos", means_pos.len()),
        ("means_neg", means_neg.len()),
        ("y_scratch", y_scratch.len()),
    ] {
        assert_eq!(
            buf, dim,
            "pattern_filter_consistency_into: {name}.len() ({buf}) != dim ({dim})"
        );
    }
    if pos.iter().any(|&v| !v.is_finite())
        || neg.iter().any(|&v| !v.is_finite())
        || filter.iter().any(|&v| !v.is_finite())
        || delta.iter().any(|&v| !v.is_finite())
    {
        return None;
    }

    // Pass 1 — raw class sums (ascending rows), one division per class.
    means_pos.fill(0.0);
    means_neg.fill(0.0);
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
    for mean in means_pos.iter_mut() {
        *mean /= n_pos_f64;
    }
    for mean in means_neg.iter_mut() {
        *mean /= n_neg_f64;
    }

    // Pass 2 — the centered-product stream Σ_w·d_fil (ascending rows;
    // y reset once, then `+=` per row — the pinned order). The 1/n
    // covariance normalization is dropped: it cancels inside the cosine.
    y_scratch.fill(0.0);
    for (rows, means) in [
        (pos.chunks_exact(dim), &*means_pos),
        (neg.chunks_exact(dim), &*means_neg),
    ] {
        for row in rows {
            // s = (x − μ_c)·d_fil: one dot per row, ascending coordinates.
            let mut s = 0.0;
            for ((&value, &mean), &weight) in row.iter().zip(means.iter()).zip(filter.iter()) {
                s += (f64::from(value) - mean) * weight;
            }
            // y += s·(x − μ_c): ascending coordinates per row.
            for ((accumulator, &value), &mean) in y_scratch.iter_mut().zip(row).zip(means) {
                *accumulator += s * (f64::from(value) - mean);
            }
        }
    }

    // cos(y, delta) — one ascending index walk, `+=` only (Issue 940).
    let mut dot = 0.0;
    let mut y_sq = 0.0;
    let mut d_sq = 0.0;
    for index in 0..dim {
        let y_value = y_scratch[index];
        let d_value = delta[index];
        dot += y_value * d_value;
        y_sq += y_value * y_value;
        d_sq += d_value * d_value;
    }
    if y_sq == 0.0 || d_sq == 0.0 || !y_sq.is_finite() || !d_sq.is_finite() {
        return None;
    }
    Some(dot / (y_sq.sqrt() * d_sq.sqrt()))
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

    // ── Issue 1276 T4 matrix (the GOAT gates; bars pre-registered here,
    //    cited to the issue, BEFORE any run — the calibration-gate law). ──

    /// The exact round-trip fixture shared by T4b/T4c: 4 axes, per class
    /// 4 deviation PAIRS `±σ_k·e_k` about the class mean. The within-group
    /// sample covariance is EXACTLY diagonal `diag(σ_k²)` (proportional),
    /// the class means are exact, and `Σ⁻¹Δ` has the closed form
    /// `d_fil[k] = Δ[k]/σ_k²` — no linear solve in the test. Power-of-two
    /// σ keeps every division exact in f64. Fixed arrays — the crate is
    /// no_std at this posture (the T1 test convention); the `2·DIM·DIM`
    /// row count is 32.
    fn class_rows_exact4(mean: &[f64; 4]) -> [f32; 32] {
        let mut rows = [0.0f32; 32];
        let mut write = 0;
        for k in 0..4 {
            // σ_k = 2^(k+1) → σ_k² = 4^(k+1), exact f64 powers of two.
            let sigma = (2.0f64).powi((k + 1) as i32);
            for sign in [1.0f64, -1.0] {
                for (axis, &m) in mean.iter().enumerate() {
                    let value = if axis == k { m + sign * sigma } else { m };
                    rows[write] = value as f32;
                    write += 1;
                }
            }
        }
        rows
    }

    /// T4b — round-trip `cos(Σ·(Σ⁻¹Δ), Δ) ≈ 1` on synthetic Σ.
    /// Pre-registered bar (issue text "≈ 1", tightened to the measured
    /// f64 roundoff bound before the run): `|cos − 1| ≤ 1e-12` — the
    /// only inexactness is two sqrt roundings in the denominator
    /// (√(16S)·√S vs 4S), ~2 ulp at f64. Construction exact (the
    /// `±σ_k·e_k` pair fixture above).
    #[test]
    fn t4b_round_trip_cosine_exact_on_synthetic_sigma() {
        const DIM: usize = 4;
        // Δ dyadic, non-axis-aligned: every coordinate non-zero.
        let delta = [0.25f64, 0.5, 0.125, 0.0625];
        // Class means split along Δ: μ± = ±Δ/2 (dyadic, exact).
        let mut mean_pos = [0.0f64; DIM];
        let mut mean_neg = [0.0f64; DIM];
        for k in 0..DIM {
            mean_pos[k] = delta[k] / 2.0;
            mean_neg[k] = -delta[k] / 2.0;
        }
        let pos = class_rows_exact4(&mean_pos);
        let neg = class_rows_exact4(&mean_neg);

        // Closed-form OLS filter on the exact diagonal Σ: d[k] = Δ[k]/σ_k²,
        // σ_k² = 4^(k+1) — exact f64 divisions.
        let mut filter = [0.0f64; DIM];
        for k in 0..DIM {
            filter[k] = delta[k] / 4.0f64.powi((k + 1) as i32);
        }

        let mut means_pos = [0.0f64; DIM];
        let mut means_neg = [0.0f64; DIM];
        let mut y = [0.0f64; DIM];
        let cos = pattern_filter_consistency_into(
            &pos,
            &neg,
            DIM,
            &filter,
            &delta,
            FilterConsistencyScratch {
                means_pos: &mut means_pos,
                means_neg: &mut means_neg,
                y: &mut y,
            },
        )
        .expect("round-trip fixture must score");
        assert!(
            (cos - 1.0).abs() <= 1e-12,
            "round-trip cos {cos} off 1.0 past the pre-registered 1e-12 bar"
        );
    }

    /// T4c CLEAN arm — a filter fit on the concept-as-written split scores
    /// ≥ 0.95 (the issue's clean bar). Same exact construction as T4b with
    /// the split's own Δ: the gate maps the filter back onto the pattern.
    #[test]
    fn t4c_clean_filter_scores_above_bar() {
        const DIM: usize = 4;
        let delta = [0.25f64, 0.5, 0.125, 0.0625];
        let mut mean_pos = [0.0f64; DIM];
        let mut mean_neg = [0.0f64; DIM];
        for k in 0..DIM {
            mean_pos[k] = delta[k] / 2.0;
            mean_neg[k] = -delta[k] / 2.0;
        }
        let pos = class_rows_exact4(&mean_pos);
        let neg = class_rows_exact4(&mean_neg);

        let mut filter = [0.0f64; DIM];
        for k in 0..DIM {
            filter[k] = delta[k] / 4.0f64.powi((k + 1) as i32);
        }

        let mut means_pos = [0.0f64; DIM];
        let mut means_neg = [0.0f64; DIM];
        let mut y = [0.0f64; DIM];
        let cos = pattern_filter_consistency_into(
            &pos,
            &neg,
            DIM,
            &filter,
            &delta,
            FilterConsistencyScratch {
                means_pos: &mut means_pos,
                means_neg: &mut means_neg,
                y: &mut y,
            },
        )
        .expect("clean fixture must score");
        assert!(
            cos >= 0.95,
            "clean cos {cos} below the pre-registered 0.95 bar"
        );
    }

    /// T4c CONTAMINATED arm — a filter fit on a CONFOUNDED split fails the
    /// bar against the true pattern. The confound split's classes differ
    /// along `e₀` only (Δ_conf ∝ e₀); the true pattern Δ is the T4b
    /// direction (orthogonal spread). Pre-registered refusal bars (fixed
    /// before the run): `cos ≤ 0.5` AND strictly below the 0.95 clean bar.
    /// For Δ = (4, 8, 2, 1)/16, the cosine with e₀ is 4/√85 ≈ 0.434.
    #[test]
    fn t4c_contaminated_filter_refused() {
        const DIM: usize = 4;
        // The TRUE written pattern (what the consumer wants specified).
        let true_delta = [0.25f64, 0.5, 0.125, 0.0625];
        // The confounded split: classes differ along e₀ ONLY; same
        // anisotropic noise construction (σ_k = 2^(k+1)).
        let mut confound_pos_mean = [0.0f64; DIM];
        let mut confound_neg_mean = [0.0f64; DIM];
        confound_pos_mean[0] = 2.0;
        confound_neg_mean[0] = -2.0;
        let pos = class_rows_exact4(&confound_pos_mean);
        let neg = class_rows_exact4(&confound_neg_mean);

        // The filter a confounded fit produces: Σ⁻¹Δ_conf ∝ e₀
        // (component 0 only — the closed form on the diagonal Σ).
        let mut filter = [0.0f64; DIM];
        filter[0] = 1.0 / 4.0f64.powi(1);

        let mut means_pos = [0.0f64; DIM];
        let mut means_neg = [0.0f64; DIM];
        let mut y = [0.0f64; DIM];
        let cos = pattern_filter_consistency_into(
            &pos,
            &neg,
            DIM,
            &filter,
            &true_delta,
            FilterConsistencyScratch {
                means_pos: &mut means_pos,
                means_neg: &mut means_neg,
                y: &mut y,
            },
        )
        .expect("contaminated fixture must score");
        let expected = 4.0 / 85.0_f64.sqrt();
        assert!(
            (cos - expected).abs() <= 1e-12,
            "contaminated cos {cos} differs from the analytic value {expected}"
        );
        assert!(
            cos <= 0.5,
            "contaminated cos {cos} above the pre-registered 0.5 refusal bar"
        );
        assert!(
            cos < 0.95,
            "contaminated cos {cos} must sit strictly below the clean bar"
        );
    }

    /// T3 — the FitKind anchors carry their γ closed forms and the T1
    /// artifact stamps `Pattern` with an absent consistency until a
    /// paired filter is scored (never a zero).
    #[test]
    fn t3_fitkind_anchors_and_artifact_record() {
        assert_eq!(FitKind::OlsFilter.anchor_gamma(), 0.0);
        assert_eq!(FitKind::Pattern.anchor_gamma(), 1.0);
        assert_eq!(FitKind::Pca.anchor_gamma(), f64::INFINITY);
        assert_ne!(FitKind::Pattern, FitKind::OlsFilter);
        assert_ne!(FitKind::Pattern, FitKind::Pca);
        // repr(u8) discriminants pinned (the wire-stability convention).
        assert_eq!(FitKind::OlsFilter as u8, 0);
        assert_eq!(FitKind::Pattern as u8, 1);
        assert_eq!(FitKind::Pca as u8, 2);

        const DIM: usize = 2;
        let mut means_pos = [0.0f64; DIM];
        let mut means_neg = [0.0f64; DIM];
        let mut out = [0.0f64; DIM];
        let fit = pattern_direction_into(
            &[1.0f32, 0.5, 1.0, 0.5],
            &[0.0f32, 0.0, 0.0, 0.0],
            DIM,
            &mut means_pos,
            &mut means_neg,
            &mut out,
        )
        .expect("fixture must fit");
        assert_eq!(fit.kind, FitKind::Pattern);
        assert_eq!(fit.filter_consistency, None);
    }
}
