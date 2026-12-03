//! FP-Solve — closed-form loop-depth repair for looped forwards (Issue 1248,
//! promoted to a library surface by Issue 1260).
//!
//! A loop that runs healthy to depth `d` supervises its own extension to
//! `d+1`: per control matrix, capture the matrix's inputs on passes `1..d`
//! (the keep set) and at pass `d+1` (the edit set), label each edit row with
//! `dY = y_d − y_{d+1}` (the loop's OWN pass-d output — no facts, no teacher,
//! no gradient), then solve the protected ridge
//!
//! ```text
//! Δᵀ = (G_edit + λ_keep·G_keep + λ₂·I)⁻¹ · (X_editᵀ·dY / N_e)
//! G_* = mean Grams (each normalized by its own row count)
//! λ₂  = ridge_frac · tr(G_edit) / d_in
//! ```
//!
//! and ship `Δ ≈ U·Vᵀ` (thin-SVD rank-r truncation, dropped energy
//! reported) as an unmerged overlay `y = W·x + U·(Vᵀ·x)`; the base matrix
//! never moves and an empty overlay demotes byte-identically.
//!
//! Numerics: f64 solve with fixed sequential folds and no FMA (Issue-940
//! determinism — the shared `linalg::cholesky_f64` uses `mul_add`, which
//! would move the bits the 1248 golden pins), f32 apply rows. Model-generic:
//! the caller runs its own forward and pushes rows through
//! [`FpSolveCaptureBuilder`]. Rectangular matrices (`d_in ≠ d_out`) are
//! supported. Validated on the hermetic `loop_depth_ood` fixture only
//! (Issue 1248 T1–T7: repair 0.403 → 1.0000 at d+1, holds at d+2/d+3 —
//! 0.9988 before Issue 1260's σ-fold fix); the
//! real-model cell is the consumer's (riir-train Issue 713 T3).

use std::cmp::Ordering;
use std::fmt;

/// The solve's configuration. Defaults are the Issue-1248 pre-registered
/// constants (`ridge_frac` pins the 0.06 spelling — Research 697 row 7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FpSolveConfig {
    /// λ_keep — weight of the pass-domain keep Gram.
    pub keep_weight: f64,
    /// λ₂ = ridge_frac · tr(G_edit)/d_in (scale-invariant ridge).
    pub ridge_frac: f64,
    /// Rank cap of the overlay (thin-SVD truncation of the solved Δ).
    pub rank_r: usize,
}

impl Default for FpSolveConfig {
    fn default() -> Self {
        Self {
            keep_weight: 1.0,
            ridge_frac: 0.06,
            rank_r: 8,
        }
    }
}

/// Why a capture or solve was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum FpSolveError {
    /// A dimension was zero or a row's length disagreed with it.
    Shape {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// The capture holds no keep rows or no edit rows.
    EmptyCapture { keep_rows: usize, edit_rows: usize },
    /// The protected M-matrix was not SPD (the F9 conditioning refusal).
    NotPositiveDefinite { pivot: usize, value: f64 },
}

impl fmt::Display for FpSolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape {
                what,
                expected,
                got,
            } => write!(f, "fp_solve shape: {what} expected {expected}, got {got}"),
            Self::EmptyCapture {
                keep_rows,
                edit_rows,
            } => write!(
                f,
                "fp_solve capture empty: {keep_rows} keep rows, {edit_rows} edit rows"
            ),
            Self::NotPositiveDefinite { pivot, value } => {
                write!(f, "fp_solve M-matrix not SPD (diag {pivot} = {value})")
            }
        }
    }
}

impl std::error::Error for FpSolveError {}

fn check_len(what: &'static str, expected: usize, got: usize) -> Result<(), FpSolveError> {
    if expected == got {
        return Ok(());
    }
    Err(FpSolveError::Shape {
        what,
        expected,
        got,
    })
}

/// Accumulates capture rows for one control matrix on the serving posture.
/// The input rows are what the matrix actually multiplies (post-norm).
#[derive(Clone, Debug)]
pub struct FpSolveCaptureBuilder {
    d_in: usize,
    d_out: usize,
    x_keep: Vec<f32>,
    x_edit: Vec<f32>,
    dy: Vec<f64>,
}

impl FpSolveCaptureBuilder {
    pub fn new(d_in: usize, d_out: usize) -> Self {
        Self {
            d_in,
            d_out,
            x_keep: Vec::new(),
            x_edit: Vec::new(),
            dy: Vec::new(),
        }
    }

    /// Pre-size for `keep_rows`/`edit_rows` so pushes do not reallocate.
    pub fn with_capacity(d_in: usize, d_out: usize, keep_rows: usize, edit_rows: usize) -> Self {
        Self {
            d_in,
            d_out,
            x_keep: Vec::with_capacity(keep_rows * d_in),
            x_edit: Vec::with_capacity(edit_rows * d_in),
            dy: Vec::with_capacity(edit_rows * d_out),
        }
    }

    /// A matrix input seen on a healthy pass `1..d` (the keep set).
    pub fn push_keep(&mut self, x: &[f32]) -> Result<(), FpSolveError> {
        check_len("keep row (d_in)", self.d_in, x.len())?;
        self.x_keep.extend_from_slice(x);
        Ok(())
    }

    /// The matrix input at pass `d+1`, labelled by the loop itself:
    /// `dY = y_pass_d − y_pass_next` (the matrix outputs at passes d and d+1
    /// of the same row).
    pub fn push_edit(
        &mut self,
        x: &[f32],
        y_pass_d: &[f32],
        y_pass_next: &[f32],
    ) -> Result<(), FpSolveError> {
        check_len("edit row (d_in)", self.d_in, x.len())?;
        check_len("pass-d output (d_out)", self.d_out, y_pass_d.len())?;
        check_len("pass-d+1 output (d_out)", self.d_out, y_pass_next.len())?;
        self.x_edit.extend_from_slice(x);
        for (a, b) in y_pass_d.iter().zip(y_pass_next) {
            self.dy.push((*a as f64) - (*b as f64));
        }
        Ok(())
    }

    /// Seal the capture and compute its BLAKE3 digest.
    pub fn finish(self) -> Result<FpSolveCapture, FpSolveError> {
        if self.d_in == 0 || self.d_out == 0 {
            return Err(FpSolveError::Shape {
                what: "d_in/d_out (nonzero)",
                expected: 1,
                got: 0,
            });
        }
        let keep_rows = self.x_keep.len() / self.d_in;
        let edit_rows = self.x_edit.len() / self.d_in;
        if keep_rows == 0 || edit_rows == 0 {
            return Err(FpSolveError::EmptyCapture {
                keep_rows,
                edit_rows,
            });
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(&f32_le_bytes(&self.x_keep));
        hasher.update(&f32_le_bytes(&self.x_edit));
        hasher.update(&f64_le_bytes(&self.dy));
        Ok(FpSolveCapture {
            d_in: self.d_in,
            d_out: self.d_out,
            x_keep: self.x_keep,
            x_edit: self.x_edit,
            dy: self.dy,
            capture_digest: hasher.finalize(),
        })
    }
}

/// A sealed capture: keep rows `N_k × d_in`, edit rows `N_e × d_in`, labels
/// `N_e × d_out` (row-major).
#[derive(Clone, Debug)]
pub struct FpSolveCapture {
    pub d_in: usize,
    pub d_out: usize,
    pub x_keep: Vec<f32>,
    pub x_edit: Vec<f32>,
    pub dy: Vec<f64>,
    /// BLAKE3 over keep ‖ edit ‖ labels (little-endian) — the envelope binds it.
    pub capture_digest: blake3::Hash,
}

/// The solved edit and its rank-r overlay.
#[derive(Clone, Debug)]
pub struct FpSolveArtifact {
    pub d_in: usize,
    pub d_out: usize,
    /// The full solved Δ (f64, `d_out × d_in`, apply convention `Δ·x`).
    pub dw_full: Vec<f64>,
    /// `Δ ≈ U·Vᵀ` in f64: U is `r × d_out` (σ folded in), V is `r × d_in`
    /// (orthonormal rows), row-major.
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    /// Σσ² kept and dropped by the truncation (disclosed, never hidden).
    pub kept_energy: f64,
    pub dropped_energy: f64,
    /// The apply-side rows (U, V rounded to f32).
    pub u32: Vec<f32>,
    pub v32: Vec<f32>,
    /// BLAKE3 over capture digest ‖ config ‖ the f32 overlay bytes.
    pub envelope_digest: blake3::Hash,
}

impl FpSolveArtifact {
    pub fn rank(&self) -> usize {
        self.v32.len() / self.d_in
    }
}

/// The protected-ridge solve + thin-SVD rank-r truncation.
pub fn fp_solve_edit(
    capture: &FpSolveCapture,
    cfg: &FpSolveConfig,
) -> Result<FpSolveArtifact, FpSolveError> {
    let d_in = capture.d_in;
    let d_out = capture.d_out;
    if d_in == 0 || d_out == 0 {
        return Err(FpSolveError::Shape {
            what: "d_in/d_out (nonzero)",
            expected: 1,
            got: 0,
        });
    }
    let n_keep = capture.x_keep.len() / d_in;
    let n_edit = capture.x_edit.len() / d_in;
    if n_keep == 0 || n_edit == 0 {
        return Err(FpSolveError::EmptyCapture {
            keep_rows: n_keep,
            edit_rows: n_edit,
        });
    }
    check_len("keep rows (N_k·d_in)", n_keep * d_in, capture.x_keep.len())?;
    check_len("edit rows (N_e·d_in)", n_edit * d_in, capture.x_edit.len())?;
    check_len("labels (N_e·d_out)", n_edit * d_out, capture.dy.len())?;

    let mut g_edit = vec![0.0f64; d_in * d_in];
    for row in capture.x_edit.chunks_exact(d_in) {
        gram_into(&mut g_edit, row, d_in);
    }
    for c in &mut g_edit {
        *c /= n_edit as f64;
    }
    let mut g_keep = vec![0.0f64; d_in * d_in];
    for row in capture.x_keep.chunks_exact(d_in) {
        gram_into(&mut g_keep, row, d_in);
    }
    for c in &mut g_keep {
        *c /= n_keep as f64;
    }
    let tr: f64 = (0..d_in).map(|i| g_edit[i * d_in + i]).sum();
    let ridge = cfg.ridge_frac * tr / d_in as f64;
    let mut m = vec![0.0f64; d_in * d_in];
    for i in 0..d_in {
        for j in 0..d_in {
            m[i * d_in + j] = g_edit[i * d_in + j]
                + cfg.keep_weight * g_keep[i * d_in + j]
                + if i == j { ridge } else { 0.0 };
        }
    }
    let mut rhs = vec![0.0f64; d_in * d_out];
    for (row, dyr) in capture
        .x_edit
        .chunks_exact(d_in)
        .zip(capture.dy.chunks_exact(d_out))
    {
        for i in 0..d_in {
            for j in 0..d_out {
                rhs[i * d_out + j] += (row[i] as f64) * dyr[j] / n_edit as f64;
            }
        }
    }

    // Δᵀ = M⁻¹·rhs, one SPD solve per output column; transposed to the apply
    // convention Δ BEFORE the rank-r fit so U·Vᵀ ≈ Δ directly (the 1248 T5
    // solve-side transpose bug lived here).
    let l = cholesky_lower(&m, d_in)?;
    let mut dw_full = vec![0.0f64; d_out * d_in];
    let mut col = vec![0.0f64; d_in];
    let mut forward = vec![0.0f64; d_in];
    let mut sol = vec![0.0f64; d_in];
    for j in 0..d_out {
        for (i, slot) in col.iter_mut().enumerate() {
            *slot = rhs[i * d_out + j];
        }
        cholesky_solve(&l, &col, &mut forward, &mut sol, d_in);
        for (i, &s) in sol.iter().enumerate() {
            dw_full[j * d_in + i] = s;
        }
    }

    // Thin SVD via the eigendecomposition of ΔᵀΔ: eigvecs give V and σ²,
    // U = Δ·v = σ·u so U·Vᵀ is the rank-r Δ itself. 1248 shipped U = Δ·v/σ
    // (unit u, every direction rescaled by 1/σ) and its cosine-only bars could
    // not see it; Issue 1260's rectangular fit test pins the magnitude.
    let mut gram = vec![0.0f64; d_in * d_in];
    for i in 0..d_in {
        for j in 0..d_in {
            gram[i * d_in + j] = (0..d_out)
                .map(|t| dw_full[t * d_in + i] * dw_full[t * d_in + j])
                .sum();
        }
    }
    let mut vecs = vec![0.0f64; d_in * d_in];
    let eigs = jacobi_symmetric(&mut gram, &mut vecs, d_in);
    let mut pairs: Vec<(f64, usize)> = eigs.iter().copied().zip(0..d_in).collect();
    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    let r = cfg.rank_r.min(d_in);
    let mut u = vec![0.0f64; r * d_out];
    let mut v = vec![0.0f64; r * d_in];
    let mut kept_energy = 0.0f64;
    let mut dropped_energy = 0.0f64;
    for (rank, &(eig, eig_col)) in pairs.iter().enumerate() {
        let sv = eig.max(0.0).sqrt();
        if rank >= r {
            dropped_energy += sv * sv;
            continue;
        }
        kept_energy += sv * sv;
        for d0 in 0..d_in {
            v[rank * d_in + d0] = vecs[d0 * d_in + eig_col];
        }
        for d0 in 0..d_out {
            let u_acc: f64 = (0..d_in)
                .map(|t| dw_full[d0 * d_in + t] * vecs[t * d_in + eig_col])
                .sum();
            u[rank * d_out + d0] = u_acc;
        }
    }

    let u32: Vec<f32> = u.iter().map(|&c| c as f32).collect();
    let v32: Vec<f32> = v.iter().map(|&c| c as f32).collect();
    let mut hasher = blake3::Hasher::new();
    hasher.update(capture.capture_digest.as_bytes());
    hasher.update(&cfg.keep_weight.to_le_bytes());
    hasher.update(&cfg.ridge_frac.to_le_bytes());
    hasher.update(&(cfg.rank_r as u64).to_le_bytes());
    hasher.update(&f32_le_bytes(&u32));
    hasher.update(&f32_le_bytes(&v32));
    Ok(FpSolveArtifact {
        d_in,
        d_out,
        dw_full,
        u,
        v,
        kept_energy,
        dropped_energy,
        u32,
        v32,
        envelope_digest: hasher.finalize(),
    })
}

/// Reusable buffers for [`overlay_add_into`] (alloc once, then steady-state
/// zero-alloc).
#[derive(Clone, Debug, Default)]
pub struct OverlayScratch {
    dots: Vec<f32>,
    delta: Vec<f32>,
}

/// The unmerged overlay apply: `y += U·(Vᵀ·x)` with `x` the input the base
/// matrix multiplied (`d_in = x.len()`, `d_out = y.len()`). The delta is
/// summed in full before it is added so the result matches the merged
/// semantics' rounding order; an empty overlay leaves `y` untouched.
pub fn overlay_add_into(
    u32: &[f32],
    v32: &[f32],
    x: &[f32],
    scratch: &mut OverlayScratch,
    y: &mut [f32],
) -> Result<(), FpSolveError> {
    let d_in = x.len();
    let d_out = y.len();
    if v32.is_empty() && u32.is_empty() {
        return Ok(());
    }
    if d_in == 0 || d_out == 0 || !v32.len().is_multiple_of(d_in) {
        return Err(FpSolveError::Shape {
            what: "overlay V rows (r·d_in)",
            expected: d_in,
            got: v32.len(),
        });
    }
    let r = v32.len() / d_in;
    check_len("overlay U rows (r·d_out)", r * d_out, u32.len())?;
    scratch.dots.clear();
    scratch.dots.resize(r, 0.0);
    for (dot, vrow) in scratch.dots.iter_mut().zip(v32.chunks_exact(d_in)) {
        *dot = x.iter().zip(vrow).map(|(a, b)| a * b).sum::<f32>();
    }
    scratch.delta.clear();
    scratch.delta.resize(d_out, 0.0);
    for (&c, urow) in scratch.dots.iter().zip(u32.chunks_exact(d_out)) {
        for (slot, &uval) in scratch.delta.iter_mut().zip(urow) {
            *slot += c * uval;
        }
    }
    for (yv, dv) in y.iter_mut().zip(&scratch.delta) {
        *yv += *dv;
    }
    Ok(())
}

fn gram_into(g: &mut [f64], row: &[f32], n: usize) {
    for i in 0..n {
        for j in 0..n {
            g[i * n + j] += (row[i] as f64) * (row[j] as f64);
        }
    }
}

fn f32_le_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for f in v {
        b.extend_from_slice(&f.to_le_bytes());
    }
    b
}

fn f64_le_bytes(v: &[f64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 8);
    for f in v {
        b.extend_from_slice(&f.to_le_bytes());
    }
    b
}

fn cholesky_lower(m: &[f64], n: usize) -> Result<Vec<f64>, FpSolveError> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut acc = m[i * n + j];
            for k in 0..j {
                acc -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if acc <= 1e-12 {
                    return Err(FpSolveError::NotPositiveDefinite {
                        pivot: i,
                        value: acc,
                    });
                }
                l[i * n + i] = acc.sqrt();
            } else {
                l[i * n + j] = acc / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// `L·Lᵀ·x = b` by forward then backward substitution.
fn cholesky_solve(l: &[f64], b: &[f64], y: &mut [f64], x: &mut [f64], n: usize) {
    for i in 0..n {
        let mut acc = b[i];
        for k in 0..i {
            acc -= l[i * n + k] * y[k];
        }
        y[i] = acc / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut acc = y[i];
        for k in (i + 1)..n {
            acc -= l[k * n + i] * x[k];
        }
        x[i] = acc / l[i * n + i];
    }
}

/// Cyclic Jacobi (largest off-diagonal first, ≤ 60 rotations) of a symmetric
/// `n×n` matrix, destroyed in place. Eigenvalues come back in DIAGONAL order
/// (unsorted), index i ↔ eigenvector column i of `v_out`. Kept separate from
/// `karc::jacobi_eigen` / `linalg::symmetric_eig` because the 1248 golden
/// pins this exact rotation sequence.
fn jacobi_symmetric(m: &mut [f64], v_out: &mut [f64], n: usize) -> Vec<f64> {
    for i in 0..n {
        for j in 0..n {
            v_out[i * n + j] = if i == j { 1.0 } else { 0.0 };
        }
    }
    if n < 2 {
        return (0..n).map(|i| m[i * n + i]).collect();
    }
    for _ in 0..60 {
        let mut off = 0.0f64;
        let (mut p, mut q) = (0usize, 1usize);
        for i in 0..n {
            for j in (i + 1)..n {
                let a = m[i * n + j].abs();
                if a > off {
                    off = a;
                    p = i;
                    q = j;
                }
            }
        }
        if off < 1e-12 {
            break;
        }
        let app = m[p * n + p];
        let aqq = m[q * n + q];
        let apq = m[p * n + q];
        let theta = (aqq - app) / (2.0 * apq);
        let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
        let c = 1.0 / (t * t + 1.0).sqrt();
        let s = t * c;
        for k in 0..n {
            let mkp = m[k * n + p];
            let mkq = m[k * n + q];
            m[k * n + p] = c * mkp - s * mkq;
            m[k * n + q] = s * mkp + c * mkq;
        }
        for k in 0..n {
            let mpk = m[p * n + k];
            let mqk = m[q * n + k];
            m[p * n + k] = c * mpk - s * mqk;
            m[q * n + k] = s * mpk + c * mqk;
        }
        for k in 0..n {
            let vkp = v_out[k * n + p];
            let vkq = v_out[k * n + q];
            v_out[k * n + p] = c * vkp - s * vkq;
            v_out[k * n + q] = s * vkp + c * vkq;
        }
    }
    (0..n).map(|i| m[i * n + i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A rectangular (d_in = 3, d_out = 2) capture whose labels are an exact
    /// linear map of the edit inputs: with a tiny ridge and no keep weight
    /// the full-rank solve recovers that map on the edit rows.
    #[test]
    fn rectangular_solve_fits_a_linear_label_map() {
        let target = [[1.0f32, -2.0, 0.5], [0.25, 0.0, 3.0]];
        let mut builder = FpSolveCaptureBuilder::new(3, 2);
        builder.push_keep(&[0.1, 0.2, 0.3]).expect("keep row");
        let edit_rows = [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for x in &edit_rows {
            let y_next = [0.0f32; 2];
            let y_d: Vec<f32> = target
                .iter()
                .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect();
            builder.push_edit(x, &y_d, &y_next).expect("edit row");
        }
        let capture = builder.finish().expect("capture");
        let cfg = FpSolveConfig {
            keep_weight: 0.0,
            ridge_frac: 1e-9,
            rank_r: 3,
        };
        let art = fp_solve_edit(&capture, &cfg).expect("solve");
        assert_eq!(art.rank(), 3);
        assert!(art.dropped_energy.abs() < 1e-12);
        let mut scratch = OverlayScratch::default();
        for x in &edit_rows {
            let mut y = [0.0f32; 2];
            overlay_add_into(&art.u32, &art.v32, x, &mut scratch, &mut y).expect("apply");
            for (o, row) in target.iter().enumerate() {
                let want: f32 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                assert!((y[o] - want).abs() < 1e-4, "out {o}: {} vs {want}", y[o]);
            }
        }
    }

    #[test]
    fn empty_overlay_is_structural_identity() {
        let mut y = [1.5f32, -0.0, 2.0];
        let before = y;
        overlay_add_into(
            &[],
            &[],
            &[1.0, 2.0],
            &mut OverlayScratch::default(),
            &mut y,
        )
        .expect("empty overlay");
        assert_eq!(
            y.map(f32::to_bits),
            before.map(f32::to_bits),
            "bitwise untouched"
        );
    }

    #[test]
    fn shape_and_emptiness_are_refused() {
        let mut builder = FpSolveCaptureBuilder::new(2, 2);
        assert!(matches!(
            builder.push_keep(&[1.0]),
            Err(FpSolveError::Shape { .. })
        ));
        assert!(matches!(
            builder.push_edit(&[1.0, 0.0], &[1.0], &[0.0, 0.0]),
            Err(FpSolveError::Shape { .. })
        ));
        builder.push_keep(&[1.0, 0.0]).expect("keep row");
        assert!(matches!(
            builder.finish(),
            Err(FpSolveError::EmptyCapture { edit_rows: 0, .. })
        ));
        let mut y = [0.0f32; 2];
        assert!(matches!(
            overlay_add_into(
                &[1.0; 3],
                &[1.0; 3],
                &[1.0, 1.0],
                &mut OverlayScratch::default(),
                &mut y
            ),
            Err(FpSolveError::Shape { .. })
        ));
    }
}
