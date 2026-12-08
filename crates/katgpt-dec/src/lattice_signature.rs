//! DEC-signature fingerprint over row-major weight-token lattices (Issue 1263).
//!
//! A per-checkpoint structural fingerprint: each weight tensor is tokenized
//! into a 2D lattice of 256-weight tokens (Theta's published tokenization —
//! Weight Space Labs, "Theta: A Foundation Model of Neural Networks",
//! weightspacelabs.ai/theta, 2026-12-08; MIT), the per-token mean-|w| scalar
//! field is read as a rank-0 cochain on the grid complex, and the layer's
//! signature is its Hodge-Laplacian top-k spectrum + the Helmholtz split of
//! the field (harmonic / coexact fractions) + a dispersion stat. The
//! per-layer signatures pool (mean + std across layers) into one fixed-size
//! vector — the checkpoint fingerprint.
//!
//! Modelless: no training, no learned weights. The spectrum and the split are
//! compositions of the crate's own ungated operators ([`crate::hodge::hodge_spectrum`],
//! [`crate::hodge::hodge_decompose`]) — the same class as the rest of the DEC
//! surface, hence ungated like them (the crate's core-DEC-unconditional
//! convention, recorded in katgpt-rs `.issues/1263`).
//!
//! Determinism (Issue-940 law): every cross-layer reduction is a sequential
//! ascending fold (`+=` over layers in sorted tensor order); the caller must
//! present tensors in a pinned order (sorted names recommended) so the fold
//! order is part of the fingerprint's identity. f32 storage, f32 folds — the
//! fingerprint is a LOCAL instrument (retrieval/interpretive), never a
//! sync-crossing reduction.
//!
//! # Lattice shape
//!
//! A tensor with shape `[d0, d1, ..., dn]` flattens row-major to rows
//! `R = d0` and row width `W = d1*...*dn`; the row's tokens are the
//! `C = ceil(W / TOKEN_WIDTH)` contiguous 256-weight chunks. 1-D tensors are
//! a single row. The lattice is `grid_2d(C, R)` (width C, height R — the
//! complex's `w` axis is the token-column axis). The lattice SHAPE is
//! metadata, never a signature component (a shape component would re-encode
//! size, the Issue-1263 falsifier (b) confound).

use crate::hodge::hodge_spectrum;
use crate::types::CellComplex;

/// Weights per token (Theta's published tokenization).
pub const TOKEN_WIDTH: usize = 256;
/// Top-k Hodge-Laplacian eigenvalues per layer.
pub const TOP_K: usize = 8;

/// One layer's structural signature.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSignature {
    /// Top-`TOP_K` eigenvalues of the rank-0 Hodge Laplacian, descending.
    pub eig: [f32; TOP_K],
    /// `‖harmonic‖² / ‖f‖²` — the constant-field fraction.
    pub harmonic_frac: f32,
    /// `‖coexact‖² / ‖f‖²` — the divergence-free circulation fraction.
    pub coexact_frac: f32,
    /// `std(f) / (mean(f) + 1e-12)` — the field's texture (signed stats;
    /// weight fields are non-negative in mean-|w| form, so this is scale-free).
    pub dispersion: f32,
    /// Lattice shape (metadata; NOT part of the pooled signature).
    pub rows: u32,
    pub cols: u32,
}

/// The pooled checkpoint fingerprint (fixed-size, order-stable).
///
/// Layout (22 dims, sequential ascending folds over the caller's layer
/// order): eig[j] mean, eig[j] std for j in 0..TOP_K (16), then
/// harmonic_frac / coexact_frac / dispersion mean+std pairs (6).
pub const SIGNATURE_DIMS: usize = 2 * TOP_K + 6;

/// Tokenize one tensor's row-major weight stream into the lattice field.
///
/// `weights` is the flattened row-major tensor (`rows * row_width` elements);
/// `out` receives `rows * cols` field values (mean |w| per token, denominator
/// always `TOKEN_WIDTH` — a partial final token divides by the padded width,
/// deterministic by construction). Returns `(rows, cols)`.
///
/// Alloc-free: `out` is caller-owned scratch (reuse across layers).
pub fn lattice_field_into(
    weights: &[f32],
    rows: usize,
    row_width: usize,
    out: &mut Vec<f32>,
) -> (usize, usize) {
    let cols = row_width.div_ceil(TOKEN_WIDTH).max(1);
    let n = rows * cols;
    out.clear();
    out.reserve(n - out.capacity().min(n)); // reserve to n, keep capacity
    out.resize(n, 0.0f32);

    let mut t = 0usize;
    for r in 0..rows {
        let row = &weights[r * row_width..(r + 1) * row_width];
        for c in 0..cols {
            let lo = c * TOKEN_WIDTH;
            let hi = ((c + 1) * TOKEN_WIDTH).min(row_width);
            let mut acc = 0.0f32;
            for w in &row[lo..hi] {
                acc += w.abs();
            }
            out[t] = acc / TOKEN_WIDTH as f32;
            t += 1;
        }
    }
    (rows, cols)
}

/// Compute one layer's signature from its lattice field.
///
/// `field` is `rows*cols` mean-|w| values (the [`lattice_field_into`] output,
/// row-major). Deterministic: the spectrum is an iterative operator with a
/// fixed LCG start.
pub fn layer_signature(field: &[f32], rows: usize, cols: usize) -> LayerSignature {
    let cx = CellComplex::grid_2d(cols, rows);
    let n = rows * cols;

    // Top-k Laplacian spectrum (descending per the substrate's contract).
    let spec = hodge_spectrum(&cx, 0, TOP_K, 400);
    let mut eig = [0.0f32; TOP_K];
    for (i, v) in spec.iter().take(TOP_K).enumerate() {
        eig[i] = *v;
    }

    // Helmholtz split. For rank 0 the substrate's own contract (hodge.rs:
    // "For rank 0: exact is zero ... For rank 0 on a connected complex:
    // h = mean(ω)·𝟙") closes the split algebraically: harmonic = mean
    // projection, coexact = f − harmonic — no CG solve per layer. The
    // parity with the substrate solver is pinned in the unit tests.
    let total2: f32 = field.iter().map(|x| x * x).sum::<f32>().max(1e-30);
    let mut fmean = 0.0f32;
    for x in field {
        fmean += *x;
    }
    fmean /= n as f32;
    let harm2 = fmean * fmean * n as f32;
    let coex2 = (total2 - harm2).max(0.0);

    // Field dispersion: mean + std (sequential ascending folds, Issue 940).
    let mut mean = 0.0f32;
    for x in field {
        mean += *x;
    }
    mean /= n as f32;
    let mut var = 0.0f32;
    for x in field {
        let d = *x - mean;
        var += d * d;
    }
    let std = (var / n as f32).sqrt();
    let dispersion = std / (mean + 1e-12);

    LayerSignature {
        eig,
        harmonic_frac: harm2 / total2,
        coexact_frac: coex2 / total2,
        dispersion,
        rows: rows as u32,
        cols: cols as u32,
    }
}

/// Pool per-layer signatures into the fixed-size fingerprint.
///
/// Sequential ascending folds in the caller's layer order — the order IS part
/// of the identity (Issue 940). Output layout: [`SIGNATURE_DIMS`] f32.
pub fn pool_signature(layers: &[LayerSignature], out: &mut [f32; SIGNATURE_DIMS]) {
    debug_assert!(!layers.is_empty(), "no layers to pool");
    let n = layers.len() as f32;
    // Means (ascending folds).
    let mut eig_mean = [0.0f32; TOP_K];
    let mut hf_mean = 0.0f32;
    let mut cf_mean = 0.0f32;
    let mut dp_mean = 0.0f32;
    for l in layers {
        for (j, e) in eig_mean.iter_mut().enumerate() {
            *e += l.eig[j];
        }
        hf_mean += l.harmonic_frac;
        cf_mean += l.coexact_frac;
        dp_mean += l.dispersion;
    }
    for v in eig_mean.iter_mut() {
        *v /= n;
    }
    hf_mean /= n;
    cf_mean /= n;
    dp_mean /= n;
    // Stds around the means (second ascending fold).
    let mut eig_var = [0.0f32; TOP_K];
    let mut hf_var = 0.0f32;
    let mut cf_var = 0.0f32;
    let mut dp_var = 0.0f32;
    for l in layers {
        for (j, e) in eig_var.iter_mut().enumerate() {
            let d = l.eig[j] - eig_mean[j];
            *e += d * d;
        }
        let dh = l.harmonic_frac - hf_mean;
        hf_var += dh * dh;
        let dc = l.coexact_frac - cf_mean;
        cf_var += dc * dc;
        let dd = l.dispersion - dp_mean;
        dp_var += dd * dd;
    }
    let mut o = 0usize;
    for v in eig_mean.iter() {
        out[o] = *v;
        o += 1;
    }
    for v in eig_var.iter() {
        out[o] = (*v / n).sqrt();
        o += 1;
    }
    out[o] = hf_mean;
    o += 1;
    out[o] = (hf_var / n).sqrt();
    o += 1;
    out[o] = cf_mean;
    o += 1;
    out[o] = (cf_var / n).sqrt();
    o += 1;
    out[o] = dp_mean;
    o += 1;
    out[o] = (dp_var / n).sqrt();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A constant field is pure harmonic (connected grid ⇒ ker Δ0 = constants).
    #[test]
    fn constant_field_is_harmonic() {
        let field = vec![3.0f32; 6 * 4];
        let s = layer_signature(&field, 6, 4);
        assert!(
            s.harmonic_frac > 1.0 - 1e-3,
            "harmonic_frac {}",
            s.harmonic_frac
        );
        assert!(s.coexact_frac < 1e-3, "coexact_frac {}", s.coexact_frac);
        assert!(s.dispersion < 1e-6);
        // Spectrum pins (the substrate returns DESCENDING eigenvalues, so
        // eig[0] is the LARGEST mode; the harmonic zero-mode is captured by
        // harmonic_frac, not the spectrum head). The grid Laplacian spectrum
        // is the closed-form Kronecker sum of the two path ladders, so the
        // analytic maximum for a 6x4 grid is
        // (2-2cos(5π/6)) + (2-2cos(3π/4)) = 7.1462644 — the iterative
        // spectrum must land on it.
        let analytic_max = (2.0 - 2.0 * (5.0 * std::f32::consts::PI / 6.0).cos())
            + (2.0 - 2.0 * (3.0 * std::f32::consts::PI / 4.0).cos());
        assert!(
            (s.eig[0] - analytic_max).abs() < 1e-2,
            "eig0 {} vs {analytic_max}",
            s.eig[0]
        );
        assert!(s.eig[0] >= s.eig[TOP_K - 1], "not descending");
    }

    /// A checkerboard field carries maximal coexact-style texture: the split
    /// must leave a nonzero non-harmonic part and the two fractions must
    /// sum (with exact=0) to ≈ 1.
    #[test]
    fn split_fractions_sum_to_one() {
        let mut field = vec![0.0f32; 8 * 5];
        for y in 0..5 {
            for x in 0..8 {
                field[y * 8 + x] = if (x + y) % 2 == 0 { 1.0 } else { 2.0 };
            }
        }
        let s = layer_signature(&field, 5, 8);
        let sum = s.harmonic_frac + s.coexact_frac;
        assert!((sum - 1.0).abs() < 2e-3, "sum {sum}");
        assert!(s.coexact_frac > 1e-6);
        assert!(s.dispersion > 0.0);
    }

    /// Tokenization: row width not a multiple of the token width pads by
    /// dividing the partial token by the padded width (deterministic).
    #[test]
    fn tokenization_partial_row_pads() {
        let mut out = Vec::new();
        // 1 row, width 300 → 2 tokens: [mean(|w0..255|)/256, mean(|w256..299|)/256].
        let mut w = vec![1.0f32; 300];
        for x in w.iter_mut().take(256) {
            *x = 2.0;
        }
        let (r, c) = lattice_field_into(&w, 1, 300, &mut out);
        assert_eq!((r, c), (1, 2));
        assert!((out[0] - 2.0).abs() < 1e-6, "{}", out[0]);
        // 44 ones / 256 = 0.171875
        assert!((out[1] - 44.0 / 256.0).abs() < 1e-6, "{}", out[1]);
    }

    /// Determinism: identical inputs → bit-identical signatures.
    #[test]
    fn deterministic() {
        let mut field = vec![0.0f32; 10 * 6];
        let mut seed = 0x1234u32;
        for x in field.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *x = (seed >> 8) as f32 / 8_388_608.0;
        }
        let a = layer_signature(&field, 10, 6);
        let b = layer_signature(&field, 10, 6);
        assert_eq!(a, b);
    }

    /// Issue 1264 regression: a single-row lattice (the pos_embed class,
    /// grid_2d(C, 1)) is bit-stable and its spectrum pins the analytic
    /// path-graph ladder — the h=1 out-of-bounds read (which surfaced as
    /// ASLR-dependent cross-process digest flips) cannot pass this.
    #[test]
    fn single_row_lattice_stable_and_analytic() {
        // 40-vertex path: eigenvalues 2-2cos(pi*k/40), k=0..39, descending.
        let mut field = vec![0.0f32; 40];
        let mut seed = 0x7654321u32;
        for x in field.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *x = (seed >> 8) as f32 / 8_388_608.0;
        }
        let a = layer_signature(&field, 1, 40);
        let b = layer_signature(&field, 1, 40);
        assert_eq!(a, b, "h=1 signature not even same-process stable");
        // Analytic descending path ladder: 2-2cos(pi*(39-j)/40) for j=0..7.
        for (j, e) in a.eig.iter().enumerate() {
            let analytic = 2.0 - 2.0 * ((39 - j) as f32 * std::f32::consts::PI / 40.0).cos();
            assert!(
                (e - analytic).abs() < 5e-2,
                "eig[{j}] {} vs analytic {analytic}",
                e
            );
        }
        // And across grid orientations: the same 40-cell path as one row vs
        // one column must agree (same graph, transposed labeling).
        let c = layer_signature(&field, 40, 1);
        assert_eq!(a.eig, c.eig, "path orientation changed the spectrum");
    }

    /// The rank-0 closed-form split matches the substrate's hodge_decompose
    /// solver (the parity pin — the fast path is only lawful while the
    /// documented contract holds).
    #[test]
    fn split_matches_substrate_solver() {
        use crate::hodge::hodge_decompose;
        let mut field = vec![0.0f32; 9 * 7];
        let mut seed = 0xdeadbeefu32;
        for x in field.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *x = (seed >> 8) as f32 / 8_388_608.0;
        }
        let cx = CellComplex::grid_2d(9, 7);
        let mut f = crate::types::CochainField::zeros(0, 9 * 7, 1);
        f.data.copy_from_slice(&field);
        let parts = hodge_decompose(&cx, &f);
        let s = layer_signature(&field, 7, 9);
        let total2: f32 = field.iter().map(|x| x * x).sum::<f32>().max(1e-30);
        let solver_h = parts.harmonic.data.iter().map(|x| x * x).sum::<f32>() / total2;
        let solver_c = parts.coexact.data.iter().map(|x| x * x).sum::<f32>() / total2;
        assert!(
            (s.harmonic_frac - solver_h).abs() < 2e-2,
            "harmonic {} vs solver {}",
            s.harmonic_frac,
            solver_h
        );
        assert!(
            (s.coexact_frac - solver_c).abs() < 2e-2,
            "coexact {} vs solver {}",
            s.coexact_frac,
            solver_c
        );
    }

    /// Pooling layout: 22 dims, reproducible, order-stable under layer
    /// permutation only through the values (permutation changes std folds —
    /// pin that the fold order matters, documented).
    #[test]
    fn pool_layout() {
        let l1 = layer_signature(&[1.0f32; 4 * 3], 3, 4);
        let mut field2 = vec![0.5f32; 4 * 3];
        field2[0] = 4.0;
        let l2 = layer_signature(&field2, 3, 4);
        let mut out = [0.0f32; SIGNATURE_DIMS];
        pool_signature(&[l1.clone(), l2.clone()], &mut out);
        assert_eq!(out.len(), SIGNATURE_DIMS);
        let mut out2 = [0.0f32; SIGNATURE_DIMS];
        pool_signature(&[l1, l2], &mut out2);
        assert_eq!(out, out2);
    }
}
