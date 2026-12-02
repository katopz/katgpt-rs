//! Linear CKA (Kornblith et al. 2019) between centred relation Grams —
//! the FEATURE-SPACE cross-covariance form (Issue 1258 poc substrate;
//! from riir-train Research 509, arXiv:2611.38504 "Manifold Pretraining
//! Engineering"; consumers: riir-train Issue 729's prior-loss eval,
//! riir-infer Issue 1270's target-geometry census).
//!
//! [`linear_cka_into`] answers *"do these two item sets carry the same
//! RELATIONS?"*: `CKA(H, F) = ⟨K_H, K_F⟩_F / (‖K_H‖_F · ‖K_F‖_F)` over the
//! column-centred Grams `K = Hc Hcᵀ`, `L = Fc Fcᵀ` — invariant to
//! translation, rotation, and isotropic scaling; 1.0 for identical (or
//! permutationally identical) kernels; ∈ [0, 1].
//!
//! # The cross-covariance form (why this module exists)
//!
//! The centred Gram factors through the centred features:
//! `H₁(HHᵀ)H₁ = (H₁H)(H₁H)ᵀ`, so every CKA term is a Frobenius product of
//! `d × d(f)` covariance matrices — **the `n × n` Gram never materializes**:
//!
//! - `⟨K_H, K_F⟩_F = ‖Hcᵀ Fc‖²_F` — accumulated as `Σ dot(Hcol_i, Fcol_j)²`
//!   on the fly, no `d × df` buffer.
//! - `‖K_H‖_F = ‖Hcᵀ Hc‖_F`, `‖K_F‖_F = ‖Fcᵀ Fc‖_F` — the off-diagonal dot
//!   squares are folded twice (an exact doubling in IEEE-754), pinning the
//!   fold order to ascending `(i, j)` pairs.
//!
//! Cost `O(n·d² + n·d·df + n·df²)` beats the naive `O(n²·d)` Gram
//! construction whenever `d ≪ n` (the G2 cell pins the win-or-tie bar at
//! `n=1024, d=512`). All arithmetic is f64 with sequential ascending
//! folds (the Issue-940 determinism law — the fold orders are pinned at
//! each accumulation site, never assumed).
//!
//! # Shape-degeneracy law (the paper's Appendix B — the falsifier)
//!
//! When the centred states span the full relation space (`rank(Hc) ≥
//! n−1`, the generic case whenever `d ≥ n−1`), ANY centred target Gram of
//! rank ≤ n−1 is realizable — a high CKA there certifies nothing about
//! relation MATCHING (a learned read-out fits any target when n ≤ rank).
//! The verdict therefore carries a measured flag: a tolerance-based
//! rank-revealing Cholesky count over `C_H = HcᵀHc` (deterministic,
//! no pivoting; tolerance `1e-10 ×` the largest diagonal energy), and
//! `shape_degenerate = rank_h ≥ n−1`. A high `value` with
//! `shape_degenerate == true` is NOT evidence — consumers must gate on
//! the flag. [`crate::data_probe::cca`] (SVCCA) stays the CCA-side
//! denoising instrument and the documented degenerate-control arm.
//!
//! # Relationship to shipped cousins (the 1258 substrate reconciliation)
//!
//! - [`crate::mag::transfer`]'s private `cka_linear`: an UNCENTRED f32
//!   feature-Gram transfer metric — a different instrument (no centering,
//!   no relation-Gram claim); untouched.
//! - `riir-train drift_thermometer::linear_cka`: the deployed GRAM-form
//!   centred CKA (`n × n`, f32 in / f64 folds, degenerate → 0). This
//!   module is the feature-space form of the SAME statistic; the G1
//!   parity fixture replicates the Gram algorithm test-locally and pins
//!   `|feature − gram| < 1e-9` on Gram-feasible inputs. Verdict round 1's
//!   option (a) — hoisting that fn here and re-pointing the consumer —
//!   rides the first riir-train lane that touches the file; until then
//!   the two forms stay documented siblings, never forks.
//!
//! # Degenerate conventions
//!
//! Zero centred energy on either side (all-constant rows) carries no
//! alignment evidence — the honest read is `value = 0.0`, never NaN
//! (the `drift_thermometer` L324 convention). Non-finite inputs read
//! `0.0` through the same guard (the `cca.rs` Batch-54 guard form:
//! `!t.is_finite() || t <= 0.0` — a bare `t <= 0.0` is FALSE for NaN and
//! would let poison through). Measurement-grade posture: never a serving
//! forward, no sync-crossing claim.

/// The verdict of [`linear_cka_into`] — the value plus the measured
/// shape-degeneracy read (never a bare f64: the flag is the falsifier).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearCka {
    /// The linear CKA value — ∈ [0, 1] mathematically (unclamped; a
    /// `1 + ~1e-15` fp overshoot may read and is not an error).
    pub value: f64,
    /// `rank(Hc) ≥ n−1` — the states span the full relation space, so a
    /// high `value` certifies nothing about relation matching (the
    /// paper's Appendix-B law). Always gate a high read on this flag.
    pub shape_degenerate: bool,
    /// The measured centred rank of H. Measured by the Cholesky walk when
    /// the shape-degeneracy question is live (`d ≥ n−1` — the only regime
    /// where the flag can fire); when `d < n−1` the walk is skipped (the
    /// rank cannot reach n−1, so measuring it adds cost, not decision
    /// content) and `rank_h` carries the dimension bound `d` instead.
    pub rank_h: usize,
}

/// Caller-owned scratch for [`linear_cka_into`]. Allocate once per
/// `(n, d, df)` working shape and reuse across calls — the steady state
/// allocates nothing (G4; pinned by `tests/i1258_linear_cka_g4_g2.rs`).
pub struct LinearCkaScratch {
    /// Centred H, feature-major: feature `i` at `[i·n .. i·n+n]`.
    hc: Vec<f64>,
    /// Centred F, feature-major: feature `j` at `[j·n .. j·n+n]`.
    fc: Vec<f64>,
    /// `C_H = HcᵀHc`, `d × d` row-major (the rank arm's work matrix —
    /// consumed in place by the Cholesky count).
    ch: Vec<f64>,
}

impl LinearCkaScratch {
    /// Allocate scratch for `(n, d, df)` working shapes.
    pub fn with_capacity(n: usize, d: usize, df: usize) -> Self {
        Self {
            hc: vec![0.0; n * d],
            fc: vec![0.0; n * df],
            ch: vec![0.0; d * d],
        }
    }
}

/// Linear CKA between `H` (`n × d`, f32 row-major — the model-state side)
/// and `F` (`n × df`, f64 row-major — the designed-target side) over their
/// centred relation Grams.
///
/// Zero-allocation after [`LinearCkaScratch::with_capacity`] (G4). The
/// same item correspondence is required (`n` rows on both sides — row `i`
/// of H and row `i` of F are the same item; a shuffled pairing is the
/// floor arm the G1 fixtures pin, never an input this fn corrects).
pub fn linear_cka_into(
    h: &[f32],
    f_tgt: &[f64],
    n: usize,
    d: usize,
    df: usize,
    scratch: &mut LinearCkaScratch,
) -> LinearCka {
    assert!(n >= 1, "linear_cka needs at least one item, got n={n}");
    assert_eq!(
        h.len(),
        n * d,
        "H size mismatch: got {}, want n·d={}",
        h.len(),
        n * d
    );
    assert_eq!(
        f_tgt.len(),
        n * df,
        "F size mismatch: got {}, want n·df={}",
        f_tgt.len(),
        n * df
    );
    assert!(scratch.hc.len() >= n * d, "scratch hc too small");
    assert!(scratch.fc.len() >= n * df, "scratch fc too small");
    assert!(scratch.ch.len() >= d * d, "scratch ch too small");

    // Column means (k ascending), then the centred feature-major copies.
    // f32 widens exactly into f64 — the widening is lossless.
    let hc = &mut scratch.hc[..n * d];
    for i in 0..d {
        let mut mean = 0.0f64;
        for k in 0..n {
            mean += h[k * d + i] as f64;
        }
        mean /= n as f64;
        for k in 0..n {
            hc[i * n + k] = h[k * d + i] as f64 - mean;
        }
    }
    let fc = &mut scratch.fc[..n * df];
    for j in 0..df {
        let mut mean = 0.0f64;
        for k in 0..n {
            mean += f_tgt[k * df + j];
        }
        mean /= n as f64;
        for k in 0..n {
            fc[j * n + k] = f_tgt[k * df + j] - mean;
        }
    }

    // C_H = HcᵀHc (d × d row-major, symmetric fill) — fold order: i
    // ascending, j from i, k ascending (the Issue-940 pin).
    let ch = &mut scratch.ch[..d * d];
    for i in 0..d {
        for j in i..d {
            let mut s = 0.0f64;
            for k in 0..n {
                s += hc[i * n + k] * hc[j * n + k];
            }
            ch[i * d + j] = s;
            ch[j * d + i] = s;
        }
    }

    // ⟨K_H, K_F⟩_F = ‖Hcᵀ Fc‖²_F — accumulated on the fly (i, j, k all
    // ascending; each dot folded once).
    let mut cross2 = 0.0f64;
    for i in 0..d {
        for j in 0..df {
            let mut s = 0.0f64;
            for k in 0..n {
                s += hc[i * n + k] * fc[j * n + k];
            }
            cross2 += s * s;
        }
    }

    // ‖C_F‖²_F — off-diagonal dot squares folded twice (exact IEEE-754
    // doubling), pairs ascending in (j, jj).
    let mut nb = 0.0f64;
    for j in 0..df {
        for jj in j..df {
            let mut s = 0.0f64;
            for k in 0..n {
                s += fc[j * n + k] * fc[jj * n + k];
            }
            nb += s * s;
            if jj != j {
                nb += s * s;
            }
        }
    }

    // ‖C_H‖²_F — full read of the stored symmetric matrix, row-major
    // ascending.
    let mut na = 0.0f64;
    for &v in ch.iter() {
        na += v * v;
    }

    // Degenerate guards (the guard form: NaN fails `is_finite` first —
    // `NaN <= 0.0` alone is false and would let poison through).
    if !na.is_finite() || !nb.is_finite() || !cross2.is_finite() || na <= 0.0 || nb <= 0.0 {
        // Zero centred energy on either side: no alignment evidence —
        // the honest read is 0 (never a division blowup). rank 0; the
        // flag reduces to n ≤ 1 (one item carries no relations).
        return LinearCka {
            value: 0.0,
            shape_degenerate: n <= 1,
            rank_h: 0,
        };
    }

    let value = cross2 / (na.sqrt() * nb.sqrt());
    // The shape-degeneracy question is only live when d ≥ n−1 (rank ≤ d,
    // so `rank_h ≥ n−1` cannot fire below that) — the Cholesky walk runs
    // only in that regime; below it the flag is structurally false and
    // rank_h carries the dimension bound.
    let (rank_h, shape_degenerate) = if d + 1 >= n {
        let r = cholesky_rank_count(ch, d);
        (r, r >= n - 1)
    } else {
        (d, false)
    };
    LinearCka {
        value,
        shape_degenerate,
        rank_h,
    }
}

/// Tolerance-based rank-revealing Cholesky count over a symmetric PSD
/// `d × d` matrix (consumed in place — the scratch's work matrix).
///
/// Deterministic, no pivoting: a pivot above `tol = 1e-10 × max(diag)`
/// counts one rank direction; a deficient column is zeroed and the walk
/// continues (counting how many directions carry energy, never aborting).
/// This is a tolerance ESTIMATE of the rank, not an exact one — the flag
/// thresholds on it, and the G1 fixtures pin the estimate against
/// constructed full-rank / rank-3 truths.
fn cholesky_rank_count(ch: &mut [f64], d: usize) -> usize {
    let mut max_diag = 0.0f64;
    for i in 0..d {
        let v = ch[i * d + i];
        if v > max_diag {
            max_diag = v;
        }
    }
    // the NaN guard rides the is_finite arm — a bare `max_diag <= 0.0`
    // is false for NaN and would let poison through
    if max_diag <= 0.0 || !max_diag.is_finite() {
        return 0;
    }
    let tol = 1e-10 * max_diag;
    let mut rank = 0usize;
    for k in 0..d {
        let base = k * d;
        let mut pivot = ch[base + k];
        for s in 0..k {
            let l = ch[base + s];
            pivot -= l * l;
        }
        if pivot > tol {
            rank += 1;
            let l = pivot.sqrt();
            ch[base + k] = l;
            for r in (k + 1)..d {
                let rb = r * d;
                let mut m = ch[rb + k];
                for s in 0..k {
                    m -= ch[rb + s] * ch[base + s];
                }
                ch[rb + k] = m / l;
            }
        } else {
            // rank-deficient direction: zero the column, keep counting
            ch[base + k] = 0.0;
            for r in (k + 1)..d {
                ch[r * d + k] = 0.0;
            }
        }
    }
    rank
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry_targets::helix3_into;

    /// Deterministic LCG (the transfer.rs fixture discipline) — f32 values
    /// that are f32-exact so both CKA forms read identical numbers.
    fn lcg_f32(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (((*state >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    fn make_random_f32(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n * d).map(|_| lcg_f32(&mut s)).collect()
    }

    fn make_random_f64(n: usize, d: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n * d).map(|_| lcg_f32(&mut s) as f64).collect()
    }

    fn helix_rows_f64(n: usize) -> Vec<f64> {
        let dims = helix3_dims();
        let mut rows = vec![0.0f64; n * dims];
        let mut row = vec![0.0f64; dims];
        for i in 0..n {
            helix3_into(i as f64, &mut row);
            rows[i * dims..(i + 1) * dims].copy_from_slice(&row);
        }
        rows
    }

    fn helix3_dims() -> usize {
        2 * crate::geometry_targets::HELIX3_PERIODS.len() + 1
    }

    /// G1: CKA(H, H) = 1 within 1e-12.
    #[test]
    fn cka_identical_is_one() {
        let n = 24;
        let d = 6;
        let h = make_random_f32(n, d, 0x1258);
        let f = make_random_f64(n, d, 0x1258);
        let mut s = LinearCkaScratch::with_capacity(n, d, d);
        let v = linear_cka_into(&h, &f, n, d, d, &mut s);
        assert!(
            (v.value - 1.0).abs() <= 1e-12,
            "CKA(H,H) read {}, want 1 ± 1e-12",
            v.value
        );
        assert!(
            !v.shape_degenerate,
            "24 items at d=6: rank ≤ 6 < 23 — not degenerate"
        );
        // the bound-path pin: d < n−1 ⇒ the walk is skipped and rank_h
        // carries the dimension bound d (documented contract)
        assert_eq!(v.rank_h, d, "bound-path rank_h carries d");
    }

    /// G1: rotation invariance — a fixed orthogonal map (permutation ×
    /// sign flip × one Givens rotation) of the target reads ≥ 1 − 1e-9.
    #[test]
    fn rotation_invariance() {
        let n = 32;
        let d = 8;
        let h = make_random_f32(n, d, 0xA1);
        let f0 = make_random_f64(n, d, 0xA1);
        // orthogonal transform: reverse + negate the coordinate order,
        // then a Givens rotation (angle π/5) on the first two resulting
        // coordinates — Q·Qᵀ = I by construction.
        let ang = std::f64::consts::PI / 5.0;
        let (cg, sg) = (ang.cos(), ang.sin());
        let mut f = vec![0.0f64; n * d];
        for i in 0..n {
            let mut v = [0.0f64; 8];
            for j in 0..d {
                v[j] = -f0[i * d + (d - 1 - j)];
            }
            let (w0, w1) = (cg * v[0] - sg * v[1], sg * v[0] + cg * v[1]);
            v[0] = w0;
            v[1] = w1;
            f[i * d..(i + 1) * d].copy_from_slice(&v);
        }
        let mut s = LinearCkaScratch::with_capacity(n, d, d);
        let base = linear_cka_into(&h, &f0, n, d, d, &mut s);
        let rot = linear_cka_into(&h, &f, n, d, d, &mut s);
        assert!((base.value - 1.0).abs() <= 1e-9);
        assert!(
            rot.value >= 1.0 - 1e-9,
            "rotated CKA read {}, want ≥ 1 − 1e-9",
            rot.value
        );
    }

    /// G1: isotropic scale invariance — `3.7 · F` reads ≥ 1 − 1e-9.
    #[test]
    fn isotropic_scale_invariance() {
        let n = 32;
        let d = 8;
        let h = make_random_f32(n, d, 0xB2);
        let f0 = make_random_f64(n, d, 0xB2);
        let f: Vec<f64> = f0.iter().map(|&v| 3.7 * v).collect();
        let mut s = LinearCkaScratch::with_capacity(n, d, d);
        let v = linear_cka_into(&h, &f, n, d, d, &mut s);
        assert!(
            v.value >= 1.0 - 1e-9,
            "scaled CKA read {}, want ≥ 1 − 1e-9",
            v.value
        );
    }

    /// G1: translation invariance — a constant per-feature offset (dyadic,
    /// so `n·t` is exact) reads ≥ 1 − 1e-9.
    #[test]
    fn translation_invariance() {
        let n = 32;
        let d = 8;
        let h = make_random_f32(n, d, 0xC3);
        let f0 = make_random_f64(n, d, 0xC3);
        let mut f = vec![0.0f64; n * d];
        for i in 0..n {
            for j in 0..d {
                f[i * d + j] = f0[i * d + j] + 0.25 * (j as f64);
            }
        }
        let mut s = LinearCkaScratch::with_capacity(n, d, d);
        let v = linear_cka_into(&h, &f, n, d, d, &mut s);
        assert!(
            v.value >= 1.0 - 1e-9,
            "translated CKA read {}, want ≥ 1 − 1e-9",
            v.value
        );
    }

    /// G1: permutationally-identical kernels read 1.0 ± 1e-9 (the
    /// drift_thermometer L290 convention) — the SAME row permutation on
    /// both sides leaves the statistic in place.
    #[test]
    fn permutation_identical_kernels_read_one() {
        let n = 24;
        let d = 6;
        let h = make_random_f32(n, d, 0xD4);
        let f = make_random_f64(n, d, 0xD4);
        // a fixed cyclic shift applied to BOTH sides
        let shift = 7usize;
        let perm = |rows: &Vec<f64>, width: usize| -> Vec<f64> {
            let mut out = vec![0.0f64; rows.len()];
            for i in 0..n {
                let src = (i + shift) % n;
                out[i * width..(i + 1) * width]
                    .copy_from_slice(&rows[src * width..(src + 1) * width]);
            }
            out
        };
        let hp: Vec<f32> = perm(&h.iter().map(|&v| v as f64).collect::<Vec<_>>(), d)
            .iter()
            .map(|&v| v as f32)
            .collect();
        let fp = perm(&f, d);
        let mut s = LinearCkaScratch::with_capacity(n, d, d);
        let v = linear_cka_into(&hp, &fp, n, d, d, &mut s);
        assert!(
            (v.value - 1.0).abs() <= 1e-9,
            "permuted CKA read {}, want 1 ± 1e-9",
            v.value
        );
    }

    /// G1: shuffled item→point pairing reads strictly below 1 — the floor
    /// arm, the canary that proves the metric discriminates.
    #[test]
    fn shuffled_pairing_is_the_floor() {
        let n = 24;
        let d = 6;
        let h = make_random_f32(n, d, 0xE5);
        let f = make_random_f64(n, d, 0xE5);
        // shuffle F rows relative to H by a fixed derangement
        let mut fs = vec![0.0f64; f.len()];
        for i in 0..n {
            let src = (i + 11) % n; // 11 coprime with 24 → a derangement
            fs[i * d..(i + 1) * d].copy_from_slice(&f[src * d..(src + 1) * d]);
        }
        let mut s = LinearCkaScratch::with_capacity(n, d, d);
        let v = linear_cka_into(&h, &fs, n, d, d, &mut s);
        assert!(
            v.value < 0.99,
            "shuffled CKA read {}, want strictly < 1",
            v.value
        );
    }

    /// G1: states planted exactly ON the helix read 1.0 ± 1e-9 against the
    /// designed target (the fixture shape shared with riir-infer 1270).
    /// The f32 widening perturbs the states by ~1e-7 relative; the CKA
    /// deficit is second-order (~1e-13) — the 1e-9 bar covers the dtype
    /// bridge.
    #[test]
    fn planted_on_helix_reads_one() {
        let n = 10;
        let dims = helix3_dims();
        let f = helix_rows_f64(n);
        let h: Vec<f32> = f.iter().map(|&v| v as f32).collect();
        let mut s = LinearCkaScratch::with_capacity(n, dims, dims);
        let v = linear_cka_into(&h, &f, n, dims, dims, &mut s);
        assert!(
            (v.value - 1.0).abs() <= 1e-9,
            "planted-helix CKA read {}, want 1 ± 1e-9",
            v.value
        );
    }

    /// G1 (degenerate convention): all-constant rows — zero centred
    /// energy — read exactly 0.0, never NaN.
    #[test]
    fn zero_centred_energy_reads_zero_not_nan() {
        let n = 8;
        let d = 4;
        let mut h = vec![1.5f32; n * d]; // every row identical
        let mut f = vec![2.25f64; n * d];
        let mut s = LinearCkaScratch::with_capacity(n, d, d);
        let v = linear_cka_into(&h, &f, n, d, d, &mut s);
        assert_eq!(v.value, 0.0, "want the exact 0.0 guard read");
        assert!(!v.value.is_nan());
        assert_eq!(v.rank_h, 0);
        assert!(v.shape_degenerate == (n <= 1), "rank 0 at n=8: flag false");

        // NaN input poisons through the same guard: reads 0.0, no panic
        h[0] = f32::NAN;
        f[0] = f64::NAN;
        let v2 = linear_cka_into(&h, &f, n, d, d, &mut s);
        assert_eq!(v2.value, 0.0);
        assert!(!v2.value.is_nan());
    }

    /// The falsifier (1258): the n ≤ rank case is FLAGGED, never a silent
    /// ~1.0. Three arms:
    /// (A) full-relation states (n=10, d=16 random → rank 9 = n−1)
    ///     self-compared read ~1.0 WITH the flag — exactly the paper's
    ///     defect class, now loud;
    /// (B) the same states projected to 3 dims → rank 3 < 9, flag clear;
    /// (C) random-vs-different-random at n=10, d=16 → flag fires whatever
    ///     the value reads (the flag reads the measured rank, not the
    ///     value).
    #[test]
    fn shape_degeneracy_flag_is_measured() {
        let n = 10;
        // (A) — flag fires on the ~1.0 self-read
        let h = make_random_f32(n, 16, 0xF6);
        let f = make_random_f64(n, 16, 0xF6);
        let mut s = LinearCkaScratch::with_capacity(n, 16, 16);
        let a = linear_cka_into(&h, &f, n, 16, 16, &mut s);
        assert!(
            (a.value - 1.0).abs() <= 1e-9,
            "self-read {}, want ~1",
            a.value
        );
        assert!(
            a.shape_degenerate,
            "rank {} at n=10, d=16: flag MUST fire",
            a.rank_h
        );
        assert_eq!(a.rank_h, n - 1, "full-relation rank estimate");

        // (B) — a measured restricted rank clears the flag: n=8, d=8 puts
        // the flag question live (d ≥ n−1 = 7) and 3-dim content
        // zero-padded to 8 dims keeps the walk on the measured path.
        let (hn, hd) = (8usize, 8usize);
        let raw = make_random_f32(hn, 3, 0xF7);
        let mut h3 = vec![0.0f32; hn * hd];
        let mut f3 = vec![0.0f64; hn * hd];
        for i in 0..hn {
            h3[i * hd..i * hd + 3].copy_from_slice(&raw[i * 3..i * 3 + 3]);
            for j in 0..3 {
                f3[i * hd + j] = raw[i * 3 + j] as f64;
            }
        }
        let mut s3 = LinearCkaScratch::with_capacity(hn, hd, hd);
        let b = linear_cka_into(&h3, &f3, hn, hd, hd, &mut s3);
        assert_eq!(b.rank_h, 3, "measured restricted rank");
        assert!(!b.shape_degenerate, "rank 3 < n−1 = 7: flag clear");
        assert!((b.value - 1.0).abs() <= 1e-9);

        // (C) — the flag fires on a LOW read too
        let g = make_random_f64(n, 16, 0x07);
        let mut s2 = LinearCkaScratch::with_capacity(n, 16, 16);
        let c = linear_cka_into(&h, &g, n, 16, 16, &mut s2);
        assert!(c.shape_degenerate, "flag reads the rank, not the value");
        assert!(
            c.value < 0.99,
            "independent randoms read low, got {}",
            c.value
        );
    }

    /// The integer-sampled helix carries a structural rank note: TWO
    /// directions fall below the Cholesky tolerance on the 10×9 integer
    /// helix3 matrix — (1) the T=2 sine column (identically zero in exact
    /// arithmetic: sin(π·x) ≡ 0 at integer x; reads as fp noise ~1e-17),
    /// and (2) the near-collinear sin(T=100)/place residual (a ~5e-11
    /// eigenvalue under the 1e-10·max_diag tolerance) — so the measured
    /// centred rank is 7, not 9 = n−1, and the shape-degeneracy flag
    /// stays clear. Pinned as documentation-as-test: the flag reads the
    /// measured rank, never a dim-count heuristic.
    #[test]
    fn integer_helix_rank_note() {
        let n = 10;
        let dims = helix3_dims();
        let f = helix_rows_f64(n);
        let h: Vec<f32> = f.iter().map(|&v| v as f32).collect();
        let mut s = LinearCkaScratch::with_capacity(n, dims, dims);
        let v = linear_cka_into(&h, &f, n, dims, dims, &mut s);
        assert_eq!(
            v.rank_h, 7,
            "integer helix3: two directions under tolerance"
        );
        assert!(!v.shape_degenerate);
    }

    /// G1 parity arm: the feature-space form vs the Gram-form algorithm
    /// (replicated test-locally from riir-train drift_thermometer.rs:50's
    /// semantics — f64 throughout here so both forms read identical
    /// inputs; the f32 widening is exact on the fixture data).
    /// Bar: |difference| < 1e-9 on Gram-feasible inputs, both healthy and
    /// degenerate conventions.
    #[test]
    fn parity_with_gram_form_reference() {
        let n = 24;
        let d = 6;
        let df = 6;
        let h = make_random_f32(n, d, 0x18);
        let f = make_random_f64(n, df, 0x19);
        let hw: Vec<f64> = h.iter().map(|&v| v as f64).collect();

        let mut s = LinearCkaScratch::with_capacity(n, d, df);
        let feature = linear_cka_into(&h, &f, n, d, df, &mut s);
        let gram = reference_gram_cka(&hw, &f, n, d, df);
        assert!(
            (feature.value - gram).abs() < 1e-9,
            "parity: feature {} vs gram {}",
            feature.value,
            gram
        );

        // degenerate convention parity: constant rows → both read exactly 0
        let hc = vec![1.0f32; n * d];
        let fc = vec![2.0f64; n * df];
        let hcw: Vec<f64> = hc.iter().map(|&v| v as f64).collect();
        let feature_d = linear_cka_into(&hc, &fc, n, d, df, &mut s);
        let gram_d = reference_gram_cka(&hcw, &fc, n, d, df);
        assert_eq!(feature_d.value, 0.0);
        assert_eq!(gram_d, 0.0);
    }

    /// The Gram-form algorithm of record (riir-train
    /// `drift_thermometer::linear_cka` semantics, f64 variant): build the
    /// n×n Grams from raw features, symmetric-center, fold ascending, and
    /// read 0.0 on zero centred energy. Test-local — the deployed fn is
    /// NOT imported (katgpt-rs is upstream of riir-train; a dep edge would
    /// cycle). The hoist re-point rides the first riir-train lane that
    /// touches that file (1258 verdict round 1, option (a)).
    fn reference_gram_cka(x: &[f64], y: &[f64], n: usize, d: usize, df: usize) -> f64 {
        let mut kx = vec![0.0f64; n * n];
        let mut ky = vec![0.0f64; n * n];
        for i in 0..n {
            for j in i..n {
                let mut sx = 0.0f64;
                for t in 0..d {
                    sx += x[i * d + t] * x[j * d + t];
                }
                kx[i * n + j] = sx;
                kx[j * n + i] = sx;
                let mut sy = 0.0f64;
                for t in 0..df {
                    sy += y[i * df + t] * y[j * df + t];
                }
                ky[i * n + j] = sy;
                ky[j * n + i] = sy;
            }
        }
        let center = |k: &[f64]| -> Vec<f64> {
            let mut c = vec![0.0f64; n * n];
            let mut row_sums = vec![0.0f64; n];
            let mut total = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    let v = k[i * n + j];
                    row_sums[i] += v;
                    total += v;
                }
            }
            let m = total / (n * n) as f64;
            for i in 0..n {
                for j in 0..n {
                    c[i * n + j] =
                        k[i * n + j] - row_sums[i] / n as f64 - row_sums[j] / n as f64 + m;
                }
            }
            c
        };
        let ca = center(&kx);
        let cb = center(&ky);
        let mut cross = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                cross += ca[i * n + j] * cb[i * n + j];
                na += ca[i * n + j] * ca[i * n + j];
                nb += cb[i * n + j] * cb[i * n + j];
            }
        }
        if na <= 0.0 || nb <= 0.0 {
            return 0.0;
        }
        cross / na.sqrt() / nb.sqrt()
    }

    /// H/F size and scratch-capacity refusals are loud.
    #[test]
    #[should_panic(expected = "H size mismatch")]
    fn refuses_h_size_mismatch() {
        let mut s = LinearCkaScratch::with_capacity(4, 2, 2);
        let h = vec![0.0f32; 7];
        let f = vec![0.0f64; 8];
        let _ = linear_cka_into(&h, &f, 4, 2, 2, &mut s);
    }

    #[test]
    #[should_panic(expected = "needs at least one item")]
    fn refuses_empty_item_set() {
        let mut s = LinearCkaScratch::with_capacity(1, 2, 2);
        let h = vec![0.0f32; 0];
        let f = vec![0.0f64; 0];
        let _ = linear_cka_into(&h, &f, 0, 2, 2, &mut s);
    }
}
