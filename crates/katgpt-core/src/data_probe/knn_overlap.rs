//! Instance-level map-free kNN-overlap alignment probe (Issue 1274;
//! Research 713 — arXiv:2610.39302, the PRH "good views" readout).
//!
//! [`knn_overlap_into`] answers *"which items keep which neighbors when a
//! representation space changes?"* — the DECISION-level readout beside the
//! structure-level instruments already shipped here:
//!
//! - [`crate::data_probe::linear_cka_into`] — structure-level (are the two
//!   relation Grams the same, up to rotation/scaling? one scalar + a
//!   degeneracy flag).
//! - `katgpt-canon`'s adapters / Bench 562's `procrustes_residual` (a BENCH
//!   metric name, never an API) — fit-after-rotation global residual.
//! - `alignment_census::d_Proc` (riir-infer) — checkpoint spectrum-level.
//!
//! None of those names *which items* moved. This probe computes, per item
//! `i`, the mutual overlap `|kNN_A(i) ∩ kNN_B(i)| / k` of its cosine
//! top-k neighbor sets under two spaces `A` (`n × d_a`) and `B` (`n ×
//! d_b`, same `n` items in the same row order, arbitrary dims), then
//! summarizes: mean overlap, the chance baseline `k/(n−1)`, and a z-score of
//! the mean against the hypergeometric random-neighbor null.
//!
//! # Null model (the z-score)
//!
//! Under the null that `B`'s neighbor sets are random k-subsets
//! (independent of `A`'s), each item's overlap count is
//! `Hypergeometric(N = n − 1, K = k, draws = k)`:
//!
//! - mean count `k²/(n−1)`, i.e. per-neighbor chance `k/(n−1)` (the reported
//!   `chance`);
//! - count variance `k·(k/(n−1))·(1 − k/(n−1))·(n − 1 − k)/(n − 2)`.
//!
//! When every eligible neighbor is selected the variance and z-score are zero.
//! `z_vs_chance = (mean_overlap − chance) / sqrt(var_frac / n)` with
//! `var_frac` the null variance of the per-item FRACTION (count variance
//! over `k²`). Neighbor sets across items are not strictly independent —
//! the z is a reference scale on the null, approximate by construction
//! (the doc name carries the caveat); fixture thresholds are pinned
//! per-fixture, never portable.
//!
//! # Determinism contracts (the Issue-940 law)
//!
//! - f32 inputs, f64 folds: every dot, norm and fold accumulates in f64
//!   in ascending index order (pinned at each accumulation site).
//! - Top-k selection is a strict-greater-than bounded walk over
//!   ascending `j` — the FIRST-index tie rule (`select_top_into`'s
//!   semantics, [`crate::surgical_read_patch::select_top_into`]): a later
//!   equal-similarity candidate never displaces an earlier one, and a
//!   candidate joins only when strictly greater than the current k-th
//!   value. Identical matrices therefore read overlap 1.0 deterministically.
//! - Self is excluded (`j == i` skipped) — a row's cosine with itself is
//!   the trivial maximum.
//! - Zero-norm rows read cosine `0.0` against everything (the
//!   `linear_cka` degenerate-guard convention: a zero-energy side carries
//!   no similarity evidence, never NaN).
//! - No RNG anywhere: the null is analytic.
//!
//! # Cost
//!
//! `O(n²·(d_a + d_b))` similarity work (pairwise, like any kNN probe) +
//! `O(n²·k)` worst-case bounded selection (`k` is small; the walk is a
//! linear insert into a k-slot buffer). Measurement-grade: never a
//! serving forward, no sync-crossing claim — the per-item vector and
//! summary are local reads.

/// The summary verdict of [`knn_overlap_into`]. The per-item vector is
/// written through the optional `per_item` argument (the caller decides
/// whether it needs the instance-level read; the summary is always
/// produced).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KnnOverlapReport {
    /// Mean over items of `|kNN_A(i) ∩ kNN_B(i)| / k` — ∈ [0, 1].
    pub mean_overlap: f64,
    /// The hypergeometric per-neighbor chance baseline `k / (n − 1)`.
    pub chance: f64,
    /// `(mean_overlap − chance) / sqrt(var_frac / n)` against the
    /// hypergeometric random-neighbor null (independence-approximate —
    /// see the module docs). Positive = the spaces share neighbor
    /// structure above chance.
    pub z_vs_chance: f64,
}

/// Bounded top-k under the strict first-index tie rule: a candidate
/// joins only when the set is not full or it is STRICTLY greater than
/// the current k-th value, inserted at the leftmost smaller position
/// (equal values keep their earlier indices ahead).
struct TopK {
    val: Vec<f64>,
    idx: Vec<u32>,
    filled: usize,
}

impl TopK {
    fn new(k: usize) -> Self {
        Self {
            val: vec![0.0; k],
            idx: vec![0u32; k],
            filled: 0,
        }
    }

    fn offer(&mut self, k: usize, v: f64, j: u32) {
        if self.filled < k {
            self.insert(v, j);
        } else if v > self.val[k - 1] {
            // Evict the last slot, insert at the leftmost smaller
            // position (equal values keep earlier indices ahead).
            let mut pos = k - 1;
            while pos > 0 && self.val[pos - 1] < v {
                pos -= 1;
            }
            let mut s = k - 1;
            while s > pos {
                self.val[s] = self.val[s - 1];
                self.idx[s] = self.idx[s - 1];
                s -= 1;
            }
            self.val[pos] = v;
            self.idx[pos] = j;
        }
    }

    fn insert(&mut self, v: f64, idx: u32) {
        let mut pos = self.filled;
        while pos > 0 && self.val[pos - 1] < v {
            pos -= 1;
        }
        let mut s = self.filled;
        while s > pos {
            self.val[s] = self.val[s - 1];
            self.idx[s] = self.idx[s - 1];
            s -= 1;
        }
        self.val[pos] = v;
        self.idx[pos] = idx;
        self.filled += 1;
    }
}

/// Caller-owned scratch for [`knn_overlap_into`]. Allocate once per
/// `(n, k)` working shape and reuse across calls — the steady state
/// allocates nothing (G4; pinned by `tests/i1274_knn_overlap_gates.rs`).
pub struct KnnOverlapScratch {
    /// Row norms of A (f64, ascending fold), one per item.
    norms_a: Vec<f64>,
    /// Row norms of B, one per item.
    norms_b: Vec<f64>,
    /// The bounded top-k selection state, reused across items and calls.
    top: TopK,
    /// `n × k` neighbor sets of A: item `i`'s set at `[i·k .. i·k+k]`.
    knn_a: Vec<u32>,
    /// `n × k` neighbor sets of B, same layout.
    knn_b: Vec<u32>,
    /// Epoch-mark buffer for the intersection walk (one `O(n)` zero fill
    /// per CALL; per-item marking is an epoch stamp, never a clear).
    stamps: Vec<u32>,
}

impl KnnOverlapScratch {
    /// Allocate scratch for `(n, k)` working shapes.
    pub fn with_capacity(n: usize, k: usize) -> Self {
        Self {
            norms_a: vec![0.0; n],
            norms_b: vec![0.0; n],
            top: TopK::new(k),
            knn_a: vec![0u32; n * k],
            knn_b: vec![0u32; n * k],
            stamps: vec![0u32; n],
        }
    }
}

/// Validation failures of [`knn_overlap_into`]. Shape errors are
/// programmer errors — typed, never guarded-into-a-value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnnOverlapError {
    /// `d_a == 0` or `d_b == 0`.
    ZeroDim,
    /// An input length does not match `n × d`.
    ShapeMismatch { expected: usize, got: usize },
    /// `k == 0` (an empty neighbor set carries no overlap evidence) or
    /// `k >= n` (only n − 1 other rows are eligible).
    BadK { n: usize, k: usize },
    /// The reserved number of rows or neighbors is too small.
    ScratchTooSmall { n: usize, k: usize },
}

/// Mutual kNN-overlap between two spaces over the same `n` items.
///
/// * `a` — `n × d_a` f32 row-major (space A).
/// * `b` — `n × d_b` f32 row-major (space B). Row `i` of A and row `i` of
///   B are the SAME item; a shuffled pairing is the chance-floor arm the
///   G1 fixtures pin, never an input this fn corrects.
/// * `per_item` — optional `n`-long sink for the per-item overlap
///   fraction (`|A∩B| / k` ∈ [0, 1]); `None` skips the instance-level
///   read. Partially written before a late validation refusal is not a
///   concern: validation happens before any write.
///
/// Zero-allocation after [`KnnOverlapScratch::with_capacity`] (G4).
#[allow(clippy::too_many_arguments)] // the spec-pinned signature — each argument is one validated axis
pub fn knn_overlap_into(
    a: &[f32],
    d_a: usize,
    b: &[f32],
    d_b: usize,
    n: usize,
    k: usize,
    scratch: &mut KnnOverlapScratch,
    out: &mut KnnOverlapReport,
    mut per_item: Option<&mut [f64]>,
) -> Result<(), KnnOverlapError> {
    if d_a == 0 || d_b == 0 {
        return Err(KnnOverlapError::ZeroDim);
    }
    let expect_a = n.checked_mul(d_a).ok_or(KnnOverlapError::ShapeMismatch {
        expected: 0,
        got: a.len(),
    })?;
    if a.len() != expect_a {
        return Err(KnnOverlapError::ShapeMismatch {
            expected: expect_a,
            got: a.len(),
        });
    }
    let expect_b = n.checked_mul(d_b).ok_or(KnnOverlapError::ShapeMismatch {
        expected: 0,
        got: b.len(),
    })?;
    if b.len() != expect_b {
        return Err(KnnOverlapError::ShapeMismatch {
            expected: expect_b,
            got: b.len(),
        });
    }
    if k == 0 || k >= n {
        return Err(KnnOverlapError::BadK { n, k });
    }
    let per_item_len_ok = per_item.as_ref().is_none_or(|sink| sink.len() == n);
    if !per_item_len_ok {
        let got = per_item.as_ref().map(|s| s.len()).unwrap_or(n);
        return Err(KnnOverlapError::ShapeMismatch { expected: n, got });
    }

    if n > scratch.norms_a.len() || k > scratch.top.idx.len() {
        return Err(KnnOverlapError::ScratchTooSmall { n, k });
    }
    row_norms_into(a, d_a, &mut scratch.norms_a[..n]);
    row_norms_into(b, d_b, &mut scratch.norms_b[..n]);

    // Neighbor sets per side. The selection walk is the strict
    // first-index rule (see `TopK`): ascending j, join only when the set
    // is not full or the candidate is STRICTLY greater than the current
    // k-th value; equal values keep their earlier indices ahead.
    select_side(
        a,
        d_a,
        &scratch.norms_a[..n],
        k,
        &mut scratch.top,
        &mut scratch.knn_a,
    );
    select_side(
        b,
        d_b,
        &scratch.norms_b[..n],
        k,
        &mut scratch.top,
        &mut scratch.knn_b,
    );

    // Intersection by epoch stamping: one O(n) zero fill per call, then
    // per item the A-side members are stamped with the item's epoch and
    // the B-side members counted against it — no per-item clear.
    scratch.stamps[..n].fill(0u32);
    let mut count_sum = 0.0_f64;
    for i in 0..n {
        let epoch = (i as u32) + 1;
        let a_set = &scratch.knn_a[i * k..(i + 1) * k];
        let b_set = &scratch.knn_b[i * k..(i + 1) * k];
        for &j in a_set {
            scratch.stamps[j as usize] = epoch;
        }
        let mut count = 0usize;
        for &j in b_set {
            if scratch.stamps[j as usize] == epoch {
                count += 1;
            }
        }
        if let Some(sink) = per_item.as_deref_mut() {
            sink[i] = count as f64 / k as f64;
        }
        // Ascending-i fold of the counts (the pinned order).
        count_sum += count as f64;
    }

    let mean_overlap = count_sum / (n as f64 * k as f64);
    // Each query excludes itself. All n queries still contribute to the mean.
    let eligible = n - 1;
    let chance = k as f64 / eligible as f64;
    let var_count = if k == eligible {
        // Includes n=2, where the finite-population correction would be 0/0.
        0.0
    } else {
        k as f64 * chance * (1.0 - chance) * (eligible - k) as f64 / (eligible - 1) as f64
    };
    let var_frac = var_count / (k as f64 * k as f64);
    let se_mean = (var_frac / n as f64).sqrt();
    let z = if se_mean > 0.0 {
        (mean_overlap - chance) / se_mean
    } else {
        0.0
    };

    *out = KnnOverlapReport {
        mean_overlap,
        chance,
        z_vs_chance: z,
    };
    Ok(())
}

/// Per-row L2 norms in f64, ascending-index fold (pinned), sqrt once.
fn row_norms_into(rows: &[f32], d: usize, out: &mut [f64]) {
    let n = out.len();
    for i in 0..n {
        let row = &rows[i * d..(i + 1) * d];
        let mut acc = 0.0_f64;
        for &x in row {
            let x = x as f64;
            acc += x * x;
        }
        out[i] = acc.sqrt();
    }
}

/// One side's neighbor sets: for each item, the top-k cosine neighbors
/// (self excluded) under the strict first-index tie rule, written
/// row-major into `out_sets` (`n × k`). `top` is the reusable selection
/// state (reset per item by `filled`, never reallocated).
fn select_side(
    rows: &[f32],
    d: usize,
    norms: &[f64],
    k: usize,
    top: &mut TopK,
    out_sets: &mut [u32],
) {
    let n = norms.len();
    for i in 0..n {
        top.filled = 0;
        let row_i = &rows[i * d..(i + 1) * d];
        let norm_i = norms[i];
        for j in 0..n {
            if j == i {
                continue;
            }
            let row_j = &rows[j * d..(j + 1) * d];
            // Ascending-index f64 fold (pinned).
            let mut dot = 0.0_f64;
            for t in 0..d {
                dot += row_i[t] as f64 * row_j[t] as f64;
            }
            let denom = norm_i * norms[j];
            let sim = if denom > 0.0 { dot / denom } else { 0.0 };
            top.offer(k, sim, j as u32);
        }
        let dst = &mut out_sets[i * k..(i + 1) * k];
        dst.copy_from_slice(&top.idx[..k]);
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests {
    use super::*;

    /// Deterministic xorshift-f32 in [-1, 1) — the i1258 fixture shape.
    fn lcg_f32(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (((*state >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
    }

    /// Random rows, then unit-normalized (keeps corruption scales
    /// interpretable across fixtures).
    fn unit_rows(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut rows = vec![0.0_f32; n * d];
        for i in 0..n {
            let row = &mut rows[i * d..(i + 1) * d];
            let mut acc = 0.0_f64;
            for v in row.iter_mut() {
                *v = lcg_f32(&mut s);
                acc += *v as f64 * *v as f64;
            }
            let norm = acc.sqrt();
            for v in row.iter_mut() {
                *v /= norm as f32;
            }
        }
        rows
    }

    fn probe(
        a: &[f32],
        da: usize,
        b: &[f32],
        db: usize,
        n: usize,
        k: usize,
    ) -> (KnnOverlapReport, Vec<f64>) {
        let mut scratch = KnnOverlapScratch::with_capacity(n, k);
        let mut report = KnnOverlapReport {
            mean_overlap: 0.0,
            chance: 0.0,
            z_vs_chance: 0.0,
        };
        let mut per_item = vec![0.0_f64; n];
        knn_overlap_into(
            a,
            da,
            b,
            db,
            n,
            k,
            &mut scratch,
            &mut report,
            Some(&mut per_item),
        )
        .expect("fixture probe");
        (report, per_item)
    }

    #[test]
    fn self_exclusion_sets_the_null_population() {
        for n in [2, 5] {
            let a = unit_rows(n, 3, 17);
            let (report, _) = probe(&a, 3, &a, 3, n, n - 1);
            assert_eq!(report.chance, 1.0);
            assert_eq!(report.z_vs_chance, 0.0);
        }
        // Two of four eligible rows. Enumerating the six pairs gives
        // overlap fractions 0, 1/2, 1/2, 1/2, 1/2, 1 (variance 1/12).
        let a = unit_rows(5, 3, 17);
        let (report, _) = probe(&a, 3, &a, 3, 5, 2);
        assert_eq!(report.chance, 0.5);
        assert!((report.z_vs_chance - 15.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn scratch_capacity_is_an_upper_bound() {
        let a = unit_rows(5, 3, 17);
        let (expected, _) = probe(&a, 3, &a, 3, 5, 2);
        let mut report = expected;
        for (rows, neighbors) in [(4, 2), (5, 1)] {
            let mut small = KnnOverlapScratch::with_capacity(rows, neighbors);
            assert_eq!(
                knn_overlap_into(&a, 3, &a, 3, 5, 2, &mut small, &mut report, None),
                Err(KnnOverlapError::ScratchTooSmall { n: 5, k: 2 })
            );
        }
        let mut large = KnnOverlapScratch::with_capacity(8, 4);
        knn_overlap_into(&a, 3, &a, 3, 5, 2, &mut large, &mut report, None).unwrap();
        assert_eq!(report, expected);
    }

    /// T2.1 — identical matrices: every item keeps all k neighbors.
    #[test]
    fn identical_matrices_read_full_overlap() {
        let n = 64usize;
        let d = 8usize;
        let k = 10usize;
        let a = unit_rows(n, d, 0x1274);
        let b = a.clone();
        let (report, per_item) = probe(&a, d, &b, d, n, k);
        assert_eq!(
            report.mean_overlap, 1.0,
            "identical spaces keep every neighbor"
        );
        assert!(per_item.iter().all(|&p| p == 1.0));
    }

    /// T2.2 — B = fixed known rotation of A: cosine is rotation-invariant,
    /// so the neighbor sets survive exactly (the platonic case).
    #[test]
    fn rotation_invariance_keeps_full_overlap() {
        let n = 64usize;
        let d = 8usize;
        let k = 10usize;
        let a = unit_rows(n, d, 0x1274);
        // Exact 90° rotations on dim pairs (0,1) and (2,3): orthogonal,
        // exact in f32 (entries 0/±1).
        let mut b = vec![0.0_f32; n * d];
        for i in 0..n {
            let src = &a[i * d..(i + 1) * d];
            let dst = &mut b[i * d..(i + 1) * d];
            dst[0] = -src[1];
            dst[1] = src[0];
            dst[2] = -src[3];
            dst[3] = src[2];
            dst[4..].copy_from_slice(&src[4..]);
        }
        let (report, _) = probe(&a, d, &b, d, n, k);
        assert!(
            report.mean_overlap >= 0.99,
            "rotated space should keep neighbor sets (got {})",
            report.mean_overlap
        );
    }

    /// T2.3 — row-permuted identity: the same rows under a fixed-point-free
    /// permutation land at chance (the pairing is destroyed, the values
    /// are not — the k/(n−1) floor arm).
    #[test]
    fn row_permutation_reads_chance() {
        let n = 128usize;
        let d = 8usize;
        let k = 10usize;
        let a = unit_rows(n, d, 0x1274);
        // Seeded Fisher-Yates derangement-ish shuffle (no fixed points
        // enforced by a second pass swapping any i→i).
        let mut s: u64 = 0x5eed_1274;
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (lcg_f32(&mut s).abs() * (i as f32)) as usize % (i + 1);
            perm.swap(i, j);
        }
        for i in 0..n {
            if perm[i] == i {
                let j = (i + 1) % n;
                perm.swap(i, j);
            }
        }
        let mut b = vec![0.0_f32; n * d];
        for i in 0..n {
            let src_row = &a[perm[i] * d..(perm[i] + 1) * d];
            b[i * d..(i + 1) * d].copy_from_slice(src_row);
        }
        let (report, _) = probe(&a, d, &b, d, n, k);
        // Well below the identical read, and near the chance floor.
        assert!(
            report.mean_overlap < 0.5,
            "permuted pairing must collapse toward chance (got {})",
            report.mean_overlap
        );
        assert!(
            (report.z_vs_chance).abs() < 8.0,
            "permuted pairing sits near the null (z = {})",
            report.z_vs_chance
        );
    }

    /// T2.4 — independent random spaces: ≈ chance within the null's own
    /// tolerance.
    #[test]
    fn independent_spaces_read_near_chance() {
        let n = 256usize;
        let d = 16usize;
        let k = 10usize;
        let a = unit_rows(n, d, 0x1274);
        let b = unit_rows(n, d, 0x9e37_79b9);
        let (report, _) = probe(&a, d, &b, d, n, k);
        assert!(
            (report.z_vs_chance).abs() < 5.0,
            "independent spaces sit at the null (z = {})",
            report.z_vs_chance
        );
        assert_eq!(report.chance, k as f64 / (n - 1) as f64);
    }

    /// T2.5 — planted partial-corruption ladder: mean overlap declines
    /// monotonically in ε and the per-item vector NAMES the corrupted
    /// items (the instance-level property the spectrum instruments
    /// cannot carry — the falsifier arm of the G1 battery).
    #[test]
    fn corruption_ladder_declines_and_names_items() {
        let n = 200usize;
        let d = 12usize;
        let k = 10usize;
        let a = unit_rows(n, d, 0x1274);
        let eps_steps = [0.05_f64, 0.10, 0.20, 0.30];
        let mut prev_mean = 1.0_f64;
        for &eps in &eps_steps {
            let n_corrupt = (n as f64 * eps).round() as usize;
            // Deterministic corrupted subset: every (n / n_corrupt)-th row.
            let stride = n / n_corrupt;
            let mut b = a.clone();
            let mut s: u64 = 0xc0bb_1274 ^ eps as u64;
            for c in 0..n_corrupt {
                let i = c * stride;
                let row = &mut b[i * d..(i + 1) * d];
                let mut acc = 0.0_f64;
                for v in row.iter_mut() {
                    // Noise at 2× the unit-row scale: displacement is the
                    // dominant term for a corrupted item.
                    *v += lcg_f32(&mut s) * 2.0;
                    acc += *v as f64 * *v as f64;
                }
                let norm = acc.sqrt();
                for v in row.iter_mut() {
                    *v /= norm as f32;
                }
            }
            let (report, per_item) = probe(&a, d, &b, d, n, k);
            assert!(
                report.mean_overlap < prev_mean,
                "mean overlap must decline monotonically in ε (eps={} got {} prev {})",
                eps,
                report.mean_overlap,
                prev_mean
            );
            prev_mean = report.mean_overlap;
            // Instance-level naming: the corrupted items read far below
            // the clean median (their neighborhood was destroyed).
            let mut clean: Vec<f64> = (0..n)
                .filter(|i| i % stride != 0)
                .map(|i| per_item[i])
                .collect();
            clean.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let clean_median = clean[clean.len() / 2];
            let mut named = 0usize;
            for c in 0..n_corrupt {
                let i = c * stride;
                if per_item[i] < clean_median * 0.5 {
                    named += 1;
                }
            }
            assert!(
                named * 2 >= n_corrupt,
                "per-item vector must name corrupted items (eps={} named {}/{} median {})",
                eps,
                named,
                n_corrupt,
                clean_median
            );
        }
    }

    /// Shape/`k` validation: typed refusals, no partial writes.
    #[test]
    fn validation_refusals() {
        let n = 8usize;
        let d = 4usize;
        let a = unit_rows(n, d, 1);
        let mut scratch = KnnOverlapScratch::with_capacity(n, 3);
        let mut report = KnnOverlapReport {
            mean_overlap: 0.0,
            chance: 0.0,
            z_vs_chance: 0.0,
        };
        assert_eq!(
            knn_overlap_into(&a, 0, &a, d, n, 3, &mut scratch, &mut report, None),
            Err(KnnOverlapError::ZeroDim)
        );
        assert_eq!(
            knn_overlap_into(
                &a[..n * d - 1],
                d,
                &a,
                d,
                n,
                3,
                &mut scratch,
                &mut report,
                None
            ),
            Err(KnnOverlapError::ShapeMismatch {
                expected: n * d,
                got: n * d - 1
            })
        );
        assert_eq!(
            knn_overlap_into(&a, d, &a, d, n, 0, &mut scratch, &mut report, None),
            Err(KnnOverlapError::BadK { n, k: 0 })
        );
        assert_eq!(
            knn_overlap_into(&a, d, &a, d, n, n, &mut scratch, &mut report, None),
            Err(KnnOverlapError::BadK { n, k: n })
        );
        let mut short_sink = vec![0.0_f64; n - 1];
        assert_eq!(
            knn_overlap_into(
                &a,
                d,
                &a,
                d,
                n,
                3,
                &mut scratch,
                &mut report,
                Some(&mut short_sink)
            ),
            Err(KnnOverlapError::ShapeMismatch {
                expected: n,
                got: n - 1
            })
        );
    }
}
