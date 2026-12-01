//! BalanceKV — discrepancy-balanced streaming KV selection (Issue 1256,
//! Research 699; Kochetkova, Sheth, Han, Zandieh, Kapralov, "Streaming
//! Attention Approximation via Discrepancy Theory", arXiv:2502.07861,
//! NeurIPS 2025 — Algorithms 1/2/4, CC BY 4.0; no reference code exists,
//! this is an original port of the decision).
//!
//! # What it keeps
//!
//! A weighted subset of the stream whose attention output approximates the
//! full cache's for EVERY query. Each kept slot carries a weight `2^l`
//! (its merge level); the estimate is the weighted softmax over the kept
//! keys. The selection reads NO query and NO attention score — geometry
//! only (keys + values), which is what separates it from every other arm in
//! this directory (usage-rate and differential consume attention mass).
//!
//! # The three pieces
//!
//! - **SoftmaxBalance (Algorithm 2)** — [`BalanceKvSelector`]'s per-batch
//!   halving: a Self-Balancing Walk (Alweiss–Liu–Sawhney 2021) over the
//!   vectors `u_j = φ(k_j) ⊗ [v_j; 1]` in the exponential-kernel feature
//!   space. φ is never materialised — the kernel trick gives
//!   `⟨u_i, u_j⟩ = exp(⟨k_i,k_j⟩/√d) · (⟨v_i,v_j⟩ + 1)` directly. Token `j`
//!   takes sign +1 with probability `1/2 − ⟨w, u_j⟩ / (2c)` where
//!   `w = Σ_{i<j} η_i u_i` is the signed running sum; the SMALLER sign class
//!   is kept (so `Σ_batch ≈ 2·Σ_kept` for every query — the two classes
//!   cancel), the other is evicted.
//! - **MergeAndReduce (Algorithm 4)** — level buffers `C⁰..Cᴸ`: a level that
//!   fills to `batch` slots is halved into the next level, so the retained
//!   set is `O(batch · log(n / batch))` per bucket and the per-push cost is
//!   bounded by the batch (one halving is `O(batch² · (d + d_v))`).
//! - **The BalanceKV shell (Algorithm 1)** — value-norm bucketing: each
//!   octave of `‖[v; 1]‖` runs its own merge tree (the walk's bound scales
//!   with the largest vector it sees, so mixing norms wastes the small
//!   ones). Two deliberate departures from the paper's letter, both
//!   equivalent in what they guarantee:
//!   - the softmax-denominator twin (the paper's separate v ≡ 1 instance)
//!     rides as the appended `1` coordinate, so ONE walk balances numerator
//!     and denominator together;
//!   - small-bucket erasure is moot: `‖[v; 1]‖ ≥ 1`, so no vector falls
//!     below the paper's erasure threshold.
//!
//! **Key mean-shift preconditioning** is applied per batch: the walk
//! balances `exp(⟨k − k̄, q⟩/√d)·[v;1]`, which is the unshifted quantity
//! times the common factor `exp(−⟨k̄,q⟩/√d)` — the same partition criterion
//! for every query, with smaller norms (a tighter walk constant) and no
//! `exp` overflow on large-norm keys. The estimator always uses the TRUE
//! keys.
//!
//! # The walk constant
//!
//! `c = c_scale · R² · ln(2·batch)`, `R² = max_j ‖u_j‖²` over the batch
//! (shifted keys). Theory (Alweiss et al.) takes `c = 30·ln(n/δ)·R²` so the
//! probability never leaves `[0, 1]`; at that size the walk is nearly a fair
//! coin — and a coin-halving merge tree is a WORSE estimator than a
//! fixed-size uniform draw at the same retained count (Bench 998: the
//! issue's pre-registered `c_scale` 1.0 lost to uniform, 0.336 vs 0.210
//! relative error; random halvings carry ~2.7× less effective sample size).
//! A small `c_scale` drives the walk to its near-deterministic greedy limit
//! (the sign that shrinks the running imbalance, a draw that would leave
//! `[0, 1]` clamped — never a NaN), and that is where the balancing pays:
//! the default `1e-3` was picked on HELD-OUT calibration seeds (the
//! `1e-5..1e-3` plateau, 0.177–0.183) and confirmed on the gate seeds.
//! It is a fixture-calibrated prior, not a law — re-calibrate on the
//! consumer's own KV geometry.
//!
//! # Determinism and sync
//!
//! The pick is LOCAL-ONLY (no sync / quorum boundary, not hashed, not
//! replay-compared — Issue 940's pin does not bind), but every sign draw
//! comes from a SplitMix64 stream seeded by the caller (layer/head/epoch is
//! the caller's key), so a run reproduces bit-identically. Kernel sums run
//! in `f64` with a fixed ascending fold.
//!
//! # Allocation
//!
//! All buffers are sized at construction ([`BalanceKvSelector::new`]):
//! level slots, the batch scratch (shifted keys, augmented values, signs).
//! `push` never allocates in the steady state (the G4 bar); the caller's
//! `evicted` vector is cleared, not grown, if it was pre-sized to `batch`.

/// Hard cap on value-norm buckets (octaves of `‖[v; 1]‖`; bucket 31 absorbs
/// everything at or above `2^31`).
pub const MAX_BUCKETS: usize = 32;
/// Hard cap on merge levels (weight `2^l`); a level-`MAX_LEVELS-1` buffer
/// that fills is halved in place (its kept half re-weighted ×2), so the
/// stream length is unbounded.
pub const MAX_LEVELS: usize = 40;

/// Configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalanceKvConfig {
    /// MergeAndReduce batch size `t` — a level halves when it reaches this
    /// many slots (a halving then sees between `batch` and `1.5·batch`).
    /// Bounds the per-push cost and sets the retained size
    /// (≈ `batch · levels` per occupied bucket). Must be ≥ 2.
    pub batch: usize,
    /// Walk constant scale (see the module doc). Must be finite and > 0.
    pub c_scale: f32,
    /// SplitMix64 seed for the sign draws (key it by layer/head/epoch).
    pub seed: u64,
}

impl Default for BalanceKvConfig {
    fn default() -> Self {
        Self {
            batch: 64,
            c_scale: 1e-3,
            seed: 0x1256_BA1A_0CE0_0001,
        }
    }
}

/// Typed refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BalanceKvError {
    /// `d == 0` or `d_v == 0`.
    ZeroDim,
    /// `batch < 2` — a halving needs two slots.
    BatchTooSmall,
    /// `c_scale` not finite or not > 0.
    BadWalkConstant,
    /// The pushed slot's key or value row holds a non-finite number.
    NonFinite,
    /// The slot index lies outside the caller's key / value slices.
    SlotOutOfRange,
}

/// The streaming selector. One per (layer, head); the caller owns the KV
/// rows and passes them by slot index.
pub struct BalanceKvSelector {
    cfg: BalanceKvConfig,
    d: usize,
    d_v: usize,
    inv_sqrt_d: f64,
    /// `levels[bucket * MAX_LEVELS + level]` — slot ids at that level
    /// (capacity `2·batch`, see [`BalanceKvSelector::new`]).
    levels: Vec<Vec<u32>>,
    /// Highest occupied level + 1, per bucket (iteration bound).
    depth: [usize; MAX_BUCKETS],
    rng: u64,
    // ── batch scratch (sized to `batch`, reused) ──
    shifted: Vec<f64>,
    vaug: Vec<f64>,
    signs: Vec<i8>,
    mean: Vec<f64>,
    kept: Vec<u32>,
}

impl BalanceKvSelector {
    /// Build a selector for keys of width `d` and values of width `d_v`.
    ///
    /// # Errors
    /// [`BalanceKvError::ZeroDim`], [`BalanceKvError::BatchTooSmall`],
    /// [`BalanceKvError::BadWalkConstant`].
    pub fn new(d: usize, d_v: usize, cfg: BalanceKvConfig) -> Result<Self, BalanceKvError> {
        if d == 0 || d_v == 0 {
            return Err(BalanceKvError::ZeroDim);
        }
        if cfg.batch < 2 {
            return Err(BalanceKvError::BatchTooSmall);
        }
        if !(cfg.c_scale.is_finite() && cfg.c_scale > 0.0) {
            return Err(BalanceKvError::BadWalkConstant);
        }
        // A level holds < batch slots after a push, but the kept half of
        // the level below (≤ batch/2) lands on top of it before it halves,
        // so a halving sees up to 1.5·batch slots — size everything for 2×.
        let t = 2 * cfg.batch;
        let levels = (0..MAX_BUCKETS * MAX_LEVELS)
            .map(|_| Vec::with_capacity(t))
            .collect();
        Ok(Self {
            cfg,
            d,
            d_v,
            inv_sqrt_d: 1.0 / (d as f64).sqrt(),
            levels,
            depth: [0; MAX_BUCKETS],
            rng: cfg.seed,
            shifted: vec![0.0; t * d],
            vaug: vec![0.0; t * (d_v + 1)],
            signs: vec![0; t],
            mean: vec![0.0; d],
            kept: Vec::with_capacity(t),
        })
    }

    /// The configuration.
    #[must_use]
    pub fn config(&self) -> BalanceKvConfig {
        self.cfg
    }

    /// Number of retained slots.
    #[must_use]
    pub fn retained(&self) -> usize {
        self.levels.iter().map(Vec::len).sum()
    }

    /// Admit one slot. `keys` / `values` are the caller's row-major KV
    /// buffers (`keys[slot*d..]`, `values[slot*d_v..]`). Slots the
    /// balancing drops are appended to `evicted` (cleared first) — the
    /// caller frees them.
    ///
    /// # Errors
    /// [`BalanceKvError::SlotOutOfRange`] / [`BalanceKvError::NonFinite`]
    /// for the pushed slot (nothing is admitted on error).
    pub fn push(
        &mut self,
        slot: u32,
        keys: &[f32],
        values: &[f32],
        evicted: &mut Vec<u32>,
    ) -> Result<(), BalanceKvError> {
        evicted.clear();
        let s = slot as usize;
        let (d, dv) = (self.d, self.d_v);
        let (Some(k), Some(v)) = (
            keys.get(s * d..(s + 1) * d),
            values.get(s * dv..(s + 1) * dv),
        ) else {
            return Err(BalanceKvError::SlotOutOfRange);
        };
        if !k.iter().chain(v).all(|x| x.is_finite()) {
            return Err(BalanceKvError::NonFinite);
        }
        let norm2 = 1.0 + v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>();
        let bucket = bucket_of(norm2);
        self.levels[bucket * MAX_LEVELS].push(slot);
        self.depth[bucket] = self.depth[bucket].max(1);
        let mut level = 0;
        while self.levels[bucket * MAX_LEVELS + level].len() >= self.cfg.batch {
            let idx = bucket * MAX_LEVELS + level;
            self.halve(idx, keys, values, evicted);
            let next = if level + 1 < MAX_LEVELS {
                level + 1
            } else {
                level
            };
            // the kept half moves up one level (weight ×2); at the cap it
            // stays put — the cap level's weight then under-counts by the
            // halving factor, documented at MAX_LEVELS and unreachable
            // below 2^40 · batch pushes.
            let dst = bucket * MAX_LEVELS + next;
            if dst != idx {
                let kept = std::mem::take(&mut self.kept);
                self.levels[dst].extend_from_slice(&kept);
                self.kept = kept;
                self.depth[bucket] = self.depth[bucket].max(next + 1);
                level = next;
            } else {
                self.levels[idx].extend_from_slice(&self.kept);
                break;
            }
        }
        Ok(())
    }

    /// One SoftmaxBalance halving of `levels[idx]`: the kept class goes to
    /// `self.kept`, the dropped class to `evicted`; `levels[idx]` is emptied.
    fn halve(&mut self, idx: usize, keys: &[f32], values: &[f32], evicted: &mut Vec<u32>) {
        let (d, dv1) = (self.d, self.d_v + 1);
        let n = self.levels[idx].len();
        // ── shifted keys + augmented values into scratch (f64) ──
        self.mean.iter_mut().for_each(|m| *m = 0.0);
        for (r, &slot) in self.levels[idx].iter().enumerate() {
            let k = &keys[slot as usize * d..(slot as usize + 1) * d];
            for (m, &x) in self.mean.iter_mut().zip(k) {
                *m += f64::from(x);
            }
            let v = &values[slot as usize * self.d_v..(slot as usize + 1) * self.d_v];
            let row = &mut self.vaug[r * dv1..(r + 1) * dv1];
            for (o, &x) in row.iter_mut().zip(v) {
                *o = f64::from(x);
            }
            row[self.d_v] = 1.0;
        }
        let inv_n = 1.0 / n as f64;
        self.mean.iter_mut().for_each(|m| *m *= inv_n);
        let mut r2 = 0.0f64; // max ‖u_j‖² = exp(‖k̃‖²/√d)·‖[v;1]‖²
        for (r, &slot) in self.levels[idx].iter().enumerate() {
            let k = &keys[slot as usize * d..(slot as usize + 1) * d];
            let row = &mut self.shifted[r * d..(r + 1) * d];
            let mut kk = 0.0;
            for ((o, &x), m) in row.iter_mut().zip(k).zip(&self.mean) {
                *o = f64::from(x) - m;
                kk += *o * *o;
            }
            let vv: f64 = self.vaug[r * dv1..(r + 1) * dv1]
                .iter()
                .map(|x| x * x)
                .sum();
            r2 = r2.max((kk * self.inv_sqrt_d).exp() * vv);
        }
        let c = f64::from(self.cfg.c_scale) * r2 * (2.0 * n as f64).ln();
        // ── the Self-Balancing Walk ──
        let (mut plus, mut minus) = (0usize, 0usize);
        for j in 0..n {
            let kj = &self.shifted[j * d..(j + 1) * d];
            let vj = &self.vaug[j * dv1..(j + 1) * dv1];
            let mut s = 0.0f64; // ⟨w, u_j⟩
            for i in 0..j {
                let ki = &self.shifted[i * d..(i + 1) * d];
                let vi = &self.vaug[i * dv1..(i + 1) * dv1];
                let kdot: f64 = ki.iter().zip(kj).map(|(a, b)| a * b).sum();
                let vdot: f64 = vi.iter().zip(vj).map(|(a, b)| a * b).sum();
                s += f64::from(self.signs[i]) * (kdot * self.inv_sqrt_d).exp() * vdot;
            }
            let p_plus = (0.5 - s / (2.0 * c)).clamp(0.0, 1.0);
            let sign = if unit_f64(&mut self.rng) < p_plus {
                1
            } else {
                -1
            };
            self.signs[j] = sign;
            if sign > 0 {
                plus += 1;
            } else {
                minus += 1;
            }
        }
        // keep the SMALLER class (ties → +1)
        let keep_sign: i8 = if plus <= minus { 1 } else { -1 };
        self.kept.clear();
        for (r, &slot) in self.levels[idx].iter().enumerate() {
            if self.signs[r] == keep_sign {
                self.kept.push(slot);
            } else {
                evicted.push(slot);
            }
        }
        self.levels[idx].clear();
    }

    /// Retained `(slot, weight)` pairs (weight `2^level`) into `out`
    /// (cleared first), bucket-major, level-ascending, insertion order —
    /// a fixed order.
    pub fn weights_into(&self, out: &mut Vec<(u32, f32)>) {
        out.clear();
        for b in 0..MAX_BUCKETS {
            for l in 0..self.depth[b] {
                let w = (l as f32).exp2();
                out.extend(self.levels[b * MAX_LEVELS + l].iter().map(|&s| (s, w)));
            }
        }
    }

    /// The weighted attention estimate for query `q` over the retained
    /// slots, written to `out[..d_v]`: `Σ w·e^{⟨k,q⟩/√d}·v / Σ w·e^{⟨k,q⟩/√d}`
    /// (max-subtracted, `f64`, fixed fold order). An empty selector writes
    /// zeros. Allocation-free.
    pub fn attend_into(&self, q: &[f32], keys: &[f32], values: &[f32], out: &mut [f32]) {
        let (d, dv) = (self.d, self.d_v);
        let logit = |slot: u32| -> f64 {
            let k = &keys[slot as usize * d..(slot as usize + 1) * d];
            k.iter()
                .zip(q)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
                * self.inv_sqrt_d
        };
        let mut m = f64::NEG_INFINITY;
        for b in 0..MAX_BUCKETS {
            for l in 0..self.depth[b] {
                for &s in &self.levels[b * MAX_LEVELS + l] {
                    m = m.max(logit(s));
                }
            }
        }
        out[..dv].iter_mut().for_each(|o| *o = 0.0);
        if m == f64::NEG_INFINITY {
            return;
        }
        let mut den = 0.0f64;
        let mut num = [0.0f64; 256];
        let wide = dv > num.len();
        debug_assert!(!wide, "attend_into: d_v > 256 accumulates in f32");
        for b in 0..MAX_BUCKETS {
            for l in 0..self.depth[b] {
                let w = (l as f64).exp2();
                for &s in &self.levels[b * MAX_LEVELS + l] {
                    let e = w * (logit(s) - m).exp();
                    den += e;
                    let v = &values[s as usize * dv..(s as usize + 1) * dv];
                    if wide {
                        for (o, &x) in out.iter_mut().zip(v) {
                            *o += (e * f64::from(x)) as f32;
                        }
                    } else {
                        for (a, &x) in num.iter_mut().zip(v) {
                            *a += e * f64::from(x);
                        }
                    }
                }
            }
        }
        if wide {
            out[..dv]
                .iter_mut()
                .for_each(|o| *o = (f64::from(*o) / den) as f32);
        } else {
            for (o, a) in out[..dv].iter_mut().zip(&num) {
                *o = (a / den) as f32;
            }
        }
    }
}

/// Octave of `‖[v; 1]‖` (from its square; `norm2 ≥ 1` so the octave is ≥ 0).
fn bucket_of(norm2: f64) -> usize {
    // log2(‖x‖) = log2(‖x‖²)/2
    let oct = (norm2.log2() * 0.5).floor();
    (oct.max(0.0) as usize).min(MAX_BUCKETS - 1)
}

/// SplitMix64 → a uniform draw in `[0, 1)` (53-bit mantissa).
fn unit_f64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            unit_f64(&mut self.0)
        }
        fn gauss(&mut self) -> f32 {
            let (u1, u2) = (self.unit().max(1e-12), self.unit());
            ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
        }
    }

    fn data(n: usize, d: usize, dv: usize, key_scale: f32, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut r = Rng(seed);
        let keys = (0..n * d).map(|_| r.gauss() * key_scale).collect();
        let values = (0..n * dv).map(|_| r.gauss()).collect();
        (keys, values)
    }

    /// Values on the unit sphere: `‖[v;1]‖² = 2` puts every slot in bucket 0
    /// (one merge tree — the single-halving tests need the batch to fill).
    fn unit_values(values: &mut [f32], dv: usize) {
        for row in values.chunks_mut(dv) {
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            row.iter_mut().for_each(|x| *x /= n);
        }
    }

    fn exact(q: &[f32], keys: &[f32], values: &[f32], n: usize, d: usize, dv: usize) -> Vec<f32> {
        let inv = 1.0 / (d as f64).sqrt();
        let logits: Vec<f64> = (0..n)
            .map(|i| {
                keys[i * d..(i + 1) * d]
                    .iter()
                    .zip(q)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>()
                    * inv
            })
            .collect();
        let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut num = vec![0.0f64; dv];
        let mut den = 0.0;
        for (i, &l) in logits.iter().enumerate() {
            let e = (l - m).exp();
            den += e;
            for (a, &x) in num.iter_mut().zip(&values[i * dv..(i + 1) * dv]) {
                *a += e * f64::from(x);
            }
        }
        num.iter().map(|a| (a / den) as f32).collect()
    }

    fn stream(sel: &mut BalanceKvSelector, n: usize, keys: &[f32], values: &[f32]) -> usize {
        let mut ev = Vec::with_capacity(sel.config().batch);
        let mut evicted = 0;
        for s in 0..n as u32 {
            sel.push(s, keys, values, &mut ev).unwrap();
            evicted += ev.len();
        }
        evicted
    }

    #[test]
    fn refusals_are_typed() {
        let cfg = BalanceKvConfig::default();
        assert_eq!(
            BalanceKvSelector::new(0, 4, cfg).err(),
            Some(BalanceKvError::ZeroDim)
        );
        assert_eq!(
            BalanceKvSelector::new(4, 0, cfg).err(),
            Some(BalanceKvError::ZeroDim)
        );
        let small = BalanceKvConfig { batch: 1, ..cfg };
        assert_eq!(
            BalanceKvSelector::new(4, 4, small).err(),
            Some(BalanceKvError::BatchTooSmall)
        );
        for c in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let bad = BalanceKvConfig { c_scale: c, ..cfg };
            assert_eq!(
                BalanceKvSelector::new(4, 4, bad).err(),
                Some(BalanceKvError::BadWalkConstant)
            );
        }
        let mut sel = BalanceKvSelector::new(2, 2, cfg).unwrap();
        let mut ev = Vec::new();
        let keys = [0.0, 1.0, f32::NAN, 0.0];
        let values = [1.0, 1.0, 1.0, 1.0];
        assert_eq!(
            sel.push(5, &keys, &values, &mut ev),
            Err(BalanceKvError::SlotOutOfRange)
        );
        assert_eq!(
            sel.push(1, &keys, &values, &mut ev),
            Err(BalanceKvError::NonFinite)
        );
        assert_eq!(sel.retained(), 0, "a refused push admits nothing");
    }

    #[test]
    fn budget_invariants_and_conservation() {
        let (n, d, dv) = (2000, 16, 8);
        let (keys, values) = data(n, d, dv, 1.0, 7);
        let cfg = BalanceKvConfig {
            batch: 32,
            ..BalanceKvConfig::default()
        };
        let mut sel = BalanceKvSelector::new(d, dv, cfg).unwrap();
        let evicted = stream(&mut sel, n, &keys, &values);
        // every admitted slot is either retained or evicted, exactly once
        assert_eq!(sel.retained() + evicted, n);
        let mut w = Vec::new();
        sel.weights_into(&mut w);
        let mut seen = vec![false; n];
        for &(s, wt) in &w {
            assert!(!seen[s as usize], "slot {s} retained twice");
            seen[s as usize] = true;
            assert!(
                wt >= 1.0 && wt.log2().fract() == 0.0,
                "weight {wt} not a power of 2"
            );
        }
        // retained size is O(batch · levels · occupied buckets): below n/2
        assert!(sel.retained() < n / 2, "retained {} of {n}", sel.retained());
        // every level buffer stays below the batch size after a push
        assert!(sel.levels.iter().all(|l| l.len() < cfg.batch));
        // the bucket that holds the stream's bulk did halve
        assert!(evicted > n / 2, "evicted {evicted} of {n}");
    }

    #[test]
    fn seeded_reruns_are_bit_identical_and_seeds_differ() {
        let (n, d, dv) = (700, 8, 4);
        let (keys, values) = data(n, d, dv, 1.0, 3);
        let run = |seed| {
            let cfg = BalanceKvConfig {
                batch: 16,
                seed,
                ..BalanceKvConfig::default()
            };
            let mut sel = BalanceKvSelector::new(d, dv, cfg).unwrap();
            stream(&mut sel, n, &keys, &values);
            let mut w = Vec::new();
            sel.weights_into(&mut w);
            let mut out = vec![0.0f32; dv];
            sel.attend_into(&keys[..d], &keys, &values, &mut out);
            (w, out.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        };
        assert_eq!(
            run(11),
            run(11),
            "same seed ⇒ same subset + same output bits"
        );
        assert_ne!(
            run(11).0,
            run(12).0,
            "a different seed draws a different subset"
        );
    }

    #[test]
    fn below_one_batch_the_estimate_is_exact() {
        let (n, d, dv) = (15, 8, 4);
        let (keys, values) = data(n, d, dv, 1.0, 5);
        let cfg = BalanceKvConfig {
            batch: 16,
            ..BalanceKvConfig::default()
        };
        let mut sel = BalanceKvSelector::new(d, dv, cfg).unwrap();
        assert_eq!(
            stream(&mut sel, n, &keys, &values),
            0,
            "no halving below the batch"
        );
        let q = &keys[3 * d..4 * d];
        let mut out = vec![0.0f32; dv];
        sel.attend_into(q, &keys, &values, &mut out);
        let ex = exact(q, &keys, &values, n, d, dv);
        for (a, b) in out.iter().zip(&ex) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn empty_selector_attends_to_zeros_without_nan() {
        let sel = BalanceKvSelector::new(4, 3, BalanceKvConfig::default()).unwrap();
        let mut out = vec![9.0f32; 3];
        sel.attend_into(&[1.0; 4], &[], &[], &mut out);
        assert_eq!(out, vec![0.0; 3]);
    }

    /// Thm 3.3's shape on a synthetic fixture: one halving's partition
    /// imbalance ‖Σ₊ − Σ₋‖ (numerator and denominator, through the kernel)
    /// is far below the unsigned mass — the walk balances, it does not just
    /// split. Compared against a fair-coin partition over the same batch.
    #[test]
    fn one_halving_balances_better_than_a_coin() {
        let (n, d, dv) = (64, 16, 8);
        let mut walk_err = 0.0;
        let mut coin_err = 0.0;
        for seed in 0..20u64 {
            let (keys, mut values) = data(n, d, dv, 0.7, 100 + seed);
            unit_values(&mut values, dv);
            let cfg = BalanceKvConfig {
                batch: n,
                seed,
                ..BalanceKvConfig::default()
            };
            let mut sel = BalanceKvSelector::new(d, dv, cfg).unwrap();
            let mut ev = Vec::new();
            for s in 0..n as u32 {
                sel.push(s, &keys, &values, &mut ev).unwrap();
            }
            let kept: Vec<bool> = {
                let mut k = vec![false; n];
                let mut w = Vec::new();
                sel.weights_into(&mut w);
                for (s, _) in w {
                    k[s as usize] = true;
                }
                k
            };
            let mut coin = Rng(9000 + seed);
            let coin_kept: Vec<bool> = (0..n).map(|_| coin.unit() < 0.5).collect();
            // imbalance over random probe queries: |Σ_all − 2·Σ_kept| / Σ_all (denominator)
            let mut probe = Rng(500 + seed);
            for _ in 0..16 {
                let q: Vec<f32> = (0..d).map(|_| probe.gauss()).collect();
                let e = |i: usize| -> f64 {
                    (keys[i * d..(i + 1) * d]
                        .iter()
                        .zip(&q)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        / (d as f64).sqrt())
                    .exp()
                };
                let all: f64 = (0..n).map(e).sum();
                let half =
                    |mask: &[bool]| -> f64 { (0..n).filter(|&i| mask[i]).map(e).sum::<f64>() };
                // both estimators are the algorithm's: Σ_all ≈ 2·Σ_kept (the
                // walk claims it because Σ₊ ≈ Σ₋ as vectors, whatever the
                // class sizes; the coin is the uniform-halving baseline)
                walk_err += ((all - 2.0 * half(&kept)) / all).abs();
                coin_err += ((all - 2.0 * half(&coin_kept)) / all).abs();
            }
        }
        assert!(
            walk_err < coin_err,
            "walk imbalance {walk_err:.4} must beat a coin's {coin_err:.4}"
        );
    }
}
