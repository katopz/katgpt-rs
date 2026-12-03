//! PlasticOverlay — bounded self-referential weight overlay on a SyncBank
//! accumulator (Issue 1257; Research 701, the Plastic-CTM distill).
//!
//! A frozen authored transition `W` (stored **pre-normalized**, `W/‖W‖_F`,
//! allocated and normalized ONCE at construction) is corrected per tick by a
//! dose drawn from the bank's own second moments — the same accumulator that
//! already produces the relation readouts, read through the sanctioned
//! [`SyncBank::second_moment_into`] (Law (i): never the raw `sums()` slab):
//!
//! ```text
//! P̃   = second_moment(bank, centered)          // mass-normalized D×D
//! α   = β·‖W‖_F / (‖P̃‖_F + 1e-6)               // the norm-relative dose law
//! arm = σ((u − u₀)/w),  u = mass_k·d_k         // sigmoid arming ramp
//! G   = normalize(W + arm·α·P̃)                 // sequential folds
//! ```
//!
//! # The three properties the dose law forces (round-1 verdict, all pinned)
//!
//! **Direction-only.** The armed magnitude is exactly `arm·β·‖W‖_F`: the
//! dose `α·P̃` carries norm `β·‖W‖_F` by construction, so only the overlay's
//! DIRECTION adapts with the stream. T3's utilization arm therefore freezes
//! `P̃` (the direction) and measures direction adaptation alone.
//!
//! **Scale-invariant in `P̃`.** Any normalization of the accumulator cancels
//! out of the adaptive dose (`α·P̃` is unchanged) — the mass-normalized form
//! is chosen for the STATIC comparator's sake (T4) and for consumer sanity,
//! not because the adaptive path needs it.
//!
//! **No hard cutoff.** `σ` never reaches exactly 0, and `W` is stored
//! pre-normalized — so `arm → 0` reduces `G` CONTINUOUSLY to the stored
//! `W/‖W‖_F`. Exact bit-identity is limited to two states: the feature-off
//! build (the consumer never calls this module) and the `mass == 0` state
//! (`P̃` is exactly zero, so `G == W/‖W‖_F` bitwise; a CENTERED `P̃` after one
//! sample is also exactly zero — the `1e-6` ε term covers the norm).
//!
//! # Boundary law
//!
//! Latent only: this is per-entity-class local state over belief dims. Only
//! scalar readouts (`arm`, `dose_norm`) may cross any sync boundary — never
//! the `D×D` slabs (the 5-scalar sync law). Determinism note: local
//! instrument — reductions are sequential ascending folds (Issue 940) so the
//! fold order is pinned even though nothing here crosses a sync boundary.
//!
//! # Modelless mandate
//!
//! [`DOSE_BETA`] is a pinned `const` (the paper's init 0.3; the paper LEARNS
//! β ∈ (0, 2) — that is a training-track escalation, never this module). No
//! gradient descent, no weight mutation of any model: `G` is a per-call
//! readout into the caller's buffer, the authored `W` and the bank are never
//! written.

use crate::sync_bank::SyncBank;

/// The pinned dose fraction (paper init 0.3; the paper learns β ∈ (0, 2) —
/// a training-track escalation, never here: modelless mandate).
pub const DOSE_BETA: f32 = 0.3;

/// Arming-ramp floor `u₀` on the mass fraction `u = mass_k·d_k ∈ (0, 1]`
/// (bank converged ⇒ `u → 1`). Half the horizon: one observation on the
/// fastest bank (`u = 0.25`) gets `σ(−2) ≈ 0.12` of the dose, never full
/// (Brain+FSM law: sigmoid, never a hard edge).
pub const ARMING_FLOOR: f32 = 0.5;

/// Arming-ramp width `w`: `u = u₀ ± w` spans most of the ramp; `u → 1`
/// reads `σ(4) ≈ 0.98` (near-full, asymptotic — never exactly 1).
pub const ARMING_WIDTH: f32 = 0.125;

/// The norm floor in the dose denominator (the paper's own `+1e-6`): keeps
/// `α` finite on a fresh bank where `‖P̃‖ = 0`; `arm·α·0` is still exactly
/// zero, so the `mass == 0` output stays bit-identical to the stored `W`.
const DOSE_EPS: f32 = 1e-6;

/// What [`PlasticOverlay::apply_into`] arms: the sigmoid arming scalar and
/// the dose norm `‖arm·α·P̃‖_F` (both scalars — the only quantities allowed
/// to cross a sync boundary from this module).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlasticApply {
    /// The arming scalar `σ((u − u₀)/w)` — 0-ish on a cold bank, → 1
    /// asymptotically at convergence; never exactly 0 or 1.
    pub arm: f32,
    /// `‖arm·α·P̃‖_F` — the dose actually applied BEFORE the `G`
    /// re-normalization. Equals `arm·β·‖W‖_F` up to the `ε` denominator
    /// (the T2 boundedness regression pin reads this field).
    pub dose_norm: f32,
}

/// Bounded self-referential plastic overlay over a [`SyncBank`] bank —
/// see the module docs.
pub struct PlasticOverlay<const D: usize, const K: usize> {
    /// The authored transition, PRE-NORMALIZED at construction
    /// (`W/‖W‖_F`, row-major `D×D`, ‖·‖_F == 1). Never mutated again.
    w: Vec<f32>,
    /// The ORIGINAL authored norm `‖W‖_F` — the dose is a fixed fraction of
    /// the substrate the author shipped, so `α` uses this, not 1.
    w_frob: f32,
    /// The pinned bank feeding `P̃` (a named consumer decision — v1: one
    /// bank, no mix; debug-asserted `< K`).
    bank: usize,
}

impl<const D: usize, const K: usize> PlasticOverlay<D, K> {
    /// `D·D` (the widened plastic repr — the packed triangle unpacked and
    /// mirrored, both triangles live).
    #[inline(always)]
    pub fn slab_len() -> usize {
        D * D
    }

    /// Freeze an authored transition + pin the bank.
    ///
    /// - `w_authored`: row-major `D×D`, must have non-zero Frobenius norm
    ///   (refuse loud, never clamp — the [`SyncBank::new`] posture).
    /// - `bank`: which ladder bank feeds `P̃` (`< K`, debug-asserted).
    ///
    /// Allocation happens here ONCE: `w` is stored normalized
    /// (`W/‖W‖_F` — the round-2 fold-in: `arm → 0` reduces continuously to
    /// this stored form, no hard cutoff).
    pub fn new(w_authored: &[f32], bank: usize) -> Self {
        debug_assert!(bank < K, "bank {bank} out of range");
        debug_assert_eq!(w_authored.len(), D * D, "w_authored must be D×D row-major");
        // Sequential ascending fold (Issue 940 — order pinned; local
        // instrument, nothing crosses a sync boundary).
        let mut frob2 = 0.0f32;
        for &v in w_authored {
            frob2 += v * v;
        }
        let frob = frob2.sqrt();
        assert!(
            frob > 0.0 && frob.is_finite(),
            "PlasticOverlay: authored W must have non-zero finite Frobenius norm, got {frob}"
        );
        let inv = 1.0 / frob;
        let w = w_authored.iter().map(|&v| v * inv).collect::<Vec<f32>>();
        Self {
            w,
            w_frob: frob,
            bank,
        }
    }

    /// The pinned bank index.
    #[inline]
    pub fn bank(&self) -> usize {
        self.bank
    }

    /// The arming scalar for the overlay's bank's CURRENT mass — exposed so
    /// a consumer can log the ramp without paying a full apply.
    #[inline]
    pub fn arm_for(&self, b: &SyncBank<D, K>) -> f32 {
        let u = b.mass()[self.bank] * b.ladder()[self.bank];
        sigmoid((u - ARMING_FLOOR) / ARMING_WIDTH)
    }

    /// Apply the overlay: `G = normalize(W + arm·α·P̃)` into `g`
    /// (row-major `D×D`, `g.len() == D·D`).
    ///
    /// - `b`: the accumulator (usually the same object whose relation
    ///   readouts the consumer already reads — one ladder, two consumers).
    /// - `p_tilde`: caller scratch of len `D·D` (zero-alloc law — the apply
    ///   writes `P̃` here, folds the dose in place, then re-normalizes `g`).
    /// - `centered`: the T2c measurement axis — `true` = the exact weighted
    ///   covariance (the relation form, the v1 consumer default), `false` =
    ///   the raw mass-normalized second moment (mean-dominated).
    ///
    /// Returns [`PlasticApply`] (the two boundary-safe scalars).
    /// Zero-alloc; sequential ascending folds throughout.
    pub fn apply_into(
        &self,
        b: &SyncBank<D, K>,
        p_tilde: &mut [f32],
        g: &mut [f32],
        centered: bool,
    ) -> PlasticApply {
        debug_assert_eq!(p_tilde.len(), D * D, "p_tilde must be D×D");
        debug_assert_eq!(g.len(), D * D, "g must be D×D");

        // 1. P̃ — the sanctioned readout (zeros on a fresh bank).
        b.second_moment_into(self.bank, p_tilde, centered);

        // 2. The arming ramp — sigmoid on the mass fraction (never a hard
        //    edge; σ never reaches 0, so an unarmed overlay reduces
        //    continuously to the stored normalized W).
        let arm = self.arm_for(b);

        // 3. ‖P̃‖_F — sequential ascending fold.
        let mut pf2 = 0.0f32;
        for &v in p_tilde.iter() {
            pf2 += v * v;
        }
        let p_frob = pf2.sqrt();

        // 4. The dose: α over the STORED W convention — β·‖W_authored‖_F in
        //    the numerator (a fixed fraction of the shipped substrate), the
        //    paper's ε floor in the denominator.
        let alpha = DOSE_BETA * self.w_frob / (p_frob + DOSE_EPS);
        let dose = arm * alpha;

        // 5. Recombine in place: g ← W + dose·P̃ (ascending order), then
        //    ‖G‖_F, then normalize — three passes over caller buffers,
        //    zero allocation.
        let mut gf2 = 0.0f32;
        for idx in 0..D * D {
            let v = self.w[idx] + dose * p_tilde[idx];
            g[idx] = v;
            gf2 += v * v;
        }
        let g_frob = gf2.sqrt();
        if g_frob > 0.0 {
            let inv = 1.0 / g_frob;
            for v in g.iter_mut() {
                *v *= inv;
            }
        }

        PlasticApply {
            arm,
            dose_norm: dose * p_frob,
        }
    }

    /// The stored (pre-normalized) `W` — read-only, for the T2 exactness
    /// arms and freeze/debug tooling. The overlay never mutates it.
    #[inline]
    pub fn w_normalized(&self) -> &[f32] {
        &self.w
    }

    /// The authored norm the dose is a fraction of.
    #[inline]
    pub fn w_frob(&self) -> f32 {
        self.w_frob
    }
}

/// Sequential-ascending-fold sigmoid (Brain+FSM law — never softmax, never
/// a hard edge; `f32::exp` is the platform libm, fine for a local
/// instrument whose scalars alone may cross a boundary).
#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync_bank::{SYNC_BANK_LADDER, SyncBank};

    /// The pinned constants are the named consumer decisions the issue
    /// requires — pin them so a silent retune cannot ship.
    #[test]
    fn pinned_constants_are_the_named_decisions() {
        assert_eq!(DOSE_BETA, 0.3);
        assert_eq!(ARMING_FLOOR, 0.5);
        assert_eq!(ARMING_WIDTH, 0.125);
        assert_eq!(DOSE_EPS, 1e-6);
    }

    /// Fresh bank (`mass == 0`): `P̃` is exactly zero, so `G` is BITWISE the
    /// stored normalized W — the promised exact state — and the dose norm
    /// is exactly 0 (arm·α·0).
    #[test]
    fn mass_zero_output_is_bitwise_stored_w() {
        let bank = SyncBank::<8, 3>::new(SYNC_BANK_LADDER);
        let w = authored_w::<8>();
        let ov = PlasticOverlay::<8, 3>::new(&w, 0);
        let mut p = vec![0.0f32; 64];
        let mut g = vec![0.0f32; 64];
        let applied = ov.apply_into(&bank, &mut p, &mut g, true);
        assert_eq!(applied.dose_norm, 0.0);
        for (got, want) in g.iter().zip(ov.w_normalized().iter()) {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "mass == 0 must be bit-identical"
            );
        }
    }

    /// The stored W is normalized: ‖W‖_F == 1 (up to the construction
    /// fold), and the stored norm is the authored one.
    #[test]
    fn stored_w_is_normalized() {
        let w = authored_w::<8>();
        let ov = PlasticOverlay::<8, 3>::new(&w, 1);
        let mut f2 = 0.0f32;
        for &v in ov.w_normalized() {
            f2 += v * v;
        }
        assert!((f2.sqrt() - 1.0).abs() <= 1e-6);
        let mut authored2 = 0.0f32;
        for &v in &w {
            authored2 += v * v;
        }
        assert!((ov.w_frob() - authored2.sqrt()).abs() <= 1e-6);
    }

    /// A degenerate (zero-norm) authored W refuses loud — never clamps.
    #[test]
    #[should_panic(expected = "non-zero finite Frobenius norm")]
    fn zero_norm_w_refuses() {
        PlasticOverlay::<8, 3>::new(&[0.0f32; 64], 0);
    }

    /// Fixed deterministic authored matrix (diagonal + mild coupling) — the
    /// fixture every test shares.
    fn authored_w<const D: usize>() -> Vec<f32> {
        let mut w = vec![0.0f32; D * D];
        for i in 0..D {
            w[i * D + i] = 1.0;
            if i + 1 < D {
                w[i * D + i + 1] = 0.25; // mild forward coupling
            }
        }
        w
    }
}
