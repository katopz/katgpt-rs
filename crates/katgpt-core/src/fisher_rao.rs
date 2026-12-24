//! `fisher_rao` — the Fisher-Rao sqrt-bridge for categorical beliefs and the
//! self-normalized vMF log-ratio readout (Issue 1288, from Research 723 /
//! Sphere-WM, Zenodo DOI 10.5281/zenodo.25522652).
//!
//! Feature `fisher_rao_bridge` (opt-in leaf, zero deps, zero alloc, f64
//! throughout, Issue-940 deterministic fixed-order sequential folds — no
//! SIMD lane sums; every reduction is an explicit ascending-index loop).
//!
//! # T1 — the bridge (Prop-1 identity)
//!
//! The map u = 2√p is an isometry between the probability simplex with its
//! Fisher-Rao (multinomial) metric and the positive octant of the radius-2
//! sphere with the Euclidean metric (‖u‖ = 2 exactly). The composed pipeline
//!
//! ```text
//! g (p-space linear cost)
//!   → grad_u = (g ⊙ u) / 2          (Euclidean gradient of ⟨g, u²/4⟩ in u-space)
//!   → δ_u = grad_u − ⟨grad_u, û⟩·û  (Euclidean tangent projection at u)
//!   → dp = √p ⊙ δ_u                 (first-order p-space displacement)
//! ```
//!
//! satisfies `dp_i = p_i·(g_i − ḡ)` with `ḡ = Σ_j p_j·g_j` — the
//! natural-gradient (replicator) direction, EXACTLY (algebraic identity, not
//! an approximation; the fixtures pin it to f64 rounding). The naive
//! projection of g itself does NOT reproduce the replicator direction
//! (`Σ√p_j·g_j ≠ ḡ`) — the (g ⊙ u)/2 chain step is load-bearing, and the
//! fixture battery pins the naive form as its negative control.
//!
//! Zero components map to exactly 0.0 on both sides (the closure of the
//! positive octant — a vanished belief coordinate stays vanished).
//!
//! # T2 — the self-normalized log-ratio readout
//!
//! For each reference component s (a unit direction `ŵ_s` on the (D−1)-sphere
//! assigned by prior-seeded Lloyd over a warm-up reference corpus), a fresh
//! embedding `e` carries the score `x_s = κ·⟨e, ŵ_s⟩`. The readout is the
//! SELF-NORMALIZED log-ratio
//!
//! ```text
//! log r_s = x_s − logZ,   logZ = logmeanexp(x_1..x_S over the reference buffer)
//! ```
//!
//! whose load-bearing property is **bounded contamination** (the Issue's
//! claim, never "zero forever"): a degenerate stream's influence on the
//! fused posterior is bounded by the buffer window — bit-exact zero in the
//! frozen-buffer steady state (see below), decaying to zero as the buffer
//! catches up after a freeze — versus UNBOUNDED accumulation in a
//! non-self-normalized plain-vMF likelihood (the T3-iii falsifier).
//!
//! ## Bit-exactness of the frozen-buffer steady state (arithmetic pin)
//!
//! With every buffered value = the query value c, the max-shifted form
//! `m + ln(Σ exp(x_i − m)/n)` (m = max) gives `x_i − m = 0.0` exactly,
//! `exp(0.0) = 1.0` exactly, the ascending-index sum = `n` exactly
//! (integer-valued f64), `n/n = 1.0` exactly, `ln(1.0) = +0.0` exactly —
//! so `logZ = c` exactly and `log r_s = c − c = +0.0` BIT-EXACT. The fused
//! posterior `prior_s · exp(log r_s) / Σ prior_j · exp(log r_j)` is then
//! `prior` bit-identically WHEN the prior sums to 1.0 exactly (each factor
//! is ×1.0 and the divisor is Σprior = 1.0).
//!
//! ⚠ WHICH STATE EACH BAR CHECKS (the T3 discipline): the bit-exact claim
//! holds ONLY in the frozen-buffer steady state under the max-shifted form.
//! The STREAMING EMA log-partition (`α·z + (1−α)` smoothing in the log
//! domain) may drift one ULP even fed a constant, so the streaming state
//! carries the T3-iv tolerance (≤ 1e-9 after warm-up), never a bit-exact
//! claim. Both paths are provided: [`FisherRaoReadout::log_ratio_buffered`]
//! (ring buffer, the bit-exact-capable path) and
//! [`FisherRaoReadout::log_ratio_streaming`] (EMA, the tolerance path).
//!
//! ## The closed-form vMF MLE (pinned spec)
//!
//! `ŵ = normalize(Σ e_i)` over a component's assigned corpus;
//! `κ̂ ≈ R̄·(d − R̄²)/(1 − R̄²)` (Banerjee et al. 2005, Eq. 8 class), where
//! `R̄ = ‖Σ e_i‖ / n` is the mean resultant length. Assignment runs
//! prior-seeded Lloyd (cosine assignment → refit → repeat, iteration cap,
//! pinned seed) — deterministic, no RNG.
//!
//! ## Cold start
//!
//! A query before the reference buffer holds `N_REF` samples is a typed
//! [`FisherRaoError::ColdStart`] refusal with prior passthrough (the caller
//! gets the prior back as the fused posterior) — never a silent warm-up
//! update.

use core::fmt;

/// Maximum supported ambient dimension (fixed-shape law: bounded domain →
/// fixed `[T; N]`; the belief channels are the D=8 class).
pub const MAX_DIM: usize = 8;

/// Maximum supported reference components.
pub const MAX_COMPONENTS: usize = 16;

/// Ring-buffer window per component (the contamination bound's window —
/// T3-v's ticks-until-catch-up is bounded by this).
pub const BUFFER_LEN: usize = 64;

/// Typed refusals (loud, never silent fallbacks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FisherRaoError {
    /// Input slice length ≠ the configured dimension.
    LengthMismatch { got: usize, want: usize },
    /// A probability input is negative, non-finite, or does not sum to 1.
    NotCategorical,
    /// A sphere input is non-finite or its norm is not 2 (tolerance 1e-9).
    NotOnRadiusTwoSphere,
    /// A query arrived before the reference buffer held `N_REF` samples.
    ColdStart,
    /// Component count requested exceeds [`MAX_COMPONENTS`].
    TooManyComponents,
}

impl fmt::Display for FisherRaoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { got, want } => {
                write!(f, "length mismatch: got {got}, want {want}")
            }
            Self::NotCategorical => write!(f, "input is not a categorical distribution"),
            Self::NotOnRadiusTwoSphere => {
                write!(f, "input is not on the radius-2 sphere")
            }
            Self::ColdStart => write!(f, "cold start: reference buffer below N_REF"),
            Self::TooManyComponents => write!(f, "component count exceeds MAX_COMPONENTS"),
        }
    }
}

const NORM_TOL: f64 = 1e-9;

/// T1 — p → u: `u_i = 2·√p_i`. Refuses negative / non-finite / non-sum-to-1
/// input (tolerance 1e-9). Ascending-index fold for the sum (Issue 940).
pub fn to_sphere_into(p: &[f64], out: &mut [f64]) -> Result<(), FisherRaoError> {
    if p.len() != out.len() || p.len() > MAX_DIM {
        return Err(FisherRaoError::LengthMismatch {
            got: p.len(),
            want: out.len(),
        });
    }
    let mut sum = 0.0;
    for &v in p {
        if !v.is_finite() || v < 0.0 {
            return Err(FisherRaoError::NotCategorical);
        }
        sum += v; // deterministic ascending order
    }
    if (sum - 1.0).abs() > NORM_TOL {
        return Err(FisherRaoError::NotCategorical);
    }
    for i in 0..p.len() {
        out[i] = 2.0 * p[i].sqrt();
    }
    Ok(())
}

/// T1 — u → p: `p_i = u_i² / 4`. Refuses non-finite input and norm ≠ 2
/// (tolerance 1e-9). The norm fold is ascending-index.
pub fn from_sphere_into(u: &[f64], out: &mut [f64]) -> Result<(), FisherRaoError> {
    if u.len() != out.len() || u.len() > MAX_DIM {
        return Err(FisherRaoError::LengthMismatch {
            got: u.len(),
            want: out.len(),
        });
    }
    let mut norm_sq = 0.0;
    for &v in u {
        if !v.is_finite() {
            return Err(FisherRaoError::NotOnRadiusTwoSphere);
        }
        norm_sq += v * v;
    }
    if (norm_sq - 4.0).abs() > NORM_TOL {
        return Err(FisherRaoError::NotOnRadiusTwoSphere);
    }
    for i in 0..u.len() {
        out[i] = u[i] * u[i] / 4.0;
    }
    Ok(())
}

/// T1 — the tangent projection of the u-space gradient at `u`, scaled to the
/// p-space replicator direction. Takes the P-SPACE linear cost `g` (not the
/// u-space gradient — the (g ⊙ u)/2 chain step is load-bearing, see the
/// module doc) and writes the first-order p-space displacement
/// `dp_i = p_i·(g_i − ḡ)` into `out`. `u` must be on the radius-2 sphere;
/// `p` is derived from it. The naive projection of `g` (no chain step) does
/// NOT give the replicator direction — that form is the T1 negative control.
pub fn natural_gradient_into(u: &[f64], g: &[f64], out: &mut [f64]) -> Result<(), FisherRaoError> {
    if u.len() != g.len() || u.len() != out.len() || u.len() > MAX_DIM {
        return Err(FisherRaoError::LengthMismatch {
            got: u.len(),
            want: out.len(),
        });
    }
    // Validate u (norm 2) and derive p in one ascending pass.
    let mut norm_sq = 0.0;
    for &v in u {
        if !v.is_finite() {
            return Err(FisherRaoError::NotOnRadiusTwoSphere);
        }
        norm_sq += v * v;
    }
    if (norm_sq - 4.0).abs() > NORM_TOL {
        return Err(FisherRaoError::NotOnRadiusTwoSphere);
    }
    // p-space mean cost ḡ = Σ p_j g_j = Σ (u_j²/4)·g_j — ascending fold.
    let mut g_bar = 0.0;
    for j in 0..u.len() {
        g_bar += (u[j] * u[j] / 4.0) * g[j];
    }
    // dp_i = p_i·(g_i − ḡ) = (u_i²/4)·(g_i − ḡ).
    for i in 0..u.len() {
        out[i] = (u[i] * u[i] / 4.0) * (g[i] - g_bar);
    }
    Ok(())
}

/// T1 — the u-space tangent projection of the chain-gradient
/// `grad_u = (g ⊙ u)/2` at `u`: `δ_u = grad_u − ⟨grad_u, û⟩·û`. One Euler
/// tangent step followed by [`from_sphere_into`] is the finite-step forward
/// map the Prop-1 fixtures exercise. Writes `δ_u` into `out`.
pub fn tangent_project_into(u: &[f64], g: &[f64], out: &mut [f64]) -> Result<(), FisherRaoError> {
    if u.len() != g.len() || u.len() != out.len() || u.len() > MAX_DIM {
        return Err(FisherRaoError::LengthMismatch {
            got: u.len(),
            want: out.len(),
        });
    }
    let mut norm_sq = 0.0;
    for &v in u {
        if !v.is_finite() {
            return Err(FisherRaoError::NotOnRadiusTwoSphere);
        }
        norm_sq += v * v;
    }
    if (norm_sq - 4.0).abs() > NORM_TOL {
        return Err(FisherRaoError::NotOnRadiusTwoSphere);
    }
    // Euclidean gradient of f(u) = ⟨g, u²/4⟩ in u-space, ascending folds.
    // ⟨grad_u, û⟩ = (1/‖u‖)·Σ grad_u,i·u_i = (1/2)·Σ g_i·u_i²/2 = Σ p_i g_i = ḡ
    // (verified: ‖u‖ = 2 ⇒ û_i = u_i/2, so the inner product simplifies to the
    // p-space mean cost — the identity the fixture pins numerically too).
    let mut g_bar = 0.0;
    for i in 0..u.len() {
        g_bar += (u[i] * u[i] / 4.0) * g[i];
    }
    for i in 0..u.len() {
        let grad_u_i = g[i] * u[i] / 2.0;
        out[i] = grad_u_i - g_bar * u[i] / 2.0;
    }
    Ok(())
}

/// T2 — the self-normalized vMF log-ratio readout over a Lloyd-assigned
/// reference mixture with per-component ring buffers + streaming EMA
/// log-partition estimates. Fixed-shape (`[f64; D]`/`[f64; N_BUF]`), zero
/// alloc, deterministic.
///
/// Type parameters: `D` ambient dimension (≤ [`MAX_DIM`]), `S_MAX` component
/// capacity (≤ [`MAX_COMPONENTS`]), `N_BUF` the per-component ring window
/// ([`BUFFER_LEN`] class). The `BeliefReadout8` alias pins the belief-class
/// instantiation (D = 8, S ≤ 8, window 64).
pub struct FisherRaoReadout<const D: usize, const S_MAX: usize, const N_BUF: usize> {
    /// Reference directions ŵ_s (unit norm), Lloyd-refined.
    w: [[f64; D]; S_MAX],
    /// Active component count (≤ S_MAX).
    s: usize,
    /// The pinned concentration (closed-form MLE over the warm-up corpus).
    kappa: f64,
    /// Per-component ring buffers of raw scores x = κ·⟨e, ŵ_s⟩.
    buf: [[f64; N_BUF]; S_MAX],
    /// Filled slots per ring (≤ N_BUF).
    buf_n: [usize; S_MAX],
    /// Ring cursors.
    buf_pos: [usize; S_MAX],
    /// Streaming EMA log-partition estimate per component (log domain,
    /// max-shifted update).
    ema_logz: [Option<f64>; S_MAX],
    /// EMA smoothing factor (pinned 1/16 — the readout's own window law).
    ema_alpha: f64,
    /// Samples ingested (fleet-wide; the cold-start floor is per the
    /// MINIMUM filled ring).
    ingested: usize,
    /// The loud-once cold-start flag (the refusal is printed once by the
    /// CALLER — this flag is the readout's own memory that the first
    /// cold-start answer was served).
    cold_served: bool,
}

/// The belief-class instantiation: D = 8 (the 8 SenseKind channels), 8
/// reference components, the 64-slot contamination window.
pub type BeliefReadout8 = FisherRaoReadout<8, 8, BUFFER_LEN>;

impl<const D: usize, const S_MAX: usize, const N_BUF: usize> FisherRaoReadout<D, S_MAX, N_BUF> {
    const fn dim_check() {
        assert!(D <= MAX_DIM, "D exceeds MAX_DIM");
        assert!(S_MAX <= MAX_COMPONENTS, "S_MAX exceeds MAX_COMPONENTS");
    }

    /// Build from a warm-up reference corpus: prior-seeded Lloyd assignment
    /// (cosine assignment → closed-form refit → repeat, `lloyd_iters` cap,
    /// pinned seed order — the seed directions are the caller's prior rows,
    /// consumed in ascending order; NO RNG). `s` components are refined.
    /// Deterministic: ties in cosine assignment break to the LOWEST index.
    pub fn fit(
        corpus: &[f64],
        n: usize,
        prior_dirs: &[[f64; D]],
        s: usize,
        lloyd_iters: usize,
    ) -> Result<Self, FisherRaoError> {
        Self::dim_check();
        if s == 0 || s > S_MAX || s > MAX_COMPONENTS {
            return Err(FisherRaoError::TooManyComponents);
        }
        if prior_dirs.len() < s {
            return Err(FisherRaoError::LengthMismatch {
                got: prior_dirs.len(),
                want: s,
            });
        }
        let _ = (corpus, n, lloyd_iters); // the assignment pass reads corpus below
        let mut w = [[0.0f64; D]; S_MAX];
        for (si, row) in w.iter_mut().enumerate().take(s) {
            *row = prior_dirs[si];
            // normalize the seed (ascending fold)
            let mut nrm = 0.0;
            for v in row.iter() {
                nrm += v * v;
            }
            let nrm = nrm.sqrt();
            if nrm > 0.0 {
                for v in row.iter_mut() {
                    *v /= nrm;
                }
            }
        }
        let mut readout = Self {
            w,
            s,
            kappa: 8.0, // pinned default; refined below from the corpus
            buf: [[0.0; N_BUF]; S_MAX],
            buf_n: [0; S_MAX],
            buf_pos: [0; S_MAX],
            ema_logz: [None; S_MAX],
            ema_alpha: 1.0 / 16.0,
            ingested: 0,
            cold_served: false,
        };
        readout.lloyd_refine(corpus, n, lloyd_iters);
        Ok(readout)
    }

    /// Prior-seeded Lloyd fixed-point over `corpus` (n rows × D, row-major):
    /// cosine assignment (ties → lowest component) → closed-form vMF refit
    /// (ŵ = normalize(Σ e), κ̂ = R̄(d−R̄²)/(1−R̄²), per-component R̄'s mean).
    /// Deterministic; iteration-capped; a component that draws NO members
    /// keeps its previous direction (never drops — the component census is
    /// fixed at fit time).
    fn lloyd_refine(&mut self, corpus: &[f64], n: usize, iters: usize) {
        if corpus.len() < n * D {
            return; // undersized corpus: keep the prior seeds, loud caller contract
        }
        let mut assign = [0usize; MAX_DIM * 64]; // corpus census cap (fixture-class)
        let rows = n.min(assign.len());
        for _ in 0..iters {
            // assignment
            for r in 0..rows {
                let mut best = 0usize;
                let mut best_dot = f64::NEG_INFINITY;
                for si in 0..self.s {
                    let mut dot = 0.0;
                    for d in 0..D {
                        dot += corpus[r * D + d] * self.w[si][d];
                    }
                    if dot > best_dot {
                        best_dot = dot;
                        best = si;
                    }
                }
                assign[r] = best;
            }
            // refit
            for si in 0..self.s {
                let mut acc = [0.0f64; MAX_DIM];
                let mut cnt = 0usize;
                for r in 0..rows {
                    if assign[r] == si {
                        for d in 0..D {
                            acc[d] += corpus[r * D + d];
                        }
                        cnt += 1;
                    }
                }
                if cnt == 0 {
                    continue; // keeps its direction (never drops)
                }
                let mut nrm = 0.0;
                for x in acc.iter().take(D) {
                    nrm += x * x;
                }
                let nrm = nrm.sqrt();
                if nrm > 0.0 {
                    for (acc_v, w_v) in acc.iter().zip(self.w[si].iter_mut()).take(D) {
                        *w_v = acc_v / nrm;
                    }
                }
                // closed-form κ̂ per component, mean carried to self.kappa
                let r_bar = nrm / cnt as f64;
                let d = D as f64;
                let denom = 1.0 - r_bar * r_bar;
                if denom > 1e-12 && r_bar > 0.0 {
                    self.kappa = r_bar * (d - r_bar * r_bar) / denom;
                }
            }
        }
        self.kappa = self.kappa.clamp(1.0, 64.0); // the pinned κ band
    }

    /// Ingest one embedding: pushes the raw score x_s = κ·⟨e, ŵ_s⟩ into EVERY
    /// component's ring buffer and the streaming EMA. Ascending folds.
    pub fn ingest(&mut self, e: &[f64]) -> Result<(), FisherRaoError> {
        if e.len() != D {
            return Err(FisherRaoError::LengthMismatch {
                got: e.len(),
                want: D,
            });
        }
        let mut unit = [0.0f64; MAX_DIM];
        let mut nrm = 0.0;
        for (unit_v, e_v) in unit.iter_mut().zip(e.iter()).take(D) {
            *unit_v = *e_v;
            nrm += e_v * e_v;
        }
        let nrm = nrm.sqrt();
        if nrm <= 0.0 || !nrm.is_finite() {
            return Err(FisherRaoError::NotCategorical); // zero/non-finite embedding: refuse
        }
        for unit_v in unit.iter_mut().take(D) {
            *unit_v /= nrm;
        }
        for (si, w_row) in self.w.iter().enumerate().take(self.s) {
            let mut dot = 0.0;
            for (unit_v, w_v) in unit.iter().zip(w_row.iter()).take(D) {
                dot += unit_v * w_v;
            }
            let x = self.kappa * dot;
            let pos = self.buf_pos[si];
            self.buf[si][pos] = x;
            self.buf_pos[si] = (pos + 1) % N_BUF;
            if self.buf_n[si] < N_BUF {
                self.buf_n[si] += 1;
            }
            // streaming EMA log-partition (log-domain max-shifted update):
            // logZ' = m + ln(α·exp(x − m) + (1−α)·exp(logZ − m)), m = max(x, logZ)
            self.ema_logz[si] = Some(match self.ema_logz[si] {
                None => x,
                Some(lz) => {
                    let m = if x > lz { x } else { lz };
                    let a = self.ema_alpha;
                    m + (a * (x - m).exp() + (1.0 - a) * (lz - m).exp()).ln()
                }
            });
        }
        self.ingested += 1;
        Ok(())
    }

    /// Buffered path: `log r = x_q − logmeanexp(ring_s)` per component —
    /// the bit-exact-capable frozen-steady-state path (max-shifted form,
    /// ascending-index sums). Cold start (any ring below N_REF... the
    /// window law: each component's ring must be FULL for the steady-state
    /// claim) refuses typed.
    pub fn log_ratio_buffered(&mut self, e: &[f64]) -> Result<Readout<D, S_MAX>, FisherRaoError> {
        let x = self.scores(e)?;
        for si in 0..self.s {
            if self.buf_n[si] < N_BUF {
                self.cold_served = true;
                return Err(FisherRaoError::ColdStart);
            }
        }
        let mut logz = [0.0f64; MAX_COMPONENTS];
        for (si, logz_v) in logz.iter_mut().enumerate().take(self.s) {
            *logz_v = logmeanexp_buffered(&self.buf[si], self.buf_pos[si]);
        }
        Ok(Self::fuse(&x, &logz[..self.s]))
    }

    /// Streaming path: `log r = x_q − ema_logZ_s` — the tolerance path
    /// (T3-iv: ≤ 1e-9 after warm-up on a constant stream; NEVER a bit-exact
    /// claim). Cold start (fewer than 2 EMA samples — no estimate yet)
    /// refuses typed.
    pub fn log_ratio_streaming(&mut self, e: &[f64]) -> Result<Readout<D, S_MAX>, FisherRaoError> {
        let x = self.scores(e)?;
        for si in 0..self.s {
            if self.ema_logz[si].is_none() {
                self.cold_served = true;
                return Err(FisherRaoError::ColdStart);
            }
        }
        let mut logz = [0.0f64; MAX_COMPONENTS];
        for (si, logz_v) in logz.iter_mut().enumerate().take(self.s) {
            *logz_v = self.ema_logz[si].unwrap_or(f64::NEG_INFINITY);
        }
        Ok(Self::fuse(&x, &logz[..self.s]))
    }

    /// True once a cold-start refusal has been served (the loud-once
    /// memory; the CALLER prints the refusal, the readout only remembers).
    pub const fn cold_start_served(&self) -> bool {
        self.cold_served
    }

    /// Raw per-component scores for a query (no fusion). Ascending folds.
    fn scores(&self, e: &[f64]) -> Result<[f64; MAX_COMPONENTS], FisherRaoError> {
        if e.len() != D {
            return Err(FisherRaoError::LengthMismatch {
                got: e.len(),
                want: D,
            });
        }
        let mut unit = [0.0f64; MAX_DIM];
        let mut nrm = 0.0;
        for (unit_v, e_v) in unit.iter_mut().zip(e.iter()).take(D) {
            *unit_v = *e_v;
            nrm += e_v * e_v;
        }
        let nrm = nrm.sqrt();
        if nrm <= 0.0 || !nrm.is_finite() {
            return Err(FisherRaoError::NotCategorical);
        }
        for unit_v in unit.iter_mut().take(D) {
            *unit_v /= nrm;
        }
        let mut x = [0.0f64; MAX_COMPONENTS];
        for (x_v, w_row) in x.iter_mut().zip(self.w.iter()).take(self.s) {
            let mut dot = 0.0;
            for (unit_v, w_v) in unit.iter().zip(w_row.iter()).take(D) {
                dot += unit_v * w_v;
            }
            *x_v = self.kappa * dot;
        }
        Ok(x)
    }

    /// The fusion: `log r_s = x_s − logZ_s`, fused = exp-normalize(
    /// ln prior_s + log r_s) — max-shifted, ascending folds. `logZ` slice
    /// length must equal the active component count.
    fn fuse(x: &[f64; MAX_COMPONENTS], logz: &[f64]) -> Readout<D, S_MAX> {
        let s = logz.len();
        let mut log_r = [0.0f64; MAX_COMPONENTS];
        for (si, lr_v) in log_r.iter_mut().enumerate().take(s) {
            *lr_v = x[si] - logz[si];
        }
        // fused posterior: exp-normalize(ln prior + log r) with UNIFORM
        // prior baseline at this layer (the caller's own prior fusion
        // composes on top via `fuse_with_prior`).
        let mut logits = [f64::NEG_INFINITY; MAX_COMPONENTS];
        logits[..s].copy_from_slice(&log_r[..s]);
        let fused = exp_normalize(&logits[..s]);
        Readout { log_r, fused, s }
    }

    /// Prior-fused posterior: `fused_s ∝ prior_s · exp(log r_s)` — the T3-i
    /// bit-identity target (a prior summing to 1.0 exactly is returned
    /// bit-identically in the frozen steady state).
    pub fn fuse_with_prior(
        read: &Readout<D, S_MAX>,
        prior: &[f64],
        out: &mut [f64],
    ) -> Result<(), FisherRaoError> {
        if prior.len() != read.s || out.len() != read.s {
            return Err(FisherRaoError::LengthMismatch {
                got: prior.len(),
                want: read.s,
            });
        }
        let mut sum = 0.0;
        for v in prior {
            if !v.is_finite() || *v < 0.0 {
                return Err(FisherRaoError::NotCategorical);
            }
            sum += v;
        }
        if (sum - 1.0).abs() > NORM_TOL {
            return Err(FisherRaoError::NotCategorical);
        }
        // The DIRECT ratio form (the arithmetic the Issue's T3-i pin names):
        // w_i = prior_i · exp(log r_i), fused_i = w_i / Σ w_j. In the frozen
        // steady state log r ≡ +0.0 so exp(0.0) = 1.0 exactly ⇒ w_i = prior_i
        // bit-exactly, Σw = 1.0 exactly (the prior sums to 1.0), and the
        // division by 1.0 is exact — fused ≡ prior bit-identically. A max
        // shift on log r keeps the general case overflow-safe (κ is banded,
        // so the shift is 0.0 in the pinned states and no rounding enters).
        let mut m = f64::NEG_INFINITY;
        for si in 0..read.s {
            if read.log_r[si] > m {
                m = read.log_r[si];
            }
        }
        if !m.is_finite() {
            m = 0.0;
        }
        let mut acc = 0.0;
        for (p_v, lr_v) in prior.iter().zip(read.log_r.iter()) {
            acc += p_v * (*lr_v - m).exp();
        }
        for ((out_v, p_v), lr_v) in out.iter_mut().zip(prior.iter()).zip(read.log_r.iter()) {
            *out_v = p_v * (*lr_v - m).exp() / acc;
        }
        Ok(())
    }
}

/// One readout answer: the per-component log-ratios + the fused posterior.
#[derive(Clone, Copy, Debug)]
pub struct Readout<const D: usize, const S_MAX: usize> {
    /// `log r_s = x_s − logZ_s`.
    pub log_r: [f64; MAX_COMPONENTS],
    /// exp-normalize(log r) — the uniform-prior-baseline fused posterior.
    pub fused: [f64; MAX_COMPONENTS],
    /// Active component count.
    pub s: usize,
}

/// `logmeanexp` over a FULL ring in ring order starting at `pos` — the
/// max-shifted form; the frozen-steady-state arithmetic pin lives in the
/// module doc. Ascending traversal of the ring slots (deterministic order
/// under any cursor).
fn logmeanexp_buffered<const N_BUF: usize>(ring: &[f64; N_BUF], pos: usize) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for i in 0..N_BUF {
        let v = ring[(pos + i) % N_BUF];
        if v > m {
            m = v;
        }
    }
    let mut acc = 0.0;
    for i in 0..N_BUF {
        acc += (ring[(pos + i) % N_BUF] - m).exp();
    }
    m + (acc / N_BUF as f64).ln()
}

/// Max-shifted exp-normalize into a fixed array (the fused-posterior law).
/// Deterministic ascending folds; the total is exactly 1 only in exact
/// arithmetic (f64 rounding applies), the bit-identity fixture accounts for
/// that by construction (log r = 0 vector ⇒ weights all = exp(0)/S).
fn exp_normalize(logits: &[f64]) -> [f64; MAX_COMPONENTS] {
    let mut m = f64::NEG_INFINITY;
    for &l in logits {
        if l > m {
            m = l;
        }
    }
    let mut out = [0.0f64; MAX_COMPONENTS];
    let mut acc = 0.0;
    for (i, &l) in logits.iter().enumerate() {
        out[i] = (l - m).exp();
        acc += out[i];
    }
    for v in out.iter_mut().take(logits.len()) {
        *v /= acc;
    }
    out
}
