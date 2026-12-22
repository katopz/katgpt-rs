//! Issue 1266 — loop-acceptance census: the loop-depth acceptance
//! instrument for looped-model speculative scheduling (the LoopMax
//! distill, riir-infer Research 054 / arXiv:2612.11533; measurement
//! half of riir-infer Research 034 §3.3's recorded one-liner).
//!
//! The looped runtime's draft-schedule knobs — draft depth `d`, draft
//! block `n`, verify depth `R` — price in closed form once the
//! acceptance behaviour is measured:
//!
//! 1. [`tv_from_logits`] — acceptance-exact **total variation** between
//!    the readout distributions of two logit vectors. In the sampled
//!    regime the per-token draft-acceptance probability is exactly
//!    `E[accept] = 1 − TV(P, Q)`; the KL depth probe
//!    ([`crate::loop_depth_probe`]) measures the DEPTH axis (exit
//!    calibration), this measures the TOKEN axis (draft scheduling) —
//!    complementary instruments, never twins.
//! 2. [`tv_curve_into`] — per-depth TV of every loop snapshot's readout
//!    against the final readout (the acceptance curve over depth).
//! 3. [`token_run_length`] — the GREEDY-regime k-gate: how many leading
//!    depths keep their readout argmax on a fixed draft token. The
//!    draft-anchored extension of [`crate::loop_depth_probe::
//!    agreement_exit`]'s semantics (that one is final-anchored and
//!    suffix-scanned; this is draft-anchored and prefix-scanned) — an
//!    extension of the same argmax-agreement notion, never a third
//!    exit-oracle copy. LoopMax's headline regime lives here: per-token
//!    greedy acceptance is the argmax-agreement indicator, and TV and
//!    argmax agreement come apart in BOTH directions (a large TV can
//!    share the argmax; a small TV can flip a near-tie), so the greedy
//!    arm never consumes the TV closed form.
//! 4. [`loop_work_speedup`] — the pinned loop-work model
//!    `S = L̄·R / (n·d + R − d)` over a measured mean accepted-run
//!    length `L̄`, and [`speedup_asymptote`] — its `S_max = R/d`
//!    asymptote. [`schedule_grid`] is the closed-form argmax over
//!    candidate `(d, n)` schedules.
//!
//! ## Work-unit reconciliation (T0b — measurement honesty)
//!
//! LoopMax's 9.9× is a paper-reported WALL-CLOCK speedup under the
//! paper's own serving posture (riir-infer R054 evidence-kind
//! discipline: paper numbers stay paper-reported). The loop-work model
//! this module implements prices LOOP WORK, whose asymptote is
//! `S_max = R/d` — for the Dory k=8 posture at draft depth d=2 that is
//! 4×. The gap between 4× loop-work asymptote and a 9.9× wall-clock
//! claim is carried by the 1-loop drafter asymmetry and the τ>B
//! extension economics (riir-infer R054 §3), not by this model. The
//! census reports the loop-work model and measured quantities; it never
//! claims "9.9× ours".
//!
//! ## Contract
//!
//! The [`crate::loop_depth_probe`] posture verbatim: pure functions over
//! caller-owned slices, f64 sequential ascending folds in a fixed order
//! (the Issue-940 determinism law), non-finite inputs propagate as NaN
//! (a diverged loop reads as diverged), outputs into caller `Vec`s that
//! are `clear()`ed and refilled (zero-alloc once warm). Feature-gated
//! opt-in behind `compute_control` — unarmed builds compile to nothing.
//! Report-only instrument: nothing here routes, halts, or serves.

use crate::loop_depth_probe::log_sum_exp;

/// Acceptance-exact total variation `TV(P, Q) = ½·Σ|p_i − q_i|` between
/// the readout distributions of two logit vectors (`P = decode(p_logits)`,
/// `Q = decode(q_logits)`).
///
/// In the sampled (temperature-1, rejection-verify) regime the per-token
/// draft-acceptance probability is exactly `1 − TV(P, Q)`; this function
/// is that identity's left side. f64 throughout: one max-shifted LSE per
/// vector, then one sequential ascending fold of the absolute
/// distribution differences (the Issue-940 pinned order). Returns NaN
/// for mismatched or empty lengths or any non-finite logit — a diverged
/// loop must read as diverged. The result is clamped into `[0, 1]`: the
/// true value is bounded there and only f64 cancellation can leave a
/// hair outside.
pub fn tv_from_logits(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    if p_logits.len() != q_logits.len() || p_logits.is_empty() {
        return f64::NAN;
    }
    let lse_p = log_sum_exp(p_logits);
    let lse_q = log_sum_exp(q_logits);
    if !lse_p.is_finite() || !lse_q.is_finite() {
        return f64::NAN;
    }
    let mut acc = 0.0f64;
    for (&a, &b) in p_logits.iter().zip(q_logits.iter()) {
        let p = (a as f64 - lse_p).exp();
        let q = (b as f64 - lse_q).exp();
        acc += (p - q).abs();
    }
    (acc * 0.5).clamp(0.0, 1.0)
}

/// Per-depth acceptance curve `out[τ] = TV(snapshot_τ, reference)` over
/// per-loop readout snapshots (`reference` is normally the final readout,
/// so `out` prices `E[accept] = 1 − out[τ]` for a depth-τ+1 draft against
/// the full-depth verifier). `out` is cleared and refilled (capacity
/// reused). A NaN anywhere lands in the curve — never silently skipped.
pub fn tv_curve_into<'a, I>(reference: &[f32], snapshots: I, out: &mut Vec<f64>)
where
    I: IntoIterator<Item = &'a [f32]>,
{
    out.clear();
    for snap in snapshots {
        out.push(tv_from_logits(reference, snap));
    }
}

/// GREEDY-regime k-gate: the number of **leading** depths whose readout
/// argmax equals `candidate` (the draft token the shallowest depth
/// produced). `0` when the first depth already disagrees or the input is
/// empty; `argmaxes.len()` when every depth agrees.
///
/// Ties between equal logits are resolved upstream by the caller's
/// first-index argmax ([`crate::loop_depth_probe`] /
/// `riir_infer::dory::spectra::argmax_of` both pin it) — this function
/// compares token indices only. The draft-anchored prefix twin of the
/// final-anchored suffix scan [`crate::loop_depth_probe::agreement_exit`]
/// performs; both consume the same argmax-agreement notion.
pub fn token_run_length(candidate: usize, argmaxes: &[usize]) -> usize {
    argmaxes.iter().take_while(|&&a| a == candidate).count()
}

/// The pinned loop-work model: `S = L̄·R / (n·d + R − d)` — the speedup
/// of a schedule drafting blocks of `n` tokens at depth `d` (mean
/// accepted run `L̄`) against the full-depth `R` per-token baseline.
///
/// NaN on any invalid input: `n == 0`, `d == 0`, `d > R`, `R == 0`, or a
/// non-finite / negative `mean_run_len`. The model caps at the
/// [`speedup_asymptote`] and never reports a wall-clock claim (see the
/// module's T0b reconciliation).
pub fn loop_work_speedup(
    mean_run_len: f64,
    draft_n: usize,
    draft_depth: usize,
    full_depth: usize,
) -> f64 {
    if draft_n == 0 || draft_depth == 0 || draft_depth > full_depth || full_depth == 0 {
        return f64::NAN;
    }
    if !mean_run_len.is_finite() || mean_run_len < 0.0 {
        return f64::NAN;
    }
    let (n, d, r) = (draft_n as f64, draft_depth as f64, full_depth as f64);
    mean_run_len * r / (n * d + r - d)
}

/// The loop-work model's asymptote `S_max = R / d` — the ceiling any
/// `(n, L̄)` schedule at draft depth `d` approaches as the mean accepted
/// run grows. NaN when `d == 0` or `d > r`.
pub fn speedup_asymptote(full_depth: usize, draft_depth: usize) -> f64 {
    if draft_depth == 0 || draft_depth > full_depth {
        return f64::NAN;
    }
    full_depth as f64 / draft_depth as f64
}

/// One candidate draft schedule: block of `n` tokens drafted at depth `d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleCandidate {
    /// Draft depth (the loop count the drafter runs per token).
    pub d: usize,
    /// Draft block length (tokens drafted per verify round).
    pub n: usize,
}

/// The grid's winning schedule, with the loop-work model's numbers beside
/// it: the predicted speedup and the `S_max = R/d` asymptote (the pick can
/// never claim more than its asymptote).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchedulePick {
    /// The winning candidate's draft depth.
    pub d: usize,
    /// The winning candidate's block length.
    pub n: usize,
    /// `S = L̄·R / (n·d + R − d)` at the winning candidate.
    pub speedup: f64,
    /// `S_max = R/d` at the winning candidate's depth.
    pub asymptote: f64,
}

/// Closed-form argmax over candidate schedules: pick the `(d, n)` whose
/// loop-work speedup is largest given the per-candidate predicted mean
/// accepted run length (`pred_run_len[i]` pairs with `candidates[i]` —
/// the caller derives them from the measured curves: the sampled arm
/// via `1 − [`tv_curve_into`]` converted to a run-length model, the
/// greedy arm via [`token_run_length`] statistics).
///
/// Ties break to the FIRST candidate in the given order (the Issue-940
/// fixed tie rule — the grid is deterministic). `None` when either input
/// is empty, the lengths mismatch, or every candidate prices NaN
/// (invalid parameters are skipped, never folded into the argmax).
pub fn schedule_grid(
    pred_run_len: &[f64],
    candidates: &[ScheduleCandidate],
    full_depth: usize,
) -> Option<SchedulePick> {
    if pred_run_len.is_empty() || pred_run_len.len() != candidates.len() {
        return None;
    }
    let mut best: Option<SchedulePick> = None;
    for (cand, &lbar) in candidates.iter().zip(pred_run_len.iter()) {
        let s = loop_work_speedup(lbar, cand.n, cand.d, full_depth);
        if !s.is_finite() {
            continue;
        }
        let better = match &best {
            None => true,
            Some(b) => s > b.speedup,
        };
        if better {
            best = Some(SchedulePick {
                d: cand.d,
                n: cand.n,
                speedup: s,
                asymptote: speedup_asymptote(full_depth, cand.d),
            });
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loop_depth_probe::log_sum_exp;
    use crate::speculative::sampling::{
        sample_from_distribution, sample_residual_distribution_into,
    };
    use katgpt_types::Rng;

    /// Softmax a logit vector to f32 probabilities (f64 math, the fixture
    /// mirror of the decode the census prices) — for the SAMPLER, which
    /// consumes f32 distributions.
    fn softmax(logits: &[f32]) -> Vec<f32> {
        let lse = log_sum_exp(logits);
        logits
            .iter()
            .map(|&v| ((v as f64 - lse).exp()) as f32)
            .collect()
    }

    /// Full-f64 softmax — for the L1/2 identity arm, where an f32
    /// round-trip of the decoded probabilities would dominate the error.
    fn softmax_f64(logits: &[f32]) -> Vec<f64> {
        let lse = log_sum_exp(logits);
        logits.iter().map(|&v| (v as f64 - lse).exp()).collect()
    }

    #[test]
    fn tv_identical_logits_is_exactly_zero() {
        let x = [0.25f32, -1.0, 3.0, 0.0];
        assert_eq!(tv_from_logits(&x, &x), 0.0);
    }

    #[test]
    fn tv_two_point_hand_computed() {
        // Logits [0, 1] decode exactly in f64 (e = exp(1)):
        // P = (1/(1+e), e/(1+e)), Q = (½, ½) → TV = (e−1)/(2(e+1)).
        let p = [0.0f32, 1.0];
        let q = [0.0f32, 0.0];
        let e = 1.0f64.exp();
        let expect = (e - 1.0) / (2.0 * (e + 1.0));
        let tv = tv_from_logits(&p, &q);
        assert!((tv - expect).abs() < 1e-12, "tv={tv} expect={expect}");
    }

    #[test]
    fn tv_symmetric_bounded_and_disjoint_support_saturates() {
        let p = [0.0f32, 1.0, 0.0];
        let q = [1.0f32, 0.0, 0.0];
        let pq = tv_from_logits(&p, &q);
        let qp = tv_from_logits(&q, &p);
        // Symmetry is by construction (the fold's terms are absolute
        // differences) — assert it exactly, not to a tolerance.
        assert_eq!(pq, qp);
        assert!((0.0..=1.0).contains(&pq));
        // Disjoint supports via finite-but-far logits (a non-finite logit
        // is NaN by the house contract — a diverged read reads diverged):
        // exp(−60) ≈ 8.8e-27 of residual overlap → TV within 1e-12 of 1.
        let a = [-60.0f32, 0.0];
        let b = [0.0, -60.0];
        assert!((tv_from_logits(&a, &b) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn tv_rejects_bad_input() {
        let x = [0.0f32, 1.0];
        assert!(tv_from_logits(&x, &[0.0]).is_nan()); // length mismatch
        assert!(tv_from_logits(&[], &[]).is_nan()); // empty
        assert!(tv_from_logits(&[f32::NAN, 0.0], &x).is_nan()); // non-finite
        assert!(tv_from_logits(&[f32::INFINITY, 0.0], &x).is_nan());
    }

    /// G1 — the L1/2 ≡ TV identity AND the acceptance simulation: the
    /// measured accept rate of rejection verification sits in a
    /// pre-registered binomial band around `1 − TV`, with the reject path
    /// continued by the SHIPPED residual sampler
    /// (`speculative::sampling::sample_residual_distribution_into` — the
    /// same primitive the d2f accept loops consume; consumed, never a
    /// test-local re-derivation).
    #[test]
    fn g1_simulated_acceptance_lands_in_binomial_band_of_1_minus_tv() {
        // Deterministic fixture logits: 16-vocab, two differently-shaped
        // readouts (a peaked one and a flatter one) at temperature 1.
        let p_logits: Vec<f32> = (0..16)
            .map(|i| ((i * 7) % 16) as f32 * 0.35 - 2.0)
            .collect();
        let q_logits: Vec<f32> = (0..16)
            .map(|i| ((i * 11 + 3) % 16) as f32 * 0.30 - 1.6)
            .collect();
        let p = softmax(&p_logits);
        let q = softmax(&q_logits);

        let tv = tv_from_logits(&p_logits, &q_logits);
        // The L1/2 ≡ TV identity, from the FULL-f64 decoded distributions
        // (an f32 round-trip here would dominate the comparison — measured
        // 6e-9 drift when the identity was first written against f32
        // probabilities).
        let pf = softmax_f64(&p_logits);
        let qf = softmax_f64(&q_logits);
        let l1: f64 = pf
            .iter()
            .zip(qf.iter())
            .map(|(&a, &b)| (a - b).abs())
            .sum::<f64>();
        assert!((tv - l1 * 0.5).abs() < 1e-12, "tv={tv} l1/2={}", l1 * 0.5);

        // Rejection-verify simulation: x ~ Q, accept iff u < P(x)/Q(x);
        // reject continues through the shipped residual sampler.
        let trials = 20_000usize;
        let mut rng = Rng::new(1266);
        let mut scratch = vec![0.0f32; p.len()];
        let mut accepted = 0usize;
        for _ in 0..trials {
            let x = sample_from_distribution(&q, &mut rng);
            let px = p[x] as f64;
            let qx = q[x] as f64;
            let u = rng.uniform() as f64;
            if u < px / qx {
                accepted += 1;
            } else {
                // The reject path's replacement token — exercised so the
                // sampler is consumed on the measured path, never assumed.
                let _ = sample_residual_distribution_into(&p, &q, &mut scratch, &mut rng);
            }
        }
        let rate = accepted as f64 / trials as f64;
        let expect = 1.0 - tv;
        // Pre-registered binomial band: ±4σ. A miss means the TV closed
        // form does not price this sampler — the instrument's own bar.
        let sigma = (expect * (1.0 - expect) / trials as f64).sqrt();
        assert!(
            (rate - expect).abs() <= 4.0 * sigma,
            "rate={rate:.4} expect={expect:.4} 4σ={:.4}",
            4.0 * sigma
        );
    }

    #[test]
    fn tv_curve_reuses_buffer_and_prices_each_depth() {
        let reference = [0.0f32, 0.0]; // decode (½, ½)
        let e = 1.0f64.exp();
        let snaps: [&[f32]; 3] = [
            &[0.0f32, 0.0],            // identical decode → TV 0
            &[0.0f32, 1.0],            // decode (1/(1+e), e/(1+e)) → TV (e−1)/(2(e+1))
            &[f32::NEG_INFINITY, 0.0], // diverged read → NaN (the contract)
        ];
        let expect_mid = (e - 1.0) / (2.0 * (e + 1.0));
        let mut out = Vec::new();
        tv_curve_into(&reference, snaps, &mut out);
        assert_eq!(out.len(), 3);
        assert_eq!(out[0], 0.0);
        assert!((out[1] - expect_mid).abs() < 1e-12);
        assert!(
            out[2].is_nan(),
            "a diverged snapshot reads NaN, never folded"
        );
        // Capacity reuse: refill shorter — never truncating.
        tv_curve_into(&reference, snaps.iter().take(2).copied(), &mut out);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn token_run_length_prefix_semantics_incl_ties() {
        assert_eq!(token_run_length(5, &[]), 0);
        assert_eq!(token_run_length(5, &[5, 5, 5]), 3);
        assert_eq!(token_run_length(5, &[5, 5, 2, 5]), 2); // stops at first disagree
        assert_eq!(token_run_length(1, &[2, 1, 1]), 0); // draft never agrees
        // The agreement_exit relationship: a profile whose tail all agrees
        // with the final argmax has agreement_exit = len − run + 1 when the
        // draft token IS the final argmax and the run is a suffix.
        let argmaxes = [3usize, 3, 7, 7, 7];
        let last = *argmaxes.last().unwrap();
        let suffix_run = token_run_length(last, &argmaxes[2..]);
        assert_eq!(suffix_run, 3);
        assert_eq!(
            crate::loop_depth_probe::agreement_exit(&argmaxes),
            Some(argmaxes.len() - suffix_run + 1)
        );
    }

    #[test]
    fn loop_work_speedup_hand_computed_and_guards() {
        // S = 3·8 / (4·2 + 8 − 2) = 24/14.
        let s = loop_work_speedup(3.0, 4, 2, 8);
        assert!((s - 24.0 / 14.0).abs() < 1e-12, "s={s}");
        // Asymptote: 8/2 = 4.
        assert_eq!(speedup_asymptote(8, 2), 4.0);
        // Guards: invalid parameters read NaN, never silently repaired.
        assert!(loop_work_speedup(3.0, 0, 2, 8).is_nan());
        assert!(loop_work_speedup(3.0, 4, 0, 8).is_nan());
        assert!(loop_work_speedup(3.0, 4, 9, 8).is_nan()); // d > R
        assert!(loop_work_speedup(3.0, 4, 2, 0).is_nan());
        assert!(loop_work_speedup(f64::NAN, 4, 2, 8).is_nan());
        assert!(loop_work_speedup(-1.0, 4, 2, 8).is_nan());
        assert!(loop_work_speedup(f64::INFINITY, 4, 2, 8).is_nan());
        assert!(speedup_asymptote(8, 0).is_nan());
        assert!(speedup_asymptote(8, 9).is_nan());
    }

    /// G1 — schedule argmax determinism ×3, tie-breaks to the first
    /// candidate, and the refusal arms (empty / misaligned / all-invalid).
    #[test]
    fn schedule_grid_deterministic_tie_to_first_and_refuses() {
        let cands = [
            ScheduleCandidate { d: 2, n: 4 },
            ScheduleCandidate { d: 4, n: 4 },
            ScheduleCandidate { d: 2, n: 8 },
        ];
        let runs = [3.0f64, 1.2, 3.0];
        let mut picks = Vec::with_capacity(3);
        for _ in 0..3 {
            picks.push(schedule_grid(&runs, &cands, 8).unwrap());
        }
        assert_eq!(picks[0], picks[1]);
        assert_eq!(picks[1], picks[2]);
        // Deterministic winner: the first of the tied-best (d2,n4 vs d2,n8
        // both price 24/14) — first-index tie rule.
        assert_eq!(picks[0].d, 2);
        assert_eq!(picks[0].n, 4);
        assert!((picks[0].speedup - 24.0 / 14.0).abs() < 1e-12);
        assert_eq!(picks[0].asymptote, 4.0);
        // Refusals.
        assert!(schedule_grid(&[], &cands, 8).is_none());
        assert!(schedule_grid(&runs[..2], &cands, 8).is_none());
        assert!(schedule_grid(&runs, &[], 8).is_none());
        // All-invalid candidates skip; nothing pickable → None.
        let bad = [
            ScheduleCandidate { d: 0, n: 4 },
            ScheduleCandidate { d: 9, n: 4 }, // d > R
        ];
        assert!(schedule_grid(&[1.0, 1.0], &bad, 8).is_none());
        // Invalid entries are skipped, valid ones still win.
        let mixed = [
            ScheduleCandidate { d: 0, n: 4 },
            ScheduleCandidate { d: 2, n: 4 },
        ];
        let pick = schedule_grid(&[1.0, 2.0], &mixed, 8).unwrap();
        assert_eq!((pick.d, pick.n), (2, 4));
    }
}
