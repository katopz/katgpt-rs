//! Issue 1257 T2 — PlasticOverlay G1 correctness fixtures.
//!
//! (a) **Recombination identity** (the REAL G1 evidence): `apply_into`'s
//!     output matches an f64 batch weighted reference computed straight from
//!     the observation stream — `normalize(W + arm·α·P̃_ref)` — to ≤ 1e-5 on
//!     a fixed correlated stream (sequential-fold law, Issue 940).
//! (b) **Boundedness = regression pin, NOT G1 evidence** (round-1 fix): the
//!     armed dose norm is `arm·β·‖W‖_F` up to the ε denominator — equality
//!     asserted ≤ 2e-6 on a developed stream (‖P̃‖ ≫ ε).
//! (c) **Centered-vs-raw measurement arm**: both forms recomputed against
//!     their own batch references; on a non-zero-mean stream the raw form is
//!     mean-dominated (measurably larger) — recorded, per-consumer choice.
//! (d) **Arming ramp**: monotone in mass, no jumps, near-full only at
//!     convergence; `arm → 0` (cold bank) reduces continuously to the stored
//!     normalized W (no hard cutoff; the `mass == 0` state is BITWISE the
//!     stored W — pinned in the module tests, replayed here end-to-end).

use katgpt_types::plastic_overlay::{ARMING_FLOOR, ARMING_WIDTH, DOSE_BETA, PlasticOverlay};
use katgpt_types::sync_bank::{SYNC_BANK_LADDER, SyncBank};

/// The Stream twin of sync_bank.rs's fixture RNG (SplitMix64 → uniform) —
/// the same fixed stream family, seeded differently here so the fixtures are
/// independent of the sibling's.
struct Stream {
    s: u64,
}

impl Stream {
    fn new(seed: u64) -> Self {
        Self { s: seed }
    }
    fn u(&mut self, lo: f32, hi: f32) -> f32 {
        // SplitMix64 finalizer (the house fixture RNG, sync_bank.rs twin).
        self.s = self.s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let unit = (z >> 40) as f32 / (1u64 << 24) as f32;
        lo + unit * (hi - lo)
    }
}

/// A fixed correlated stream with NON-ZERO means (so the centered-vs-raw arm
/// has something to measure): dim 0 is a latent, dims 1/2 are positively /
/// negatively coupled to it, the rest independent — values kept inside
/// [0.05, 0.95] (the covariance-bound domain).
fn fixed_stream(n: usize) -> Vec<[f32; 8]> {
    let mut st = Stream::new(0x1257_9E37_79B9_7F4A);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let a = st.u(0.1, 0.9);
        let mut row = [0.0f32; 8];
        row[0] = a;
        row[1] = (0.15 + (a - 0.5) * 0.5).clamp(0.05, 0.95);
        row[2] = (0.85 - (a - 0.5) * 0.5).clamp(0.05, 0.95);
        for v in row[3..8].iter_mut() {
            *v = st.u(0.1, 0.9);
        }
        out.push(row);
    }
    out
}

/// A deterministic authored transition with non-zero norm (diagonal + mild
/// coupling) — the same shape the module tests pin.
fn authored_w() -> Vec<f32> {
    let mut w = vec![0.0f32; 64];
    for i in 0..8 {
        w[i * 8 + i] = 1.0;
        if i + 1 < 8 {
            w[i * 8 + i + 1] = 0.25;
        }
    }
    w
}

/// f64 batch reference: the λ-weighted second moment of bank `k` over the
/// stream, exactly the retention form `S ← λS + zz`, `m ← λm + z`,
/// `mass ← λ·mass + 1` reproduces — centered or raw, returned FULL D×D
/// symmetric.
fn batch_reference(stream: &[[f32; 8]], k: usize, centered: bool) -> ([f32; 64], f64) {
    let lam = (1.0 - SYNC_BANK_LADDER[k]) as f64;
    let mut s = [[0.0f64; 8]; 8];
    let mut m = [0.0f64; 8];
    let mut mass = 0.0f64;
    for row in stream {
        for i in 0..8 {
            for j in 0..8 {
                s[i][j] = s[i][j] * lam + row[i] as f64 * row[j] as f64;
            }
            m[i] = m[i] * lam + row[i] as f64;
        }
        mass = mass * lam + 1.0;
    }
    let mut out = [0.0f32; 64];
    let mi = m.map(|v| v / mass);
    for i in 0..8 {
        for j in 0..8 {
            let raw = s[i][j] / mass;
            let c = if centered { raw - mi[i] * mi[j] } else { raw };
            out[i * 8 + j] = c as f32;
        }
    }
    // ‖P̃‖_F in f64 (the dose denominator's reference value).
    let pf = out
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    (out, pf)
}

/// The f64 reference apply: normalize_f64(W + arm·α·P̃) with α the paper's
/// form over the ORIGINAL authored norm — then cast per entry. The G1
/// comparator.
fn reference_apply(w_authored: &[f32], p_ref: &[f32; 64], p_frob_f64: f64, arm: f32) -> Vec<f32> {
    let wf: f64 = w_authored
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    let alpha = DOSE_BETA as f64 * wf / (p_frob_f64 + 1e-6);
    let dose = arm as f64 * alpha;
    // W entry = authored/‖W‖ (the stored form), recomputed here in f64.
    let mut gf2 = 0.0f64;
    let mut g = vec![0.0f64; 64];
    for idx in 0..64 {
        let v = w_authored[idx] as f64 / wf + dose * p_ref[idx] as f64;
        g[idx] = v;
        gf2 += v * v;
    }
    let inv = 1.0 / gf2.sqrt();
    g.iter().map(|&v| (v * inv) as f32).collect()
}

/// (a) THE recombination identity — both centered and raw forms, all three
/// banks, one 256-tick stream: every entry ≤ 1e-5 against the f64 batch
/// reference.
#[test]
fn g1_recombination_identity_matches_batch_reference() {
    let stream = fixed_stream(256);
    let w = authored_w();
    let mut bank = SyncBank::<8, 3>::new(SYNC_BANK_LADDER);
    for row in &stream {
        bank.observe(row);
    }
    let _ov = PlasticOverlay::<8, 3>::new(&w, 0);
    let mut p = vec![0.0f32; 64];
    let mut g = vec![0.0f32; 64];

    for centered in [true, false] {
        for k in 0..3 {
            // Rebuild the overlay pinned to bank k (v1: one bank per
            // overlay — no mix).
            let ov_k = PlasticOverlay::<8, 3>::new(&w, k);
            let applied = ov_k.apply_into(&bank, &mut p, &mut g, centered);
            let (p_ref, p_frob) = batch_reference(&stream, k, centered);
            let g_ref = reference_apply(&w, &p_ref, p_frob, applied.arm);
            for idx in 0..64 {
                let d = (g[idx] - g_ref[idx]).abs();
                assert!(
                    d <= 1e-5,
                    "bank {k} centered={centered} [{idx}]: {d} = {} vs {}",
                    g[idx],
                    g_ref[idx]
                );
            }
        }
    }
}

/// (b) The boundedness REGRESSION PIN (not G1 evidence — round-1 fix). The
/// construction identity: `dose_norm = arm·β·‖W‖_F·‖P̃‖/(‖P̃‖+ε)` — asserted
/// EXACTLY (≤ 1e-6, float rounding only; ‖P̃‖ is read back from the `P̃`
/// buffer `apply_into` leaves behind). And the cap half: the dose can never
/// EXCEED `arm·β·‖W‖_F` (the ε denominator only shrinks it) — asserted with
/// float headroom.
#[test]
fn boundedness_dose_norm_equals_arm_beta_w_norm() {
    let stream = fixed_stream(512); // developed: mass → 1/d
    let w = authored_w();
    let wf: f32 = w.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let mut bank = SyncBank::<8, 3>::new(SYNC_BANK_LADDER);
    for row in &stream {
        bank.observe(row);
    }
    let ov = PlasticOverlay::<8, 3>::new(&w, 2); // the slow bank — biggest ‖P̃‖
    let mut p = vec![0.0f32; 64];
    let mut g = vec![0.0f32; 64];
    let applied = ov.apply_into(&bank, &mut p, &mut g, true);

    // ‖P̃‖ from the buffer the apply leaves behind.
    let p_frob = p.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let exact = applied.arm * DOSE_BETA * wf * p_frob / (p_frob + 1e-6);
    assert!(
        (applied.dose_norm - exact).abs() <= 1e-6,
        "dose_norm {} vs construction identity {}",
        applied.dose_norm,
        exact
    );
    // The cap: never above arm·β·‖W‖_F beyond float noise.
    let cap = applied.arm * DOSE_BETA * wf;
    assert!(
        applied.dose_norm <= cap * (1.0 + 1e-4),
        "dose_norm {} exceeds the cap {}",
        applied.dose_norm,
        cap
    );
    // And the arm is materially armed on a developed stream (u ≈ 1).
    assert!(
        applied.arm > 0.9,
        "developed bank arm {} should be > 0.9",
        applied.arm
    );
}

/// (c) Centered-vs-raw: BOTH forms match their own batch references (covered
/// by the identity test) — here we pin the recorded MEASUREMENT: on a
/// non-zero-mean stream the raw form is mean-dominated (larger slab norm —
/// the rank-1 bias the issue warns about), so the choice is visible, never
/// silent.
#[test]
fn centered_vs_raw_raw_form_is_mean_dominated() {
    let stream = fixed_stream(256);
    let w = authored_w();
    let mut bank = SyncBank::<8, 3>::new(SYNC_BANK_LADDER);
    for row in &stream {
        bank.observe(row);
    }
    let ov = PlasticOverlay::<8, 3>::new(&w, 1);
    let mut p = vec![0.0f32; 64];
    let mut g = vec![0.0f32; 64];
    let mut slab_norm = |centered: bool| {
        ov.apply_into(&bank, &mut p, &mut g, centered);
        p.iter().map(|&v| v * v).sum::<f32>().sqrt()
    };
    let raw = slab_norm(false);
    let centered = slab_norm(true);
    assert!(
        raw > centered * 1.5,
        "raw ‖P̃‖ {raw} should be mean-dominated over centered {centered} on a non-zero-mean stream"
    );
}

/// (d) The arming ramp: monotone increasing in the number of observations,
/// no jumps; one observation on the fastest bank reads σ((0.25−0.5)/0.125);
/// convergence approaches (never reaches) 1; and the fresh-bank output is
/// BITWISE the stored normalized W (the exact state) while a 1-tick bank's
/// perturbation is small — continuous, no hard cutoff.
#[test]
fn arming_ramp_monotone_and_continuous() {
    let stream = fixed_stream(256);
    let w = authored_w();
    let mut bank = SyncBank::<8, 3>::new(SYNC_BANK_LADDER);
    let ov = PlasticOverlay::<8, 3>::new(&w, 0);
    let mut p = vec![0.0f32; 64];
    let mut g = vec![0.0f32; 64];

    // Expected one-tick arm on bank 0 (d = 0.25): σ(−2).
    let expect_one = 1.0 / (1.0 + (2.0f32.exp()));
    let mut prev = 0.0f32;
    let mut last = 0.0f32;
    for (t, row) in stream.iter().enumerate() {
        bank.observe(row);
        let applied = ov.apply_into(&bank, &mut p, &mut g, true);
        let a = applied.arm;
        if t == 0 {
            // u = mass·d = 1·0.25 after ONE observation.
            assert!(
                (a - expect_one).abs() <= 1e-5,
                "one-tick arm {a} vs σ(−2) {expect_one}"
            );
            // Continuity: one tick perturbs the stored W only a little —
            // the max entry delta is small (no hard cutoff).
            let max_delta = g
                .iter()
                .zip(ov.w_normalized().iter())
                .map(|(gv, wv)| (gv - wv).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_delta < 0.1,
                "one-tick perturbation {max_delta} too large"
            );
        }
        assert!(a >= prev - 1e-6, "arm must be non-decreasing: {a} < {prev}");
        assert!(a < 1.0, "σ never reaches 1");
        prev = a;
        last = a;
    }
    // Convergence: u → 1 ⇒ arm → σ(4) ≈ 0.982, never 1.
    let expect_full = 1.0 / (1.0 + (-4.0f32).exp());
    assert!(
        (last - expect_full).abs() <= 2e-3,
        "converged arm {last} vs σ(4) {expect_full}"
    );
    // The pinned floor/width are what produced these numbers.
    assert_eq!(ARMING_FLOOR, 0.5);
    assert_eq!(ARMING_WIDTH, 0.125);
}

/// The `mass == 0` end-to-end state: G bitwise == stored normalized W (the
/// module test pins the module; this replays it through the full apply).
#[test]
fn fresh_bank_apply_is_bitwise_stored_w() {
    let w = authored_w();
    let bank = SyncBank::<8, 3>::new(SYNC_BANK_LADDER);
    let ov = PlasticOverlay::<8, 3>::new(&w, 0);
    let mut p = vec![0.0f32; 64];
    let mut g = vec![0.0f32; 64];
    let applied = ov.apply_into(&bank, &mut p, &mut g, true);
    assert_eq!(applied.arm, 1.0 / (1.0 + (4.0f32.exp()))); // u = 0 ⇒ σ(−4)
    assert_eq!(applied.dose_norm, 0.0);
    for (got, want) in g.iter().zip(ov.w_normalized().iter()) {
        assert_eq!(got.to_bits(), want.to_bits());
    }
}
