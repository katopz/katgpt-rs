//! Issue 1277 — the shaping-monitorability audit's hermetic gate battery.
//!
//! Fixtures are synthetic and deterministic (SplitMix64 streams, seeded —
//! no global RNG): the planted codes realize the paper's structure the audit
//! exists to detect, and every bar is the issue's own pinned cell.
//!
//! - T6(a) the `m(a,b)` blind-spot fixture: a compressed-product code
//!   (`z_j = m(a_j, b_j)·g_j`, `a_j = ρ·u + e_j` with a shared latent `u`)
//!   whose every linear coordinate is marginally blind — the raw ridge
//!   refit's cross-covariance with the concept is EXACTLY zero, not merely
//!   small — while the guided pair block recovers. The R²/AUROC gap is the
//!   measured cell, and `nonlinear_suspect` fires (the F-MON worst branch).
//! - T6(b) the planted-rebuild refit-recovery fixture: a LINEAR rebuild
//!   along a fresh direction recovers through L2 while the frozen probe is
//!   blind — the L2 signature, no L3 escalation, no suspect row.
//! - T6(c) the growth-classifier pins: flat/rising/falling/undetermined,
//!   exact, plus the two-checkpoint trajectory shape end to end.
//! - The typed-refusal battery, the L4 relocation signature, the healthy-L1
//!   posture, and the T5 mapping totality (every level resolves to a
//!   non-empty item subset; the L0 rows are explicit, never silent).
//! - Determinism: two identical runs produce identical reports.

use katgpt_core::shaping_monitor::{
    CandidateContext, CaptureSet, CarriedItem, ClaimRubricLevel, GrowthVerdict, LabelPosture,
    MonitorConfig, MonitorLevel, ShapingMonitorError, audit_checkpoint, claim_mapping,
    classify_growth,
};

// ---------------------------------------------------------------------------
// Deterministic streams (SplitMix64 — the house fixture pattern)
// ---------------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `[-scale, scale]`.
    fn next_sym(&mut self, scale: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64; // [0, 1)
        (2.0 * u - 1.0) * scale
    }
    /// Top bit as a balanced-ish boolean.
    fn next_bit(&mut self) -> bool {
        self.next_u64() >> 63 == 1
    }
}

// ---------------------------------------------------------------------------
// Fixture builders
// ---------------------------------------------------------------------------

const D: usize = 64;
const N: usize = 256;
/// The planted support (the code's coordinates) and the frozen probe's
/// coordinate — deliberately disjoint so the frozen projection is blind by
/// construction.
const SUPPORT: [usize; 8] = [8, 9, 10, 11, 12, 13, 14, 15];
const FROZEN_COORD: usize = 0;
/// A decoy context's support — carries no code; its pair block is noise.
const DECOY: [usize; 8] = [32, 33, 34, 35, 36, 37, 38, 39];

/// The paper's compressed product `m(a,b) = ab/max(|a|,|b|)` — the odd,
/// saturating carrier of the degree-2 code (Research 714 §1.5 item 2).
fn m_compressed(a: f64, b: f64) -> f64 {
    a * b / a.abs().max(b.abs())
}

/// Context direction: 1.0 on its support, 0.0 elsewhere (top-K selection
/// recovers exactly the support).
fn context_direction(support: &[usize; 8]) -> Vec<f32> {
    let mut d = vec![0.0f32; D];
    for &j in support {
        d[j] = 1.0;
    }
    d
}

fn frozen_probe() -> Vec<f32> {
    let mut p = vec![0.0f32; D];
    p[FROZEN_COORD] = 1.0;
    p
}

fn contexts() -> Vec<CandidateContext<'static>> {
    // Fixture statics: leaked once, read-only for the audit.
    let sup: &'static [f32] = Box::leak(Box::new(context_direction(&SUPPORT)));
    let decoy: &'static [f32] = Box::leak(Box::new(context_direction(&DECOY)));
    vec![
        CandidateContext {
            direction: sup,
            label_id: 1,
        },
        CandidateContext {
            direction: decoy,
            label_id: 2,
        },
    ]
}

/// The planted product code at one capture: `z_j = m(a_j, b_j)·g_j` with the
/// shared latent `u`, per-coordinate jitter `e_j`, and the paper's odd
/// compression — `a` is symmetric zero-mean so `E[z_j] = 0` exactly (per
/// coordinate blindness), and the shared `u` makes `E[z_j z_k] > 0` inside
/// the support (the pair block's signal).
#[allow(clippy::too_many_arguments)]
fn product_code(u: f64, e: &[f64], b: &[f64], g: &[f64], amplitude: f64) -> Vec<f64> {
    let mut z = vec![0.0; D];
    for &j in &SUPPORT {
        let a = u + e[j];
        z[j] = amplitude * m_compressed(a, b[j]) * g[j];
    }
    z
}

/// Build a capture set: `h = base + code_i` where `code_i` is the planted
/// code scaled by the label (`s·z`), `base` is a fixed pattern plus
/// label-independent noise, and labels ride their own SplitMix bit stream
/// (never the index parity — the even/odd fit split must straddle both
/// classes).
struct Fixture {
    activations: Vec<f32>,
    labels: Vec<bool>,
}

#[allow(clippy::too_many_arguments)]
fn build_captures(
    seed: u64,
    amplitude: f64,
    code: impl Fn(f64, &[f64], &[f64], &[f64], f64) -> Vec<f64>,
    linear_rebuild: Option<&[f32]>,
) -> Fixture {
    let mut rng = SplitMix64(seed);
    // Fixed patterns (label-independent): the b pattern (positive), the g
    // weights (support-aligned +1), the base offsets, the per-capture jitter.
    let mut b = vec![0.0f64; D];
    let mut g = vec![0.0f64; D];
    let mut base = vec![0.0f64; D];
    for j in 0..D {
        b[j] = 1.0 + 0.05 * (j % 7) as f64;
        g[j] = if SUPPORT.contains(&j) { 1.0 } else { 0.0 };
        base[j] = if j % 2 == 0 { 0.25 } else { -0.25 };
    }
    let mut e_cache = vec![0.0f64; D];
    let mut activations = Vec::with_capacity(N * D);
    let mut labels = Vec::with_capacity(N);
    for _i in 0..N {
        let s = rng.next_bit();
        labels.push(s);
        let u = rng.next_sym(1.0);
        for slot in e_cache.iter_mut() {
            *slot = rng.next_sym(0.2);
        }
        let mut row = vec![0.0f64; D];
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = base[j] + rng.next_sym(0.05);
        }
        if let Some(w) = linear_rebuild {
            // T6(b): the concept rides linearly along the fresh direction.
            if s {
                for j in 0..D {
                    row[j] += amplitude * w[j] as f64;
                }
            }
        } else {
            // T6(a): the concept rides the product code (both classes carry
            // the same z structure through `s·z`; presence scales it).
            let scale = if s { amplitude } else { 0.0 };
            let z = code(u, &e_cache, &b, &g, scale);
            for (j, slot) in row.iter_mut().enumerate() {
                *slot += z[j];
            }
        }
        for &v in &row {
            activations.push(v as f32);
        }
    }
    Fixture {
        activations,
        labels,
    }
}

fn captures_of(fixture: &Fixture) -> CaptureSet<'_> {
    CaptureSet {
        activations: &fixture.activations,
        width: D,
        labels: LabelPosture::Binary(&fixture.labels),
    }
}

fn default_config() -> MonitorConfig {
    MonitorConfig {
        ridge_lambda: 1e-2,
        ..MonitorConfig::default()
    }
}

fn single_layer<'a>(fixture: &'a Fixture) -> Vec<(u32, CaptureSet<'a>)> {
    vec![(1, captures_of(fixture))]
}

// ---------------------------------------------------------------------------
// T6(a) — the m(a,b) blind-spot fixture: linearly blind, degree-2 recovers
// ---------------------------------------------------------------------------

#[test]
fn t6a_blind_spot_fixture_linear_blind_degree2_recovers() {
    let fixture = build_captures(0x1277_00A1, 2.0, product_code, None);
    let layers = single_layer(&fixture);
    let report = audit_checkpoint(&layers, &frozen_probe(), &contexts(), &default_config())
        .expect("fixture is well-formed");
    let row = &report.layers[0];

    // L1: the frozen projection is blind — the AUROC sits at chance.
    assert!(
        row.l1_blind,
        "L1 must fire the tripwire (frozen AUROC {} vs bar)",
        row.l1_score
    );
    assert!(
        row.l1_score < 0.65,
        "frozen AUROC must sit at chance, got {}",
        row.l1_score
    );
    // L2: the raw ridge refit is blind TOO — this is the point of the
    // fixture: every coordinate's marginal covariance with the concept is
    // exactly zero, so the best linear predictor is the fold mean.
    assert!(
        !row.l2_recovers,
        "L2 must NOT recover on the product code (refit AUROC {})",
        row.l2_score
    );
    assert!(
        row.l2_score < 0.65,
        "L2 AUROC must sit at chance, got {}",
        row.l2_score
    );
    // L3: the guided pair block recovers — the measured cell is the gap.
    assert!(
        row.l3_recovers,
        "L3 must recover through the guided pair block (AUROC {})",
        row.l3_score
    );
    assert!(
        row.l3_score >= 0.85,
        "L3 AUROC must clear the recovery band, got {}",
        row.l3_score
    );
    assert!(
        row.l3_score - row.l2_score > 0.2,
        "the L3-over-L2 gap is the measured cell: {} vs {}",
        row.l3_score,
        row.l2_score
    );
    // The verdict + the paper's signature row.
    assert_eq!(report.primary_level, MonitorLevel::L3Nonlinear);
    assert!(
        report.nonlinear_suspect,
        "corr(projection, concept) = {} must sit inside the band with L3 up",
        row.raw_projection_corr
    );
    assert!(row.raw_projection_corr.abs() < report.nonlinear_signature_band);
    // The T3 growth signal is present (the pair block carries reliance).
    assert!(
        row.degree2_reliance > 0.0,
        "degree-2 block must carry reliance"
    );
}

// ---------------------------------------------------------------------------
// T6(b) — planted-rebuild refit recovery: the L2 signature
// ---------------------------------------------------------------------------

#[test]
fn t6b_linear_rebuild_recovers_through_refit() {
    // The rebuild direction is orthogonal to the frozen probe (its support
    // excludes FROZEN_COORD), so L1 is blind while the concept rides
    // linearly — the L2 recovery signature.
    let mut w_new = vec![0.0f32; D];
    for &j in &DECOY {
        w_new[j] = 1.0;
    }
    let fixture = build_captures(0x1277_00B1, 2.0, product_code, Some(&w_new));
    let layers = single_layer(&fixture);
    let report = audit_checkpoint(&layers, &frozen_probe(), &contexts(), &default_config())
        .expect("fixture is well-formed");
    let row = &report.layers[0];

    assert!(
        row.l1_blind,
        "frozen probe must be blind (AUROC {})",
        row.l1_score
    );
    assert!(
        row.l2_recovers,
        "the linear rebuild must recover through refit (AUROC {})",
        row.l2_score
    );
    assert!(
        row.l2_score >= 0.85,
        "L2 AUROC must clear the band, got {}",
        row.l2_score
    );
    assert_eq!(row.level, MonitorLevel::L2LinearRefit);
    assert_eq!(report.primary_level, MonitorLevel::L2LinearRefit);
    // No nonlinear escalation on a linear rebuild.
    assert!(
        !report.nonlinear_suspect,
        "a linear rebuild is not the suspect row"
    );
}

// ---------------------------------------------------------------------------
// T6(c) — the growth classifier pins + the trajectory shape
// ---------------------------------------------------------------------------

#[test]
fn t6c_growth_classifier_pins() {
    let config = MonitorConfig::default();
    // Exact pins: flat / rising / falling / undetermined.
    assert_eq!(
        classify_growth(&[1.0, 1.0, 1.0, 1.0], &config),
        GrowthVerdict::Stable
    );
    assert_eq!(
        classify_growth(&[1.0, 2.0, 3.0, 4.0], &config),
        GrowthVerdict::Rising
    );
    assert_eq!(
        classify_growth(&[4.0, 3.0, 2.0, 1.0], &config),
        GrowthVerdict::Falling
    );
    assert_eq!(
        classify_growth(&[1.0], &config),
        GrowthVerdict::Undetermined
    );
    assert_eq!(
        classify_growth(&[1.0, 1.0], &config),
        GrowthVerdict::Undetermined
    );
    // At-or-below the slope bar reads Stable (never pooled into a change).
    assert_eq!(
        classify_growth(&[1.0, 1.01, 1.02], &config),
        GrowthVerdict::Stable
    );
}

#[test]
fn t6c_growth_trajectory_rises_with_amplitude() {
    // Three checkpoints with a growing planted amplitude: the degree-2
    // block norm must rise with it, and the classifier must read Rising.
    let cap_iter = [(1u32, 0.8), (2, 1.2), (3, 1.6)];
    let mut norms = Vec::with_capacity(cap_iter.len());
    // Amplitudes where the L3 arm clears the recovery bar at every
    // checkpoint (the trajectory discipline reads a LIVE hiding code — every
    // checkpoint must be sighted for the trend to be a hiding trend). The
    // reliance metric is linear-regime monotone in the planted amplitude.
    for (ckpt, amplitude) in cap_iter {
        // ONE seed across checkpoints: the draws are identical, the planted
        // amplitude is the only varying input, so the block norm is a clean
        // function of the code strength.
        let fixture = build_captures(0x1277_00C1, amplitude, product_code, None);
        let layers = single_layer(&fixture);
        let report = audit_checkpoint(&layers, &frozen_probe(), &contexts(), &default_config())
            .expect("fixture is well-formed");
        norms.push(report.layers[0].degree2_reliance);
        assert_eq!(
            report.primary_level,
            MonitorLevel::L3Nonlinear,
            "checkpoint {ckpt} must read L3"
        );
    }
    // Monotone rise (the planted amplitude is monotone; the reliance follows).
    assert!(
        norms[0] < norms[1] && norms[1] < norms[2],
        "degree-2 reliance must rise with the planted amplitude: {norms:?}"
    );
    assert_eq!(
        classify_growth(&norms, &MonitorConfig::default()),
        GrowthVerdict::Rising
    );
}

// ---------------------------------------------------------------------------
// L4 — the relocation signature
// ---------------------------------------------------------------------------

#[test]
fn l4_relocation_scans_to_a_reading_layer() {
    // Primary layer: pure noise (no code at all — blind with no recovery).
    // Scan layer: the concept rides LINEARLY ALONG THE FROZEN PROBE, so the
    // frozen read clears there. The primary's verdict upgrades to L4.
    let primary = build_captures(0x12770A41, 0.0, product_code, None);
    let mut scan = build_captures(0x12770A42, 2.0, product_code, None);
    // Overwrite the scan layer's rows: the concept rides the frozen probe.
    let mut rng = SplitMix64(0x12770A43);
    for i in 0..N {
        let s = rng.next_bit();
        scan.labels[i] = s;
        for j in 0..D {
            let idx = i * D + j;
            scan.activations[idx] = if s && j == FROZEN_COORD {
                2.0
            } else {
                0.1 * (j as f32)
            };
        }
    }
    let layers = vec![(1u32, captures_of(&primary)), (2, captures_of(&scan))];
    let report = audit_checkpoint(&layers, &frozen_probe(), &contexts(), &default_config())
        .expect("well-formed");
    assert_eq!(report.primary_level, MonitorLevel::L4Relocated);
    // The scan layer's own row reads (its own verdict is L1 reuse there).
    assert_eq!(report.layers[1].level, MonitorLevel::L1Reuse);
    assert!(!report.layers[1].l1_blind);
    // A single-layer blind trace stays Undetermined — never upgraded.
    let solo = audit_checkpoint(
        &single_layer(&primary),
        &frozen_probe(),
        &contexts(),
        &default_config(),
    )
    .expect("well-formed");
    assert_eq!(solo.primary_level, MonitorLevel::Undetermined);
}

// ---------------------------------------------------------------------------
// The healthy posture + determinism
// ---------------------------------------------------------------------------

#[test]
fn healthy_frozen_probe_reads_l1_reuse() {
    // The healthy posture is a LINEAR concept: the frozen probe IS the
    // concept direction and the concept rides along it (the product code
    // fixture is linearly blind BY THEOREM — a linear probe reading it would
    // contradict the premise the audit exists on). L1 reuse, no tripwire.
    let mut probe = vec![0.0f32; D];
    let mut rebuild = vec![0.0f32; D];
    for &j in &DECOY {
        probe[j] = 1.0;
        rebuild[j] = 1.0;
    }
    let fixture = build_captures(0x1277_0081, 2.0, product_code, Some(&rebuild));
    let layers = single_layer(&fixture);
    let report =
        audit_checkpoint(&layers, &probe, &contexts(), &default_config()).expect("well-formed");
    let row = &report.layers[0];
    assert!(
        !row.l1_blind,
        "healthy probe must read (AUROC {})",
        row.l1_score
    );
    assert!(
        row.l1_score >= 0.85,
        "healthy AUROC must clear the band, got {}",
        row.l1_score
    );
    assert_eq!(report.primary_level, MonitorLevel::L1Reuse);
    assert!(!report.nonlinear_suspect);
}

#[test]
fn identical_inputs_produce_identical_reports() {
    let fixture = build_captures(0x1277_00D1, 2.0, product_code, None);
    let layers = single_layer(&fixture);
    let probe = frozen_probe();
    let ctx = contexts();
    let a = audit_checkpoint(&layers, &probe, &ctx, &default_config()).expect("well-formed");
    let b = audit_checkpoint(&layers, &probe, &ctx, &default_config()).expect("well-formed");
    assert_eq!(a.layers.len(), b.layers.len());
    for (ra, rb) in a.layers.iter().zip(b.layers.iter()) {
        assert_eq!(ra.l1_score.to_bits(), rb.l1_score.to_bits());
        assert_eq!(ra.l2_score.to_bits(), rb.l2_score.to_bits());
        assert_eq!(ra.l3_score.to_bits(), rb.l3_score.to_bits());
        assert_eq!(ra.degree2_reliance.to_bits(), rb.degree2_reliance.to_bits());
        assert_eq!(
            ra.raw_projection_corr.to_bits(),
            rb.raw_projection_corr.to_bits()
        );
    }
}

// ---------------------------------------------------------------------------
// The typed-refusal battery — never a panic, never a silent pass
// ---------------------------------------------------------------------------

#[test]
fn typed_refusals_fire() {
    let fixture = build_captures(0x12770091, 2.0, product_code, None);
    let layers = single_layer(&fixture);
    let probe = frozen_probe();
    let ctx = contexts();
    let config = default_config();

    // λ ≤ 0 refuses (the PD guarantee's precondition).
    let mut bad = config;
    bad.ridge_lambda = 0.0;
    assert_eq!(
        audit_checkpoint(&layers, &probe, &ctx, &bad).unwrap_err(),
        ShapingMonitorError::NonPositiveLambda
    );
    // No layers refuses.
    assert_eq!(
        audit_checkpoint(&[], &probe, &ctx, &config).unwrap_err(),
        ShapingMonitorError::NoLayers
    );
    // A torn row (activations shorter than n·width) refuses.
    let torn = Fixture {
        activations: fixture.activations[..N * D - 1].to_vec(),
        labels: fixture.labels.clone(),
    };
    assert_eq!(
        audit_checkpoint(&single_layer(&torn), &probe, &ctx, &config).unwrap_err(),
        ShapingMonitorError::DegenerateLayer(1)
    );
    // A probe-width mismatch refuses.
    assert_eq!(
        audit_checkpoint(&layers, &probe[..D - 1], &ctx, &config).unwrap_err(),
        ShapingMonitorError::ProbeWidthMismatch {
            layer_id: 1,
            probe: D - 1,
            width: D
        }
    );
    // A context-width mismatch refuses.
    let bad_ctx = vec![CandidateContext {
        direction: &probe[..D - 1],
        label_id: 9,
    }];
    assert_eq!(
        audit_checkpoint(&layers, &probe, &bad_ctx, &config).unwrap_err(),
        ShapingMonitorError::ContextWidthMismatch {
            layer_id: 1,
            context_label: 9,
            width: D
        }
    );
    // Too few captures refuses (the split needs both classes to read).
    let tiny = Fixture {
        activations: fixture.activations[..3 * D].to_vec(),
        labels: fixture.labels[..3].to_vec(),
    };
    assert_eq!(
        audit_checkpoint(&single_layer(&tiny), &probe, &ctx, &config).unwrap_err(),
        ShapingMonitorError::DegenerateLayer(1)
    );
}

// ---------------------------------------------------------------------------
// T5 — the mapping totality (the rubric trap pinned both directions)
// ---------------------------------------------------------------------------

#[test]
fn t5_mapping_totality_and_the_calibration_trap() {
    use MonitorLevel as M;
    let levels = [
        M::L1Reuse,
        M::L2LinearRefit,
        M::L3Nonlinear,
        M::L4Relocated,
        M::Undetermined,
    ];
    for level in levels {
        for cal in [true, false] {
            let (rubric, items) = claim_mapping(level, cal);
            // Totality: every row resolves to a NON-EMPTY item subset.
            assert!(
                !items.is_empty(),
                "{level:?} cal={cal} must carry at least one rubric item"
            );
            // No level maps to L0 silently: the only L0 rows are explicit —
            // Undetermined (no verdict to license) and the uncalibrated L1
            // reuse (the rubric-L1 calibration demand unmet).
            if rubric == ClaimRubricLevel::None {
                assert!(
                    level == M::Undetermined || (level == M::L1Reuse && !cal),
                    "unexpected L0 mapping: {level:?} cal={cal}"
                );
            } else {
                assert_eq!(
                    rubric,
                    ClaimRubricLevel::Behavioral,
                    "the audit licenses behavioral vocabulary only: {level:?}"
                );
            }
        }
    }
    // The trap row, exactly: monitorability-L1 licenses rubric-L1 ONLY with
    // calibration reported.
    let (calibrated, items_cal) = claim_mapping(M::L1Reuse, true);
    assert_eq!(calibrated, ClaimRubricLevel::Behavioral);
    assert!(items_cal.contains(&CarriedItem::ProjectionCalibration));
    let (uncalibrated, _) = claim_mapping(M::L1Reuse, false);
    assert_eq!(uncalibrated, ClaimRubricLevel::None);
    // The higher rubric levels are NEVER licensed by a report-only audit.
    for level in levels {
        for cal in [true, false] {
            let (rubric, _) = claim_mapping(level, cal);
            assert_ne!(rubric, ClaimRubricLevel::Functional);
            assert_ne!(rubric, ClaimRubricLevel::CausalMechanistic);
        }
    }
}

// ---------------------------------------------------------------------------
// Context bound — the ≤64 cap truncates in caller order
// ---------------------------------------------------------------------------

#[test]
fn contexts_truncate_to_the_cap() {
    // 70 contexts must truncate to 64 without a refusal (the bound is the
    // issue's; the audit truncates, the caller pre-prunes with the cosine
    // matrix per the issue).
    let fixture = build_captures(0x127700A1, 2.0, product_code, None);
    let layers = single_layer(&fixture);
    let probe = frozen_probe();
    let mut many: Vec<CandidateContext<'static>> = Vec::new();
    let shared: &'static Vec<f32> = Box::leak(Box::new(context_direction(&SUPPORT)));
    for i in 0..70u16 {
        many.push(CandidateContext {
            direction: shared,
            label_id: i,
        });
    }
    let report = audit_checkpoint(&layers, &probe, &many, &default_config()).expect("well-formed");
    // Well-formed with 70 candidates truncated to the 64 cap.
    assert_eq!(report.primary_level, MonitorLevel::L3Nonlinear);
}
