//! Plan 644 — the fused chained conditional head's hermetic gate battery.
//!
//! Phase-1 gates riding the T1–T4 module (the formal Phase-2 GOAT record —
//! the pre-registered bars at `--release` with bench_preflight PROVENANCE —
//! lands as its own act):
//! - **G1 exactness** (T5's band half): fused vs the clone-free staged
//!   comparator within rel ≤ 1e-5 on the three pre-registered shapes
//!   (K=3/A=256/h=64 — the ports' shape; K=2/A=64; K=5/A=128).
//! - **G1's distribution half** (T5's pre-registered bar): the seeded
//!   Gumbel draw's per-stage class histogram vs the ANALYTIC marginal of
//!   the decode chain — stage 0 is softmax(l0) (no conditioning); stage 1
//!   is the exact mixture Σ_r p0(r)·softmax(l1(r)) — chi-square, p > 1e-3
//!   per stage.
//! - **G4 alloc-free** (T8's posture): zero hot-path allocations on the
//!   fused and staged decode + scored paths (the counting allocator; the
//!   build/table work stays at construction and is never in the measured
//!   window).
//! - **Determinism**: the seeded decode is bit-identical run-twice (same
//!   arch — the claimed half; cross-arch bit-identity is NOT claimed).
//! - **CE parity** (T4/T7's band half): fused-logits CE vs staged-logits CE
//!   on the same targets — nats within the fp32 band; the teacher-forced
//!   pick semantics (stages condition on OBSERVED classes) pinned by the
//!   staged-scored reference.
//! - **Greedy agreement**: argmax(fused) == argmax(staged) per stage per
//!   row (T9's port gate rehearsed at the core level).
//! - **Typed bounds**: the table-memory fallback (Staged mode above
//!   MAX_TABLE_BYTES — exercised on a small synthetic), try_new_fused's
//!   loud refusal, validation refusals, the cache round-trip and its
//!   mismatch refusals.
//!
//! Integration file because the G4 gate needs the global CountingAllocator
//! (`tests/common/mod.rs` pattern). `required-features = ["chained_head"]`
//! protects the reader; this file carries NO `#![cfg]` (the green-zero
//! rule — the row guarantees the feature at build time).

#[path = "common/mod.rs"]
mod common;

#[path = "../../../tests/common/ab_timing.rs"]
mod ab_timing;

use katgpt_core::chained_head::{
    ChainedHead, ChainedHeadError, ChainedHeadMode, HeadScratch, MAX_ALPHABET, MAX_STAGES,
    MAX_TABLE_BYTES, SplitMix64,
};
use std::hint::black_box;

counting_allocator!();

/// rel ≤ 1e-5 — T5's pre-registered fp32 reassociation band (bit-identity is
/// NOT claimed for the fused logits; only the seeded draw is run-twice
/// bit-identical).
const BAND: f32 = 1e-5;

/// Deterministic fixture values — an LCG bit-mix (the i1258 fixture
/// pattern), in [−1, 1).
fn lcg_f32(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
}

fn make_slice(n: usize, state: &mut u64) -> Vec<f32> {
    (0..n).map(|_| lcg_f32(state)).collect()
}

/// The port's shape kit: K heads (A×h) + K biases (A) + K−1 embeddings (A×h).
#[derive(Clone)]
struct Fixture {
    k: usize,
    a: usize,
    h: usize,
    weights: Vec<Vec<f32>>,
    biases: Vec<Vec<f32>>,
    embeddings: Vec<Vec<f32>>,
    hidden: Vec<f32>, // m rows × h
    m: usize,
}

impl Fixture {
    fn new(k: usize, a: usize, h: usize, m: usize, seed: u64) -> Self {
        let mut s = seed;
        let weights = (0..k).map(|_| make_slice(a * h, &mut s)).collect();
        let biases = (0..k).map(|_| make_slice(a, &mut s)).collect();
        let embeddings = (0..k - 1).map(|_| make_slice(a * h, &mut s)).collect();
        let hidden = make_slice(m * h, &mut s);
        Self {
            k,
            a,
            h,
            weights,
            biases,
            embeddings,
            hidden,
            m,
        }
    }

    fn weight_refs(&self) -> Vec<&[f32]> {
        self.weights.iter().map(|w| w.as_slice()).collect()
    }

    fn bias_refs(&self) -> Vec<&[f32]> {
        self.biases.iter().map(|b| b.as_slice()).collect()
    }

    fn embedding_refs(&self) -> Vec<&[f32]> {
        self.embeddings.iter().map(|e| e.as_slice()).collect()
    }

    fn head(&self) -> ChainedHead {
        ChainedHead::try_new(
            self.a,
            self.h,
            &self.weight_refs(),
            &self.bias_refs(),
            &self.embedding_refs(),
        )
        .expect("fixture head must build")
    }

    /// A deterministic teacher-forced class book — class = (row·31 + stage·7) mod A.
    fn classes(&self) -> Vec<u16> {
        (0..self.m * self.k)
            .map(|i| (((i / self.k) * 31 + (i % self.k) * 7) % self.a) as u16)
            .collect()
    }
}

/// The row-max-normalized reassociation band: `max|x−y| ≤ BAND · row_max`.
/// The plan's `rel ≤ 1e-5` is measured against the ROW SCALE — pure
/// per-logit relative error is ill-posed at cancellation zeros (a logit
/// crossing near zero makes a ~1e-6 reassociation residue read as e-3
/// relative). The message carries the absolute scale so a structural
/// divergence cannot hide behind the normalization.
fn assert_row_band(a: &[f32], b: &[f32], what: &str) {
    let (max_abs_diff, row_max) = a
        .iter()
        .zip(b.iter())
        .fold((0.0f32, 0.0f32), |(d, m), (&x, &y)| {
            ((x - y).abs().max(d), y.abs().max(m))
        });
    assert!(
        max_abs_diff <= BAND * row_max.max(1e-6),
        "{what}: max|x−y| = {max_abs_diff:e} at row scale {row_max:e} exceeds the \
         reassociation band {BAND:e}·row_scale — if the absolute diff is far above \
         ~1e-6 this is structural, not reassociation"
    );
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

/// Softmax in place — max-subtracted, ascending (the instrument's shape).
fn softmax_for_test(row: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in row.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in row.iter_mut() {
        *v *= inv;
    }
}

// ── G1: fused vs staged exactness on the three pre-registered shapes ──

#[test]
fn g1_fused_matches_staged_on_the_three_shapes() {
    for &(k, a, h, m, seed) in &[
        (3usize, 256usize, 64usize, 8usize, 0x644_u64),
        (2, 64, 32, 4, 0x645),
        (5, 128, 16, 6, 0x646),
    ] {
        let fx = Fixture::new(k, a, h, m, seed);
        let head = fx.head();
        assert_eq!(
            head.mode(),
            ChainedHeadMode::Fused,
            "fixture shapes must fuse"
        );
        let classes = fx.classes();
        let mut scratch = HeadScratch::new(&head);
        let mut fused = vec![0.0f32; head.logits_len(fx.m)];
        let mut staged = vec![0.0f32; head.logits_len(fx.m)];
        head.forward_scored_into(&fx.hidden, &classes, &mut scratch, &mut fused)
            .expect("fused forward");
        head.forward_staged_scored_into(&fx.hidden, &classes, &mut scratch, &mut staged)
            .expect("staged forward");
        let (max_abs_diff, row_scale) = fused
            .iter()
            .zip(&staged)
            .fold((0.0f32, 0.0f32), |(d, m), (&x, &y)| {
                ((x - y).abs().max(d), y.abs().max(m))
            });
        println!(
            "K={k} A={a} h={h}: max_abs_diff={max_abs_diff:e} row_scale={row_scale:e} \\
             normalized={:e}",
            max_abs_diff / row_scale.max(1e-6)
        );
        assert_row_band(&fused, &staged, &format!("K={k} A={a} h={h} scored logits"));
    }
}

// ── G1 (verdict session 34a36959 r1): the packed register-resident GEMV
// remainder arm (the m % 4 rows of `nt_packed_neon`) must be BIT-IDENTICAL
// to the tile path per row — the same row computed alone (m=1, the arm)
// equals the same row inside a tile batch byte for byte (one per-lane
// ascending-kk FMA chain, two dispatch shapes). The second fixture runs a
// shape with nb = 0 AND a partial tail (nw < 8) so the arm's tail half is
// exercised against the tile's tail half, not just the full 16-blocks.
#[test]
fn g1_remainder_arm_matches_tile_rows_bit_identically() {
    for &(k, a, h, seed) in &[
        (3usize, 256usize, 64usize, 0x644_u64), // the ports' shape: nb=48, tails=0
        (2, 12, 4, 0x647),                      // nb=0, tails=2 (nw=8, nw=4): the arm's tail half
    ] {
        let fx = Fixture::new(k, a, h, 8, seed);
        let head = fx.head();
        assert_eq!(
            head.mode(),
            ChainedHeadMode::Fused,
            "fixture shapes must fuse"
        );
        let mut scratch = HeadScratch::new(&head);
        let row_len = head.k() * head.a();
        // Each row alone → the remainder arm (m=1 → groups = 0).
        let mut singles = Vec::with_capacity(5);
        let mut single = vec![0.0f32; row_len];
        for r in 0..5 {
            head.project_unconditioned_into(
                &fx.hidden[r * fx.h..(r + 1) * fx.h],
                &mut scratch,
                &mut single,
            )
            .expect("m=1 remainder arm");
            singles.push(single.clone());
        }
        // m=4 → every row through the tile path; m=5 → rows 0-3 tile + row 4
        // through the arm (the mixed batch).
        let mut batch4 = vec![0.0f32; head.logits_len(4)];
        head.project_unconditioned_into(&fx.hidden[..4 * fx.h], &mut scratch, &mut batch4)
            .expect("m=4 tile batch");
        let mut batch5 = vec![0.0f32; head.logits_len(5)];
        head.project_unconditioned_into(&fx.hidden[..5 * fx.h], &mut scratch, &mut batch5)
            .expect("m=5 mixed batch");
        for r in 0..4 {
            assert_eq!(
                singles[r],
                &batch4[r * row_len..(r + 1) * row_len],
                "k={k} a={a} h={h} row {r}: the remainder arm diverges from the tile path"
            );
        }
        for r in 0..5 {
            assert_eq!(
                singles[r],
                &batch5[r * row_len..(r + 1) * row_len],
                "k={k} a={a} h={h} row {r}: the mixed batch diverges (tile rows 0-3, arm row 4)"
            );
        }
    }
}

// ── G1's distribution half: the pre-registered chi-square GoF bar ──

/// Regularized UPPER incomplete gamma Q(a, x) — the chi-square survival
/// function's engine (series for x < a+1, Lentz continued fraction above;
/// the NR shape, f64, no deps).
fn gamma_q(a: f64, x: f64) -> f64 {
    const EPS: f64 = 3e-12;
    const FPMIN: f64 = 1e-300;
    if x < 0.0 || a <= 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        // Series for P(a, x); Q = 1 − P.
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..1000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * EPS {
                break;
            }
        }
        1.0 - sum * (-x - a.ln() + ln_gamma(a)).exp()
    } else {
        // Continued fraction for Q(a, x) (Lentz).
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..1000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < EPS {
                break;
            }
        }
        (-x - a.ln() + ln_gamma(a)).exp() * h
    }
}

/// ln Γ — the Lanczos approximation (g=7, n=9; double precision, x ≥ 0.5 —
/// this test only evaluates df ≥ 1 halves).
fn ln_gamma(x: f64) -> f64 {
    const COF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_682_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let xx = x - 1.0;
    let mut a = COF[0];
    let t = xx + 7.5;
    for (i, &c) in COF[1..].iter().enumerate() {
        a += c / (xx + i as f64 + 1.0);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (xx + 0.5) * t.ln() - t + a.ln()
}

/// Chi-square survival P(χ²_ν > stat) = Q(ν/2, stat/2).
fn chi_square_survival(stat: f64, df: usize) -> f64 {
    gamma_q(df as f64 / 2.0, stat / 2.0)
}

/// The pre-registered T5 bar: the seeded Gumbel draw's per-stage class
/// histogram matches the ANALYTIC marginal of the decode chain (chi-square,
/// p > 1e-3 per stage). K=2 keeps the analytic side exact without
/// deep-chain marginalization: stage 0 is softmax(l0) (no conditioning);
/// stage 1 is the exact mixture Σ_r p0(r)·softmax(l1(r)), each l1(r) read
/// from a teacher-forced forward.
#[test]
fn g1_gumbel_draw_matches_analytic_marginal_per_stage() {
    let (k, a, h) = (2usize, 64usize, 32usize);
    let n = 200_000usize;
    let fx = Fixture::new(k, a, h, 1, 0x647);
    let head = fx.head();
    let mut scratch = HeadScratch::new(&head);
    let mut logits = vec![0.0f32; head.logits_len(1)];
    let classes = fx.classes(); // row 0: [c0, c1]

    // Analytic side.
    head.forward_scored_into(&fx.hidden, &classes, &mut scratch, &mut logits)
        .expect("conditioned logits");
    let mut p0 = logits[..a].to_vec();
    softmax_for_test(&mut p0);
    let mut p1 = vec![0.0f32; a];
    for (r, &p0r) in p0.iter().enumerate() {
        head.forward_scored_into(&fx.hidden, &[r as u16, 0], &mut scratch, &mut logits)
            .expect("l1(r) read");
        let mut q = logits[a..2 * a].to_vec();
        softmax_for_test(&mut q);
        for (pj, &qj) in p1.iter_mut().zip(&q) {
            *pj += p0r * qj;
        }
    }
    let marginals = [p0, p1];

    // Empirical side — n decode-chain draws.
    let mut rng = SplitMix64::new(0x0644_5EED);
    let mut counts = vec![0u64; k * a];
    let mut sel = vec![0u16; k];
    for _ in 0..n {
        head.sample_chained_into(&fx.hidden, &mut rng, &mut scratch, &mut logits, &mut sel)
            .expect("decode");
        for c in 0..k {
            counts[c * a + sel[c] as usize] += 1;
        }
    }
    for (stage, marginal) in marginals.iter().enumerate() {
        let start = stage * a;
        let mut stat = 0.0f64;
        for (cls, &cnt) in counts[start..start + a].iter().enumerate() {
            let expected = n as f64 * marginal[cls] as f64;
            let d = cnt as f64 - expected;
            stat += d * d / expected;
        }
        let p = chi_square_survival(stat, a - 1);
        assert!(
            p > 1e-3,
            "stage {stage}: chi-square {stat:.1} (df {}) survival p = {p:e} — the seeded draw \
             diverges from the analytic marginal past the pre-registered p > 1e-3 bar",
            a - 1
        );
    }
}

// ── determinism: the seeded decode is bit-identical run-twice ──

#[test]
fn decode_is_bit_identical_run_twice() {
    let fx = Fixture::new(3, 256, 64, 4, 0x648);
    let head = fx.head();
    let mut s1 = HeadScratch::new(&head);
    let mut s2 = HeadScratch::new(&head);
    let mut lg1 = vec![0.0f32; head.logits_len(fx.m)];
    let mut lg2 = vec![0.0f32; head.logits_len(fx.m)];
    let mut sel1 = vec![0u16; fx.m * head.k()];
    let mut sel2 = vec![0u16; fx.m * head.k()];
    let mut rng1 = SplitMix64::new(0x0644_DEAD_BEEF);
    let mut rng2 = SplitMix64::new(0x0644_DEAD_BEEF);
    head.sample_chained_into(&fx.hidden, &mut rng1, &mut s1, &mut lg1, &mut sel1)
        .expect("decode 1");
    head.sample_chained_into(&fx.hidden, &mut rng2, &mut s2, &mut lg2, &mut sel2)
        .expect("decode 2");
    assert_eq!(sel1, sel2, "same seed must pick the same classes");
    assert!(
        lg1.iter()
            .zip(&lg2)
            .all(|(&x, &y)| x.to_bits() == y.to_bits()),
        "the clean logits path must also be bit-stable run-twice"
    );
}

// ── CE parity + greedy agreement ──

#[test]
fn ce_fused_matches_staged_within_the_band() {
    let fx = Fixture::new(3, 256, 64, 8, 0x649);
    let head = fx.head();
    let classes = fx.classes();
    let mut scratch = HeadScratch::new(&head);
    let mut fused = vec![0.0f32; head.logits_len(fx.m)];
    let mut staged = vec![0.0f32; head.logits_len(fx.m)];
    head.forward_scored_into(&fx.hidden, &classes, &mut scratch, &mut fused)
        .expect("fused");
    head.forward_staged_scored_into(&fx.hidden, &classes, &mut scratch, &mut staged)
        .expect("staged");
    let (kk, _) = (head.k(), head.a());
    let mut targets = Vec::with_capacity(fx.m * kk);
    for r in 0..fx.m {
        for c in 0..kk {
            targets.push((r, c, classes[r * kk + c]));
        }
    }
    let nats_fused = head
        .cross_entropy(&fused, &targets, &mut scratch)
        .expect("CE fused");
    let nats_staged = head
        .cross_entropy(&staged, &targets, &mut scratch)
        .expect("CE staged");
    let rel = ((nats_fused - nats_staged) / nats_staged.abs().max(1e-12)).abs() as f32;
    assert!(
        rel <= BAND,
        "CE nats: rel {rel:e} exceeds the pre-registered fp32 reassociation band {BAND:e}"
    );
    assert!(nats_fused > 0.0 && nats_fused.is_finite());
}

#[test]
fn greedy_argmax_agrees_per_stage() {
    let fx = Fixture::new(3, 256, 64, 8, 0x64A);
    let head = fx.head();
    let classes = fx.classes();
    let mut scratch = HeadScratch::new(&head);
    let mut fused = vec![0.0f32; head.logits_len(fx.m)];
    let mut staged = vec![0.0f32; head.logits_len(fx.m)];
    head.forward_scored_into(&fx.hidden, &classes, &mut scratch, &mut fused)
        .expect("fused");
    head.forward_staged_scored_into(&fx.hidden, &classes, &mut scratch, &mut staged)
        .expect("staged");
    for r in 0..fx.m {
        for c in 0..head.k() {
            let f = &fused[r * head.k() * head.a() + c * head.a()..][..head.a()];
            let s = &staged[r * head.k() * head.a() + c * head.a()..][..head.a()];
            let (fi, si) = (argmax(f), argmax(s));
            assert_eq!(
                fi, si,
                "row {r} stage {c}: argmax(fused)={fi} vs argmax(staged)={si} — a near-tie flip \
                 beyond the band's guarantee"
            );
        }
    }
}

// ── G4: zero hot-path allocations, both postures ──

#[test]
fn g4_zero_alloc_hot_paths() {
    assert_counter_is_live();
    let fx = Fixture::new(3, 256, 64, 8, 0x64B);
    let head = fx.head();
    let mut scratch = HeadScratch::new(&head);
    let classes = fx.classes();
    let mut logits = vec![0.0f32; head.logits_len(fx.m)];
    let mut sel = vec![0u16; fx.m * head.k()];

    let (_, fused_scored_allocs) = alloc_delta(|| {
        head.forward_scored_into(&fx.hidden, &classes, &mut scratch, &mut logits)
            .expect("fused scored");
    });
    assert_eq!(fused_scored_allocs, 0, "fused scored path allocated");

    let (_, staged_scored_allocs) = alloc_delta(|| {
        head.forward_staged_scored_into(&fx.hidden, &classes, &mut scratch, &mut logits)
            .expect("staged scored");
    });
    assert_eq!(staged_scored_allocs, 0, "staged scored path allocated");

    let mut rng = SplitMix64::new(7);
    let (_, fused_decode_allocs) = alloc_delta(|| {
        head.sample_chained_into(&fx.hidden, &mut rng, &mut scratch, &mut logits, &mut sel)
            .expect("fused decode");
    });
    assert_eq!(fused_decode_allocs, 0, "fused decode path allocated");

    let mut rng = SplitMix64::new(7);
    let (_, staged_decode_allocs) = alloc_delta(|| {
        head.forward_staged_decode_into(&fx.hidden, &mut rng, &mut scratch, &mut logits, &mut sel)
            .expect("staged decode");
    });
    assert_eq!(staged_decode_allocs, 0, "staged decode path allocated");

    // The freeze/thaw lane must be able to skip the table rebuild: adopting
    // a verified cache costs one Vec copy + the head buffers, never the
    // per-pair GEMM passes — asserted by STRICTLY FEWER allocator calls than
    // the rebuild path (both measured through the same counter; the test
    // harness's ref-Vecs are hoisted out so only the head's own allocations
    // count).
    let (wa, ba, ea) = (fx.weight_refs(), fx.bias_refs(), fx.embedding_refs());
    let cached = head.cached_tables().expect("fused head caches tables");
    let (_, adopt_allocs) = alloc_delta(|| {
        let adopted = ChainedHead::try_new_with_cached_tables(fx.a, fx.h, &wa, &ba, &ea, &cached)
            .expect("adopt");
        black_box(adopted.tables_digest());
    });
    let (_, rebuild_allocs) = alloc_delta(|| {
        let rebuilt = ChainedHead::try_new(fx.a, fx.h, &wa, &ba, &ea).expect("rebuild");
        black_box(rebuilt.tables_digest());
    });
    assert!(
        adopt_allocs < rebuild_allocs,
        "cache adoption ({adopt_allocs} allocs) must be strictly cheaper than the table \
         rebuild ({rebuild_allocs} allocs) — the rebuild pays the per-pair GEMM passes"
    );
}

// ── typed bounds + validation + the cache lane ──

#[test]
fn validation_refusals_are_loud() {
    let fx = Fixture::new(3, 64, 32, 2, 0x64C);
    // k = 9 stages — above MAX_STAGES (9 weights, 9 biases, 8 embeddings).
    let k9: Vec<Vec<f32>> = (0..9).map(|_| vec![0.5f32; fx.a * fx.h]).collect();
    let b9: Vec<Vec<f32>> = (0..9).map(|_| vec![0.0f32; fx.a]).collect();
    let e8: Vec<Vec<f32>> = (0..8).map(|_| vec![0.0f32; fx.a * fx.h]).collect();
    let wrefs: Vec<&[f32]> = k9.iter().map(|w| w.as_slice()).collect();
    let brefs: Vec<&[f32]> = b9.iter().map(|b| b.as_slice()).collect();
    let erefs: Vec<&[f32]> = e8.iter().map(|e| e.as_slice()).collect();
    assert!(matches!(
        ChainedHead::try_new(fx.a, fx.h, &wrefs, &brefs, &erefs),
        Err(ChainedHeadError::TooManyStages {
            k: 9,
            max: MAX_STAGES
        })
    ));
    // Alphabet above MAX_ALPHABET (the bound fires before the length checks,
    // so the slice can be a placeholder).
    let big = MAX_ALPHABET + 1;
    let wbig = [0.0f32; 4];
    let bbig = [0.0f32; 4];
    assert!(matches!(
        ChainedHead::try_new(big, 1, &[wbig.as_slice()], &[bbig.as_slice()], &[]),
        Err(ChainedHeadError::AlphabetTooLarge { a, max }) if a == big && max == MAX_ALPHABET
    ));
    // Wrong slice lengths.
    let wshort = [vec![0.0f32; fx.a * fx.h - 1]; 1];
    let bok = [vec![0.0f32; fx.a]; 1];
    assert!(matches!(
        ChainedHead::try_new(
            fx.a,
            fx.h,
            &[wshort[0].as_slice()],
            &[bok[0].as_slice()],
            &[]
        ),
        Err(ChainedHeadError::SliceShape { .. })
    ));
    // Zero dims.
    assert!(matches!(
        ChainedHead::try_new(0, fx.h, &[&[]], &[&[]], &[]),
        Err(ChainedHeadError::ZeroDimension)
    ));
    // Head-count mismatch (weights k=3 need biases k=3 and embeddings k−1=2).
    let wa = fx.weight_refs();
    let ba = fx.bias_refs();
    let ea = fx.embedding_refs();
    assert!(matches!(
        ChainedHead::try_new(fx.a, fx.h, &wa, &ba[..2], &ea),
        Err(ChainedHeadError::HeadCountMismatch { .. })
    ));
    // Class out of range on the scored path.
    let head = fx.head();
    let mut scratch = HeadScratch::new(&head);
    let mut out = vec![0.0f32; head.logits_len(fx.m)];
    let bad_classes = vec![fx.a as u16; fx.m * head.k()];
    assert!(matches!(
        head.forward_scored_into(&fx.hidden, &bad_classes, &mut scratch, &mut out),
        Err(ChainedHeadError::ClassOutOfRange { .. })
    ));
    // Wrong logits buffer.
    assert!(matches!(
        head.forward_scored_into(&fx.hidden, &fx.classes(), &mut scratch, &mut []),
        Err(ChainedHeadError::BufferShape { .. })
    ));
}

/// The typed table-memory fallback: a shape whose K(K−1)/2 · A² tables exceed
/// MAX_TABLE_BYTES constructs in Staged mode (never a silent giant block),
/// forwards correctly through the staged dispatch, and try_new_fused refuses.
#[test]
fn table_bound_falls_back_to_staged_mode() {
    // K=3, A=2048, h=16: tables = 3 · 2048² · 4 B = 48 MiB > 16 MiB, while
    // the weights stay tiny (a·h = 32K floats per head).
    let (k, a, h) = (3usize, 2048usize, 16usize);
    let fx = Fixture::new(k, a, h, 2, 0x64D);
    let head = ChainedHead::try_new(
        a,
        h,
        &fx.weight_refs(),
        &fx.bias_refs(),
        &fx.embedding_refs(),
    )
    .expect("fallback head must construct");
    assert_eq!(head.mode(), ChainedHeadMode::Staged);
    assert_eq!(head.pair_count(), 0, "staged mode carries no tables");
    assert!(head.cached_tables().is_none(), "staged mode caches nothing");
    assert!(matches!(
        ChainedHead::try_new_fused(a, h, &fx.weight_refs(), &fx.bias_refs(), &fx.embedding_refs()),
        Err(ChainedHeadError::TableMemoryExceeded { bytes, max })
            if bytes == 3 * a * a * 4 && max == MAX_TABLE_BYTES
    ));
    // The Staged-mode primary dispatch IS the staged path, bit-identical.
    let classes = fx.classes();
    let mut scratch = HeadScratch::new(&head);
    let mut via_dispatch = vec![0.0f32; head.logits_len(fx.m)];
    let mut via_direct = vec![0.0f32; head.logits_len(fx.m)];
    head.forward_scored_into(&fx.hidden, &classes, &mut scratch, &mut via_dispatch)
        .expect("staged dispatch");
    head.forward_staged_scored_into(&fx.hidden, &classes, &mut scratch, &mut via_direct)
        .expect("staged direct");
    assert!(
        via_dispatch
            .iter()
            .zip(&via_direct)
            .all(|(&x, &y)| x.to_bits() == y.to_bits()),
        "the Staged-mode dispatch must BE the staged path, bit-identical"
    );
}

#[test]
fn cache_roundtrip_adopts_and_mismatches_refuse() {
    let fx = Fixture::new(3, 128, 32, 4, 0x64E);
    let head = fx.head();
    let cached = head.cached_tables().expect("fused caches");
    assert_eq!(cached.weights_digest, head.weights_digest());
    assert_eq!(cached.tables_digest, head.tables_digest());

    // Adopt: the digest law pins the pair tables; the adopted twin's
    // forwards are bit-identical.
    let adopted = ChainedHead::try_new_with_cached_tables(
        fx.a,
        fx.h,
        &fx.weight_refs(),
        &fx.bias_refs(),
        &fx.embedding_refs(),
        &cached,
    )
    .expect("adopt");
    assert_eq!(adopted.tables_digest(), head.tables_digest());
    let classes = fx.classes();
    let mut s1 = HeadScratch::new(&head);
    let mut s2 = HeadScratch::new(&adopted);
    let mut l1 = vec![0.0f32; head.logits_len(fx.m)];
    let mut l2 = vec![0.0f32; head.logits_len(fx.m)];
    head.forward_scored_into(&fx.hidden, &classes, &mut s1, &mut l1)
        .expect("built head");
    adopted
        .forward_scored_into(&fx.hidden, &classes, &mut s2, &mut l2)
        .expect("adopted head");
    assert!(
        l1.iter()
            .zip(&l2)
            .all(|(&x, &y)| x.to_bits() == y.to_bits())
    );

    // Wrong-shape cache refuses.
    let mut short = cached.clone();
    short.pair_tables.truncate(cached.pair_tables.len() - 1);
    assert!(matches!(
        ChainedHead::try_new_with_cached_tables(
            fx.a,
            fx.h,
            &fx.weight_refs(),
            &fx.bias_refs(),
            &fx.embedding_refs(),
            &short
        ),
        Err(ChainedHeadError::TableCacheShape { .. })
    ));

    // Foreign weights (one weight float moved) refuse the bind.
    let mut moved_weights = fx.weights.clone();
    moved_weights[0][0] += 0.25;
    let moved = Fixture {
        weights: moved_weights,
        ..fx.clone()
    };
    assert!(matches!(
        ChainedHead::try_new_with_cached_tables(
            fx.a,
            fx.h,
            &moved.weight_refs(),
            &fx.bias_refs(),
            &fx.embedding_refs(),
            &cached
        ),
        Err(ChainedHeadError::TableCacheMismatch { .. })
    ));

    // A tampered table blob (bit flip, same weights) fails the blob digest.
    let mut tampered = cached.clone();
    tampered.pair_tables[0] += 1.0;
    assert!(matches!(
        ChainedHead::try_new_with_cached_tables(
            fx.a,
            fx.h,
            &fx.weight_refs(),
            &fx.bias_refs(),
            &fx.embedding_refs(),
            &tampered
        ),
        Err(ChainedHeadError::TableCacheMismatch { .. })
    ));
}

// ── G2 timing cell (#[ignore]d; the i1258 pattern) — the RE-OPEN instrument
// for plan 644 (delegated verdict session 34a36959-df26-4798-bcee-561793634c3b,
// round 1 AGREE, 2026-12-15). Run at --release on an EXCLUSIVE quiet rig with
// bench_preflight PROVENANCE wrapping the invocation:
//
//   cargo test -p katgpt-core --release --features chained_head \
//     --test chained_head_gates g2_ -- --ignored --nocapture
//
// Arms: a = the FUSED forward, b = the clone-free STAGED comparator (T2b —
// the honest baseline), so `ratio b/a` = staged/fused = the SPEEDUP.
//
// History: the pre-registered bars (decode m=1 >= 1.25, scoring m=32 >=
// 1.15) MISSED on the Phase-1 arm — decode 0.7288/0.7241 on m3 (Bench 1002)
// and 0.6776 on bmo Exclusive (Bench 1003) — and the plan demoted; the
// asserts were dropped and this cell reported only. Root cause found by the
// owner-challenge re-read: at m=1 `groups = m / 4` = 0, so the fused arm
// never ran the NEON tile path AT ALL (the row fell to the scalar remainder
// loop) — the miss compared fused-without-NEON vs staged-with-NEON. The
// verdict re-opened the plan on the CLASS-change lever this comment named:
// the packed register-resident GEMV remainder arm is now landed in
// `nt_packed_neon`, and the SAME bars are re-enforced as asserts below (a
// class change re-registers the bars; it never retunes them). The naive
// allocating staged reference (the port's original shape — five Vecs per
// forward) is timed alongside as CONTEXT ONLY, never asserted as the win.
#[test]
#[ignore = "re-open instrument for plan 644 verdict 34a36959 --release on an exclusive quiet rig"]
fn g2_fused_vs_staged_timing_bars() {
    // ── decode posture: m = 1, the ports' shape K=3/A=256/h=64 ──
    const DECODE_ROUNDS: usize = 15;
    const DECODE_ITERS: usize = 200;
    let fx = Fixture::new(3, 256, 64, 8, 0x644);
    let head = fx.head();
    let logits_len = head.logits_len(1);
    // Shared arm state behind a RefCell — ab_median_ratio runs the (a, b)
    // chunks strictly sequentially, so the borrow never conflicts; the
    // per-call borrow cost is noise against a ~10 µs forward.
    struct DecodeState {
        scratch: HeadScratch,
        logits: Vec<f32>,
        sel: Vec<u16>,
        sink: u64,
    }
    let state = std::cell::RefCell::new(DecodeState {
        scratch: HeadScratch::new(&head),
        logits: vec![0.0f32; logits_len],
        sel: vec![0u16; head.k()],
        sink: 0,
    });
    // 8 data-dependent hidden rows (the harness law: vary the input by the
    // iteration index so the optimiser cannot hoist the arm out of the loop).
    let decode_arm = |arm_fused: bool, i: usize| {
        let st = &mut *state.borrow_mut();
        let DecodeState {
            scratch,
            logits,
            sel,
            sink,
        } = st;
        let row = i % fx.m;
        let h = &fx.hidden[row * fx.h..(row + 1) * fx.h];
        let mut rng = SplitMix64::new(i as u64 | 1);
        if arm_fused {
            head.sample_chained_into(h, &mut rng, scratch, logits, sel)
                .expect("fused decode");
        } else {
            head.forward_staged_decode_into(h, &mut rng, scratch, logits, sel)
                .expect("staged decode");
        }
        *sink = sink.wrapping_add(sel[0] as u64 ^ logits[logits_len - 1].to_bits() as u64);
    };
    let decode = ab_timing::ab_median_ratio(
        DECODE_ROUNDS,
        DECODE_ITERS,
        10,
        |i| decode_arm(true, i),
        |i| decode_arm(false, i),
    );
    decode.report("G2 decode m=1 (b = staged T2b, a = fused)");
    black_box(state.borrow().sink);

    // ── scoring posture: m = 32, bar >= 1.15 ──
    const SCORE_ROUNDS: usize = 15;
    const SCORE_ITERS: usize = 20;
    let fx32 = Fixture::new(3, 256, 64, 32, 0x644);
    let head32 = fx32.head();
    let l32 = head32.logits_len(fx32.m);
    struct ScoreState {
        scratch: HeadScratch,
        logits: Vec<f32>,
        sink: u64,
    }
    let state32 = std::cell::RefCell::new(ScoreState {
        scratch: HeadScratch::new(&head32),
        logits: vec![0.0f32; l32],
        sink: 0,
    });
    // 4 class books (data-dependent inputs per the harness law).
    let books: Vec<Vec<u16>> = (0..4)
        .map(|v| {
            (0..fx32.m * fx32.k)
                .map(|i| (((i / fx32.k) * 31 + (i % fx32.k) * 7 + v * 13) % fx32.a) as u16)
                .collect()
        })
        .collect();
    let score_arm = |arm_fused: bool, i: usize| {
        let st = &mut *state32.borrow_mut();
        let ScoreState {
            scratch,
            logits,
            sink,
        } = st;
        let book = &books[i % books.len()];
        if arm_fused {
            head32
                .forward_scored_into(&fx32.hidden, book, scratch, logits)
                .expect("fused scored");
        } else {
            head32
                .forward_staged_scored_into(&fx32.hidden, book, scratch, logits)
                .expect("staged scored");
        }
        *sink = sink.wrapping_add(logits[l32 - 1].to_bits() as u64);
    };
    let score = ab_timing::ab_median_ratio(
        SCORE_ROUNDS,
        SCORE_ITERS,
        10,
        |i| score_arm(true, i),
        |i| score_arm(false, i),
    );
    score.report("G2 scoring m=32 (b = staged T2b, a = fused)");
    black_box(state32.borrow().sink);

    // ── CONTEXT ONLY: the naive allocating staged reference (the port's
    // original shape — a hidden clone + per-stage logit Vecs). Never the
    // win; the gap is disclosed so the T2b baseline's honesty is visible.
    let hidden0: &[f32] = &fx.hidden[..fx.h];
    let naive = |i: usize| {
        // The port's shape: clone the hidden, axpy the embedding, one Vec
        // per stage head — five allocations per forward.
        let mut gh: Vec<f32> = hidden0.to_vec();
        let cls = i % fx.a;
        let e = &fx.embeddings[0][cls * fx.h..(cls + 1) * fx.h];
        for (gv, &ev) in gh.iter_mut().zip(e) {
            *gv += ev;
        }
        let mut sink = 0f32;
        let mut row = gh;
        for c in 0..3 {
            let w = &fx.weights[c];
            let b = &fx.biases[c];
            let mut lg = vec![0.0f32; fx.a];
            for ((acc, wrow), &bv) in lg.iter_mut().zip(w.chunks_exact(fx.h)).zip(b) {
                let mut acc_v = bv;
                for (wv, &rv) in wrow.iter().zip(&row) {
                    acc_v += wv * rv;
                }
                *acc = acc_v;
            }
            for &v in &lg {
                sink += v;
            }
            if c + 1 < 3 {
                let e2 = &fx.embeddings[c][cls * fx.h..(cls + 1) * fx.h];
                for (rv, &ev) in row.iter_mut().zip(e2) {
                    *rv += ev;
                }
            }
            black_box(&lg);
        }
        black_box(sink);
    };
    // Fixed-iteration Instant chunks, median of 5 (context, not a gate: the
    // interleaved treatment is reserved for the asserted pair).
    let mut samples: Vec<f64> = Vec::with_capacity(5);
    for chunk in 0..5 {
        let t = std::time::Instant::now();
        for i in chunk * 100..(chunk + 1) * 100 {
            naive(i);
        }
        samples.push(t.elapsed().as_nanos() as f64 / 100.0);
    }
    samples.sort_by(|x, y| x.total_cmp(y));
    println!(
        "   G2 CONTEXT (never the win): naive staged reference decode ~{:.0} ns/iter \
         (the T2b comparator is the honest baseline; the fused-vs-naive gap is \
         disclosed, not claimed)",
        samples[2]
    );

    // ── cache-fit arm: table build amortized vs N forwards, N in {1, 100, 1e4} ──
    let (wa, ba, ea) = (fx.weight_refs(), fx.bias_refs(), fx.embedding_refs());
    let build_us = ab_timing::best_of_us(2, 5, || {
        let t = std::time::Instant::now();
        let built = ChainedHead::try_new(fx.a, fx.h, &wa, &ba, &ea).expect("build");
        black_box(built.tables_digest());
        t.elapsed()
    });
    // Per-forward cost from the interleaved run's own totals (load-invariant).
    let fused_ns = decode.a_ns_per_iter();
    println!("   G2 cache-fit: table build ~{build_us:.0} us; fused forward ~{fused_ns:.0} ns");
    for &n in &[1usize, 100, 10_000] {
        let total_us = build_us + n as f64 * fused_ns / 1000.0;
        println!(
            "   G2 cache-fit N={n}: build+forwards ~{total_us:.0} us (build share {:.1}%)",
            100.0 * build_us / total_us
        );
    }

    // ── the bars — asserted AFTER every cell ran (verdict session 34a36959
    // r1: the m=32 scoring cell must produce its numbers even on a decode
    // miss). Re-enforced UNCHANGED on the landed class change; a miss here
    // demotes again, no silent keep. ──
    assert!(
        decode.median >= 1.25,
        "G2 decode MISS: fused speedup {:.4} < the pre-registered 1.25 bar — \
         the primitive DEMOTES (plan 644 demotion path; record the numbers \
         and close negative, no silent keep)",
        decode.median
    );
    assert!(
        score.median >= 1.15,
        "G2 scoring MISS: fused speedup {:.4} < the pre-registered 1.15 bar — \
         the primitive DEMOTES (plan 644 demotion path; record the numbers \
         and close negative, no silent keep)",
        score.median
    );
}
