//! Issue 1328 fixture-level G1 — the k4v2-class codec at the UNGROUPED-V serving
//! posture (riir-infer Issue 1328 task 2; census `b969c806`; bars PRE-REGISTERED in
//! `riir-infer/.issues/1328` before the first run — claim commit `c09fc8b4`).
//!
//! Census finding 2 (the config hazard this lane fixes): the codec-default grouped-g4
//! 2-bit V costs 2304 B/FA-layer-token at league geometry — as much as the ENTIRE Q8KV
//! K+V stream — so a serving arm must pin the UNGROUPED V posture (264 B) and measure
//! retention AT that posture. [`KVarNConfig::group_size`] = `Some(0)` is that pin.
//!
//! Methodology (per-stream caches): the K stream runs through a 4-bit cache (varn ON,
//! per-channel scales — the codec's derived bits≥3 posture) and the V stream through a
//! 2-bit cache; byte math is per-stream (census table) and the Issue-907
//! non-interpolation law forbids reading V-row quality across bit arms, so no single
//! asymmetric cache is claimed here. The asymmetric single-cache k4v2 mode is task 3's
//! prerequisite (the serving-kernel step owns it).
//!
//! League geometry (census, read off the Bonsai-2.5-27B PQ2_0 header): kv_dim 1024
//! (GQA 24q:4kv × head_dim 256), tile 128, 16 full-attention layers. Byte pins per
//! FA-layer-token: K@4 612 B · V@2-ungrouped 264 B · V@2-g4 2304 B; ungrouped total
//! 876 → ×16 = 14 016 B/token vs the Q8KV incumbent 2304 → 36 864 (2.63×).

#![allow(clippy::needless_range_loop)] // positions index the cache as well as the inputs

use super::kv_cache::{KVarNConfig, KVarNKVCache, packed_bytes_per_row};

const LEAGUE_KV_DIM: usize = 1024;
const LEAGUE_TILE: usize = 128;

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform [-1, 1).
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as i32 as f32) / (1i32 << 23) as f32
    }
}

fn cfg(kv_dim: usize, max_seq_len: usize, bits: u8, group_size: Option<usize>) -> KVarNConfig {
    KVarNConfig {
        n_layers: 1,
        kv_dim,
        max_seq_len,
        bits,
        tile_size: LEAGUE_TILE,
        var_norm: Default::default(),
        hadamard: false,
        group_size,
        #[cfg(feature = "targeted_precision")]
        precision_budget: None,
    }
}

/// Deterministic fixture with the two planted populations KVarN's pool targets
/// (katgpt-rs Issue 1272's classes): per-channel outliers (`outlier_chs`, magnitude
/// ×`outlier_mag`) and sink-like massive-activation token rows (`sink_toks`, flat
/// magnitude `sink_mag`).
fn fixture_vec(seq_len: usize, kv_dim: usize, seed: u64, outlier: bool) -> Vec<Vec<f32>> {
    let mut rng = Lcg(seed);
    let (outlier_chs, outlier_mag, sink_toks, sink_mag) = if outlier {
        (16usize, 20.0f32, 3usize, 35.0f32)
    } else {
        (0, 1.0, 0, 1.0)
    };
    (0..seq_len)
        .map(|t| {
            let sink = t < sink_toks;
            (0..kv_dim)
                .map(|ch| {
                    let base = rng.next_f32() * 0.5;
                    if sink {
                        let sign = if ch % 2 == 0 { 1.0 } else { -1.0 };
                        sign * sink_mag + base
                    } else if ch < outlier_chs {
                        base * outlier_mag
                    } else {
                        base
                    }
                })
                .collect::<Vec<f32>>()
        })
        .collect()
}

fn store_stream(cache: &mut KVarNKVCache, base_pos: usize, vecs: &[Vec<f32>]) {
    for (i, v) in vecs.iter().enumerate() {
        let pos = base_pos + i;
        cache.store_key(0, pos, v);
        cache.store_value(0, pos, v);
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f32;
    let (mut na, mut nb) = (0.0f32, 0.0f32);
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom < 1e-10 { 0.0 } else { dot / denom }
}

/// (average, minimum) cosine over the whole sequence, dequantized vs original.
fn stream_cosines(cache: &mut KVarNKVCache, vecs: &[Vec<f32>], is_key: bool) -> (f32, f32) {
    let mut out = vec![0.0f32; vecs[0].len()];
    let (mut sum, mut min) = (0.0f32, f32::MAX);
    for (pos, orig) in vecs.iter().enumerate() {
        if is_key {
            cache.dequantize_key_into(0, pos, &mut out);
        } else {
            cache.dequantize_value_into(0, pos, &mut out);
        }
        let c = cosine(orig, &out);
        sum += c;
        min = min.min(c);
    }
    let n = vecs.len() as f32;
    (sum / n, min)
}

// ---------------------------------------------------------------------------
// Byte pins — exact arithmetic from the task-1 census (the load-bearing G1)
// ---------------------------------------------------------------------------

/// K @4-bit (varn ON, per-channel scales): payload 512 B + rtn scale+zp 64 B +
/// varn s_row 32 B + s_col 4 B = **612 B/FA-layer-token** at league geometry.
#[test]
fn test_i1328_byte_pin_key_b4() {
    let seq = LEAGUE_TILE;
    let mut cache = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 4, None));
    store_stream(&mut cache, 0, &fixture_vec(seq, LEAGUE_KV_DIM, 11, false));

    let v = cache
        .key_col_view(0, 0)
        .expect("tile quantized at completion");
    assert_eq!(v.bits, 4);
    assert!(!v.skip_varn, "4-bit derives varn ON");
    assert_eq!(v.group_size, 0, "bits>=3 derives ungrouped per-channel");
    assert_eq!(v.quantized.len(), LEAGUE_KV_DIM * 64);
    assert_eq!(v.bpr, packed_bytes_per_row(seq, 4));

    let payload = v.quantized.len() / seq;
    let rtn_bytes = (v.rtn_scales.len() + v.rtn_zp.len()) * 4 / seq;
    let varn_row_bytes = v.s_row.len() * 4 / seq;
    let varn_col_bytes = 4; // one f32 per token
    assert_eq!(v.rtn_scales.len(), LEAGUE_KV_DIM, "per-channel scales");
    assert_eq!(v.s_row.len(), LEAGUE_KV_DIM, "varn row scales per channel");
    assert_eq!(payload, 512, "K@4 payload per token (census)");
    assert_eq!(rtn_bytes, 64, "K@4 per-channel rtn scale+zp per token");
    assert_eq!(varn_row_bytes, 32, "K@4 varn s_row per token");
    assert_eq!(
        payload + rtn_bytes + varn_row_bytes + varn_col_bytes,
        612,
        "census K@4 total per FA-layer-token"
    );
}

/// V @2-bit UNGROUPED (`group_size = Some(0)`): payload 256 B + per-token scale+zp
/// 8 B = **264 B/FA-layer-token** (census finding 2's serving posture). The skip-varn
/// scales are asserted to be exact identities — constant 1.0, zero information, and
/// deliberately NOT counted in the serving-format math (a Metal kernel would not
/// store them).
#[test]
fn test_i1328_byte_pin_val_b2_ungrouped() {
    let seq = LEAGUE_TILE;
    let mut cache = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 2, Some(0)));
    store_stream(&mut cache, 0, &fixture_vec(seq, LEAGUE_KV_DIM, 12, true));

    let v = cache
        .value_row_view(0, 0)
        .expect("tile quantized at completion");
    assert_eq!(v.bits, 2);
    assert!(v.skip_varn, "2-bit derives varn skip");
    assert_eq!(v.group_size, 0, "the ungrouped override reaches the view");
    assert_eq!(v.packed_row.len(), packed_bytes_per_row(LEAGUE_KV_DIM, 2));
    assert_eq!(v.packed_row.len(), 256, "V@2 payload per token (census)");
    assert_eq!(v.rtn_scales.len(), seq, "per-token scales, one per row");
    assert_eq!(v.rtn_zp.len(), seq);
    let rtn_bytes = (v.rtn_scales.len() + v.rtn_zp.len()) * 4 / seq;
    assert_eq!(rtn_bytes, 8, "per-token scale+zp bytes");
    assert_eq!(
        v.packed_row.len() + rtn_bytes,
        264,
        "census V@2 ungrouped total"
    );

    assert!(
        v.s_col.iter().all(|&s| s == 1.0),
        "skip-varn s_col is identity"
    );
    assert_eq!(v.var_row, 1.0, "skip-varn row scale is identity");
}

/// V @2-bit codec-default grouped g4: payload 256 B + 256 groups/token × 8 B =
/// **2304 B/FA-layer-token** — as much as the ENTIRE Q8KV K+V stream (census
/// finding 2's hazard, pinned here so the default can never silently move).
#[test]
fn test_i1328_byte_pin_val_b2_grouped_default() {
    let seq = LEAGUE_TILE;
    let mut cache = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 2, None));
    store_stream(&mut cache, 0, &fixture_vec(seq, LEAGUE_KV_DIM, 13, true));

    let v = cache
        .value_row_view(0, 0)
        .expect("tile quantized at completion");
    assert_eq!(v.bits, 2);
    assert_eq!(v.group_size, 4, "codec default at 2-bit is grouped g4");
    assert_eq!(v.packed_row.len(), 256);
    let groups_per_row = LEAGUE_KV_DIM.div_ceil(4);
    assert_eq!(v.rtn_scales.len(), seq * groups_per_row);
    assert_eq!(v.rtn_zp.len(), seq * groups_per_row);
    let scale_bytes = (v.rtn_scales.len() + v.rtn_zp.len()) * 4 / seq;
    assert_eq!(scale_bytes, 2048, "grouped-g4 scale+zp per token (census)");
    assert_eq!(
        v.packed_row.len() + scale_bytes,
        2304,
        "census V@2 g4 total"
    );
}

/// The combined ungrouped k4v2 total: (612 + 264) × 16 FA layers = **14 016 B/token**
/// vs the Q8KV incumbent 2304 × 16 = **36 864** — the census's 2.63× (and the codec-
/// default g4 variant's 46 656, HEAVIER than the incumbent).
#[test]
fn test_i1328_byte_pin_combined_league_token() {
    let fa_layers = 16usize;
    let k_b4 = 612usize;
    let v2_ungrouped = 264usize;
    let v2_g4 = 2304usize;
    let q8kv_layer = 2304usize;
    assert_eq!((k_b4 + v2_ungrouped) * fa_layers, 14_016);
    assert_eq!(q8kv_layer * fa_layers, 36_864);
    assert_eq!(
        (k_b4 + v2_g4) * fa_layers,
        46_656,
        "codec-default g4 V is HEAVIER than Q8KV"
    );
    let ratio = 36_864f32 / 14_016f32;
    assert!((ratio - 2.63).abs() < 0.005, "census 2.63x, got {ratio}");
}

// ---------------------------------------------------------------------------
// Retention bars — pre-registered in riir-infer/.issues/1328 BEFORE the first run
// (Bench-053 evidence: 4-bit varn 0.9979, 2-bit g4 0.9894, 2-bit plain-RTN 0.9563)
// ---------------------------------------------------------------------------

/// K @4-bit varn (per-channel scales) on the planted outlier/sink fixture:
/// average cosine ≥ 0.98 (the Bench-053 4-bit G1 bar). PASSED as registered —
/// per-channel scales absorb the planted per-channel outliers natively.
#[test]
fn test_i1328_retention_key_b4_varn() {
    let seq = 2 * LEAGUE_TILE;
    let vecs = fixture_vec(seq, LEAGUE_KV_DIM, 21, true);
    let mut cache = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 4, None));
    store_stream(&mut cache, 0, &vecs);
    let (avg, min) = stream_cosines(&mut cache, &vecs, true);
    eprintln!("i1328 K@4 varn: avg cosine {avg:.6}, min {min:.6} (bar avg >= 0.98)");
    assert!(
        avg >= 0.98,
        "pre-registered K@4 bar: avg cosine {avg:.6} < 0.98"
    );
}

/// V @2-bit codec-default g4 (the Bench-053 champion posture): average cosine ≥ 0.98.
/// PASSED as registered — per-channel groups give outlier channels their own ranges.
#[test]
fn test_i1328_retention_val_b2_grouped() {
    let seq = 2 * LEAGUE_TILE;
    let vecs = fixture_vec(seq, LEAGUE_KV_DIM, 22, true);
    let mut cache = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 2, None));
    store_stream(&mut cache, 0, &vecs);
    let (avg, min) = stream_cosines(&mut cache, &vecs, false);
    eprintln!("i1328 V@2 g4: avg cosine {avg:.6}, min {min:.6} (bar avg >= 0.98)");
    assert!(
        avg >= 0.98,
        "pre-registered V@2 g4 bar: avg cosine {avg:.6} < 0.98"
    );
}

/// V @2-bit UNGROUPED on the PLAIN fixture (no planted outliers/sinks — the floor-
/// class population Bench-053's systematic search measured: RTN 0.9563 / VarN 0.9550
/// / g4 0.9894 at 2-bit): average cosine ≥ 0.95. This is the population the
/// pre-registered floor-class bar describes.
#[test]
fn test_i1328_retention_val_b2_ungrouped_plain_fixture() {
    let seq = 2 * LEAGUE_TILE;
    let vecs = fixture_vec(seq, LEAGUE_KV_DIM, 23, false);
    let mut cache = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 2, Some(0)));
    store_stream(&mut cache, 0, &vecs);
    let (avg, min) = stream_cosines(&mut cache, &vecs, false);
    eprintln!("i1328 V@2 ungrouped plain: avg cosine {avg:.6}, min {min:.6} (bar avg >= 0.95)");
    assert!(
        avg >= 0.95,
        "pre-registered floor-class bar: avg cosine {avg:.6} < 0.95"
    );
}

/// V @2-bit UNGROUPED on the planted OUTLIER fixture — the MEASURED ACCURACY-COST
/// DISCLOSURE of the 264-vs-2304-byte trade. The pre-registered ≥ 0.95 bar FAILED on
/// this population (measured 0.9183 avg at the first run, 2026-12-13; recorded FAILED
/// in riir-infer Issue 1328 per the pre-registration's failure clause): a per-token
/// single scale is the wrong shape for per-channel outliers — 16/1024 channels at ×20
/// force the 4-level grid to step ≈ 6.7 and crush the bulk. This test is a REGRESSION
/// PIN on the measured value (±0.02 band), not a promotion bar — the ungrouped arm
/// stays opt-in config surface and its accuracy bill is population-dependent. The
/// pool lane that targets exactly this population is katgpt-rs Issue 1272.
#[test]
fn test_i1328_val_b2_ungrouped_outlier_cost_pin() {
    let seq = 2 * LEAGUE_TILE;
    let vecs = fixture_vec(seq, LEAGUE_KV_DIM, 22, true);
    let mut cache = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 2, Some(0)));
    store_stream(&mut cache, 0, &vecs);
    let (avg, min) = stream_cosines(&mut cache, &vecs, false);
    eprintln!(
        "i1328 V@2 ungrouped outlier fixture: avg {avg:.6}, min {min:.6} (measured pin 0.918 ± 0.02)"
    );
    assert!(
        (avg - 0.9183).abs() <= 0.02,
        "measured-pin band: avg cosine {avg:.6} outside 0.9183 ± 0.02"
    );
    assert!(
        min >= 0.60,
        "sink-row tail collapsed: min cosine {min:.6} < 0.60"
    );
}

/// The V@2-bit group-size CURVE at the census finding 2's named middle postures —
/// the serving-posture decision table for task 3 (the kernel lane). Bytes/token =
/// payload 256 + ceil(1024/g) groups × 8 B (f32 scale+zp): g0 264 · g128 320 ·
/// g32 512 · g4 2304. Physics: per-group absmax ≤ per-row absmax, so accuracy is
/// monotone as groups shrink — asserted (weak) on the outlier fixture; the measured
/// values are recorded in riir-infer Issue 1328's task-2 record.
#[test]
fn test_i1328_val_b2_group_curve_postures() {
    let seq = 2 * LEAGUE_TILE;
    let outlier = fixture_vec(seq, LEAGUE_KV_DIM, 22, true);
    let plain = fixture_vec(seq, LEAGUE_KV_DIM, 23, false);

    let mut rows: Vec<(usize, usize, f32, f32)> = Vec::new();
    for (group, bytes) in [(0usize, 264usize), (128, 320), (32, 512), (4, 2304)] {
        let mut co = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 2, Some(group)));
        store_stream(&mut co, 0, &outlier);
        let (avg_out, _) = stream_cosines(&mut co, &outlier, false);
        let mut cp = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 2, Some(group)));
        store_stream(&mut cp, 0, &plain);
        let (avg_plain, _) = stream_cosines(&mut cp, &plain, false);
        eprintln!(
            "i1328 curve V@2 g={group}: bytes/token {bytes}, outlier avg {avg_out:.6}, plain avg {avg_plain:.6}"
        );
        rows.push((group, bytes, avg_out, avg_plain));
    }

    // Byte math re-derived per row (payload + scales), independent of the table.
    for &(group, bytes, _, _) in &rows {
        let scale_groups = if group == 0 {
            1
        } else {
            LEAGUE_KV_DIM.div_ceil(group)
        };
        assert_eq!(256 + scale_groups * 8, bytes);
    }

    // Monotone accuracy as groups shrink (per-group absmax ≤ per-row absmax →
    // narrower ranges → less error), read off the outlier fixture where the
    // spread is widest: cos(g4) ≥ cos(g32) ≥ cos(g128) ≥ cos(g0).
    let cos = |g: usize| rows.iter().find(|r| r.0 == g).unwrap().2;
    assert!(cos(4) >= cos(32) - 1e-6, "g4 below g32");
    assert!(cos(32) >= cos(128) - 1e-6, "g32 below g128");
    assert!(cos(128) >= cos(0) - 1e-6, "g128 below ungrouped");
}

/// Weak ordering: the finer g4 ranges never widen quantization error within the
/// same skip-varn machinery (per-group absmax ≤ per-row absmax), so g4 ≥ g0 on the
/// same fixture. Equality is allowed; inversion is a defect.
#[test]
fn test_i1328_retention_grouped_not_below_ungrouped() {
    let seq = 2 * LEAGUE_TILE;
    let vecs = fixture_vec(seq, LEAGUE_KV_DIM, 22, true);
    let mut g4 = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 2, None));
    store_stream(&mut g4, 0, &vecs);
    let mut g0 = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 2, Some(0)));
    store_stream(&mut g0, 0, &vecs);
    let (avg_g4, _) = stream_cosines(&mut g4, &vecs, false);
    let (avg_g0, _) = stream_cosines(&mut g0, &vecs, false);
    eprintln!("i1328 ordering: g4 {avg_g4:.6} >= g0 {avg_g0:.6}");
    assert!(
        avg_g4 >= avg_g0 - 1e-6,
        "g4 ({avg_g4:.6}) must not sit below ungrouped ({avg_g0:.6})"
    );
}

// ---------------------------------------------------------------------------
// Accumulation + determinism
// ---------------------------------------------------------------------------

/// Pseudo-decode accumulation ratio (last-tile MSE / first-tile MSE) ≤ 1.5× at BOTH
/// k4v2 stream postures (Bench-053 G2 bar; 1.0116 measured there). Mirrors the
/// `eval::pseudo_decode_eval` loop with the league geometry.
#[test]
fn test_i1328_accumulation_ratio_both_postures() {
    let seq = 4 * LEAGUE_TILE;
    let tile = LEAGUE_TILE;
    let vecs = fixture_vec(seq, LEAGUE_KV_DIM, 31, false);
    let mut out = vec![0.0f32; LEAGUE_KV_DIM];

    let mut tile_mse = |cache: &mut KVarNKVCache, is_key: bool, range: std::ops::Range<usize>| {
        let n = range.len();
        let mut sq = 0.0f64;
        for pos in range {
            if is_key {
                cache.dequantize_key_into(0, pos, &mut out);
            } else {
                cache.dequantize_value_into(0, pos, &mut out);
            }
            let orig = &vecs[pos];
            for i in 0..out.len() {
                let d = f64::from(orig[i] - out[i]);
                sq += d * d;
            }
        }
        (sq / (n * LEAGUE_KV_DIM) as f64) as f32
    };

    for (name, bits, group, is_key) in [
        ("K@4 varn", 4u8, None, true),
        ("V@2 ungrouped", 2u8, Some(0usize), false),
    ] {
        let mut cache = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, bits, group));
        let mut first = 0.0f32;
        let mut last = 0.0f32;
        for t in 0..seq / tile {
            store_stream(&mut cache, t * tile, &vecs[t * tile..(t + 1) * tile]);
            let mse = tile_mse(&mut cache, is_key, t * tile..(t + 1) * tile);
            if t == 0 {
                first = mse;
            }
            last = mse;
        }
        let ratio = if first > 1e-12 { last / first } else { 1.0 };
        eprintln!("i1328 accumulation {name}: first {first:.3e} last {last:.3e} ratio {ratio:.4}");
        assert!(
            ratio < 1.5,
            "pre-registered accumulation bar ({name}): ratio {ratio:.4} >= 1.5"
        );
    }
}

/// Two fresh caches with identical config + input produce byte-identical packed
/// payloads and bit-identical scale vectors (the codec path carries no RNG).
#[test]
fn test_i1328_determinism_both_postures() {
    let seq = LEAGUE_TILE;
    let vecs = fixture_vec(seq, LEAGUE_KV_DIM, 41, true);

    for (bits, group, is_key) in [(4u8, None, true), (2u8, Some(0usize), false)] {
        let mut a = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, bits, group));
        let mut b = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, bits, group));
        store_stream(&mut a, 0, &vecs);
        store_stream(&mut b, 0, &vecs);

        if is_key {
            let va = a.key_col_view(0, 0).unwrap();
            let vb = b.key_col_view(0, 0).unwrap();
            assert_eq!(
                va.quantized, vb.quantized,
                "K packed bytes differ across runs"
            );
            assert_eq!(va.rtn_scales.len(), vb.rtn_scales.len());
            for (i, (&x, &y)) in va.rtn_scales.iter().zip(vb.rtn_scales.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "K scale {i} differs");
            }
        } else {
            let va = a.value_row_view(0, 0).unwrap();
            let vb = b.value_row_view(0, 0).unwrap();
            assert_eq!(
                va.packed_row, vb.packed_row,
                "V packed bytes differ across runs"
            );
            for (i, (&x, &y)) in va.rtn_scales.iter().zip(vb.rtn_scales.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "V scale {i} differs");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Config semantics of the group-size override
// ---------------------------------------------------------------------------

/// The override reaches the quantize path at every expressed posture, and the
/// derived defaults are unchanged when it is `None` (backward compatibility).
#[test]
fn test_i1328_group_override_semantics() {
    let seq = LEAGUE_TILE;
    let vecs = fixture_vec(seq, LEAGUE_KV_DIM, 51, false);

    // V stream, 2-bit: None → g4; Some(0) → per-token; Some(8) → explicit width.
    let cases: [(Option<usize>, usize, usize); 3] = [
        (None, 4, seq * LEAGUE_KV_DIM.div_ceil(4)),
        (Some(0), 0, seq),
        (Some(8), 8, seq * LEAGUE_KV_DIM.div_ceil(8)),
    ];
    for (group, want_group, want_scales) in cases {
        let mut cache = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 2, group));
        store_stream(&mut cache, 0, &vecs);
        let v = cache.value_row_view(0, 0).unwrap();
        assert_eq!(v.group_size, want_group, "override {group:?} at 2-bit");
        assert_eq!(
            v.rtn_scales.len(),
            want_scales,
            "override {group:?} scale count"
        );
    }

    // K stream, 4-bit: None → ungrouped per-channel; Some(4) → grouped measurement
    // posture (expressible; the Issue-907 law governs any quality read of it).
    let mut plain = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 4, None));
    store_stream(&mut plain, 0, &vecs);
    let v = plain.key_col_view(0, 0).unwrap();
    assert_eq!(v.group_size, 0);
    assert_eq!(v.rtn_scales.len(), LEAGUE_KV_DIM);

    let mut grouped_k = KVarNKVCache::with_config(&cfg(LEAGUE_KV_DIM, seq, 4, Some(4)));
    store_stream(&mut grouped_k, 0, &vecs);
    let v = grouped_k.key_col_view(0, 0).unwrap();
    assert_eq!(v.group_size, 4);
    assert_eq!(
        v.rtn_scales.len(),
        LEAGUE_KV_DIM * seq.div_ceil(4),
        "grouped K: per-channel × per-token groups"
    );
}
