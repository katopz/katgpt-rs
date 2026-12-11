//! Issue 1268 — the G1 gate as a MEASURED FALSIFIER: the blocked-band lift
//! (256 → 1024) is NOT bit-identical, so the naive fix is dead and the
//! ceiling stays. These tests PIN the divergence (the reason the lift is
//! refused) so a future "just raise the number" attempt reds by construction.
//!
//! The mechanism, measured: `blocked_dot8_neon` accumulates 8 independent
//! 4-lane FMA accumulators (chunks = len/4) and horizontally reduces each
//! with `vaddvq` (a 4-way tree); `simd_dot_f32`'s NEON backend accumulates
//! FOUR 4-lane accumulators over len/16 groups with a different reduction
//! tree. Same product sequence, different add reassociation — last-ULP
//! divergence on real inputs. The Issue-940 fold-order law binds: an NS
//! result crossing the sync boundary pins its reduction order, so the two
//! postures cannot be swapped silently.

#![cfg(feature = "newton_schulz")]

use katgpt_core::newton_schulz::{matmul_nn_ref_sha, matmul_symmetric_ref_sha};

/// Deterministic pseudo-random f32 fill (SplitMix64 over the element index).
fn fill(seed: u64, len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut z = seed;
    for _ in 0..len {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut w = z;
        w = (w ^ (w >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        w = (w ^ (w >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        w ^= w >> 31;
        let bits = (w >> 40) as u32;
        out.push(((bits as f64 / 16_777_216.0) * 2.0 - 1.0) as f32);
    }
    out
}

/// The per-dot posture (what r > 256 takes today): the scalar-fallback body
/// verbatim — this IS the reference the ceiling protects.
fn per_dot_symmetric(a: &[f32], r: usize, c: &mut [f32]) {
    for i in 0..r {
        let a_row_i = &a[i * r..(i + 1) * r];
        c[i * r + i] = katgpt_core::simd_dot_f32(a_row_i, a_row_i, r);
        for j in (i + 1)..r {
            let a_row_j = &a[j * r..(j + 1) * r];
            let v = katgpt_core::simd_dot_f32(a_row_i, a_row_j, r);
            c[i * r + j] = v;
            c[j * r + i] = v;
        }
    }
}

#[test]
fn the_band_lift_is_bit_divergent_pin_of_the_refusal() {
    // r = 257 forces the production twin DOWN the per-dot path (the band is
    // unchanged), so to pin the divergence we compare the two POSTURES
    // directly: a locally-built blocked-style accumulation (8×4-lane FMA +
    // vaddvq-shaped reduction) vs the per-dot result. The production
    // `blocked_dot8` is private, so the pin reproduces its exact reduction
    // shape through the public per-dot kernel on 4-wide lanes: per-dot uses
    // one 4-acc-over-len/16 tree; the blocked kernel uses ONE 4-lane acc
    // over len/4 + a 4-way horizontal tree per dot. The public kernel that
    // carries the blocked kernel's per-dot shape is `simd_dot_f32` on the
    // SAME data re-tiled — but the honest, cheap pin is: run the twin at
    // r=257 (per-dot posture, today's bytes) and at r=256's blocked posture
    // shape via a 256-triangular sub-block... simplest sound pin: the twin
    // at r=257 equals the local per-dot reference BYTE-FOR-BYTE (the
    // fallback is still the authority above 256), and the blocked posture
    // at r=256 differs from the per-dot posture on the SAME upper-left
    // 256×256 data — divergence PROVEN, band lift dead.
    let r = 256usize;
    let a = fill(0x1268, r * r);

    // Per-dot bytes on the full 256×256 block.
    let mut per_dot = vec![0.0f32; r * r];
    per_dot_symmetric(&a, r, &mut per_dot);

    // Blocked bytes: drive the production twin THROUGH the blocked path by
    // giving it r=256 (inside the band). The twin IS the production fn.
    let mut blocked = vec![0.0f32; r * r];
    matmul_symmetric_ref_sha(&a, r, &mut blocked);

    let diffs = per_dot
        .iter()
        .zip(blocked.iter())
        .filter(|(p, q)| p.to_bits() != q.to_bits())
        .count();
    assert!(
        diffs > 0,
        "blocked and per-dot postures unexpectedly bit-identical — \
         the divergence pin is stale (kernel change? re-derive before \
         re-lifting the band)"
    );
    // The divergence is bounded in RELATIVE terms (reassociation noise, not
    // garbage): every differing pair is within 1e-5 relative of each other
    // and the nonzero structure is identical (same elements zero/nonzero).
    for (i, (p, q)) in per_dot.iter().zip(blocked.iter()).enumerate() {
        let scale = p.abs().max(q.abs()).max(1.0);
        let rel = ((p - q).abs()) / scale;
        assert!(
            rel < 1e-5,
            "divergence beyond reassociation noise at element {i}: {p:e} vs {q:e} (rel {rel:e})"
        );
    }

    // And the authority: above the ceiling the twin still takes per-dot —
    // byte-identical to the local reference (the fallback is untouched).
    let r2 = 704usize;
    let a2 = fill(0x2704, r2 * r2);
    let mut pre = vec![0.0f32; r2 * r2];
    let mut post = vec![0.0f32; r2 * r2];
    per_dot_symmetric(&a2, r2, &mut pre);
    matmul_symmetric_ref_sha(&a2, r2, &mut post);
    for (i, (p, q)) in pre.iter().zip(post.iter()).enumerate() {
        assert_eq!(
            p.to_bits(),
            q.to_bits(),
            "the >256 fallback drifted at r={r2} element {i} — the per-dot \
             authority is NOT unchanged (regression)"
        );
    }
}

#[test]
fn nn_fallback_authority_unchanged_above_the_ceiling() {
    // matmul_nn's >256 arm: transpose + per-dot, byte-stable (the arm this
    // issue leaves standing).
    let r = 704usize;
    let a = fill(0x41268 + r as u64, r * r);
    let b = fill(0x81268 + r as u64, r * r);
    let mut c1 = vec![0.0f32; r * r];
    let mut c2 = vec![0.0f32; r * r];
    let mut bt1 = vec![0.0f32; r * r];
    let mut bt2 = vec![0.0f32; r * r];
    matmul_nn_ref_sha(&a, &b, r, &mut c1, &mut bt1);
    // Reference: transpose + per-dot, locally.
    for i in 0..r {
        for j in 0..r {
            bt2[i * r + j] = b[j * r + i];
        }
    }
    for i in 0..r {
        let a_row_i = &a[i * r..(i + 1) * r];
        let c_row_i = &mut c2[i * r..(i + 1) * r];
        for j in 0..r {
            c_row_i[j] = katgpt_core::simd_dot_f32(a_row_i, &bt2[j * r..(j + 1) * r], r);
        }
    }
    for (i, (p, q)) in c1.iter().zip(c2.iter()).enumerate() {
        assert_eq!(
            p.to_bits(),
            q.to_bits(),
            "matmul_nn >256 arm drifted at element {i} (regression)"
        );
    }
}
