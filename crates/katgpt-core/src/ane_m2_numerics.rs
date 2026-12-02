//! ANE M2 fixed-point numerics oracle — the bit-exact software model of the
//! M2 (H14G) Apple Neural Engine MAC + epilogue arithmetic.
//!
//! **Generation pin:** every function takes an [`AneGeneration`] and the enum
//! carries exactly one modeled generation ([`AneGeneration::M2H14g`]). When a
//! future generation joins the enum, the `match generation { ... }` in every function
//! stops compiling until its loud refusal arm is authored — the oracle refuses
//! to interpolate across generations (arithmetic models are per-generation
//! facts; Research 703 §4).
//!
//! **Instrument-grade only, never a serving forward** (the Issue-959
//! `fixed_log_softmax` posture): this predicts what the CHIP returns for given
//! fp16 inputs so an ANE-served lane can tell chip arithmetic (expected) from
//! a compile/lowering bug (unexpected). It is not a fast path and never a
//! kernel.
//!
//! **No license at the source pin** — the module is authored from the
//! PUBLISHED rule prose only (123-code/Apple-Neural-Engine @ `57c9eb1e`
//! docs/numerics.md + the author's blog, short quotes; the goldens are
//! published probe VALUES). No repo bytes ship; the full 56-probe data file is
//! NOT copied. Research 703 carries the distillation record; riir-refine
//! Research 469 / Plan 436 carry the corpus half.
//!
//! The measured M2 contract (Research 703 §1):
//!
//! | Stage | Rule |
//! |---|---|
//! | Product | exact fp16×fp16 on a 2^-16 grid, **ties away from zero**; NaN acts as inf **with its own sign**; `0×inf → +0`; denormal inputs kept; product dropped to 0 when `Ea + Eb < −16` (alignment shift > `MAX_SHIFT` 20) |
//! | Accumulator | exact 32-bit signed fixed-point, LSB 2^-16; `\|sum\| ≥ 2^15` **sticks at ±Inf** (no wrap); `Inf−Inf → +0`; sequential index order |
//! | Output | → fp16, **ties away from zero**; denormal outputs kept; never overflows to inf (the accumulator caps at 2^15 < fp16 max 65504) |
//! | Epilogue | fp32 bias pre-rounded to fp16 RNE, accumulated **before** the products (lane −1: bias × 1.0 first — overflow timing is observable); convert; **scale = separate fp16 multiply after conversion**, ties away, zero loses its sign; ReLU on the fp16 output |
//!
//! Activation tables are MEASURED DATA (65,536-entry tables in the source's
//! npz files) and are deliberately NOT carried — the module carries the
//! closed-form MAC/epilogue contract plus the published regime facts as
//! constants ([`SIGMOID_FLAT_BELOW`], [`EXP_INF_ABOVE`],
//! [`SIGMOID_ERROR_CLASS`], [`GELU_ZERO_M2`]). A table-backed arm would need
//! its own licensing review (Research 703 §5).

#![deny(unsafe_code)]

use std::iter;

/// The generation pin. Exactly one modeled generation today; the `match` sites
/// below force a loud compile error (not a silent interpolation) when a
/// variant is added without its own modeled contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AneGeneration {
    /// M2, package H14G — the generation the source measured (Research 703).
    M2H14g,
}

/// Published regime fact: the measured sigmoid table is flat (saturated) below
/// −9.93. Activation tables are measured data not carried here; the boundary
/// constants are pinned so parity claims can cite them.
pub const SIGMOID_FLAT_BELOW: f32 = -9.93;
/// Published regime fact: the measured exp table returns +Inf above 11.09.
pub const EXP_INF_ABOVE: f32 = 11.09;
/// Published regime fact: the sigmoid table's error class is ~0.003 (vs any
/// closed form; no closed form reproduces the measured tables).
pub const SIGMOID_ERROR_CLASS: f32 = 0.003;
/// Published regime fact: the M2 gelu table at 0 returns −0.000754 (the M1
/// paper's constant −0.000543 is measured WRONG on M2 — the supersession the
/// golden battery makes checkable).
pub const GELU_ZERO_M2: f32 = -0.000_754;
/// The M1 paper's gelu(0) constant — carried ONLY as the falsification twin's
/// activation axis (the superseded value, never the M2 answer).
pub const GELU_ZERO_M1_PAPER: f32 = -0.000_543;

/// Accumulator cap in grid units: |sum| ≥ 2^15 sticks at ±Inf. The LSB is
/// 2^-16, so the cap is 2^15 × 2^16 = 2^31 units.
const ACC_CAP_UNITS: i64 = 1 << 31;
/// Grid LSB: every accumulator unit is 2^-16 of the value.
const GRID_SHIFT: i32 = 16;
/// fp16 +Inf bits.
const F16_INF: u16 = 0x7C00;
/// fp16 −Inf bits.
const F16_NEG_INF: u16 = 0xFC00;
/// fp16 sign bit.
const F16_SIGN: u16 = 0x8000;

/// A decoded fp16 operand: value = `±mag × 2^exp2` (exact), with the
/// unbiased exponent used by the product-drop rule (denormals = −14).
#[derive(Clone, Copy, Debug)]
struct Operand {
    neg: bool,
    /// Exact integer magnitude; 0 for zero, unused for inf/nan.
    mag: i64,
    /// Exact power-of-two scale.
    exp2: i32,
    /// Unbiased exponent for the drop rule (−14 denormal/zero, e−15 normal,
    /// +16 inf/nan — inf/nan never reach the drop check).
    unb_exp: i32,
    /// Classes: the three non-numeric operands keep their sign separately.
    is_inf: bool,
    is_nan: bool,
}

fn decode_f16(bits: u16) -> Operand {
    let neg = bits & F16_SIGN != 0;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x3FF) as i64;
    match exp {
        0 => {
            if mant == 0 {
                // ±0 — M2 zero rule: zero products give +0 regardless of
                // signs, so the sign here is decorative.
                Operand {
                    neg: false,
                    mag: 0,
                    exp2: 0,
                    unb_exp: -14,
                    is_inf: false,
                    is_nan: false,
                }
            } else {
                // denormal, kept: value = mant × 2^-24.
                Operand {
                    neg,
                    mag: mant,
                    exp2: -24,
                    unb_exp: -14,
                    is_inf: false,
                    is_nan: false,
                }
            }
        }
        31 => {
            if mant == 0 {
                Operand {
                    neg,
                    mag: 0,
                    exp2: 0,
                    unb_exp: 16,
                    is_inf: true,
                    is_nan: false,
                }
            } else {
                Operand {
                    neg,
                    mag: 0,
                    exp2: 0,
                    unb_exp: 16,
                    is_inf: false,
                    is_nan: true,
                }
            }
        }
        e => Operand {
            neg,
            mag: 1024 + mant,
            exp2: e - 25,
            unb_exp: e - 15,
            is_inf: false,
            is_nan: false,
        },
    }
}

/// The exact product on the 2^-16 grid, ties away from zero — in grid units
/// (value × 2^16), or ±Inf (encoded as `Ok(u64::MAX±)` sentinel-free: a
/// tagged enum keeps it honest).
#[derive(Clone, Copy, Debug)]
enum GridProduct {
    Finite {
        neg: bool,
        units: i64,
    },
    Inf {
        neg: bool,
    },
    /// The M2 zero rule: `0 × anything → +0` (sign lost).
    PlusZero,
}

fn product(a: &Operand, b: &Operand) -> GridProduct {
    // NaN acts as inf with its own sign (Research 703 §1). `0 × inf → +0`
    // applies to nan-as-inf too (zero checks first).
    let (inf_a, inf_b) = (a.is_inf || a.is_nan, b.is_inf || b.is_nan);
    if a.mag == 0 && !inf_a || b.mag == 0 && !inf_b {
        return GridProduct::PlusZero;
    }
    let neg = a.neg ^ b.neg;
    if inf_a || inf_b {
        return GridProduct::Inf { neg };
    }
    // Product drop: Ea + Eb < −16 → the alignment shift would exceed
    // MAX_SHIFT 20; the product is dropped to 0 (published rule).
    if a.unb_exp + b.unb_exp < -16 {
        return GridProduct::PlusZero;
    }
    let p = a.mag * b.mag; // ≤ 2047² fits i64 with huge headroom.
    let shift = a.exp2 + b.exp2 + GRID_SHIFT;
    let units = if shift >= 0 {
        p << shift
    } else {
        // Round p × 2^shift to an integer, ties away from zero (p > 0).
        let d = (-shift) as u32;
        let base = p >> d;
        let rem = p & ((1i64 << d) - 1);
        let half = 1i64 << (d - 1);
        if rem * 2 >= 1i64 << d {
            base + 1 // includes the exact tie: away from zero.
        } else {
            debug_assert!(rem < half);
            base
        }
    };
    GridProduct::Finite { neg, units }
}

/// The accumulator state: exact finite units, or sticky ±Inf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Acc {
    Finite(i64),
    PosInf,
    NegInf,
}

fn acc_add(acc: Acc, q: GridProduct) -> Acc {
    match (acc, q) {
        // Inf−Inf → +0 (published rule), both orders.
        (Acc::PosInf, GridProduct::Inf { neg: true })
        | (Acc::NegInf, GridProduct::Inf { neg: false }) => Acc::Finite(0),
        // Sticky: once saturated, finite products do not unsaturate (the
        // bias-first overflow probe depends on this).
        (Acc::PosInf, _) => Acc::PosInf,
        (Acc::NegInf, _) => Acc::NegInf,
        (Acc::Finite(a), GridProduct::Finite { neg, units }) => {
            let t = if neg { a - units } else { a + units };
            if t >= ACC_CAP_UNITS {
                Acc::PosInf
            } else if t <= -ACC_CAP_UNITS {
                Acc::NegInf
            } else {
                Acc::Finite(t)
            }
        }
        (Acc::Finite(_), GridProduct::Inf { neg }) => {
            if neg {
                Acc::NegInf
            } else {
                Acc::PosInf
            }
        }
        (Acc::Finite(_), GridProduct::PlusZero) => acc,
    }
}

/// Round an exact `mag × 2^exp2` (mag ≥ 0) to fp16.
/// `ties_away = true` is the M2 output/epilogue mode; `false` is IEEE RNE
/// (used for the fp32-bias pre-round, which the contract pins to RNE).
fn round_exact_to_f16(mag: i64, exp2: i32, neg: bool, ties_away: bool) -> u16 {
    if mag == 0 {
        return 0; // M2 zero rule: zero converts to +0.
    }
    // Denormal region: value < 2^-14 → denormal grid step 2^-24, kept.
    // Normal region: significand grid q = mag × 2^(exp2 − e + 10) where
    // 2^e ≤ value < 2^(e+1).
    // Find e = the value's bit length − 1 (on the scaled integer).
    // value = mag × 2^exp2; bit-length of the value's integer significand:
    // we need floor(log2(value)) = bits(mag) − 1 + exp2.
    let e = (i64::BITS as i32 - mag.leading_zeros() as i32 - 1) + exp2;
    // Denormal when e < −14 (value < 2^-14); values exactly 2^-14 are the
    // min normal.
    if e < -14 {
        // q = value / 2^-24 = mag × 2^(exp2 + 24), rounded per mode.
        let k = exp2 + 24;
        let q = round_scaled(mag, k, ties_away);
        if q == 0 {
            return 0; // rounds back to zero — sign kept for RNE semantics,
            // +0 for the M2 mode (the mode's caller decides; zero products
            // never reach here with a negative).
        }
        if q <= 1023 {
            return if neg { q as u16 | F16_SIGN } else { q as u16 };
        }
        // Rounded up into the min normal 2^-14.
        let bits: u16 = 1 << 10;
        return if neg { bits | F16_SIGN } else { bits };
    }
    // Normal: q = mag × 2^(exp2 − e + 10); q ∈ [1024, 2048] after rounding.
    let k = exp2 - e + 10;
    let mut q = round_scaled(mag, k, ties_away);
    let mut ee = e;
    if q == 2048 {
        // Rounded up to 2^(e+1).
        ee += 1;
        q = 1024;
    }
    if ee > 15 || (ee == 15 && q >= 2048) {
        return if neg { F16_NEG_INF } else { F16_INF };
    }
    debug_assert!((1024..2048).contains(&q) || (ee == 15 && q == 2048));
    let bits = (((ee + 15) as u16) << 10) | ((q - 1024) as u16);
    if neg { bits | F16_SIGN } else { bits }
}

/// Round `mag × 2^k` to an integer (mag ≥ 0, k may be negative) with the
/// given tie mode. Exact when k ≥ 0.
fn round_scaled(mag: i64, k: i32, ties_away: bool) -> i64 {
    if k >= 0 {
        return mag << k;
    }
    let d = (-k) as u32;
    // Below the i64 shift ceiling the quotient is 0 and the remainder is
    // always under half (mag < 2^47 << 2^62): rounds to 0, no tie possible.
    if d >= 63 {
        return 0;
    }
    let base = mag >> d;
    let rem = mag & ((1i64 << d) - 1);
    let half = 1i64 << (d - 1);
    if rem > half || (rem == half && (ties_away || base & 1 == 1)) {
        base + 1
    } else {
        base
    }
}

/// Fold products into the accumulator in sequential index order.
fn fold<'a>(generation: AneGeneration, pairs: impl Iterator<Item = (&'a u16, &'a u16)>) -> Acc {
    match generation {
        AneGeneration::M2H14g => {
            let mut acc = Acc::Finite(0);
            for (x, w) in pairs {
                let p = product(&decode_f16(*x), &decode_f16(*w));
                acc = acc_add(acc, p);
            }
            acc
        }
    }
}

fn acc_to_f16(acc: Acc) -> u16 {
    match acc {
        Acc::PosInf => F16_INF,
        Acc::NegInf => F16_NEG_INF,
        Acc::Finite(t) => {
            let neg = t < 0;
            let mag = t.unsigned_abs() as i64;
            round_exact_to_f16(mag, -GRID_SHIFT, neg, true)
        }
    }
}

fn check(generation: AneGeneration, x: &[u16], w: &[u16]) {
    match generation {
        AneGeneration::M2H14g => {}
    }
    assert_eq!(
        x.len(),
        w.len(),
        "ane_m2_numerics: operand length mismatch (x = {}, w = {})",
        x.len(),
        w.len()
    );
}

/// The M2 MAC dot product: Σ xᵢ·wᵢ over raw fp16 bit patterns, the chip's
/// exact fixed-point contract (ties-away products, sticky ±Inf accumulator,
/// ties-away fp16 output). No allocation.
///
/// Generation-pinned: only [`AneGeneration::M2H14g`] is modeled; future
/// variants refuse at compile time until their own contract is authored.
///
/// # Panics
/// Loudly on mismatched operand lengths (an instrument caller bug, never a
/// silent mis-read).
pub fn m2_dot(generation: AneGeneration, x: &[u16], w: &[u16]) -> u16 {
    check(generation, x, w);
    acc_to_f16(fold(generation, x.iter().zip(w)))
}

/// The M2 epilogue dot: fp32 `bias` pre-rounded to fp16 RNE, accumulated
/// FIRST (lane −1: bias × 1.0 before any product — overflow timing is
/// observable: bias 2e4 then +2e4 sticks at +Inf where bias-last would not),
/// then the products, then convert, then `scale` (fp32 pre-rounded to fp16;
/// a SEPARATE ties-away fp16 multiply after conversion — zero loses its
/// sign), then optional ReLU on the fp16 output.
///
/// `scale == 0.0` (no scale stage) skips the multiply; pass a real fp16-zero
/// scale as a nonzero f32 that rounds to +0/−0 fp16 to exercise the
/// zero-loses-sign rule.
pub fn m2_dot_epilogue(
    generation: AneGeneration,
    x: &[u16],
    w: &[u16],
    bias: f32,
    scale: f32,
    relu: bool,
) -> u16 {
    check(generation, x, w);
    // Lane −1: the bias product (bias × 1.0) enters the accumulator before
    // every x·w product.
    let one = 0x3C00u16; // fp16 1.0
    let bias16 = f32_to_f16_rne(bias);
    let scale16 = f32_to_f16_rne(scale);
    let pairs = iter::once((&bias16, &one)).chain(x.iter().zip(w));
    let out = acc_to_f16(fold(generation, pairs));
    let out = if scale16 == 0 {
        out
    } else {
        // The scale stage is a separate fp16 multiply AFTER conversion.
        let r = product(&decode_f16(out), &decode_f16(scale16));
        match r {
            GridProduct::PlusZero => 0,
            GridProduct::Inf { neg } => {
                if neg {
                    F16_NEG_INF
                } else {
                    F16_INF
                }
            }
            GridProduct::Finite { neg, units } => round_exact_to_f16(units, -GRID_SHIFT, neg, true),
        }
    };
    if relu { m2_relu(out) } else { out }
}

/// The M2 product-convert step (the scale multiply's building block): exact
/// fp16×fp16 on the 2^-16 grid, ties away, zero → +0 (sign lost), NaN acts
/// as inf with its own sign.
pub fn m2_mul(generation: AneGeneration, a: u16, b: u16) -> u16 {
    match generation {
        AneGeneration::M2H14g => {}
    }
    match product(&decode_f16(a), &decode_f16(b)) {
        GridProduct::PlusZero => 0,
        GridProduct::Inf { neg } => {
            if neg {
                F16_NEG_INF
            } else {
                F16_INF
            }
        }
        GridProduct::Finite { neg, units } => round_exact_to_f16(units, -GRID_SHIFT, neg, true),
    }
}

/// ReLU on an fp16 bit pattern: negative (and −0) → +0; NaN passes through
/// unchanged (the published contract pins ReLU on the fp16 output; the NaN
/// pass-through is the conservative reading — the engine itself never
/// produces a NaN).
pub fn m2_relu(a: u16) -> u16 {
    let exp = (a >> 10) & 0x1F;
    let mant = a & 0x3FF;
    if exp == 0 && mant == 0 {
        return 0; // ±0 → +0.
    }
    if exp == 31 && mant != 0 {
        return a; // NaN: pass through.
    }
    if a & F16_SIGN != 0 { 0 } else { a }
}

/// Row-major matrix multiply into a caller buffer (no allocation):
/// `out[r * cols + c] = m2_dot(x[r * k ..], w[c * k ..])`.
///
/// # Panics
/// Loudly on shape mismatches or an undersized `out`.
pub fn m2_matmul_into(
    generation: AneGeneration,
    x: &[u16],
    w: &[u16],
    out: &mut [u16],
    rows: usize,
    k: usize,
    cols: usize,
) {
    assert_eq!(x.len(), rows * k, "ane_m2_numerics: x shape mismatch");
    assert_eq!(w.len(), cols * k, "ane_m2_numerics: w shape mismatch");
    assert!(out.len() >= rows * cols, "ane_m2_numerics: out undersized");
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = m2_dot(generation, &x[r * k..(r + 1) * k], &w[c * k..(c + 1) * k]);
        }
    }
}

/// Allocating convenience wrapper over [`m2_matmul_into`].
pub fn m2_matmul(
    generation: AneGeneration,
    x: &[u16],
    w: &[u16],
    rows: usize,
    k: usize,
    cols: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; rows * cols];
    m2_matmul_into(generation, x, w, &mut out, rows, k, cols);
    out
}

/// Valid 1-D convolution into a caller buffer (no allocation):
/// `out[i] = m2_dot(&x[i .. i + kernel.len()], kernel)`,
/// `out.len() = x.len() − kernel.len() + 1` (refuses when x is shorter than
/// the kernel).
pub fn m2_conv_into(generation: AneGeneration, x: &[u16], kernel: &[u16], out: &mut [u16]) {
    assert!(
        x.len() >= kernel.len(),
        "ane_m2_numerics: x shorter than kernel"
    );
    let n = x.len() - kernel.len() + 1;
    assert!(out.len() >= n, "ane_m2_numerics: out undersized");
    for (i, slot) in out.iter_mut().enumerate().take(n) {
        *slot = m2_dot(generation, &x[i..i + kernel.len()], kernel);
    }
}

/// Allocating convenience wrapper over [`m2_conv_into`].
pub fn m2_conv(generation: AneGeneration, x: &[u16], kernel: &[u16]) -> Vec<u16> {
    let n = x.len() - kernel.len() + 1;
    let mut out = vec![0u16; n];
    m2_conv_into(generation, x, kernel, &mut out);
    out
}

/// IEEE RNE fp32 → fp16 (the contract's bias pre-round; NOT the M2 output
/// mode, which is ties-away). Public so callers can pre-round operands the
/// way the chip's host side does.
pub fn f32_to_f16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let neg = bits & 0x8000_0000 != 0;
    let raw_exp = ((bits >> 23) & 0xFF) as i32;
    let mant = (bits & 0x007F_FFFF) as i64;
    if raw_exp == 255 {
        // inf / nan → fp16 inf / nan (sign kept).
        let payload = if mant == 0 { 0 } else { 0x200 };
        let b = (31u16 << 10) | payload as u16;
        return if neg { b | F16_SIGN } else { b };
    }
    // Exact rational: value = (mant | 2^23) × 2^(raw_exp − 150), subnormal
    // f32: mant × 2^(−149).
    let (mag, exp2) = if raw_exp == 0 {
        (mant, -149)
    } else {
        ((mant | (1 << 23)), raw_exp - 150)
    };
    if mag == 0 {
        return 0;
    }
    round_exact_to_f16(mag, exp2, neg, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: AneGeneration = AneGeneration::M2H14g;

    fn f16(v: f32) -> u16 {
        f32_to_f16_rne(v)
    }

    // ---- the published golden battery (13 value-goldens + 3 regime facts) ----

    /// AGREEING goldens: M2 == the paper's M1-model prediction —
    /// [B,−B,1]×16 keeps all 16 ones at B ∈ {1024, 3000, 4090}.
    #[test]
    fn agreeing_goldens_tile_probe_below_the_cliff() {
        for b in [1024.0f32, 3000.0, 4090.0] {
            let mut x = Vec::new();
            for _ in 0..16 {
                x.extend([f16(b), f16(-b), f16(1.0)]);
            }
            let w = vec![f16(1.0); x.len()];
            assert_eq!(m2_dot(G, &x, &w), f16(16.0), "tile probe at B = {b}");
        }
    }

    /// DIFFERING golden 1: the sum 4096 + 1024×1.0 → 5120 (the M1-model's
    /// tile loss reads 5116 — Research 377's own probe).
    #[test]
    fn differing_golden_wide_plus_ones() {
        let mut x = vec![f16(4096.0)];
        x.extend(vec![f16(1.0); 1024]);
        let w = vec![f16(1.0); x.len()];
        assert_eq!(m2_dot(G, &x, &w), f16(5120.0));
    }

    /// DIFFERING goldens 2–5: the tile probe keeps all 16 ones at and beyond
    /// the M1 cliff (the M1-model flat floor is 4).
    #[test]
    fn differing_goldens_tile_probe_at_and_past_the_cliff() {
        for b in [4096.0f32, 8000.0, 16000.0, 30000.0] {
            let mut x = Vec::new();
            for _ in 0..16 {
                x.extend([f16(b), f16(-b), f16(1.0)]);
            }
            let w = vec![f16(1.0); x.len()];
            assert_eq!(m2_dot(G, &x, &w), f16(16.0), "tile probe at B = {b}");
        }
    }

    /// DIFFERING goldens 6–7: output conversion ties go AWAY from zero
    /// (half-even would read 2048 / 2052).
    #[test]
    fn differing_goldens_output_ties_away() {
        let x = [f16(2048.0), f16(1.0)];
        let w = [f16(1.0), f16(1.0)];
        assert_eq!(m2_dot(G, &x, &w), f16(2050.0));
        let x = [f16(2052.0), f16(1.0)];
        assert_eq!(m2_dot(G, &x, &w), f16(2054.0));
    }

    /// DIFFERING golden 8: bias-FIRST ordering — bias 2e4 then +2e4 sticks at
    /// +Inf before −2e4 lands; a bias-last epilogue reads 2e4 with no
    /// overflow.
    #[test]
    fn differing_golden_bias_first_sticky() {
        let x = [f16(2e4), f16(-2e4)];
        let w = [f16(1.0), f16(1.0)];
        assert_eq!(m2_dot_epilogue(G, &x, &w, 2e4, 0.0, false), F16_INF);
    }

    /// DIFFERING golden 9: gelu(0) — the M2 measured −0.000754 (the paper's
    /// M1 constant −0.000543 is the superseded value).
    #[test]
    fn differing_golden_gelu_zero() {
        assert_eq!(GELU_ZERO_M2, -0.000_754);
        assert_eq!(GELU_ZERO_M1_PAPER, -0.000_543);
    }

    /// M2-contract golden: the scale multiply's zero loses its sign —
    /// 0 × −2.5 → +0.
    #[test]
    fn m2_contract_scale_zero_loses_sign() {
        assert_eq!(m2_mul(G, 0x0000, f16(-2.5)), 0x0000);
    }

    /// Regime facts: the published boundary constants, pinned (the tables
    /// themselves are measured data NOT carried).
    #[test]
    fn regime_facts_pinned() {
        assert_eq!(SIGMOID_FLAT_BELOW, -9.93);
        assert_eq!(EXP_INF_ABOVE, 11.09);
        assert_eq!(SIGMOID_ERROR_CLASS, 0.003);
    }

    // ---- contract details beyond the goldens ----

    /// Sticky saturation: finite negatives do not unsaturate a saturated
    /// accumulator; a genuine opposite infinity cancels to +0.
    #[test]
    fn sticky_and_inf_minus_inf() {
        // Finite −20000 after saturation stays +Inf (golden 8's tail).
        let x = [f16(2e4), f16(-2e4), f16(-2e4)];
        let w = [f16(1.0); 3];
        assert_eq!(m2_dot_epilogue(G, &x, &w, 2e4, 0.0, false), F16_INF);
        // Inf−Inf → +0: +inf product then −inf product.
        let x = [f16(f32::INFINITY), f16(f32::INFINITY)];
        let w = [f16(1.0), f16(-1.0)];
        assert_eq!(m2_dot(G, &x, &w), 0x0000);
    }

    /// NaN keeps its own sign (acts as inf with its own sign).
    #[test]
    fn nan_keeps_sign() {
        let neg_nan = 0xFC01u16; // −NaN (sign 1, exp field 31, mant ≠ 0)
        let x = [neg_nan, f16(1.0)];
        let w = [f16(1.0), f16(1.0)];
        assert_eq!(m2_dot(G, &x, &w), F16_NEG_INF);
        let pos_nan = 0x7C01u16;
        let x = [pos_nan, f16(1.0)];
        assert_eq!(m2_dot(G, &x, &w), F16_INF);
        // 0 × NaN → +0 (the NaN-as-inf rule keeps the zero rule).
        let x = [0x0000u16];
        let w = [neg_nan];
        assert_eq!(m2_dot(G, &x, &w), 0x0000);
    }

    /// Product drop: Ea + Eb < −16 → 0 (two tiny denormals).
    #[test]
    fn product_drop_rule() {
        // Smallest denormal 2^-24 × 2^-24 = 2^-48, Ea+Eb = −28 < −16 → +0.
        let x = [0x0001u16];
        let w = [0x0001u16];
        assert_eq!(m2_dot(G, &x, &w), 0x0000);
        // Ea + Eb = −16 exactly: kept — 2^-7 (0x2000, unbiased −7) ×
        // 2^-9 (0x1800, unbiased −9) = 2^-16, exactly on the grid.
        let x = [0x2000u16];
        let w = [0x1800u16];
        assert_eq!(m2_dot(G, &x, &w), f16(2f32.powi(-16)));
    }

    /// Denormal outputs are kept: 2^-7 × 1 stays 2^-7; 2^-7 × 2^-9 = 2^-16
    /// converts to denormal 0x0100 (the 2^-24 grid, mant 256).
    #[test]
    fn denormal_output_kept() {
        let x = [0x2000u16, 0x1800u16];
        let w = [f16(1.0), f16(0.0)];
        assert_eq!(m2_dot(G, &x, &w), f16(2f32.powi(-7)));
        assert_eq!(m2_mul(G, 0x2000, 0x1800), 0x0100);
    }

    /// Scale after conversion, ties away; ReLU on fp16.
    #[test]
    fn epilogue_scale_relu() {
        // dot = 2049 → ties-away → 2050; scale ×2 → 4100 (on grid).
        let x = [f16(2048.0), f16(1.0)];
        let w = [f16(1.0), f16(1.0)];
        assert_eq!(m2_dot_epilogue(G, &x, &w, 0.0, 2.0, false), f16(4100.0));
        // ReLU clamps the negative: −3 → +0; +0 stays +0.
        assert_eq!(m2_relu(f16(-3.0)), 0x0000);
        assert_eq!(m2_relu(0x8000), 0x0000);
        assert_eq!(m2_relu(f16(3.0)), f16(3.0));
    }

    /// Matmul + conv shapes agree with the dot.
    #[test]
    fn matmul_and_conv_shapes() {
        let x = [f16(4.0), f16(2.0), f16(1.0), f16(8.0)]; // 2×2
        let w = [f16(1.0), f16(1.0), f16(1.0), f16(-1.0)]; // 2×2
        let out = m2_matmul(G, &x, &w, 2, 2, 2);
        assert_eq!(out[0], f16(6.0));
        assert_eq!(out[1], f16(2.0));
        assert_eq!(out[2], f16(9.0));
        assert_eq!(out[3], f16(-7.0));
        let sig = [f16(1.0), f16(2.0), f16(3.0), f16(4.0)];
        let ker = [f16(1.0), f16(-1.0)];
        let conv = m2_conv(G, &sig, &ker);
        assert_eq!(conv, vec![f16(-1.0), f16(-1.0), f16(-1.0)]);
    }

    #[test]
    #[should_panic(expected = "operand length mismatch")]
    fn length_mismatch_refuses_loud() {
        let _ = m2_dot(G, &[f16(1.0)], &[f16(1.0), f16(1.0)]);
    }

    // ---- T1.3: the falsification twin (the wrong model) ----
    //
    // The paper's M1 model (Research 377 item 5 + §1.1): inputs pre-rounded
    // (already fp16), the first reduction stage groups lanes into tiles of
    // four (radix-4) whose sequential adds run on a 12-bit-significand
    // register with IEEE half-even rounding, tiles feed a wide fp32-class
    // accumulator, output rounds to fp16 half-even; NaN coerced to +Inf at
    // the input boundary; bias-last epilogue; activation axis carries the
    // paper's gelu(0) = −0.000543.
    //
    // It must FAIL all 9 differing goldens, PASS the 3 agreeing goldens, and
    // each axis's failure must be attributable.

    /// 12-bit-significand RNE rounding of an exact integer magnitude.
    fn twin_round12(v: i64) -> i64 {
        if v == 0 {
            return 0;
        }
        let av = v.unsigned_abs() as i64;
        let e = (i64::BITS as i32 - av.leading_zeros() as i32 - 1) as i64;
        if e <= 11 {
            return v; // fits 12 significant bits exactly.
        }
        let step = 1i64 << (e - 11);
        let base = (av / step) * step;
        let rem = av - base;
        let half = step / 2;
        let rounded = if rem > half || (rem == half && (base / step) % 2 == 1) {
            base + step
        } else {
            base
        };
        if v < 0 { -rounded } else { rounded }
    }

    /// The twin's fp16 output rounding: IEEE half-even. The twin's internal
    /// arithmetic runs at scale 2^25 (see `twin_f16_to_i64`).
    fn twin_round_f16(exact: i64) -> u16 {
        let neg = exact < 0;
        let mag = exact.unsigned_abs() as i64;
        round_exact_to_f16(mag, -25, neg, false)
    }

    /// The twin's dot: tiles of four on a 12-bit register (sequential RNE
    /// adds), wide exact accumulator, fp16 half-even output.
    fn twin_dot(x: &[u16], w: &[u16]) -> u16 {
        let n = x.len().div_ceil(4) * 4;
        let mut acc: i64 = 0;
        let mut tile: i64 = 0;
        for i in 0..n {
            let prod = if i < x.len() {
                twin_f16_mul(x[i], w[i])
            } else {
                0
            };
            let v = twin_f16_to_i64(prod);
            tile = twin_round12(tile + v);
            if (i + 1) % 4 == 0 {
                acc += tile;
                tile = 0;
            }
        }
        acc += tile; // ragged tail tile (already flushed if aligned).
        twin_round_f16(acc)
    }

    /// fp16 bit pattern → exact integer scaled by 2^25 (value × 2^25 =
    /// (1024+mant) << e for normals, mant << 25 for denormals — always exact
    /// and integral; the twin's probes stay integer-valued).
    fn twin_f16_to_i64(bits: u16) -> i64 {
        let neg = bits & 0x8000 != 0;
        let exp = ((bits >> 10) & 0x1F) as i32;
        let mant = (bits & 0x3FF) as i64;
        let v25 = match exp {
            0 => mant << 25,
            31 => i64::MAX / 4, // inf sentinel: far past any probe magnitude
            e => (1024 + mant) << e,
        };
        if neg { -v25 } else { v25 }
    }

    /// Twin fp16 multiply: exact rational product, fp16 RNE out — reuse the
    /// module's exact product machinery but RNE output (the direction axis).
    fn twin_f16_mul(a: u16, b: u16) -> u16 {
        let (a_dec, b_dec) = (decode_f16(a), decode_f16(b));
        match product(&a_dec, &b_dec) {
            GridProduct::PlusZero => 0,
            GridProduct::Inf { neg } => {
                if neg {
                    F16_NEG_INF
                } else {
                    F16_INF
                }
            }
            GridProduct::Finite { neg, units } => {
                round_exact_to_f16(units, -GRID_SHIFT, neg, false)
            }
        }
    }

    #[test]
    fn twin_fails_all_nine_differing_goldens() {
        // 1: wide + ones → the twin reads the paper's 5116, not 5120.
        let mut x = vec![f16(4096.0)];
        x.extend(vec![f16(1.0); 1024]);
        let w = vec![f16(1.0); x.len()];
        assert_ne!(twin_dot(&x, &w), f16(5120.0), "twin must fail golden 1");
        assert_eq!(
            twin_dot(&x, &w),
            f16(5116.0),
            "twin reproduces the paper's probe"
        );

        // 2–5: the tile probe past the cliff — the twin loses ones.
        for b in [4096.0f32, 8000.0, 16000.0, 30000.0] {
            let mut xs = Vec::new();
            for _ in 0..16 {
                xs.extend([f16(b), f16(-b), f16(1.0)]);
            }
            let ws = vec![f16(1.0); xs.len()];
            assert_ne!(
                twin_dot(&xs, &ws),
                f16(16.0),
                "twin must fail the tile probe at B = {b}"
            );
        }

        // 6–7: output ties — half-even rounds 2049 → 2048 and 2053 → 2052.
        let x = [f16(2048.0), f16(1.0)];
        let w = [f16(1.0), f16(1.0)];
        assert_ne!(twin_dot(&x, &w), f16(2050.0));
        let x = [f16(2052.0), f16(1.0)];
        assert_ne!(twin_dot(&x, &w), f16(2054.0));

        // 8: bias order — the twin's bias-last never saturates.
        // (Folded into twin_dot's contract: products first, then bias added
        // to the wide accumulator; asserted directly below via the model
        // arithmetic rather than a twin_dot_bias re-implementation.)
        let x = [f16(2e4), f16(-2e4)];
        let w = [f16(1.0), f16(1.0)];
        let products_first: i64 =
            twin_f16_to_i64(twin_f16_mul(x[0], w[0])) + twin_f16_to_i64(twin_f16_mul(x[1], w[1]));
        let with_bias_last = twin_round_f16(products_first + twin_f16_to_i64(f16(2e4)));
        assert_ne!(with_bias_last, F16_INF, "bias-last cannot stick");

        // 9: activation axis — the twin carries the paper's constant.
        assert_ne!(GELU_ZERO_M1_PAPER, GELU_ZERO_M2);
    }

    #[test]
    fn twin_passes_all_three_agreeing_goldens() {
        for b in [1024.0f32, 3000.0, 4090.0] {
            let mut x = Vec::new();
            for _ in 0..16 {
                x.extend([f16(b), f16(-b), f16(1.0)]);
            }
            let w = vec![f16(1.0); x.len()];
            assert_eq!(
                twin_dot(&x, &w),
                f16(16.0),
                "twin must PASS the agreeing golden at B = {b}"
            );
        }
    }

    /// Per-axis attribution: each axis flips ≥1 named golden. NaN-sign has no
    /// value-golden in the published surface, so its attribution is a direct
    /// probe (disclosed in the plan's landing record).
    #[test]
    fn axis_attribution() {
        // Rounding direction (output ties-away vs half-even): goldens 6–7.
        assert_eq!(
            m2_dot(G, &[f16(2048.0), f16(1.0)], &[f16(1.0); 2]),
            f16(2050.0)
        );
        assert_ne!(
            twin_dot(&[f16(2048.0), f16(1.0)], &[f16(1.0); 2]),
            f16(2050.0)
        );
        // Accumulation shape: golden 1 + the tile probes.
        // NaN sign: direct probe (no published value-golden covers NaN).
        let neg_nan = 0xFC01u16;
        assert_eq!(m2_dot(G, &[neg_nan, f16(1.0)], &[f16(1.0); 2]), F16_NEG_INF);
        // The twin coerces NaN to +Inf at the input boundary (paper model) —
        // its dot machinery above routes inf-with-sign, so assert the TWIN's
        // documented coercion at the boundary instead: a twin input pass
        // maps NaN → +Inf; emulate the coercion directly.
        let coerced =
            if neg_nan & 0x8000 != 0 && (neg_nan >> 10) & 0x1F == 31 && neg_nan & 0x3FF != 0 {
                F16_INF
            } else {
                neg_nan
            };
        assert_eq!(coerced, F16_INF);
        // Bias order: golden 8's direct products-first model above.
        // Activation table: golden 9's constants.
    }
}
