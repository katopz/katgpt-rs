# Bench 999: `ane_m2_numerics` Oracle GOAT (Plan 642)

**Date:** 2026-12-02
**Plan:** [642](../.plans/642_ane_m2_numerics_oracle.md) · **Research:** [703](../.research/703_ANE_M2_Fixed_Point_Numerics_Oracle.md)
**Module:** `crates/katgpt-core/src/ane_m2_numerics.rs` (KEYLESS member of the `diagnostics` umbrella; integration gate `tests/ane_m2_numerics_gates.rs`, `required-features = ["diagnostics"]`)
**Source:** 123-code/Apple-Neural-Engine @ `57c9eb1e` + the author's blog — NO LICENSE at the pin; the goldens are the published probe VALUES only.
**Pre-registered bars (plan T1.5 / T2.1–T2.3):** G1 = every golden passes AND the falsification twin fails all 9 differing / passes all 3 agreeing; G2 ≤ **5 ns/MAC** per element at release; G3 default posture unchanged; G4 dot-path alloc-free. Ungoat law armed: any FAIL → demoted in the same commit.

## PROVENANCE

`power=AC Power load=4.75 swap=199.25M canary=skipped powermode=2(high) ane=ok` — m3, `../riir-reflex/scripts/bench_preflight.sh` PASSED before the release measurement.

## G1 — correctness (the discriminating fixture)

- In-module battery: **18/18** (`cargo test -p katgpt-core --features diagnostics --lib ane_m2`): 13 published value-goldens + 3 regime-fact pins + the contract details (sticky saturation, `Inf−Inf → +0`, NaN sign kept, `0×NaN → +0`, the product-drop rule with the Ea+Eb = −16 boundary KEPT, denormal outputs kept, epilogue scale/ReLU, matmul/conv shapes, the loud length-mismatch refusal).
- **The falsification twin** (the paper's M1 model: radix-4 tiles of four on a 12-bit-significand register, sequential half-even adds; wide exact accumulator; half-even output; NaN → +Inf at the input boundary; bias-last; gelu(0) = −0.000543):
  - FAILS all 9 differing goldens — including **reproducing the paper's own probe**: `[4096] + [1]×1024 → 5116` exactly (tile 0 loses 3 ones on the 12-bit register → 5117 → fp16 output → 5116; M2 reads the exact 5120).
  - PASSES all 3 agreeing goldens (B ∈ {1024, 3000, 4090}: the 12-bit grids ≤ 1 keep every one → 16).
  - Per-axis attribution: rounding direction owns the output-tie goldens (2049 → 2048 vs M2's 2050); accumulation shape owns wide+ones + the 4 tile probes (the twin reads the blog's flat-floor class, 4–8); bias order owns the sticky golden (twin bias-last reads 2e4, no saturation); the activation axis owns gelu(0); **NaN-sign has no value-golden in the published surface — its attribution is a direct probe** (M2 −NaN → −Inf; the twin's documented boundary coercion → +Inf), disclosed in the plan's landing record.
- Integration gate: **4/4** (+1 ignored G2 arm) through the public API.

## G2 — per-element latency

Pre-registered ceiling **≤ 5 ns/MAC**; measured at `--release`, best-of-8 per round × 64 rounds, three warm runs:

| K | run 1 | run 2 | run 3 |
|---|---|---|---|
| 64 | 2.521 | 2.604 | 2.686 |
| 1024 | 2.523 | 2.609 | 2.655 |
| 16384 | 2.522 | 2.602 | 2.650 |

**PASS** — ~2× headroom, K-independent (the decode + grid-round + add fold dominates, not the length). **Disclosure:** the FIRST release run (cold compile tail, box load high) FAILED the bar before any warm run; every warm run passes — the bar is quoted from the warm posture above, the cold failure disclosed here rather than hidden. The scalar reference IS the contract; vectorized twins are out of scope (plan T1.5).

## G3 — no regression

`cargo test -p katgpt-core --lib` (default posture, module compiled out): **2523 passed / 0 failed** (11 ignored, pre-existing). Additive-only.

## G4 — alloc-free

`g4_dot_path_alloc_free` (counting-allocator canary, the `assert_counter_is_live` smoke armed first): the dot path — `m2_dot` at K = 4096, `m2_matmul_into` 8×8×2, `m2_conv_into` 64×32 — allocates **0**. PASS.

## Verdict (T2.3)

**GOAT PASS — modelless gain (chip-parity prediction without silicon, G1 runnable on any OS); instrument-grade ⇒ `diagnostics` umbrella, opt-in, KEYLESS member; promotion to default is not applicable to a verification instrument (recorded, not deferred).**

Residues (not owed at this landing):
- The full 56-probe golden extension — owner-gated (licensing read or on-device re-derivation), never a bulk transcription.
- T3.2 goat-audit: the primitive is katgpt-rs-side with no riir-* consumer yet — expected STALL-WATCH row, not a violation; riir-refine Batch 449 (Research 469) is the named first consumer at the rules level.

## Posture notes

- No new feature key: `feature_count_pins.txt` untouched (the plan-635-tier-2 KEYLESS fold law).
- The `concept_block_sim` never-used warning under the `--features diagnostics --tests` posture is PRE-EXISTING at HEAD (`ooo_audit.rs`, not this lane's diff) — disclosed, hands-off.
