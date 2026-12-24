# Issue 1287 — `ane_m2_numerics`: an `M4BinaryPoint { b }` generation variant over the ane-native PR #26 measured band

**Status:** OPEN — CLAIMED (zed-17e50d85@amo, 1798105750, expires 2026-12-26T09:49Z; distill lane, Research 604 / riir-refine Plan 599 lineage; verdict session `e24fecc4-f906-4f9a-a23a-5705f718230f` r1 AGREE condition 2+3)

**Claimed:** zed-17e50d85@amo, 1798105750, expires 2026-12-26T09:49Z

## Premise

`crates/katgpt-core/src/ane_m2_numerics.rs` pins the ANE accumulator contract generation-locked to `AneGeneration::M2H14g` ("future variants refuse at compile time — never interpolate"). Its own open question — whether the M2 accumulator contract holds on M3/M4/M5 — now carries a FIRST measured M4 datapoint, from an independent BSD-3 source:

**Source:** paoloanzn/ane-native PR #26 (merged `01e78b4`, 2026-12-23, BSD 3-Clause) — the ANE fixed-point accumulator's binary point is a PROGRAMMABLE per-program private MIL attribute (`ANEBinaryPoint`), verified 4..=31 on M4 + macOS 26.7.1 (25G241):

- accumulation increment = `2^-B` — products below it round to zero BEFORE addition;
- positive overflow threshold = `2^(31-B)` — partial sums past it stick at ±Inf even when later terms cancel;
- each +1 fractional bit halves BOTH;
- **B=16 reproduces the M2 pin exactly** (2^-16 grid, sticky at 2^15);
- the sticky semantics is the same law B449 quotes for M2 ("an interior partial past threshold sticks even when later terms cancel").

**PARTIAL evidence only — UNMEASURED on M4:** the product-drop rule (Ea+Eb < -16), NaN acting as inf with its own sign, denormal inputs kept, ties-away rounding, the fp16-output conversion. **UNKNOWN:** the M4 compiler DEFAULT binary point when the attribute is omitted (nothing may imply it is 16).

## The ask

- [ ] Add a NEW variant — e.g. `AneGeneration::M4BinaryPoint { b }` (b: 4..=31) — never parameterize `M2H14g` (the M2 goldens stay pinned as they are).
- [ ] The accumulator half models the measured band: increment `2^-B`, sticky ±Inf at `|sum| ≥ 2^(31-B)`, 32-bit fixed-point sum — deterministic, Issue-940 fold order pinned as in the M2 model.
- [ ] The type docs mark the product-drop / NaN-own-sign / denormal-keep / ties-away / fp16-output halves UNMEASURED-on-M4, and the variant REFUSES (typed, loud) any query that depends on them — a partial model that answers a full-model question is the M1-class misuse B449 warns about.
- [ ] Goldens: the PR's published BSD-3 probe rows cited verbatim (license-clean class — cite the source + merge sha in the fixture header): row mean of four `0.0625` products at B=4/6/31 → `0`, `0.0625`, `0.0625`; row mean of `[0,1,1,2]` at B=4/6/31 → `1`, `1`, `inf`; the alternating 2^-13/2^-20 products (B=4 both vanish, B≥20 both exact); the exact sum 64·16·2^-10 = 1 fits FP16 but overflows the B=31 accumulator.
- [ ] Feature-gated per the crate's feature-flag discipline (opt-in until a real consumer arms it); G1 = the golden battery; G2 = the refusals battery (unmeasured-half queries); G3 = feature-off byte-identity; G4 = alloc-free decision path per the module's existing posture.
- [ ] Wording correction owed by the implementing lane: the katgpt-rs AGENTS ane_m2_numerics row says "the full 56-probe set is an owner-gated extension" — out of date under the gating law (the only owner gates are credential touches; delegated verdict session `e24fecc4` condition 3). Correct the wording in the landing commit; the extension proceeds as this issue, decided by Claude verdict.

## Regime + caveats (carried from Research 604)

- Single-device measurement: M4 + macOS 26.7.1 only; the attribute is PRIVATE/undocumented — Apple may change or remove it ("support may vary across chips and macOS versions", their own caveat).
- No home firing on our M1-class/M5-Ultra fleet until a first-hand cell (the aned-probe lane class) verifies ANEBinaryPoint availability on our silicon.
- No lane may cite the variant as "M4 parity" — it is an accumulator-band model with typed unmeasured holes, never a whole-chip oracle.

Provenance: riir-refine `.research/604_ane_native_accumulator_binary_point.md` (distill verdict, session `e24fecc4`, AGREE r1) + riir-refine `.plans/599_ane_native_binary_point_batch.md` (the corpus half). Filing is not routing — unclaimed until a lane appends a lease.
