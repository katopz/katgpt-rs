# Plan 642: ANE M2 Numerics Oracle Primitive (`ane_m2_numerics`)

**Date:** 2026-12-02
**Research:** [katgpt-rs/.research/703_ANE_M2_Fixed_Point_Numerics_Oracle.md](../.research/703_ANE_M2_Fixed_Point_Numerics_Oracle.md) (+ riir-refine Research 469 / Plan 436 for the corpus half)
**Source:** 123-code/Apple-Neural-Engine @ `57c9eb1e9e865d3dc19ab8ca9a1124d202a1845e` + the author's blog — NO LICENSE at the pin: authored from the PUBLISHED RULES only (short quotes; goldens are published probe VALUES; no repo bytes; no outbound PR, ever)
**Target:** `crates/katgpt-core/src/ane_m2_numerics.rs` (new module) + KEYLESS member of the existing `diagnostics` umbrella — gated `#[cfg(feature = "diagnostics")]`, NO new feature key, `feature_count_pins.txt` untouched (the `fixed_log_softmax` fold precedent, plan 635 tier 2, `1a4e6e3f1`; katgpt-core is a leaf — zero new deps, raw `u16` bit math)
**Status:** LANDED 2026-12-02 — Phase 1 + Phase 2 complete (Bench 999 GOAT PASS); Phase 3 hygiene done in the landing commit. Session: zed-m3-ane-p642@m3, 1796217198
**Claim:** the plan is filed UNCLAIMED — the implementing session MUST run `py scripts/claim_lease_check.py --item 642` first, then append its own `**Claimed:** <session>, <epoch>, expires <ISO-UTC>` line as its OWN line (nothing after the expiry token) before any code edit; an expired lease is claimable again
**Lease closed:** zed-m3-ane-p642@m3, 1796217198, was expires 2026-12-04T13:13:18Z — work landed `21c772238` (Bench 999 GOAT PASS); folded at expiry by the amo housekeeping sweep

---

## Goal

Ship the bit-exact software model of the M2 ANE MAC + epilogue arithmetic as an instrument-grade katgpt-core primitive: `m2_dot(&[u16], &[u16]) -> u16` + `m2_matmul` + `m2_conv` + the epilogue (`bias → accumulate-first, convert, scale-after, relu`), pure functions over raw fp16 bit patterns, deterministic by construction, generation-pinned (`AneGeneration::M2H14g`; any other generation refuses loud — never interpolate). **Instrument-grade only, never a serving forward** (the Issue-959 `fixed_log_softmax` posture). Consumer: any ANE lane's parity work (the stage-parity gate's "before trusting a new compiled artifact" trigger) — the WHAT beside the corpus's WHEN.

## Phase 1 — Core primitive + fixture gate

### Tasks

- [x] **T1.1** `ane_m2_numerics.rs`: bit-level model ported from the published rule set — product (exact fp16×fp16; NaN = inf with own sign; `0×inf → +0`; denormal inputs kept; drop when `Ea+Eb < -16`; else round to 2^-16 grid ties-away; `MAX_SHIFT` 20), accumulator (32-bit signed fixed-point, LSB 2^-16; sticky ±Inf at |sum| ≥ 2^15 = 2^31 units; `Inf−Inf → +0`; sequential index order), output conversion (ties away; denormal outputs kept), epilogue (bias-as-lane−1 `m2_dot([bias]+x, [1.0]+w)`; fp32 bias → fp16 RNE first; scale = separate ties-away fp16 mul with zero→+0), `relu` on fp16. `#![deny(unsafe_code)]`; no allocation in the dot path (fixed windows / iterators); doc comments carry the generation pin + the no-license provenance.
- [x] **T1.2** Golden fixture (in-module `#[cfg(test)]` + an integration gate carrying `required-features = ["diagnostics"]`): the PROSE-PUBLISHED probe values only (facts, no repo bytes) — enumerated, N = 13 value-goldens + 3 regime facts:
  - AGREEING goldens (M2 == the paper's M1-model prediction): `[B,−B,1]×16` → **16** at B ∈ {1024, 3000, 4090} (blog tile probe + numerics.md Phase-1 table)
  - DIFFERING goldens (M2 ≠ M1-model — the supersession made checkable, 9 total): the sum `4096 + 1024×1.0` → **5120** (M1-model 5116); `[B,−B,1]×16` → **16** at B ∈ {4096, 8000, 16000, 30000} (M1-model flat floor 4 — blog: "Once B reaches 4096, the M1 keeps only 4 of the ones; the M2 keeps all 16"); output-conversion ties `2048+1 → 2050` and `2052+1 → 2054` (half-even → 2048/2052); bias-FIRST ordering `m2_dot_bias(x = [+2e4, −2e4], w = [1,1], bias = 2e4)` → **+Inf** (the sticky stick: bias 2e4 then +2e4 reaches 4e4 ≥ 2^15 before −2e4; a bias-last epilogue gives 2e4, no overflow — numerics.md/m2_epilogue docstring); `gelu(0) = −0.000754` (paper M1: −0.000543)
  - M2-contract goldens (no M1-model claim): scale zero-loses-sign `0 × −2.5 → +0`
  - Regime FACTS (boundary constants, asserted not table-backed): sigmoid flat below −9.93; exp → Inf above 11.09; sigmoid error class ~0.003
  - **Disclosure:** the full 56-probe set lives in the repo file `silicon/vectors/m2_probes.json` (meta: h14g, 2026-11-24, 56 rows) — an UNLICENSED data file, NOT copied; the prose-published set above is the golden surface. Extending to the full 56 requires either an owner licensing read or on-device re-derivation with `aneforge` (the repo's probe scripts are reproducible) — an owner-gated follow-up, never a bulk transcription by default.
- [x] **T1.3** Falsification arm (the fixture must discriminate — NUMERIC bar): a `#[cfg(test)]` wrong-model twin (half-even product+output rounding, NaN→+Inf, fp32-class tile accumulation, bias-last, AND the paper's M1 activation constant as its own activation-table axis — the twin's `gelu(0)` returns −0.000543) must FAIL all 9 named differing goldens AND PASS the 3 agreeing goldens — the supersession claim becomes a checked test, not a narrative; assert per-axis failures are attributable (rounding direction, accumulation shape, NaN sign, bias order, activation-table each flip ≥1 named golden — the gelu golden is owned by the activation axis).
- [x] **T1.4** Umbrella wiring (the cap-era law): NO new `[features]` key — the module is a KEYLESS member of the existing `diagnostics` umbrella, every gate site `#[cfg(feature = "diagnostics")]` (the `fixed_log_softmax` fold precedent, plan 635 tier 2, `1a4e6e3f1`; `softmax_fix.rs` is the in-tree shape). The integration gate carries `required-features = ["diagnostics"]` in the SAME commit; the count is pinned, never exit-0-read.
- [x] **T1.5** G2/G4 measurement: per-ELEMENT latency — ns/MAC at K ∈ {64, 1k, 16384}, pre-registered ceiling **≤ 5 ns/MAC** at release (a generous instrument budget: sequential integer fold, decode + grid-round + add per element; 16k → ~80 µs/dot is fine for an instrument); PROVENANCE line mandatory for any quoted number (bench_preflight). G4 alloc-free assert (counting allocator, the G4 canary pattern). The scalar reference IS the contract; vectorized twins are out of scope.

## Phase 2 — GOAT gate + verdict

### Tasks

- [x] **T2.1** G1 (correctness): every golden passes AND the falsification twin fails — the discriminating-fixture bar, not a green count.
- [x] **T2.2** G3 (no regression): `cargo test -p katgpt-core --lib` default posture green; feature-off byte-identity of existing behavior (the module is additive-only).
- [x] **T2.3** GOAT adjudication + the umbrella verdict: all gates pass AND modelless → record the stack slot (numerics-instrument, the Issue-959 family, `diagnostics` member) in the bench doc; **stays opt-in regardless** (instrument-grade; promotion to default is not applicable to a verification instrument — recorded, not deferred).
- [x] **T2.4** Bench record: `.benchmarks/NNN_ane_m2_numerics_oracle_goat.md` (next free number; pre-registered bars above; PROVENANCE line if any latency is quoted).
- [x] **T2.5** Docs: overview.md feature-flag row; Research 703 status → Done at the landing; riir-refine Research 469's companion line updated (469's T-notes cite the landed primitive path).

## Phase 3 — Post-landing hygiene

### Tasks

- [x] **T3.1** `cargo clippy -p katgpt-core` clean; `cargo fmt` on touched files only (never `cargo fmt -p`).
- [x] **T3.2** goat-audit check (the skill): the primitive is katgpt-rs-side with NO riir-* consumer yet — expected STALL-WATCH row, not a violation; the corpus batch (riir-refine 436) is the named first consumer at the rules level.
- [x] **T3.3** Commit + push on `develop`, `feat:` prefix; `Session:` line in the body; numbering gate + dual_allocation clean pre-push.


---

## Landing record (2026-12-02, zed-m3-ane-p642@m3, epoch 1796217198)

- **Module:** `crates/katgpt-core/src/ane_m2_numerics.rs` — `#![deny(unsafe_code)]`, zero deps, KEYLESS `diagnostics` umbrella member (gate site = the `#[cfg(feature = "diagnostics")] pub mod` decl in lib.rs; no new feature key, `feature_count_pins.txt` untouched).
- **API:** `AneGeneration::M2H14g` (exhaustive-match generation pin — a future variant fails compile until its refusal arm exists) · `m2_dot` · `m2_dot_epilogue` (bias-first, scale-after, ReLU) · `m2_mul` · `m2_relu` · `m2_matmul(_into)` · `m2_conv(_into)` · `f32_to_f16_rne` (the contract's bias pre-round) · the regime constants (`SIGMOID_FLAT_BELOW` −9.93, `EXP_INF_ABOVE` 11.09, `SIGMOID_ERROR_CLASS` 0.003, `GELU_ZERO_M2` −0.000754, `GELU_ZERO_M1_PAPER` −0.000543 as the twin's axis).
- **Golden battery:** 13 value-goldens + 3 regime facts, all PASS (18/18 in-module with the contract details).
- **T1.3 twin:** the paper's M1 model (radix-4 tiles of four on a 12-bit register, sequential half-even adds, wide exact accumulator, half-even output, NaN→+Inf boundary coercion, bias-last) FAILS all 9 differing goldens — reproducing the paper's own `[4096]+[1]×1024 → 5116` probe exactly — and PASSES the 3 agreeing goldens. Per-axis attribution landed; **NaN-sign has no value-golden in the published surface → its attribution is a direct probe** (disclosed deviation from the plan's parenthetical, which assumed a golden exists).
- **T1.4:** `[[test]] ane_m2_numerics_gates` + `required-features = ["diagnostics"]` in the same commit; `#![cfg]` rides the file (the path_kernel_sim_g4_alloc precedent); count asserted by the tests, never exit-0-read.
- **Gates (Bench 999):** G1 18/18 + twin discrimination PASS · G2 **2.52–2.69 ns/MAC ≤ 5.0** ×3 warm release runs at K ∈ {64, 1024, 16384} (the first cold-compile run failed under compile-tail load — disclosed in the bench record) · G3 default 2523/0 · G4 dot-path 0 allocs · clippy −D clean on the touched files (2 mechanical findings fixed via `cargo clippy --fix` after `cargo refine` had no corpus rule for the classes — disclosed) · rustfmt on the touched files.
- **T2.5:** overview.md row (`ane_m2_numerics`), catalog §174, Research 703 status → Done, riir-refine Research 469 companion line (separate commit in that repo), AGENTS.md family note.
- **Pre-existing, disclosed, hands-off:** `concept_block_sim` never-used warning under the `--features diagnostics --tests` posture (ooo_audit.rs, present at HEAD).
- **Not owed:** full 56-probe golden extension (owner-gated); release-set binary rebuild (katgpt-core is not the maintained binary's feature surface delta — the ane corpus's binary rides riir-refine's own lane).
