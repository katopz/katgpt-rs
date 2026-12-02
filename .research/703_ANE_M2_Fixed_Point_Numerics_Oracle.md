# Research 703: ANE M2 Fixed-Point Numerics Oracle (123-code/Apple-Neural-Engine)

> **Source:** 123-code/Apple-Neural-Engine @ `57c9eb1e9e865d3dc19ab8ca9a1124d202a1845e` (2026-12-01) + the author's technical blog https://joseignacio.vercel.app/m2-neural-engine-fpga ("How Does the Apple Neural Engine Work?")
> **Date:** 2026-12-02
> **Status:** Done — LANDED as Plan 642 (the `ane_m2_numerics` oracle primitive, `crates/katgpt-core/src/ane_m2_numerics.rs`, Bench 999 GOAT PASS: G1 discriminating-fixture 18/18 + the twin reproducing the paper's 5116 probe, G2 2.52–2.69 ns/MAC ≤ 5.0, G3 unchanged, G4 alloc-free; opt-in `diagnostics` umbrella, KEYLESS member; 2026-12-02)
> **Related Research:** katgpt-rs **377** (Bryngelson arXiv:2606.22283 — the M1 paper distill; THIS note is its M2 numerics follow-up and carries a correction to 377's item 5), 223 (maderix/ANE distill), 224 (coremltools); **riir-refine 469** (the corpus-mining verdict for the same source — ranked candidate table, dedup evidence, batch plan 436)
> **Related Plans:** katgpt-rs 379 (`ane_roofline`, DEFAULT-ON, Bench 379), 439 (`ane_fused_chain`, DEFAULT-ON), **642** (the `ane_m2_numerics` oracle primitive — filed with this note)
> **Classification:** Public

---

## TL;DR

A measured, bit-exact software model of the **M2 Apple Neural Engine's MAC + epilogue arithmetic**: products on an exact 2^-16 fixed-point grid (ties **away from zero**), summed in a **32-bit signed integer** (bias loaded first), sticking at ±Inf when |sum| ≥ 2^15 (= 32,768), NaN keeping its own sign, denormals kept — verified against ~221k silicon outputs and re-verified on a $25 FPGA across 296,323 outputs, bit for bit. The Bryngelson M1 model (fp32-class accumulator, half-even, NaN→+Inf, denormals flushed) reproduces only **26/56** M2 probe rows.

**Distilled for katgpt-rs (modelless, inference-time):** the transferable primitive is an **arithmetic-parity oracle** — `ane_m2_numerics` (keyless member of the `diagnostics` umbrella): pure raw-`u16`-bit functions (`m2_dot`, `m2_matmul`, `conv`, epilogue) that PREDICT the chip's answer for any fp16 inputs, fixture-gated against the published probe goldens. This is the Issue-959 fixed-form-numerics family shape (`fixed_log_softmax`: "Instrument-grade only, never a serving forward") applied to silicon semantics: a pinned arithmetic contract, opt-in, zero-dep, deterministic by construction.

**Why the workspace needs it:** every ANE parity rule in the corpora names a **host reference** — and for MAC-class claims the host is structurally the wrong oracle (IEEE half-even + fp32 accumulation vs the chip's ties-away + exact fixed-point; the chips disagree on predictable inputs: `[4096, 1×1024] ones` → chip 5120, host 5116-class). `ane_roofline` models COST (routing), not arithmetic. The parity lane has a WHEN (`ane-stage-parity-gate`) and a form gate (`ane-int8-matmul-shape-silent-wrong-gate`) but no WHAT. This supplies the WHAT.

---

## 1. Source core findings (the measured M2 contract)

MAC (`oracle/m2_mac.py` at the pin):

| Stage | Measured behavior |
|---|---|
| Product | Exact fp16×fp16; NaN acts as inf **with its own sign**; `0×inf → +0`; **denormal inputs kept** |
| Product drop | `Ea + Eb < -16` (denormals = exponent -14) → product dropped to 0 (alignment shift > 20, `MAX_SHIFT` 20) |
| Product rounding | Multiple of **2^-16**, ties **away from zero** |
| Accumulator | Exact fixed-point, sign + 31 bits, LSB 2^-16; NO tile rounding visible (M1's radix-4 12-bit windows are absent) |
| Overflow | \|sum\| ≥ 2^15 **sticks at ±Inf** (no wrap); `Inf−Inf → +0`; index order matched every order probe |
| Output | → fp16, ties away (`2048+1 → 2050`, `2052+1 → 2054`); denormal outputs kept |

Epilogue (`oracle/m2_epilogue.py`): bias → 2^-16 grid (ties away) **into the accumulator BEFORE the products** (implemented as lane −1: `m2_dot([bias16]+x, [0x3C00]+w)`; matters for overflow timing — "bias 2e4 then +2e4, −2e4 overflows"); fp32 biases pre-rounded to fp16 RNE; convert to fp16 (ties away); **scale = separate fp16 multiply after conversion** (ties away; **zero loses its sign**: `0×−2.5 → +0`); ReLU on fp16 output; activations = measured 65,536-entry tables, **fused == standalone for all 65,536 inputs**, and **no closed form reproduces them** (uniform 33-knot PWL ~40 ulp; bit-segmented tables fit tanh to ~0.75 ulp only; sigmoid error class ~0.003; sigmoid flat below −9.93; exp→Inf above 11.09; gelu(0) = −0.000754 vs paper's −0.000543).

Context figures (blog, corroborating Research 377's cost model): 0.19 ms dispatch floor with 98% overhead (fuse everything: 32 fused conv+ReLU ≈ one layer's cost; batch 512 → 1.5 µs/sample); 2 MB on-chip scratchpad (M1) / 4.72 MB (M5); weights stream from DRAM every dispatch (int4 palette 2.37×, sparse 1.55–1.64×); power rail off when idle — first call after ~5 s idle ≈ 260 ms; **LLM decode is bandwidth-bound on ANE** (GPU 2.7× faster at batch 16) while prefill/encoders win — externally confirming our own closed negatives (Issue 564: Moka ANE 4.66× slower; riir-ai ANE-hybrid closed-negative).

## 2. Distillation + fusion

**Path 0 (mandatory decomposition):** the value is MATH, not a training loop — pure inference numerics. Every component is modelless-validable BY CONSTRUCTION (the oracle IS deterministic pure arithmetic over bit patterns): product stage (closed-form), accumulation (closed-form), conversion (closed-form), epilogue (closed-form), activation tables (measured data, not derivable — carried as regime facts, never fabricated). **No training deferral exists; no §3.5 panel owed** (clearly pure-hardware source; the technique-stripping pass already ran).

**Novelty (the pinned claim, §1.5 form):** *a bit-exact software model of the M2 ANE MAC+epilogue arithmetic (fixed-point 2^-16 products, 32-bit int sum, ties-away, sticky-±Inf-2^15, NaN-sign-preserving, denormal-keeping, bias-first) as a fixture-gated Rust primitive for ANE parity work, distinguished from Research 377's `ane_roofline` (cost model, explicitly no arithmetic) by supplying the numeric oracle the corpora's parity rules currently lack — a host-IEEE reference is structurally wrong for the MAC class.*

- **Published prior art (§4, run 2026-12-02):** the **Q16.16 fixed-point accumulator mechanism** was published before — the M1-era reverse-engineering line (ideaverse.ai "Retrospectively Reverse-Engineering Apple Neural Engine": "the accumulator is kept in 32-bit Q16.16 fixed-point form and then read out as FP16"; techstacks repost) — and Bryngelson arXiv:2606.22283 is already distilled here (Research 377). What remains novel: the **M2 rule set** (rounding direction, NaN semantics, denormal handling, product-drop condition, bias-first ordering, sticky overflow) + the bit-exact verification rigor + the measured activation tables. Prior art corroborates the mechanism CLASS; it does not carry the RULES or the oracle. Novelty survives at the mechanism level we claim (the oracle + the rules), not at class level — recorded honestly.
- **Workspace-clean:** greps over katgpt-rs/riir-infer crates for `m2_mac|mac_oracle|ane_m2|ties.away|ties_away` = zero; `ane_roofline` is cost-only; Issue 940 pins REDUCTION ORDER (sequential folds, tie rules) but has no silicon-semantics model; Issue 959's family is softmax-form numerics. No owner.

**Fusion (what none of them alone gives):**
- × **Research 377 / `ane_roofline`** (DEFAULT-ON): together = the complete ANE model — the roofline answers "where should this op run and what will it cost", the oracle answers "what will the chip return, bit for bit". One chip, two models, no overlap.
- × **Issue 940 determinism law:** the M2 contract IS a pinned reduction law with a fixed tie rule (index order matched every order probe) — the same discipline this repo already mandates for sync-crossing f32 reductions, now available for silicon-parity claims.
- × **Issue 959 fixed-form softmax family:** same shape — instrument-grade, fixture-pinned, opt-in, never a serving forward. The oracle joins that family as its silicon-semantics member.
- × **the ane corpus's parity lane** (riir-refine 469 / plan 436): the rules get their instrument; the oracle's G1 goldens are the same published probe values the corpus fixtures pin.

**Game/consumer reframe (step 4):** game-side — ANE-routed per-NPC inference (`npc_brain.mlpackage`, `NpcBrainRouter`) currently has no numerics contract; when an ANE-served brain forward drifts, the oracle predicts whether the drift is the CHIP's arithmetic (expected, tolerance-class ~0.003 on activations) or a compile/lowering bug (unexpected). Consumer-side (priority #2) — the rulewright's ane corpus consumes the rules; the oracle itself is not a rulewright surface (no retrieval/trajectory axis) — recorded thin honestly. The consumer need is the ANE lanes' parity work, which is real but not yet active (see caveats).

## 3. Verdict

**GOAT** (not Super-GOAT): a provable capability gain (chip-parity prediction without silicon — the G1 gate is runnable in CI on any OS) over the current approach (no oracle; host-IEEE references that are structurally wrong for MAC claims). Not a new capability CLASS for the product — it is an instrument. The corpus's ane domain gets the decision content (riir-refine 469); katgpt-core gets the primitive.

**Q1 novelty:** yes at the pinned mechanism level (rules + oracle), with the Q16.16-class prior art + Research 377 recorded as corroborating class-level precedent — the note does not claim the fixed-point accumulator as a discovery.
**Q2 new behavior class:** for the workspace, yes — first bit-exact silicon-semantics oracle. (Step-4 reframes above; the game reframe is moderate, the consumer reframe thin-but-real — the ANE lanes' parity lane.)
**Q3 selling point:** "our ANE lanes verify numerics against a bit-exact model of the chip, not host IEEE" — true and useful; instrument-grade, hence GOAT not Super-GOAT.
**Q4 force multiplier:** yes — connects ane_roofline + Issue 940 + Issue 959 + the corpus parity lane (≥2 pillars).

**MOAT gate (katgpt-rs):** PASS — fundamental/base primitive via fusion (arithmetic contract), the ane_roofline slot's numerics twin; promotes/demotes tracked per stack like any primitive. Tier routing honored: no serving-arm content (this is an instrument, not a serving posture — nothing rethink-class lands in a public repo).

**Plan:** [katgpt-rs/.plans/642_ane_m2_numerics_oracle.md](../.plans/642_ane_m2_numerics_oracle.md) — module in katgpt-core as a KEYLESS member of the existing `diagnostics` umbrella (the `fixed_log_softmax` fold precedent, plan 635 tier 2, `1a4e6e3f1`; no new feature key, feature_count_pins untouched), fixture-gated, ungoat law armed (fails its gate → demoted in the same commit).

## 4. Corrections to the existing record

- **Research 377 item 5 carries a supersession flag:** its M1 numerics model ("fp32-class wide accumulator, radix-4 tiles") is measured WRONG on M2-class silicon (26/56 probes). One pointer line added to 377 at this filing; the roofline primitive itself is UNAFFECTED (cost axes, not arithmetic).
- **Generation-pinning law:** arithmetic models are per-chip-generation facts; an M1-class host claim using the M2 rules (or vice versa) is the misuse class the corpus rules pin (riir-refine 469 R2).

## 5. Honest caveats

- Single-generation claim (M2/h14g only; the repo's own open question is whether M3/M4/M5 hold). The primitive carries the generation pin in its API (`AneGeneration::M2H14g` — other generations refuse loud, never interpolate).
- **No live consumer today.** No ANE lane currently runs bit-exactness claims; the oracle arms the moment the stage-parity gate's "before trusting a new compiled artifact" trigger fires on an ANE-served lane (clef-ane, laya e8 table stack, npc_brain). The Issue-959 posture covers this: instrument-grade, shipped when the surface is small.
- Source has NO LICENSE → the primitive is authored from the PUBLISHED RULES (blog + docs/numerics.md tables, short quotes only); goldens are the prose-published probe VALUES (facts — 13 enumerated values + 3 regime facts; the full 56-probe set lives in the repo's unlicensed `m2_probes.json` data file, NOT copied — extending to it is an owner-gated call or an on-device re-derivation); no repo bytes ship; no outbound PR ever.
- Activation tables are MEASURED DATA (~8 × 65,536 entries in the repo's npz files, 5.1 MB) — the primitive does NOT carry them; it carries the closed-form MAC/epilogue contract + the activation-table FACTS as regime notes (boundaries: sigmoid flat < −9.93, exp→Inf > 11.09, error class ~0.003). A future table-backed arm would need its own licensing review — out of scope here.
- The `24/50` vs `26/56` probe-set inconsistency in the source (numerics.md vs m2_mac.py) — two different probe sets, same direction; quoted with its set name or not at all.
