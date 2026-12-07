# Proposal 017 — the spec→binary refinement lane: machine-code FV closure for katgpt-core's Lean-proven leaves

Status: **draft**
Branch: `develop` (per global rule — no feature branches)
Owner: unassigned
Fusion of: riir-refine Issue 269 (the methodology POC) × riir-dapps Issue 170 (the shipped pilot) × riir-chain Proposal 013 (the fleet rollout's first sibling filing — this file's template) × this repo's KatgptProof + the Issue-940 determinism discipline
Related: riir-refine `.proofs/i269/` (the durable recipe), riir-dapps `.proofs/RiirDappsProof/Kat/SplitBinary.lean` (the landed precedent, gate 45→51), riir-chain `.proposals/013_spec_to_binary_refinement_lane.md`, riir-dapps Issue 170 T4 (the fleet-routing task this filing discharges for katgpt-rs), `.proofs/KatgptProof/` (the public instance this extends)

## TL;DR

Extend the **spec→binary refinement** methodology — proved end-to-end by i269 (a 152-byte AArch64 atom of `split_burn_with` refined against `Split.lean`, no `sorryAx`) and landed as a shipped proof by riir-dapps i170 (`Kat.SplitBinary.lean`, the 51-theorem gate) — to **katgpt-core's Lean-proven leaves**, starting with `softmax_fix::margin_equilibrium` (the closed-form precision-cliff margin, Issue 959 family). The win: `KatgptProof` characterizes SOURCE (`Nat`/`Real` specs paired with `SpecTests.lean` self-tests and paired Rust mirrors); a refinement theorem additionally binds the COMPILED bytes at a pinned toolchain + pinned feature posture, closing the last provenance gap between "the spec matches the Rust" and "the compiled kernel implements the spec". This repo is the fleet's public FV instance and the methodology's natural public home: the upstream tooling (google-deepmind `code-verification`, Apache-2.0) and the i269 recipe are already public-safe, and nothing private crosses (coordinator rule C4 holds — this proposal cites only public-class records). Fleet rollout's fourth filing; riir-dapps i170 is the pilot, riir-chain 013 the second.

## The problem this solves

`KatgptProof` proves invariants over SPECS (bridge ranking preservation, scale-invariant attention semantics, the SoftmaxFix numerics family, Sst certification, the Pencil spectral bounds), and each module's `SpecTests.lean` holds concrete instances against the definitions while paired Rust tests/mirrors hold the source to the specs. Nothing binds the BINARY: what rustc at the pinned 1.99.0 emits for `margin_equilibrium` — constant folding of the per-format `c_d = p·ln2` table, f64 op scheduling, the format-enum dispatch — is invisible to every source-level check. The Issue-940 determinism law makes this concrete: an f32/f64 reduction whose result crosses a sync boundary pins its fold ORDER, and the pinned order is a property of the COMPILED loop, not the source text. A binary refinement on a leaf says: *these compiled bytes* — at the pinned toolchain and pinned feature posture — implement the theorem's contract on the leaf's domain.

## The proposed design

Per leaf, the i269/i170 recipe (all steps workstation-side, no new deps; the full 5-step procedure — extraction scoping, skew census, refinement proof, gate integration, paired byte-identity pin — is riir-chain Proposal 013 §"The proposed design" verbatim; cited, not re-derived):

1. **Extraction scoping** — build the leaf's crate at the pinned toolchain for `aarch64-unknown-linux-musl` at a PINNED FEATURE POSTURE (see caveat 6 — this repo's addition to the recipe), check symbol survival, apply the documented `#[inline(never)]` working-tree patch if inlined away (applied + reverted, never landed), record the atom sha256.
2. **Toolchain-skew census** — re-extract at 1.98.1; a bump re-runs extraction + proof, never a silent green (the i170 F3 shape: N postures, one byte string expected).
3. **Refinement proof** — port the i269 skeleton (`§1` byte literal sha-pinned, `§2` closed-subset ISA kernel extended only with the classes the atom actually contains, `§3` decoder `decide`, `§4` machine, `§5` the verbatim spec copy, `§6-8` arithmetic bridges, `§refine` dispatch) under `.proofs/KatgptProof/<Module>/`.
4. **Gate integration** — `PrintAxioms.lean` directives + this repo's proof-gate convention (the inventory/budget wiring KatgptProof already uses; census the exact gate entry point at lane time), axiom budget `≤ {propext, Classical.choice, Quot.sound}`, zero `sorryAx`.
5. **Paired test** — the leaf's spec-match/mirror gains the static sha assertion of the extraction atom under the documented build posture (the source golden-pin convention).

Ranking census (decision-adjacency × purity × atom size):

| leaf | Lean theorem (today) | paired test | purity read | rank |
|---|---|---|---|---|
| `softmax_fix::margin_equilibrium` (the precision-cliff margin, Issue 959) | `SoftmaxFix/Basic.lean` + `SpecTests` | the SoftmaxFix paired mirrors | closed-form arithmetic over per-format constants (`c_d = p·ln2`) — no libm expected; the lane MEASURES symbol survival, never assumes | **1 — this proposal's pilot** |
| bridge ranking comparison (`Bridge/RankingPreserved.lean` `action_bridge_ranking_preserved`) | ✅ + `SpecTests` | the bridge paired Rust mirrors | the comparator (argmax + the Issue-940 first-index tie rule) is pure; score production upstream of it may call `exp` — a lane binds the ordering stage on precomputed scores, disclosed | 2 |
| `sst_certified::certify_decoded_tail` band check (Issue 958) | `Sst/Basic.lean` + `SpecTests` | Sst paired mirrors | relative-tolerance comparisons + magnitude fold are pure; the SVD/factor tail itself is out of leaf scope | 3 |
| sigmoid / softmax exp-bearing leaves (`ScaleInvariant/Sigmoid`, `fixed_log_softmax`) | ✅ | — | **WALL today** — libm `exp`/`log` are external relocations and break the call-free Tacit precondition (the 013 caveat-2 class: record and move on, revisit only if a call-free sigmoid/LUT lands) | — |
| Pencil spectral bounds (`RayleighCF`/`Weyl`/`Loewner`/`Eigengap`) | ✅ | `SpecTests` | out of leaf scope — linalg atoms are loop/vector-bearing; the closed-form Rayleigh quotient is the only conceivable sub-leaf and needs its own scoping lane | — |

## Honest caveats — READ BEFORE IMPLEMENTING (MANDATORY)

1. **The deployed-artifact ISA gap (the i170 F1 class — this proposal's central caveat).** `rust-obj2lean` + `arm64-semantics` are AArch64-ELF-only. katgpt-core has NO single deployed binary — it is a library compiled into every consumer (riir-ai's engine, riir-refine's rulewright, riir-infer's loaders), and each consumer's own toolchain/flags/profile produce different codegen. The refinement binds **katgpt-core's own codegen at the pinned posture** (toolchain + features + profile + target); the chain to any consumer's shipped artifact runs through the spec-match tests, exactly as disclosed in i170 F1/T5. An x86_64 or wasm32 semantics substrate is a separate research lane and is NOT promised here.
2. **The interpreter TCB is OUR closed subset, not the upstream 476-instruction model.** New leaves bring new instruction classes; every class joins the kernel as a `decide`-pinned semantic before the refinement counts. A leaf whose atom resists exact modeling (NEON-heavy kernels, crypto instructions) is a WALL — record and move on.
3. **Cost per leaf is real and uneven.** i269 took a session; i170 T1–T3 took one only because the real crate's atom was byte-identical to the twin's — a luck the census must NOT assume. One leaf per lane, explicit effort wall.
4. **Purity bar.** Call-free leaves only (0 relocations, no PAC/BTI/stack-protector). Alloc-bearing, iterator-heavy, or SIMD-dispatched surfaces are OUT (the Issue-940 SIMD carve-out is precisely the class where compiled form and source order diverge most).
5. **Axiom budget is a hard invariant** — `≤ {propext, Classical.choice, Quot.sound}`, zero `sorryAx`, enforced by the existing gate; a leaf that needs stronger axioms is rejected by design.
6. **Feature-posture variance (this repo's own hazard, stronger than any sibling's).** katgpt-core carries ~198 optional features; feature-gated bodies change inlining and codegen. The extraction pins ONE feature posture (the pilot: the leaf's minimal enabling set, named in the gate comment); the refinement's claim is posture-scoped by construction and the G4 disclosure carries the posture line. A consumer at a different posture gets different bytes — that is what caveat 1's spec-match chain is for.

## Fusion lineage

- **riir-refine Issue 269** (`.proofs/i269/`) — the methodology (obj2lean extraction, closed-subset kernel, refinement shape, skew census). Produces: the recipe cited, not re-derived.
- **riir-dapps Issue 170** (`.proofs/RiirDappsProof/Kat/SplitBinary.lean`) — the shipped precedent (extraction decision menu F2, byte-identity collapse, gate wiring 45→51, deployed-gap disclosure grammar F1). Produces: the per-leaf checklist.
- **riir-chain Proposal 013** — the fleet template + the first sibling filing; this file is the katgpt-rs leg of its Phase 3.
- **KatgptProof + the Issue-940 determinism law** (this repo) — the source-spec half of every leaf and the reason binary binding matters here (fold ORDER is a compiled property).

## GOAT gate

Correctness feature — the gate adapts (no latency bars), riir-chain 013's shape:

- **G1 (correctness):** the refinement theorem kernel-checks — exit 0, no `sorryAx`, axiom budget within `{propext, Classical.choice, Quot.sound}`, the repo's proof gate GREEN at the bumped count.
- **G2 (provenance):** extraction sha256 pinned in proof + gate comment; skew census ≥ 2 toolchain pins; the FEATURE POSTURE named beside the profile (caveat 6) so the bytes are reproducible.
- **G3 (no regression):** existing theorems untouched; the count bump additive; paired mirrors still pass.
- **G4 (honesty):** the deployed/posture-gap disclosure present in the module header AND the AGENTS FV row (the i170 (e)-row shape). A filing without it is rejected at review.

## What ships now vs deferred

### Ships now — Phase 1 pilot scope
The `margin_equilibrium` leaf only: extraction census (feature-posture pinned) + refinement + gate bump under `.proofs/KatgptProof/SoftmaxFix/`, plus the AGENTS FV-table row. The i170 T1→T3 arc; the recipe cited, not re-derived.

### Deferred — Phases 2–3
The ranked leaves (one lane each, GOAT-gated per leaf); this proposal IS the Phase-3 fleet filing for katgpt-rs (riir-ai 066 / riir-neuron-db 004 carry the sibling legs).

### Explicitly NOT shipped by this proposal
An x86_64/wasm32 semantics substrate (research lane first); whole-process verification; any change to katgpt-core SOURCE (the extraction patch is working-tree-only, never landed); binary refinement of SIMD/dispatched kernels.

## Phased rollout (sketch — a plan would expand this)

### Phase 1 — the margin_equilibrium pilot
- [ ] T1.1 extraction census at the pinned feature posture (symbol survival / inline decision / skew, sha pinned)
- [ ] T1.2 refinement module + gate bump, full gate GREEN
- [ ] T1.3 AGENTS FV-row + HISTORY record

### Phase 2 — the ranked leaves
- [ ] T2.x one lane per leaf (bridge comparator, sst band check), each GOAT-gated

## Risks

1. **Compiler drift** — any toolchain bump re-runs every leaf's extraction + proof (pins make it deliberate).
2. **Posture drift (this repo's own)** — a feature-set change on the pinned posture re-pins the bytes; the G2 posture line makes the re-pin a named act.
3. **TCB growth** — each new instruction class joins OUR kernel; the purity/size ranking + the explicit wall bound it.
4. **Overclaim risk** — prose saying "the compiled kernel is proved" when consumers compile different bytes. The G4 disclosure gates this at review.

## Out of scope

Formal verification of consumer repos' shipped artifacts (each repo files its own leg — riir-ai 066, riir-neuron-db 004); SIMD kernel refinement; any perf claim (the refinement adds zero runtime code).

## References

1. Google DeepMind, **"Formal Verification of Signal's Security in Lean"** — `google-deepmind/code-verification` (Apache-2.0). The tool (obj2lean + AArch64 semantics); we ship our own closed-subset kernel, not their whole-process TCB. (distilled)
2. riir-refine Issue 269 / `.proofs/i269/I269Refinement.lean` — the in-fleet methodology record. (distilled)
3. riir-dapps Issue 170 / `.proofs/RiirDappsProof/Kat/SplitBinary.lean` — the shipped pilot (landings `9a5bb1c`/`51766b8`/`528fe44`). (distilled)
4. riir-chain Proposal 013 — the fleet template. (distilled)

## TL;DR

Ship Phase 1 (the `margin_equilibrium` binary refinement pilot) as this repo's next FV lane: the recipe is proven twice in the fleet, KatgptProof is the public instance the methodology most belongs in, and the pilot closes the source→binary provenance gap for the closed-form numerics leaf — with the library-consumer posture gap disclosed in the same breath.
