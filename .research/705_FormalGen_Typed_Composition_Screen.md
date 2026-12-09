# Research 705: FormalGen — Typed Composition Screen + Assembled Fixture Evidence over a Verified Registry

> **Source:** [FormalGen: Agentic formalization and verification of physical mechanisms for compositional design](https://arxiv.org/abs/2611.41809) — Lee Marom, Markus J. Buehler (MIT), arXiv:2611.41809v1, submitted 2026-11-30. Paper CC BY-NC-ND 4.0 (cite-only). Code **public Apache-2.0**: `lamm-mit/FormalGen` @ `84c9d2a565a9c4be022d13d3ca33522b044030e4` (cloned to `.raw/formalgen`, method-mined, removed at filing).
> **Date:** 2026-12-08
> **Status:** Active — GOAT (fusion); Super-GOAT promotion gated on riir-refine Plan 453 T1.1 ≥ 10 ground-truth pairs AND G2 green AND a pre-tier external re-sweep (the late-2026 agentic-Lean/registry-composition wave) · same-landing demotion law (refine gate commit + a katgpt-rs grade-line commit citing the refine hash, the Issue-798 sibling-commit law) · Claude verdict: session a3663a40 AGREE (r1 REVISE → r2 AGREE + close), then owner challenges 1–3 and this note MOVED here from riir-refine 487 per the routing challenge (the 673/198 precedent: methods notes land in katgpt-rs, consumer distills in the consumer repo); re-adjudication session 098a778b: round 1 REVISE (stale-487 refs; cross-repo same-commit wording; classification trim; re-sweep clause; 292 signal-diff) addressed → round 2 AGREE
> **GRADE LINE (2026-12-10, Plan 453 Phase 2 landed — refine `479468541`):** G1 PASS (44/44 positives compose-compatible; 9/9 planted negatives screened out 3/3/3 per class — shape machine-derived, posture/region declared-encoded through the exact-rational leg), **G2 PASS — mean recovery rank 3.61 ≤ 7.34** (the T1.3 pin; baseline same-read 14.45; the fixture-space eval, disclosed — NOT the full-pair-space shape), G3 projection NOT MET (registry-only 55.6 ms median vs the ≤ 1.0 ms bar — the registry build dominates; the FM leg is µs-class) → the lane stays report-only; Phase-3 run-path wiring BLOCKED until a cost pass. Fixture v1.1 correction rode the same landing (the T1.1 file-order owner heuristic mis-attributed 4 `let notes` local-var rows; surface-based re-derivation; bar NOT re-pinned). Cell record: riir-refine `.benchmarks/179`; the gates' G2 cell + the T1.1 ≥ 10-pairs trigger are both green — the pre-tier external re-sweep is the remaining Super-GOAT gate.
> **Related Research:** **the Lean/FV lineage (completed sweep, owner challenge 2):** 198 (Lean4Agent — agentic Lean workflow verification, the closest internal methods cousin), 351 (cross-repo Lean4 FV pattern — the `.proofs/` rollout capture, C1–C6), 673 (Lean-verified precision + rounding-bug atlas — landed `KatgptProof.SoftmaxFix.logTarget_sign`, FloatLib composed-bound methodology), 104/088 (AlphaProof Nexus), 170 (LEAP blueprint-DAG proof search), 292 (the FV-gap predecessor) · **consumer-side:** riir-refine 412 + 452 (consumer distills), **488_Compose_Screen_Guide.md** (private selling-point guide) · dismissed cousin katgpt-rs 294 (manifold navigation — signal-diff §2.4)
> **Related Plans:** riir-refine 453 (consumer: compose screen + assembled fixture evidence + compose-mass accounting); katgpt-rs 643 (hoist SPEC, DEFERRED — the generic kernel; trigger (a) candidates: grams act verification seam OR a `.proofs/` compose-lane)
> **Classification:** Public — generic modelless math (the method; consumer specifics live in the private refine guide 488)

---

## TL;DR

FormalGen formalizes published physical mechanisms as category-theoretic models — **interfaces are typed objects** (quantity label + SI dimensions + carrier type + admissible domain), **laws are morphisms** `f: (X,D_X) → (Y,D_Y)` with domain preservation `f(D_X) ⊆ D_Y` — then: (a) ranks candidate connections by **typed-interface match + JOINT domain feasibility** (Z3 over linear constraints; nonlinear ones disclosed-omitted), recovering 100 verified connections at rank 455 vs 15,166 for connectivity ranking (**97% fewer candidates**, precision@k 20-22% vs 3.0% base rate); (b) **assembles chain certificates from constituent law proofs without proof search** (794/794 chains accepted vs 268/794 by default tactics from scratch), and chains certified by proof reuse grew **27×** while the registry grew only 4× (8→32 mechanisms); (c) mutates verified models with genetic operators (addition / substitution / crossover) where **Lean checks behavioral claims BEFORE finite-element testing**.

**Distilled (modelless, no training anywhere):**

A verified model registry — laws as morphisms over typed interfaces, per-law proofs as certificates, an expensive end-to-end leg as the final oracle — gains three primitives:

1. **Compose screen** — typed-interface feasibility screen over PAIRS: signature match then JOINT feasibility (feature/posture sets jointly resolvable; region overlap/adjacency; unknown interactions disclosed-omitted, never silently assumed). Automates the front of composition adjudication.
2. **Assembled fixture evidence** — a pair's adjudication priced by assembling per-node evidence verdicts + ONE composition arm, without a from-scratch end-to-end run. Honest limit (verdict round 2): unlike a Lean law proof — which holds over its whole domain and composes soundly — a fixture battery covers only its LISTED inputs; assembled evidence is an adjudication AID measured against the end-to-end oracle, never a soundness proof. Corpus-scoped: the workspace's five `.proofs/` Lean instances are the domain-wide exception (§2.4) — over THOSE registries the paper's certificate assembly applies at full soundness. The end-to-end oracle stays ground truth (never bypassed).
3. **Compose-mass accounting** — evidence-backed-pair growth vs registry growth (the 4×-vs-27× metric): the composition surface becomes a measured quantity.

**Primary consumer (fusion priority #1):** the riir-refine rule corpus — the instantiation (selling point, corpus mapping, compose-mass UX) lives in the private guide 488 + consumer plan 453; this note owns the method.

## 1. Paper Core Findings

1. **Interface typing is the cheap screen.** Signature `s(x) = (canonical quantity label, SI dimension powers, carrier type)`; typed match retains 36,120/418,793 field pairs (91.4% cut). Canonicalization = fixed alias table.
2. **Joint feasibility beats per-range checks.** 46 pairs pass every individual bound yet fail jointly (Z3 over linear constraints); nonlinear constraints are recorded as OMITTED, never silently dropped. Fixed-parameter propagation to fixpoint first (`connection_screen.py:fixed_by_owner`).
3. **Connectivity ranking carries almost no feasibility signal.** Top-1000 KG-ranked pairs pass at 3.2% vs 3.0% base rate; typed-match ranking reaches 18-22%. Recovery to 100 verified connections: rank 455 vs 3,148 (typed only) vs 15,166 (connectivity).
4. **Fault diagnostics**: connectivity missed all 30 seeded faulty variants; domain checks caught 28, dimensions 5; algebraically-equivalent rewrites all accepted (soundness over recall).
5. **Proof assembly is both cheaper and more complete than proof search.** Assembled domain-preservation proofs: 794/794 chains with zero search; default tactics from scratch: 268/794 under budget. Registry 8→32: proofs 58→234 (4×), 2-mechanism chains 175→4,766 (27×), plus 14,872 three- and 40,015 four-mechanism chains — 59,653 total, all certified by assembly.
6. **Mutations over verified models**: addition, substitution (fixed input-output boundary — the demote-the-loser shape), crossover (subdiagram transfer via entry/exit maps — the FACE shape). Verify-before-test caught a modeling fault the kernel could not (Lean-passing candidate failed FEA; wall law replaced, accepted on the 4th pass).
7. **Subcomposition reuse**: a verified group serves as a composite morphism provided its assumptions hold — cumulative discovery.

## 2. Distillation

### 2.1 The fusion (pinned claim)

**Typed-interface composition screening (canonical-surface match + joint posture/region feasibility, nonlinear unknowns disclosed-omitted) plus assembled fixture evidence from per-node evidence batteries (an adjudication aid measured against the end-to-end oracle — never a soundness claim), over a verified model registry — mechanically ranking composition candidates and pricing composed artifacts by assembled evidence, with compose-mass accounting — distinguished from proof-search lanes (AlphaProof Nexus/LEAP: search, not screening) and from workflow verification (Lean4Agent: verifies ONE workflow's steps, no registry composition ranking) by the pair-level joint-feasibility decision over the registry itself.**

Generic mapping (consumer instantiation in the private guide 488):

| FormalGen | generic registry analog | katgpt-rs |
|---|---|---|
| law / morphism | verified node with typed surface | `compose_screen` records (643 spec) |
| interface (quantities + domain) | node signature | `InterfaceRecord` |
| canonical concept + aliases | fixed alias table | kernel |
| typed match | surface overlap + compat | `typed_match` |
| joint linear feasibility | typed JOINT check, budget-capped | Fourier-Motzkin leg (`UndecidableBudget`) |
| per-law certificate (Lean) | per-node evidence (analog, input-listed) | — |
| certificate ASSEMBLY (sound: whole-domain Lean) | assembled EVIDENCE (measured: input-listed) | chain-guarantee fold |
| mutations | addition/substitution/crossover over verified nodes | — |
| test stage (FEA) | expensive end-to-end oracle | — |
| registry growth 4×/27× | compose-mass accounting | — |

Consumer instantiation: the private riir-refine guide 488 (corpus mapping, selling point, compose-mass UX) + plan 453 — pointers only, per the 673 precedent.

### 2.2 Consumer reframe (priority #1 — strong)

The rulewright's composition adjudication is manual and its composition surface unmeasured; the compose screen, assembled evidence, and compose-mass accounting mechanize and price it. Full consumer case: guide 488 (private) + plan 453.

### 2.3 Game reframe (priority #2 — moderate, not primary)

Game-side analogs ship as late refusals, not registry ranks: the interaction book's walk dry-runs requirements before applying; the RUN press refuses interface-mismatched vessels (basename-keyed asset index); the editor's `covered_twice` refuses double band coverage (a JOINT-feasibility refusal at authoring — the closest shipped cousin of §1.2). The gap is ranking, not feasibility; not the primary consumer. Decision family (ESC tables): no cross-lane composition surface — thin, not pursued.

### 2.4 Signal-diffs (every coverage dismissal — COMPLETED after owner challenge 2)

**The Lean/FV lineage (missed at filing — the `lean` grep never ran; completed 2026-12-08 with full reads):**

- **198 (Lean4Agent, arXiv:2606.06523)** — agentic Lean verification of agent WORKFLOWS: Layer 1 structural (types/graph well-formedness), Layer 2 Hoare-style pre/postconditions under the `LLMExec` assumption, Layer 3 trajectory localization; LeanEvolve = formal-guided revision. Closest internal methods cousin. Differs: verifies ONE workflow's step graph (a trajectory), not a REGISTRY of composable mechanisms; no typed-interface composition ranking, no pair feasibility screen, no mutation operators over verified models, no proof-assembly benchmark. Its "missing" table even names "proof certificates: proposed, never implemented" (Research 106) — the certificate-composition surface was an open gap, not a shipped capability. Compose, never merge: Lean4Agent gates a workflow; FormalGen screens a registry's composition space.
- **351 (cross-repo Lean4 FV pattern)** — the standing process capture: 79 theorems across 4 `.proofs/` instances (at its date; more now), conventions C1–C6, spec-self-test + paired Rust spec-match protocol, private-theorems/public-process split. This — not AGENTS lore — is the correct citation for "the workspace's Lean proofs": whole-domain theorems (any-interleaving conservation, every-mint-path ceiling, at-most-once replay, every-scalar boundedness), gated by proof gates with axiom budgets and perturbation negative-controls. Differs from the pinned claim: proves INVARIANTS over existing code; never screens compositions or ranks registry pairs. Over a `.proofs/` registry, FormalGen's assembly applies at FULL soundness — that consumer class is 643 trigger (a).
- **673 (Lean-verified precision + rounding-bug atlas)** — the numerics-certificate lane: `KatgptProof.SoftmaxFix.logTarget_sign` LANDED (proof_gate 57→58, axiom budget pinned, SpecTests + paired Rust spec-match), and FloatLib's `roundoff` tactic = per-op rounding theorems COMPOSED into one bound (assembled certification at the capability level — the closest in-stack precedent for sound assembly). Differs: composes bounds WITHIN one certificate over one program's ops; no registry-scale chain enumeration, no composition-feasibility ranking, no compose-mass accounting. Its own prior-art grep (TorchLean|FloatLib|LeanSoftmax: zero workspace hits at its filing) is the house pattern this note's sweep failed to run at birth — corrected here.
- **104/088 (AlphaProof Nexus) + 170 (LEAP)** — LLM-aided formal PROOF SEARCH lanes (Ralph loops, blueprint→formal DAGs, compiler-feedback evolution). FormalGen's assembly-vs-search benchmark (794/794 vs 268/794) is the counterpoint to exactly these: search proves NEW statements; the screen+assembly pricing EXISTING verified nodes. Compose (search lanes remain the tool when a chain guarantee is missing), never merge.
- **452 (lean_svm percolator sec family, refine)** + **412 (rounding-bugs numerics distill, refine)** — consumer distills of Lean-adjacent sources (the lean-svm/percolator security transcriptions; the 673 atlas's refine half). No composition surface.
- **Plans 223 (lean4agent fusion), 441 (lean spec self-testing), 587 (action_bridge monotonicity proof), riir-chain 004 (LatCal Lean4 roundtrip)** — the FV rollout's plan artifacts; invariant-shaped, not composition-shaped.
- **292 (the FV-gap predecessor)** — the gap-analysis note that preceded the FV rollout ("zero machine-checked proofs", written when none existed); a motivation record for the bridge-monotonicity arc, no composition surface — dismissed.
- **katgpt-rs 294 (Viable Manifold Graph)** — Jacobian-volume navigation of a latent subgraph; different mechanism entirely, dismissed.

**Non-Lean cousins (from the original sweep, unchanged):**

- **`span_shape_dispatch` / `kernel_pregate` / `ane_pregate`**: consume span/path signals to narrow the per-query retrieval fan-out (ranking/pruning over rules for ONE input). The compose screen screens COMPOSITION feasibility of registry PAIRS. Different signal AND decision; compose, never merge.
- **`compose-not-merge` convention**: an adjudication OUTPUT applied manually — no typed screen, no joint feasibility, no evidence assembly, no accounting. The screen mechanizes its front.
- **grammaturgy `Compose` seam** (generation, abstain-typed) + **`descent_repair`** (bounded single-element moves over ONE corrupted document): neither types interfaces across a registry, screens pair feasibility, or assembles evidence; the grams side stays a second-instance candidate only (the two-instance law).
- **`feature_closure.py` / `cfg_row_implication_gate`**: posture-axis joint feasibility cousins — composed into the screen's posture leg.
- **GOAT gates** (pre-registered falsifiers before expensive benches): the verify-before-expensive-test culture lived workflow-wide; the paper's addition is the COMPOSITION claim with assembled certification — which no gate does today.

### 2.5 Stationary-surface check (4a)

The compose screen is a pure function of registry metadata — a STATIC surface. All outputs are LEVEL readouts (precision@k, evidence-backed-pair counts, compose-mass ratio). No dynamics signal anywhere.

### 2.6 PoC posture + process record

Novelty rests on the §2.4 completed sweep (external: no published analog of typed-interface + joint-feasibility composition ranking over a verified registry — closest: semantic scientific-workflow composition, unquantified; near-concurrent arXiv:2612.02353 single-field QM library building; internal: zero after the signal-diffs above). The QUALITY axis ("97%-class reduction on OUR corpus") is pre-registered, not claimed — Plan 453's G2 bar with its falsifier. No defend-wrong PoC owed: the paper's Apache-2.0 code (pinned sha) demonstrates the mechanics; every input the fusion needs ships.

**Process record (owner challenges 1–3, this filing):** (1) "we do have lean?" — the soundness-limit sentence was corpus-scoped but read workspace-wide; amended (the `.proofs/` exception + 643 trigger-(a) consumer class). (2) "did you really grep?" — no, not fully: the `lean` axis never ran at filing; the sweep above is the completed record, and the verdict was re-adjudicated on it (fresh session). (3) routing challenge — the note moved from riir-refine 487 to here per the 673/198 precedent (methods → katgpt-rs public, consumer distills → consumer repo); refine 487 removed, its number burned (monotonic, never reused).

## 3. Verdict

**GOAT (fusion) — Super-GOAT promotion written and gated.** Scoring (re-adjudicated on the completed sweep): Q1 no prior art on the pinned claim — external searches found no published analog; internal completed sweep returns cousins on every SIDE (agentic Lean verification, FV process, numerics certificates, proof search) but none doing typed-interface composition screening + pair feasibility over a registry; each dismissed above with a signal-diff. Q2 new behavior class — mechanical composition adjudication + assembled pair evidence are capabilities no consumer registry has (manual + end-to-end only). Q3 selling point — "the registry ranks compositions by typed interface and joint feasibility and prices composed artifacts by assembled evidence before the expensive oracle, with compose-mass accounting." Q4 force multiplier — consumer corpus + evidence-gate discipline + accounting harness + gram-family second-instance candidate + the `.proofs/` conventions: ≥2 pillars. **Downgrade history:** scored Super-GOAT at filing; round-1 REVISE (thin ground truth ~5 faces; certificate overstatement) → GOAT with promotion trigger. **Promotion trigger (pre-written): riir-refine Plan 453 T1.1 collects ≥ 10 ground-truth pairs AND G2 (recovery-rank bar) is green AND the pre-tier external re-sweep re-runs the agentic-Lean/registry-composition search (the 2612.02353 lineage — a concurrent prior-art hit downgrades the grade BEFORE promotion, never after) — then the grade re-tiers in the same LANDING: the refine bench-record commit, plus a katgpt-rs grade-line commit on this note citing the refine hash (the Issue-798 sibling-commit law; a literal same-commit demotion is impossible across two repos).**

**MOAT gate**: riir-refine consumer-first — in scope (corpus structure, selection math, eval harness, rulewright-consumed primitive); this katgpt-rs note carries the public method + the generic kernel spec (643, DEFERRED hoist — activates on a second consumer or 453 G2 green; keyless under an existing umbrella, never a new key). No public leak: the method is published-paper-derived (cited); consumer specifics stay in the private guide.

**Routing (owner-corrected):** this note (705, public, methods) · guide 488 + consumer plan 453 (riir-refine, private) · hoist spec 643 (katgpt-rs, deferred). Fusion priority ladder #1 (self-evolve stack) satisfied at the consumer. Proof path: Plan 453 T1 (fixture + falsification arm + pre-registered bars); ungoat discipline applies — failed gates strike the grade in the same commit.
