# Research 717: Adversarial Ablation Faithfulness — Circuit-Explanation Validity for the Census Family

> **Source:** Asher, ["Mechanistic Faithfulness"](https://asher.earth/blog/mechanistic_faithfulness) (asher.earth; LessWrong twin: ["Adversarial Ablation as a More Robust Metric for Mechanistic Interpretability"](https://www.lesswrong.com/posts/NfpRDqzJXafv7qgeq/adversarial-ablation-as-a-more-robust-metric-for-mechanistic)) — read live over the wire 2026-12-19; no arXiv paper for DCP itself found (blog/LW only). Method lineage inside the post: SPD [arXiv:2506.20790 "Stochastic Parameter Decomposition"] (Bushnaq, Braun, Sharkey 2025), APD (Braun et al., "Interpretability in Parameter Space: Minimizing Mechanistic Description Length with Attribution-based Parameter Decomposition" — title verified, ID not pinned), Bushnaq's adversarial-ablation LW posts, Gao et al. sigmoid-mask pruning, Weight-Sparse Transformers (Gao), Drori's faithfulness evals, SimpleStories.
> **Date:** 2026-12-19
> **Status:** Done — verdict **Gain** (measurement/instrument track: this note + the §6 prereg as lane intel; training track: PASS-redirect, DCP out-of-scope-today; decision-family: corroboration rows only). No code, no plans, no issues filed.
> **Related Research:** **684** (Fermion interventional census — the closest instrument; §2 signal-diffs it), **693** (readout screen + trigger vote — the weights-only siblings, both lanes closed), 1237 (census_screen scoring halves — the landed modelless half with the shared kill bar), **362** (HydraHead causal head importance — Plan 358, the single-intervention patching precedent), **244** (Self-Evolver FaithfulnessProbe — the NAME-cousin; different faithfulness axis, §2 diffs it), riir-infer **047** (Goodfire looped mechanisms — the interpretability-record precedent for pre-registrations-in-notes), 695 (SNMF group census — group-level sibling), 180 (kurtosis monosemanticity metric), 633 (the Cammarata/Goodfire "simulation test" WATCH row — the same honesty-bar family)
> **Cross-refs:** `riir-infer/.issues/1241` (neuron census — CLOSED report-only 2026-12-09, HISTORY row carries the arc; its re-open bar is this note's consumer gate), `crates/katgpt-pruners/src/mech_attribution/census_screen.rs` (landed opt-in scoring halves), `katgpt-core/src/cgsp/dual_pool.rs` (`behavior_delta` — Research 244's shipped single-intervention probe), riir-reflex `harness/permutation.rs` + `--label-perm` (the shipped fake-task analog)
> **Classification:** Public

---

## TL;DR

Standard circuit-pruning finds **unfaithful** circuits: output-matching selections that fail OOD generalization in the predicted shortcut direction, succeed on **fake tasks** the model doesn't exhibit, and leave the model above chance when ablated. **Adversarial ablation** fixes this — the complement's nodes are jointly rescaled by an adversary maximizing loss, so "not in the circuit" must mean "jointly does not matter" — at ~100× circuit-size cost; **DCP** (adversarial ablation inside weight-sparse pretraining, via a causal-importance network + minimality loss) recovers faithful circuits at ~1–3% of nodes with better monosemanticity, for a 2–10× training-compute multiplier.

**Distilled for the workspace (modelless where possible):**
The transferable piece is a **validity criterion, not a method**: a selection (circuit / census hit / important-set) certifies MECHANISM, not just OUTPUT, only if **any joint [0,1] rescaling of its complement leaves behavior unchanged** — plus a four-arm evaluation battery (OOD-generalization-of-explanation, fake-task refusal, necessity-under-ablation, seed stability). Per-candidate single interventions cannot certify this (joint structure is invisible to singles); the article reproduces exactly that failure on four published pruning algorithms. Our interventional census family (1241/684) is a per-candidate single-intervention instrument — its T3 transfer finding (proxy effect size does not predict true-write effect) is plausibly THIS failure mode wearing our vocabulary. The gradient-free variant (stochastic complement rescale, masks fixed across batch) is implementable on the existing sweep machinery; the true adversary needs gradients and stays riir-train-substrate. The prereg for the census re-open arm-change lives in §6 — **lane intel, no consumer today** (the census lane is closed report-only; filing an issue would claim a unit whose consumer does not exist, per the ungoat discipline and the riir-infer-047 precedent).

---

## 1. Article Core Findings

1. **Unfaithful-by-default circuits.** Four standard algorithms (Gao-style sigmoid-mask pruning with mean/zero ablation, ×CE/KL losses, ACDC, frozen-RMSNorm) find circuits that: fail OOD generalization in the shortcut-predicted direction (trained on same-gender distractors → wrong gender OOD; IOI trained opposite-gender → inverted-pronoun failure), succeed at ~90% on **fake tasks** (predicting an unlikely token the model never exhibits), and leave above-chance task accuracy when the circuit is fully ablated. Seed variance is large; early-stopped-at-adversarial-size standard circuits still fail — size is not the confound.
2. **Adversarial ablation.** Each node's preactivation scales by `m + (1−m)·adv` with `m ∈ [0,1]` the circuit mask and `adv ∈ [0,1]` optimized (sign-gradient, inner loop, **fixed across batch+token** to avoid superposition-noise overfitting) to maximize loss. Circuits grow ~100× (>10% of nodes) but pass OOD, refuse fake tasks (the adversary can always restore the full model), and ablate necessity to chance. **Attribution patching / integrated gradients** find larger-but-fairly-faithful circuits — "attribution-based circuits may be sufficient for practical purposes" (App D).
3. **DCP** (Decomposed Circuit Pretraining): a causal-importance (CI) network predicts per-node importances from a clean forward; unimportant nodes are adversarially ablated during training; a minimality loss (Lp + a high-frequency specialization penalty) pushes importances small and sparse; weight sparsity anneals dense→1% with per-token activation top-k. Result: adversarial circuits 10–100× smaller (~1–3% of nodes; ~40–400 nodes per short prompt), higher Delphi detection/fuzzing monosemanticity, ~2–10× effective-compute multiplier, <0.5 nats to a held-out strong adversary.
4. **Honest limits (the post's own):** faithful circuits can be huge; adversarial ablation fails on dense models (>half the model); full robustness is impossible → an arbitrary threshold must be picked; and "it's easier to show that a circuit isn't faithful than that it is" — the evaluations are refuters, not certificates.

---

## 2. Distillation + signal-diffs (§3.6 — every cousin read at source or grep this session)

**The mechanism, stripped:** interpretation instruments that SELECT important units are validated by a **joint-complement criterion**, not per-unit necessity. Formally: a selection S is faithful iff ∀ linear combinations of complement rescalings in [0,1]^|Sᶜ|, behavior is unchanged. Single-intervention dose-response (per-candidate pushes, patching, attribution) answers a strictly weaker question and is shown (four algorithms) to certify output-matching shortcuts. This is the measurement half of the represented-vs-computationally-used distinction (arXiv:2611.14483, already cited in 684's PASS-Redirects) — the article supplies the instrument for it.

| Shipped cousin | What it consumes | The article's criterion | Verdict |
|---|---|---|---|
| `mech_attribution::census_screen` (1237, landed opt-in; consumer 1241) | per-candidate push responses; `screen_auroc` scramble null (20 scrambled-label population searches — per-candidate), `control_verdict` matched-random single-column bands | joint complement rescaling + fake-task refusal + necessity + seed stability; the scramble null is per-candidate, not complement-level | **Gap named, not covered** — grep `complement_rescale\|joint_rescale\|joint perturb\|complement mask` over katgpt crates + riir-infer src → ZERO hits this session. The 1241 T3 transfer finding ("activation-proxy effect size does NOT predict a true-write effect", depth-correlated not proxy-predicted) is re-read through this lens: per-candidate effect sizes can be output-matching artifacts; the article predicts exactly that singles under-detect joint structure. This is a hypothesis for the T3 finding, and an arm-change class for the re-open bar — not a fix, and NOT a retroactive invalidation of the closed cell. |
| Research 244 `FaithfulnessProbe` (`behavior_delta`, `katgpt-core/src/cgsp/dual_pool.rs`) | single perturbation of ONE latent/memory element → behavioral delta (does injected memory bind to behavior?) | joint complement of the selection | **Different faithfulness axis** (memory-usage vs explanation-mechanism), but the single-vs-joint lesson transfers: in bounded latent spaces (HLA's 8-dim affect vector) the joint adversary is AFFORDABLE (≤8 dims — exhaustive or cheap search), unlike 4096-dim residual streams. Fusion idea (novelty TBD, §5); consumer-gated on the 244/249 consolidation-gate lineage. |
| Plan 358 `CausalHeadImportance` (per-head activation patching) | per-head necessity via patching | the article would classify it as candidate-pruning whose faithfulness is untested — but head-level selection has its own live consumers and toy-scale caveats don't bind it | **Corroboration, no change** — no consumer asked for complement testing at head level; recorded so a future head-selection instrument can inherit the battery. |
| riir-reflex `--label-perm` + `harness/permutation.rs` ("content-faithful lane must not swing") + `semantic_defects` "faithful control" | decision-lane label-permutation invariance | the **fake-task evaluation** for decision lanes | **Already ships** — the fake-task honesty class is the decision-lane instance of the article's fake-task eval. No circuit analog needed: decision lanes have no internal nodes to ablate. Corroboration only. |
| Research 693 (readout_screen / trigger_vote, lanes closed) | weights-only static reads | interventional explanations, orthogonal to static screens | **Orthogonal** — the article critiques interventional circuits, not weights-only vocab reads; no revision to those closures. |
| `weight_audit` (1209) / `sink_audit` (981) | weight-structure features / KV captures | not interventional selections | Not applicable. |

**Ternary ≠ weight-sparse (substrate warning):** Bonsai ternary g128 Hadamard is QUANTIZATION of dense weights; WST/DCP structural weight sparsity (annealed to 1% nonzero) is a different axis aimed at monosemantic nodes. The DCP monosemanticity result does NOT transfer to our ternary line by construction; nothing here touches the quant lanes.

---

## 3. Path 0 + per-track verdicts

| Component | Analog ships? | Extractable modelless? | Routing |
|---|---|---|---|
| Faithfulness evaluation battery (OOD-of-explanation / fake-task / necessity / seed stability) | No (grep-zero on complement class; fake-task class ships decision-side only) | Yes as PROTOCOL (needs forwards = riir-infer runner; no gradients) | **Extracted** → §6 prereg, lane intel |
| Standard sigmoid-mask pruning | No | Weakly (zeroth-order masks; no consumer) | Deferred, no filing |
| Adversarial ablation (inner-loop gradient ascent on complement) | No | Gradient-free variant only: **stochastic complement rescale** (masks ~ U(0,1), fixed across batch — the article's own noise guard), strictly weaker evidence than the adversary | **Extracted as the modelless arm** of §6; true adversary → riir-train substrate only (riir-infer is inference-only, no autodiff) |
| DCP training loop (CI net + minimality loss + weight sparsity + top-k) | No | No — it IS a training recipe | **Path 0.5: out-of-scope-today** — requires weight-sparse-from-scratch pretraining (a model class we do not train; 2–10× effective-compute multiplier; toy-scale evidence: 2-layer, 1B tokens on SimpleStories). Redirect justification: our training lanes are Bonsai ternary retrain / distill / LoRA — none pretrains sparse transformers, and the interpretability consumer that would want DCP artifacts (the census family) is CLOSED. **Consumer-gated trigger:** the census-family re-open, or a future small-model interpretable-by-construction lane. Training-recipe gap count from PASS-Redirects: 1 — below the ≥3 backlog bar, no `riir-train/.plans/NNN_training_recipe_gap_backlog.md` row. |
| AtP/IG "sufficient for practical purposes" | Yes — the shape is our census_screen split (cheap READ screen + interventional confirmation) | — | **Corroboration** for keeping cheap-screen-first posture; no change |

**Per-track:** (a) modelless/instrument — **Gain** (this note; no code: the scoring half would need the closed lane's runner). (b) self-adaptive runtime — fusion idea recorded (244 × joint-complement in bounded latent spaces), novelty TBD, no filing. (c) training — **PASS-redirect** per Path 0.5 above.

**MOAT gate:** katgpt-rs row — distill/protocol record only; the scoring half that would host a complement test depends on the riir-infer runner, so no katgpt-pruners change ships now (684's split: scoring half lands only when the runner-side poc proves the fusion — that poc is exactly the §6 prereg, and it awaits the verdict-decided re-open call). riir-infer row — the census/interpretability instrument family is its home; this note is the lane-intel feed for its re-open bar. No private-tier content.

---

## 4. Per-family fusion map (required rows)

- **riir-refine:** greps this session — the fix-level faithfulness class is ALREADY policed: `behav_verify` (Plan 462) behaviorally verifies kept edits, `oracle_quiet` (Issue 257) classifies reward-hack fix shapes, `rule_rebuild_audit` (242) audits description fidelity. The article's joint-complement test has a speculative analog (corpus leave-one-out on fix outcomes — would deleting uncited rules change the fix?) — compile-cost-prohibitive per probe, no consumer, novelty TBD. **Verdict: corroboration, not-transferable as mechanism; no filing.**
- **riir-rethink:** grep `ablate|faithful|circuit|mask_perturb` over `riir-rethink/src` → **zero hits**. The ESC gate is exact/stationary with no mechanism-explanation surface to be faithful about (stationary-surface test §1.4a — no mutated state for a faithfulness monitor to read). **Verdict: not-transferable.**
- **riir-instinct:** hits are determinism language only (`swap_gate.rs` "the faithful challenger" = a replay oracle; LRU "models the loop faithfully"). Arena-head reward hacking is already under verdict-gate discipline; the fake-task class maps to reflex's shipped probes. **Verdict: corroboration, not-transferable as mechanism.**
- **riir-reflex:** the fake-task eval **ships**: `--label-perm` (Bench 172, seeded Sattolo label renaming), `permutation.rs`'s content-faithful canary, `semantic_defects`' faithful control. OOD-of-explanation and necessity have no analog (no internals to ablate in a modelless lane). **Verdict: corroboration; no filing.**
- **Game/HLA (riir-ai, via katgpt-sense):** fusion idea — 244's `behavior_delta` + the joint-complement adversary over the 8-dim affect vector, affordable where 4096-dim complement search is not. Consumer-gated on the 244/249 consolidation-gate lineage; **novelty TBD, no filing** (the mechanism is the article's published prior art; only the bounded-space instantiation would be ours).

---

## 5. Prior-art ledger (§4 — run this session)

- Internal-first (title verbatim + `adversarial.ablation|causal.importance|weight.sparse|parameter.decomposition|monosemantic` + `faithful.circuit|circuit.faithfulness|shortcut.explanation|ablate.nodes|mask.optimi[sz]ation` + `complement_rescale|joint_rescale|joint perturb|complement mask` across all workspace `.research/.plans/.issues/.docs` + katgpt crates + riir-infer src): **no prior distillation of this mechanism**; closest name-cousin R244 is a different axis (§2); census_screen carries the shared kill bar and is landed. Zero-hit instrument validated live: the title grep hit nothing while `causal.importance`/`monosemantic`/`complement`-family greps hit their known-present targets (1237, 684, 180) — the instrument ran.
- Web: headline + component searches → the LessWrong twin (same author, published — the method is PUBLIC prior art; nothing here is claimable as ours), SPD arXiv:2506.20790 (verified), APD (title verified, ID unpinned), DCP itself has no arXiv paper (blog/LW only). Fresh follow-up found: [arXiv:2612.00458 "A Routing-Consistency Check for Parameter Decomposition"](https://arxiv.org/abs/2612.00458) — **WATCH** (routing-consistency is a faithfulness-adjacent check for SPD decompositions; re-distill only if a decomposition lane opens). No novelty claim is made anywhere in this note — the article's mechanism is published; the workspace mapping is the artifact.

---

## 6. Pre-registered arm-change sketch — the census re-open material (lane intel; verdict-gated)

**Gate:** `riir-infer` Issue 1241 closed report-only (2026-12-09; T3 decoy battery SPARSE 5/10, T4 authoring-prior GOAT REPORT_ONLY; HISTORY row is the receipt). Its re-open bar: "a NEW prereg naming an arm change + a fresh frozen read — never a retune." Per the workspace gating law (the only owner gate is a credential/secret touch to deploy), the re-open is decided by a **recorded verdict round** over that bar — this section IS the arm-change prereg draft a re-opening lane would adopt and re-confirm constants in. It activates only when a verdict decides the re-open is warranted. No code, no issue, no plan. Per the ungoat discipline and the riir-infer-047 precedent (coda-lens prereg-in-note), the note is the durable artifact.

**Controls first (run before any reading is evidence):** Bonsai ternary is DENSE (ternary g128 is quantized dense weights); the article's own limit says adversarial ablation breaks down on dense models (a "faithful" selection can cover more than half the model), so on our checkpoints the guards decide whether the criterion separates at all:

- **No-op check (plumbing):** complement empty (S = whole model) → ΔKL ≡ 0 by construction. Verifies the code path only; it can never fail informatively, so it is not a reading.
- **Liveness arm (harness applies):** S = ~1% random columns → complement ≈ 99% of the model → the joint rescale MUST move output: pre-registered draft bar median ΔKL ≥ 0.5 nats. ≈0 here means the rescale is silently not applying → **BROKEN (harness)**, nothing downstream reads.
- **Near-ceiling arm (density probe):** S = whole model minus a small random 1% of columns → complement = 1% random → pre-registered draft bar median |ΔKL| ≤ 1e-3. Firing instead means even small random complements jointly matter on these weights → recorded, and τ (below) must be recalibrated before any pass reading.

**Arms:**

- **Arm 1 (incumbent):** the shipped per-candidate census — dose-grid pushes, KL observable, matched-random single-column control bands, census_screen scoring.
- **Arm 2 (modelless, new):** **stochastic complement rescale** — draw M ≥ 8 complement masks, per-column `adv ~ U(0,1)`, **fixed across batch and token positions** (the article's superposition-noise guard), rescale the complement jointly, measure ΔKL at answer positions. Run identically over S and the size-matched S′ at every size in the sweep.
- **Arm 3 (gradient substrate, optional):** sign-gradient ascent on the complement mask (1–5 inner steps) — implementable only where autodiff exists (riir-train engine side), not the riir-infer forward path. Omit if the re-open is inference-side.

**Size sweep (the density discriminator):** census top-k at k, 2k, 4k, … each against a size-matched random S′ (same column count, same per-layer distribution). A single size cannot distinguish "the census ordering is unfaithful" from "no selection of this size can pass on dense weights" — the sweep can:

- S separates from S′ at some size **below half the model** → the census ordering carries mechanism at that size; the separating size is the reading.
- S never separates from S′ before half the model → **UNDECIDED (density breakdown)** — the article's dense-model limit, measured on OUR weights; never recorded as evidence against the census.
- S′ never reaches τ but S separates only at a much larger k → the article's circuit-size-inflation result (~100× on a plain WST) reproduced on our census — the ordering carries mechanism but is far from minimal.

**Pre-registered readings (typed, never pooled; bars pinned BEFORE the run, re-confirmed in the re-opening lane's own prereg):**

- **R1 fidelity-gap (direction per the article's criterion):** a FAITHFUL S has a complement that does NOT matter (small joint ΔKL); an UNFAITHFUL S has a complement that still matters (ΔKL inside the random distribution — S does not separate from random). So:
  - **R1 fires (unfaithful signal):** S's median joint ΔKL ≥ S′'s p5 on ≥ 2 of 3 task families — S is indistinguishable from a random selection of its size.
  - **R1 passes (faithful-candidate, refuter-passed only):** median |ΔKL(S)| ≤ **τ** (pre-registered draft **τ = 0.05 nats**; the article's whole-model robustness datum was <0.5 nats under a STRONG adversary — the stochastic arm is weaker, so the pass bar is tighter) AND S's median < S′'s p5.
- **R2 necessity (vs S′, size-matched; direction stated):** FAITHFUL means residue(S) ≈ chance (ablating the mechanism kills the task) AND residue(S) < residue(S′) (a random same-size ablation leaves the real mechanism intact — above chance). UNFAITHFUL means residue(S) above chance, comparable to residue(S′).
- **R3 fake-task refusal (complement level; direction stated):** FAITHFUL means the fake-task selection does NOT separate from its own S′ — no mechanism exists for a fake label, so any selection must look random (or refuse the selection bar outright). An instrument that separates on fake tasks is fabricating structure (the article's fake-task eval).

**Verdict table (every outcome typed):**

| Outcome | Verdict |
|---|---|
| Liveness arm ≈ 0 (complement ≈ 99% moves nothing) | **BROKEN (harness)** — the rescale is not applying; nothing downstream reads |
| Near-ceiling fires (1% random complement moves > 1e-3) | Recorded; τ recalibrated before any pass reading |
| S separates from S′ below half the model (any sweep size) | Mechanism carries at that size (faithful-candidate, refuter-passed only); the size is the reading; if only at a much larger k → the article's size-inflation reproduced |
| R1 fires on ≥2/3 families (S inside S′'s distribution) | The per-candidate ordering certified output-matching, not mechanism — the article's unfaithful-circuit class reproduced on OUR instrument |
| S never separates from S′ before half the model | **UNDECIDED — density breakdown**; never recorded as evidence against the census |

**Reading precedence (R1 is read at the census's own selection bar):** if R1 fires there AND the sweep separates at a larger k → the verdict is **size inflation**, not unfaithful; if R1 fires there AND the sweep never separates before half the model → **UNDECIDED wins**; a bare **unfaithful** verdict is legal ONLY if the near-ceiling arm passed and S′ stays under τ at the largest size swept (proving the test can separate on these weights).

**Standing clause:** these evaluations refute, never certify (the article's own law) — even a pass is "no unfaithfulness found under the stochastic arm", never a mechanism certificate.

**Runner cost estimate before any rig booking; `bench_preflight` box-state provenance on every arm.**

**Consumer-gated trigger (restated):** a recorded verdict round decides the 1241-class re-open (or a NEW instrument lane wants a validity layer). Until then: shelf — a consumer decision, not an owner gate.

---

## 7. Weakest points (named, per §5.1 discipline)

1. **Toy-scale evidence + dense-model breakdown risk:** the article demonstrates unfaithful circuits on 2-layer WEIGHT-SPARSE transformers (SimpleStories, 1B tokens) and shows adversarial ablation breaking down on dense models — Bonsai ternary IS dense, so the §6 guard arms + size sweep are load-bearing: the honest outcomes include UNDECIDED (density breakdown) and BROKEN (harness), and the sweep exists precisely because a single size cannot tell "unfaithful ordering" from "no selection of this size passes on dense weights". Transfer of the failure mode to our checkpoints is a hypothesis the sweep is designed to test and may falsify.
2. **The adversary is out of reach in our substrate:** riir-infer has no autodiff; only Arm 2 (stochastic) is implementable inference-side, and random masks are strictly weaker than the optimized adversary (the article itself bounds its adversary to avoid noise-chasing). A negative on Arm 2 does NOT certify faithfulness — the evaluations are refuters, not certificates, in the article's own words.
3. **Closed lane:** the prereg activates only when a recorded verdict decides the re-open — which may never come; the note risks being shelf-ware. Mitigation: this is the 047 precedent's accepted posture, the gating law makes the re-open a verdict decision (not an owner gate), and the fusion rows above are the standing record if the census family revives.
4. **WST/DCP substrate absent in our model family:** no weight-sparse training lane exists; the DCP result is context, not a roadmap item (Path 0.5 redirect).

---

## Provenance

- Read live over the wire 2026-12-19 (asher.earth + LessWrong twin via search hit); no clone (blog, no repo; SPD code not needed for a distill note).
- Internal-first sweep terms + zero-hit instrument validation + cousin greps recorded in §5; live-state checks this session: `census_screen.rs` landed with the shared-kill-bar clause (1241 closed REPORT-ONLY, not the NEGATIVE its demote clause names — the module stays landed, per the lane's own closure verdict; this note does NOT adjudicate that state, it records it); 1241 HISTORY row confirmed; `.research/.highwater` 716 → this note allocated as **717**, bumped in the same commit (the 1205 law); `dual_allocation_gate.py` + `numbering_gate.py` run at allocation and before push.
- Session: zed@m3, 2026-12-19. §6 re-registered after verdict round 1 (session 98ac6fcf-13a0-4569-82aa-415c14a35c5e, REVISE → edits applied): size-matched S′ control for R1/R2/R3, guard arms with a typed verdict table (BROKEN / UNDECIDED / fires / passes), both-direction falsifiers, and the gating-law wording fix (re-open = recorded-verdict decision, never an owner gate). §6 re-registered AGAIN after verdict round 2 (same session, REVISE → edits applied): R1 direction corrected (fires = S does NOT separate from S′ — the article's charge is indistinguishability, never worse-than-random; passes = |ΔKL| ≤ τ draft 0.05 nats AND below S′ p5), top-k size sweep added as the density discriminator, trivial ceiling replaced by liveness arm (complement ≈ 99% must move, ≥0.5 nats draft) + near-ceiling arm (1% random complement, ≤1e-3 draft) + empty-complement kept as plumbing-only no-op check, floor-arm circularity removed (the sweep owns separation), R2/R3 faithful/unfaithful directions stated.
