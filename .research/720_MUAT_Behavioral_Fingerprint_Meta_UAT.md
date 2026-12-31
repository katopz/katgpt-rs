# Research 720 — MUAT: The Behavioral Fingerprint, Meta-UAT feasibility laws, and the weight-space-learning theory companion

**Status:** DISTILLED — pending owner decision (the owner asked for the whole repo distilled and parked on the riir-refine mining-queue revisit list — no plans filed this lane)
**Source:** Maximus Powers, "The Behavioral Fingerprint — A Meta Universal Approximation Theorem" (behavioral-fingerprint-v2, 33 pp, December 2026) + the MUAT umbrella repo — github.com/maximus-powers/muat @ `1899482be823bfee38d55058ed86bb2e4db22cd6` (shallow clone read this session; **NO LICENSE at repo root** — the three vendored reproduction copies carry their own licenses, the muat packages themselves carry none: read-only study, no code reuse, no vendoring)
**Date:** 2026-12-20
**Related Research:** **708** (Theta weight-space foundation model — the empirical/pricing companion; this note is its THEORY companion) · 706 (DEC-signature modelless extraction over Theta tokenization; the delegated fusion REFUSED cell) · **646/713** (Platonic Representation Hypothesis — this paper's §5 is the CONVERSE direction: behavior → geometry, plus the weight-selection axis PRH lacks) · **540** (vec2vec unpaired embedding translation) · 178/180 (Rosetta neurons cross-model alignment) · 049 (WSM implants — the modelless weight-write family)
**Related Plans:** none filed (revisit list only; fusion ideas → queue row)
**Classification:** Public

---

## TL;DR

The MUAT umbrella is a weight-space-learning research program ("weights as a modality": probe a trained model with a fixed panel → a **behavioral fingerprint**; learn interpreters that decode fingerprints back to weights for reconstruction/editing across architectures) with a 33-page mathematics paper formalizing **when a fingerprint can stand in for the model that made it** — before any training begins. Its consumable content for us is a set of **pre-training feasibility laws**, all closed-form, none requiring gradient descent to apply: the three-error decomposition (`E_obs ≤ E_rep ≤ E_sel` with exact equivalences), the substitution law (a fingerprint replaces the subject at exactly its within-family copy cost), the certified index-margin law (nearest-neighbor over a compressed fingerprint index with margin `> 2(δ+ρ)` is a TRUE behavioral NN on the full domain), the Schwarz-genus probe↔row exchange law, and the Borsuk-Ulam impossibility family (continuous weight selection for `r < n` rows is impossible — no amount of training data or hypernetwork capacity fixes it). **Verdict: Gain** — laws + lane intel, recorded on the revisit list; the strongest fusion (behavioral-fingerprint-indexed lane library for the decision-serving family, complementing our blake3 receipt fingerprints) and the strongest training-side gate (feasibility pre-checks for SHINE/T2L-class adapter generators) are parked, not implemented.

**Distilled for katgpt-rs (modelless, measurement-time):** every law below is a measurement-time closed form over probe responses — panel design (Prop 1 pair test), certified NN margins (§4.2), feasibility thresholds (Thm 5/6), and selection-impossibility (Borsuk-Ulam). The empirical packages are model-based (torch contrastive encoders) and are recorded as reference pointers only.

---

## 1. The repo (the "distill all" scope)

```
05_papers/            11 manuscripts — Paper 1 (behavioral-fingerprint-v2, 33 pp; v1 75 pp with
                      all 37 formal statements) + 3 companion drafts + 6 earlier baselines
01_foundations/B_theory/   shared Lean 4.16 package: ClassicalGeometry (probe nerve, metric
                      envelopes, SynthesisLaws, OptimalRecovery, ContinuousSelection, Mixture),
                      QuadraticWidth (Lean 4.28, pinned HamSandwich Borsuk-Ulam), MuatSynthesis,
                      +4 domain libraries; a formal WeightCertificate API ("certify a receiver
                      before training": continuous weight choice + uniform residual + modulus)
02_behavioral_fingerprinting/   PyPI package 0.2.0 (torch/scipy/safetensors): fingerprint
                      extraction, aggregation, cross-architecture membership (ROC-AUC 0.93 on
                      CIFAR-100 concept fingerprints under output-head permutation)
03_weight_decoding/   weight-decoding package + D_reproduced: text_to_lora (SakanaAI vendor
                      @ 8ba77493, Apache-2.0) and sane reproductions
04_weight_editing/    weight-editing package + alphaedit reproduction
lean_extensions/      MuatExtensions Lean library + REJECTED_CLAIMS_AND_COUNTEREXAMPLES.md
                      (a pre-registered-falsifier ledger: every broader claim rejected WITH a
                      concrete counterexample)
tooling/, runs/, experiments/, model_zoo/   harnesses, receipts, pilot metrics
```

No root LICENSE (provenance caveat above). Provenance chain: Text-to-LoRA vendored from SakanaAI @ `8ba77493` (Apache-2.0); alphaedit and fishfarm carry their own LICENSE files. The repo is pre-arXiv self-published research (its AGENTS.md: arXiv/PyPI/HF releases require explicit human approval).

## 2. Paper core (compressed; numbers theirs)

| Result | Content |
|---|---|
| **Three errors (§2, Eq 1)** | For a task distribution, `E_obs ≤ E_rep ≤ E_sel`: observation (can one answer fit all subjects at the same reading), representation (can the output model realize it), selection (can ONE CONTINUOUS rule choose weights across readings). Continuity is the expensive layer — the half-turn example: two probes recover the function exactly (`E_obs = 0`) yet one output square pays `E_sel = 1` while two squares pay 0. |
| **Prop 1 (pair test)** | A predictor meets tolerances `a_j` with pseudometric ρ iff `Δ_jk ≤ a_j + a_k + ρ(O_j, O_k)` for every pair — an explicit panel-design test (McShane-Whitney envelope construction). With edit checks E and preservation checks C on the same outputs: test preservation pairs at their ceilings FIRST, then edit pairs give the least common edit error — a regression-gate ordering law. |
| **Meta-UAT (Thm 3)** | `E_sel = E_obs` on every compact problem **iff** every finite list's mixtures are continuously realizable (`µ(b) = 0`). Continuously following blends of k behaviors costs exactly `µ(b)`; sup over problems is attained by the identity test. |
| **Prop 2 + Claim 8.2 (substitution)** | A fingerprint replaces the subject with minimax increase `C_i(S) =` its within-family copy cost — attained by the identity copy. A richer fingerprint saves ONLY if it distinguishes same-old-reading subjects with different targets; appending any function of existing probes saves NOTHING. |
| **§4.2 (index margins)** | Reference-fingerprint index `I(s) = (‖s−z‖_∞)` over references Z: `‖I(s_θ)−I(s_φ)‖_∞ ≤ D_F ≤ ‖I−I‖ + 2(δ+ρ)` — a nearest neighbor with margin above `2(δ+ρ)` is a TRUE behavioral NN on the full domain; smooth variant `I_λ` (log-sum-exp) nonexpanding with excess ≤ `λ⁻¹log(2|P|)`. One reference model witnesses the worst loss over all nonexpanding scores (Eq 8). |
| **Thm 1 (spectral sizing)** | On a ball, linear maps attain the minimum: `max(‖B|_ker A‖, ‖(I−Π_V)B‖, σ_{r+1}(B))` — unobserved / outside output span / beyond code dimension. |
| **Thm 2 (fingerprint length at noise)** | `D_m(X;R) = µ(b) + Θ(q^{−m/d})` — noisy storage scales as `q^{−m/d}`; only the noise-quantizer size q matters. |
| **Thm 5 + Cor 5 (LoRA factors)** | Generating rank-one targets `αPx` with `r < n` LoRA rows: `E_sel = 1` (Borsuk-Ulam — the odd map vanishes somewhere) regardless of training; `r ≥ n`: 0. Parametrization law: emitting the Gram matrix `D^T D` directly is continuous where recovering factors `D` is not. |
| **Thm 6 (Schwarz genus)** | What extra probes buy: rows needed `r_min(m) = max{1, n−(m−1)⁺}` — the FIRST extra scalar reading saves no row; each subsequent reading up to n replaces one row. Genus k = the fewest sign charts = the fewest rows. |
| **Thm 4 + Cor 4 (sign mixing)** | Mixing m squared projections continuously costs `µ(b) = ¼ min max ‖v_i−v_j‖²` over sign choices — polynomial-time computable via maximum spanning tree orientation + signed-graph balance (negative cycle ⇒ unavoidable chord cost `cos²(π/2m)` for m equally spaced planar lines). |
| **Thm 8 (two orders of testing)** | `E_rep = sup_S inf_ω q(S,ω)`, `E_sel = inf_ω sup_S q(S,ω)` — the order of fixing the weight-sensitivity bound ω vs choosing the finite test S is decision-theoretic (non-commuting limits). Without compactness of weights, "weights can escape every finite test." |
| **Thm 7 (what a test reveals)** | Mean error decays `L^{−r}` at fixed sensitivity; in 3-d, a one-row rule can be exact on 99% of lines and incur error one on another — a hundred independent uniform tests MISS the entire failure region with probability ≈ 37%. Random finite benchmarks cannot see topological failures. |
| **§5 (PRH converse)** | Behavior → geometry: equal behaviors force equal Gram kernels (Lemma 2); Gram convergence ⟺ vanishing-error transfer of ALL bounded linear readouts (Lemma 3, `D² ≤ ‖G_h−G_g‖_∞ ≤ 4M·D`); ridge one-example transfer bound (Lemma 4, `λC/(λ+M²)² ≤ b ≤ (λ⁻¹+M²λ⁻²)C`). Interventions (adding +1 before squaring) separate models identical in behavior AND Gram — internal probes are a different information class. |
| **§7 (editing)** | Retained-base editing (ROME/T2L class): "To rebuild, measure what stays. To correct the original, measure what changes" — with a retained base, which probe matters REVERSES (the edit target needs u where reconstruction needed v). Continuity cost for direct updates: `c−e ≤ M·t²/2` (Taylor blend cancellation). Editing HALVES storage vs reconstruction in the worked example. |

**Lean verification scope (§10):** mixture criteria with slack, fixed-slope recovery optimum, affine selection, Thm 5 via pinned Borsuk-Ulam (HamSandwich), spherical-section loss bound, extra-reading thresholds, division-free construction, noisy singular-mode threshold, substitution equality. Claim 10.1 (Vietoris-Rips neighbor libraries) is paper-only.

## 3. Modelless extraction ledger (Path 0 — all closed-form, no GD needed to consume)

| # | Law | Consumes | Would live |
|---|---|---|---|
| 1 | Three-error decomposition `E_obs/E_rep/E_sel` | a plan's problem statement | plan-review doctrine (feasibility pre-flight for any fingerprint→weights/adapter-generator plan) |
| 2 | Substitution + no-free-information (Claim 8.2) | fingerprint definition + target family | riir-auth SessionFingerprint design notes; any fingerprint-indexed serving |
| 3 | Index margin `2(δ+ρ)` + smooth index `I_λ` | probe responses + references Z | certified-NN primitive candidate (katgpt-core; **no consumer yet — annotation only per the ungoat law**) |
| 4 | Pair test + edit/preservation ordering | tolerance spec + candidate panel | harness design (reflex suite levers); edit-lane regression gates |
| 5 | Thm 5/6 exchange laws | target rank r, ambient n, probe count m | riir-train feasibility gate rows for SHINE/T2L-class plans |
| 6 | Thm 4 sign choice (MST + signed-graph balance) | signed similarity graph | open-primitive candidate (no consumer — annotation) |
| 7 | Thm 8 two orders + escape-without-compactness | test protocol | pre-registration doctrine corroboration (calibration-gate) |
| 8 | Thm 7 benchmark blindness | benchmark design | "random finite benchmarks miss topological failures" — a GOAT-cell design caveat |
| 9 | §5 Gram↔readout transfer bounds | Gram kernels of two encoders | encoder-lane comparison intel (rethink/reflex lanes; riir-infer alignment census caveat) |
| 10 | C4 ledger laws (see §5 below) | various | instrument caveats + selection doctrine |

## 4. Fusion map (per-family rows — greps actually run this session)

- **refine** — `grep -rl "hypernetwork|activation signature|weight.space" riir-refine/src` → **ZERO hits**: no corpus owner; source is Python(torch)+Lean research code with no Rust-shaped fix-space → **not-transferable as a corpus batch** (distill verdict: NO corpus). Theorem 8 corroborates the pre-registration doctrine (calibration-gate); no rule shape.
- **rethink** — `grep -rli fingerprint riir-rethink/src` → hits are receipt/digest fingerprints (the receipt verifier, the serving binary): **byte identity, not behavior**. A behavioral fingerprint of a served encoder lane (fixed probe panel → response vector) would complement ESC/decstat as a serving-identity attestation ("is this deployed lane still behaviorally the one we certified?") — fusion candidate, parked on the revisit list. The §5 Gram-transfer bounds are comparison-lane intel for the encoder serving rung.
- **instinct** — `grep -rli fingerprint riir-instinct/src` → `receipt.rs`/`serve_edge.rs`: blake3 receipt fingerprints again. The arsenal A5 manifest law seats lanes by name+posture; a fingerprint-INDEXED seating (separate lanes by behavior, search the library without decoding weights — §4.2's exact use case) is the strongest decision-family fusion, with the paper's `2(δ+ρ)` certified margin as the safety law. Parked.
- **reflex** — hits in harness/sensena files are receipt-level. The Prop 1 pair test + Thm 7 benchmark-blindness law are harness-design intel: which suite items separate which lanes, and why random finite benchmarks miss topological failures. Parked.
- **riir-train** (Path 0.5 pointer, not a filed Plan) — `grep -rli "text.to.lora|adapter.generator"` → SHINE meta-LoRA examples ship in riir-train-engine. muat's own Text-to-LoRA reproduction documents **NEGATIVE transfer results** ("all five conditioning media failed the transfer gate on unseen task families", "the decision arm failed the family specificity test", OpenBookQA stayed closed) — exactly the unseen-family continuity failure class Thm 5/6 price. Any future SHINE/T2L-class plan should carry the three-error feasibility pre-flight + the r_min(m) probe-row exchange as gate rows. Reference-implementation pointers: `03_weight_decoding/D_reproduced_medium_experiments/text_to_lora` (Apache-2.0 vendor, negative-result changelog preserved), `02`/`04` packages.
- **riir-auth** (conceptual cousin, signal-diff §3.6) — SessionFingerprint is a 5-signal modelless `[f32; 8]` per SESSION projected into `hla_moments` for cosine KNN (read this session). muat fingerprints MODELS with m-dim probe panels for WEIGHT reconstruction. Same name, different object AND different signal class; the substitution/index-margin laws are the consumable delta, not a duplicate.
- **riir-infer** (reviewer-note grep, folded at AGREE) — `grep -rli "golden.prompt|parity.panel|canary|probe.panel|serving.identity"` → hits are OFFLINE census bins (alignment-census, readout-screen, state-weights-census) whose "canary" mentions are self-test vehicles, never a serving-path probe panel; zero "golden prompt" surface. Verdict: behavioral serving-identity attestation is UNOWNED across the whole family — the nearest neighbors are offline weight-structure censuses and receipt digests, both of which this note's fusion would complement.

## 5. The rejected-claims ledger (lean_extensions) — consumable counterexamples

`REJECTED_CLAIMS_AND_COUNTEREXAMPLES.md` is a pre-registered-falsifier discipline: every broader claim rejected WITH a concrete Lean-checked counterexample. Fleet-relevant rows:

1. **C4 tie-orbit all-or-none** — on a tied orbit where score is constant, a deterministic score-stabilizer-equivariant selector must take ALL or NONE; `argsort(-score)[:k]` is NOT permutation-equivariant across tied orbits. Corroborates our Issue-940 first-index tie-rule doctrine (determinism ≠ equivariance; score-only partial selection of a tied orbit is ill-defined without a secondary key).
2. **C4 ReLU gauge breaks Gram invariance** — positive rescaling `h→2h, w→w/2` preserves I/O while changing Gram `1→4`; cloning changes it too. **Caveat for our Gram-based geometry instruments** (riir-train linear_cka, riir-infer alignment census d_Proc reads): Gram similarity of ReLU networks is gauge-SENSITIVE — comparisons across networks are meaningful only at matched gauge or on gauge-invariant statistics.
3. **C2 identical-transcript prior collision** — if controls emit transcripts identical to non-controls, ANY non-oracle rule assigns both groups the same abstention probability: high control abstention requires controls in a distinguishable transcript region. Direct corroboration for abstention-surface design (reflex/rethink): abstention is a function of OBSERVABLE separation, not of intended class membership.
4. **C1 one interior sample identifies the planted sign** (paired with the degree-2 polynomial null) — intervention-vs-observation information classes again: axes-only data hides sign, one interior point reveals it.
5. **Float rounding non-composition** — `⌊⌊1/2+1/2⌋+1/2⌋ = 1 ≠ 0 = ⌊⌊1/2+0⌋+1/2⌋` — floors don't commute with summation order; corroborates Issue-940 fold-order discipline.

## 6. Verdict

**Tiers:** Gain. Q1: the laws are new to the workspace (internal grep: no muat note; 708/646/540 cover Theta empirics, PRH alignment theory, and embedding translation — none carries the three-error decomposition, substitution law, index margins, genus exchange, or the feasibility gates); published prior art for the MATH is the paper itself (self-published, pre-arXiv). Q2: "decide feasibility before training" is a new decision class for our plans but not a runtime capability. Q3: no product selling point (methodology, not product). Q4: connects decision-serving family + riir-train + riir-auth (≥2 pillars). Q3 fails ⇒ not Super-GOAT/GOAT; ships-with-actionable-laws ⇒ **Gain**. Per the ungoat law: no runnable proof path exists for the parked fusions ⇒ queue row + this note only; fusion ideas carry issue-filing recommendations, never GOAT-grade claims.

**MOAT gate:** katgpt-rs hosts the note (precedent 708 — fleet-wide weight-space theory; no game/chain/shard/train IP leaks). The empirical packages are model-based; the modelless content is the laws, which live here as doctrine until a consumer arms.

**Companion drafts (catalogued, not deep-read — revisit scope):** subspace-code-pooling (basis-panel Gram certification, finite-bit Grassmannian messages), topological-selection-barriers (Babson-Kozlov permutation width, erasure-resilient switching, **two-probe undecidability**), noisy-storage-and-probing (doubling-space noisy fingerprint length, o-minimal Jacobian response rank, deferred model selection), plus 6 earlier baselines (paper1_muat is the 32-page predecessor). The v1 draft preserves all 37 formal statements + Appendices A-D.

## 7. Revisit triggers (what re-opens this)

1. Any SHINE/T2L/meta-LoRA-class plan in riir-train → read §4's feasibility rows into the plan's pre-flight first.
2. Any decision-family lane-library/arsenal-seating work that wants behavior-keyed seating → the §4.2 index-margin law is the design constraint; re-read §4.2 + Claim 10.1 (neighbor libraries) then.
3. Any Gram/CKA instrument comparison across differently-initialized ReLU networks → the C4 gauge caveat first.
4. An arXiv publication of this paper (the repo's AGENTS.md gates it on owner approval) → re-grade tiers; a peer-reviewed form would strengthen the Lean-checked law citations.

**Verdict gate:** delegated-owner reviewer session `215a294f-eed7-4737-93ea-5c2bcff37974`, **r1 AGREE** (2026-12-20) with three non-blocking notes: (1) riir-infer serving-identity-name grep — executed and folded into the fusion map above; (2) `.raw/muat` removal rides the recording commit; (3) the math is a pdftotext read, no Lean build run — covered by trigger 4.

---

## PASS-Redirects (synthesis)

> HBT Validator (rohanvinaik, HBT_Validator 2026-08-31 — surfaced by the §4 web sweep, not read in depth) — adjacent prior art for the fingerprint-indexed-serving fusion: "identify model family/lineage without weight access; verify model identity through behavior" — the same behavioral-identity class our receipt fingerprints do NOT cover; re-read at revisit trigger 2.
> Harb et al. [arXiv:2002.11833 "Policy Evaluation Networks"] — the paper's own cited ancestor of probe-response fingerprints; policy-value prediction from behavior — covered by this note's §2 table, no separate note owed.
