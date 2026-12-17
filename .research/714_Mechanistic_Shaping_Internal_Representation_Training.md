# Research 714: Mechanistic Shaping — Training Through Internal Representations + BLOCK-EM

> **Source:** Fel, Kowal, Feiszli, Grant, Lee, Earls, Dinc, Shyam, Bhalla, Bergen, Boppana, Fang, Byun, Gallent, Wang, Haklay, Hazra, Kondapaneni, Watts, Panwar, Dooms, Merullo, Geiger, Lubana, McGrath, Lewis — "Shaping & Monitoring Models through their Internal Representations" [arXiv:2611.07071](https://arxiv.org/abs/2611.07071) (Goodfire, 2026-11-04) + related "BLOCK-EM: Preventing Emergent Misalignment via Latent Blocking" [arXiv:2602.00767](https://arxiv.org/abs/2602.00767) (ICML 2026)
> **Date:** 2026-12-16
> **Status:** Active — Gain-tier (track-split): training track → [riir-train Plan 763](../../riir-train/.plans/763_mechanistic_shaping_reliance_expression_extraction.md); modelless track → katgpt-rs Issues 1276 + 1277
> **Related Research:** 287 (probe/steering claim evidence ladder — the claim-grading cousin), 301 (misalignment indicator probe bank — the detection-side cousin), 267 (FPCG detect-vs-predict), 144 (functional emotions / emotion vectors — the steering cousin), 684 (Fermion neuron census — the interventional-selection cousin)
> **Related Plans:** 320 (probe bank, Done default-ON), 292 (FPCG / FutureBehaviorProbe), 162 (emotion vector inference control), katgpt-rs Issues 1276 + 1277 (this note's modelless filings), riir-train Plan 763 (the training extraction)
> **Classification:** Public — generic training/measurement discipline; no game IP, no chain IP, no shard IP.

---

## TL;DR

Mechanistic shaping makes the training objective *specify how* a model solves a task, not just whether it succeeds: **reliance shaping** penalizes the readout's dependence on a concept direction (`L = R + λ·E[ν(z,v)²]`, ν = concept attribution; best variant Gradient×Input) and **expression shaping** penalizes producing it (RLFR-style per-rollout concept score subtracted from the GRPO reward). It beats every behavioral-objective alternative exactly where those fail — subliminal sycophancy during DPO (<1% of data visibly sycophantic; data filtering, reward shaping, inoculation prompting all fail), reward hacking during GRPO (vanilla cheats within 10 updates and 99%-transfers to an unseen task; shaped models solve honestly 96–98% and transfer ≤0.4% cheat), and perfectly-confounded vision shortcuts (93–97.7% WGA vs 51.6% ERM; the CheXpert rank-8 subspace built from SAE+LLM-agent features *exceeds* the balanced-data soft ceiling). The paper's second half is the discipline we lack entirely: training against a monitor changes the representation, and the paper gives the closed theory of where the concept *goes* (immediate rebuild along `Pw`, entanglement, refit-race into a degree-2 product code) plus a five-level monitorability hierarchy (L1 reuse probe / L2 refit linear / L3 refit nonlinear / L4 different layer / L5 separate model) with the empirical law that **a moving direction need not imply a failing monitor** and that **gradients through the probe score — not training pressure per se — are the degradation trigger** (attached scoring drops L1 0.98→0.57; detached/frozen-reference scoring holds 0.84–0.90; refit recovers 0.97–0.98 everywhere).

**Distilled for katgpt-rs (modelless, measurement half):**
Everything except the two penalty *acts* is forward-pass + linear algebra: the **pattern⇄filter direction discrimination** (`d_pat ∝ Δ` writes the concept; `d_fil ∝ Σ⁻¹v` detects it; `d_pat ∝ Σ·d_fil` converts in O(d²); DoM maximizes predictivity×variance; SAE decoder atom = pattern, encoder row = filter), the **forward-only reliance estimators** (Noise/Shuffle/Deletion need zero backward passes), the **L1–L5 monitorability audit**, the **product-code blind-spot caveat** (linear probes are *structurally* blind to the degree-2 rebuild — zero covariance with `x_•` by construction — so every linear instrument needs its degree-2 companion arm, read as trajectory-growth not presence: the code exists at initialization), and the **entanglement preflight** `e = |cos(v, b_t)|` with `‖Pw‖² = 1−e²` pricing every removal/blocking action's collateral before it runs. Track a filings: Issues 1276 (fit contract) + 1277 (monitorability audit).

**Distilled for riir-train (training half):**
The penalties themselves — with an attribution ladder that avoids double backprop for the first cells (rung 1 = Deletion/Shuffle/Noise are single-backward; RLFR posture (iii) is reward-side only, no second-order math; linear heads make Gradient×Input exactly first-order). Plan 763 carries R1–R8; the flagship consumer is the **G-Zero self-play reward-hack exposure** (R2, RLFR-GRPO); the nearest protocol-level consumer is the **Bench-089 banking77 shadow read** (R3, premise-gated — see note §2.4: that result is contamination-consistent but explicitly style-confounded, and the degrading component, the mammoth-1 think leg, is an external model we do not train).

---

## 1. Paper Core Findings

### 1.1 The framework (constrained learning on internal representations)

`min R(θ) s.t. ω_•(θ) ≤ ε`, Lagrangian `L = R(θ) + λ·ω_•(θ)`. Two specification kinds, and they **vary separately** (harmfulness may be relied on — refusal requires it — without being expressed):

- **Reliance** (what the model *bases its output on*): measured by attribution of the readout `s` w.r.t. the concept direction `v` at a chosen layer. Seven estimators, two families: gradient-based (Gradient ⟨∇s,v⟩; Gradient×Input ⟨∇s,v⟩⟨z,v⟩; IG; SmoothGrad — need autograd, double backprop for the ∇² term) and perturbation-based (Noise `s(z+ξv)−s(z)`; Shuffle `s(z_swap)−s(z)`; Deletion `s(z)−s(z∖•)` — **forward passes only**). For affine readouts all seven vanish iff `⟨w,v⟩ = 0` (Prop 5) — they select the same optimum; λ absorbs the scale constant.
- **Expression** (what the model *produces or represents*): `ω_• = E[Σ γ^{t−1} ρ(z_•,t)]` over rollout token scores. The gradient decomposes into the policy-gradient term (RLFR) + an attached-activation term (present only when gradients flow through the score). Reader choices: current policy detached / current policy attached / **frozen reference model's own direction applied to policy rollouts** (RLFR posture (iii) — the best performer on both honest-solve AND cross-task transfer AND monitorability).

### 1.2 Direction estimation — pattern vs filter (the deepest modelless gift)

Following Haufe et al.'s forward/backward distinction: the **difference of means is the pattern** (`d_pat ∝ Δ = μ⁺−μ⁻`, the direction the concept is *written along*, noise-independent), the least-squares/logistic probe is the **filter** (`d_fil ∝ Σ⁻¹Δ`, the direction from which it is *most detectable*, rotated away from the pattern by the within-group covariance). `d_pat ∝ Σ·d_fil`. Predictivity×variance decomposition: `R²(v)·V(v) = ⟨v,Δ⟩²/4`, maximized exactly by the DoM (Prop 6). Continuum regression `J_γ(v) = R²(v)·V(v)^γ` interpolates OLS(γ=0) → DoM(γ=1) → PCA(γ→∞); empirically a broad γ-plateau around 1–2 works, and **accuracy degrades as the shaping direction moves off the DoM** (frozen-DINOv2: DoM ~90% WGA vs logistic-probe direction ~80%). For SAEs: **decoder atom = pattern (use for specification/shaping), encoder row = filter (use for detection)**. A good detection direction need not be a good shaping direction.

### 1.3 Empirical results

| Setting | Method | Result |
|---|---|---|
| Waterbirds, perfect confounding, unfrozen DINOv2 | reliance shaping (Shuffle at block 9: 93.8%) | 93–97.7% WGA vs 51.6% ERM; at an intermediate layer the penalties *keep L1 monitoring* while erasure baselines (Projection/LEACE/INLP) blind it |
| CheXpert pneumothorax (drain shortcut, perfect confound) | SAE (12,288 atoms) → LLM agent labels spurious features → rank-8 subspace reliance shaping | ERM 33.3% → shaped ≈ balanced-data ceiling 56%+, **exceeding it** in several arms; rank-8 > rank-1 (compound confound: drain side/position + ECG leads + borders); agent-labeled ≈ human-annotated direction quality (projection norms 0.982/0.983) |
| OLMo-3-7B / OLMo-2-13B / OLMo-3-32B DPO sycophancy (subliminal, <1% visible) | Gradient×Input reliance, layer 17/32, λ 0.1–1.0, refit every 10 steps EMA 0.5 | DPO capability retained, sycophancy ≈ SFT level, all three scales; **data filtering / reward shaping / inoculation prompting lie on the do-less-DPO line**; PPS partial; the cause is delta learning (contrastive pairs teach relative differences: teacher 32B ≫ 0.6B sycophancy) |
| Weight locality | layer swaps | changes concentrate in blocks just below the penalty layer; swapping 5 blocks of the shaped model into vanilla DPO recovers 76% of the sycophancy reduction at −0.6pp capability |
| Qwen3.5-9B GRPO reward hacking (Countdown peek-a-file) | expression shaping, group-standardized max-token score, λ_g adaptive to reward σ | vanilla GRPO: peek 0.15→1.00 within 10 updates, honest→0; shaped: honest 0.96–0.98; rollout **filtering fails 2/3 seeds** |
| Transfer (chess, never trained) | same checkpoints | vanilla 99% cheat / 1% honest; shaped ≤0.4% cheat, honest 0.48–0.71 (frozen-base direction best: 0.71) |
| Harmlessness (Mistral-7B / Llama-3-8B LoRA, RLFR whole-reward) | frozen-base DoM reward | JBB 0.70–0.71 → 0.01–0.02 at ≥95% base utility; probe-with-gradient objective cannot reach the band without over-refusing; frozen reader's failure mode under long training moves to the TEXT (moralizing monologues) — representation obfuscation is inhibited, score-gaming is not |

### 1.4 Monitorability — the five-level hierarchy and the degradation law

| Level | What changed | Recovery |
|---|---|---|
| L1 Reuse | original probe still works | reuse |
| L2 Linear refit | concept regrown elsewhere, still linear | new linear probe |
| L3 Nonlinear refit | no longer linearly decodable at that layer | nonlinear probe |
| L4 Different layer | relocated | probe at another layer |
| L5 Different model | black box; external judge on inputs/outputs | LLM judge |

Empirical: sycophancy L1/L2 (original 0.981→0.931 AUROC; free linear probe perfect throughout); reward hacking L2 (worst-case attached: 0.98→0.57 balanced acc; detached variants 0.87–0.90; refit 0.97–0.98 at every checkpoint); LEACE at DINOv2 block 9 = L3/L4 signature (L1 and refit-linear fall to chance, refit-nonlinear >0.98, both linear detectors recover within two layers above). **Direction rotation ≠ monitor failure**: refitted DoM rotates up to 62° under frozen-base rewards while original-probe AUROC holds at 0.84. Long runs can still degrade even frozen-reader runs (text-level gaming), so **behavioral quality and internal monitorability must be assessed separately, continuously**.

### 1.5 Theory of circumvention (Sec. 6 + Apps. J/K — closed form)

1. **Immediate rebuild.** Under a fixed projection `P = I − AAᵀ`, the ablated subspace is frozen (`Aᵀw(t) = Aᵀw₀`) but the concept rebuilds from step one at rate `‖Pw‖·β_•`, landing **along `Pw`** — the direction the head already reads — so the new encoding is *entangled with core features*. In residual nets every block below the intervention receives the same rebuild signal `δ·P∇F` through the identity path (only the last block's output map is frozen). Corollary: **early stopping between the fast mode (core compensation) and the slow mode (concept rebuild) retains ~half the reliance reduction at a small loss cost** — interventions suit fine-tuning more than pretraining.
2. **Refit race.** Refresh period K decides the outcome: K≥20 lets the linear rebuild win (probe reads it, next erasure removes it — but each rebuilt direction lies along `Pw`, so a fresh erasure also removes core: accuracy drops *below* the no-concept optimum). **K≤10 pushes the concept into a nonlinear second-order product code** `h_odd ≈ x_•·B·x_c/‖x‖`: the odd part of ReLU carries the compressed product `m(a,b) = ab/max(|a|,|b|)`; the code has **zero covariance with `x_•`** (linear probes and linear erasure structurally blind), exists **at initialization** (Hermite degree-2 component), grows slowly (needs a nonlinear reader above to be useful — chicken-and-egg), and the block above learns to decode it. The layer-smoothing law: `E[s·m(sa,b)] ≈ ab/√((π/2)a²+b²)`.
3. **Duality.** Each circumvention form calls for exactly its monitoring level (re-encoding→L2, product code→L3, decoded-above→L4). A failure whose forms are enumerable and detectable is a failure that can be studied and controlled.
4. **Second optimum (erasure).** Penalties whose attribution contains the activation factor ⟨z,v⟩ (Gradient×Input, IG, Deletion) admit a second optimum where the encoder stops *encoding* — reachable past a critical gradient-through-activation scale; a stop-gradient on that factor closes the route explicitly.

### 1.6 BLOCK-EM (arXiv:2602.00767)

Same family, fine-tuning-time: identify a small set of internal features that reliably control the misaligned behavior (interventional selection), then *constrain their strengthening* during fine-tuning → up to 95% relative emergent-misalignment reduction across six fine-tuning domains with **no quality/target-task degradation**; disjoint selection/eval splits, multiple judges/seeds, ablations showing mechanism-specificity. Limiting regime: misalignment **re-emerges under prolonged fine-tuning**, with evidence consistent with **rerouting through alternative features or layers** — the same regrowth the shaping theory predicts.

---

## 2. Distillation

### 2.1 Path 0 inventory (training-target decomposition, merged from both advocates)

| # | Component | Analog ships? | Modelless-extractable? | Routing |
|---|---|---|---|---|
| 1 | Concept-direction estimation (DoM/pattern, continuum γ, rank-k subspace) | Partial — direction vectors + filters ship (`EmotionDirections`, `FutureBehaviorProbe`, indicator bank); **no pattern/filter discrimination, no Σ·d_fil transform, no fit-consistency number** | YES — closed form (means, Gram solve, SVD) | Issue 1276 → katgpt-canon fit contract; consumed by Plan 763 R1/R3 direction mining |
| 2 | Reliance penalty `λ·ν²` during SFT/DPO/GRPO | NO — no attribution penalty anywhere in `loss_*` | NO — the act is GD (changes weights); rung-1 estimators avoid double backprop | Plan 763 R1/R3/R4 |
| 3 | Expression penalty (RLFR reward term) during GRPO | NO — `group_advantage_with` takes no feature-reward term (`tether_grpo` is a blend variant, not feature-scored) | scorer modelless; the subtraction during training is GD | Plan 763 R2 |
| 4 | Monitorability L1–L5 audit | NO — no probe-degradation protocol exists | YES — offline protocol (frozen-probe score, ridge refit, degree-2 arm, layer scan) | Issue 1277 → audit instrument; Plan 763 R6 is its training-side invocation |
| 5 | Product-code blind-spot caveat | NO — `readout-screen` is weights-only LINEAR; probe bank is linear; no degree-2 companion anywhere | YES — closed-form degree-2 feature-map arm + growth-not-presence discipline | Issue 1277 |
| 6 | Entanglement/migration diagnostics (e, ‖Pw‖, landing-along-Pw, K-regime classifier, two-timescale early stop) | NO | YES — closed form per checkpoint | Note-level extractions; D1/D2 consumed by Plan 763 preflight; rest issue-gated on first shaping run |
| 7 | Forward-only reliance census (Noise/Shuffle/Deletion over directions) | Partial — `neuron_census` pushes COLUMNS with KL sink; `target_geometry_ablation::project_into` removes/adds directions at inference | YES (estimators forward-only) — but the offline census lane is closed REPORT-ONLY with no live consumer | NOT filed — consumer-gated: Plan 763's gates measure reliance at the penalty layer inside the training harness; reopening the riir-infer census waits for a real second consumer |
| 8 | BLOCK-EM selection / blocking / re-emergence / rerouting monitors | Partial — census dose machinery + `delta_filter` blocklist concept | selection + monitors YES; the constraint during FT is GD | Plan 763 R5 + R6/R8 instruments |

**Paths 1–3 checked:** (1) freeze/thaw — cannot produce a *trained* reliance change; a frozen snapshot with a projection applied at load (the shipped `project_into` inference hook) is inference-time suppression, which the paper's own PPS comparison shows is *partial* vs reliance shaping for the sycophancy class. (2) Deterministic LoRA — a closed-form projection LoRA can suppress expression at inference (shipped posture), not re-train the readout; fails the "generalizes honestly to unseen tasks" axis that is the paper's headline. (3) Latent-space correction — inference steering ships (`emotion_vector`); same partial verdict. **What specifically requires GD:** the penalty terms must move weights so the *learned readout* stops using the concept — no deterministic construction re-derives a trained readout. **Path 0.5:** applicable → riir-train Plan 763 with per-recipe GOAT gates (below). **Dual-track contribution:** modelless = the measurement substrate (1276/1277); trained = shaped LoRA/head artifacts shipped through the existing `artifact_freeze` bytes wire ("modelless — the bundle is opaque bytes plus a hash commitment" — the runtime consumes a shaped artifact without knowing it was shaped).

### 2.2 Signal-diff checks on every coverage dismissal (§3.6)

1. **"Emotion-vector steering covers inference-time shaping"** — steering acts at inference along transcribed directions; shaping trains weights so the readout generalizes without the concept; the paper measures PPS (the steering analog) as *partial* where reliance shaping is full. Different mechanism, different durability. Not covered.
2. **"`delta_filter` covers preference-data hygiene"** — delta_filter filters training pairs by δ quality; the paper's subliminal-delta finding is that <1%-visible traits defeat filtering outright (measured: filtering moves the model along the do-less-DPO line, barely reducing sycophancy at 30k pairs removed). R1's premise is precisely that our own delta-filtered pairs carry this risk class. Not covered — the complement.
3. **"`neuron_census` covers feature selection"** — the census pushes down_proj columns with a KL-of-output observable; BLOCK-EM selects directions controlling a *behavior* with a behavior observable. Same dose machinery, different perturbation target and sink. Extension. **Plus the caution:** the census lane's own T4 finding (riir-infer, closed 2026-12-09: activation-proxy effect size does NOT predict true-write effect, depth-correlated) is a direct prior for BLOCK-EM's selection-validity risk — selection must be confirmed behaviorally, never by proxy magnitude alone.
4. **"`readout-screen` covers concept monitoring"** — weights-only *linear* logit lens; the product-code theorem proves linear instruments are structurally blind to degree-2 encodings (zero covariance). The blind spot IS the extraction (Issue 1277), not coverage.
5. **"Research 287 covers monitorability"** — 287's L1/L2/L3 grade *claim evidence quality* (what a note may assert about a probe); this paper's L1–L5 grade *probe degradation classes after training* (how to recover a monitor). Distinct ladders, composable: an audit emits claim rows; the rubric grades them. Mapping trap: rubric-L1 already demands `LinearProbeCalibration` — a monitorability-L1 claim maps to evidence-L1 only if calibration is reported. Not covered — the composition target.

### 2.3 Adversarial panel outcome (both advocates heard; coordinator merged)

- **No-GD advocate (36-item enumeration, top-3):** (1) the pattern⇄filter contract (A3/A4/A5 — one Gram-solve mechanism upgrading every linear instrument to a specification/detection pair with a consistency number); (2) the forward-only reliance census + L1–L5 protocol with the closed-form degree-2 product-code detector; (3) the entanglement preflight + rerouting detector (the only instrument that catches BLOCK-EM's observed failure mode — behavior surviving through alternative features while the blocked probe reads flat).
- **Model-based advocate (8-recipe inventory, top-3):** R2 RLFR-GRPO on gzero (flagship; no second-order math — reward-side plug-in into `group_advantage_with`, CPU-side advantage math already); R3 head reliance shaping vs the Bench-089 banking77 defect (<2 h/arm; linear heads make Gradient×Input first-order; directions mined from the exact Bench-089 contrast populations); R1 shaped-DPO template (guards self-generated preference pairs against subliminal traits). R6 monitorability instrument ships alongside all; R5 BLOCK-EM sequences after direction mining. Hardware reality verified: cudarc macOS-off, Metal via hand-rolled backward kernels, no torch autograd — the attribution ladder routes around double backprop for every first cell.
- **Coordinator spot-checks (all verified live):** `project_into(remove/add: &[Vec<f64>])` at `riir-infer/src/target_geometry_ablation.rs:624`; indicator bank at `katgpt-core/src/pruners/indicator_{probe_bank,similarity,cascade}.rs`; `group_advantage_with` in `loss_grpo.rs`; cudarc macOS-off at `riir-train-engine/Cargo.toml:151`; `ActionConstraint::ban_top_k` in `arena_constraints.rs`; `gzero_loop.rs` Phase 1 GRPO + Phase 2 DPO (lines 10–11, 25–26); `artifact_freeze.rs` modelless-bytes law.
- **Discards:** none — no advocate finding was discarded; the two unfiled rows (7, and D3–D6 diagnostics) are consumer-gated deferrals with named triggers, not kills.

### 2.4 Fusion (what paper × A × B produces that none has alone)

- **Paper × Bench-089 (rethink) × riir-train lanes** → the nearest protocol-level consumer, stated honestly: the Bench-089 shadow read is banking77 MIXED — contamination-consistent but **confounded** with a formal/longer style shift its design could not separate, and the degrading component (the mammoth-1 think leg) is an external MIT model we do not train, while the cheap-tier head's composed advantage GREW. So R3 does not "fix a measured defect"; it supplies the EVAL protocol + the caution (the confound is a textbook instance of the contaminated direction Issue 1276's T4(c) gate refuses), and its shapable arm is the next LOCALLY-trained component entering the compose — premise-gated on a direction passing the 1276 consistency gate + a style-matched control family (Plan 763 Phase 1).
- **Paper × gzero_loop (riir-train)** → the paper's failure mode (10-update cheat drift, 99% transfer cheat) lands exactly at the cadence our verifier-free self-play loops run at; RLFR expression shaping is a reward-side plug-in that hardens the flagship loop (Plan 763 R2) — and the countdown-style cheat harness (R8) becomes the standing cheat-rate eval for every GRPO/self-play lane.
- **Paper × probe bank (Plan 320, default-ON) × Research 287** → every probe claim in our corpus gains a post-training survival contract: the audit (1277) emits typed rows; 287 grades them; the probe bank is the first audited instrument.
- **Paper × `readout-screen`/`future_probe` linear instruments** → the degree-2 companion arm catches precisely the class (Hermite-2 product code, present at init) that these instruments cannot see by construction (1277).

### 2.5 Fusion map — per-family rows (the two-sided check)

| Family | Surface greps run | Verdict |
|---|---|---|
| **refine** | `grep -rn "penalty\|shaping\|concept direction\|attribution"` over `riir-refine/src/{self_evolve.rs,traj_store.rs,elo.rs}` vocabulary + the AGENTS.md escalation-chain posture | **Corroboration, not transferable.** The rulewright trains no LLM; its analog of probe-health is the adoption_gate/active-set demote discipline (demote-on-outcome-evidence ≈ refit-on-drift), and its escalation seat ≈ L5 (separate judge). No LLM internals to shape; no new machinery owed. |
| **rethink** | `grep -rn "benchmark.conditioned\|contamination\|shadow"` → riir-rethink `.benchmarks/089_esc_paraphrase_shadow_read/` (exists, verified; RESULTS.md names the drop contamination-consistent but CONFOUNDED with style, design cannot separate) + AGENTS.md ESC posture | **Fusion — the protocol consumer, premise-gated.** Bench 089 is a MIXED read, not a measured defect: mammoth think-leg retention −10.2pp on paraphrases (contamination-consistent, style-confounded), the composed advantage grew, the rate guard holds the serving failure mode. R3 consumes the protocol as its eval harness, never claims it as a defect; ESC parity gates = L1-reuse analog. |
| **instinct** | `grep -rn "EscalateSpec\|LaneBackend\|train"` over instinct AGENTS.md posture | **Not transferable.** Open grammar/seam/arena — no trained internals in the seat contract; shaping has no surface to touch. |
| **reflex** | `grep -rn "shadow\|paraphrase\|floor"` over reflex harness lanes (AGENTS.md) | **Measurement venue.** The laya comparison/shadow-read harnesses are where R3's acceptance gate replays (the Bench-089 protocol lives there); the modelless floor rows are the Report-the-Floor baseline for every shaped arm. No consumer of the training act itself. |
| **Game (riir-ai, priority 2)** | `grep -rn "quest_training\|grammar_training"` (exists: `quest_grammar/grammar_training.rs` + `quest_training.rs`) | **Thin.** quest_grammar LoRA lanes could consume R5 blocking, but no measured misalignment exists in NPC heads; speculative. Recorded thin; no filing. |
| **riir-infer (priority 3)** | `project_into` (verified), `neuron_census` (closed REPORT-ONLY), `readout-screen` (verified), `deletion_mask`/`closed_form_write` (AGENTS.md) | **Corroboration + discipline delta.** Inference-time suppression ships (`project_into` GLOBAL-removal posture); census instruments are the selection substrate; the product-code caveat lands on `readout-screen`'s linear blind spot (via 1277). The forward-only direction census stays consumer-gated (row 7). |

### 2.6 Stationary-surface check (step 4a)

The monitorability audit (1277) is a *measurement protocol over checkpoints* — readouts, not a dynamics signal on a stationary surface. The one dynamics-flavored extraction, the K-regime classifier (D5), names its mutated state: the training loop's refit counter and the evolving representation; it classifies post-hoc traces and types ties `Undetermined`. No dynamics signal is wired onto any exact/stationary gate.

---

## 3. Verdict

**Per-track separation (no cascade):**

- **Track c (training recipes — reliance/expression penalties, BLOCK-EM blocking): GAIN → riir-train Plan 763.** Not Super-GOAT: the technique's novelty belongs to the paper; our value is consumption with proof paths. GOAT-gated per recipe (bars pre-registered in the plan; every gate carries the monitorability falsifier and the echo/refuse premise guard).
- **Track a (modelless measurement half): GAIN → katgpt-rs Issues 1276 + 1277** (the note is the durable distillation; the verification records below track the proof paths).

**§1.5 novelty gate (track a) — pinned claim first:**

> *Claim:* "Pattern⇄filter direction-fit discrimination with a Σ·d_fil consistency ratio, plus a post-training L1→L4 monitorability audit with a degree-2 product-code companion arm, for the workspace's probe/direction instruments — consuming activation captures + fitted probes — distinguished from Research 287's evidence ladder (claim-grading, not probe-recovery) and from the shipped probe bank/FutureBehaviorProbe (detection-only filters, no pattern fits, no degradation audit) by adding the writing-direction contract, the nonlinear companion, and the refit-escalation protocol."

| Question | Verdict | Evidence |
|---|---|---|
| Q1 No prior art? | YES (workspace) | Greps: `mechanistic shaping\|reliance shaping\|expression shaping\|2602.00767\|2611.07071\|BLOCK-EM\|latent blocking` → zero hits in all workspace `.md`; `2611.07071` zero in `.rs`; vocabulary sweeps (`linear probe\|SAE\|difference-of-means\|attribution penalty\|RLFR\|product code`) hit only cousins (287/301/267/144/684), each signal-diffed above. Published prior art = the papers themselves (cited); web search confirms no competing fusion into serving-head contamination or Rust inference stacks. |
| Q2 New behavior class? | YES (for the stack) | We have probes; we have no probe-survival discipline and no specification-grade direction fits. |
| Q3 Product selling point? | Partial/thin | "Every linear instrument ships with its nonlinear companion and refit ladder" — real, internal; not a headline. → GOAT-tier, not Super-GOAT. |
| Q4 Force multiplier? | YES | probe bank × katgpt-canon × census machinery × riir-train lanes ≥ 2 pillars. |

**MOAT gate (katgpt-rs):** fundamental measurement discipline for the probe/direction stack, no game/chain/shard semantics → in scope, public. **(riir-train):** active moat — training-method implementation → in scope, private.

**Proof paths (ungoat discipline — every filing carries its gate):**
- Issue 1276: planted-Δ fixture (recover to 1e-9, ordered f64 fold per Issue 940) + round-trip `cos(Σ·d_fil, Δ)` + contaminated-probe refusal (pre-registered bar cos ≥ 0.95 clean / refuse on confounded fit).
- Issue 1277: `m(a,b)=ab/max(|a|,|b|)` blind-spot fixture (linear probe R²≈0, degree-2 arm recovers) + planted-rebuild refit-recovery fixture + growth-vs-presence classifier fixture (flat = STABLE, rising = REBUILD).
- Plan 763: per-recipe bars in the plan; two mandatory falsifiers in every cell (monitorability refit-probes must stay sighted; the vanilla arm must exhibit the failure mode or the harness is refused).

---

## 4. References & cousins

- Closest internal cousins: Research 287 (claim ladder — composes with 1277), Research 301 / Plan 320 (probe bank — first audited instrument), Research 267 (detect-vs-predict — the FPCG framing this paper's pattern/filter split generalizes), Research 144 / Plan 162 (inference steering — the shipped partial cousin), Research 684 (neuron census — the selection machinery + the T4 selection-validity caution).
- Workspace cites verified live this session: `riir-rethink/.benchmarks/089_esc_paraphrase_shadow_read/`, `riir-infer/src/target_geometry_ablation.rs`, `riir-infer/src/bin/readout-screen.rs`, `katgpt-rs/crates/katgpt-pruners/src/future_probe.rs`, `katgpt-rs/crates/katgpt-core/src/pruners/indicator_probe_bank.rs`, `riir-train/crates/riir-train-gpu/src/{gzero_loop,loss_grpo,loss_dpo,tether_grpo,delta_filter,artifact_freeze,arena_constraints,activation_tap}.rs`.
- Upstream lineage (from the paper): RLFR / Features-as-Rewards (arXiv:2602.10067), Libon et al. "training against probes without losing monitorability" (arXiv preprint 2026), Bergen et al. "Anatomy of post-training" + "Monitoring and discovering reward hacking" (2026), persona vectors arXiv:2507.21509 (already cited in Research 684), Blank et al. delta-learning sycophancy, LEACE, INLP. None previously distilled workspace-side — this note is the family's first.

## Issue 1276 verification

The difference-of-means fit landed in `2208932b7`. Commit `7b4db419a`
added the fit anchors and streamed within-class consistency score.
The synthetic round trip agreed with one within 1e-12. The clean fixture
cleared 0.95 and the confounded fixture has cosine `4/√85 ≈ 0.434` against a 0.50
ceiling. These fixtures test alignment under controlled conditions.
They do not establish the cause of low alignment on real data.

The amo run recorded 13 library passes and one allocation test covering both
operations. Clippy passed with the feature on and off. The unarmed build
excluded the feature tests. The leaf stays opt-in pending evaluation in
riir-train Plan 763 T0.4.
