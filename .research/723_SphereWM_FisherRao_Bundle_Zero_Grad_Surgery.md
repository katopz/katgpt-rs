# Research 723: Sphere-WM — Curved World Models on a Fisher-Rao Principal Bundle

> **Source:** "Sphere-WM: Curved World Models with Riemannian Latent Planning and Zero-Gradient Surgery" — William Muskus (independent), Zenodo DOI 10.5281/zenodo.25522652, Dec 2026, 24 pp. Code: github.com/William-muskus/sphere-wm (PyTorch; license NOT verified at note time — clean-room from math only). Page: william-muskus.github.io/sphere-wm
> **Date:** 2026-12-24
> **Status:** Active — GAIN; extraction program filed (katgpt-rs Issue 1288, riir-ai Issue 1375, riir-train Plan 772). Verdict gate: Claude ping-pong session `5cb8210b-c1a2-4580-a6cf-a3ab7b13125c`, 3 rounds → **AGREE** (round 1 REVISE: wrong cross-refs, bit-exact-claim scope, missed `novelty_retention` cousin, narrow `decay_confidence` citation — all fixed with evidence; round 2 REVISE: one stale `Issue 1287` ref my brace-pattern grep silently missed — fixed + per-file-grep verified; round 3 AGREE).
> **Related Research:** 712 (SADL — this paper consumes SADL as its own rank floor), 462 (INTACT — the direct predecessor this paper benchmarks against), 715 (Fast-JEPA — the other INTACT-lineage successor), 556 (FLYNN modality-additive belief — the additive-fusion cousin), 314 (Fisher-Rao f-divergence invariance — the geometry cousin), 382 (Spherical Steering slerp/vMF — ships the sphere primitives), 504 (Orthogonal JEPA — factorized states + Parseval), 242 (recurrent belief-state taxonomy), 298 (inverting Bellman closed-form extract), 686 (content-geometry tradeoff JEPA), 596 (simplex latents), 632 (softmax fix / collapse cancellation)
> **Related Plans:** riir-train Plan 772 (NextLat controllability probe + demand-anchored retrain — the Path 0.5 output)
> **Cross-ref (riir-ai):** Issue 1375 (zero-gradient belief-topology surgery POC)
> **Classification:** Public

---

## TL;DR

Sphere-WM lifts a JEPA world model's latent state onto a Principal Bundle `M = S^(S-1)(2) × R^f`: discrete topology/phase/relations on a **radius-2 Fisher-Rao sphere** via the square-root map `u_i = 2√p_i` (‖u‖=2), continuous kinematics on a tangent fiber, language as an O(BDr) Cayley SO(D) gauge. Five propositions: (1) tangent-projected Euclidean flow on the sphere ≡ exact Fisher-Rao natural-gradient flow, and a collapsed encoder gives self-normalized density ratio `r_s ≡ 1` — collapse yields **provably zero belief update**; (2) dual-proposal union (direct ∪ waypoint) monotonically dominates either alone; (3) rank-r Woodbury-Cayley SO(D) rotation in O(BDr); (4) additive multimodal fusion `Σ_m log r^(m)` is exact Bayes under conditional independence and a dark/silent sensor contributes **exactly zero**; (5) inverse action-intent NLL disqualifies background-only encoders (irreducible MI gap), closed-form causal subspace strips the residual. Headline: **zero-gradient online edge surgery** — surprise detection (TV drift on open-loop sphere transitions under visual stasis) triggers a closed-form transition-table edit + re-projection + bounded Bellman re-solve in 0.006–1.39 ms, no forgetting outside the mask; bricked-doorway benchmark 0% → 27–40%.

**Pinned novelty claim (§1.5 precondition):** "A zero-gradient closed-form transition-graph surgery (surprise-detected edge cut + sphere re-projection + bounded VI re-solve, provably local) for a live world-model planner, consuming open-loop belief-drift-vs-visual-stasis surprise, distinguished from shipped per-belief time-decay (`decay_confidence`) and KG-triple removal (`kin_tombstone`) by per-(state,action)-edge evidence-triggered mutation + replan." — every COMPONENT has prior art (§4); this claim is the only level at which the paper is new, and it is an application-level combination, not a mechanism-class invention.

**Verdict: GAIN.** Every mechanism has either a shipped cousin, a distilled cousin, or classical prior art; the actionable output is a three-file extraction program (below), not a new capability tier. Q1 of the novelty gate fails at component level; Q2/Q3 pass only for the surgery extraction.

**Distilled for katgpt-rs (modelless, inference-time):** the transferable core is (a) the **self-normalized log-ratio readout** — `log r_s = κ⟨e,w_s⟩ − logmeanexp(buffer)` — whose degenerate-stream law bounds contamination by the buffer's window (bit-exact zero in the frozen-buffer steady state; decaying-to-zero after a post-variance freeze as the buffer catches up) versus UNBOUNDED accumulation in the promoted `evolve_belief_additive` (R556/Issue 777); (b) the **sqrt-map bridge** giving belief kernels exact natural-gradient semantics + O(√p) revival vs softmax's O(p) stall; (c) the **surgery pattern** (detect → closed-form edit → re-project → bounded fixed-point re-solve, locality asserted bit-identically) as a runtime primitive for the game lane.

---

## 1. Paper Core Findings

| # | Mechanism | Statement | Numbers (their env — provenance, never our bars) |
|---|---|---|---|
| 1 | Square-root Fisher-Rao isometry | `u = 2√p`, ‖u‖=2; tangent-projected Euclidean gradient ≡ natural gradient (replicator `p⊙(g−ḡ)`); sign-extended covering revives suppressed mass at O(√p) vs softmax's O(p) stall | stable-worldmodel 99.0% FULL / 97.75% Fast (4–8 ro) vs LeWM 85.75% (9k ro) |
| 2 | Self-normalized vMF emission + collapse immunity | `log r_s = κ⟨e_t,w_s⟩ − log Z_s`, `Z_s` = corpus logmeanexp (EMA buffer online); `e_t ≡ c ⇒ r_s ≡ 1` exactly | frozen INTACT-e5 drop-in 82→86% (McNemar 48/10, p=4.5e-7) |
| 3 | Sphere-HMM transitions | per-action rows on the sphere, action-mixed + re-projected; `T = u²/‖u‖²` always a valid categorical | Grid9 L0–L5 89% FULL (388 avg ro) vs DINO-WM 66% |
| 4 | Zero-gradient edge surgery | TV-drift>0.25 ∧ visual-Δ<0.10 detector → `u_cut = u(1−0.98·mask)` → re-project → blend stasis → bounded Bellman VI | bricked doorway 0%→27.1% (26/0, p=3e-8); 0.006–0.14 ms pure edit; 1.39 ms incl. PyTorch re-solve |
| 5 | Additive fusion (Prop 4) | `log q = Σ_m log r^(m)` exact Bayes; constant sensor ⇒ `r ≡ 1` ⇒ zero noise, zero retraining | 4-modality 84.0% vs flat concat 65.1%; live camera blackout 14%→36% (p=0.019) |
| 6 | Procrustes rollout refiner | rank-16 SO(k) closed-form on held-out rollouts; self-gates ON iff MSE ratio < 0.85 ∧ cosine not degraded | 8.08× rollout-MSE cut; +8 pts superadditive with System-2 |
| 7 | Cayley SO(D) language gauge | `Ω = UVᵀ−VUᵀ`, `R = (I−Ω/2)⁻¹(I+Ω/2)`, Woodbury O(BDr); exact antonym reversal, adverb scaling | LIBERO-10 70% (25M, 10.3 min, 0 robot pretrain) vs 7B OpenVLA 53.7% |
| 8 | Causal subspace (LP2) + inverse-intent disqualifier (Prop 5) | generalized eigenproblem on action-effect covariance annihilates action-invariant directions; background-only encoders carry ΔL ≥ I(a;Y′|Y) | light leakage R² 0.959 → 0.019 |
| 9 | geo_trust self-gating + dual-proposal union (Prop 2) | held-out distance-correlation census arbitrates geodesic-vs-contact planning; union of proposal families dominates each | Two-Room/Reacher LH 100%; bAbI 98.6% (68K params) vs GRU 30.9% |

**Honest provenance caveats (the paper's own + structural):** single independent author, AI-assisted ("Neon 4 and Opus 5.5" acknowledged); heavy sweeps at seed 0 only (distractor/fusion suites are 3-seed); LIBERO 40-demo comparison is against *published* OpenVLA/Octo numbers, no in-house same-budget control (their footnote 1); the bricked-doorway and 4-modality environments are self-built; Task 8 (twin moka pots) = 0% disclosed (global-pooling count aliasing); Sphere-WM 2 announced (object-factored product bundles) — the v1 boundaries are the paper's own §6. All numbers are THEIR-env measurements against THEIR baselines; none ports to our bars (trap §6.5).

## 2. Path 0 Inventory (component → coverage → extraction)

Signal-diffs (§3.6 discipline) were run on every coverage claim; greps cited inline.

| # | Component | Workspace coverage (grep-verified) | Extraction verdict |
|---|---|---|---|
| 1 | sqrt-map isometry + natural-gradient equivalence | **None in sqrt form** — but classical prior art (§4). Shipped sphere ops: `slerp_steering_into`/`spherical_steering_into`/`vmf_confidence_gate` (katgpt-core, R382/Bench 405 — single-target geodesic + sigmoid gate, NOT a simplex↔sphere belief bridge) | **Extract** — tiny bridge leaf + Prop-1 identity battery → katgpt-rs Issue 1288 T1 |
| 2 | Self-normalized ratio + dead-channel-zero | **Partial** — `evolve_belief_additive` (katgpt-sense, R556/Issue 777, promoted): channels additive WITHOUT cross-modality normalization, but a CONSTANT stuck stream still drives its channel's evidence indefinitely — no self-normalization, no zero-contribution law. Nearest existing substrate: `novelty_retention.rs` (Plan 639, DEFAULT-OFF) keeps per-kind fast/slow EMAs + innovation/sustained-novelty signals over the same 6 SenseKind channels inside `evolve_belief_additive` — it adjusts RETENTION per tick, the input still drives the belief, so the unbounded-stuck-stream gap stands; T2/T5 must consume that EMA state, never re-build it (substrate-first, wired into Issue 1288). `successor_density_critic::laplace_log_ratio` + GMM gate `log_ratio` (katgpt-core) are density-ratio SHAPES over different objects (successor masses / request gate) — signal-diff: neither is per-modality self-normalized against a reference buffer. **The delta is real: contamination bounded by the buffer window vs unbounded; bit-exact zero in the frozen-buffer steady state only.** | **Extract** — readout kernel + fixture battery → Issue 1288 T2–T3 |
| 3 | Sphere-HMM filter (action-conditioned transition rows) | **None** — `evolve_belief`/`evolve_belief_additive` are evidence integrators, not action-conditioned transition tables; no HMM filter ships (`hmm` grep: R543 is homeostatic drives taxonomy, not a filter) | **Extract as roadmap** (needs consumer; riir-ai 1375 is the candidate) |
| 4 | Zero-grad edge surgery | **None** — closest: `decay_confidence` ×5 (riir-games-shared game_traits/spatial.rs:121 + crowd_mcgs/types.rs:378 + civ/spatial_cognition.rs:139 + entity_cognition/layers/mod.rs:34 + entity_cognition/block_lambda.rs:111 — ALL five are per-belief TIME-triggered sigmoid decays, never evidence-triggered, no edge structure); `kin_tombstone` death retraction (KG-triple removal at a death site — a discrete graph edit WITHOUT transition tables, VI replan, or surprise detection); seal-remake crossing/redial is client re-discovery, not belief surgery. Signal-diff: none of the seven shapes carries per-(state,action) evidence-triggered mutation + bounded re-solve + locality proof | **Extract** → riir-ai Issue 1375 (game-runtime POC; the flagship) |
| 5 | Procrustes refiner + self-gate | **Partial** — `orthogonal_procrustes` + `ProcrustesScratch` ship (katgpt-spectral; issue-925 probe establishes the fitted-operator posture); the DELTA is the application pattern (drift correction over rollout pairs) + the self-gating discipline (hold-out-ratio-activated corrector, refusal-shaped) | **Pattern recorded** (consumer-gated: no modelless multi-step latent rollout predictor ships today; KARC is one-step) — no filing |
| 6 | Cayley SO(D) gauge | **Partial** — slerp (R382) + 2-subspace phase rotation (R305/Plan 322, `phase_rotation_gate_into`) ship the rotation family; general-rank Cayley gauge is the missing general form | **Roadmap row only** — consumer-thin (advocate's honest caveat: do not promote on elegance) |
| 7 | Causal subspace projector (LP2) | **Partial** — `neuron_census` interventional sweep (riir-infer) is per-neuron dosing, not distractor-direction subspace removal; `data_probe` CCA/SVCCA measures association, doesn't project out | **Extract as roadmap** — needs a logged (embedding, action) corpus; folded into Issue 1288 deferred tasks |
| 8 | geo_trust + union law (Prop 2) | **Corroboration** — ESC decline-keeps-modelless + retained-incumbent (R715 already recorded this exact corroboration class); geo_trust itself is a static held-out census (LEVEL signal — stationary-surface safe only as a readout) | **No filing** — pattern corroboration |
| 9 | Background-marginal token weighting `I(w) = −log p_bg` | **Covered** — BM25 idf IS corpus-marginal weighting (same semantic, different smoothing); the bAbI result corroborates KG-triple + traversal over flat seq models (our vibe/kin direction) | **No filing** |
| 10 | Training half (SADL-as-loss, inverse-intent head, causal clips, GMM actor, post-hoc probe) | **Partial** — SADL census CLOSED-complete (katgpt-rs Issue 1273 → `358921bbd`, detects-not-fixes); NextLat ships forward-only with documented collapse history (`loss_nextlat.rs` + `lambda_unif`, verified on disk); riir-ai Issue 572 (policy-head lane) REMOVED `f8d56cab3` — GMM head has NO live consumer | **Extract** → riir-train Plan 772 (probe-first; Path 0.5) |

## 3. Fusion (paper × cousins) — per-family rows (required artifact)

The standing two-question check ("rulewright + decision-serving loop") ran FIRST and honestly: this paper's value concentrates in **game-runtime belief machinery + generic belief primitives + the training lane** — the rulewright and decision-serving families get corroboration, not filings. Greps actually run:

| Family | Surface greps run | Verdict |
|---|---|---|
| **riir-refine** | `bm25.*knn|knn.*bm25|score.*fusion|blend.*score|combine` over `riir-refine/src/**` → hits were FM-combine (LP elimination), corpus prose, clippy verify — no log-ratio multi-channel retrieval fusion; retrieval composes via `RerankMode::Structural` + oracle spans | **Corroboration, not-transferable**: refine ranks candidates, never fuses probabilistic channel posteriors; B7's `I(w)` is BM25-idf semantics (covered). No gap worth filing |
| **riir-rethink** | ESC planes reviewed from AGENTS + R712 (`ESC_GATE_RHOS` per-suite constant tables); geo_trust read as a held-out static census | **Corroboration, not-transferable**: ESC's gate is exact/stationary; wiring geo_trust as a dynamics signal would fail the stationary-surface test (it is a LEVEL readout). The demand-adaptive-constant law is R712's already-tracked extraction |
| **riir-instinct** | `EscalateSpec`/seat/arena grammar (AGENTS); Prop 2 union law | **Corroboration only**: union-dominates ≡ "decline keeps the modelless answer" + retained-incumbent slots — R715 recorded the same shape for Fast-JEPA |
| **riir-reflex** | `fuse|combine|weighted|score.*sum` over `riir-reflex/src` → H2 prior fusion (`p ∝ p·exp(gβm)`) is ALREADY log-domain multiplicative fusion; `--density-gate` fused-abstain ships; options come from ONE corpus (no multi-sensor stream) | **Corroboration**: the dead-channel-zero law has no reflex consumer today; Issue 1288's readout kernel (T2) is the shared substrate IF a multi-channel need ever appears |

**Game-runtime fusion (the priority-ladder #2 lane, where this paper actually pays):** (a) surgery pattern (Issue 1375) generalizes `SpatialBelief`'s per-belief time decay to per-(state,action)-edge evidence-triggered staleness — the dimension our two-brain fog model lacks; (b) the additive fusion + zero-contribution law gives multi-modal NPC perception (vision/sound/social) a principled stuck-sensor immunity composing with R556's additivity; (c) DEC garnish: a blocked edge IS a boundary change — `exterior_derivative` on the occupancy cochain detects the frontier (d≤3 regime, katgpt-dec ships it). **Training fusion (riir-train Plan 772):** Chen's impossibility theorem (the paper's ref [5], arXiv:2612.26987) + our documented NextLat collapse (`lambda_unif`) + the paper's named fixes = one probe-gated retrain plan.

## 4. Published prior art (§4 searches — run before the verdict)

1. **Square-root map / Fisher-Rao isometry is CLASSICAL**: thestacks.org "Latent Credit Assignment: Gradient Descent on the Sphere Learns Cognitive Maps Under Strong Aliasing" states verbatim "the sphere of radius 2 is isometric to the simplex with the Fisher-Rao metric, so a gradient step on it points along the natural gradient" — the SAME radius-2 construction, applied to cognitive maps; arXiv:2603.20081 (Q-Root Transform) proves square-root-transform Fisher-Rao isometry generally; Nielsen & Okamura's Fisher-Rao body of work; the Shahshahani-metric replicator equation is textbook. Prop 1(i) is an application, not a discovery.
2. **SPHERE-JEPA** (Nicollier et al., arXiv:2605.26900, NeurIPS 2026 — cited by the paper itself): sphere-constrained JEPA latents prior art.
3. **Component prior art the paper cites and we've distilled**: SADL (R712), INTACT (R462), LeWM/SIGReg (R138/498), clone-structured cognitive maps, IQE quasimetrics, Procrustes (1966).
4. **Search conclusion:** Q1 fails at component level across the board; the ONLY level where the paper is new is the system combination (bundle world model + zero-grad surgery as ONE planner). Combination-level novelty does not clear our Super-GOAT bar (all-4-YES).

## 5. Verdict

**GAIN** (paper tier). Reasoning per gate:
- **Q1 prior art: NO** (component level saturated — §4). Kills Super-GOAT.
- **Q2 new behavior class: YES, narrowly** — zero-grad topology repair of a live world belief is a capability class our stack lacks (extraction-level).
- **Q3 selling point: YES, finishable** — "our NPCs re-route when a door seals mid-episode: closed-form belief surgery, zero gradient steps, provable locality (unaffected parameters bit-identical)."
- **Q4 force multiplier: YES** — sense belief kernels + FSM planning + SpatialBelief decay + DEC boundary ops.

Q1 fails ⇒ **GAIN**, with the extraction program as the output. **MOAT gate:** katgpt-rs in-scope (belief kernel / sigmoid mechanics — Issue 1288); riir-ai pillar-adjacent (game-runtime belief surgery — Issue 1375); riir-train applicable (Plan 772); reflex/instinct/rethink/refine corroboration only (table §3); riir-infer not-transferable (their encoder lane is trained ViT/ResNet — no consumer).

## 6. Extraction traps (from the No-GD advocate, coordinator-merged — bind these in the issues)

1. **`w_s`/κ estimation must be closed-form or the lane isn't modelless**: vMF MLE is — `ŵ = normalize(Σ e_i)`, `κ̂ ≈ R̄(d−R̄²)/(1−R̄²)`; state assignment via prior-seeded Lloyd fixed-point, pinned seed + iteration cap. Pin it in the spec.
2. **Encoder provenance**: their JEPA encoder is trained; ours are hashed features or frozen weights ⇒ restate "collapse immunity" as **stale-sensor immunity** (a stuck feed cannot manufacture certainty) — a runtime self-normalization property, never a training-dynamics claim. The regime-shift arm (buffer holds pre-change samples, encoder legitimately goes constant) marks the honest edge.
3. **Magic constants are doctrine violations**: the 0.25/0.10 detector thresholds re-derive as sigmoid drives (`σ((TV−TV₀)/τ)`); **0.98 breaks idempotence** — repeated cuts compound (`u·0.02^k` annihilates the edge) unless per-edge cut-fraction bookkeeping caps it. The Procrustes 0.85 self-gate is the GOOD kind — a pre-registered falsifier.
4. **Buffer cold start**: `log Z` undefined before `N_ref` samples ⇒ typed refusal + prior passthrough, loud once. Never silently update during warm-up.
5. **Their numbers are not our bars**: 99%/89%/70%/98.6% are their-env vs their-baselines (GRU 30.9% on bAbI is a strawman-sized flat baseline). Our gates are planted fixtures on our substrate vs our own modelless incumbent.
6. **The 1.39 ms figure includes a PyTorch round-trip**; the honest Rust target is the 0.006–0.14 ms pure-edit class.
7. **bAbI "relation-indexed sphere" presumes relation extraction** — a trained extractor would smuggle training into a zero-gradient claim; ours needs an authored deterministic relation vocabulary (topogram/strategyvocab precedent).

## 7. Filed artifacts (this verdict)

- `katgpt-rs/.issues/1288_spherewm_sqrt_belief_zero_contribution_poc.md` — sqrt-bridge + self-normalized readout + zero-contribution fixture battery (proof path: T3 fixtures; falsifier: non-self-normalized negative control; pre-registered gate: T4 bars).
- `riir-ai/.issues/1375_spherewm_zero_grad_edge_surgery_poc.md` — surgery POC (planted-brick rig, idempotence bookkeeping, no-forgetting bit-identity, gated real-boot GOAT cell).
- `riir-train/.plans/772_nextlat_controllability_probe_demand_anchored_retrain.md` — Path 0.5 (probe-first; self-demotes if the probe reads clean; GMM head parked — consumer lane removed).

**PoC status (§3.6):** no head-to-head PoC run this session — the verdict is Gain (no quality-parity claim granted); every "covered/partial" dismissal above carries its signal-diff; the flagship extraction's proof path is pre-registered in Issue 1375, not yet run.
