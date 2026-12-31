# Research 715: Fast-JEPA — Success-Latency Frontier for Latent World-Model Planning

> **Source:** [Fast-JEPA: Advancing the Success–Latency Frontier for Latent World Models](https://arxiv.org/abs/2611.25927) — Yao Zhang, Bin Yu, Shijie Lian, Haishan Liu, Changti Wu, Yu Wu, Kai Chen (Zhongguancun Academy / Wuhan U / DeepCybo), arXiv:2611.25927v1, 2026-11-19. Code MIT: github.com/Sofilyzia/Fast-JEPA (the `geohot0199/JEPA-2.0` copy is a security-audited import — torch.load/hydra `_target_` RCE fixes).
> **Date:** 2026-12-18
> **Status:** DISTILLED — GAIN both tracks; modelless POC filed (riir-ai Issue 1350), training recipe parked in riir-train's WAITING registry (was Issue 749)
> **Related Research:** 360 (AdaJEPA — **the direct cousin: `riir-poc/adajepa_poc.rs::MpcPlanner` ships the recursive-rollout random-sampling MPC this paper replaces**), 498 (LeVLJEPA SIGReg — the paper's own training regularizer; our `gaussianity_probe` distills the same family), 504 (Orthogonal JEPA — factorized predictive states + riir-train Plan 351 NextLat), 138 (LeJEPA/SiGReg — the λreg lineage), 358 (SMWM — same verdict shape), 123 (Latent Functor Runtime — plan-execute-adapt-replan ships), 288 (KARC — the one-step delay-window forecaster, our closest *forecasting* substrate)
> **Related Plans:** riir-train Plan 351 (NextLat, per Research 504) — the dock the training recipe would extend
> **Related Issues:** riir-ai Issue 1350 (modelless POC: proposal-retention CEM + direct composed terminal vs the recursive MpcPlanner), riir-train Issue 749 (anchored multi-horizon supervision recipe — consumer-gated)
> **Classification:** Public (katgpt-rs note; both filed siblings private)

---

## TL;DR

Fast-JEPA reorganizes **where predictive queries are spent** during action-sequence search: intermediate anchored predictions are used ONLY to construct a goal-directed proposal (H−1 queries); every COMPLETE candidate is then scored by ONE direct terminal query `‖Q_ψ(z_t, A, H) − z_g‖²` from the observed anchor — never chaining predicted states back through the world model during comparison. Compute drops from `O(NIHW)` to `O((H+NI)·W)` (paper Eq 10) with NO success loss (96.33% direct vs 96.08% recursive at ~2× lower scoring latency), and the proposal-centered CEM reserves two slots (proposal + best-so-far) so refinement provably cannot regress the predicted incumbent. Result: 96.50% avg SR at 10.88 ms — 2.41× faster than INTACT at higher SR. DynaGoal adds Shift/Deadline/Delay protocols measuring planning under changing conditions, joint time budgets, and stale-plan response delays.

**Distilled for katgpt-rs (modelless, search-discipline):**
Three transferable laws, no training required:
1. **Construct/score asymmetry** — intermediate predictions buy action *construction*; candidate *comparison* needs only the terminal objective. Query structure should follow information need. Corroborates shipping shapes: `fix_verify` compile-gates complete fix candidates (terminal objective, no edit-sequence simulation); `chance_puct` reads leaf value instead of rollouts (tree form); ESC cheap lane scores complete candidates.
2. **Retained-incumbent refinement** — CEM slots for proposal + best-so-far make refinement a monotone improvement over the predicted incumbent. Corroborates ESC's "decline keeps the modelless answer" and `adoption_gate` Keep-refuses.
3. **Latency-budget envelope eval** — `E(b) = max{ success(c) : c ∈ C, mean_latency(c) ≤ b }` over a config sweep, feasibility-gated, no interpolation — a report-only honest-metrics table format for any (latency, quality) bench (league scoreboard, reflex harness, ESC arming evidence). **Backlog note — not routed** (no consumer has asked; no falsifier — an issue would be filed-but-not-routed); adopt when a harness publish-path change touches the bench tables.

**Not extracted modellessly:** the anchored k-horizon *learned* predictor (Eq 2/7) — action-conditioned multi-horizon prediction from a shared observed anchor is a supervision-shape innovation; no modelless analog exists (our forecasters are one-step: KARC delay-window; NextLat trained one-step). Training recipe → Path 0.5 (§6).

---

## 1. Paper Core Findings

| # | Finding | Numbers |
|---|---|---|
| 1 | Direct terminal scoring ≥ recursive rollout scoring under a terminal goal objective | 96.33% @ 10.78 ms vs 96.08% @ 20.54 ms; scoring time 2.32 ms vs 11.16 ms — **recursion doubles cost for zero gain** |
| 2 | The proposal is the load-bearing component | w/o proposal: 68.17% (broad random search fails at matched budget); proposal-only: 93.83% @ 5.53 ms; full: 96.33% @ 10.78 ms |
| 3 | Anchored outcome query (anti-drift law) | `Q_ψ(z_t, A, k) = W_ψ(z_t, A:k)` — every query predicts from the **observed** anchor with accumulated actions; the predicted state ẑ_k is never substituted as an anchor. Compounding drift becomes a fixed per-query error |
| 4 | Compute law | `C_rollout = (NI+1)·H·W` → `C_fast = HG + (H+NI)·W`: per-candidate cost decouples from horizon H |
| 5 | Retained-slot CEM | 2 of N slots always hold Ā (proposal) and best-so-far → refinement cannot worsen predicted goal cost (realized success not guaranteed — honest caveat kept) |
| 6 | Frontier result | 96.50% @ 10.88 ms vs INTACT 95.58% @ 26.19 ms (2.41×); INTACT Guarded A 96.33% @ 127.09 ms. H=5×5 action chunks, L=25 feedback, CEM N=64/I=2/K=8, σ0=0.25 |
| 7 | DynaGoal protocols | Shift (changing goals/geometry) 73.83% vs INTACT 56.25%; Deadline (joint plan+execute budget) 87.67% vs 75.33%; Delay 0/300/500/800 ms — degraded feedback interacts with the control condition, not a uniform penalty |
| 8 | Training cost | 5.95 GPU-h (cheaper than INTACT's 6.67): ViT-Tiny + 192-d latents, joint `L = L_wm + 0.02·L_SiGReg + L_act`, anchored multi-horizon WM supervision (Eq 7) + dual-condition (next/end) action head (Eq 8–9), BF16, 1 epoch, AdamW 5e-4 |

## 2. Path 0 Decomposition (component → coverage → extraction)

| Component | Coverage (analog ships?) | Extraction (modelless?) | Verdict |
|---|---|---|---|
| Anchored k-horizon action-conditioned predictor (Eq 2/7) | **NO** — KARC (`karc.rs`) forecasts ONE observation step from a delay window `[u_t..u_{t−K+1}]` (no action conditioning, no horizon-k head); NextLat (riir-train, per Research 504) is a trained one-step monolithic predictor; nothing predicts horizon-k from (z_t, A:k) | The *supervision shape* is training-only. The *discipline* (never anchor on a predicted state when the observed anchor + accumulated actions can be queried) is modelless guidance — latent_raw.md's bridge law in search form | Training half → riir-train Issue 749; discipline recorded |
| Direct terminal scoring of complete candidates | **PARTIAL** — `fix_verify` compile-gates complete fix candidates (terminal objective, no edit-path simulation); `chance_puct` (`katgpt-core/chance_puct.rs`) backs up leaf *value* with no rollouts but still walks the tree; **`riir-poc/adajepa_poc.rs::MpcPlanner` ships the RECURSIVE arm** (H chained `model.predict` calls per sampled chunk, cost = Σ‖z_end−goal‖²) | The search *shape* is modelless: score complete candidates with one batched terminal query under the terminal objective. ⚠ On the POC's LINEAR world model the composed terminal `z_t + R·Σa` is EXACTLY the chained prediction (float order aside) — the POC therefore proves the **cost half only** (fewer model calls per candidate); the accuracy-under-drift half needs a learned model with real prediction error and is carried by riir-train Issue 749's G1 gate | **riir-ai Issue 1350** (defend-wrong PoC, cost half) + **riir-train Issue 749** G1 (accuracy half) |
| Proposal-centered CEM with retained slots | **NO** — MpcPlanner samples uniformly, no proposal, no elite retention; iCEM-class warm-starting is published prior art, not shipped here | YES — pure search mechanics: candidate distribution centered on a goal-directed proposal, incumbent slots retained every round, refinement never regresses the predicted incumbent | **riir-ai Issue 1350** (same PoC) |
| Construct/score asymmetry (query-by-information-need) | **Structural corroboration** — drafter→pruner split, ESC construct-leg vs score-leg, fix_verify terminal gate | Design law; recorded | Note only |
| Latency-budget envelope E(b) (paper Fig 5b / Eq 13 semantics) | **NO** — `TrdConfig.latency_budget` (Plan 049 TRDraft) is a PER-RUN skip guard, not a sweep envelope; league/score-bench tables list per-config cells, no best-quality-within-budget envelope | YES — report-only post-processing over any (latency, quality) config sweep; feasibility-gated, no interpolation, curve changes only when a config becomes feasible AND improves | **Backlog note — not routed**: no consumer has asked and it carries no falsifier; an issue would be filed-but-not-routed. Adopt when a harness publish-path change touches `/bench` tables |
| MPC replan / feedback interval L | **YES** — `ReestimationScheduler` plan-execute-adapt-replan (Research 123/360); the game tick IS the feedback interval | Covered | No action |
| DynaGoal Shift/Deadline/Delay protocols | **PARTIAL** — reflex harness has OOD probes (pair-head A/B, held-out rigs); game e2e has vibe gates; no standard delay-sweep (stale-plan-under-advance) or joint-deadline lane | Recorded as candidate e2e/gate shapes | Backlog note; no file (game e2e lanes have their own queue) |

**Reverse-grep (documented gaps):** none fire — no `TODO|FIXME|limitation` in the swept surfaces names rollout-cost or budget-envelope work (checked `riir-poc/adajepa_poc.rs`, `chance_puct.rs`, `compounding.rs`, TRDraft bench 049).

## 3. Fusion Map (per-family rows — §5 reviewer hook)

| Family | Surface greps run | Verdict |
|---|---|---|
| **refine** | `fix_verify` compile-gate (AGENTS.md §"cargo refine fix IS a real fix"); `TrdConfig.latency_budget` (bench 049); drafter→pruner split | **Corroboration.** The fixer lane already embodies the winning side: complete fix candidates are scored by ONE compile gate (terminal objective), never by simulating the edit sequence. The envelope convention could ride score-bench strata later; not filed (the surface has its own queue). |
| **rethink** | ESC planes (`escalating_backend.rs`, rate guard, issue-046 escalation-latency bar — per AGENTS.md, live-state per its own board); ESC "StoodByModelless" decline contract | **Corroboration + eval-shape note.** DynaGoal-Deadline formalizes "joint planning+execution budget" — the rate guard + escalation-latency measurement already own the axis. The envelope E(b) is a candidate *arming-evidence format* for composed postures. The Delay protocol is the served reality of a hosted think leg (world advances while the plan is in flight). No new enforcement surface — the ESC gate is exact/stationary, so no dynamics signal is proposed here (the §4a stationary-surface law). |
| **instinct** | `EscalateSpec` grammar, arena heads, tier law | **Corroboration.** The paper's proposal-only mode (93.83% @ 5.53 ms) vs full (96.33% @ 10.78 ms) is the Plasma→Hot shape: a low-cost mode that stays useful, refinement as the upgrade — the serve-tier structure already shipped. |
| **reflex** | harness (`harness/`, corpus-cap + `--cal-select-cap` levers), `/bench` tables, G2 ≤1 ms decision bar | **Backlog note — not routed.** Harness sweeps already emit (latency, accuracy) config points and the envelope E(b) is a trivial max-over-feasible-set post-processing, but no consumer has asked for it and it has no falsifier — an issue would be filed-but-not-routed (verdict round 1). Adopt when a harness publish-path change touches `/bench` tables. |
| **game runtime (riir-ai and downstream clients)** | `riir-poc/adajepa_poc.rs` (read), two-brain stale-belief law (`SpatialBelief`, visible_radius gate), `adoption_gate` Keep-refuses | **Corroboration + POC.** The anchored-prediction discipline is the two-brain law in search form: never plan on the plan's own predictions when a fresh observation exists (think-brain re-observes within `visible_radius`; stale beliefs fade by `sigmoid(−λ·Δt)`). The retained-incumbent law matches ESC/adoption_gate. The concrete new work is the POC (Issue 1350) — no production hero-lane change (the game hero executor doctrine is golfktp-owned; a world-model planner would need a GOLF consult first). |
| **riir-train** | NextLat (`loss_nextlat.rs` per Research 504), Plan 351 | **Deferred recipe (consumer-gated).** §6. |

## 4. Novelty Gate (honest — **GAIN, not Super-GOAT**)

Pinned claim before searching (§1.5 precondition): *"Proposal-centered candidate refinement with retained incumbent slots plus terminal-objective direct scoring — as a modelless search-discipline upgrade to riir-poc's recursive-rollout MpcPlanner — PLUS a report-only latency-budget envelope eval convention for the decision-family bench surfaces, distinguished from iCEM/POPLIN-class prior art by the construct/score asymmetry analysis and from per-run budget guards (TRDraft `latency_budget`) by sweep-envelope semantics."*

1. **No prior art?** NO for the search mechanism — the paper itself is published prior art (2026-11-19); its own related work carries the component lineage: iCEM (warm-started CEM), POPLIN (policy-prior planning), INTACT (reference-guided search), GC-IDM (amortized planning). The envelope eval has external prior art in spirit (Pareto/frontier evaluation is standard; the paper's Fig 5b is one formalization). Internal sweep: JEPA-family notes 138/358/360/498/504 cover the representation-learning side — **this is the first PLANNING-side JEPA distillation** (Fast-JEPA is a search reorganization, not a representation method), but the modelless mechanisms are corroboration-grade, not new.
2. **New behavior class?** No — better numbers on an existing capability class (planning at lower latency); the envelope is a new *measurement axis*, eval-protocol class.
3. **Product selling point?** No — "our search retains the incumbent and scores terminals directly" is not a differentiating product claim; our product claims live in NPC cognition/decision serving.
4. **Force multiplier?** Moderate — the design laws connect ≥2 surfaces (POC planner, ESC, fixer), but as guidance, not as a shipped primitive.

**Verdict: GAIN (both tracks, one verdict per track — neither cascades).** Track A files: riir-ai Issue 1350 (POC). Track B: riir-train Issue 749 (consumer-gated recipe). Note-only records: design laws + DynaGoal backlog shapes; the envelope convention is a backlog note (not routed, no file).

## 5. Verdict + MOAT gate

- **katgpt-rs:** this note (public distillation). No katgpt-core primitive — the envelope is a table convention (over-engineering as a crate); the search laws are guidance. MOAT: OK.
- **riir-ai:** POC Issue 1350 in the defend-wrong PoC crate (its charter: three-arm head-to-head). MOAT: OK — no production gameplay change.
- **riir-train:** Issue 749, consumer-gated, re-arm triggers named. MOAT: OK.
- **reflex/rethink/instinct:** corroboration rows above; no files (nothing to implement there this session).

## 6. Path 0.5 — Training Recipe (riir-train, consumer-gated)

The training loop is genuinely gradient-descent (no modelless decomposition of the *learned* predictor), but it is **applicable in form**: it extends riir-train's NextLat lane (per Research 504) with two loss-shape changes:

1. **Anchored multi-horizon supervision** (Eq 7): `L_wm = E[ (1/H d_z) Σ_k ‖Q(z_0, A:k) − z_k‖² ]` — supervise EVERY horizon k from the shared observed anchor z_0 with the accumulated action prefix, targets carrying gradients. This is what makes one-query terminal prediction trustworthy at H without chaining.
2. **Dual-condition action head** (Eq 8–9): one conditional Gaussian trained against BOTH the next-state condition `(z_k, z_{k+1}−z_k, a_{k−1})` and the end-point condition `(z_k, sg(z_end)−z_k, a_{k−1})`, λ = (0.10, 0.05).

**Recipe:** ViT-class encoder + 192-d latents, joint `L = L_wm + 0.02·L_SiGReg + L_act` (SiGReg = our Research 138/498 lineage), BF16, 1 epoch, AdamW 5e-4 / wd 1e-3. Paper cost: 5.95 GPU-h for four tasks; a NextLat-scale toy experiment is well under 1 GPU-h (4090-class).

**GOAT gate (pre-registered, for whenever this re-arms):** anchored-direct horizon-H prediction NRMSE ≤ recursive-chained prediction NRMSE at matched parameter count on the riir-train harness (the `karc_deployed_shape_quality` measurement-shape precedent), + the drift census (recursive error growth vs anchored flat).

**Why deferred (not a Plan):** the trained predictor has NO runtime consumer in the stack today — our forecast consumers are per-tick one-step (KARC, 500 ns/call bar), and a game-NPC world-model planner would reshape the hero execution lane (golfktp-owned; owner + GOLF consult required). The measured-L4 track-priority law applies: a cheap training run with no production consumer loses to the modelless path. **Re-arm triggers (either):** (a) a game-runtime latent world-model consumer exists (hero/monster action-sequence planner approved through GOLF), or (b) riir-train wants the anchored-supervision arm for NextLat's own quality lane (the Plan 351 collapse-prevention lineage). Filed as **riir-train Issue 749** so the recipe is not lost.

## References

- Fast-JEPA: arXiv:2611.25927 (2026-11-19), MIT code. Repo audited copy: geohot0199/JEPA-2.0 (security fixes: `weights_only=True` torch.load, hydra `_target_` allowlist, non-root container).
- Filed follow-ups: **riir-ai Issue 1350** (modelless POC: proposal-retention CEM + direct composed terminal vs the recursive MpcPlanner — cost half + retention half; accuracy-under-drift explicitly out of its scope) and **riir-train Issue 749** (anchored multi-horizon supervision recipe, consumer-gated — carries the accuracy-under-drift half via its G1 gate).
- Internal: `riir-ai/crates/riir-poc/src/adajepa_poc.rs` (MpcPlanner, recursive arm); `katgpt-rs/crates/katgpt-core/src/chance_puct.rs` (leaf-value, no rollouts); `katgpt-rs/crates/katgpt-core/src/compounding.rs` (rollout error budgets — the cost side Fast-JEPA avoids by not rolling out); bench 049 TRDraft (`latency_budget` per-run skip); Research 123 (plan-execute-adapt-replan ships); Research 288 (KARC one-step forecaster); Research 138/498 (SiGReg lineage); Research 504 + riir-train Plan 351 (NextLat trained latent world model).

### Frozen PointMass replay

[riir-ai Bench 1323](../../riir-ai/.benchmarks/1323_fastjepa_retained_planning.md)
(`a499b6f7a`, record `912192560`) passes F1 in debug and release. At masses
0.4, 0.7, 1.5 and 2.5 the retained planner succeeded on 425, 600,
600 and 600 of 600 paired episodes respectively. Random search
succeeded on 262, 402, 358 and 221. The proposal alone matched every
retained success and failure. F1b clears the −1 pp noninferiority
margin (approximate lower bound −0.64 pp per mass) with no observed
gain from refinement. F2 failed in release. Direct scoring used 32 versus 128
model calls but won only 2/24 timing pairs (median direct/random
1.03223). Keep the control. riir-ai Issue 1350 closed in `f9322ca22`.
