# SymbioteAI / CORTEX Paper XII — The Living Modular Neural Network (research + distill verdict)

**Status:** DISTILLED — delegated verdict AGREE (round 2, gate session `747e0b07-d8f1-4b5e-9425-856b0491cd43`); issues filed riir-train 777, riir-reflex 150.

**Sources (fetched live 2026-12-20; read over the wire, no `.raw` clone — structure via the repo root fetch; nothing cloned because the verdict is NO-corpus / Gain-tier, not a mining batch):**

- HF artifact repo: <https://huggingface.co/unifiedenergy11/SymbioteAI> — v3.0, Dec 19 2026; ~148 MB package, 41 `.pt` checkpoints (organs, MPUs, cores, Gen-1 weight deltas); no base-shard duplication.
- Paper XII: <https://jacksonjp0311-gif.github.io/cortex-artificial-cognition/living-modular-intelligence-v3.html>
- Open code: <https://github.com/jacksonjp0311-gif/cortex-artificial-cognition> — MIT at repo root; `cortex_lab/` Python(torch) SDK + HTML/JS studio; 100 stars; v1→v69 release history with SHA-256 "sealed receipts", pre-registered Marchenko–Pastur nulls, Holm corrections, explicit honest-HOLD sections.

Author: James Jackson (@unifiedenergy11), independent researcher; single-workstation hardware (AMD Radeon 8060S laptop class). Nothing peer-reviewed; external reception search (2026-12-20) returned zero results — zero citations, zero coverage. Methodologically self-aware solo research; the "Epistemic Integrity Charter" and non-claim locks are genuine, but every number is self-authored and self-sealed.

## What it claims (Paper XII, five proofs)

1. **Organ 18 metacognition (Proof 9):** a fused selective-prediction head — learned margin + cross-architecture agreement (Transformer-vs-SSM) + mid-layer conflict telemetry + a capability matrix, PLUS hard deterministic verifier overrides (`UNSAT` certificate / sandbox `EXEC_FAIL` → forced abstain). Reported: AUROC 0.9006 on n=455 held-out BBH, ECE −33.8%, 100% honest abstention on n=120 impossible/UNSAT traps vs 47.5% baseline, 100% precision on answered solvables.
2. **Two-timescale shadow consolidation (Proof 10):** waking = base weights strictly frozen (0 b chat KL) behind organ routing; sleep = train shadow LoRA on organ-verified traces + `1.5·KL(P_gen0 ‖ P_shadow)` anchored replay on disjoint general prompts → physically merge `W_{G1} = W_{G0} + (α/r)·B·A` into real `nn.Linear` weights → gate on task gains AND unseen-chat PPL ratio ≤ 1.0 → automatic bit-exact rollback on poison/quality drop (their Law 23). Reported: 7B bare CRUXEval-I 7→38% 1-shot, PPL 7.356→7.322 (0.9955×).
3. **Autonomous organ genesis (Proof 11):** cluster RED failures → synthesize a Python organ → AST + unit-test verify (the "Genesis Crucible"; a buggy 7B draft was REJECT_UNIT_TEST_FAIL'd, escalated to the 55.5B model which passed on attempt 1) → hot-mount at zero retrain.
4. **Working-memory DAGs (Proof 12):** their scaffold composes multi-organ chains with Merkle-verified SHA-256 chains; reported 100% at depth 15 vs monolith 0–1%.
5. **OBP v1.0 peer mesh (Proof 13):** signed <1 MB organ cartridges over HTTP; HMAC + SHA-256 audit chains; Law 21 deficit-directionality (no weaker-teacher downgrades), Law 22 KL-bleed rollback; reported 10/10 Byzantine attacks blocked in a 4-node loopback mesh.

## Honesty caveats (weigh before citing ANY of their numbers)

- **Small-n self-authored panels:** CRUXEval-I subsets n=60 (+31 pp ≈ 19 questions), traps n=120, selective prediction n=455; single machine; self-sealed receipts; zero external citations or replication.
- **The Proof-12 comparison is structurally rigged:** the "system" decomposes 15-hop chains across deterministic organs while the "monoliths" answer in-context tool-less — the scaffold does the reasoning, the LLM is called at the leaves. 100% vs 1% is a capability-of-the-scaffold result, not a model result.
- **"Qwen4-55.5B" naming unverified by me** (the repo README consistently references Qwen4-35B-A3B / Qwen3.6 / Qwen3.8 — plausibly real late-2026 models, but the numbers citing them are unreproduced here).
- **Their own verifiability boundary (Paper XII §6) is the useful lock:** genesis + consolidation operate only where a deterministic verifier provides ground truth; open-ended domains stay human-guided. Keep that boundary in any adoption.

## Extraction table (every dismissal carries its grep; two deltas survive)

| SymbioteAI mechanism | Closest fleet cousin | Signal-diff verdict |
|---|---|---|
| Organ verify-then-mount (AST + unit-test crucible, reject-on-fail) | sec corpus verify-before-mount family: untrusted-download verify-then-atomic-install (B345), cache-hit-verifies (B483), slot-token (B439); seal-land landing gates; cargo-refine compile gate | **COVERED (shape)** — grep `verify_then\|atomic_install\|untrusted_download\|cache_hit_verifies\|quarantine` over riir-refine/src → 8 entries files (entries_02/03/04/07/09/15/16/18) |
| Organ 18 fused abstention (4 latent signals + deterministic verifier overrides) | reflex `AbstainCause { Answered, ScoreGate, DistanceGate, GrammarInvalid, DensityGate }` (`src/engine.rs:958`, Issue-060 closed `#[repr(u8)]` taxonomy) + `CorpusDistanceGate` + `SigmoidGateCalibrator` + the conformal floor; rethink ESC Voi/rho/audit | **DELTA SURVIVES** — every cause we ship is distributional/grammatical; NO cause consumes a deterministic checker certificate; cross-lane disagreement also absent → riir-reflex issue 150 |
| Cross-architecture agreement as an abstention signal | (same surfaces) | folded into issue 150 |
| Two-timescale KL-anchored consolidation | riir-train issue 734 (replay-KL anchor + A-GEM guardrails, landed `1a0e7a9ad`, Bench 758, pair holds); plan 090 ASFT (Done); plan 470 SST continual refit (Phase 1 landed `4864edb40`, Phases 2–3 open) | **ANCHOR HALF = LINEAGE, NOT NOVELTY**; the residual three (base-weight generation merge, held-out-PPL ≤ 1.0 gate, bit-exact poison rollback) → riir-train issue 777 |
| Genesis crucible loop (cluster failures → author → verify → mount, escalate on fail) | riir-refine corpus-gap → mining → authoring loop; `steer_retry`/`hosted_expert` escalation; calibration-gate preregistration; seal-land gates | **COVERED (procedure)** — no new skill; Axis-4 amend-first yields nothing |
| OBP mesh Laws 21/22/23 (deficit-directionality, KL-bleed rollback, bit-exact restore) | `adoption_gate` retention windows (refine); `tier_guard` Lemma-4.2 (refine); vessel A2 monotonic apply (instinct/reflex) | **COVERED (corroboration)** |
| Working-memory DAG composition | decision-ladder composition; scenelab runner; ESC lane maps | **COVERED (corroboration; rigged comparison — see caveats)** |

## Per-family fusion map (greps actually run this session; the artifact requirement)

- **refine:** `cartridge|byzantine|hot.mount` over `src/` → 1 unrelated hit (b539_sec_fixtures.rs — InVeil quorum fixture naming); verify-family grep → 8 entries files. Verdict: corpus covered, genesis-loop procedure covered by standing skills; not-transferable (Python+JS research code, zero Rust-shaped fix-space). **Distill: NO corpus, yield 0 rules; procedure NO (all triggers claimed); product-coverage none.**
- **rethink:** `EscExpectation|abstain` over `src/` → decstat abstain counting (`decstat.rs:102-234`); ESC Voi readout / rho predicate / audit latch per AGENTS. Verdict: the fusion carrier is the reflex issue; ESC's exact-gate discipline respected — verifier certificates are exact per-decision inputs, not dynamics signals (the §4a stationary-surface test passes by construction).
- **instinct:** `EscalateSpec` (`arsenal.rs:134`) — verdict: the grammar is the natural home if the abstain-cause vocabulary widens; named in issue 150.
- **reflex:** `AbstainCause` (`engine.rs:958`; five variants, all distributional; closed taxonomy with documented reserved-key wire shape) — verdict: fusion item #1 lands here (issue 150).
- **riir-train** — the round-1 miss, disclosed: the founding grep scoped the LoRA corpus + the freeze/thaw law and MISSED the KL-anchor lineage; caught by verdict review round 1. Widened grep `kl.anchor|kl_anchor` over riir-train `.issues/.plans/src` → issues 563, 734 + plans 090, 150, 259, 505. Verdict: anchor half = lineage (734/090/470); residual three = issue 777. Next distiller starts here, not at "LoRA corpus".

## The freeze/thaw verdict (recorded, delegated — round 2; no owner park)

Merging trained deltas into a training checkpoint is riir-train scope — riir-train IS the training repo. The freeze/thaw law binds SERVING surfaces. A consolidated base ships as a NEW frozen snapshot: versioned, BLAKE3-digested, mounted through freeze/thaw (monotonic apply), never mutated in place on a serving path. The BLAKE3 before/after pin is the enforcement. (Reviewer round 2; the earlier OWNER-GATED label was the gating-law slip this verdict replaces.)

## Revisit triggers

- A fleet lane actually needs a base-weight consolidation generation (plan 470 Phase 2–3 cells, a serving-checkpoint refresh cadence, or 734's consumer scale-ups) → open the proof cell from riir-train's WAITING registry (was Issue 777; bars there).
- A serving lane gains a deterministic checker and wants honest abstention on impossible inputs → open reflex 150 (reserved-key posture specified there).
- SymbioteAI gains external replication or citation (today: zero) → re-weigh their magnitudes; the mechanism verdicts above survive independently of their numbers.
- OBP-style peer capability-cartridge exchange becomes a real product need → re-read Laws 21/22 against adoption_gate/tier_guard; today: corroboration only.

## Verdict-gate provenance

Session `747e0b07-d8f1-4b5e-9425-856b0491cd43`, reviewer claude_code: **round 1 REVISE** (caught the riir-train KL-anchor duplication — 734/090/470 — the founding dedup miss; the OWNER-GATED gating-law slip; the closed-taxonomy wire posture for any new `AbstainCause`) → **round 2 AGREE** with three filing fixes (721 Status line without an owner park; the "off-grammar fall-through to the abstaining engine" wording — no `GrammarInvalid` arm exists in game_heads; the verifier-location constraint — fixtures are mint inputs, never in the serve binary) → **round 3 confirmed the closing**. Every reviewer fact coordinator-verified at source this session: issue 734 Status row + commit `1a0e7a9ad` in git log; plans 090/470 Status lines; `engine.rs:940-966`; `game_heads.rs:51-53, 68-82, 1055-1065`; `tests/game_heads_serve.rs:335`. Highwaters re-read at write (katgpt-rs/.research 720→721; riir-train/.issues 776→777; riir-reflex/.issues 149→150); dual-allocation gates clean in all three repos (0/0/0 each).

Session: zed@m3, 2026-12-20.
