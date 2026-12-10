# LoopUno — Looped-Host Lossless Drafter (Uno × Nanbeige4.2-3B) Validation Distill

**Status:** GAIN — follow-up validation of the already-distilled Uno mechanism (Research 533 / riir-train Plan 376). Plan 376 amended in the same family (effective-step grid, budget ladder, self-generated-data arm, vehicle re-point per the owner model-scope law). No new moat claim: the looped×drafting cell is doubly published (LoopUno trained-drafter; LoopSpec training-free). Update 2026-10-31: the target-conditioned pipelining cell (this table's empty row) is now occupied + distilled — Research 641 (JetSpec++, arXiv:2610.19792: hidden-state-prediction foresight adapter + top-B speculation cache + conformal threshold; recipe amendments landed in Plan 376).

- **Sources:** page `fengsxy.github.io/LoopUno` (Yu, UC Riverside; Xiong, Georgia Tech; Oct 2026 — **no arXiv of its own**); HF `liddlefish/LoopUno-Nanbeige4.2-3B` (step60 + step240 adapter folders); repo `github.com/fengsxy/LoopUno` @ `bfdbf456000520d67861c7e4b9eee18a8ce66bb8` (Apache-2.0, shallow-cloned to `.raw/LoopUno`, removed at landing — page/card claims re-verified at this pin: `training/losses.py` TV loss, `loopuno/deepspeed_zero0.json`, `loopuno/curriculum_b8_60.yaml`, `nanbeige/build_uno_model.py` two-loop builder; `modeling.py` read deferred to the Phase-1 porting-oracle task in Plan 376).
- **Base paper:** arXiv:2609.04010 (Research 533, pin `46fbdb66`). **Base model:** Nanbeige4.2-3B (arXiv:2607.22083) — 22 layers × 2 loops.

## TL;DR

LoopUno replicates Uno's recipe on a **looped** host and measures what our plan left as estimates: (a) the looped host makes draft rows nearly free (8-row draft = 1.15× an AR step with CUDA graphs, 1.29× measured e2e, 1.66× without graphs) because small-batch decode is weight-read bound; (b) the training-cost curve is steep then flat — TPF 1.62 at 8M tokens/14 min → 2.04 at 31M/52 min → 2.18 at 126M/3.5 h, plateau ≈ 2.2; (c) **agentic outputs draft better than free-form math** (BFCL TPF 2.34 > gsm8k 2.04 > SWE replay 2.06 e2e 1.98×/1.47×/1.58×) from math-only training data; (d) lossless holds (accuracy unchanged within noise). The plateau is diagnosed: foreign model-written data scored against the base's own continuations caps per-position acceptance at ≈ 0.54 (vs Qwen3-8B Uno's 0.64 at 14.7B tokens); the named fix is training on the model's **own self-generated responses**. For us this is validation evidence + cost-calibration for Plan 376, not a new mechanism.

## The deltas (distilled — what 533 does not carry)

1. **Looped-host economics.** Nanbeige4.2-3B reads its 22 shared layers twice per token (≈ 6.3B weight reads/step, Qwen3-8B-class step cost at 3B params). Drafting 8 rows costs 1.15× one row (graphs) — so the model's own weight-read floor, not compute, sets the draft price. Loop count is a serving knob (their named future work: draft with one loop, halving draft cost at some acceptance loss — lossless verify untouched).
2. **The one-hour cost curve.** 60 steps × 0.52M tokens = 31M tokens → TPF 2.04 (e2e 1.47× gsm8k). Most of the 60-step gain arrives by step 16 (8M tokens: TPF 1.62, e2e already 1.13×). lr 1e-4 constant (3 warmup steps) reaches in 52 min what the official lr 1e-5 needs ~4 h for — an ~4.6× token-efficiency ratio. α/r = 2048/128 = **16 at ~0.13 epochs** — the aggressive effective step is the fast arm, not a marginal-resume lever.
3. **Agentic acceptance ranking.** Trained on OpenThoughts3 only: BFCL TPF 2.34 (1.98× e2e) **>** gsm8k 2.04 (1.47×) — tool calls are highly structured, so the drafter guesses them more often. SWE-agent trajectory replay 2.06 (1.58×). Accuracy unchanged everywhere (lossless verify: AR 96.0% gsm8k / 87.2% BFCL; Uno within sampling noise).
4. **Plateau + named fix.** Per-position acceptance ≈ 0.54 ceiling on foreign data ("the training data was written by other models, while the drafter is scored against Nanbeige's own continuations") vs 0.64 for Qwen3-8B Uno at 14.7B tokens. Fix to test: train on the base model's self-generated responses.
5. **ZeRO-0 through shared loops** — LoRA grads accumulate across both loop iterations (accumulate, never overwrite — the classic weight-tied-training port bug their fork patches).

## §4 prior-art landscape (the looped × drafting cell)

| Cell | Occupant | Verdict for us |
|---|---|---|
| Looped host, **training-free** drafter | **LoopSpec** (arXiv:2609.17184, Cho/Cui/Kim/Han, 2026-09-15): drafts from early recurrent states, pipelined, selective second proposal from deeper depth, closed-form optimal proposal depths, lossless greedy+sampling, up to 6.83× | Published prior art for the training-free looped cell; a Shape-B-class proposal source if a looped host ever joins the fleet |
| Looped host, **trained** drafter | **LoopUno** (this note) — diffusion-LoRA drafter per Uno | The recipe's second-host validation + cost constants |
| Looped drafting stages (adaptive) | DLoop (HF papers listing): adaptively performs multiple drafting stages before verification | Landscape only |
| Base cell (non-looped, adapter drafter) | Uno 2609.04010 (Research 533) + landscape therein (DFlash, EAGLE-3, DVI, LK losses) | Already distilled |

**Empty after these:** nothing claims our fusion — the league-model drafter *evaluation instrument* (probe-TV speedup predictor + header cost model + bit-identity protocol) and quantized-teacher drafter training on our own served weights. Our claims stay engineering/consumption (GOAT-shaped), never novelty.

## Path 0 / track deltas (each row ends in exactly one disposition)

| LoopUno delta | Track | Disposition |
|---|---|---|
| 1−TV acceptance law confirmed at second host (predicted E[A] = 1 + Σ(1−p)^j = 2.16 at p=0.54, b=8 vs measured TPF 2.04–2.2) | modelless | **Extract** — probe-TV pre-training speedup predictor; gate rides Plan 376 G0 harness (`G0.5` amendment) |
| Weight-read-bound host cost model (draft-row price from GGUF header + context; KV-share crossover earlier on quantized hosts) | modelless | **Extract** — header-derived `c_iter(b, ctx)` scorer; rides 376 Phase-3 wall table |
| Bit-identity lossless protocol (drafter-on ≡ drafter-off transcripts at same seed) | modelless | Already in 376 (G0/G2 lossless gates); wording sharpened with graphs-ON requirement |
| Acceptance telemetry → per-cluster routing/collapse detector | modelless (self-adaptive) | **Record** — serving-side follow-up gated on Phase-3 promotion; not filed now |
| Workload-class acceptance rank (structured > free-form) | modelless | **Extract** as prior — league row schema: acceptance per workload class; Spearman check in G0.5 |
| CUDA-graph block-draft sensitivity (1.66×→1.15×) | modelless | **Extract** — requirement statement + G2(ii) wording in 376; our `RIIR_PREFILL_CUDA_GRAPHS` lane is the consumer |
| 1-loop draft toggle | modelless | **Record** — no loop-counted host in our fleet; future-work line in 376 Shape B |
| Corpus-naturalness probe (teacher-forced top-1 agreement as drafter-TV-ceiling proxy) | modelless | **Extract** — cheap pre-fit data gate, rides 376 self-data arm |
| lr×α/r effective-step, budget ladder, rung cap, self-data arm, chat-mix demotion, ZeRO-0 grad-accum oracle | model-based | **Plan** — 376 amendments (dated section, this family) |
| Nanbeige4.2 adapter consumption as second G0 checkpoint | either | **Discard** — auditable: needs a non-fleet arch loader (multi-day port) to reproduce a 3B curve already published; free calibration numbers banked from the page. Re-open trigger: a qwen-family external adapter appears (+1–2 GPU-h replication cell) |
| LoopSpec training-free looped drafting | modelless | **Record** — no looped host in fleet; cited in 376 Shape B notes |

Caveats pinned (advocate honesty): the 1−TV law is exact for the **sampled** lossless rule — greedy verification's acceptance is argmax-agreement, a different exact functional; gates must name which rule. `p` is prefix-conditional; teacher-forced probe-TV approximates it — the ±10% identity gate validates the approximation. The e2e ≈ TPF/c_iter decomposition fits their numbers at 1.18–1.39× c_iter (band explained by context-length KV share); fused-vs-two-pass iteration accounting is our inference — gates measure the identity, not the mechanism. All LoopUno numbers: one 3B host, 200 problems/point (±10%), simplified AST checker, replay-not-closed-loop agentic.

## Verdicts (§1.5 per track; four-question gate)

**Training track: GAIN → Plan 376 amended.** Nine deltas examined; seven adopted (effective-step grid; Phase-2 8M→31M ladder; Phase-3 rung cap with measured continue-trigger; self-generated-data arm gated 2B→27B; chat-mix demoted to gate-conditional; LoopUno repo as Phase-1 porting oracle; graph-captured fixed-shape draft requirement + G2 wording), one rejected (Nanbeige adapter consumption), one weak note (InfiLoop cross-ref — different loop axis: 626/465's loop is a test-time aggregation recurrence, not depth-looped decode). **Compliance fix rode along:** 376's Phase-2 vehicle `gemma-2-2b-it-f16.gguf` predated the owner's 2026-10-26 model-scope law (no new gemma-2-2b execution cells) — re-pointed to a small-qwen vehicle at Phase-2 start.

**Modelless track: GAIN → recorded here; load-bearing items gated inside 376.** The drafter-evaluation instrument (probe-TV predictor + host cost model + bit-identity protocol) is the lever: it converts drafter choice into a **pure perf axis** — quality is fixed by lossless verify, so gates are speed-only. Not Super-GOAT: (1) prior art exists — the mechanism cell is doubly published (Uno/LoopUno/LoopSpec) and internally distilled (533); (2) no new behavior class for the stack — consumption of a published protocol; (3) selling point is league wall re-arithmetic, an engineering claim; (4) force multiplier yes, but the tier ceiling here is GOAT-engineering via 376, which is where it lives.

## Game-context reframe (mandatory step 4)

The serving path IS the game cognition path: riir-router/riir-gpu serves NPC cognition at 20 Hz; lossless verify means zero cognition-distribution risk — a drafter can only change speed, never behavior (the strongest possible posture for a 20 Hz consumer). The agentic-acceptance finding maps to our workload: tool-call-shaped cognition rollouts (function-calling-class outputs) draft better than free-form — our serving mix is exactly the favored class. RL-freeze finding unchanged from 533 (applies to game-behavior GRPO rollouts).

## Consumer-context reframe (mandatory step 4b — priority ladder)

- **#3 inference-perf league — the primary consumer.** The wall arithmetic re-priced with measured constants: our Shape-A self-draft pays ~2 full weight passes/cycle ⇒ break-even ≈ TPF 2.0 — *at* LoopUno's foreign-data plateau, zero margin; foreign-data linear mode ⇒ mean-len ≈ 2.0–2.2 ⇒ ~2× decode ⇒ **below the ≥4.0 mean-len / ≥100 tok/s wall by construction**. Two consequences: the self-generated-data arm is the named route to the wall (not garnish), and Shape B (cheap proposal source, cycle ≈ 40 ms, break-even ≈ 1.3×) is the quantitatively favored first funding target — the 1.29×/1.15×/1.66× constants are the argument.
- **#1 game runtime:** transitive via serving (above).
- **#2 healer:** no hot local decode loop — unchanged from 533's honest "no healer surface".
- **#5 training:** hosts the amendments (376).

## Fusion (paper deltas × our stack)

1. **Drafter compiler (modelless).** Header math picks the host (`c_iter(b, ctx)` from GGUF weight/KV bytes), probe-TV picks the drafter and block size (predicted E[A] before any training), bit-identity guarantees correctness, acceptance telemetry closes the loop at runtime. The trained LoRA becomes an *optional* upgrade evaluated by the same modelless gates — exactly 376's G0-first structure, now with a predictor gate.
2. **Wall table with measured constants.** Bench-824's 40 ms cycle floor × LoopUno's step-cost band ⇒ the promote/demote tree in 376 Phase-3 G2(vi) gets measured break-evens instead of estimates.
3. **Quantized-teacher nuance.** Our teacher would be the served Q2_0-dequantized forward — the correct target (draft what deployment runs); LoopUno is silent on quantized teachers, so bf16 acceptance priors transfer with a discount — priced by the rung gates, asserted by nobody.

## GOAT / validation protocol

Owned by Plan 376 as amended (G0 + new G0.5 predictor gates → Phase-1 port gates → Phase-2 rung gates with the lr×α/r grid → Phase-3 rung-capped league gates with graphs-ON wording + self-data arm gate). The 376 G-gates carry: τ monotone, τ_chat ≥ 2× modelless, bit-identical greedy stream, determinism, grad-check, wall table with measured break-evens, Δτ(self vs foreign) ≥ +0.1 TPF-class as the 27B self-data funding trigger.

## Priority routing + files

- `katgpt-rs/.research/638_LoopUno_Looped_Host_Lossless_Drafter.md` — this note.
- `riir-train/.plans/376_uno_tv_self_drafter_distillation.md` — amended (LoopUno validation section + in-place vehicle/risks fixes).
- `katgpt-rs/.research/533_Uno_Psi_Spec_Diffusion_Augmented_LLM.md` — one-line follow-up pointer.
- Serving integration stays riir-ai territory (filed at Phase-3 start per 376's own rule); no new issue files this session — the amendments live in the plan they amend.

## Addendum 2026-12-08 — the "draft with one loop" future-work line is now DOUBLY published (Floodgates + LoopD); PASS

Distill of arXiv:2612.03418 "LoopD: Diffusion Drafting for Looped Language Models" (Yang & Liu, 2026-12-02) against this note. Verdict **PASS, both tracks** (verdict session 2dbabf7e, rounds 1–2 AGREE, 2026-12-08): the delta recorded above as LoopUno's named future work — **"draft with one loop, halving draft cost"** (deltas §1; the Path-0 Record row "1-loop draft toggle … future-work line in 376 Shape B") — is now PUBLISHED TWICE, seven days apart.

> **PASS-Redirects (synthesis):** Suleymanzade et al. [arXiv:2611.33896 "Looped Models are Fast Multi-Token Predictors" ("Floodgates", 2026-11-25)] — a LoRA-adapted SINGLE SHALLOW LOOP of the looped target drafts a mask-token block (rank-64 LoRA on attn+FFN, learned mask embedding, slots causal-to-prefix + bidirectional among themselves, adapters active at mask slots only, self-generated training data, frozen verifier, lossless, ≤7.5× across 7 models) — and its Table 4 TRAINED AND MEASURED the first-loop-cache (c_1) drafter variant that LoopD later repurposes as a scheduling enabler.
> **PASS-Redirects (synthesis):** Yang & Liu [arXiv:2612.03418 "LoopD: Diffusion Drafting for Looped Language Models" (2026-12-02)] — Floodgates' drafter + Uno's TV+KL+CE loss (arXiv:2609.04010, Research 533) + LoopAhead's token-tree scheduler with early-exit fallback branches (arXiv:2610.21594, attributed by LoopD itself), recomposed so the draft rides the cross-depth step (drafter reads only the first-loop KV cache — no sequential drafting step); paper-reported 3.88–5.76× on Ouro-1.4B. Scheduler data point for whoever distills LoopAhead properly: LoopD's own ablation — turn-based 2.3–2.8× → pipelined 2.8–4.8× → tree 3.5–5.8×. ⚠ Name collision: a second, unrelated paper is ALSO named "LoopAhead" (arXiv:2611.40037 "Meet the Future Halfway", draft trees) — cite 2610.21594 for the scheduler.

Recording consequences: (1) the §4 trained-drafter cell gains a third occupant — looped×drafting is now TRIPLY published (LoopUno full-depth trained; Floodgates shallow-loop trained; LoopD shallow-loop trained + in-step; LoopSpec training-free) — this note's Status line reads "doubly published" as of ITS date; (2) Plan 376 Shape B's future-work note amended in the same family (pointer to both papers); (3) **no lane opens**: riir-infer 1179/1183 stay PAUSED (delegated verdict d9c2bb28) — LoopD/Floodgates are EVIDENCE for re-open trigger (3)'s class (a published new drafter-architecture family) but the trigger requires a proposal that pre-registers its own stop line, which neither paper files for us; the league target Bonsai-2.5-27B is a time-recurrent GDN hybrid with no per-token loop-depth readout, so the looped-host class does not transfer (riir-infer Research 034's NOT-transferable note stands). League context, evidence kinds distinct: 2DSD's 4.70× greedy geomean on Ouro-1.4B is OUR MEASURED league row (Research 034); LoopD's 3.88–5.76× is PAPER-REPORTED on the same host class — never a direct comparison.

## Addendum 2026-12-10 — LoopMax (the FOURTH trained-drafter occupant; GAIN → riir-infer Research 054)

> **PASS-Redirects (synthesis):** Lu, Chen & Wang [arXiv:2612.11533 "LoopMax: Aggressive Speculative Decoding for Looped Transformers" (NUS, 2026-12-07; code Apache-2.0, haiquanlu/LoopMax; drafters `haiquanlu/{Ouro-1.4B,Ouro-2.6B,Huginn-0125}-LoopMax`)] — the trained-drafter cell's fourth occupant and the family's first FULL-SYSTEM member: a drafter = ONE shallow pass of the target's own frozen backbone (only copied attention projections trained; 402–892M trainable) reading the target's FINAL-loop (R-th) per-layer prefix KV cache, + "speculative verification across recurrent depths": the target's first d loops pre-verify each draft block and gate EXTENSION (k=8 consecutive matches; scheduling-only — full-depth is always the acceptance authority), then loops d+1..R resume from saved depth-d states and verify ALL blocks in ONE full-depth pass. Paper-reported 9.90× greedy / 7.67× sampling mean, τ 16.34 (DFlash 1.85×, LoopSpec 2.82× the speedup). Ablations of record: final-loop cache beats first-loop +18.0–48.4% speedup (the Floodgates c_1-vs-c_R axis confirmed at scale); attention-only drafter beats Attn+LoRA and Full-LoRA — adding FFN LoRA REDUCED speedup (11.10×→10.55×), the lineage's first non-LoRA-vs-LoRA A/B; Huginn drafter 2 core passes optimal; k=8 gate optimal (ungated extension hurts).

Recording consequences: (1) the trained-drafter cell is now QUADRUPLY published (LoopUno full-depth trained; Floodgates shallow-LoRA; LoopD shallow-LoRA + in-step; LoopMax shallow-copied-attention + pre-verify + resume-verify; LoopSpec training-free beside them); (2) **GAIN, not PASS** — the distillation carries new corpus content: the pre-verify extension gate and the multi-block depth-resume verify are unpublished-as-combination (LoopAhead 2610.21594 owns a different extension rule; WaveFront's DtV baseline 2609.23033 owns single-block resume; DLoop 2610.07659 is the non-looped draft-confidence analog) — the full record + the looped-lane intel + the filings live in **riir-infer Research 054**; (3) riir-train Plan 376 amended the same family: Phase-2 dense-attention-copy challenger arm + G0 prior (the LoopMax ablation reorders the Shape B menu — the separate-drafter class it names lost ~2.2×); Issues 702/703 one-liners; (4) **no lane opens**: riir-infer 1179/1183 stay PAUSED (d9c2bb28) — LoopMax is trigger-(3)-class evidence and files no pre-registered proposal for us; the league target Bonsai-2.5-27B is a time-recurrent GDN hybrid (no per-token loop-depth readout, no per-loop KV) — R034's NOT-transferable note stands, and LoopMax's amortization lever presupposes high acceptance (τ 13–21, mean ≈16), exactly what the Bonsai lane lacked (free-run 0/256); (5) the modelless filing is katgpt-rs Issue 1266 (the loop-acceptance census instrument — R034 §3.3's recorded one-liner built out); (6) league context, evidence kinds distinct: 2DSD's 4.70× greedy geomean on Ouro-1.4B is the recorded league context row (Research 034); LoopMax's 8.86× on the same host is PAPER-REPORTED (self-reported H200 numbers) — never a direct comparison.

Session (addendum): zed-m3@m3, epoch 1796918558 · external sweep agent 384b989d + advocates 6b623b40/9982c4e4 · full record: riir-infer Research 054.

Session: zed-m3@m3, epoch 1796732092 · pre-flight agents: internal 984cdaae (10 notes, live-state, vocab greps) + external 28068317 (7 searches; Floodgates full text + LoopUno blog fetched) · paper via r.jina.ai · verdict gate 2dbabf7e (2 rounds AGREE).
