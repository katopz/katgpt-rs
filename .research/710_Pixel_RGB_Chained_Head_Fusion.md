# Research 710 — Pixel RGB byte-stream kernel fusion: the byte-patch engine optimization roadmap

**Status:** DISTILLED — Gain verdict (primitive plan `644_fused_chained_head_primitive.md` + riir-ai issue 1329 filed same session). Verdict session fcd94f68 CLOSED AGREE round 3 of 3 (cap-round AGREE — the verdict of record): round 1 applied (linearity-decomposition fused form, chi-square GoF bar, vacuous Byte/BPE gate replaced, T12 scoped staged-path, training arm removed); round 2 applied (pair-indexed K(K−1)/2 tables + typed MAX_TABLE_BYTES bound, MAC-total-equal correction, clone-free staged comparator T2b as G2's honest baseline). Cleared: plan 644 T1; issue 1329 Row 1 gates on plan 644's G2 result. **+ Recall point below (2026-12-15 addendum, verdict session 27d84f44 REVISE applied): the post-distillation ledger — what the pixel lane actually shipped, its two landed consumers, and the prod answer — the section to read when asked "what do we get from pixel".**

## TL;DR

An owner-relayed advisory (Grok, 2026-12-13, not a paper) proposes six optimization directions plus a
depthwise-conv deep-dive for the two public byte-patch ports (`pixel-rs`, `pixel-omni-rs` — the
"text as RGB pixels" byte-level LMs, Proposal 067 Part C's engine candidates). This note decomposes
all seven into mechanisms, grades each against published prior art AND in-workspace substrate, and
routes the survivors:

- **One GOAT-tier primitive survives**: the **fused chained conditional output head** — and the
  exact fused form is the LINEARITY DECOMPOSITION (verdict rounds 1–2): the port's conditioning
  adds are linear (`gh = xn + E_r[r]` straight into `gemm_nt + bias`), so folding `E·Wᵀ` into
  PAIR-indexed tables (`T[c][c'][class] = E_{c'}[class]·W_cᵀ` — K(K−1)/2 of them, 768 KiB at the
  ports' K=3/A=256) reduces the whole chain-rule head to ONE stacked GEMM ((K·A)×h) + sequential
  A-wide gather adds — no clones, no per-stage logit allocations, no h-dim work after the GEMM.
  The MAC total is EQUAL either way (the round-1 "3× MAC cut" retracted in round 2); the fused
  advantages are the one wider sample-independent dispatch (hidden loaded once, no inter-stage
  stall) and the allocation eliminations. Plus a seeded Gumbel-max sample path (exact, kept for
  determinism not speed). Plan 644, gated against a clone-free staged comparator. It is also the
  precondition lever for the workspace's own ANE "fewer, bigger calls" law (idea 5 is
  corroboration, not novelty).
- **Depthwise/ShortConv does NOT need a new primitive — it already ships**: `katgpt-attn::gdn2::short_conv`
  (`ShortConv1D`, causal depthwise, ring buffer, G4 alloc-free, k=4 per Kimi Linear) and riir-infer's
  GDN `conv1d` lanes. The Grok depthwise deep-dive is corroboration + one application experiment
  (RGB-grouped stem ablation on the ports).
- **Ideas 2/4 (GPU ingest shader, persistent execution) are resident-posture levers**, gated on the
  10M-stack Metal-resident engine that Proposal 067 C7 already names — not primitives, and not
  justified at the 150k regime (Metal measured 1.95× SLOWER at per-GEMM dispatch, Bench 1315,
  riir-ai-qualified).
- **Idea 6a (intra-pixel speculative decoding) closes by inspection**: the chain-rule head already
  emits all three conditionals from ONE forward — the parallelism Grok asks for is the architecture.
- **6b (diffusion over pixels) is training-track** → riir-train row. **6c (Hebbian head) reframes**
  to the modelless deterministic-overlay law (freeze/thaw + reader-LoRA shape).

## Provenance

- **Source**: owner-relayed advisory text (Grok, 2026-12-13), transcribed in the session that filed
  this note. No arXiv ID — it is an advisory, not a paper. Every claim below is graded against the
  ports' actual code and published literature, not against the advisory's own numbers.
- **The ports**: `pixel-rs` (upstream Summer110622/Pixel @ `9c9b829`, incl. PR #4 chain-rule head;
  MIT, credited) and `pixel-omni-rs` (upstream PixelOmni @ `1225dbc`). Both zero-dependency Rust,
  NEON GEMM tiles + Accelerate/Metal-MPS optional arms. Records: riir-ai Benches 1313/1314/1315
  (repo-qualified: `riir-ai/.benchmarks/1313_pixel_rgb_byte_bpe_rust_port.md`,
  `1314_pixel_v2_conditional_rgb_rust_port.md`, `1315_pixel_device_arms_record.md` — verified on
  disk this session).
- **Proposal 067 Part C live state** (read this session): tasks A1–C4, C5, D1–D4 OPEN; C1 (wait for
  pixel-omni-rs) functionally discharged — the omni port README shows the completed port with
  gradchecks + 34 passing tests — but C2's freeze banners have NOT landed, so the ports are
  pre-freeze and port-level optimization is still lawful.

## The substrate census (what already ships — the §1 fusion greps)

| surface | file | what it is |
|---|---|---|
| ShortConv | `katgpt-rs/crates/katgpt-attn/src/gdn2/short_conv.rs` | `ShortConv1D` — causal depthwise 1-D conv, per-channel taps `weight[c*k+k']`, ring buffer for single-token decode, zero-alloc hot path (G4), k=4 per Kimi Linear (arXiv:2510.26692 §4/§5.2), Mamba/HGRN/GLA lineage cited in-module |
| GDN conv1d | `riir-infer/src/glm5_kda.rs` (`q_conv1d/k_conv1d/v_conv1d`), `src/bin/si_zero_shot_ppl.rs` (`ssm_conv1d`) | the same mechanism substrate-side in the serving lanes |
| Chain-rule head | `pixel-rs/src/model.rs` (`head(c, x)`: `gemm_nt` 256×h + bias per channel; R on the final hidden, G on `gh = xn.clone() + emb[r]`, B on `bh = gh.clone() + emb[g]`) | three separate GEMM dispatches + **two full `[m*h]` hidden-state clones per forward** + three separate `softmax_row` passes in CE |
| Pixel benches | riir-ai 1313/1314/1315 | port reproduces upstream quality; Accelerate 2.18× over NEON; Metal 1.95× slower (commit-and-wait per GEMM); ANE 8.40× slower (per-GEMM dispatch + fp16 packing at tiny shapes) |
| ANE corpus laws | riir-refine ane domain (`ane-prediction-gap-fewer-bigger-calls`, `one-program-many-functions-accelerator-service-memory`, cold-wake ~260 ms rows) | "fewer, bigger calls" is a DISTILLED workspace law — idea 5 restates it |
| Spec decode | katgpt-rs `.research/316_DSpark_*` (confidence-scheduled spec decoding), `.research/634_FlashMap_*`; riir-train plan 439/639's MTP `mtp_draft_block` lane | the spec-decode stack slot exists; token-level |
| Batch sharding | pixel-omni-rs commit `282fb13` A/B record | shipped: score 1.57×, train 1.40–1.49× (NEON), 1.76–1.80× (Accelerate) — idea 4's cheap half is DONE |

Internal-first rule: no prior workspace `.research/` note distills the Pixel ports themselves (grep
`PixelOmni|pixel-rs|byte-patch|chain rule` over katgpt-rs/riir-ai/riir-infer/riir-train `.research/`
→ only unrelated hits: DSpark, Path-Kernel, ODEWorld, EBT, QGF, riir-infer 051, riir-train 467).
The bench records 1313–1315 are measurement records, not distillations — this note is the first.

## Published prior-art search record (§4)

Queries run (web, 2026-12-13): (1) "Pixel text as RGB pixels language model arxiv" — found the
pixel-space LM landscape; (2) "depthwise causal convolution language model short conv Mamba RWKV
Hyena"; (3) "byte-level speculative decoding sub-token draft verify chain rule factorized output
head"; (4) "MegaByte Byte Latent Transformer patch byte language model fused multi-token prediction
head kernel"; (5) PixelOmni search (empty — upstream is GitHub-only under that name); (6) fetch of
arXiv:2609.01147 (turned out to be Pixel Linguist II — a *rendered-image* encoder, NOT the
byte-triple model; cited only as landscape).

| idea | published prior art found | effect on novelty |
|---|---|---|
| Pixel-space LMs | PIXEL (Rust et al. 2022, arXiv:2207.06991 — rendered images); Pixar (arXiv:2401.03321 — decoder-only pixel-space AR LM); Autoregressive Pre-Training on Pixels and Texts (arXiv:2404.10710); Pixel Linguist II (arXiv:2609.01147); BLT (arXiv:2412.09871 — dynamic byte patches, conv local encoder) | the CLASS is heavily published; the byte-triple chain-rule head is upstream's contribution (PR #4), already credited. No claim available or needed here |
| Depthwise conv in LMs | Kimi Linear ShortConv k=4 (2510.26692); "Dynamic Short Convolutions Improve Transformers" (arXiv:2606.03825); Token-Adaptive Short Conv / MoC (OpenReview EAy9tE5Br2); "Convolution for LLMs" tech report (arXiv:2607.18413); Mamba/DeltaNet static short convs; "The Query Cannot See the Question" (researchsquare 10934426 — kernel-size-4 reach); BLT's conv byte encoder | **Q1 killed for any "depthwise conv for LMs" primitive.** The only honest residue: the RGB-grouped/byte-stem APPLICATION experiment, corroborated by BLT's conv encoder |
| Factorized/chain heads | PixelCNN lineage (chain-rule pixel decoders), hierarchical softmax, MTP multi-token heads | chain-rule heads as a *concept*: published. As a *fused single-dispatch kernel with conditioning adds folded in*: not found published — but that is kernel engineering, not a research mechanism (honest tier: engineering-grade novelty) |
| Spec decode | enormous literature; block verification (arXiv:2403.10444), standard | nothing byte-triple-specific found, but see 6a closure below — the mechanism is redundant with the head's own factorization |

## Idea-by-idea verdicts (Path-0 decomposition + tiers)

### Idea 1 — Fused chain-rule head kernel → **GOAT-tier primitive (plan 644)**

**Pinned claim** (§1.5 precondition form): *Fused chained conditional output head — three chained
256-way classifiers with per-step conditioning adds executed as ONE zero-clone dispatch — plus a
softmax-free Gumbel-max categorical sample path, as a generic small-alphabet head primitive;
distinguished from the published chain-rule/factorized-head lineage (which trains such heads but
publishes no fused formulation) and from in-workspace ShortConv (a q/k/v projection conv, not an
output head) by being the output-side fusion that also doubles as the ANE "fewer, bigger calls"
lever.*

What the port does today (read from `pixel-rs/src/model.rs`):
- three separate `gemm_nt` calls (each 256×h);
- `gh = xn.clone()` then `bh = gh.clone()` — **two full `[m*h]` allocations + copies per forward**;
- three separate `softmax_row` passes inside CE;
- at decode, three sequential head evaluations per pixel.

The fused primitive — the exact algebra (verdict rounds 1–2, applied): nothing non-linear sits
between the conditioning adds and the heads, so by linearity `logits_G = W1·xn + b1 + E_r·W1ᵀ[r]`
and `logits_B = W2·xn + b2 + E_r·W2ᵀ[r] + E_g·W2ᵀ[g]` with the PAIR-indexed cross-conditioning
tables `T[c][c'][class] = E_{c'}[class]·W_cᵀ` for every c' < c — K(K−1)/2 tables, 768 KiB at the
ports' K=3/A=256 (three tables; the 768 KiB figure is a K=3 coincidence, not a K−1 count — the
K=5/A=128 fixture needs 10). The fused form is ONE sample-independent GEMM of the hidden against
the stacked `[W0;W1;W2]` (768×h), then sequential A-wide gather adds — no hidden clone, no
per-stage logit allocation, no h-dim work after the GEMM. Tables are weight-derived: rebuilt (or
BLAKE3-verified against a cache) on freeze/thaw; the build amortizes over forward calls (plan
644's G2 cache-fit arm counts it), and a typed `MAX_TABLE_BYTES` bound (16 MiB) falls back to a
clone-free staged mode above the cap — never a silent 1.9 GB table block (the K=8/A=4096
arithmetic). Sample path: seeded Gumbel-max — the exact categorical draw, kept for determinism
(not a speed lever: two logs per logit vs softmax's one exp); an optional inverse-CDF arm rides
plan T3. The MAC total is EQUAL (verdict round 2 — the round-1 "~3× MAC cut" retracted: the
stacked GEMM computes the same 768×h MACs as three staged GEMVs, plus the gathers); the fused
advantages are the one wider sample-independent dispatch (hidden loaded once, no inter-stage
stall) and the allocation eliminations — the ≥1.25× head-phase bar is a PRE-REGISTERED GUESS on
those grounds, gated against a clone-free staged comparator (plan T2b) with MISS-DEMOTES, and the
naive allocating reference is context only. Training posture arm removed — backward needs the
conditioned input for `dW`, out of the modelless mandate.

Why this is the anchor: it is modelless (pure inference math), leaf-clean (no deps), generic (any
chained small-alphabet head: byte triples, RGBA, prosody triples, action triples), and it is the
*precondition* for ideas 2/4/5 — one big fused call is exactly what a resident GPU/ANE posture
needs, and the 150k regime's device arms lost because of per-GEMM dispatch (Bench 1315). Fusion
with the ANE corpus law gives it a second consumer axis beyond the ports.

Tier check: Q1 no direct prior art on the fused formulation (yes, with the engineering-grade
honesty above); Q2 no new behavior class (no); Q3 perf selling point, not capability (no);
Q4 force multiplier — ports + engine extraction (067 C4) + ANE lanes + sampling stack slot (yes).
**→ Gain/GOAT tier: plan, not Super-GOAT guide.**

### Idea 2 — Pack+embed+project ingest shader (Omni) → **issue row, gated on the resident posture**

The pack lane is already 10–11 GB/s CPU and "does no model math" (omni README, unaffected by the
optimization pass) — at the 150k–274k regime there is no CPU↔GPU round-trip to remove because the
GPU posture loses (Metal 1.95× slower, Bench 1315). The idea is REAL only inside a resident-buffer
engine where weights AND activations live on-device — exactly Proposal 067 C7's "resident-buffer
Metal training" row (flip expected at 10M, unmeasured). **Route: riir-ai issue 1329 row, gated on
C7's 10M stack; never a standalone primitive.**

### Idea 3 — Depthwise/ShortConv stem → **corroborated experiment row (no new primitive)**

The primitive ships (`ShortConv1D`, G4, ring buffer) and the literature is saturated (§4 table;
BLT's local encoder is conv-over-bytes — the stem idea is BLT's design at tiny scale). The honest
residue is ONE ablation experiment on the ports: replace the input path (per-channel byte embedding
+ position sum) with an RGB-grouped causal depthwise stem (k=3–5 over the packed 3-channel stream,
optionally per-channel filters respecting R→G→B order) + pointwise expansion, and measure held-out
bpb + wall. Quality gate: bpb must not regress the Byte-mode band; the RGB mode's disclosed band
(stochastic conditional head, Bench 1314) is the comparison frame. **Route: riir-ai issue 1329
experiment row.** Place B (ShortConv-style residual inside blocks) and the dilated/residual-gate
variants ride the same row as optional arms — each arm its own pre-registered cell, never
batch-tuned.

### Idea 4 — Batching/persistent execution → **engineering row**

Batch sharding shipped (`282fb13`, measured above). Persistent kernels/weight-resident tiles are
the 10M-stack resident-posture work (same gate as idea 2). No novel content. **Route: issue row,
folded into the C7 posture work.**

### Idea 5 — ANE/Metal whole-block fusion → **corroboration + the fused-head lever**

The workspace's own ANE corpus already distills every ingredient: per-GEMM dispatch is the killer
at tiny shapes (Bench 1315: ANE 8.40× slower), the fix is "fewer, bigger calls"
(`ane-prediction-gap-fewer-bigger-calls`), programs are billed per loaded program
(`one-program-many-functions`), cold wake ~260 ms (`DEC_KA_HOLD_MS` rows). Idea 5's "fuse the
entire RGB head into one program so there is only one dispatch" IS the fused head (idea 1) viewed
from the ANE seat. **No separate filing; the lever rides plan 644's ANE note + the issue's C7
re-arm row.** Hybrid CPU-NEON attention + device projections stays the measured hybrid posture.

### Idea 6a — Intra-pixel speculative decoding → **closed by inspection**

The chain-rule head emits all three conditionals from ONE forward (one hidden state feeds three
256-way heads). "Emit multiple RGB pixels per dispatch exploiting the chain-rule structure" —
that is what the head already does per pixel; there is no sequential drafting to overlap at the
intra-pixel scale. Spec decode's real win needs a drafter CHEAPER than the verifier — at 150k
params the model IS the cheap tier. The one honest residue: **video temporal drafting** (draft
next-frame pixels from the previous frame under a motion-constant prior, verify under the chain
rule) for omni video lanes — a small, real idea, worth a recorded row, not a lane.
**Route: issue row (low), no plan.**

### Idea 6b — Diffusion over pixels → **training track (riir-train row)**

A diffusion head over RGB sequences is a training-loop innovation (training IS the value — no
closed-form extraction exists for the denoiser). Path 0.5: applicable in principle, but the
tiny-model regime (150k–274k params, synthetic corpora) makes it LOW priority and there is no
game consumer. **Route: recorded row in issue 1329 pointing at riir-train; a plan only if a real
corpus + consumer exists.** Out of scope for katgpt-rs (not modelless).

### Idea 6c — Hebbian/weight-space head → **reframed to the modelless overlay law**

In-place Hebbian head updates violate the freeze/thaw mandate. The modelless reframe: a
**deterministically constructed** overlay on the chain-rule head — corpus statistics (BigRAM/
trigram byte tables) → a reader-LoRA-shaped additive bias correction, freeze-state-carried and
BLAKE3-checked, never gradient-trained. This composes the raw/lora hot-swap law with the head
primitive. Novelty TBD (a genuine fusion idea, no pinned claim yet). **Route: issue row (fusion
idea, novelty TBD), no plan.**

### Depthwise deep-dive (second advisory message) → **absorbed into idea 3's row**

Placements A/B/C, dilated pyramid, RGB-grouped depthwise, depthwise-before-head, learnable+gate:
all arms of the one stem-ablation experiment row (idea 3), consuming the shipped `ShortConv1D`
technique; the depthwise-before-head arm composes with plan 644's fused head (a tiny depthwise mix
of the final hidden before the chained projection) as an OPTIONAL fused-head arm. No separate
primitive; each arm gets its own pre-registered cell and dies loud if the quality gate fails.

## Fusion map (per-family rows — the artifact requirement)

| family | surface grep run | verdict |
|---|---|---|
| **refine** | `pixel\|byte.patch\|chained` over `riir-refine/src` → only unrelated corpus-entry rule names (`shader_perf` pixel rules, `rust_perf` entries) | **not-transferable** — the rulewright consumes code spans + lint corpora; no byte-stream consumer. The fused head does not touch any rulewright surface |
| **rethink** | grep over `riir-rethink/src` → zero hits | **not-transferable today** — the encoder lane serves laya checkpoints; a byte-patch LM could seat as a `LaneBackend` ONLY if the 10M stack trains a real decision corpus (067 C7). Recorded, no action |
| **instinct** | grep over `riir-instinct/src` → zero hits | **not-transferable now** — arena heads are signed vessel artifacts; a byte-patch game head is a named future seat behind C7 |
| **reflex** | grep over `riir-reflex/src` → zero hits | **not-transferable** — corpus-is-the-model modelless scoring is a different mechanism family |
| **game (riir-ai)** | Proposal 067 Part C read this session; cells 1–3 consumers named | **fusion** — the fused head serves cell 1's G2 <1 ms/submit budget and cell 3's on-device rendering; the resident-posture rows serve C7; issue 1329 is the wiring record |
| **train (riir-train)** | Path 0.5 run on 6b | **deferred row** — diffusion-over-pixels recorded; no plan without a real corpus |
| **infer (riir-infer)** | GDN `conv1d` census + 067 C.2 runtime home | **consume-when-landed** — the engine runtime extraction (C4's issue) carries the fused head + Gumbel path as substrate; ShortConv technique already substrate-side |

## Game-context reframe (step 4)

Cell 1 (vibe intent fallback, 150k–1M classifier): the head-phase is on the submit path — the
fused head + zero-clone decode is the direct G2 (<1 ms) lever, and G4 (alloc-free after warmup)
is served by the clone elimination at batch=1. Cell 3 (comon renderer): on-device (ANE/Metal)
rendering at a tick budget needs exactly one fused call per step — the resident posture's first
real consumer. Omni ingest shader: named for a future screenshot/sprite-conditioned intent lane
(NOT one of 067's current cells — recorded as out-of-scope-today in the issue).

## Stationary-surface check

The fused head is exact inference math — a pure function of weights and inputs; no dynamics signal
is claimed anywhere in this filing, so the mutated-state test has no surface to bind. The issue's
rows gate on measured cells, never on stationary-surface monitors.

## Verdict

**Gain** (fusion roadmap + one GOAT-tier primitive). Not Super-GOAT: Q2/Q3 fail — this is a perf
primitive and an engineering roadmap, not a new behavior class or a "no competitor can" capability.

**Files created this session:**
- `katgpt-rs/.plans/644_fused_chained_head_primitive.md` — the primitive (T1 module + table
  precompute, T2 stacked-GEMM fused forward, T3 seeded Gumbel + optional inverse-CDF sample path,
  T4 CE instrument, T5–T8 GOAT gates G1–G4, T9 port-adoption row, T10 ANE lever note, T11 deferred
  engine consumption, T12 staged-path-only depthwise arm).
- `riir-ai/.issues/1329_byte_patch_engine_optimization_lanes.md` — the product-side roadmap tied to
  Proposal 067 Part C (resident posture, stem ablation, temporal draft, diffusion → train,
  deterministic overlay).

## Weakest point (named)

The ≥1.25× head-phase bar is a PRE-REGISTERED GUESS (verdict round 2: the MAC total is equal, so
the guess rests on the one wider sample-independent dispatch + the allocation eliminations, gated
against a clone-free staged comparator — not against the naive allocating reference, whose five
Vecs per forward would fake the win). The ANE re-arm claim is doubly indirect (fused head →
whole-block program → ANE win): the last link is unmeasured at every scale in this workspace, and
Bench 1315's 8.4× ANE loss is the prior odds against it. Tiny-model regime numbers (150k) may not
transfer to the 10M stack either direction. The K(K−1)/2 conditioning tables are a NEW
weight-derived cache — on memory-tight targets (wasm32, esp32-class, named in Proposal 067 C.3 as
plausible) the table cost may dominate the dispatch win; the typed MAX_TABLE_BYTES bound falls
back to the clone-free staged mode, which is the honest floor the fused form must beat.

## Post-distillation ledger — the recall point (2026-12-15, verdict session 27d84f44 REVISE applied)

The owner asked "what do we actually gain from pixel in prod (seal/rethink/etc.)" — the first
answering ledger said ZERO prod consumers and the owner recalled a verb-inference/typo benefit;
the code audit proved the owner right and the first ledger wrong, then the verdict session
corrected the corrected ledger. This section is THE recall point — read it before re-answering.

### Classifier replay and viewer status, 2026-12-18

The opt-in classifier projects one position and checks all 256 possible
output bytes. A non-class winner abstains. A class winner can still be
wrong. The pinned model read `pikup potion` as Stop with a sigmoid
margin of 0.9958. Since riir-ai `4138d8e91`, the local tier abstains if
the first token is within one ASCII edit of a different canonical verb.
This veto cannot turn a refusal into a command.

[Bench 1318](../../riir-ai/.benchmarks/1318_c5_cell1_vibe_intent_fallback_gates.md#issue-1352-release-verification)
records six passing isolated release tests (riir-ai `bb56f60a8`).
The classifier picked 294/300 frozen and 292/300 fresh verbs correctly,
with zero wrong picks in each set. Grammar resolved 195 frozen commands
with zero wrong resolutions. The median was 186.292 µs per pick and the
allocation count was 100 against a ceiling of 103. The paired 10.08%
reduction in [Plan 644](../.plans/644_fused_chained_head_primitive.md)
applies only to synthetic token forwards.

A separate grammar experiment resolved 255/300 frozen commands at the
same pick count. Sprint 528 tracks viewer acceptance, including positive
recovery of bare `fle` and `pikup`. Neither the classifier safety test
nor the grammar count establishes that those two inputs work in gameplay.

**2026-12-20 status (act ①):** CLOSED at the viewer — seal-remake Bench 096
leg F PASS on the full viewer with riir-ai Bench 1325's candidate
(`ea3013a6`; Stop veto + lone ASCII word law, riir-ai `79d8d698d`/`25d7a44f6`):
`fle`, `pikup`, `atack the goblin`, `หนี เร็ว` served; nonsense and lone
real words abstain; the unset pair demotes. Landed seal-remake `85c68080`; seal-sprints 528 closed.

### Historical ledger, 2026-12-15

- **Substrate (landed)**: `riir-infer-bytepatch` runtime crate (zero-dep, bit-parity goldens
  vs the frozen ports committed; landed `11ed3a3d`) + `riir-train-bytepatch` trainer
  (deterministic mints verified cross-box — the Bench-1322 recovery proof) + the public
  reference ports `pixel-rs`/`pixel-omni-rs` (upstream-credited incl. pixel-rs PR #4) + C2
  freeze banners (ports code-frozen, measurement-only carve).
- **External corroboration (2026-12-19)**: Loyal AI "Pack of Pups" — a 35B ternary-MoE-on-Qwen4
  with a 20.5B-entry ternary Engram lookup trained jointly, SSD-streamed — validates the
  lookup-shaped-memory axis at production scale. Fusion map for THIS engine (raw byte n-grams
  need no tokenizer-compression pass — the cleanest Engram surface; Bench 1008's post-hoc
  probe + the trained-byte-level-Engram riir-train candidate): [Research 718](718_Pack_of_Pups_Ternary_MoE_Engram_Validation.md). The T3 real-checkpoint cell below is unchanged.
- **Consumer 1 — `vibe_fallback` (riir-games-mmorpg command lane, Issue 1330 C.4 cell 1,
  opt-in)**: byte-patch `PixelModel` verb classifier over raw vibe-line bytes (no tokenizer —
  typo/OOV-tolerant BY DESIGN; the minted corpus carries paraphrase/typo/THAI variants).
  Mode gate + sigmoid(margin) floor; a served pick synthesizes `"<verb> <text>"` and re-parses
  through the STANDARD grammar (names the verb, never a target). Gates: riir-ai Bench 1318
  ALL PASS — zero wrong-verb picks, 294/300 (98% coverage vs bar ≥280; the one true error
  abstained via the mode gate), median 247.8 µs (<1 ms bar, 4× under), flag-off
  byte-identical; **G4 is a CENSUS (103 allocs/pick — the runtime forward's scratch), not a
  pass** — matters only if the vibe path ever runs per-tick instead of per-utterance (the T5
  scratch-buffer variant is the named fix).
- **Consumer 2 — `quest_realizer` (riir-games-quest quest_grammar, Issue 1331 C6 cell 2,
  opt-in)**: the byte-patch GENERATOR tier (quest-frame surface realization). Landed with the
  same demote-to-template shape; **R2 re-gate MISS of record** (Bench 1322: slot-free phrasing
  variety 32 vs the >66-frames bar — one canonical phrasing per family), R4 fallback PASS,
  ~2.1 ms/realize (cold-tier only) — the template path stays the effective default until a
  regate passes. Positive of record: bit-identical cross-box mint recovery.
- **Negatives of record**: device arms lose at 150k (Metal 1.95×, ANE 8.4× — Bench 1315);
  depthwise stem quality-neutral (Bench 1317); chained-head decode demoted FINAL (Bench
  1006: 1.12 vs the 1.25 bar, both arms vectorized, no m=1 edge).
- **NOT prod — the verdict's key correction**: no product crate turns either cell on. The
  sweep was a grep over manifests + `*.rs` across the workspace (consumers found only in
  riir-games-mmorpg, riir-games-quest, riir-infer-bytepatch, pixel-omni-rs + the
  `.seal-lane-*` mirrors): seal-remake turns on `command_lane` but NEVER `vibe_fallback`; no
  product manifest deps `riir-games-quest`; zero references in rethink/reflex/refine/chain.
  **Both cells are landed-and-gated but shipped in NO product build** — the env-pair arm does
  nothing on today's seal binaries.
- **Unbuilt candidate classes (not consumers — named for the next ask)**: free-text NPC
  dialogue / chat-intent classification (cell-1 shape, different labels); typo-tolerant
  search over item/creature/zone names (editor/HUD); refine's L4 local-generate fallback;
  rethink's local think leg.

### Historical answer, 2026-12-15

"Verb inference for command lines is the first consumer — a byte-level classifier reading raw
text (typo/OOV-tolerant by design), landed and gated (294/300 picked, zero wrong verbs, 4×
under the latency bar) **but not yet shipped in any product build**; a second tier (quest
surface realization) is landed with a recorded quality miss; the runtime + trainer are landed
substrate; prod wiring starts with a seal-view feature forward of the tier."

### Original follow-up order, 2026-12-15

1. **The seal-view feature forward** of `riir-games-mmorpg/vibe_fallback` (next to
   `vibe_escalate`) + then the artifact env pair on a boot — the REAL prod step.
2. **The miss-collector** (cell-1 T1's deferred half) — retrain on the REAL HUD miss
   distribution, never on the synthetic corpus's.
3. **Cell-2 regate** on phrasing variety (the R2 miss).
4. **The T5 scratch-buffer forward** (the G4 census → zero) — only when a per-tick consumer
   posture needs it.
5. **The chained-head re-scope candidate**: plan 644 T9's consumer-shape G2 MISSED at the
   pinned m=32 shape two-box (`e497f4a0c`, riir-infer bench 1342; decode line stays DEAD);
   the m=64–128 mid-band (6/6 cells ≥ 1.15 two-box) is the named re-scope candidate, claimable
   via a fresh pre-registration — a mid-band re-scope candidate, NOT a GOAT-PASS awaiting
   consumer.

Back-pointer: Proposal 067 Part C carries a one-line reference here (the ledger lives HERE,
never copied — two copies drift).

## riir-refine follow-up — fuzzy Rust rule recovery (2026-12-17)

[riir-refine Issue 289](../../riir-refine/.issues/289_bytepatch_fuzzy_rule_recovery.md)
(filed in riir-refine `0e8d96ec1`) adapts the conditional classifier from
[riir-rethink Issue 073](../../riir-rethink/.issues/073_bytepatch_esc_veto.md).
The offline experiment asks whether bytes recover verified rule matches missed
by the existing matcher at a fixed review budget. It counts new sites separately
from ranking improvements and compares against character n-grams and normalized
AST fingerprints. Existing repair checks remain authoritative.

**Incumbent baseline, 2026-12-17.** The riir-refine Clippy replay at
`01266e791` (amo job `01a28330-5fa0-7d80-a319-7cade73e66e1`, label census
`23580d871`) found an eligible rule in the top five for 450 of 1,066 spans
(42.2%). Of the 616 misses, 317 already had a match below fifth place and
299 had none in the retained pool. Only those 299 are candidates for new
coverage under this metric. Their repairability remains unverified. The
group containing doc_markdown reached 296/518 versus 154/548 elsewhere.
No BytePatch model ran. These figures measure the existing matcher alone.

**Direct structural audit** (riir-refine `622e461a5`, 2026-12-17).
Probing the known labels directly produced a structural match on 119 of
299 missing spans (39.8%). Of the remainder, 91 failed standalone parsing,
52 lacked an eligible rule and stayed silent, 35 had an eligible rule that
stayed silent, and two fired only under the broader diagnostic mode.
The 119 spans yielded 123 matches, including 68 doc_markdown and 38 use_self.
This concentration warrants a deterministic two-rule control. Gold labels
were available to the probe, so these are potential recoveries. No additional
site has yet been independently verified or attributed to BytePatch.

**Two-rule control** (riir-refine `0deea6353`, 2026-12-17).
Probing missing doc_markdown and use_self rules and inserting structural
matches at fixed depth cut top-one misses from 791 to 663 (16.2%),
top-three from 705 to 569 (19.3%), top-five from 616 to 484 (21.4%)
and pool misses from 299 to 197 (34.1%). No previously successful span
lost all its matching labels at any measured depth. Of 132 top-five
rescues, 96 came from spans labeled doc_markdown. This is exploratory
because the same 1,066 spans informed rule selection. It establishes a
simple comparator for BytePatch. Independent validation must also check
new suggestions on clean code before promotion.

**Independent two-rule pilot** (riir-refine `2b01ae607`, 2026-12-17).
Among 27 positive spans from two new repositories, top-one misses fell
from 19 to 10 and top-five misses from 15 to 7. All rescues came from
riir-builder. The five positives in riir-ledger saw no change. No span
lost a hit at either depth. All 12 insertions matched a Clippy label
within the span, and none occurred on 122 spans without attributed
findings. This checks suggestions only. The 95% lower bound on miss
reduction is zero when resampling repositories because one of four
ordered pairs contains only riir-ledger. Keep the control for comparison.
The pilot does not clear the promotion gate or measure BytePatch.

**Five additional repositories** (riir-refine `38ff1164c`, 2026-12-17).
On 153 positives among 1,884 fresh spans, the fixed two-rule control cut
top-one misses from 102 to 83 and top-five misses from 79 to 62. Across
all 3,125 ordered repository resamples the one-sided 95% lower bounds on
recall gain were +9.87 and +7.69 percentage points respectively. **Do not
promote.** One valid top-one rule in riir-shader displaced another, invisible
to any-label recall. The sole riir-auth positive lost its top-three hit.
All five unconfirmed insertions were doc_markdown in riir-auth, which allows
that lint crate-wide. Two affected modules were also disabled. The scan
cannot resolve their correctness. Track individual displaced labels and
lint coverage in future comparisons. BytePatch remains unmeasured.

**Policy-aware replacement** (riir-refine `aeec2b7df`). On the seven
reused repositories the resolver suppressed all five unconfirmed insertions.
Replacing a single unconfirmed candidate in place reduced top-one misses
from 121 to 96 and top-five misses from 94 to 69. Reject this variant.
Two riir-builder methods lost missing_errors_doc at every depth when
use_self replaced it. The documentation proposer checks free functions
and skips methods. Its silence does not justify removing a valid rule.

**Protected regression** (riir-refine `90e7a6fa1`). Preserving both
documentation-section rules restored the two missing_errors_doc hits.
On the same 180 positives, top-one misses fell from 121 to 97 and
top-five misses from 94 to 69. Protecting those rules cost one top-one
rescue compared with the preceding variant. All 35 insertions had a
matching label and no individual labeled rule was lost at any measured
depth. These seven repositories informed the change. The frozen version
requires fresh validation before any promotion decision.

**Frozen protected holdout failed** (riir-refine `0b7a561ab`). Across
five new repositories, 398 of 3,788 spans carried an eligible label.
Top-one misses fell from 280 to 245 and top-five misses from 220 to 184.
The one-sided 95% lower bounds on recall gain were +6.42 and +7.93
percentage points, respectively. No individual gold rule was lost.
However, 11 of 61 additions lacked Clippy confirmation on ten chunks
in feature-gated files. The scan must verify compilation coverage before
interpreting silence as a clean negative. Withhold promotion. These
five sources now serve as regression cases for the coverage check.

**Paired coverage regression passed** (riir-refine `b691258aa`).
Reading compiler dep-info from both debug/deps and debug/examples restored
all 60 labeled spans missed by the first coverage check, including one
builder parity span. Across the five reused sources, the file-coverage
check blocked exactly the 11 unconfirmed additions and retained all 50
label-matched additions. Top-one and top-five misses stayed at 245 and
184, respectively, with zero displaced labeled rules. This validates the
audit repair on known cases. The earlier holdout failure stands. Keep the
control offline pending fresh validation and semantic and cost checks.

**Coverage-aware holdout failed** (riir-refine `fe38b3715`). On 399
positives among 3,434 spans from five fresh sources, top-one misses fell
from 261 to 224 and top-five misses from 199 to 154. The respective
repository-bootstrap lower bounds on recall gain were +1.99 and +3.98
percentage points. Refuse promotion. In riir-dao an inline feature gate
left a doc_markdown suggestion unconfirmed inside a compiled file.
In seal-std use_self displaced a valid match_same_arms rule. The proposer
only merges adjacent arms, so its silence cannot rule out nonadjacent
matches. No BytePatch model participated.

**Item and match regression passed** (riir-refine `f323b0ca6`).
Abstaining on conditional items and protecting match-family suggestions
removed both observed failures on the same five repositories. All 45
additions had a matching Clippy label. No labeled rule was displaced.
Against the original matcher, top-five misses fell from 199 to 157
(21.1%) and top-one misses from 261 to 241 (7.7%). Compared with the
failed variant, the stricter guards cost three top-five rescues and
17 top-one rescues. Keep this comparison diagnostic. The guards were
selected after inspecting these cases and changed together.

**Paired guard attribution** (riir-refine `e58315f0c`). Comparing
all four combinations on identical spans traced 15 of 17 lost top-one
rescues to protecting match_same_arms, including 12 in seal-std and
three in riir-react. The conditional-item guard accounted for the other
two and all three lost top-five rescues. The losses did not overlap.
Each guard prevented a distinct observed failure. A narrower match
check is the priority for top-one recovery.

**Paired syntax-tree replay** (riir-refine `2e318d1ae`). For
match_same_arms the narrower guard protected equal arm bodies anywhere
in a match, opaque macros and parse failures. On the 399 reused positives
it retained all 20 broad-guard top-one rescues and added 14, cutting
misses from 261 to 227 (13.0%). Top-five misses stayed at 157 versus
199 originally (21.1% reduction). All 45 additions matched a label and
no labeled rule was lost at the measured depths. Prefer this comparator
for further testing. Syntax alone cannot certify typed equivalence,
and the replay does not establish generalization or BytePatch gain.

**Frozen transfer failed** (riir-refine `a1254ef39`, amo `d5c50b60`).
On 11 fresh positives both guards reduced top-one misses from 8 to 7
and top-five from 6 to 5. The same riir-repack span accounts for both
gains. Eight of 27 repository resamples omitted repack, giving a zero
fifth percentile at each depth. Three labeled build-script spans lacked
compilation evidence. Treat expanded dep-info coverage as regression
testing only. Promotion remains withheld and BytePatch is unmeasured.

**Coverage replay** (riir-refine `eb2581830`, amo `be26ac22`).
Reading Cargo build-script dep-info restored all three missing labels.
The offline replay left 21 viewbridge spans unverified. Miss counts and
the zero lower bound were unchanged. The frozen transfer failure stands.

**Lazy syntax guard** (riir-refine `6fff2b6a7`, amo `ff690ad6`).
Checking match_same_arms only when an eligible insertion reached its
slot cut guard calls from 2,189 to 20 (99.09% fewer). The five-source
release replay preserved every slot decision across 3,548 spans with
45 additions. This count includes duplicates. The follow-up (riir-refine
`e0ca0a149`, amo `214d05a9`) matched the complete ranked rule order,
score bits and instantiation flags. A Zed alert disqualified timing.
A subsequent isolated release run (amo `a3eb663e`, riir-refine
`dd40c6040`, timing provenance in the issue) deferred file policy until
a structurally matching candidate needed it. File parses fell from 337
to 27 with identical ranked outputs. Across 12 balanced rounds, median
paired scan overhead fell from 33.69% to 11.65%. **The 10% ceiling still
failed.** This tests deterministic recovery only. No BytePatch gain or
production promotion follows.

The offline follow-up (riir-refine `f3a41a8a2`) reused each span’s syntax
tree for ranking and structural checks. It preserved the full ranked
output on all 3,548 spans and all 45 additions. The clean replication
(amo e03df757, riir-refine `ac58f55ba`) **passed the two-rule 10% ceiling**.
Across 12 balanced release rounds, median overhead was 11.70% for
deferred policy and 3.37% for shared syntax trees. The expanded scan
used a different matcher revision and package policy.

**Original five-rule scan exceeded the cost ceiling** (amo 55d7c07c, riir-refine `c3dff3c2c`).
With version checks included, median overhead was 67.17% with reparsing
and 59.10% with shared syntax trees. Both variants agreed on 3,548
rankings and seven additions. All 12 shared rounds exceeded 10%.
Keep expanded recovery offline.

**Ordered batch rematch** (amo 391bee22, riir-refine `88b9fccca`).
Batching version checks cut paired runtime by 25.59% against the unbatched
five-rule scan. Median overhead against the incumbent was **18.78%**.
All 12 rounds exceeded the 10% ceiling. Rankings agreed on 3,548 spans
with seven additions. Both version lists were empty in this run.

**Overlapping version checks with ranking passed the 10% cost gate**
(riir-refine `b105e9075`). Each scenario used 12 balanced release rounds
on amo. Overhead is relative to the incumbent scan.

| Clippy version policy | Eligible files per rule | Additions | Median overhead | Range | Run |
|---|---:|---:|---:|---:|---|
| Existing package settings | 0 | 7 | 4.87% | 3.23–7.71% | b9cb6b20 |
| Temporary MSRV 1.58.0 | 315 | 47 | 7.13% | 6.17–8.71% | b6b4c895 |

The original and optimized five-rule scans agreed on all 3,548 rankings
in each scenario. Empty eligibility lets the optimized scan skip dependency
traversal. The process-checked repeat supersedes provisional run 5e85fe76.

**Six-crate transfer** (amo 81a8b4d8, riir-refine `5abaa7ef8`). On 55
Clippy-positive spans, the incumbent, two-rule and five-rule scans missed
34, 32 and 30 at rank one and 25, 23 and 22 at depth five. The five-rule
scan lost no verified hits. Only `roxmltree` improved over two rules.
The one-sided 95% lower bound on miss reduction was zero against both
comparators at both depths. Keep recovery offline. These gains came from
deterministic rules. BytePatch remains untrained.

**Edit verification** (riir-refine `78d7b6c01`, amo 284ba059). All 332
tests passed before and after applying the five proposals to disposable
copies. Clippy cleared 57 distinct file, line and lint combinations with
no new ones. Both XML examples preserved stdout, stderr and exit status
on three inputs each. One `version-compare` span accounted for 49 cleared
sites. In `rand_core`, the return type changed but two constructor warnings
remained. Count gains by span and source when evaluating retrieval.

**Where the gains came from** (riir-refine `3524293d1`, amo 469f880d).
For each of the five rescued spans, the recovered rule was absent from
the retained pool. Reranking that pool alone could never surface it.
Three spans gained `use_self`. Both incremental top-one gains over the
two-rule control came from `uninlined_format_args` in the `roxmltree`
examples. Only the `ast` example also improved at depth five. This
distinguishes missing candidates here from the historical rank 2–3 cases.

**Ten-source follow-up failed the quality gate** (riir-refine
`411f74e02`, amo 48739ba1). Two all-target scans were incomplete.
A third source had no positive spans and two unmatched `use_self`
suggestions. Across eight completed scans, top-five misses were 405
for the incumbent, 388 for two rules and 380 for five rules. Even with
the correct labels, only two residual spans had a proposed edit and
a free slot at both depths. These were `string_lit_as_bytes` in ec4rs
and `unreadable_literal` in libbz2-rs-sys. This is insufficient support
for training. Keep this cohort separate from the six-crate replay.

**Residual edit check** (riir-refine `817a27a53`, amo c33334a2).
In a separate ten-source audit, eight scans completed. Supplying the
correct labels after ranking exposed two actionable spans among 380
top-five misses. The proposals cleared three string literal warnings
in ec4rs and one numeric literal warning in libbz2-rs-sys. Two unmatched
`use_self` suggestions in utf8_iter cleared none. All 40 tests in these
three crates passed before and after. The crc benchmark required nightly
and the ktx2 example lacked its input asset. Both remain unscored.
Training stays paused for insufficient support.

**Lifetime guard regression** (riir-refine `e7916f01d`, amo 53e93516).
The offline probe ignored struct literal evidence for `use_self` when
the impl type had a direct lifetime argument. It kept return-type
evidence. Only the two unmatched utf8_iter spans changed, both back to
the incumbent. The other 2,161 rankings were identical. No verified
hits were lost. The regression reused both cohorts, including the known
coverage gaps.

**Guarded cost passed** (riir-refine `2a5b0c6d9`, amo 739bf7cf).
The deterministic five-rule control added 4.64% median time by default
and 7.20% with MSRV 1.58 versus the incumbent. All 24 paired rounds
cleared the 10% ceiling, with a worst case of 7.83%. Both recovery arms
agreed on 3,548 rankings per scenario, including 7 and 47 additions
respectively. [Timing and host conditions](../../riir-refine/.issues/289_bytepatch_fuzzy_rule_recovery.md#guarded-release-result)
cover the lifetime guard. Independent quality evidence remains insufficient
for promotion. BytePatch training stayed stopped.

**Guarded transfer failed the full gate** (riir-refine `6463bb9f0`,
amo befed3b4, pins `8299f3ca`). On 310 positive spans across 14 of
17 projects, top-one misses were 208 / 199 / 183 and top-five misses
181 / 170 / 152 for incumbent / two-rule / guarded five-rule recovery.
The scored subset passed paired support at both depths with zero lost
hits or displaced verified rules. Three projects lacked all-target
coverage and imara-diff had one unmatched semicolon suggestion.
All 13 remaining top-one opportunities identified with oracle labels
were `unreadable_literal`, nine in bitstream-io. The edit audit
(riir-refine `d5f504c18`, amo b95f863b) verified all 14 oracle-selected
numeric spans at top five, including those 13. The existing proposer
cleared 54 distinct Clippy sites across four projects with zero new
sites and the same 272 tests passing before and after. A ranking replay
must establish how many it can select without labels. The follow-up
(riir-refine `058a5853a`, amo a6f0050d) matched all 9,207 fontdb
choices. The apparent new documentation warning was the same warning
12 lines earlier. Restoring six missing upstream fixtures let all six
imara-diff tests pass before and after editing. The semicolon edit
cleared no diagnostic, so it remains an unmatched suggestion.

**Numeric insertion replay** (riir-refine `7aa8cacb5`, amo 06e59f24).
Adding unreadable_literal sixth without consulting labels during ranking
reduced top-one misses from 183 to 170 and top-five misses from 152
to 138. All rescues at those depths matched verified edit spans across
four projects. No verified hit was lost. Four additional suggestions
lacked matching diagnostics, bringing the total to five. The original
three exclusions remain. This is a discovery-set result. The sixth
rule needs independent validation and its own cost measurement.

**Guarded replay** (riir-refine `87d22d35a`, amo c92ef027). Checking
every proposed edit removed all five unmatched suggestions. On 14 scored
projects the incumbent, guarded five and guarded six missed 208/183/170
at rank one and 181/152/138 at rank five. No verified rule was displaced.
The gains over five came from four projects. Three incomplete builds
failed the full gate. The [24-project freeze](../../riir-refine/.issues/289_bytepatch_fuzzy_rule_recovery.md#independent-six-rule-transfer-freeze--2026-12-18-gmt7)
precedes the independent replay (amo 557a248f). Six requires its own cost check.

**Independent transfer and regression** (riir-refine `596ad6459`,
`9de205f40`, `29e232c19`). On 20 of 24 projects, six rules recovered
one additional first choice and two top-five misses over five rules.
Both top-five gains came from iri-string. The first evaluation had two
unmatched suggestions. The m3 replay guarded local type shadowing and
unconfirmed logging calls. It eliminated both while preserving every
other per-project score count. The same four projects failed to build.
This replay used observed cases.

The [frozen six-rule comparison](../../riir-refine/.issues/289_bytepatch_fuzzy_rule_recovery.md#frozen-six-rule-cost-verdict)
(riir-refine `7625da246`) passed the 10% overhead gate. Median overhead
against the incumbent was 5.29% by default and 7.56% at MSRV 1.58.
The worst round reached 8.28%. The binary predates the standalone Cargo
layout fix. On the separate 15-project evaluation, both incremental gains
over five came from identical allocation code in one project. Three
projects had no positive examples. The other 12 still failed the paired
support test. Keep recovery offline and training stopped.

**Real source replay and release (2026-12-19).** The
[on-disk experiment](https://github.com/riir-ai/riir-refine/blob/be8d83f352adf824d9c2d54523b08bad713b6325/.docs/13_bytepatch/bytepatch_rule_recovery.md#hexadecimal-grouping)
used one project at `f34343026`. Across 1,338 positive spans the six-rule
control rescued 76 first-choice and 99 top-five misses versus the incumbent.
It also inserted 59 unmatched suggestions and displaced a correct rule.
The ranking gate failed (riir-refine `54fba3bb`).

The [public chart](https://refine.riir.ai/#bytepatch) shows a separate
question. How many warnings did the proposed edits clear? In 90 files
selected for matching top-five additions, the existing opt-in healer
reduced six-rule warnings from 1,138 to 39. Reranking cleared zero more.
Grouping hexadecimal digits cleared 18, leaving 21 with no new diagnostics.
These selected files cannot establish transfer to independent projects.

[riir-refine 0.6.1](https://crates.io/crates/riir-refine/0.6.1) shipped
only the deterministic hexadecimal change (`fdf8aab37`, backported as
`25d3a48887bc`). The compiled proposer cleared 274 of 304 flagged lines
in a separate replay using known diagnostic locations in the same project.
The samples overlap. Neither result measures learned scoring. The earlier
cost gate predates this change. Recompute the remaining eligible misses
against the updated control before reconsidering training.

**Rank versus applicability (2026-12-18).** The [six riir-refine controls](../../riir-refine/tests/latent_suggest_goat.rs)
(`fa91fe4d2`, results `77e96ddd3`) distinguish retrieval from an actionable
edit. Both vector variants ranked first. Only the growing vector triggered
an edit. Both boolean byte conversions ranked first without edits. Counting
true values triggered packing, which requires adapting callers. The emitted
edits matched the original outputs for 258 vector lengths and 4,128 packed
inputs in debug and optimized builds. These controls measure the structural
matcher. BytePatch gain remains unmeasured.

**Minimum Rust version affects recovery** (riir-refine `6f93a0f62`).
In a library-only diagnostic, regex-syntax 0.8.12 top-one misses fell
35 → 25 and top-five misses 32 → 20. Both guards tied. Two unsupported
`use_self` suggestions in unicode-normalization 0.1.25 exposed a policy
gap. Changing only the declared Rust version from 1.36 to 1.37 in a copy
changed Clippy from zero to six diagnostics across the two blocks.
Filtering by package version removed both additions on replay. All-target
coverage failed, so this remains a regression case. Keep the original
package policy when labeling, ranking and evaluating BytePatch.

The [offline package check](../../riir-refine/scripts/recovery_msrv.py)
(riir-refine `b94ffea40`) suppressed both unsupported additions and kept
all 23 regex-syntax additions. **All-target transfer failed** (`2ca225fac`).
symphonia-core recovered 13 top-one and 12 top-five misses without losses.
typed-path produced an unmatched doc_markdown candidate and lexical-util
lacked supported positives. Broad and narrow guards tied. The earlier
shared-AST timing excludes package resolution. BytePatch remains unmeasured.

**Reference definition fix** (riir-refine `ef546626e`, replay `85208619b`).
The proposer mistook a Markdown reference destination for prose. On
2ca225fa with and without the guard, the only unmatched typed-path
addition disappeared and all 12 symphonia-core additions survived.
The 35-fixture score reports matched apart from timestamps. Only one
of three reused sources improved over incumbent, so transfer remains open.

**Nine-source transfer** (riir-refine freeze `049bd168c`, record
`0d892e9d3`). Across 535 spans with 40 positives, top-one misses fell
34 → 31 and top-five 26 → 23. Both structural guards recovered the same
three absent use_self candidates in data-encoding, objc2-encode and pastey.
Applying the proposed edits in copies removed three distinct Clippy sites
without new diagnostics. Before and after, 46 all-target tests and 154
doctests passed, one doctest ignored. The frozen support gate failed
because imgref had no positives. The more complex guard showed no
incremental gain on these sources. BytePatch remains unmeasured.

**riir-refine training stop on the current cohort** (71c2cdd36,
72cd8318f). Adding deterministic checks for format captures, item
placement and semicolons recovered nine more top-five misses across
twelve reused crates. Ten edits cleared eleven Clippy sites. All 281
all-target tests passed before and after. Even given the correct labels,
the existing proposers produced no eligible edit for the remaining
145 top-five misses. The extra rules were selected on these examples.
BytePatch remains unmeasured. Reopen fitting when independent spans
show enough actionable misses beyond this baseline.

**Trait recovery rejected** (riir-refine `cf525cb03`). Of 145 remaining
top-five misses, 118 involved use_self in trait impls. A method-body
probe found 23 potential top-five rescues. A shadowing fixture changed
from 2 to 1 in debug and optimized builds when the probe replaced a local
type name with Self. The existing trait exclusion stays. Neither high
model confidence nor successful compilation proves name resolution.

**Gain gate.** [riir-refine Bench 027](../../riir-refine/.benchmarks/027_t35_g1_recovery.md)
found 9 of 14 historical top-one misses at ranks 2–3 on proposer-linked
fixtures. On 25 independently labeled composites, structural reranking
reduced top-one misses from four to one. That improvement is already in
the baseline. Issue 289 requires fewer held-out misses at both ranks one
and five against the incumbent and best qualifying simple control, with
no lost verified hits or new clean false positives. The
[Bench 018](../../riir-refine/.benchmarks/018_plan005_latent_suggest_goat.md)
preallocated-vector control guards against promoting already optimized code.

**Verdict pending.** Before removing the issue, publish the outcome here even
if negative or inconclusive. Replace the issue link with durable benchmark and
commit references, measured deltas, limitations and the decision.

## SCoL follow-up, 2026-12-18 — which Pixel predictions should change?

**Verdict — fusion idea, novelty and quality unproven.** Extend the comparison in
riir-ai Issue 1329 row 7 when the riir-ai Issue 1332 T3 checkpoint and bench
arrive. Keep its trigger and use its cell. This adds a selection rule to idea
6c. The correction is a table of additive biases, with no LoRA factorization
required.

[Self-Consolidating Language Models: Continual Knowledge Incorporation from Context](https://arxiv.org/abs/2605.07076)
learns which layers to update. [riir-infer Research 060](../../riir-infer/.research/060_SCoL_Test_Time_Consolidation.md)
proposes testing layer sensitivity and retention. Here the possible edits are
small enough to score directly. Select conditional rows by measured benefit
on new bytes less harm on replayed bytes. [StateSMix](https://arxiv.org/abs/2605.02904)
already mixes sparse n-grams with model predictions and
[Stolcke](https://arxiv.org/abs/cs/0006025) already ranks n-gram deletions by
entropy cost. The question left is whether charging each harmed old byte
improves retention at a fixed table budget.

### Two different experiments

- The 10M presets `stack_10m` and `omni_10m_matched` in riir-train
  `crates/riir-train-bytepatch/src/presets.rs` use a 256-way token output.
  Key each row by the preceding two bytes within a document. Leave its
  first two predictions alone. A row adjusts all 256 next-byte logits.
- For actual RGB, use a separate RGB fixture. Key green by red and blue by
  the red-green pair, leaving red unchanged. For example, a systematic underestimate in
  blue predictions after a particular pair can be tested by changing only
  that blue distribution. Use the observed prefix for scoring, as in
  `ChainedHead::forward_scored_into`. Keep the frozen pair tables intact.
  A dense blue table alone would take 256³ × 4 bytes = 64 MiB.

### Why the selector can be exact

Build one fixed, tempered count correction per observed key from a separate
fit corpus. Store equal-size records with padded keys and 256 f32 biases.
Missing rows contribute zero. Compare each proposal to the bare model
on disjoint new and old selection sets. Let d be the decrease in target
surprisal in bits at one byte. For row r use

```text
score(r) = sum_new,r d / N_new − λ × sum_old,r max(0, −d) / N_old
```

N counts all scored bytes in its split. Both splits must be nonempty.
Start with λ = 1. Improvements on old bytes cannot hide individual harms.
Under teacher forcing, each target sees at most one edit and all later
prefixes stay fixed. Consequently the objective sums over rows. Exchanging
a selected row for a higher scoring one improves the objective. Take up to
K strictly positive rows, breaking ties by ascending key. This is exact for
the stated objective in real arithmetic. Overlapping suffix orders, unequal
record sizes or generated prefixes invalidate that argument.

A scratch arithmetic check agreed with exhaustive subset search in 448/448
cases. To reproduce, for t = 0..63 and i = 0..59 use row i mod 6, synthetic
d = (13i + t(i+3)) mod 17 − 8 and old iff i mod 4 = 0. Use **unnormalized**
sums for this check (equivalent to λ = 1/3 with 45 new and 15 old bytes).
Compare all 64 subsets against positive top-K for K = 0..6. This checks
selection arithmetic only.

### Falsification and scope

Freeze K = 64 before replay. Compare bare, full static, count-ranked,
seeded random, acquisition-only and retention-aware edits. Match count-ranked, random
and acquisition-only to the selected row count. Pin the model, table bytes and
key convention with BLAKE3 and verify that unmounting restores bare scores.
Replace the entire overlay each round so retained rows also cost a slot. Freeze each round before
testing on untouched documents or images. Require lower new bits per byte
than bare and count-ranked, less old positive harm than acquisition-only,
and no old family above its bare bits per byte. Report bytes and latency
separately. Reject on ties. Test generated RGB separately with paired seeds
because a changed green draw changes the blue lookup. No decode speed claim.
A learned router adds no selection capacity for this fixed additive objective.
Reconsider it only if evaluating proposals is too expensive.

Consumer check (`bytepatch|BytePatch|EscalateSpec|pick_domain` in each src tree)

| Family | Transfer |
| --- | --- |
| refine | Rule recovery needs verified fixes and false-positive counts. Byte likelihood cannot authorize a rewrite. |
| rethink | A classifier needs labeled wrong-pick and abstention replay. Keep this experiment separate. |
| instinct | Escalation grammar supplies no conditional byte targets. |
| reflex | Domain routing scores choices. Its calibration needs decision labels. |

The game command classifier likewise keeps its veto. No automatic command,
NPC belief update or synchronized state change follows from a byte score.
Review path — independent subagent under the research skill fallback.

### Real-text diagnostic before T3 (2026-12-18)

A frozen byte trigram makes this selector testable without the generator.
The retention penalty reduced held-out old positive harm in **10/10**
comparisons against acquisition-only. It also sacrificed new-set gain
in **10/10**. It beat frequency ranking on new gain and improved aggregate
old bpb over bare in every split. The full static table achieved the most
new gain and incurred more old positive harm in every split.

Seed 7, bits per scored byte. Gains are bare loss minus edited loss.
Harm sums only increases, divided by all scored old bytes.

| Old → new | Rows | New gain | Old gain | Old harm |
| --- | --- | ---: | ---: | ---: |
| Rust → notes | Full (5317) | .312742 | .084745 | .148102 |
| | Frequent 64 | .052833 | −.016556 | .086088 |
| | Random 64 | .001959 | .000536 | .000087 |
| | Acquisition 64 | .096235 | .002224 | .033143 |
| | Retention 64 | .087378 | .008158 | .007575 |
| Notes → Rust | Full (4555) | .338026 | .119620 | .138860 |
| | Frequent 64 | .082976 | −.002740 | .065340 |
| | Random 64 | .001244 | .000919 | .000267 |
| | Acquisition 64 | .152881 | .004847 | .013929 |
| | Retention 64 | .151841 | .004977 | .010965 |

Reproduction at `b2bedf452` with CPython 3.14.2. Sort Path objects from
`crates/katgpt-core/src` recursive *.rs (685) and `.research` direct *.md
(695). Shuffle each list from scratch with its own Random(seed) for each
of 7, 17, 27, 37, 47. Run both directions. Use consecutive groups of 40
files from each shuffled list for fit, selection and final evaluation.
Reset two-byte history per file. Use raw bytes. Fit the bare conditional
distribution on old fit counts with add-one smoothing. For each key
observed in new fit, multiply each bare probability by
`(1 + new_fit_count)^0.25` and renormalize the row. Compute d as the
base-two log of edited over bare probability. Use λ = 0 or 1 above.
Rank frequency by total new fit row count descending, ties by ascending
big-endian key. Random draws use Random(7).sample on sorted fit keys.

These are overlapping resplits across seeds. Each direction tests one
old domain in aggregate. The additive trigram prior can reward repeated
text across files. This diagnostic establishes neither per-family safety
nor Pixel quality, throughput or a reason to change defaults. The T3
comparison remains necessary.

### Frozen Pixel Omni diagnostic, 2026-12-18

[Bench 1008](../.benchmarks/1008_pixel_omni_rows.md) tested the actual
three-channel UTF-8 demo checkpoint. Only ten keys occurred. All fit in
the 64-row budget, so the full static table and every selector tied.
Mixed loss fell from 0.008959 to 0.007193 bits per symbol including EOS.
The bare model already answered all 128 final prompts correctly. Even
when each mixed condition was tested alone and some old symbols lost
probability, charging for replay harm changed none of the eight selected
sets. No promotion. The separate 10M single-output comparison still
requires the T3 checkpoint and benchmark.
