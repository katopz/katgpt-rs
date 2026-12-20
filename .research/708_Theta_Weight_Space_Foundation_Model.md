# Research 708 — Theta: the weight-space foundation model, the trained-encoder lane priced, and the fleet-atlas residue

**Status:** DISTILLED — **Gain, small** (three tracks verdicted separately; the modelless
track was already EXTRACTED two days ago by Research 706/Issue 1263 — this note prices the
**trained-encoder lane** (blog + GitHub @ `7953fb4206bb00522661e397c56a4da22c9bd74d`),
reconciles with the standing 706 delegated verdict (no re-open condition newly met), and
files the ONE new-to-workspace residue: the fleet **checkpoint-atlas KG** → Issue 1267
(filed; its trajectory-lineage gate cell **CLOSED NEGATIVE 2026-12-11** — within-trajectory
epoch rows measured MORE distant than cross-trajectory rows on the pooled 22-dim signature
(p=0.9986 anti-direction, Bench 1001) — the atlas POC earns no corpus on its lineage claim;
Research 706's cross-architecture re-open bar stays UNDECIDED).
The serving-codec framing is REFUTED on Theta's own numbers + the fleet's digest-pin law.)
**§8 follow-up (2026-12-13): the third-party `theta-quant` quantization + quantized-backward
kernel lane priced — verdicts unchanged (codec still refuted, 706 refusal stands); kernel-tier
lane-intel recorded, strongest unfiled candidate left an annotation per the ungoat law.**

> **Source:** Knyazev, Lutz, Falk, Jin, Asefaw, Meynent, Grävinghoff, Ettling, Tzevelekakis,
> Städeli, Borth, "Theta: A Foundation Model of Neural Networks", Weight Space Labs blog,
> **2026-12-08** — https://weightspacelabs.ai/theta/ ; code
> https://github.com/weightspacelabs/theta (MIT, cloned & read this session at
> `7953fb4206bb00522661e397c56a4da22c9bd74d`; `src/theta/{tokenizer,windowing,lape,model/*}.py`);
> weights `weightspacelabs/theta-{200M,1B,3B}` on HF (**model cards carry checkpoint-specific
> terms — unverified this session, gates any future use**); eval zoos `weightspacelabs/eval-zoo-*`
> (MIT/CC-BY, already consumed by Research 706).
> **Date:** 2026-12-11
> **Related Research:** **706 (the controlling prior — the modelless DEC-signature extraction
> over Theta's own tokenization, POC'd on WSL's zoos 2026-12-09, with the delegated verdict that
> REFUSED the theta-encoder fusion cell)** · 707 (In-Context Weights — the WSP-systems sequel,
> same week) · 648 (Sparks of WSP — the parent note; Theta's §1 positions itself against WSP
> explicitly) · 655 §2.2 (the earlier "no new filing" stand) · 238 (LoRA-Muon spectral low-rank —
> Theta trains with Muon at weight-token scale: independent corroboration) · 509 (manifold
> pretraining → `geometry_targets`/linear-CKA — the concept-geometry cousin) · 049/045-046
> (surgical patch / WSM implants — the modelless weight-write family).
> **Related:** riir-infer Issues 1268 (alignment census: d_Proc/Koopman/KL cross-checkpoint
> geometry on Bonsai-2 vs 2.5 — the fleet's own weight-space-geometry instrument), 1321
> (state-as-weights census), 1250 (readout screen) · katgpt-rs Issue 996 (surgical read patch) ·
> riir-neuron-db Plan 319 (experience-graph lineage traversal) · riir-train
> `data/BASE_MODELS.md` (multi-table declared-lineage manifest — the atlas's edge source) · riir-train
> Issue 733 (dead-lane checkpoint disposition — a candidate atlas consumer).

---

## 1. Paper core (compressed; all numbers theirs, unreplicated here beyond 706's zoos)

A 3B transformer **cVAE autoencoder over model weights**, trained on 50,000 curated HF models
(from a 3.2M pool; 170B "weight tokens"; 2,345 arch classes; curation EXCLUDES quantized
checkpoints). Tokenization: every weight tensor sliced into **256-weight tokens, row-major
per neuron** (`tokensize = 256` in `tokenizer.py`), each token carrying its `[row, col]`
position; **LAPE** embeds the tensor's *name+shape string* via a text embedder (config:
`qwen/qwen3-embedding-8b`, 512-d) as the layer-identity signal; text-description conditioning
via AdaLN (dropped 10% — classifier-free guidance). Bottleneck: 256 → **128-d latent per token
= 2× compression**; windows of 2,048 tokens (524k weights). Training: reconstruction MSE +
β-KL, **Muon (lr 2e-3) + AdamW**, 80k steps, 8×H100. Out-of-the-box capabilities: embedding
(94% same-domain nearest neighbor over the 50k), reconstruction (ResNet-50 ImageNet 60.4%
top-1 vs 76.3% original; median R² 0.87 across the training collection; **ViT-S ImageNet
0.8% — unseen-arch collapse**), latent refinement (10 Adam steps on latents through the
frozen decoder recovers most of the recon loss), latent optimization (train a small CNN by
Adam on latents, 2.8× fewer steps than Adam-on-weights), and the §5.5 finding that the KL
term buys a decisively smoother, more robust latent region.

## 2. What is new relative to the workspace corpus

| Axis | Workspace state | Theta |
|---|---|---|
| Weight-token lattice + mesh geometry | **SHIPPED 2026-12-09** — `katgpt-dec::lattice_signature`: Theta's 256-weight tokenization → per-layer rank-0 Hodge-Laplacian spectrum + closed-form Helmholtz split → 22-dim fingerprint; gates run on WSL's own zoos (Research 706) | the *learned* 2×-lossy version of the same tokenization |
| Learned weight-space encoder | absent (deliberately — the 706 delegated verdict refused the encoder fusion cell with re-open triggers) | 3B cVAE trained on 50k models |
| Checkpoint registry / atlas | **absent as a surface** — pieces exist: riir-infer Issue 1268 alignment census, riir-infer Issue 1321 state census, BASE_MODELS.md lineage rows, ndb experience-graph (Plan 319), freeze-lineage probe (deployer) | embedding-based atlas over 50k models (the Horwitz "model atlas" call realized with a learned encoder) |
| Lossy weight codec for serving | REFUTED class — fleet serving/archive is digest-pinned byte-exact (BASE_MODELS sha256 pins, MerkleFrozenEnvelope, GGUF BLAKE3 pins); adopted lossy posture is Q8 with measured retention 0.956–1.000 | 2× lossy, R² 0.87 median, recon top-1 avg 55.0% vs originals 77.7% |
| Training-through-a-frozen-decoder | NiNo/LEO class (published); not our serving envelope | latent optimization 2.8× on ≤3B dense nets |

## 3. Path 0 inventory (per component; verdicts per §1.5)

| Component | Modelless analog | Verdict |
|---|---|---|
| 256-per-neuron tokenization | serialization convention, zero model — **already consumed** by `lattice_signature` (706) | covered |
| LAPE (name+shape → 8B text embedding) | raw `[row,col]` + per-layer pooling carries the identity signal modellessly (706's G1 read 40/40 family with NO names) | covered; trained variant refused-class for us |
| cVAE encoder/decoder 2× compression | measurement-not-compression: DEC signature / SST tail / census scalars; as a CODEC it is refuted below | refuted for serving+archive |
| Latent refinement / optimization | closed-form weight-write family ships (`closed_form_write`, surgical patch, WSM implants) — but they need no decoder | Path 0.5: training-loop value; affordability + envelope-fit fail (needs THEIR decoder; NiNo published; serving-in-loop = canonical unaffordable class). Deferred with reason, not filed |
| KL-smoothness (§5.5) | calibration law → corroborates the sigmoid/latent-space discipline (bounded, smooth latent regions) | corroboration |
| Embedding/atlas (94% domain NN) | the DEC-signature NN-graph — measured 40/40 family on the zoo corpus (706); benchmark-scale open | **the residue → Issue 1267** |

**The serving-codec refutation (their numbers, our law):** (1) **OOD** — curation excludes
quantized checkpoints; our league surface is PQ2_0 ternary + GDN hybrids; ViT-S ImageNet
0.8% is their own measured unseen-arch collapse; LAPE has no store rows for GDN tensor
names (custom archs require the Qwen3-Embedding-8B API per tensor). (2) **Lossy vs pins** —
a 2× lossy decode CHANGES THE BYTES: BASE_MODELS.md sha256 pins, GGUF BLAKE3 pins, and the
Merkle freeze envelope all break; the fleet's lossy-posture law (per-family conditional
retention, Q8 0.956–1.000) already occupies the serving slot at far higher fidelity.
(3) **Cost** — their own estimate prices a 0.8B encode with Theta-3B at ~1e16 FLOPs
("under a minute on one H100"); a 27B checkpoint scales to ~30–60 H100-minutes per encode,
offline only. (4) **Profit axis** — feeds none of game clients, riir-rethink, riir-refine or riir-infer (the 706
verdict's reason (d), unchanged).

## 4. Prior art + the pinned claim

**Pinned claim (§1.5 precondition form):** *the fleet checkpoint-atlas (a lineage KG over
safetensors checkpoints whose node attributes are the already-shipped modelless measurement
fleet — `katgpt-dec::lattice_signature` 22-dim, riir-infer Issue 1321/1268 census scalars, SST anatomy —
and **edges are declared lineage (the multi-table `riir-train/data/BASE_MODELS.md`
manifest — pinned source repo + revision per row, read @ riir-train `54b654c79b18`)**) is
new-to-workspace, distinguished from Theta/HuggingSANE (learned-encoder embeddings over a
dense-HF distribution) by zero-model measurement, and from TDA-of-weights (Wagenknecht 2023:
homology of filter weights WITHIN one training run) by cross-checkpoint lineage structure
over a fleet registry. The trained encoder itself files nothing: the 706 delegated verdict
refused the encoder fusion cell and no re-open trigger is newly met (checked live below).*

**§4 searches run this session:** (1) internal-first grep — workspace `*.md` for
`theta|WeightSpace|weight.?token` → **Research 706/707 found (the controlling constraint);
no prior distillation of the Theta release itself beyond 706's zoo POC**; (2) headline web
search → Theta release + the WSL survey (arXiv:2603.10090) + Awesome-Weight-Space-Learning +
Nebius story (field-convergence evidence, the user's "whole world" read confirmed); (3)
`model atlas|lineage graph|checkpoint lineage` workspace grep → ndb Plan 319 experience
graph, riir-train Issue 733 lineage disposition, no atlas surface; (4)
`weight space atlas Hodge checkpoint graph` web → TDA-of-weights (Wagenknecht 2023,
single-run homology), Hodge-decomposition-of-brain-networks (Anand 2025, foreign domain),
Horwitz et al. model-atlas call (cited by Theta itself) — **no published census-attribute +
declared-lineage fleet atlas** (adjacent class, not identity).

## 5. Per-family fusion map (the artifact requirement)

| family | surface greps actually run | verdict |
|---|---|---|
| **riir-refine** | workspace `theta|weight.?token` grep → vocab.md's WSP-translation row + ROUTE_THETA noise only; rulewright surfaces (corpus/retrieval/trajectory store) consume code + fix outcomes, never checkpoint weights | **not-transferable** — no checkpoint-weight surface to fingerprint |
| **riir-rethink** | `Plan 487` grep over rethink `.plans` → zero; plans tail = ESC/decstat/sthiti lanes; serving = classification decisions over laya heads + measured-winner seating | **not-transferable as a serving arm** — embeddings change no decision; the atlas would carry laya F16 heads as NODES only (ndb/infer surface); refinement-to-recover-Q8-loss needs THEIR decoder + in-serving GD = refused class |
| **riir-instinct** | covered by the workspace grep (zero instinct hits); arena heads are modelless game critics (tetris critic behind a feature) — technically NN weights, zero consumer for fingerprints | **not-transferable** |
| **riir-reflex** | engine is corpus-is-the-model (no weights on the serve path); laya comparison lanes consume weights for G5 BIT-parity, never embeddings | **not-transferable** (corroboration: G5-parity discipline is exactly the exactness law Theta's codec violates) |
| **riir-ai** | game runtime; NPC cognition weights are runtime latent state, not persisted fleet checkpoints | **not-transferable** |
| **riir-infer** | the census fleet (riir-infer Issues 1268/1321/1250) IS the checkpoint-measurement layer; `lattice_signature` + the zoo eval example already live in `katgpt-dec` here | **primary residue home** — the atlas unifies census outputs per checkpoint; GGUF/ternary extension of both the signature and any Theta probe stays gated by 706's economics |
| **riir-neuron-db** | Plan 319 experience-graph (1000-node lineage benchmark) + freeze/lineage envelope precedents | **feasible atlas storage home** (poc first, katgpt-rs-side) |
| **riir-train** | `data/BASE_MODELS.md` verified on disk (multi-table manifest, pinned source repo + revision per row, read @ riir-train `54b654c79b18`) — the declared-lineage edge source; Issue 733 dead-lane disposition = a candidate consumer; latent-opt recipes corroborated, no plan | **corroboration + edge source** |

## 6. Standing-verdict reconciliation (the 706 delegated verdict, checked live 2026-12-11)

The 706 verdict refused the *theta-200M fusion cell* (encoder embedding vs DEC-only vs
fused concat) with five reasons and three re-open triggers. Live check today:
(1) *consumer whose population is full-precision unquantized nets* — still none (rethink
serves Q8/F16 classification heads with no embedding need; Plan 487 not found in rethink's
plans — its Phase-2 N≥40 bar unverified, trigger (2) therefore NOT claimed met);
(2) *below-ceiling corpus* — still none built; the zoos remain at ceiling (training-free
floor 1.000). **No re-open trigger is newly met; the refusal stands.** What this session
adds that the verdict did NOT cover: the **atlas question** (lineage/fleet organization)
is a different question than the encoder-vs-DEC arms race, and it is answerable with the
already-landed modelless primitive — hence Issue 1267, poc-grade, no promotion claim.

## 7. Filing

- **Issue 1267** (`katgpt-rs/.issues/1267_checkpoint_atlas_kg.md`) — the atlas poc: DEC-signature
  + census-scalar node attributes over {WSL zoos 40 ckpts (re-download required, ~1.1 GB
  finals-only — the `.raw/i1263_zoo` work-dir was cleaned after 706), laya F16 heads, future
  safetensors fleet checkpoints}, declared-lineage edges from BASE_MODELS.md-class manifests,
  THE GATE (the atlas's actual lineage claim, size-matched within-architecture): within-
  trajectory EPOCH-row distance < cross-trajectory distance on one zoo's trajectory rows
  (~3 epoch checkpoints per trajectory, bounded `allow_patterns`, ~1.4 GB), ONE-SIDED
  permutation test (α 0.05, 10k permutations, seed 1267); the shape-tuple size baseline is
  NULL by construction there (identical shapes within an arch), so the signature must
  reject at α on its own; a fallback same-body/different-task contrast (resnet18-c10 vs
  c100, fc head excluded from the signature) is named for the day the epoch rows are not
  retrievable at bounded cost; 706's size-matched CROSS-architecture re-open bar stays
  UNDECIDED. GGUF/ternary nodes gated; 14-day close rule if no consumer adopts. Honest
  no-standing-consumer caveat carried in the issue; candidates named (riir-train Issue 733
  disposition, BASE_MODELS pin verification).
- **No plan, no promotion.** Muon-at-scale → Research 238 corroboration row. Latent
  optimization/refinement → recorded Path-0.5 deferral (needs their decoder; NiNo published;
  serving-unaffordable).

**Kinship (the challenge lineage):** this note is the SECOND owner challenge on Theta. The
FIRST (2026-12-08, commit `6b9404d2b`) challenged a Theta session that "deferred every
extraction but shipped no novel-fusion POC" — that challenge produced Issue 1263 → Research
706 (the POC + the delegated verdict). This session prices the trained-encoder lane against
that standing verdict and files the one residue it did not cover (the atlas).

**Weakest point (named):** Issue 1267 has no standing consumer — it is instrument-grade
with candidates, not a product surface. 1267's epoch-row gate tests lineage on a
size-matched within-architecture contrast; the cross-architecture size-vs-structure bar
(706's re-open lever) stays UNDECIDED.

## 8. Follow-up (2026-12-13) — theta-quant: the third-party quantization + quantized-backward kernel lane (priced; verdict unchanged)

> **Source:** dansolombrino/theta-quant — "Production quantization (BF16, FP8, SmoothQuant
> INT8, AutoRound W4A16, NVFP4) and fused Triton/Tensor-Core inference & refinement kernels
> for Weight Space Labs Theta models" — https://github.com/dansolombrino/theta-quant (MIT,
> cloned & read this session @ `9771fde45cdbc92ccaebdb231265a9c95a826fbe`;
> `theta_kernels/{linear,v3_ops,v4_ops,v5_mlp_gemm,fast_ops}.py`, `specs.py`,
> `quantize/exporters.py`, `docs/QUANTIZED_BACKWARD_AND_REFINEMENT.md`) + the 15-checkpoint
> HF collection https://huggingface.co/collections/dansolombrino/quantized-theta-weight-space-labs
> ({bf16, fp8-block-128, int8-w8a8-SmoothQuant+TorchAO, w4a16-AutoRound-g128, nvfp4-E2M1} ×
> {theta-3B, theta-1B, theta-200M}, each MIT preserving upstream Copyright (c) 2026 WeightSpace
> Labs). Third-party (not WSL); upstream model = this note's §1 Theta @ `7953fb4206bb`.
> **All numbers theirs, unreplicated here**; mechanisms cited below were byte-verified at the
> pin (docs-only claims marked "docs").

**What it is:** the kernel-engineering tier of the lane this note priced only at the model tier.
Production quantization of Theta's dense checkpoints (up to 7.15× disk: 13.07 GB → 1.83 GB
w4a16) plus a v1→v5 fused Triton/Tensor-Core package serving the two workflows that
**backprop through the frozen decoder** (`dW` never computed; only `dX = dY @ W`; backward+Adam
is ~60–76% of refine wall). The acceptance metric for every lossy arm is **gradient cosine vs
FP32** — the axis the fleet's lossy law (per-family retention on deployed-path behavior) does
not carry, because fleet lossy arms are inference-only. Scope note (not a revision): §1's
curation exclusion concerns Theta's INPUT population — what the 50k training set contained —
and stands unchanged; theta-quant quantizes Theta's OWN released checkpoints, a different
object. The §3 OOD premise (our league PQ2_0/ternary surface vs their dense distribution) is
untouched, and their quant variants remain compute/VRAM engineering, not a byte-exact codec —
the fleet digest pins still break under any lossy decode.

**Eight deltas over §1–§7 (each mechanism verified or quoted at the pin):**

1. **TorchAO INT8 collapse = the sharpest published engagement-failure specimen.** Stock eager
   TorchAO `int8-w8a8` posts the BEST step-0 forward metric of any 3B variant (55.20%, +0.26 pp
   vs FP32) yet 10 refine steps collapse it to 18.96% and 0/9 latent-opt seeds — eager autograd
   saved no core activations and propagated no valid `dX` (grad cos 0.885/0.501/0.758 on
   3B/1B/200M; `decode→refine` VRAM delta **+12–14 MiB**; backward time share **2.3–10.4%**;
   weight rel-L2 gets WORSE under Adam). The diagnostic canary PAIR (activation-VRAM delta +
   backward-time share) is the engagement-proof-first law (riir-infer AGENTS; the Issue-1124
   T1.5 lesson — prove the arm is reached in the posture being measured) with published
   numbers; the same shape as `drift_guard`'s exact-twin posture sampling. The same checkpoint
   wrapped with `theta-kernels` (the `linear.py:206` linear family) restores 60.34% and 9/9.
2. **Two-regime zero-`W^T` adjoint backward (v3; `linear.py:206` `zero_weight_transpose` branch,
   `v3_ops.py:1381` `fused_int8_adjoint_matmul`).** Fold the per-channel weight scale into the
   dY-side fused quant (`fused_mul_gate_quant_v3(dy, w_scale=weight_scale)`) and compute
   `dX = (dY·s_w) @ W_q` via NN-layout adjoint kernels, eliminating the lazily-cached requantized
   `W_q^T` (~1 byte/param of decoder core; −3.04 GiB @ 3B bs=2). **FP8 IMPROVES** grad cos
   (0.99978 vs 0.99975 — folding scales into dY beats a cached requantized transpose); **INT8
   regresses** (0.9886 — fixed linear precision cannot absorb outlier scales in dY), so INT8
   keeps `W^T` by default (docs). A clean corpus-shaped two-regime law: scale-folding works
   where the operand dynamic range is float, fails where it is fixed integer. (The FP8 gain is
   +0.00003 — inside re-run noise, quoted from their docs; the INT8 regression is the half
   that carries the regime signal.)
3. **Unpack-once vs never-unpack — a THIRD instance of the fleet's crossover law, published with
   NVFP4 numbers.** v4 replaces inner-loop W4 dequant with a reusable `~38 MB` `_W4_SCRATCH`
   INT8 unpack + cached <2 MB frozen scales (1.35–1.58× over v3, −0.7–1.4 GiB); NVFP4 stays
   compressed at load (2.2 GB VRAM, 1.7–5.5 s vs ~50 s CPU dequant) and decodes the packed
   NVFP4 byte bit-exactly to its FP16 pair on pre-Blackwell via inline PTX
   (`v4_ops.py:1661/1673`: bit-exact byte→(f16, f16) via `prmt.b32`+`lop3.b32`+`mul.f16x2`;
   their 0.999999 cosine is the END-TO-END read vs the exact-FP32-NVFP4 reference, not the
   decode itself); v5's 1-pass `unpack_nvfp4_to_fp8`
   (`v5_mlp_gemm.py:30–31`, zero extra VRAM) cuts NVFP4 unpack error 3.0× and recovers +0.27 pp
   7-net Vision. Fleet parallels measured in-house: the deletion-mask lane's Q2_0 2^16
   byte-pair LUT (`q2_apply`), CQ3 never-unpack CLOSED-NEGATIVE (falsifier fired, ~4.3× slower),
   and Batch-409's whole-matrix-unpack gate (R//E ≥ 256) — the published data lands on the same
   boundary: unpack-once-per-launch into scratch beats per-tile inner-loop dequant; never-unpack
   loses at these shapes.
4. **Overflow-proof lossy staging with a stated bound (`fast_ops.py:46`).** SM 8.9
   FP8→FP16-accum GEMM promotes to FP32 every BK=64 with an exact 2^-8 weight shift
   (448.0 → 1.75), bounding the worst-case partial at 64×448×1.75 = 50,176 < 65,504 —
   "mathematically overflow-proof" — and it RAISES grad cos above cuBLASLt `use_fast_accum`.
   A published instance of the lossy-surface promotion rule (per-family bars stated on
   deployed-path arithmetic, never aggregate metrics alone).
5. **Protected non-core precision = the per-family demote mask's construction-side twin
   (`specs.py:47` `ignored_linears` + `:111` non-core enumeration; `quantize/exporters.py:9`
   `modules_to_not_convert` kept bf16).** Only core attention/MLP linears go low-bit
   (97.05%/96.13%/93.12% of 3B/1B/200M); every conditioning, AdaLN, LAPE, sampler and I/O
   linear stays BF16 — they protect what carries latent geometry (the §1/706 concern), the
   same shape as `RIIR_PREFILL_F16B_FAMILIES` / the lossy-surface scoping law, on the
   quantize side instead of the serve side.
6. **Refinement actively heals quantization error** (docs §3.2): 10 latent steps close 74–87%
   of the step-0 quant gap (1B-w4a16: −15.53 → −1.95 pp, +20.89 pp; 3B-nvfp4: −1.10 → −0.30 pp;
   GPT-2 NLL gap +0.39 → +0.03 nats). The quantization-corrected counterpart of §1's
   refinement — and still the refused class for us (needs THEIR decoder + in-serving GD;
   §3's cost/OOD rows unchanged).
7. **Regime split, measured.** Theta windows are M=B×2048 compute-bound (~1120 FLOPs/byte) vs
   LLM decode M=1 bandwidth-bound; quantized-backward wins scale with M and LOSE at tiny M
   (200M bs=1: 16.88 → 18.62 ms — per-layer dY-quant launch overhead beats GEMM savings;
   `bf16+compile` fastest there) while small-M lanes get dedicated non-atomic L2-resident
   Split-K kernels (521 → 836 GB/s small-M FP8 HBM). The same crossover law the fleet measured
   on its own small-M lanes, now with an independent published anchor.
8. **Measurement-honesty trio.** (a) zero-leakage calibration: 128 fixed-seed weight windows
   from 26 open models across 4 arch families, SHA-256 manifest, hard `check_no_eval_leakage`
   (`specs.py:130`) vs WSL's eval suite — the grammar-not-answers doctrine embodied in code;
   (b) gpu-unlock disclosure (GeForce FP32-accum unlock active on all Ampere/Ada benchmarks,
   outputs bit-identical, speedups over BF16 labeled conservative lower bounds); (c) a
   blog-alignment audit that caught its OWN harness divergences — wrong ViT-S checkpoint,
   GPT-2 `state_dict` double-counting the tied `lm_head` (the tied-weights class), 3 vs 10
   seeds — re-ran aligned and kept the divergent tables disclosed.

**Per-family fusion delta (extends §5; only rows with NEW evidence):**

| family | new evidence | verdict |
|---|---|---|
| **riir-infer** | lossy-lane intel: grad-cos acceptance metric + engagement canaries (1), zero-`W^T` two-regime (2), unpack-once crossover corroboration for `deletion_mask`/CQ3 context (3), overflow-proof f16-accum staging vs `prefill_f16b`/`drift_guard` (4), protected-family scope (5) | **lane-intel recorded** — no lane re-opens on this note alone; CQ3's re-open bar stays a CLASS change |
| **riir-refine** | one measurement-honesty corpus candidate: "a lossy-autograd arm proves engagement by activation-memory delta + backward-time share, never forward-only output" (1) | **annotation only** — no Rust fixture authored this session, no proof path ⇒ ungoat discipline (no batch filed) |
| rethink / instinct / reflex | §5 rows already verdict not-transferable; nothing here adds a serving/decision surface | unchanged |

**Verdict:** NO new filing. §3's serving-codec refutation and the 706 encoder-fusion refusal
stand — theta-quant quantizes THEIR dense checkpoints for compute/VRAM, it is not a byte-exact
codec, and no consumer/cost/profit axis moves. This section is the record of the kernel-tier
evidence and its lane-intel; the strongest unfiled candidate (delta 1) stays an annotation per
the ungoat law (no runnable proof path authored ⇒ no graded rule).
