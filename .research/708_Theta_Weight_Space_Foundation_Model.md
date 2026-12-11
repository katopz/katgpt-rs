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
offline only. (4) **Profit axis** — feeds none of seal-*/rethink/refine/infer (the 706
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
