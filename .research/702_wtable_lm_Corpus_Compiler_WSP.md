# Research 702: wtable-lm — the LLM-Designed Corpus-Statistics Compiler (WSP's from-scratch arm at LM scale)

> **Source:** Youngseong Kim, "A Language Model Architecture Whose Initial Weights an LLM Can Write as Code", preprints.org manuscript [202611.3172](https://doi.org/10.20944/preprints202611.3172.v1) (submitted 2026-11-27, posted 2026-11-30, **NOT peer-reviewed**, CC-BY 4.0). Code **MIT** at github.com/Kim-Ai-gpu/wtable-lm, cloned to `katgpt-rs/.raw/wtable-lm`, **PIN `970a1fccdac7418212d12cf8ecb7e3737c11b520`** (tip at inspection 2026-12-02; 65 objects, single author). All numbers below are SELF-REPORTED, backed by committed `results/` JSONs (spot-checked this session: `_test_bpb_1024` tok_ppl 16.4278, edit-run hp `{tau 0.93, center false, margin 1.5, window 64}`). **The T/B checkpoints and the 7.96 GiB table bank are NOT released** ("Links will be added here").
> **Date:** 2026-12-02
> **Status:** **Gain** — note = the durable artifact; 2 issues filed with pre-registered falsifiers (riir-instinct `.issues/034` channel-taxonomy PoC; riir-train `.issues/726` recipe candidates); 2 evidence cross-refs landed (Research 278, Research 677). No new primitive (every component is published; our ports of the load-bearing ones already ship).
> **Related Research:** 648 (WSP parent), **677 (codehygiene — the from-scratch compiler arm; this paper externally evidences its cell at ~400× scale)**, 671 (dspy-wsp), 676 (AHA), 690 (Looped WSP), 696 (LoomFormer), 653 (twinarm consumer fusion), **278 + 299 (Engram — the paper's injection block is that published mechanism)**, 650 (sweep)
> **Classification:** Public

---

## TL;DR

wtable-lm is a **composition of published components** presenting itself as a novel "weights-as-code" architecture: an LLM (author-stated: Gemini 4 Neon) *designed* a deterministic compiler that turns 31.8B FineWeb-Edu tokens (shards 0–41) into a 7.96 GiB bank of 18 sparse hash-table channels (>97% of stored bytes; values are plain counting + PPMI/SVD-128 geometry — no gradient anywhere in them); a 103M GQA transformer trains on top of the FROZEN tables (10B tokens, learns per-position gates over the channels + one mid-depth "Engram block" feeding table hits into the hidden stream); an EditOverlay then adds facts as RECORDS (subject-span trigger + cosine-key gate ≥ 0.93 + answer-token logit push), never touching weights or tables. Headline numbers (self-reported): token PPL 16.43 vs 17.88 parameter-matched baseline; +1.24 mean zero-shot over 10 tasks; 10k sequential WikiBigEdit edits at 99.9% update EM / 97.4% rephrase / 98.2% loc-keep / ΔPPL +0.0004 / 12 ms per fact, while FT/LoRA collapse (≤36.3% EM, PPL >1000).

For THIS stack the value is threefold and none of it is a new primitive:
1. **External evidence for two open cells of ours.** The WSP family's from-scratch compiler arm (677) is now evidenced at LM scale — and codehygiene's demotion bars (the 10 ms cost claim) do not transfer, because wtable's tables are LOOKUPS, not matmuls. The Engram injection (278/299, G6 deferred) gets independent LM-scale confirmation (their per-position gates + one mid-depth injection block lifted PPL ~8% at 103M).
2. **The twinarm channel taxonomy** — a concrete, cheap, referee-gated upgrade for the twinarm/NBSVM bag vocabulary (unigram+bigram → +skip-gram +concept-geometry channels), filed as instinct Issue 034 with the standing winner law as the pre-registered falsifier.
3. **The strongest external datum yet for the freeze/thaw-over-fine-tuning law** — records-outside-weights dominated weight edits 99.9% vs 36.3% EM on the paper's own benchmark, and the paper's OWN negative result (writing facts INTO the tables: 4.8% EM, template collisions) is the "frozen core + boundary records" pattern measured.

## 1. Source core findings (read at the pin)

| Aspect | Finding |
|---|---|
| Compiler (the "weights as code") | An LLM designed it (paper's claim: **Gemini 4 Neon — author-stated, unverified**; the channel list, hashing, key retention, value encodings — one-shot, unswept constants); VALUES are deterministic corpus statistics over 31.8B tokens: C++/OpenMP map-reduce (19 workers), merge 5.4 h/30 GB VM. Compile shards 0–41 vs train shards 42+, val/test excluded **by hash** — disjointness is enforced at build, not promised |
| 18 channels | 5 n-gram (last 1–5 tokens) · 3 skip-gram (bounded gaps) · 2 synonym-cluster · 2 concept-association (PPMI + SVD-128 co-occurrence geometry) · 2 rule channels (PHRASE:/PAIR:/DEL_* text, hot-swappable at runtime) · 4 dynamic in-context (induction/cache/repetition) |
| Hash | 64-bit SplitMix, **bit-identical in NumPy (compiler) and PyTorch (runtime)** (`hash_ops.py`) — exactly our twin-pin discipline; our SplitMix64 home ships (`katgpt_types::rng`, `katgpt-assign/src/rng.rs`) |
| Network | 103M GQA + QK-norm + RoPE; Muon (2-D) + AdamW, warmup-stable-decay; learned per-position gates mix the 18 channels into logits; ONE mid-depth Engram block (after layer 4) feeds table hits into the hidden stream; both T and B init embeddings from the compiler's SVD-128 geometry (`svd128.npy`) |
| Results | T 16.43 vs B 17.88 token PPL (2,000 held-out docs; word-level 46.4 vs 52.1); +1.24 mean zero-shot (10 tasks; largest on association-heavy: SciQ +3.4, ART +2.5, CSQA +2.0); tables ≈ 1.5× parameters by the Kaplan scaling law |
| EditOverlay | record = (subject spans + word-boundary tables, final-hidden-state key at the answer position, answer tokens); fires iff subject verbatim in last 64 tokens AND cos(h_t, k) ≥ 0.93; pushes stored answer +1.5 above current top logit, token-by-token; replace-on-collision; 12 ms/fact (T4 fp16) |
| Editing results | 10k sequential WikiBigEdit T1: update 99.9 / rephrase 97.4 / persona 89.9 / loc-keep 98.2 / ΔPPL +0.0004 / dev-9 unchanged (51.68 vs 51.69 before) |
| Negative results | **facts written INTO the tables: 4.8% EM** (question templates collide — hence records live OUTSIDE tables); FT 34.3 / LoRA 23.9 / LoRA-merge 22.6 EM with PPL +202…+20,899 |
| Honesty (the author's own) | The edit layer is classified into the retrieval/side-memory family (GRACE, WISE) differing by: no training, answers as tokens, subject-span trigger; "These results show a strong editing method on T. They do not show that tables make editing easier"; limitations: verbatim subject only, verbatim answers, no reverse/multi-hop |
| Honesty (ours) | Title framing oversells: the LLM wrote the compiler DESIGN; the weight values are corpus counts any engineer could specify, from one-shot unswept constants. Editing baselines are weak — no SERAC/GRACE/WISE rows, only FT/LoRA (the family the author himself names is absent from the table). 99.9% update EM is partially by construction (a keyed record with a firing gate trivially retains its own edits; the informative metrics are rephrase 97.4% and loc-keep 98.2%). Preprint, self-reported, checkpoints unreleased |

## 2. Path 0 inventory (advocate-merged; signal-diffs run per §3.6)

Panel: No-GD advocate + model-based advocate (session records in the verdict provenance). Every component maps to published prior art or shipped substrate:

| Component | Analog/extracted | Verdict |
|---|---|---|
| Engram injection block | **Published** — Engram, Cheng et al., arXiv:2601.07372 (DeepSeek-AI, 113 cites); our port SHIPS: `katgpt_core::engram::fuse_into_hidden_state`, Plan 299 (G1 48 ns/retrieval, G2 ρ=1.0, G4 identity — default-on via the Issue-039 chain), Research 278. wtable's "Engram block" uses the name and the mechanism | Covered (port ships; G6 still ours to run). wtable = independent LM-scale confirmation |
| Frozen-corpus n-gram tables + co-trained consumer | **Published** — kNN-LM (arXiv:1911.00172, 1,571 cites), LookupLM (arXiv:2104.04552), and the closest cousin already recorded in Research 278's cross-ref: modded-nanogpt PR #367 "n-gram-hinted LM" (exact-match n-gram hints from the FROZEN training corpus, metadata-trusted, consumer co-trained) | Covered as a class; wtable's delta is channel breadth + the LLM-designed compiler, not the tables |
| Channel gates (trust per channel) | Our decision-serving grammar already holds the shape at lane scale: lanes answer candidates-with-scores and a fitted/trained trust layer decides (H2 prior fusion, ESC worthiness, SigmoidGateCalibrator). wtable = the same shape at token-channel scale | Shape-level corroboration; no new primitive |
| Record edit layer | **Published family** — SERAC (Mitchell 2022, gradient-free memory-based editing), GRACE (Hartvigsen 2023), WISE (Wang 2024) — the author names it himself. wtable deltas: zero training, answers stored as tokens, subject-span trigger. Signal-diff vs OUR overlays: `weight_edit_overlay` (Issue 980) edits WEIGHTS deterministically — different class; refine `traj_store` stores OUTCOME evidence for rule selection — different signal; reflex corpus lease/drafter ingests corpus ROWS, not curated fact records with guarantee semantics — different, but **no current consumer** in our decision lanes needs guaranteed fact-firing, so E3 is recorded here, not filed | Recorded (fusion idea, novelty TBD, consumer-gated) |
| Channel taxonomy for bag features | twinarm/NBSVM bags = unigram+bigram FNV-1a 2^17, L2-normalized, dispatched through `BagConvention::{Count, Presence}` (`specialist.rs:137`; Presence = the Issue-579 nbsvm v2 winner, seated `banking77_nbsvm_v2.bin`). wtable's channels add skip-gram (bounded gaps), synonym/concept clusters (SVD-128/PPMI geometry), rule channels, in-context channels. **Signal-diff: genuinely narrower today — NOT covered.** In-context channels do not transfer to bag scorers (no positions); rule channels already have an instinct analog (the lane/artifact system) | **Actionable → riir-instinct `.issues/034`** (PoC, winner-law gated, falsifiers pre-stated) |
| SVD-128 corpus-geometry embedding init | Classic lineage (LSA/word2vec-init); the paper's cleanest ablation (BOTH arms init from the same geometry). Our encoder specialists (laya lane) + ternary drafter arm do not ship it | **Actionable → riir-train `.issues/726`** (recipe PoC, falsifiers pre-stated) |
| Muon + warmup-stable-decay | **Muon SHIPS**: `riir-train/crates/riir-train-engine/src/optimizer_lora_muon.rs` (LoRA/ternary arms, Plan 296/299 lineage). NOT shipped: the WSD (warmup-stable-decay) schedule in the small-lane retrainers — that schedule is the only new variable | **Partially actionable → riir-train `.issues/726`** (WSD-only scope; Muon reuse, no re-implementation) |
| Compile/train shard disjointness + hash-excluded eval | Our contamination law owns this (echo-gate + leak-scan, grammar-not-answers; blake3-digested dataset fetches). Second independent source running the same discipline | Covered (corroboration only) |
| SplitMix hash parity (compiler ↔ runtime) | Ships: `katgpt_types::rng` designated home + `katgpt-assign` twin (twin-pin test `splitmix64_twin_pin.rs`) | Covered |
| Negative-coverage proof | Greps run this session (terms + scopes in §5): `splitmix`, `bag_into|skip_?gram`, `engram`, `corpus_lease|ppmi|pointwise_mutual` across `**/*.{rs,md}`; internal-first grep `wtable|202611\.3172|weights-as-code|Kim-Ai-gpu` across `**/*.md` → **zero .research/.plans hits**; 13 md hits read — all seal legacy-game-table content, unrelated (false-positive class disclosed) | Evidence of absence, instrument live (the engram/splitmix greps hit known-present strings) |

**WSP author-class map update (677 §4's map +1):** LLM edits (648) · LP/MEMIT/Ising solves (664/659/668) · probe-guided repair (649, refuted) · self-supervised loop (676) · writer-LLM decision heads (671) · deterministic spec compiler (677) · **LLM-designed corpus-statistics compiler (this paper — author=LLM for the DESIGN, values=deterministic counts)**.

## 3. Verdict

**Track a (modelless): GAIN.** Q1 no-prior-art: NO — every component published (Engram, kNN-LM/PR-367 class, SERAC/GRACE/WISE, count-based init); Q2 new behavior class for the stack: NO; Q3 selling point: NO standalone ("our tables are 97% of bytes" is not a capability); Q4 force multiplier: YES (family evidence + twinarm fusion + engram evidence). 1/4 hard ⇒ **not Super-GOAT, not GOAT**; the durable artifacts are this note + two falsifier-bearing issues.

**Track c (training): Path 0.5 — regime-mismatched as a whole, applicable at the margins.** The pretraining recipe (103M @ 10B, one A100, GiB table bank, Kaplan 1.5× equivalence) has **no home** in any shipped pipeline — explicitly NOT adopted. Two recipe items ARE testable at trivial cost on shipped lanes (SVD-128 embedding init; Muon+WSD schedule) → riir-train `.issues/726` with pre-registered falsifiers. Per-house-law imports: **never import their constants** (τ 0.93, margin 1.5, window 64 are one designer's unswept picks — re-fit on cal locally); per-position gates coarsen to per-channel or die at the gate.

**MOAT gate:** katgpt-rs — evidence + fusion map, no new code (the load-bearing ports ship). riir-instinct — consumer-first moat (priority #1): the channel-taxonomy PoC rides the twinarm winner law, seconds per domain. riir-train — training moat: two recipe PoCs, falsifiers pre-stated, LOW priority. Public/private: all three filings public-facing repos carrying only public information (the trainer mechanics are public code in riir-instinct; no rethink/ESC/moat content).

## 4. The freeze/thaw + cached-trajectory reading (the owner's question)

The question this distillation was filed under — can knowledge live outside the weights, and does that reading map onto our freeze/thaw envelopes and cached-trajectory stores? — the paper measures it:
- **wtable's tables are a frozen corpus-statistics artifact** (compiled once, frozen through training, hash-addressed, hot-swappable rule channels) — our A1/A2 shape at 8 GiB. Its edit layer is **records outside the frozen core** — exactly the frozen-core + boundary-update pattern (`MerkleFrozenEnvelope`, lane-slot monotonic swaps, traj_store).
- **The measured dominance** — records 99.9% EM vs weight edits ≤36.3% with catastrophic PPL damage — is the strongest external quantification to date of our freeze/thaw-over-fine-tuning law, and the paper's facts-into-tables failure (4.8%) is the same lesson our `weight_edit_overlay` lane learned structurally: facts and statistics want SEPARATE stores.
- **Cached trajectory** (refine traj_store) is the same thesis at decision scale: outcome records consulted at runtime, Elo/Beta latent updates, zero base-weight mutation. wtable is the LM-scale instance of the class.

## 5. Greps + provenance

- Clone: `katgpt-rs/.raw/wtable-lm` @ `970a1fccdac7418212d12cf8ecb7e3737c11b520` (depth-1; removed at the filing commit). License: MIT. Paper: CC-BY 4.0 preprint.
- Code greps (all `**/*.rs` unless noted): `splitmix|SplitMix` → katgpt-assign rng + designated home (covered); `bag_into|skip_?gram|skipgram` → twinarm/NBSVM bags, **zero skip-gram** (not covered); `engram` → katgpt-core engram + Plan 299 + riir-chain 007 (covered, port ships); `corpus_lease|lease_corpus|ppmi|pointwise_mutual` → KAT corpus-lease ECONOMICS only, **zero PPMI feature code** (not covered).
- Internal-first grep (`**/*.md`): `wtable|202611\.3172|weights-as-code|Kim-Ai-gpu` → 13 hits, zero in any `.research/`/`.plans/`; all hits are seal-game-editor/seal-online-site legacy-game-table content (read, unrelated; case-insensitive substring false-positive class).
- §4 external searches: Engram arXiv:2601.07372 (113 cites, official repo deepseek-ai/Engram); kNN-LM arXiv:1911.00172 + LookupLM arXiv:2104.04552; SERAC (ICML 2022) / WISE (arXiv:2405.14768) / GRACE — the editing family the author self-classifies into.

## 6. Caveats

- Preprint, not peer-reviewed; results self-reported in committed JSONs; **checkpoints + table bank unreleased** — nothing here is reproducible beyond the code path.
- The editing comparison set omits the very family the author classifies the method into (SERAC/GRACE/WISE) — the 99.9%-vs-36.3% gap is against FT/LoRA only. The honest reading: memory-based editing dominates weight editing (known since SERAC), and wtable's deltas are the trigger/gate/storage details.
- Their PPL evidence for the engram injection is next-token PPL at 103M — G6's actual gate (LogitLens divergence at layer 5 in a live pipeline) remains ours to run in riir-ai.
- Softmax sites in their attention/gates are theirs; every port or adoption in this stack stays sigmoid.

Session: zed-research-wtable@m3, epoch 1796206839
