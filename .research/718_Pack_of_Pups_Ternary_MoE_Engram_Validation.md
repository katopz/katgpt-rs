# Research 718 — Pack of Pups: production validation of the Engram hybrid, and the byte-patch fusion map
**Status:** Distilled 2026-12-19. External corroboration + fusion-map note (Gain). No new default, dep, or feature. Vendor-reported numbers; first checkpoint; weights license unverified at note time.

## TL;DR

Loyal AI's [Pack of Pups](https://loyal.ai/packofpups) (2026-12-17) is the first third-party **production** instantiation of the two-axis hybrid Research 278 distilled: conditional computation (a ternary MoE — 256 experts/layer × 40 layers, 9 active → 3B of 35B params) + conditional memory (a **20.5B-entry "Engram" lookup table**, ternary, 4.42 GB, queried from the last few tokens). Base: Qwen 4 35B-A3B (Apache 2.0), ternarized to 16.05 GB total (claimed ~92% score retention on agent tasks: τ²-bench 78.8 vs Qwen 35B's 79.9). The new deltas our stack does NOT yet have: (a) **ternary Engram entries** — at the vendor's own figures (4.42 GB × 8 ÷ 20.5B entries ≈ **1.72 bits/entry**, vs 32-bit f32 slots ≈ **18.6× compression** vs f32, ≈ 9.3× vs f16), (b) **SSD-streamed Engram serving** (3.4 GB RAM CPU posture; Apple Watch Ultra 4 boot), (c) the **trained-jointly** Engram posture (pretrained with the table — ours is post-hoc only). The fusion with our pixel RGB byte-patch engine (Research 710): the byte stream needs no tokenizer compression, so Engram-style n-gram conditional memory keys on RAW byte patches; two postures exist — post-hoc Engramer corrections (Bench 1008 probed, small-scale positive, T3 pending) and a trained Engram lane (riir-train-bytepatch trainer already mints).

## Provenance

- **Source:** vendor product page [loyal.ai/packofpups](https://loyal.ai/packofpups) (fetched 2026-12-19). **Not a paper.** No technical report, no benchmark harness disclosure. Scores are vendor-reported from "the first checkpoint" and self-declared unrerun since a factuality update — treat every number as a claim, never a datum.
- **Weights:** `LoyalAI/Pack-of-Pups` on Hugging Face (open download per the page). The page credits the BASE (Qwen 4 35B-A3B, Apache 2.0) but does not state Pups' own weights license — **verify the HF card license before any lane, seat, or distill** (adoption fail-closed per the corpus-licence-ledger law).
- **Ecosystem:** a community bit-exact GGUF repack exists (`DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF`) **plus a llama.cpp patch** — local serving is feasible without Loyal's own runtime, via a patched llama.cpp. Third-party PTQ1_S ternary format, not our PQ2_0.
- **No workspace prior distillation of Pack of Pups** (grep `packofpups|pack of pups|Pack of Pups` over `**/*.md` → zero hits before this note).

## What it is (components, one line each)

| Component | Pack of Pups | Our substrate | Delta |
|---|---|---|---|
| Conditional computation | Ternary MoE: 256 pups/layer, 9 active, 3B active params of 35B | Our league model is DENSE ternary (Bonsai-2.5-27B PQ2_0, GDN); no ternary-MoE kernels in riir-infer | A rival ternarization of a Qwen MoE — the recipe class our league lane could mirror |
| Conditional memory | "Engram": 20.5B ternary entries (4.42 GB ≈ 1.72 bits/entry — 18.6× vs f32, 9.3× vs f16), last-few-tokens lookup, part of pretraining | Research 278 / arXiv:2601.07372 distilled + `katgpt_core::engram` (`EngramTable`, f32 slots, Zipfian plasma/warm/cold hierarchy, `ColdFetcher` seam); Engramer = post-hoc sparse residual (Research 716) | **Ternary entries** (~18× vs f32), **streamed from SSD**, **trained jointly** |
| Serving posture | Engram + inactive pups on SSD; 3.4 GB RAM CPU @ 14 tok/s decode; H200 GPU ≤13.3 GiB @ 108 tok/s | plasma→hot→warm→cold→freeze tiering; deterministic addressing → prefetch (paper: 100B-entry table to DRAM <3% penalty) | Production proof the tiering economics hold at 20B-entry scale |
| Model class | Assistant/agent tasks (τ²/τ³-bench, BFCL — tool calling) | decision-serving family (reflex/instinct/rethink) serve choices, not free-form agents | A candidate LOCAL backbone for decision-family lanes, gated on runtime + license |

## Fusion map — the closest cousins (read, not title-judged)

1. **Research 278** (`278_Engram_Conditional_Memory_Latent_Lookup_Fusion.md`) — the Engram paper itself (Peking U. + DeepSeek-AI, arXiv:2601.07372). Pack of Pups does not extend the paper; it VALIDATES the two-axis thesis at 35B production scale (byte split: pups ≈ 54%, Engram ≈ 28% of model bytes — a byte share, not ρ; see the labeled-rough datum below). Also validates the offload claim empirically (DRAM/SSD resident, GPU ≤13.3 GiB).
2. **Research 716** (`716_Engramer_Sparse_Residual_Memory.md`, user-attached) — Engramer is the POST-HOC half: suffix-keyed sparse residual corrections over a FROZEN model, decline-on-empty. Pack of Pups' Engram is the TRAINED half (table learned in pretraining, no decline law — the router always looks up). These are complementary postures of the same conditional-memory axis; Pack of Pups is evidence the trained half scales to 20.5B entries. No change to the Engramer verdict (its reflex lane already closed NEGATIVE, bench 215).
3. **Research 710** (`710_Pixel_RGB_Chained_Head_Fusion.md`) — the pixel RGB byte-patch engine (`pixel-rs`/`pixel-omni-rs` frozen ports; `riir-infer-bytepatch` runtime landed; `riir-train-bytepatch` trainer with verified deterministic mints). Its SCoL follow-up + **Bench 1008** already probed Engramer-STYLE sparse corrections on the pixel-omni byte stream: a static 64-row correction table cut mixed loss 0.008959 → 0.007193 bits/symbol on the frozen demo checkpoint — small-scale positive, no promotion, the T3 real-checkpoint comparison still required.

One design-space datum, LABELED ROUGH: the pups' byte split puts the Engram table at ~28% of MODEL BYTES (4.42/16.05 GB) — a byte share, NOT comparable to the Engram paper's ρ≈20%, which is a share of the PARAMETER budget at iso-compute; mixing ternary-table bytes with ternary-expert bytes makes this a rough existence datum only ("the table is a large share of the shipped model"), never a ρ estimate.

### The novel fusion the owner asked about: Engram × pixel RGB byte-patch

Pack of Pups' Engram keys on token n-grams and pays a tokenizer-compression pass (NFKC+lowercase, 23% vocab reduction). **The byte-patch engine makes that pass unnecessary**: the "tokens" ARE raw byte triples (RGB channels = successive UTF-8 bytes), so conditional-memory keys are raw byte n-grams with no vocabulary to compress — the cleanest possible Engram surface. Two postures, matching the three-track law:

- **Track a (modelless, post-hoc):** Engramer sparse residual corrections over the FROZEN pixel engine, decline-on-empty protecting the base. Bench 1008 is the small probe; the named next step in 710 stands: the T3 real-checkpoint cell. Pack of Pups adds NO new mechanism here — it raises confidence that lookup-shaped memory is the right axis for stereotyped byte patterns.
- **Track c (trained):** pretrain the byte-patch model WITH a learned Engram table (the Loyal shape at byte level). The trainer (`riir-train-bytepatch`) and the chained RGB head (one hidden state feeds three 256-way conditionals) both exist; a byte-level n-gram table between layers would be one new module + the training loop wiring. **This is a riir-train Path 0.5 plan candidate, not a katgpt-rs note item** — file there when the owner picks it up.
- **Ternary table entries** (frozen-or-trained tables ONLY): our `EngramTable` stores `Box<[f32]>` slots. A ternary variant (−1/0/+1 + per-slot scale, or PQ-style packed ternary like the pups) compresses **~18× vs f32** (1.72 bits/entry vs 32). **Scope is deliberately narrow — this is NOT "either posture"**: (i) the Loyal shape — tables frozen at mint or trained-then-frozen; (ii) Engramer's post-hoc track (R716) mutates entries by SMALL amounts, and a −1/0/+1 grid loses every sub-step update — so an online-updated ternary table needs an explicit re-quantize-on-commit rule (quantize only at snapshot boundaries, count deltas in f32 between commits) or it is out of scope. **Gate rows**: (a) lookup-parity (bit-exact decode or pinned-drift) + memory + latency vs the f32 incumbent; (b) **commitment format** — `EngramTableId` is BLAKE3 over table contents and the chain side casts it to bytes (`riir-chain` `engram_commit.rs`), so a ternary table changes the committed bytes: the commitment format must version (old IDs refused loud, never silently re-hashed) and riir-chain is a named consumer of that format bump. A katgpt-core primitive candidate behind a feature flag, per the discipline.
- **Streaming serving:** `ZipfianCacheHierarchy` + the `ColdFetcher` seam already model the plasma/warm/cold tiering; Pack of Pups is the production existence proof that the cold tier can be an SSD page-cache. No new code implied — a measurement posture at most.

## Consumer checks (per-family fusion rows — greps run this session)

| Family | Surface grep actually run | Verdict |
|---|---|---|
| **refine** | `Engramer`/`EvolveRecorder` already covered by R716's ledger (edit sequences ≠ next-token frequencies — no policy change); kernel/rust_perf mining needs a runtime source and Loyal's runtime is closed (weights only) | Not-transferable now. Watch row: the community llama.cpp patch + GGUF repack are future distill sources (external mining lane), not today |
| **rethink** | `ThinkLeg`/`ESC_REMOTE`/`RemoteLane` over `riir-rethink/src/*.rs` — the ESC think leg has exactly two postures (Local encoder / Remote hosted v1-decision_wire lane); a loopback decision_wire server mechanically plugs into `RemoteLane` | **Candidate (gated)**: a local Pack-of-Pups think-leg changes the serving economy (no API cost, private data) for FLAGGED escalations only (low rate — a resident 16 GB model for low-rate think legs is an honest trade only if it serves other lanes too). Gates: weights license verified; a serving adapter speaking v1 decision_wire (llama.cpp+patch or native ternary-MoE kernels, which do not exist in riir-infer today); the digest law + A2 same-engine-class laws hold. NOT armed; file as a rethink issue if the owner wants the lane |
| **instinct** | `LaneBackend`/`ExtBoots`/arena over `riir-instinct/src/*.rs` — the arena already seats LLM-only comparison lanes and marks modelless-N/A suites | **Candidate (comparison-only)**: an arena/harness record row vs Pack of Pups would be a comparison datum, never a modelless arm. Low priority: the suite set is text classification/decision suites, not tool-calling — Pack of Pups' claimed edge (agent tasks) is least visible here |
| **reflex** | the harness lane registry (mammoth/CLM/GLiNER/AgentJev/Drex/d1/Jeva subprocess-or-serve lanes) — a `--packofpups` lane is the same shape (loopback serve URL + suite scoring) | **Best first home (comparison lane)**: public arena, honest comparison posture, G5 n/a (no laya), license gate first. The τ²-style agent benchmarks it claims are NOT in our harness — our suites would measure it on OUR distribution, which is the point of a comparison lane |

**Two-sided check (fusion priority ladder §1):** for the rulewright — no surface today (closed runtime; the weights alone carry no fixer signal). For the decision-serving self-evolve loop — yes: a local open-weights backbone at ~92%-of-teacher quality is exactly the ESC think-leg economy question (hosted mammoth-1 API cost → local resident model), and the reflex comparison lane is the honest measurement of that claim before any rethink seating.

## Stationary-surface check

Pack of Pups is a frozen artifact (weights + table at a checkpoint) — no dynamics signal is being wired anywhere in this note; every consumer row above is a LEVEL posture (candidate lanes, comparison seats). The Engramer half of the fusion keeps its own dynamics discipline (online counts mutate → R716's transactional law unchanged).

## Verdict

**Gain (corroboration + fusion map).** No Super-GOAT: every mechanism is published (Engram = arXiv:2601.07372, distilled R278) or shipped here (ternary league lane, Engramer port, byte-patch engine). What this input contributes: (1) third-party production validation of R278's two-axis hybrid at 35B scale, (2) three concrete deltas worth candidate issues (ternary EngramTable, byte-level trained Engram → riir-train plan, decision-family backbone lane — each with its proof path named above and its gate: lookup-parity/memory/latency GOAT; T3 pixel cell; license + adapter + digest law), (3) a league-adjacent datum (a rival ternarization of a Qwen MoE at 92% claimed retention — our league lane ternarizes DENSE models; the MoE recipe class is unexplored on our side).

**Track separation:** the modelless track gains the ternary-table primitive candidate + the T3 post-hoc cell; the trained track (byte-level Engram pretraining) routes to riir-train per Path 0.5 and does NOT cascade from anything here.

## Weakest point (named)

Every quality number is vendor-reported from an unauditable first checkpoint, with the weights license unstated on the product page — the 92% retention claim, the memory figures, and even the exact Engram integration (is it the DeepSeek architecture verbatim, or Loyal's own variant?) cannot be verified from the page. The HF card + the community GGUF repack are the next verification steps before ANY lane work. Second weakest: our inference stack has no ternary-MoE kernels, so even with weights in hand the serving rows stay gated on llama.cpp+patch or new kernels.

## Cross-refs landed this commit

- R278: one cross-ref line (production validation) — ADDED this commit (verified by grep `Pack of Pups` in the file).
- R710: one ledger line in the historical ledger (Pack of Pups corroboration; T3 cell unchanged) — ADDED this commit.
- R716: one row in the prior-art signal-difference table (the trained-half posture distinction) — ADDED this commit.
- `.highwater` bumped to 718 in the same commit as this note's allocation.

## Delta 2026-12-20 — the note's two named verification steps both LANDED

The "Weakest point" section named the HF-card license and the community GGUF/patch as the next verification steps; both are now first-hand (riir-infer-watch, the m3-local POC repo this note spawned, plan 001):

- **License CLOSED** (the adoption gate): HF card states Apache-2.0, Pups ← Qwen4-35B-A3B also Apache-2.0 — adoption lawful; recorded in the POC repo's `.research/001_weights_provenance.md` with the P0b hash pin (upstream `SHA256SUMS` 149/149 verified first-hand; download 153 files / 15 GB).
- **Native format READ + proven bit-exact decode** (P1b + P2a, commit `fe857c6`): the distribution's own `unpack.py` is the complete spec (ternary 5-per-byte, per-256 scales + 2-bit step codes, 512-Hadamard + signs, Engram `.tern` rows+fp16 scale, 8-bit codes−127); a zero-dep Rust reader decodes it BIT-EXACT vs a hooked copy of unpack.py (46/46 parity rows: 201M ternary digits, lookup shards, q8, raw, constants all zero differing bits; post-Hadamard expert output inside a corrected drift band, 0.024% bf16 straddle ≤ 0.5 row-scale ulp — the as-registered element-relative metric fired as a falsifier, metric misspecified not decode, arc in the POC repo's `.benchmarks/001`). Format facts of record: `.ratio` = 1 byte/16 trits; the router (`mlp.gate.weight`) is RAW BF16, not q8 — full-precision routing.
- **Second-weakest point materially advanced**: the community lane is concrete (PrismML-Eng/llama.cpp branch `prism` + the GGUF repo's patch; Metal lacks the PTQ1_S type → CPU-only on our side; ARM lane untested upstream — the P2b oracle ladder is pre-registered with a local-conversion cost, FFN-input tap, basis pin, and per-oracle bands; delegated verdict `b281dca0` r1 REVISE → r2 AGREE, commit `f96f972` + `35bc15f`).
- **New serving lead for the streaming/tiering row (P3)**: the GGUF stores expert weights in the ROTATED basis and applies the 512-Hadamard + sign vector to ACTIVATIONS per token (`explicit-post` signs) — streaming may skip the per-token weight-side rotation entirely (rotate the activation slab once instead). Equivalence must be pre-registered (per-row sign order) before any switch; parked as a lead, no code.

Everything else in this note stands unchanged.
