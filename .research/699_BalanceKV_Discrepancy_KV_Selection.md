# Research 699: BalanceKV — Discrepancy-Balanced Streaming KV Selection (the Bound-Carrying Geometry-Only Selector)

> **Source:** Kochetkova, Sheth, Han, Zandieh, Kapralov (EPFL / KAIST / Google Research) — "Streaming Attention Approximation via Discrepancy Theory", arXiv:2502.07861 (Feb 2025; v3 Mar 2026; **NeurIPS 2025**; v1 title "BalanceKV: KV Cache Compression through Discrepancy Theory"). CC BY 4.0. No public code release found (searches 2026-11-30; a port works from the paper's Algorithms 1/2/4).
> **Date:** 2026-11-30
> **Status:** RECORD — **Gain verdict, issue-only filing** ([katgpt-rs `.issues/1256_balancekv_balance_arm_port.md`](../.issues/1256_balancekv_balance_arm_port.md)); pull-gated like Plan 585 / riir-ai 882. Resolves distillation lead katgpt-rs `.issues/1255` (removed at this commit; the Serret-rider lead — record in katgpt-rs `HISTORY.md` this commit).
> **Related Research:** 531 (Random Attention — the null-policy bar, the deciding comparator), 523 (usage-rate eviction), 586 (differential), 436 (FlashMemory), 367 (QuasiMoTTo — the low-discrepancy GENUS cousin), 247 (cs_kv_probe), 100 (EGA salience), 487 (sink-aware quant), 608/327 (the Serret PASS-Redirects that filed the 1255 lead)
> **Related Plans:** katgpt-rs 585 (usage-rate eviction — the standing gate chain this port would ride)
> **Port outcome (2026-12-01, Issue 1256 closed):** T1-T5 landed opt-in (`kv_eviction::balance`); GOAT Bench 998 MIXED — the pre-registered walk constant lost to uniform; a held-out-calibrated constant (1e-3) wins on the mean by tail robustness only, the median favours uniform, and needle recall fails the null bar (0.016 vs 0.086). Keep opt-in; T6 pull-gated (record: katgpt-rs `HISTORY.md`).
> **Classification:** Public

---

## TL;DR

BalanceKV ε-approximates streaming attention by maintaining a **balanced subset** of KV pairs: partition the cache into two halves whose `exp(⟨k,q⟩/√d)·v`-weighted sums agree for EVERY query `q`, keep one half, recurse. The balancing is the Self-Balancing Walk (Alweiss et al. 2021, online vector balancing per Banaszczyk's discrepancy theory) run on the **exponential feature map** `φ(k) = ((k/d^{0.25})^⊗i/√i!)` — kernel trick: `⟨φ(k_i)⊗v_i, φ(k_j)⊗v_j⟩ = exp(⟨k_i,k_j⟩/√d)·⟨v_i,v_j⟩` is computed directly and φ is NEVER materialized. Streaming comes from MergeAndReduce (batch → halve → merge tree, `Õ(d√d·e^{2r²/√d}/ε)` memory); BalanceKV adds value-norm bucketing, a softmax-denominator twin (v≡1), small-bucket erasure, and key mean-shift preconditioning (attention is invariant under key shift — balancing shifted keys keeps the bounded-norm premise benign). **The selection consumes NO attention scores and NO query — geometry only** — and it is the only KV selector in the literature carrying an ε-approximation guarantee plus a matching space lower bound (Ω(min{1/ε², d·exp(2r²/√d)}) via INDEX). Empirics at 4× compression: NIAH 0.99 vs uniform 0.90 at matched keystone protection (the workspace's own null-bar regime), LongBench best average among compression methods but only **+0.1..+0.7 over unpinned uniform**, prefill +~21% / decode +~1%.

**Distilled for katgpt-rs (modelless, inference-time):** every component is closed-form math — online sign probabilities `p_j = 1/2 − yᵀη/(2cR²)`, kernel-trick inner products, a streaming tree, geometric bucketing, a closed-form invariance. Zero training loop; nothing defers to riir-train (Path 0 clean). The port would be a new policy arm in the KV-selection family, gated by the standing `runaway_gate ∧ beats_random_prompt_pin ∧ protection-factorial` chain against the REGISTERED null incumbent (rand_keystone, Research 531) and the landed differential table (Bench 894).

---

## 1. Paper Core Findings

1. **SoftmaxBalance** (Thm 3.3, Algorithm 2): a randomized online partition of a KV set C into C′, C∖C′ with |C′| ≤ |C|/2 such that for any query q, ‖Σ_{C′} exp(⟨k,q⟩/√d)·v − Σ_{C∖C′} exp(⟨k,q⟩/√d)·v‖₂ ≤ O(√s·log(ns/δ)·exp(‖q‖²/2√d)·exp(max‖k_j‖²/2√d)·max‖v_j‖) w.h.p. Mechanism: SBW signs η_j ∈ {±1} drawn with probability `p_j = 1/2 − yᵀη/(2cR²)` where `y = (exp(⟨k_i,k_j⟩/√d)·⟨v_i,v_j⟩)_{i∈[j]}`; keep the smaller signed class. Runtime O((d+s)n²) offline.
2. **MergeAndReduce** (Thm 3.4, Algorithm 4): the streaming tree — batches of size t, SoftmaxBalance per batch, merge pairs, recurse T = log(n/t) levels; estimate `z_j = Σ_l 2^l·Σ_{(k,v)∈C^l} exp(⟨k,q_j⟩/√d)·v`. Memory Õ(d√d·e^{2r²/√d}/ε), per-step runtime Õ(d²e^{4r²/√d}/ε²).
3. **BalanceKV** (Thm 3.1, Algorithm 1): value-norm bucketing (each ‖v‖ octave [2^{i−1},2^i] gets its own numerator instance), a denominator instance run with v≡1 (softmax normalization), small-bucket erasure (≤ (ε/2n)e^{−r²/√d}·v_max), weighted combine. Satisfies the ε-attention-approximation guarantee (Eq. 2) under bounded key/query norms.
4. **Space lower bound** (Thm 3.2): any streaming algorithm ε-approximating attention needs Ω(min{1/ε², d·exp(2r²/√d)}) space — BalanceKV is near-optimal up to polylogs (1/ε vs the 1/ε² lower-bound leg at the d·e^{2r²/√d} knee).
5. **Norm-concentration datum** (§4.5, Table 3): QKV ℓ2 norms concentrate (query ≈ 15, key-shifted ≈ 15, value ≈ 3) with tight CIs and **stable across 2.3k–21k sequence lengths** on Llama-3.1-8B/TriviaQA — the bounded-norm premise measured benign on real models; the port's fixture can cite this shape.
6. **Empirics**: LongBench-E at 4× compression — best average among compression methods on all 3 models, but **uniform sampling is within 0.1–0.7 points** (the paper's own words: "uniform sampling performs competitively"); the big deltas are vs the heuristics (StreamingLLM/SnapKV/PyramidKV LOSE to uniform by 2–11 points). NIAH: BalanceKV 0.99 vs uniform 0.90 / PyramidKV 0.90 / SnapKV 0.83 / StreamingLLM 0.31 (both arms keep first-256 + recent-256 — i.e., **matched keystone protection**). System: prefill 3.662 s vs exact 3.032 s (+21%), decode +0.75% @16k/1k.

## 2. Distillation

### 2.1 Path 0 inventory (per-component)

| Component | Training? | Modelless form | Coverage in-tree |
|---|---|---|---|
| Self-Balancing Walk online signs (p_j from the signed-sum imbalance) | No | closed-form per-token probability over a signed-sum state | **NONE** — no discrepancy-math balancing primitive anywhere in the workspace (sweep below) |
| Exponential feature map φ(k) | No | kernel trick — `exp(⟨k_i,k_j⟩/√d)·⟨v_i,v_j⟩` computed directly; φ never materialized | **NONE needed** — the trick IS the port; no Performer-class feature-map module exists (canvas `AttentionFnFamily::RandomFixed` is an unrelated fixed-projection enum arm; `slod::exp_map` is manifold-geodesic) |
| MergeAndReduce streaming tree | No | batch→halve→merge recursion over level sets C⁰..Cᵀ | **NONE as a balancing tree** (`radix_prefix` leaf-LRU and `segment_checkpoint` are different structures) |
| Value-norm bucketing + small-bucket erasure | No | geometric rounding + norm threshold | **NONE** |
| Softmax-denominator twin (v≡1) | No | same machinery, scalar values | **NONE** |
| Key mean-shift preconditioning | No | closed-form invariance (exp(⟨k_i−k̄,q⟩) = exp(⟨k_i,q⟩)·exp(−⟨k̄,q⟩), common factor cancels in normalized attention) | **NONE** — free precision win for any port |
| Space lower bound | No | theory only | n/a — design lens: the 1/ε² leg explains why scored policies' 1/ε-class memory wins cap out |
| QKV norm concentration | No | offline census | **PARTIAL** — riir-infer's family-census / weight-audit censuses measure tensor families, not attention QKV norms; a cheap rider if the port lands |

Path 0 verdict: **MODELLESS-VALIDABLE everywhere; no riir-train deferral.** Clearly inference-side (KV cache) → the §3.5 model-based advocate is skipped per the skill's carve-out; no adversarial panel.

### 2.2 Internal prior art — the sweep (instrument-checked 2026-11-30)

Instrument proof: `flashmemory` grep hits katgpt-rs benches/crates abundantly before any zero was trusted; `rg` was unavailable in this shell (the Plato's Key trap) — all sweeps ran through the workspace grep tool. Sweep sets: `2502\.07861|BalanceKV|SoftmaxBalance|MergeAndReduce|Streaming Attention Approximation` (zero outside the lead + the two Serret redirect lines), `discrepanc|vector.?balanc|self.?balanc|banaszczyk|balancing walk` (all hits are the COLLOQUIIAL "discrepancy" — gate audits, bench notes; **zero discrepancy-MATH prior art**), `sobol|quasimotto|quasi.?monte|low.?discrepancy` (the QMC family), `coreset|herding|frequent.?direction|mergeable|misra.?gries|merge.?and.?reduce` (zero code hits — no mergeable-summary/coreset substrate), `kv_evict|kv.?compress|cache.?compress|heavy.?hitter|token_prun` (the KV family, below), `feature_map|exp_map|random.?feature|performer|taylor` (zero attention-feature-map hits).

**The KV-selection landscape (the slot this port would enter):**

| Cousin | Home | Selection signal | vs BalanceKV (signal-diff, §3.6) |
|---|---|---|---|
| rand_keystone null (Research 531, **registered first policy**) | katgpt-core `kv_eviction` pin mask + seeded draw | **NO signal** (prompt-pin + per-head random) | The bar. BalanceKV consumes key/value GEOMETRY — a different (non-null) signal; its NIAH 0.99-vs-0.90 at matched protection is exactly the deep-needle regime where 531 predicts a signal-free policy loses |
| usage_rate_eviction (Plan 585, Bench 697; MIXED GOAT, opt-in, no consumer) | katgpt-core `kv_eviction` | attention mass / age (caller-supplied softmax row), 1 divide/row | Attention-signal vs geometry. BalanceKV cannot use the attention statistic 531 §1.6 says tracks needle retrieval |
| differential (katgpt-rs 882 P3, Bench 894; **wired** riir-infer 012) | katgpt-core `kv_eviction::differential` | specificity = attention − λ·common-mode EMA (hub suppression) | Same axis split; differential BEAT the null on needle-recall fixtures (0.945 vs 0.289) — proof the null bar is beatable on that axis |
| kv_sink_window (Bench 841) | katgpt-core `kv_sink_window` | position class (sink/window) + attention mass | Position+mass vs geometry; `beats_random...`-adjacent discipline already |
| FlashMemory (Research 436, Issue 584; bench 697-class postures; riir-infer FlashMemory arm Bench 1214 NOT-promoted) | katgpt-attn `dash_attn::flashmemory_sparse` + riir-infer | query-side relevance (sigmoid-threshold block selection, MLA lane) | **Query-dependent read-side** vs query-agnostic storage-side — composable, not competing (compress the cache with balance, read blocks with flashmemory) |
| cs_kv_probe (Plan 280, Research 247) | katgpt-kv | ablation-mask importance (black-box eval fn + M×N episodes + Lasso) | Offline probing vs online balancing; needs an eval fn |
| sp_kv (Plan 070) | katgpt-kv | **TRAINED** utility predictor (2-layer MLP, arXiv:2605.14037) | Model-based vs modelless — the family's one trained member |
| cache_prune / still_kv / shard_kv / kvarn / targeted_precision / kv_share / osc_kv (Plans 140/245/147/159/227/185/189) | katgpt-kv (13 backends) | sensitivity/structural/quantization axes | All consume a per-token or per-structure statistic; none is a balance partition |
| QuasiMoTTo (Plan 367, `qmc_sampling` DEFAULT-ON) | katgpt-core `speculative/qmc` | deterministic low-discrepancy UNIFORM sources (Sobol/lattice/stratified) | The **genus** cousin: same theory family (discrepancy), disjoint mechanism — data-independent sequences for sampling vs data-dependent ONLINE balancing for subset selection. Fusion seed below |

### 2.3 Fusion

1. **BalanceKV arm × the landed riir-infer eviction table**: `riir-infer/src/deltanet/kv_evict.rs` (Issue 012, landed 2026-09-27) already carries differential/max-recent/usage-rate/prompt-pinned-random arms behind `Option<&mut EvictorState>` (None = bit-identical) on the qwen35-hybrid attention KV path, quality-gated by `needle_eviction_gate` @64K. A balance arm slots beside them — the concrete consumer seat, pull-gated.
2. **Sobol-seeded SBW (QuasiMoTTo × BalanceKV)**: the SBW is randomized by nature; the Issue-940 determinism law wants pinned streams. Seeding every sign draw from a Sobol source keyed (layer, head, epoch) gives replay-stable balance partitioning — and a deterministic-partition test becomes possible (same seed ⇒ same subset).
3. **BalanceKV + FlashMemory**: storage-side balance compression × query-side relevance reading — different axes, compose.

### 2.4 Game-runtime reframe (priority #1) + consumer/healer reframe (priority #2)

- **Game runtime: none material** — per-NPC cognition runs fixed-size recurrent state (HLA/GDN); there is no softmax KV cache on the game hot path (the same honest answer Research 531 §2.4 recorded). If the riir-ai router/engram conditioning lanes ever get a memory cap, the same pull-gate shape applies.
- **Rulewright/healer (priority #2, answered honestly): no consumer.** The fix-trajectory store has no KV cache; the decision-serving lanes (reflex/rethink) are modelless — hashed-feature embeddings + corpus scoring, no attention KV at all. The ONLY live consumer seat in the workspace is riir-infer's qwen35-hybrid attention KV path (the deltanet eviction table, measurement-only). The consumer reframe therefore terminates at the serving/league lane, NOT at the self-evolve stack — recorded, not forced.

## 3. Verdict

| Axis | Call |
|---|---|
| Novelty (Q1) | **No** — the method is published (NeurIPS 2025; no competing discrepancy-KV work found — the published landscape is importance/redundancy/LSH-class: R-KV, SemShareKV, xKV); our content would be a port + gate run |
| New behavior class (Q2) | **No** — KV subset selection is the most crowded slot in the repo (13 katgpt-kv backends + 4 policy arms + flashmemory + the registered null); the ε-bound is a property upgrade, not a new class |
| Selling point (Q3) | **No** — "provably bounded KV compression" on a lane with zero default consumers (585 opt-in unpromoted; the eviction surface measurement-only, riir-ai 882 record closed 2026-11-05) is not a product selling point yet |
| Force multiplier (Q4) | **Moderate** — slots into the existing gate chain + the riir-infer eviction table + the QuasiMoTTo genus; no second pillar touched |

**Verdict: GAIN — issue-only filing** ([`.issues/1256_balancekv_balance_arm_port.md`](../.issues/1256_balancekv_balance_arm_port.md), carries the full pre-registered proof path: fixture + falsifier + the standing gate chain). NOT Super-GOAT (Q1–Q3 fail), NOT GOAT (GOAT = provable gain over an existing approach promoted to default — there is no consumer to prove a gain against, and the deciding `beats_random_prompt_pin` comparison is UNMEASURED for this class). No plan opened — Ungoat discipline (2026-10-31 owner directive): the consumer seat is measurement-only and un-pulled; this issue is the filing a future lane claims when a KV-memory consumer pulls. **Feature-gate posture (verdict round 1):** the port rides the `attention_memory` Plan-635-Tranche-2 umbrella — `#[cfg(feature = "attention_memory")] pub mod balance;` beside `differential`/`dying`, NO new top-level feature key (the per-crate feature-count pins; verdict round 1 blocking finding, verified at `lib.rs:806` / `mod.rs:89` / `Cargo.toml:871` / `feature_count_pins.txt:22`).

**MOAT gate:** katgpt-rs in-scope (the KV/attention ledger slot per AGENTS.md feature-flag discipline: flag + bench + GOAT gate; §1.6). Routing clean: primitive + policy → katgpt-rs (this repo); wiring arm → riir-infer (pull-gated rider in the issue); serving-consumer angle → riir-reflex comparison lanes only if one appears.

## 4. Prior-Art Search Record (§4)

**Pinned claim (pre-search):** *discrepancy-balanced (SBW) KV-subset selection for the transformer KV-cache stack slot, consuming only key/value geometry (query-agnostic, importance-free), distinguished from the workspace incumbents — FlashMemory relevance selection, sink/usage-rate/differential eviction, uniform sampling — by carrying a Theorem-3.1-class ε-error bound at fixed memory with no attention-score signal.*

Searches run 2026-11-30 (workspace grep tool, instrument-proven; `rg` unavailable in this shell — the Plato's Key trap avoided):
1. `2502\.07861|BalanceKV|SoftmaxBalance|MergeAndReduce|Streaming Attention Approximation` workspace-wide → zero outside the lead + Research 327/608 redirect lines (fresh re-verification of the lead's own zero-claim).
2. Internal theory genus `discrepanc|vector.?balanc|self.?balanc|banaszczyk|balancing walk` → all hits colloquial; no discrepancy-math prior art.
3. `coreset|herding|frequent.?direction|mergeable|misra.?gries|merge.?and.?reduce` → zero code hits.
4. Web: "BalanceKV github code streaming attention discrepancy Banaszczyk" → the paper itself (arXiv + NeurIPS 2025 proceedings + ResearchGate mirror), no code release, no follow-up discrepancy-KV work.
5. Web: "vector balancing discrepancy KV cache compression token selection streaming" → same paper + unrelated landscape (xKV, R-KV, SemShareKV, importance-aware quant surveys) — no second balance-based KV selector.

## 5. Cross-Ref (2026-11-30)

> **Lead disposition:** katgpt-rs `.issues/1255_streaming_attention_approx_distill_lead.md` RESOLVED and removed (noise rule) — the Serret-rider lead (parked on Research 327/608's PASS-Redirect lines 2026-11-30) is discharged by this note + the 1256 filing. Research 327 + 608 redirect lines re-pointed to here in the same commit.
> **Redirect on the closest cousin:** Research 531 carries a one-line redirect to this note (the null-bar ↔ balance-selector pairing) in the same commit.
> **Consumer-seat live state (verified this session):** riir-infer `src/deltanet/kv_evict.rs` exists (38 KB, mtime 2026-11-28) — differential class, `Option<&mut EvictorState>` seam, sink-exempt selection, measurement-only. riir-ai Issue 882 closed+removed 2026-11-05 (record: riir-ai `HISTORY.md`; final re-verification `c28bcbd60` 2026-10-27 — triggers NOT FIRED, contract = null-first default, differential the challenger). Bench 841's standing block unchanged: any lossy KV policy needs EVAL before default promotion, and this repo has no sealed long-context eval corpus — `runaway_gate` is the instrument, the corpus the open task (the port does NOT unblock this; it faces the same gate).
