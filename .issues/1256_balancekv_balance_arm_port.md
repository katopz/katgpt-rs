# Issue 1256 — BalanceKV port: discrepancy-balanced KV-selection arm (arXiv:2502.07861), pull-gated

**Status:** OPEN — claimed (T1-T5; T6 stays pull-gated); POC/proof task per AGENTS.md; **pull-gated like Plan 585 / riir-ai 882** (no serving consumer demands a new KV policy arm today: the riir-infer deltanet eviction surface is measurement-only; riir-ai 882 record closed+removed 2026-11-05, triggers not fired).
**Claimed:** katgpt-rs-db@amo, 1796085878, expires 2026-12-03T00:44:38Z
**Research:** [katgpt-rs/.research/699_BalanceKV_Discrepancy_KV_Selection.md](../.research/699_BalanceKV_Discrepancy_KV_Selection.md) — verdict GAIN, Path-0 inventory, the KV-selection cousin map, signal-diffs.
**Source:** Kochetkova, Sheth, Han, Zandieh, Kapralov — "Streaming Attention Approximation via Discrepancy Theory", arXiv:2502.07861 (**NeurIPS 2025**, v3 Mar 2026). CC BY 4.0. No public code release; port from Algorithms 1/2/4.
Resolves distillation lead `.issues/1255_streaming_attention_approx_distill_lead.md` (removed at this commit; record katgpt-rs `HISTORY.md`).

## The port (what ships)

`katgpt-core::kv_eviction::balance` — gated `#[cfg(feature = "attention_memory")] pub mod balance;` — **NO new feature key** (the feature-cap law: katgpt-core sits at 198/300 with per-crate pins in `scripts/feature_count_pins.txt`; `kv_eviction` + `differential` + `dying` all ride the `attention_memory` Plan-635-Tranche-2 umbrella — `Cargo.toml:871`, grant row 22 — and carry no flag of their own; a new top-level `balance_kv` key would red `feature_count_gate` GROWTH). Caller-supplied KV access per the house pattern — katgpt-core stays leaf-clean. The GOAT cell arms/disarms the arm through its position in the policy arm table, not through a flag. Modelless end to end (Research 699 Path 0: all components closed-form).

### Tasks

- [ ] **T1** SoftmaxBalance (paper Algorithm 2): online Self-Balancing Walk over the exponential feature map — per-token sign draw `p_j = 1/2 − yᵀη/(2cR²)` with `y_i = exp(⟨k_i,k_j⟩/√d)·⟨v_i,v_j⟩` computed DIRECTLY (kernel trick; φ never materialized — no feature-map module is built); keep the smaller signed class. **Per-step cost note (pre-registered):** without batching, `yᵀη` sums over the signed history — O(|history|·d) per token per level; the MergeAndReduce batch size t IS the knob that bounds this cost (T2), and it connects directly to the G2 risk below. **Seeded SBW:** every draw from a pinned stream keyed (layer, head, epoch). Determinism classification per the Issue-940 law: the KV pick is LOCAL-ONLY (it crosses no sync/quorum boundary and is not hashed or replay-compared), so 940's pin does not bind — the pinned seed is required anyway so bench runs reproduce bit-identically (and any future consumer that DOES hash/replay the pick inherits determinism for free); record the local-only classification at the code site as AGENTS.md §Determinism-law requires. Sobol-seeded variant via `qmc_sampling` is the natural follow-up (Research 699 §2.3 fusion 2).
- [ ] **T2** MergeAndReduce (Algorithm 4): batch → SoftmaxBalance → merge recursion (batch size t bounds T1's per-step history cost); level sets C⁰..Cᵀ; estimate `z = Σ_l 2^l·Σ_{C^l} exp(⟨k,q⟩/√d)·v`; zero-alloc steady state (G4 house bar).
- [ ] **T3** BalanceKV shell (Algorithm 1): value-norm bucketing, small-bucket erasure (the (ε/2n)e^{−r²/√d}·v_max threshold), denominator twin (v≡1), key mean-shift preconditioning (closed-form invariance — balance the shifted keys).
- [ ] **T4** Unit gates: partition balance vs the Thm-3.3 bound on synthetic fixtures (error ≤ O(log(nd))·max‖v‖); seeded bit-identical reruns; budget invariants; typed refusals (unbounded norms / zero budget); no-div-by-zero on the denominator instance.
- [ ] **T5** **The GOAT cell — pre-registered here; rides the EXISTING harnesses (no new bench file):**
  - **Arms at matched budget AND matched keystone protection** (the protection factorial first — Research 531): `balance` vs `rand_keystone` null vs `differential` vs unpinned `uniform`.
  - **G-Q relative error** (the paper's own axis, bench_021 posture class): single-layer attention approximation error vs exact — **bar: ≤ uniform's at equal budget**. *Falsifier: balance losing to uniform at equal budget inverts the primitive's entire value proposition → demote in the same commit, close this issue.* (Paper's outside evidence: balance < uniform on every tested layer/rate; NIAH 0.99 vs 0.90 at matched protection.)
  - **G-R needle recall**: `beats_random_prompt_pin` STRICT (equal recall hands the slot to the null; NaN fail-closed). Measured comparators of record: Bench 894 (differential 0.945 vs random 0.289 at S=2.5/25%) and riir-infer Bench 008 (differential vs random = a MEAN win, not a count win).
  - **G-run**: `runaway_gate` on a sealed long-context eval (the standing lossy-policy promotion rule — Bench 841's block: this repo still lacks the eval corpus; the gate is the instrument, the corpus the open task — unchanged by this port).
  - **G2/G4** house bars (latency, alloc-free steady state). Known risk pre-registered: the paper's Õ(d²/ε²)-per-step runtime and its +21% prefill overhead — the FlashMemory T5 precedent (Bench 1214: a selection lane measured SLOWER than dense at 128K) applies; a balance arm that cannot hold the decode budget at the serving posture stays opt-in regardless of quality. (T1's per-step history cost is bounded by T2's batch size — the two tasks are one cost story.)
- [ ] **T6** **Wiring rider (PULL-GATED, riir-infer-side, NOT this issue's scope):** an arm in riir-infer `src/deltanet/kv_evict.rs`'s shipped table (the qwen35-hybrid eviction surface, riir-infer Issue 012 class, `Option<&mut EvictorState>` None-bit-identical seam) — only if T5 clears AND a serving consumer pulls.

## Non-goals

- No default-promotion talk before T5 + a consumer pull (the Plan-585 posture: "no consumer = no promotion").
- No plan file — this issue IS the filing (Ungoat discipline, 2026-10-31 owner directive).
- No riir-train deferral anywhere: Path 0 is clean (Research 699 §2.1).

## Provenance

- Lease lineage: claimed under `.issues/1255` (zed-m3-research, 1796055550) before the sweep; that lease folds at the 1255 removal (same commit as this filing).
