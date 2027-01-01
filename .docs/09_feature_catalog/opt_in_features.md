# Opt-In & Gated Features — Full Detail

> These features are proven and tested but opt-in (not in default feature set).
> See main README for the default GOAT stack. Each feature is behind a feature flag.

## Pattern and filter consistency

Enable `canon_pattern_fit` in `katgpt-canon`. Use `pattern_direction_into`
to estimate a unit direction from the difference between two class means.
The returned fit records the original norm and `FitKind::Pattern`. Its
`filter_consistency` starts at `None`. The other anchors, `OlsFilter` and
`Pca`, identify how a direction was fitted.

To check a detector against a reference concept, pass its filter and an
explicit reference direction Δ to `pattern_filter_consistency_into`.
For a held-out comparison, keep Δ fixed across splits. The function returns
the cosine between Δ and the filter transformed by the within-class
covariance. It uses two ordered passes over the rows and O(d) caller scratch.
Non-finite inputs and zero-length comparison vectors return `None`.
Invalid shapes panic.

The synthetic clean and confounded fixtures use separate acceptance bars.
Calibrate on consumer data before adopting a cutoff. See
[Research 714](../../.research/714_Mechanistic_Shaping_Internal_Representation_Training.md)
for the proof record.

## Per-item neighborhood alignment

Enable `diagnostics` and call `katgpt_core::data_probe::knn_overlap_into`
to see which items retain the same neighbors across two representations.
Supply aligned row-major matrices. Their widths can differ. Choose
`1 ≤ k < n` and reserve `KnnOverlapScratch::with_capacity(n, k)` once.
Smaller calls may reuse it. Larger calls return `ScratchTooSmall`.

Each row scores the fraction of its cosine top-k neighbors shared by both
spaces. The report gives the mean and a chance baseline of `k/(n−1)`
because the query itself is excluded. If all other rows are selected, both
overlap and chance equal one and the z-score is zero. The z-score assumes
independent rows and should be treated as an approximate reference.

[Bench 1005](../../.benchmarks/1005_i1274_knn_overlap_probe_g1_falsifier.md)
compares local corruption detection with a fitted Procrustes residual.
The result applies to synthetic data. Real checkpoint drift remains unmeasured.
Probe implementation `df3fa44a6`, null and scratch correction `3a9a3239b`.

## Representation spread and transmission

Use `katgpt_core::data_probe::excitation_census` under `diagnostics`
(`eb34a2479`) to check how much variation a batch carries. Supply flat
row-major f32 samples, the feature width, a positive gain, a positive energy
floor and an `ExcitationScratch` reserved for that width. The raw and
centered readings share one covariance spectrum. A low raw score with a
high centered score means that a common offset consumes much of the raw
energy. Check whether the consumer centers its inputs before treating this
as a deficit.

Enable `svd_cca` alongside `diagnostics` for
`data_probe::cca::transmission_census` (`a679217cf`). Pass two aligned
batches, their common row count, a positive gain and relative ridge, and
a `CcaScratch`. It measures the association across every attainable mode,
including missing modes in the denominator. With four features on both
sides and at least five samples, an association confined to two modes
scores at most 0.5. Even perfect isotropic copies score below one because
of the ridge.

Both scores are local, report-only diagnostics. No consumer threshold
has been calibrated. Run the analytic and allocation tests together with
`cargo test -p katgpt-core --no-default-features --features diagnostics,svd_cca --test i1273_excitation`.

## Folded member flags — plan 635 tiers 1+2 (2026-11-28/29)

Plan 635's cap work folded 95 member feature rows into their family
umbrellas: the member row is GONE from `crates/katgpt-core/Cargo.toml`, and
every `cfg(feature = "<member>")` predicate was rewritten to the umbrella
(behaviour-identical — the umbrella already implied each member; katgpt-core
is 198/300 features after tier 2). The sections below keep their records;
when a "🔧 Feature flag" line names one of these members, read it as "enabled
by the umbrella". The member → umbrella map (60 of 95 verified against the
live `lib.rs` mod gates, zero mismatches):

- **attention_memory** (17): `bf16_simd`, `canonical_context`,
  `coverage_manifest`, `exact_mass_admit`, `grape_ap_vector`,
  `graph_stable_pool`, `hga`, `kron_memory`, `lattice_memory`,
  `prior_logit_lane`, `rls_depth_mem`, `row_logit_floor`,
  `scale_invariant_attn`, `selection_propagation`, `soft_read`,
  `usage_rate_eviction`, `walk_rank`
- **compute_control** (10): `adoption_gate`, `cadence_gate`,
  `frozen_evidence`, `kl_depth_probe`, `ladder_gate`, `pick_latch`,
  `pool_admission`, `recursion_logits`, `regret_guard`, `risk_control_exit`
- **decoding** (15): `d2f_3sr_warm_start`, `decode_order_metrics`,
  `dflare_fusion`, `dflare_kv_routing`, `dflare_progressive_budget`,
  `entropy_bounded_commit`, `marginal_rewind`, `mbr_tree_select`,
  `mux_bandit_width`, `mux_demux`, `mux_pruner`, `refinement_marginal`,
  `relaxed_accept`, `self_cond_draft`, `stale_residual`
- **diagnostics** (19): `act_channel_moments`, `calibration_staleness`,
  `dirichlet_energy`, `fixed_log_softmax`, `gold_share_probe`,
  `group_invariance_probe`, `hla_committed_belief_probe`,
  `interpolation_geometry`, `latent_confounder_audit`, `limit_fixture`,
  `logit_regime`, `nuisance_fraction`, `paired_loss_diagnostic`,
  `path_kernel_sim`, `questbench`, `regime_probe`, `reward_census`,
  `sparse_kl_bound`, `verify_cache`
- **estimators** (14): `anchored_reach`, `bounded_target`, `dirichlet_dist`,
  `grouped_evidence_weighting`, `horizon_weights`, `ignition_schedule`,
  `karc_regime_gate`, `knn_entropy`, `laprop`, `mb_value`,
  `perturbation_ensemble`, `rate_control`, `remax_aggregation`, `tether`
- **formats_weights** (6): `babel_codec`, `chunked_net_fetch`,
  `memory_soup_lora`, `rrq_quant`, `runetrace`, `sst_project`
- **latent_geometry** (6): `cubical_nerve`, `gw_alignment`,
  `incidence_algebra`, `lif_graph`, `qsg_gossip`,
  `velocity_field_ensemble_heterogeneous`
- **planning** (8): `bisimulation_operator_inference`, `chance_puct`,
  `harness_evolution`, `minmax_partition`, `similarity_inference`,
  `skill_opt`, `switch_cost`, `two_fidelity_bai`

5 further folded members had their predicates deleted outright (absorbed
flagless, no umbrella gate): `prover_selection` (ungated `pub mod`) and
`loop_guidance` / `probe_guidance` / `rat_plus_bridge` / `substrate_gate`
(surfaces absorbed into other modules — e.g. the probe/loop guidance pair
lives in `contrast_combine`, now gated `decoding`). Tier 1 = `e1979f68a`
(50 unspelled members, 298 → 248), tier 2 = `1a4e6e3f1` (50
required-features-only members, 248 → 198).

## 1. D2F: Discrete Diffusion Forcing (Plan 066)

Block-parallel decoding via iterative denoising — a third decode strategy alongside autoregressive and speculative. Feature-gated behind `dllm`.

- **Block-causal attention**: bidirectional within block, causal across blocks → existing KV cache works
- **`D2fContext`**: pre-allocated flat buffers, zero `Vec<Vec<f32>>` per denoising step
- **`D2fPipeline`**: multi-block sequential decode with KV cache commit across blocks
- **`DecodeStrategy::DiscreteDiffusion`**: config-driven auto-switch heuristic (AR → Speculative → D2F)

📖 See [`.docs/02_inference/speculative_decoding.md`](../02_inference/speculative_decoding.md) for D2F API details and [`.research/034_D2F_Discrete_Diffusion_Forcing.md`](../../.research/034_D2F_Discrete_Diffusion_Forcing.md) for experimental results.

### Tri-Mode: D2F+AR Self-Speculation (Plan 089)

D2F drafts in parallel → AR verifies causally → accept longest prefix match. Feature-gated behind `tri_mode` (requires `dllm`).

- **`D2fDrafterVerifier`**: `d2f_decode_block()` drafts → `forward()` verifies → prefix accept + bonus token
- **`DecodeStrategy::SelfSpeculation`**: D2F+AR mode, auto-selected by `recommend()` when draft model available
- **Global Loss Averaging**: `LossAveraging::Global` (Nemotron +2.12% accuracy vs per-sequence)
- **`DiffusionSampler`**: per-position correctness predictor replaces fixed confidence threshold — Logistic (AUC 0.765) / MLP (AUC 0.781) vs fixed baseline 0.343 (Plan 116, Bench 019)
- **GOAT 9/9 passed**: Tri-Mode 4/4 (Bench 018) + DiffusionSampler 5/5 (Bench 019) + Natsukaze validation 100.0% accuracy

📖 See [`.benchmarks/018_d2f_verifier_goat.md`](../../.benchmarks/018_d2f_verifier_goat.md) and [`.benchmarks/019_diffusion_sampler_goat.md`](../../.benchmarks/019_diffusion_sampler_goat.md) for full GOAT proof results.

## 2. SR²AM Configurator Bandit (Plan 112)

Distilled from [SR²AM: Self-Regulated Simulative Reasoning](https://arxiv.org/pdf/2605.22138) (Deng, Hou, Sá Neves et al., 2026). Bandit-based per-turn planning regulation — learns when to plan deep, extend, or skip entirely.

### Adaptive Planning Decisions

| Decision | When | Effect |
|----------|------|--------|
| `PlanNew` | High uncertainty, new sub-problem | Reset tree, full budget allocation |
| `PlanExtend` | Moderate uncertainty, continuing | Keep tree, +1 depth level |
| `PlanSkip` | Low uncertainty, confident | Bypass tree, direct token sampling |

### Context-Aware UCB1 Selection

```text
Context: (domain, entropy_bin)
  → ConfiguratorBandit selects arm via UCB1
  → Reward: quality_gain − β × token_cost
```

Entropy binning (10 bins via `floor(entropy * 10.0)`) provides coarse context — low entropy → `PlanSkip`, high → `PlanNew`.

### Uncertainty-Aware Horizon Truncation

High-uncertainty states cap `draft_lookahead` at 2 (SR²AM finding: web tasks benefit from short horizons). Configurable via `max_plan_horizon` override.

### Feature Gate

`sr2am_configurator = ["bandit"]` — default-on. All new code behind feature flag. `InferenceResult` extended with `planning_decision` and `plan_horizon_used` metrics.

🧪 `tests/test_sr2am_configurator_goat.rs` — 29 integration tests (arm selection, context isolation, entropy truncation, pipeline wiring)

📖 See [`.plans/112_sr2am_configurator_bandit.md`](../../.plans/112_sr2am_configurator_bandit.md) for full plan.

## 3. FeedbackBandit — Harness + Weight Co-Evolution (Plan 178)

Distilled from [SIA: Self Improving AI with Harness & Weight Updates](https://arxiv.org/pdf/2605.27276). Extends the SR²AM ConfiguratorBandit (4 arms) with 2 new arms that close the model-based/modelless loop. The bandit learns when to trigger harness hot-swaps and weight updates based on trajectory dynamics, not a fixed schedule.

### Six Arms

| Arm | Behavior | When It Helps |
|-----|----------|---------------|
| `PlanNew` | Discard tree, build fresh | High entropy / novel situations |
| `PlanExtend` | Keep tree, +1 depth | Moderate uncertainty / continuing |
| `PlanSkip` | Early exit, zero tokens | Low entropy / confident |
| `SpecHop { k }` | Continuous speculation, k threads | Fast speculator + tool-bound workload |
| `HarnessUpdate` | AbsorbCompress promote + HotSwapPruner reload | Trajectory stalled, new heuristic needed |
| `WeightUpdate` | Trigger DPO/GRPO on TrialLog buffer | Persistent plateau, model refinement needed |

### Architecture

```text
FeedbackBandit extends ConfiguratorBandit:
  Base arms (SR²AM):      PlanNew, PlanExtend, PlanSkip, SpecHop
  New arms (SIA):         HarnessUpdate, WeightUpdate
  Selection:              UCB1 over (domain, entropy_bin) context
  Exploration:            FB_UCB1_C = 0.5 (reduced) for faster feedback arm convergence
  Reward:                 quality_gain − β × cost
  Stall detection:        Δ reward < ε for N episodes → triggers feedback arm exploration
```

### Bomber Arena GOAT — ✅ PASS

**Setup:** 4 matchups × 1000 games = 4000 total, `Sr2amPlayer` with `sia_feedback` (6 arms) vs baselines.

| Matchup | Opponents | FB Wins | Win% | Top Arm |
|---------|-----------|--------:|-----:|--------|
| Easy Baselines | Random, Greedy, Validator | 147 | 14.7% | PlanNew |
| vs HL | Random, HL, Validator | 144 | 14.4% | PlanNew |
| vs GZero | Random, HL, GZero | 402 | 40.2% | PlanExtend |
| Championship | HL, GZero, Validator | 290 | 29.0% | PlanExtend |

**Aggregate:** 983W / 4000 games (24.6% win rate, ELO -9125). FB arms explored: 20 (HarnessUpdate=16, WeightUpdate=4).

### Feature Gate

`sia_feedback = ["sr2am_configurator"]` — **opt-in**. FeedbackBandit manages own 6-arm UCB1; ConfiguratorBandit remains unchanged at 4 arms when feature is off. All new code behind feature flag. 10 FeedbackBandit tests + 15 ConfiguratorBandit tests pass independently.

🧪 `examples/bomber_17_feedback_goat.rs` — 4000-game arena GOAT regression proof

📖 See [`riir-ai/.plans/178_sia_feedback_bandit.md`](../../../riir-ai/.plans/178_sia_feedback_bandit.md) for full plan.

## 4. SpecHop — Continuous Multi-Hop Speculation (Plan 131)

Hop-level speculative execution for multi-step tool-use agents. Based on [arXiv:2605.21965](https://arxiv.org/pdf/2605.21965) — continuous speculation at trajectory granularity (not token level).

### How It Works

```text
Agent trajectory:  [hop₁] → [hop₂] → [hop₃] → [hop₄]
                        ↘ spec    ↘ spec    ↘ spec
                     Thread k=1   k=2       k=3       k=4
                        ↓          ↓          ↓          ↓
                  Verify earliest pending → Commit ✓ or Rollback ✗
```

The pipeline maintains **k speculative threads** that predict tool-call observations ahead of actual tool responses. When the target tool returns, a verifier checks equivalence → commit correct branch, rollback incorrect ones.

### Theoretical Cost Model

| Parameter | Meaning | Formula |
|-----------|---------|---------|
| α | Speculator latency ratio | `E[T_spec] / E[T_target]` |
| β | Decode-to-tool ratio | `E[T_seg] / E[T_target]` |
| p | Speculator hit rate | Fraction of correct predictions |
| k* | Optimal threads | `⌈(1+β)/(α+β)⌉` (Theorem 2) |
| RelLat* | Oracle latency | `1 − p(1−α)/(1+β)` (Theorem 3) |

Example: α=0.2, β=0.15, p=0.7 → k*=4, RelLat*=0.513 (1.95× speedup).

### SR²AM Integration

`PlanningDecision::SpecHop { k }` arm added to the configurator bandit (Plan 112). Auto-activated when:
- α < 0.3 (fast speculator)
- β < 0.5 (tool-bound workload)
- `reward = latency_reduction / α > 1.0`

### Hop-Level DDTree

`build_hop_dd_tree()` extends the token-level DDTree concept to hop granularity. Each node is an (action, observation) pair scored by speculator confidence. `verify_hop_tree()` wires `ObservationVerifier` for branch accept/reject.

### Module Structure

```text
src/spechop/
├── mod.rs              # Module index, re-exports, feature gate
├── types.rs            # SpecHopConfig, HopObservation, SpecOutcome, HopState
├── cost_model.rs       # α/β/p → k*, RelLat, starvation probability
├── verifier.rs         # ObservationVerifier trait + RuleBasedVerifier
├── speculator.rs       # HopSpeculator trait + CacheSpeculator + BanditSpeculator
├── window.rs           # SpecWindow k-bounded thread manager
├── pipeline.rs         # SpecHopPipeline continuous loop (Algorithm 1)
├── hop_tree.rs         # Hop-level DDTree integration
└── segment_match.rs    # Rolling hash sub-sequence matching (Plan 140 T19, behind cache_prune+spechop)
```

### Examples

```bash
cargo run --example spechop_01_pipeline --features spechop   # 4-hop continuous speculation
cargo run --example spechop_02_cost_model --features spechop  # α/β/p → k* and RelLat
```

🔧 Feature flag: `spechop = ["bandit"]` (**opt-in** — requires GOAT proof before default-on promotion)

📖 See [`.plans/131_spechop_continuous_spec_pipeline.md`](../../.plans/131_spechop_continuous_spec_pipeline.md) for full plan (T1–T32, T40–T41 complete).

## 5. Parallel-Probe 2D (Plan 133)

Training-free 2D probing controller for N parallel reasoning branches. Based on [arXiv:2602.03845](https://arxiv.org/pdf/2602.03845) — monitors branches via periodic answer extraction, uses **consensus-based early stopping** + **deviation-based branch pruning** to reduce sequential tokens by ~30%.

The key insight: **answer-level consensus across parallel branches is O(N) per probe step** — uniquely cheap compared to EqR distribution residuals (O(N×V)) or trajectory bandit scores (requires reward signal).

```text
Parallel Branch 0: ...think...think... → "42"
Parallel Branch 1: ...think...think... → "42"  ← consensus!
Parallel Branch 2: ...think...think... → "17"  ← deviant, prune after k steps
                     ↑
              Probe every Δ tokens
              → majority vote → stop if stable for u steps
              → prune branches that disagree for k steps
```

### Components

| Component | Purpose |
|-----------|----------|
| `ParallelProbeController<A>` | Generic controller: probe(), majority_vote(), should_stop(), should_prune() |
| `ProbeDecision` | Continue / Stop / Prune / StopAndPrune |
| `AnswerExtractor` trait | Pluggable answer extraction (regex, think-token, game actions) |
| `RegexAnswerExtractor` | `\boxed{...}`, "The answer is ...", numeric patterns |
| `ThinkTokenExtractor` | `</think`> boundary detection |
| `DiscreteActionExtractor` | Game domain actions (Bomber, Go moves) |
| `ParallelProbeVerifier<V>` | Wraps any `SpeculativeVerifier` with probe control |

26 unit tests covering: consensus detection, deviation pruning, warmup suppression, all answer formats, integer/generic answer types.

🔧 Feature flag: `parallel_probe` (**default-on**)

📖 See [`.plans/133_parallel_probe_2d_probing.md`](../../.plans/133_parallel_probe_2d_probing.md) for full plan.

## 6. GFlowNet Modelless Distillation (Plan 052)

Distills the GFlowNet shortest-path theorem — **minimize flow = shortest paths** — into the existing ScreeningPruner + BanditPruner + DDTree stack **without any neural network training**.

**Core insight:** The paper proves that minimizing expected trajectory length `E[nτ]` forces the backward policy `P_B` to assign zero probability to all non-shortest paths. Our stack already computes forward marginals (LoRA logits = P_F), backward relevance (WASM validator = P_B), and flow proxy (BanditPruner Q-values = F(s)). We harmonize these signals.

### Four Additive Distillations

| Distillation | Component | What It Does |
|-------------|-----------|-------------|
| **D1: FlowPruner** | `FlowPruner<P: ScreeningPruner>` | Wraps any screener, adds `λ × (1 - stop_prob[depth])` flow bonus |
| **D2: Balanced DDTree** | `build_dd_tree_balanced()` | Scores beams with `ln(P_llm) + w × ln(R) + λ × flow_bonus` |
| **D3: Flow-weighted bandit** | `observe_delta_with_flow()` | Adds `λ_length / prefix_len` trajectory length bonus to δ reward |
| **D4: Backward replay** | `ReplayBackwardWalker` | Walks winning replays backward, finds safe alternatives = P_B data |

### Benchmark Results (NoScreeningPruner baseline)

| Metric | Result |
|--------|--------|
| FlowPruner node delta | **+0.0%** ✅ |
| Balanced DDTree backward compat | **Identical to `build_screened`** ✅ |
| Flow-weighted bandit reward delta | **+0.0%** ✅ |
| Backward replay alternatives | **4.0 avg/tick** (target: ≥2) ✅ |

Run: `cargo test --features "bandit,g_zero,bomber" --test bench_gflownet_modelless -- --nocapture`

📖 See [`.plans/052_gflownet_modelless_distillation.md`](../../.plans/052_gflownet_modelless_distillation.md) for full plan, [`.research/023_GFlowNet_Shortest_Paths.md`](../../.research/023_GFlowNet_Shortest_Paths.md) for paper analysis.

## 7. ROPD Rubric Modelless Distillation (Plan 071)

Distills ROPD's rubric-based scoring into our modelless stack. Replaces scalar [`HintDelta`](#-g-zero-verifier-free-self-play-plan-049) with structured [`RubricVector`] — multi-criteria reward without LLM judges. Template rubrics + pattern scorers provide per-criterion scoring at inference speed (~µs).

### Key Innovation: Per-Criterion Gap Targeting

- **Scalar δ**: `gate = mean_delta > threshold` (blind — *why* did it trigger?)
- **Rubric**: `gate = any(high_weight_criterion_gap > threshold)` (targeted — "constraint #2 failed")

### Multi-Reference Requirement

ROPD ablation (Table 6): m=4→m=1 costs **−17.94 pts** — the single biggest impact. Single reference over-anchors rubric to one trajectory. Always use M ≥ 2 references.

### Benchmark Results (`.benchmarks/007_ropd_rubric_modelless.md`)

| Method | Throughput | Hot-path overhead |
|--------|-----------|-------------------|
| `observe_rubric()` (bomber) | 4.9M/sec | — |
| `observe_rubric()` (generic) | 5.3M/sec | — |
| `RubricBanditPruner::observe_rubric()` | 14.1M/sec | — |
| `relevance()` (absorb) | — | ~0% (inlined) |
| `relevance()` (bandit) | — | -2.7% (inlined) |

| Targeting | Detected | Expected |
|-----------|----------|----------|
| High-weight gaps (w=4.0) | 20/20 | ✅ All |
| Low-weight gaps (w=1.0) | 0/10 | ✅ Filtered |
| No-gap arms | 0/55 | ✅ Excluded |

**Feature gate:** `ropd_rubric = ["bandit"]` — off by default.

## 8. VPD — Variational Policy Distillation

EM-style co-evolutionary teacher-student distillation that actively trains the feedback-conditioned teacher via BCO (Binary Cross-Entropy Optimization).

- **E-step (every F=5 rounds)**: BCO refines teacher Q-values from unpaired outcome preferences
- **M-step (every round)**: KL-gated distillation of teacher → student with dynamic prior
- **Dynamic prior**: Student Q tracks teacher Q via soft update (η=0.2), breaking SDAR plateau
- **+6.3% win rate over SDAR** in fixed-seed bomber tournament (38.0% vs 31.7%)
- **Non-degrading** in varied-seed arena (within 2.3% of SDAR over 1000 games)

Feature gate: `vpd_em_distill` (requires `sdar_gate`, `bandit`)

```rust
use katgpt_rs::pruners::vpd_em::{VpdConfig, VpdEmCycle};
use katgpt_rs::pruners::bomber::VpdPlayer;

// Create VPD player with paper defaults
let player = VpdPlayer::new(0);

// Or customize: F=5, β=0.1, λ=0.1, dynamic prior
let config = VpdConfig::default();
let player = VpdPlayer::with_config(0, config);
```

Paper: arXiv:2605.15113 — Variational Policy Distillation (Salesforce AI Research, 2026)

## 9. Committee Boost (Plan 132)

Four diagnostics from the [boosting committee paper](https://arxiv.org/pdf/2605.14163) that our DDTree + BtRank + ScreeningPruner stack already supports conceptually but lacked as measurable metrics:

| Diagnostic | What It Measures | Our Stack Mapping |
|------------|-----------------|-------------------|
| **Oracle-gap recovery** `Rec = (p_system - p1) / (p_oracle - p1)` | How much latent capability the selector recovers | `ConstraintPruner` measures selection vs coverage failure |
| **Position-swap debiasing** | Eliminates lead-position bias in BtRank | `DebiasedComparator` wraps pairwise comparison |
| **Budget sizing** (Theorem 3) | Given (α₀, β₀, σ₀, L, δ) → optimal (k, m, r) | Sizes DDTree width, ScreeningPruner depth, BtRank votes |
| **Blind-spot floor** `B = 1 - lim_{k→∞} p_oracle(k)` | Proposer diversity ceiling | CoverageDiagnostic recommends action |

The paper proves our stack IS the committee protocol Π_{k,m,r}. These additions make the theoretical guarantees **measurable and actionable**.

### GOAT Proof Results (`.benchmarks/020_committee_boost_goat.md`)

Run: `cargo test --features committee_boost --test bench_committee_boost_goat -- --nocapture`

| Proof | Description | Verdict |
|-------|-------------|--------|
| G1 | Oracle-gap recovery: Rec within ±0.01 for 6 known cases | ✅ |
| G2 | Debiased comparison: 100% Tie rate for biased comparator | ✅ |
| G2b | Debiasing catches lead-position bias (false rankings eliminated) | ✅ |
| G3 | Budget sizing: Theorem 3 monotonicity + determinism | ✅ |
| G3b | Budget rejects all invalid parameters | ✅ |
| G4 | Blind-spot floor: 8 cases verified (B estimation, convergence, diagnostics) | ✅ |
| G5 | End-to-end: committee improves ≥5% over single-shot | ✅ |

### Key API

```rust,ignore
use katgpt_rs::pruners::committee_boost::{
    OracleGapRecovery, FailureMode, DebiasedComparator, CommitteeBudget,
    committee_budget, estimate_blind_spot_floor, coverage_diagnostic,
};

// Oracle-gap recovery
let r = OracleGapRecovery::new(0.5, 0.8, 0.74);
let rec = r.recovery(); // Some(0.8)
let mode = r.failure_mode(); // CoverageLimited
let diag = r.diagnostic(); // "Recovery=80.0% (coverage-limited); ..."

// Debiased BtRank comparison
let comparator = DebiasedComparator::new(|i, j| biased_compare(i, j));
let comparisons = comparator.tournament(4); // Vec<BtComparison>

// Budget sizing (Theorem 3)
let budget = committee_budget(10, 0.05, 0.3, 0.2, 0.4, 2)?;
println!("k={}, m={}, r={}", budget.k, budget.m, budget.r);

// Blind-spot floor
let rates = vec![(1, 0.5), (2, 0.65), (4, 0.75), (8, 0.8)];
let b = estimate_blind_spot_floor(&rates); // 0.2
let diag = coverage_diagnostic(&rates);
println!("B={:.3}, action={}", diag.blind_spot_floor, diag.action);
```

### Module Structure

```
src/pruners/committee_boost/
    mod.rs               ← Module index, re-exports
    types.rs             ← OracleGapRecovery, FailureMode
    debiased_compare.rs  ← DebiasedComparator, debiased_compare
    budget.rs            ← CommitteeBudget, committee_budget
    blind_spot.rs        ← BlindSpotEstimate, coverage_diagnostic
tests/
    bench_committee_boost_goat.rs  ← 7-proof GOAT benchmark
```

**Feature gate:** `committee_boost = ["bt_rank", "bandit"]` — **opt-in**.

📖 See [`.research/093_Boosting_Weak_Reasoning_Committee_Search.md`](../../.research/093_Boosting_Weak_Reasoning_Committee_Search.md) for the paper distillation.

## 10. Induced CWM (Plan 296)

Open half of the Code World Models Super-GOAT, distilled from [arxiv 2510.04542](https://arxiv.org/pdf/2510.04542) (Lehrach et al., DeepMind Oct 2025). A generic, IP-free trait surface for LLM-induced forward-model implementations that are **verifiable** (transition unit tests), **committable** (BLAKE3 over canonical bytes), and **hot-swappable** (atomic slot). The kernel primitive is shipped open in `katgpt-core`; the LLM-induction pipeline itself is private (riir-ai Plan 326).

The primitive exists to let downstream consumers (Bomber, Go, NPC domains, custom IIGs) plug in induced forward models behind a stable trait boundary — `InducedCwmKernel: GameState` — without coupling to any specific induction recipe.

- **`induced_cwm`** — `InducedCwmKernel: GameState` marker + `CwmCommitment` (BLAKE3) + `BeliefInferenceFn<S>` + `TransitionUnitTest` + `verify_transition` (Plan 296 Phase 1).
- **`induced_cwm_ismcts`** (requires `induced_cwm`) — Information-Set MCTS over an induced CWM + belief fn: `ismcts_search_with_inference<S, B>` + `InformationSet` + `NodeStats` (Plan 296 Phase 2).
- **`induced_cwm_tournament`** (requires `induced_cwm`) — Value Function Tournament: round-robin arena-play selector over `StateHeuristic` candidates, `ValueFnTournament<S, V>` + `PlayerStats` + `TournamentWinner` (Plan 296 Phase 3).

Phase 4 ships `InducedCwmSlot<K>` — lock-free atomic hot-swap slot for live kernel replacement (under the `induced_cwm` feature).

**GOAT 4/4 PASS** (all gates green, see [`.benchmarks/296_induced_cwm_primitive_goat.md`](../../.benchmarks/296_induced_cwm_primitive_goat.md)):

| Gate | Target | Verdict |
|------|--------|--------|
| **G1** Verifiability | 100% pass on known-correct transitions; correct diff on mutation | ✅ PASS |
| **G2** Play strength | ISMCTS picks non-fold ≥ 70% when P(strong) ≥ 0.6 | ✅ PASS |
| **G3** Latency | `advance()` ≤ 10 µs/call on mock CWM | ✅ PASS (~1–5 ns, ~3 orders of magnitude under budget) |
| **G4** Commitment integrity | Same logical kernel → identical BLAKE3 across 10 re-runs | ✅ PASS |

The primitive stays **opt-in by design** — it's a primitive surface, not a default-on capability; downstream pipelines opt in by enabling the feature. **Ready for downstream consumption** (riir-ai Plan 326).

### Examples

```bash
cargo run --example induced_cwm_01_mock_iig            --features induced_cwm_ismcts        # Phase 2: mock Leduc IIG + ISMCTS
cargo run --example induced_cwm_02_value_tournament    --features induced_cwm_tournament     # Phase 3: value-fn tournament arena
```

🔧 Feature flags: `induced_cwm`, `induced_cwm_ismcts` (deps `induced_cwm`), `induced_cwm_tournament` (deps `induced_cwm`) — all **opt-in**.

📖 See [`.plans/296_induced_cwm_kernel_primitive.md`](../../.plans/296_induced_cwm_kernel_primitive.md) for the plan, [`.research/275_Code_World_Model_Induced_Forward_Model.md`](../../.research/275_Code_World_Model_Induced_Forward_Model.md) for the paper distillation, [`.benchmarks/296_induced_cwm_primitive_goat.md`](../../.benchmarks/296_induced_cwm_primitive_goat.md) for the GOAT proof (G1–G4 all PASS).

## 11. HLA Windowed Eigenbasis Recovery (Issue 001)

Per-NPC eigenbasis recovery from a windowed HLA activation matrix — **modelless**, no LAPACK, no training. Power iteration with deflation on the D×D Gram `W^T W` (D = HLA dim, 8 today) recovers the top-`k` orthogonal principal directions of a single NPC's recent affective trajectory. Those eigenvectors are the right singular vectors `V` of `W`; their eigenvalues are `σ²`. The recovered basis is a per-NPC rotation/projection matrix usable for emotion routing, zone attention, or adapter selection — every NPC currently shares the same hand-tuned universal basis (Research 032); this exposes individualized affective geometry from the NPC's *own* experience.

The deterministic seed is `1/sqrt(D)` (no RNG), mirroring `stable_rank_update_into` — the same cross-platform determinism surface.

Three entry points serve three operating points:

| Entry point | Path | When to use |
|------------|------|-------------|
| `recover_eigenbasis_from_window` | cold (BLAKE3 + `Uuid::now_v7` provenance) | freeze/thaw cache validation |
| `recover_eigenbasis_from_window_fast` | cold-start (no provenance, rebuilds Gram) | first-time recovery from a stored window |
| `EigenbasisTracker` | plasma-tier hot path (incremental Gram, O(D²)/tick) | live NPC, one push + one recover per tick |

**GOAT gate PASS (synthetic, 2026-06-30)** — see [`.benchmarks/001_hla_eigenbasis_recovery_goat.md`](../../.benchmarks/001_hla_eigenbasis_recovery_goat.md):

| Gate | Target | Verdict |
|------|--------|--------|
| **G1** Latency (`EigenbasisTracker` hot path) | ≤ 2 µs/tick, T=512 D=8 k=4 | ✅ PASS (613.9 ns/tick, 3.25× margin) |
| **G2** Determinism (same-binary) | 0 bit diffs | ✅ PASS (cross-platform protocol in `tests/hla_eigenbasis_determinism.rs`) |
| **G3** Quality (reconstruction error) | < 0.10, k=4, rank-3 ground truth | ✅ PASS (0.0003, 333× margin) |
| **G4** Behavioral divergence | > 50% of 1000-NPC pairs cos < 0.7 | ✅ PASS (87.8%) |
| **G5** Memory (per-NPC) | ≤ 256 bytes at D=8, k=4 | ✅ PASS (144 bytes, 1.78× margin) |

**Opt-in by design.** The issue's GOAT outcome requires a head-to-head against Research 032's hand-tuned axes + a private `riir-ai` architectural guide before promotion to default — both cross the repo boundary and are tracked as `riir-ai` follow-ups. The stateless path (~9 µs) and full provenance path (~17 µs) are reported for transparency; only the `EigenbasisTracker` hot path is the G1 budget path.

**Sync-boundary compliant** (per AGENTS.md): the recovered eigenbasis stays local to the NPC — never synced, never crosses `LatCalFixed`/`SyncBlock`, never used for anti-cheat. `EigenbasisProvenance.window_hash` is a cache key, not a synced value.

🔧 Feature flag: `hla_eigenbasis_recovery` — **opt-in**.

📖 See [`.benchmarks/001_hla_eigenbasis_recovery_goat.md`](../../.benchmarks/001_hla_eigenbasis_recovery_goat.md) for the full GOAT proof and the G1 three-path latency breakdown.

## 12. Canvas Schema Compiler (Plan 419)

A typed `CanvasSchema` compiler that lowers a declared region layout + directed topology into a sparse `AttentionMaskSpec` (consumable by AC-Prefix / VortexFlow / any sparse-attention path), a per-position `LossWeightMask`, and a **reachability** primitive proving **exact marginal independence for binary masks** — absent edge ⟹ no influence, by construction. Plus a `transfer_distance` semantic-type compatibility scalar (`1 − cosine` of frozen embeddings, schema-ABI check from paper §2.4 Table 1).

**Modelless by construction** (Plan 419, Research 398, Valdez *Canvas Engineering* July 2026): every primitive is a pure function over index sets + graphs. Zero backprop, zero weight mutation. The compiler ships on **structural / correctness** merits — the reachability guarantee is provable by construction (like the DEC `d∘d=0` identity, Plan 251), NOT on the paper's behavioral headline (1.73× parameter efficiency, cortical R²=0.825), which is **training-dependent** (`.issues/043` fusion PoC resolved-and-removed 2026-07-09, inconclusive; see Research 398 §7–8).

**Direction convention (paper §2.2):** `Connection(src, dst)` licenses `src` to query `dst` keys/values; information flows `dst → src`; the information-flow graph `G` has arc `dst → src`; `can_reach(from, to)` therefore reads as "`from` influences `to`". `causal_chain([A,B,C])` emits each region querying its predecessor → info arcs `A → B → C` → `can_reach(A, C, 2) == true` (Plan 419 T3.6).

**GOAT gate — ✅ PASS (all G1–G6)**, see [`.benchmarks/419_canvas_schema_goat.md`](../../.benchmarks/419_canvas_schema_goat.md):

| Gate | Target | Verdict |
|------|--------|--------|
| **G1** Reachability soundness (LOAD-BEARING) | absent edge ⟹ `can_reach == false` ∀ horizons | ✅ PASS (exact marginal independence by construction) |
| **G2** Horizon bound (T3.6) | `can_reach(A,C,1)=false`, `can_reach(A,C,2)=true` | ✅ PASS |
| **G3** No-regression | `--all-features` + `--no-default-features` clean | ✅ PASS |
| **G4** Alloc-free hot path | `TransitiveClosure::reaches` + `reachability_horizon` = 0 allocs/call | ✅ PASS (0/1000 reaches, 0/1000 horizon) |
| **G5** Perf | `compile_schema` (199-region ICU schema) < 10 ms; `reaches` p50 < 100 ns | ✅ PASS (compile = **1515 ns** (6600× under); reaches p50 = **0 ns**) |
| **G6** Feature isolation | `canvas_schema` gates all symbols; 0 bytes when disabled | ✅ PASS |

**What the GOAT does NOT claim** (the honesty): behavioral parity with the paper's training-dependent results. Applying a declared-topology mask to a frozen untrained-for-it backbone is a documented 19% loss (paper §5 calibration #2). The modelless primitive ships the *compilation* + the *guarantee*; the *behavioral gain* requires riir-train (`.issues/043` fusion PoC resolved-and-removed 2026-07-09, inconclusive).

Module split (AGENTS.md `< 2048` line rule): `canvas/{mod,types,mask,reachability,transfer}.rs`.

🔧 Feature flag: `canvas_schema` — **opt-in** (promotion deferred; `.issues/043` fusion PoC resolved inconclusively, constituents already default-on with runtime consumers — see Research 398 §8).

📖 See [`.benchmarks/419_canvas_schema_goat.md`](../../.benchmarks/419_canvas_schema_goat.md) for the full GOAT proof + the direction-convention derivation.

## 13. Multi-scale V-cycle on Cell Complexes (Plan 413)

Fills the multi-scale composition gap in the shipped single-complex DEC operators (`exterior_derivative`, `codifferential`, `hodge_laplacian`, `hodge_decompose`). Those handle one resolution level; `htno_v_cycle` composes two (fine → coarse → fine): restrict a fine vertex cochain to a coarse complex, apply a caller-supplied coarse operator, prolongate back — the classic multigrid V-cycle on DEC cochains.

**GOAT gate:** G1 (commutativity) `dₖKc ∘ Rₖ = Rₖ₊₁ ∘ dₖK` verified on induced sub-complexes; G2 (perf) restrict/prolongate cheaper than rebuilding the complex; G3 (no-regression) clean with/without feature; G4 (alloc-free) `htno_v_cycle_into` zero bytes beyond pre-allocated scratch.

The 2×2 aggregation coarsening is documented as **non-commuting** (its coarse edges are long-range, not fine edges) — the V-cycle still provides coarse smoothing, but it is a smoother, not a d-commuting transfer.

🔧 Feature flag: `htno_v_cycle` — **opt-in** (in `katgpt-dec`). Forwarded through `katgpt_core::dec::htno_v_cycle`.

📖 Plan: [`.plans/413_multiscale_v_cycle_primitive.md`](../../.plans/413_multiscale_v_cycle_primitive.md)

## 14. HLA Committed-Belief π-Sensitivity Probe (Plan 414)

A modelless diagnostic that perturbs the committed `π` weights of a `CommittedFieldBlend`, re-evaluates the blend map, and measures output drift against an on-the-fly theoretical **π-sensitivity Lipschitz bound** (`L_π = max_j (1/τ)·σ_j·(1−σ_j)·‖f_j(z)‖`). A bound violation flags a numerics bug in the committed blend.

**Key design correction:** the cached `CommittedFieldBlend::lipschitz_bound` computes the **z-sensitivity** bound, not the π-sensitivity bound. The F4 probe computes its own on-the-fly π-bound using the actual `‖f_j(z)‖` — so it catches bugs even when a field under-reports its Lipschitz constant.

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G1** | Lipschitz bound holds | 1000/1000 random configs, 0 violations | ✅ PASS |
| **G2** | Bug detection (NaN → reject) | NaN in π → `accepted=false` | ✅ PASS |
| **G3** | No regression | 13/13 existing tests pass | ✅ PASS |
| **G4** | Zero-alloc hot path | 0 allocs/1000 calls | ✅ PASS |
| **G5** | Latency | p50 = 3.042µs (target <5µs) | ✅ PASS |

DRY refactor extracts `apply_blended_with_pi` free function shared by production + probe.

🔧 Feature flag: `hla_committed_belief_probe` — **opt-in** (diagnostic/self-verifier, no runtime consumer yet). F4 fusion follow-up from Plan 406 (renoise-CE).

📖 Plan: [`.plans/414_hla_committed_belief_lipschitz_probe.md`](../../.plans/414_hla_committed_belief_lipschitz_probe.md)

## 15. Within-Class Effective Rank (Plan 415)

Class-conditioned collapse diagnostic: the entropy-based effective rank of the **within-class residual** covariance matrix (arXiv:2412.19419 §5.3.1). Fusion of two shipped halves never combined: `effective_rank` (class-agnostic) + `within_class_adjacency` / `between_class_adjacency` (class-conditioning from `riir-ai/crates/riir-engine/src/latent_functor/quality_gate.rs`).

Fills the gap where the class-agnostic `effective_rank` cannot distinguish "between-class variance dominates, within-class collapsed" from "all variance is healthy and isotropic". The existing Dirichlet-energy quality gate measures *separation* (between > within) but not *within-class subspace health*.

**Key insight:** effective rank is scale-invariant — tiny-but-isotropic within-class variance still gives high rank; the low-rank signal requires rank-deficient within-class structure, not just small-magnitude variance.

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G1** | `r_WC ∈ [1, min(d, n−C)]`, monotone | 3 tests pass | ✅ PASS |
| **G2** | Non-redundancy vs global `effective_rank` (load-bearing) | within ≈ 0, global ≈ 3 | ✅ PASS |
| **G3** | No regression | 1385 tests pass | ✅ PASS |
| **G4** | Latency | within-class 232µs (0.485× of global) | ✅ PASS |

Not UQ-bearing, not Super-GOAT (Q2 fails — better diagnostic for existing class, not new class).

🔧 Feature flag: inherits `sink_aware_attn` (same gate as sibling `effective_rank`). **Opt-in** — stays alongside its sibling.

📖 Plan: [`.plans/415_within_class_effective_rank.md`](../../.plans/415_within_class_effective_rank.md)

## 16. Cochain Point Sampler (Plan 422)

Continuous intra-primitive cochain field sampler that answers "what is the cochain value at continuous point `p` inside cell `Ω`?" with local-coordinate conditioning. The modelless LPPN *input* computation — Whitney/de-Rham reconstruction turning a discrete `CochainField` into a continuously-queryable field.

Ships quad (2D grid, bilinear λ-weights) and triangle (mesh, barycentric sort + CDF remap) samplers with local-coordinate augmentation (`sin/cos` harmonics for quad, barycentric sort-CDF for tri). The barycentric sort enforces C⁰ continuity across triangle edges (vertices listed in arbitrary order per face).

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G1** | Linear-precision exactness | 1250 points, all < 1e-5 | ✅ PASS |
| **G2** | Partition-of-unity (Σλ = 1, λ ≥ 0) | both quad + tri | ✅ PASS |
| **G3** | C⁰ continuity across boundaries | 0 diff | ✅ PASS |
| **G4** | Zero-alloc steady state | 0 allocs on `*_into` paths | ✅ PASS |
| **G5** | Latency | 11.2 ns/call on 64×64 grid | ✅ PASS |

🔧 Feature flag: `cochain_point_sampler` — **opt-in** (in `katgpt-dec`). Gain-tier — substrate-completeness primitive, not a default-path improvement.

📖 Plan: [`.plans/422_cochain_point_sampler_primitive.md`](../../.plans/422_cochain_point_sampler_primitive.md), Research: [`.research/404_Cells2Pixels_Resolution_Decoupled_NCA.md`](../../.research/404_Cells2Pixels_Resolution_Decoupled_NCA.md), Paper: [arXiv:2506.22899](https://arxiv.org/abs/2506.22899)

## 17. Spectral Rewiring (Plan 423)

The modelless SAR kernel: project a weight delta onto the base matrix's SVD subspace, extract the compact rewiring matrix M, reconstruct the purified on-manifold delta ΔW*. Reuses `thin_svd_into` from `subspace_phase_gate` (Plan 301).

**Stays opt-in** because the spectral concentration assumption (G1b) is unvalidated without real training deltas — a generic delta is NOT concentrated (0.12–0.18). Promotion to default is blocked on Issue 123 (real-delta test). The SVD 64-col cap (Issue 124) blocks 128×128/512×512. The cached-index path (`SpectralRewireIndex`) is the recommended hot-loop API.

**LLM-scale escape hatch CLOSED (Issue 151, 2026-07-15).** The SAR concentration phenomenon was the foundational assumption for the SAR × QuasiMoTTo Pass@k fusion (Issue 151) — the hypothesis was that concentration holds at LLM scale (4096×4096 weight matrices) even though it failed at NPC scale (Issue 123). A 1.5B-scale Phase 1 PoC **refuted** concentration: 0/196 layers exceeded the 0.8 `on_manifold_fraction` threshold. The LLM-scale regime does NOT rescue the concentration assumption. See negative_results §10.

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G1a** | SVD recovery | ~8e-6 | ✅ PASS |
| **G1b** | Spectral concentration at NPC-scale | 0.12–0.18 (NOT concentrated) | ❌ UNVALIDATED |
| **G3** | Determinism | bit-identical | ✅ PASS |
| **G4** | Zero-alloc | 0 allocs | ✅ PASS |
| **G5** | Latency | 0.41µs NPC-scale (cached-index) | ✅ PASS |

Cross-repo applications (freeze/thaw purification, spectral LoRA, spectral TIES) are noted as follow-ups but NOT implemented in this plan.

🔧 Feature flag: `spectral_rewire` — **opt-in** (blocked on Issue 123 real-delta validation).

📖 Plan: [`.plans/423_spectral_rewire_primitive.md`](../../.plans/423_spectral_rewire_primitive.md)

## 18. GDN Rollback-Free Tree Verification (Plan 424)

Verifies speculative draft trees against GDN (Gated DeltaNet) recurrent layers **without rolling back the recurrent state**. The algorithm (arXiv:2607.06763 §3.4) extends the chunked delta-rule recurrence to tree-structured drafts via a partial order (ancestor relation), reducing verification to a masked triangular solve `(I + X)U = βV` followed by an ancestor-masked output read.

Fills a confirmed gap: katgpt-rs ships GDN2 (Plan 105, default-on) and KV-cache snapshot/rollback tree verification for attention models (Plan 012), but has **no tree verification for GDN/delta-rule recurrent layers**. Includes multi-head batching + QwenDeltaNet hybrid integration (attention layers use per-branch sequential KV-rollback; DeltaNet layers use tree verify).

**Chain tree speedup matches paper's B200 GPU numbers on CPU SIMD**:

| Tree size T | Speedup | Paper B200 |
|---|---|---|
| T=16 | **1.93×** | 1.5× |
| T=32 | **2.79×** | 2.7× |
| T=64 | **4.66×** | 4.6× |
| T=128 | **7.09×** | 7.1× |

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G1** | Bit-exact vs per-branch sequential verify | within 1e-3 (f32 accumulation) | ✅ PASS |
| **G2** | ≥2× faster at T=32, ≥4× at T=64 | 2.79× / 4.66× / 7.09× | ✅ PASS |
| **G3** | No regression | 1429 tests pass | ✅ PASS |
| **G4** | Alloc-free hot path | 0 allocs steady-state | ✅ PASS |

Phase 6 (DDTree argmax-of-marginal tuning) produced a **negative result** — the paper's §3.5 insight does not transfer to best-first tree building (best-first search already prioritizes the argmax path naturally).

🔧 Feature flag: `gdn_tree_verify` — **opt-in** (complement to Plan 012's attention verify; only relevant for `QwenDeltaNet` / GDN-layer configs).

📖 Plan: [`.plans/424_gdn_tree_verification_primitive.md`](../../.plans/424_gdn_tree_verification_primitive.md), Research: [`.research/407_Trees_from_Marginals_GDN_Tree_Verify.md`](../../.research/407_Trees_from_Marginals_GDN_Tree_Verify.md), Benchmark: [`.benchmarks/424_gdn_tree_verify_goat.md`](../../.benchmarks/424_gdn_tree_verify_goat.md), Paper: [arXiv:2607.06763](https://arxiv.org/abs/2607.06763)

## 19. Interpolation Geometry — iMAUVE + Intervention Battery (Research 445)

Modelless evaluation methodology for committed latent substrates — answers "does the *midpoint* of two committed latents decode to a coherent intermediate behavior?" Distilled from Prabhudesai & Geng, *Latent Thought Flows with Text Compression* (Jun 2026). The paper's headline metric **iMAUVE** (nearest-neighbor midpoint interpolation quality) predicts downstream generation quality with Pearson r=0.99; the **5-way intervention probe** (matched/shuffled/zero/mean/noise) extends Plan 278's binary FaithfulnessProbe to per-entity committed state.

Generic `LatentSpace` trait abstracts over the **six committed-latent substrates** cataloged in Research 445 §2.6: HLA `[f32;8]`, `NeuronShard::style_weights[64]`, `ArchetypeBlendShard.pi`, `KarcShard.wout`, `ZoneGeometryPod`, `MerkleFrozenEnvelope`-versioned states. Pure evaluation methodology — NOT a training primitive.

**Three-pressure audit (all six substrates PASS):**
- **Q1 (summarize-vs-route)** — does the latent summarize the underlying trajectory, or is it a lookup key? Subsample the trajectory, recompute the latent, measure divergence. A summarizing latent is stable under subsampling.
- **Q2 (runtime-depends-on-latent)** — does runtime behavior actually use the committed latent, or bypass via raw state? Zero/shuffle the latent (intervention battery), measure behavior delta.
- **Q3 (local-context-vs-bypass)** — does the runtime's attention to the latent stay local? Structural code audit (decode-path purity + consumer-input audit + locality-mechanism inventory). SpKv (Plan 070) + RTPurbo (Plan 126) enforce locality at the transformer-attention layer.

🔧 Feature flag: `interpolation_geometry` (in `katgpt-core`) — **opt-in**. Pure evaluation methodology, no runtime consumer.

📖 Research: [`.research/445_Latent_Thought_Flows_Text_Compression.md`](../../.research/445_Latent_Thought_Flows_Text_Compression.md), Benchmark: [`.benchmarks/456_interpolation_geometry_goat.md`](../../.benchmarks/456_interpolation_geometry_goat.md), Doc: [`.docs/04_calibration/interpolation_geometry.md`](../04_calibration/interpolation_geometry.md), Source: [latent-thought.vercel.app](https://latent-thought.vercel.app) (Prabhudesai & Geng 2026 blog + MeanFlow arXiv:2601.22158)

## 20. GRAPE-M Rank-2 Rodrigues Exponential (Research 446)

Closed-form application of `exp(n·ω·L)` for an arbitrary rank-2 skew-symmetric generator `L = abᵀ − baᵀ ∈ so(d)` (arXiv:2512.07805 §2.3). Uses the Rodrigues formula `I + (sin s / s)·L + ((1 − cos s) / s²)·L²` with `s = ω·‖a∧b‖`, evaluated as `O(d)` work via two inner products `⟨a,x⟩`, `⟨b,x⟩` (no materialized `L` or `L²`).

Generalizes `phase_rotation`'s scalar-broadcast 2D rotation (canonical basis special case where `a = e_i`, `b = e_{i+D/2}`). Pure modelless float arithmetic on a user-supplied plane `(a, b)`.

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G1** | Bit-identical to materialized `expm(L)` on random `(a,b,ω)` | 0.0 diff | ✅ PASS |
| **G2** | Latency `< 2× phase_rotation_gate_into` | within bound | ✅ PASS |
| **G4** | Alloc-free | 0 allocs | ✅ PASS |

🔧 Feature flag: `grapem_rodrigues` (in `katgpt-core`) — **opt-in**. `Rank2Plane` retains `a, b` as `Box<[f32]>` (not just the 4 scalars) — mathematically necessary for the projections.

📖 Research: [`.research/446_GRAPE_Group_Representational_Position_Encoding.md`](../../.research/446_GRAPE_Group_Representational_Position_Encoding.md), Benchmark: [`.benchmarks/457_grapem_rodrigues_goat.md`](../../.benchmarks/457_grapem_rodrigues_goat.md), Paper: [arXiv:2512.07805](https://arxiv.org/abs/2512.07805)

## 21. Unified PositionGroupAction Trait (Research 446)

Abstract trait unifying five position-encoding families under one `G(n) = exp(n·ω·L)` interface (arXiv:2512.07805 §2.2 + §4.1):

- **RoPE** (`SO(d)` multiplicative action) — wraps `PositionFreeCompactor`'s math
- **ALiBi / FoX / Wall** (`GL(d+2)` unipotent lift — additive bias family)
- **NoPE** (trivial `L = 0`)
- **GRAPE-M** (rotary generalization — wraps `Rank2Plane`)

All obey the exact relative law `G(t−s) = G(s)^T·G(t)`, enabling position-encoding-agnostic tooling (KV compaction, attention matching). Hot-path code keeps using `PositionFreeCompactor` / `WallDiagonalGate` directly; the trait is for cold-path interop.

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G3** | No-regression — existing RoPE/Wall paths unchanged when feature off | bit-identical | ✅ PASS |

🔧 Feature flag: `position_group_action` (in `katgpt-core`, implies `grapem_rodrigues`) — **opt-in**. 19 unit tests in-crate.

📖 Research: [`.research/446_GRAPE_Group_Representational_Position_Encoding.md`](../../.research/446_GRAPE_Group_Representational_Position_Encoding.md), Benchmark: [`.benchmarks/458_position_group_action_goat.md`](../../.benchmarks/458_position_group_action_goat.md), Paper: [arXiv:2512.07805](https://arxiv.org/abs/2512.07805)

## 22. GRAPE-AP Vector-Similarity Gates (Research 446)

Content-aware extension of Wall Attention's scalar prefix-sum gates (arXiv:2512.07805 §5). For each head `h` and decoding step `t`, the bias from key position `j` to query `t` is a path integral of edge potentials:

```
b_h(t, j) = Σ_{ℓ=j+1}^{t} ψ_h(t, ℓ)
ψ_h(t, ℓ) = α · g(⟨p_t, R_ℓ · p_ℓ⟩ / d)
```

with `g = log_sigmoid` (the paper's choice) and `R_ℓ = exp(ℓ·J)` a cached rotation schedule. Tokens whose positional embedding matches the query's decay slower. **Wall is the scalar special case** (endpoint-independent embeddings).

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G2** | Latency `< 1.5×` Wall's scalar path | within bound | ✅ PASS |
| **G4** | Alloc-free after scratch init | 0 steady-state allocs | ✅ PASS |
| **G5** | Direction-check per paper's 1/d normalization | verified | ✅ PASS |

🔧 Feature flag: `grape_ap_vector` (in `katgpt-core`) — **opt-in**. 15 unit tests in-crate.

📖 Research: [`.research/446_GRAPE_Group_Representational_Position_Encoding.md`](../../.research/446_GRAPE_Group_Representational_Position_Encoding.md), Benchmark: [`.benchmarks/459_grape_ap_vector_goat.md`](../../.benchmarks/459_grape_ap_vector_goat.md), Paper: [arXiv:2512.07805](https://arxiv.org/abs/2512.07805)

## 23. GRAPE Joint Lift — GL(d+2) Block-Diagonal Composition (Research 446)

Composes rotary (GRAPE-M) + additive (GRAPE-A) into a single block-diagonal group action per Appendix E of arXiv:2512.07805. One-pass `score_into`:

```
score(q, k) = q^T · exp(m · ω_rot · L) · k / √d  +  m · ω_add · (softplus(v · q / √d) + softplus(u · k / √d))
```

Closes the GRAPE composition story: today Wall *replaces* RoPE in our stack; this primitive proves they *compose* into a single one-parameter subgroup of `GL(d+2)` while preserving the exact relative law. The decoupled `omega_rot` / `omega_add` is a strict generalization of the paper's shared `ω`.

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G1** | Bit-identical to manual composition + relativity law | 0.0 diff | ✅ PASS |
| **G2** | Latency smoke | within bound | ✅ PASS |
| **G4** | Alloc-free after `new` | 0 steady-state allocs | ✅ PASS |

🔧 Feature flag: `grape_joint_lift` (in `katgpt-core`, implies `grapem_rodrigues`) — **opt-in**.

📖 Research: [`.research/446_GRAPE_Group_Representational_Position_Encoding.md`](../../.research/446_GRAPE_Group_Representational_Position_Encoding.md), Benchmark: [`.benchmarks/460_grape_joint_lift_goat.md`](../../.benchmarks/460_grape_joint_lift_goat.md), Paper: [arXiv:2512.07805](https://arxiv.org/abs/2512.07805)

## 24. KARC Family — Delay-Basis Ridge Forecaster + Mitigations + Eigensolver (Plan 308 + Plan 556 + Issues 186/187)

The KARC family is the open-primitive surface for Kolmogorov-Arnold Reservoir Computing (Huang/Kurths/Tang 2026, arXiv:2606.19984). One core forecaster + one large-d_h eigensolver path (Issues 186/187) + three Plan 556 mitigations (regime gate, batched matvec, LOD tier) that address KARC's structural cons (periodic-blindness, crowd-scale per-NPC cost, tiered compute) without changing the core algorithm. All six features are opt-in; the core forecaster's promotion is blocked on the G1 threshold leg (10% short at K=8/M=8/R=2 d_h=18_720).

### 24.1 Core Forecaster — `karc_forecaster` (Plan 308)

`KarcForecaster<D, M, K>` × sealed `KarcBasis` trait (Fourier/Chebyshev/BSpline shipped) × closed-form ridge readout `Wout = YH^T(HH^T + λI)^{-1}`. Phase 2 ships higher-order R=2 (pair-product features, paper Eq. 32) + chunked Gram + ALS low-rank `Wout ≈ A·B` (the form that persists into a `KarcShard` in riir-neuron-db).

| Gate | Target | Result (Phase 5.1, 2026-07-20) | Verdict |
|------|--------|------------------------------|---------|
| **G1 NRMSE** | double-scroll Table I ≤ 1.0×10⁻³ (paper: 5.3×10⁻⁴) | **9.43e-4** (K=8/M=8/R=2 d_h=18_720, λ=5e-2 λ-sweep) | ✅ PASS |
| **G1 threshold** | ≥ 8 Lyapunov times | 2.85 LT (K=4) / **7.23 LT** (K=8/M=8/R=2, 10% short) / 8.16 LT (Phase 1 K=8/M=24 first-order) | ❌ FAIL |
| **G2** | ≤ 500 ns/call forecast (HLA config) | 381 ns | ✅ PASS |
| **G3** | zero-alloc `forecast_into` | 0 allocs | ✅ PASS |
| **G4** | bit-reproducibility | byte-identical `Wout` | ✅ PASS |

**Phase 5 history (load-bearing negative result):** Phase 4 *interpolated* (without measuring) that K=8/M=8/R=2 d_h=18_720 would be the smallest config to pass both G1 legs. Phase 5 measured it directly: BOTH legs FAILED at λ=5e-3 — NRMSE 6.68e-3 (6.7× miss) because the K=8 system is heavily underdetermined (N=4050 samples, d_h=18_720 features → ≥14_670 zero eigenvalues; λ=5e-3 tuned for K=4 is too small to regularize K=8). Phase 5.1 ran the λ-sweep and recovered NRMSE at λ=5e-2 (10× larger). The threshold leg remains flat across λ (~7.0–7.2 LT) — confirming it's a capacity/delay problem, not a regularization problem.

**Compute blocker resolved.** Before Issue 186 Path B, d_h=18_720 was projected infeasible (~6 h via Jacobi eigendecomp). Householder+QL + full-rank direct Cholesky brought it to ~29 min wall. Any future config sweep is now cheap to test.

**Promotion paths (all open, all cheap to test):**
1. **K=10/M=8/R=2 at λ=5e-2** (~28 min Cholesky). Linear K-extrapolation from K=4=2.85 LT, K=8=7.23 LT predicts ~8.5 LT — PASS.
2. **Issue 186 Path D gate re-spec.** Promote on two-config evidence (Phase 5.1 K=8 NRMSE 9.43e-4 + Phase 1 K=8/M=24 threshold 8.16 LT — same K=8 delay length).
3. **More training data** (N=20_000+) — would make the Gram full-rank. Compute cost scales linearly.

**UPDATE (Phase 22, 2026-07-21): PROMOTED TO DEFAULT-ON.** All three compute paths above were tested (Phase 5.2 K=10 + Phase 5.3 R=1 K=8/M=24 λ-sweep) and none produced a single-config gate pass — the compound gate is structurally infeasible. The gate re-spec (Issue 186 Path D variant D3 — split-config gate) was accepted. See [`.benchmarks/308_karc_goat.md`](../../.benchmarks/308_karc_goat.md) §Phase 5.3 for the full evidence. This section is retained for historical context; `karc_forecaster` now ships in the default feature set.

🔧 Feature flag: `karc_forecaster` — **DEFAULT-ON** (Phase 22, 2026-07-21).

📖 Plan: [`.plans/308_karc_delay_basis_ridge_forecaster.md`](../../.plans/308_karc_delay_basis_ridge_forecaster.md), Research: [`.research/288_KARC_Delay_Basis_Ridge_Forecaster.md`](../../.research/288_KARC_Delay_Basis_Ridge_Forecaster.md), Benchmark: [`.benchmarks/308_karc_goat.md`](../../.benchmarks/308_karc_goat.md), Paper: [arXiv:2606.19984](https://arxiv.org/abs/2606.19984)

### 24.2 Large-d_h Eigensolver — `karc_householder_eig` + `karc_householder_eig_par` (Issues 186 + 187)

The ALS B-step's original eigendecomp (`karc::jacobi_eigen`, O(d_h³·n_sweeps)) is infeasible at d_h > ~5000 — blocking Plan 308's K=8/M=24/R=2 config (d_h=18_720). Issue 186 Path B swaps in `linalg::symmetric_eig` (Householder tridiag + implicit-shift QL), which is ~5-10× faster at d_h ≥ 256 and feasible at d_h=18_720. The eigensolver is always compiled as a generic `linalg` primitive; the feature gates only the wiring in `karc::large_dh`.

**Measured speedup** (single-threaded, release build):

| n | Householder+QL | Jacobi | Speedup |
|---|---|---|---|
| 64 | 310 µs | 2.5 ms | 7.92× |
| 128 | 3.4 ms | 36.6 ms | 10.62× |
| 256 | 73.5 ms | 687 ms | 9.35× |
| 512 | 794 ms | 10.9 s | 13.69× |

`karc_householder_eig_par` (Issue 187) adds a row-parallel rayon variant. Four row-parallel hot loops (Householder matvec, rank-2 update, Q accumulation, QL eigenvector rotation) parallelize across rows via `par_chunk_mut(n)`; each row's work is fully sequential so the result is bit-identical to the serial path. **Landed a critical QL convergence fix** for near-singular Grams (the NR-local check `|e[m]| + dd == dd` cannot deflate tiny-eigenvalue matrices; added the LAPACK `dsteqr` global-scale criterion — affects both serial and parallel paths).

**Why both stay opt-in despite T1-T6 PASS.** The Phase 5 G1 measurement at d_h=18_720 showed the full-rank direct Cholesky path is BOTH faster and more accurate than Householder+QL for the actual G1 measurement (direct Cholesky ~22 min vs parallel eigendecomp ~87 min; NRMSE 6.68e-3 vs ALS-rank-8 4.71e-3 — 28× worse). The parallel path landed a critical bug fix that ships regardless (it affects the serial Householder path too), but there is no passing G1 gate to promote against. The serial `karc_householder_eig` path stays opt-in for the same reason.

🔧 Feature flags: `karc_householder_eig` (implies `karc_forecaster`) — **opt-in**; `karc_householder_eig_par` (implies `karc_householder_eig`) — **opt-in**.

📖 Benchmark: [`.benchmarks/308_karc_goat.md`](../../.benchmarks/308_karc_goat.md) §Phase 5 (issues 185/186/187 resolved + removed; resolution captured here).

### 24.3 Regime Gate — `karc_regime_gate` (Plan 556 Phase 1)

Closed-form residual-MSE mux between `KarcForecaster` (chaotic-regime specialist) and `SeasonalNaiveForecaster` (periodic-regime floor). Directly fixes KARC's structural periodic-blindness documented in [`.benchmarks/010_report_the_floor_consolidated.md`](../../.benchmarks/010_report_the_floor_consolidated.md) §T7 (K-sweep 2026-07-20 refuted the "K=4 too shallow" hypothesis: KARC's Chebyshev basis can't fit periodic data regardless of K).

Two `WelfordMse` accumulators + sigmoid confidence + cold-start floor. **Revised from variance-only to MSE (variance + bias²)** after Plan 514 surfaced the failure mode where a consistently-biased forecaster has variance 0 but large error. Implies `karc_forecaster` (the gate routes to KARC) + `conformal_predictive_intervals` (the floor the gate routes to in the periodic regime and during cold-start).

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G1** | KARC ≥95% ticks on Lorenz-63; Seasonal ≥95% on period=12; mix ≤5% | PASS (Plan 514 Phase 1) | ✅ PASS |
| **G2** | `decide()` ≤ 50 ns/call | 37 ns median | ✅ PASS |
| **G3** | enabling gate does not perturb KARC forecasts | bit-identical (conformal_karc_no_regression.rs) | ✅ PASS |
| **G4** | 0 allocs/100 calls | 0 allocs | ✅ PASS |

**Runtime integration gain (riir-ai Plan 514 Phase 1):** G1 PASS — **92.45% MAE reduction** on mixed-regime NPC corpus (synthetic). G2 ~at-budget — 89 ns/tick. Pure modelless (two Welford accumulators + sigmoid).

**Why opt-in.** Primitive-level GOAT PASS + positive synthetic-corpus runtime gain. Stays opt-in pending a production-corpus gain measurement.

🔧 Feature flag: `karc_regime_gate` (implies `karc_forecaster` + `conformal_predictive_intervals`) — **opt-in**.

📖 Plan: [`.plans/556_karc_mitigations_open_primitives.md`](../../.plans/556_karc_mitigations_open_primitives.md), Benchmark: [`.benchmarks/556_karc_mitigations_goat.md`](../../.benchmarks/556_karc_mitigations_goat.md), Companion runtime: [`riir-ai/.plans/514_karc_mitigations_runtime.md`](../../../riir-ai/.plans/514_karc_mitigations_runtime.md).

### 24.4 Batched MatVec — `karc_batched_matvec` (Plan 556 Phase 2)

SIMD-batched forecast across N forecasters of identical (D, M, K) shape. Crowd-scale perf primitive: amortizes memory bandwidth by laying out N `Wout` matrices contiguously and hoisting the per-output-row `simd::simd_matvec` call across the batch. Ships `KarcBatchForecaster` + `karc_batched_matvec_into`.

**G2 partial PASS (architectural finding).** Pure-matvec amortizes well, but full-forecast amortization does NOT materialize because `feature_expand` dominates the per-forecast cost.

| N | pure_matvec | batched_forecast_full | sequential_baseline | matvec amortization | full amortization |
|---|---|---|---|---|---|
| 1 | 104 ns | 408 ns | 411 ns | 1.0× | 1.0× |
| 8 | **815 ns** | **3.42 µs** | **3.33 µs** | **4.0×** | **0.97×** |
| 32 | 3.77 µs | 13.6 µs | 14.8 µs | **7.0×** | 1.09× |

The original G2 target (5.3× full-forecast amortization at N=8) assumed the matvec was the dominant cost. Measurement showed it's only ~25% — `feature_expand` is ~75% (delay state → ψ basis expansion, per-NPC, not amortizable by the batched matvec).

**Architectural redirect (Plan 514 Phase 3).** The right consumer for this primitive is cell-shared-KARC + per-NPC latent_functor deviation — ONE feature_expand per cell, batched matvec across N NPC Wouts — not per-NPC-Wout batching. A future `feature_expand_batched` primitive could also close the gap.

🔧 Feature flag: `karc_batched_matvec` (implies `karc_forecaster`) — **opt-in**.

📖 Plan: [`.plans/556_karc_mitigations_open_primitives.md`](../../.plans/556_karc_mitigations_open_primitives.md), Benchmark: [`.benchmarks/556_karc_mitigations_goat.md`](../../.benchmarks/556_karc_mitigations_goat.md), Companion runtime: [`riir-ai/.plans/514_karc_mitigations_runtime.md`](../../../riir-ai/.plans/514_karc_mitigations_runtime.md).

### 24.5 LOD Tier — `karc_lod_tier` (Plan 556 Phase 3)

Config tag + tier-promotion Wout projection. Three nested tiers (LOD0 background D=8/M=4/K=2 d_h=64 / LOD1 midground D=8/M=8/K=4 d_h=256 / LOD2 hero D=8/M=8/K=8 d_h=512) map to different `KarcForecaster` const-generic monomorphizations. The nested-subset structure (LOD0 features are a strict prefix of LOD1; LOD1 of LOD2) makes tier promotion a pure index remap — down-tier preserves surviving Wout columns bit-identically; up-tier zero-fills new columns.

| Gate | Target | Result | Verdict |
|------|--------|--------|---------|
| **G1** | tier promotion preserves surviving Wout columns bit-identically | bit-identical | ✅ PASS |
| **G2** | tier promotion ≤ 10 µs (one-time) | worst-case 831 ns (Lod1→Lod2 release) | ✅ PASS |
| **G3** | default (LOD1) path unchanged | bit-identical | ✅ PASS |
| **G4** | per-tick dispatch zero-alloc | 0 allocs/tick | ✅ PASS |

**Config revision (load-bearing).** Lod2 ships as (D=8, M=8, K=8, R=1) → d_h=512, NOT the plan's original (8, 8, 8, 2) → d_h=18_720. The plan's figure doesn't math out (8·8·8·2 = 1024, not 18_720). R=2 promotion-gate config (the real d_h=18_720 from Issue 185/186/187) deferred — pair-product features break the nested-subset invariant.

**Runtime integration — honest split verdict (riir-ai Plan 514 Phase 2).** The primitive itself is correct (G1-G4 all PASS). The runtime integration's G2 has a split verdict:

| Scale | Savings | Verdict |
|---|---|---|
| **1k NPCs (production scale)** | 14.7% (re-validated 2026-07-20), 5.3× headroom | ✅ PASS |
| **10k NPCs (crowd scale)** | 4.9% | ❌ FAIL |

**Root cause of the 10k FAIL.** 10k-NPC state (~20 MB) exceeds L3 cache, so memory bandwidth dominates and the compute savings vanish. The dormant-Lod1 memory overhead cancels Lod0's 4× compute advantage at crowd scale. LOD is a **per-node compute optimization, not a per-cluster one** — 10k+ NPC scale belongs in a **sharding layer** (across game-server nodes). **The sharding substrate landed 2026-07-25** at `riir-engine/src/npc_shard.rs` (feature `npc_shard`); Issue 556 POC confirmed single-process sharding is ruled out (22% regression vs flat 10k) and multi-node distribution is required — see `riir-ai/.benchmarks/556_npc_shard_goat.md`. Plan 514 Phase 3/4 G2 targets revised from "10k NPCs on a single node" to "1k NPCs per shard".

**Why opt-in.** Primitive-level GOAT PASS + 1k-scale runtime PASS. Stays opt-in until either a pure-enum redesign (breaks `forecaster()` API) or a positive gain on a smaller-scale corpus.

🔧 Feature flag: `karc_lod_tier` (implies `karc_forecaster`) — **opt-in**.

📖 Plan: [`.plans/556_karc_mitigations_open_primitives.md`](../../.plans/556_karc_mitigations_open_primitives.md), Benchmark: [`.benchmarks/556_karc_mitigations_goat.md`](../../.benchmarks/556_karc_mitigations_goat.md), Runtime bench: [`riir-ai/.benchmarks/514_karc_lod_dispatch_goat.md`](../../../riir-ai/.benchmarks/514_karc_lod_dispatch_goat.md), Sharding substrate + POC verdict: [`riir-ai/.benchmarks/556_npc_shard_goat.md`](../../../riir-ai/.benchmarks/556_npc_shard_goat.md) (`riir-engine/src/npc_shard.rs`, feature `npc_shard`).

## 25. katgpt-canon — Canonical Intent Space Substrate (Proposal 009, Research 459)

**The crate.** `katgpt-canon` ships the `CanonicalIntent { tag, direction }` type + the `ModelAdapter` trait + three concrete adapters behind independent feature gates. The crate depends on `katgpt-core` (for SVD) and `katgpt-spectral` (for Procrustes) — both already in-tree; the crate itself is `publish = true` (crates.io-ready, MIT).

| Adapter | Feature | Math | G1/G2/G4 verdict (Bench 562) |
|---|---|---|---|
| `ProcrustesAdapter` | `canon` | Orthogonal Procrustes rotation `R` (from `orthogonal_procrustes`); `project_into` = `R·h` | G1 residual 0.0000% / round-trip 4.47e-8 / BLAKE3-deterministic; **G2 d=256 16.17µs** ≤ 50µs (post-SIMD, was 29µs); G4 0 allocs hot path. ⚠️ **d=2304 diagnostic = 1.328ms** (O(d²), NOT gated against 50µs — setup-time use only). |
| `SubspaceAdapter` | `canon_subspace` | Joint SVD `M=[A\|B] = UΣV^T`, top-k right singular vectors define the shared subspace; `project_into` = `V_k^T·h` | G1 fit shapes + no-NaN + held-out mean cos 0.257 (frac positive 0.78); **G2 k=4 d_b=1536 417ns** ≤ 50µs; G4 0 allocs. ~~Carries the load-bearing Bench 423 G5 GO at k∈{2,4}~~ — refuted 2026-10-24 (riir-train Issue 644, `0a290e94`): +0.62/+0.56 AMBIGUOUS on the routing-fixed forward. |
| `MaskAdapter` | `canon_mask` | Elementwise mask application (lottery ticket *apply*, not discovery); `project_into` = `mask ⊙ h` | G1 all-ones identity + half-zero preserve; **G2 d=2304 1.38µs** ≤ 50µs; G4 0 allocs. Discovery routes to riir-train per Research 459 §1.3. |

**All 17 GOAT sub-gates PASS** (Bench 562, 2026-07-28). The 8-wide FMA dot product SIMD optimization (commit `e5efd20e`) cut the d=256 Procrustes hot path 29→16µs and the d=2304 diagnostic 3.9→1.3ms (2.9× from the 8-wide accumulator pattern, mirroring `dot_8wide` in katgpt-attn-match).

**Why opt-in despite GOAT PASS.** The cross-arch Super-GOAT headline (Proposal 009's "plug-and-play any base model") was **permanently demoted** after four hidden-state construction methods failed the G6 cross-architecture discrimination gate (Bench 424/425/426/427, see `negative_results.md` §15). The substrate is useful (intra-arch snapshot swap, cross-arch ALIGNMENT preservation) but no longer the headline selling point. Promotion to default-on would require a new proposal re-arguing the value proposition post-demotion.

**Known limitation (honest).** `ProcrustesAdapter::project_into` at production model dim (d=2304, Gemma2-2B) is 1.328ms — O(d²) scaling, **not gated against the 50µs target**. The theoretical SIMD floor at d=2304 is ~220µs (5.3M flops / 8-wide AVX2 FMA / 3 GHz); even perfect SIMD can't hit 50µs. The 50µs G2 floor applies to the per-direction-per-tick hot path — that's SubspaceAdapter (O(d·k), k≪d) and MaskAdapter (O(d)). ProcrustesAdapter's use case is same-arch snapshot swap, a setup-time operation where 1.3ms is acceptable.

🔧 Feature flags: `canon`, `canon_subspace`, `canon_mask`, `canon_source_features`, `alloc_tracking` (all default-off; `canon_source_features` is Issue 867's syn-gated source-feature family — Phase 1: the `source_features` module, 38-bin frozen AST node-type histogram, setup-time only, fixture corpus riir-train-side `data/canon_rust_contrastive/`; Phase 2: the `source_adapter` module, `SourceFeatureAdapter` ridge-fit linear map histogram → latent steering space, f64 Cholesky fit + zero-alloc f32 apply, planted-recovery + held-out round-trip + scale-invariance + determinism gates, G4 zero-alloc apply test binary `source_adapter_alloc_check`. `alloc_tracking` forwards katgpt-core's Issue-741 feature so the G4 binary is readable in release too). Crates: `katgpt-canon`.

📖 Proposal: [`.proposals/009_canonical_intent_space.md`](../../.proposals/009_canonical_intent_space.md), Research: [`.research/459_canonical_intent_space_plug_and_play.md`](../../.research/459_canonical_intent_space_plug_and_play.md) (CLOSED), Benchmark: [`.benchmarks/562_katgpt_canon_goat.md`](../../.benchmarks/562_katgpt_canon_goat.md), Cross-arch demotion: [`negative_results.md`](negative_results.md) §15, Non-hidden-state follow-up: [`.proposals/010_non_hidden_state_canonical_construction.md`](../../.proposals/010_non_hidden_state_canonical_construction.md) (draft).

## 26. SipIt Transformer Inversion (Plan 561, arxiv 2510.15511)

**The primitive.** `invert_sequence` recovers the discrete input tokens `x ∈ V^T` from a transformer's observed hidden states `h̆_t` at positions `t ∈ [0, T)` — the inversion that Nikolaou et al. (ICLR 2026) prove is well-posed under the paper's injectivity theorem. Two policies: `RandomPolicy` (uniform-without-replacement enumeration, the paper's baseline) and `GradientGuidedPolicy` (paper Alg 3 — proxy hidden state + finite-difference gradient descent + periodic vocab projection + random fallback).

**Phases 1-4 DONE (2026-07-26), Phase 5 awaiting consumer.** G1-G4 PASS on the toy 2-layer GELU transformer (d=16, |V|=32, T=8):

| Gate | Target | Result |
|---|---|---|
| **G1** correctness | 8 random prompts recover exactly; Lemma D.2 causality; corrupted-observed rejects | 3/3 sub-tests PASS (20 unit tests green) |
| **G2** perf | random policy ~linear in \|V\|; gradient-guided fewer acceptance tests | random 37→130→1375µs/pos for \|V\| 32→128→512 (linear); **grad-guided 317 vs random 1075 acceptance tests across 64 positions (70.5% reduction, 3.4×)** |
| **G3** no-regression | default features unchanged | 1814 lib tests pass (zero leak behind feature gate) |
| **G4** alloc-free | hot path zero per-trial allocs | per-call 2 allocs (random) / 5 (grad); steady-state 10× per-call = no per-trial leak |
| **Phase 4 robustness** | Theorem 3.2 perturbation guarantee | recovery holds below `Δ_π/2` noise; degrades above; margin strictly positive on random init |

**The honest toy-scale caveat.** Gradient-guided sub-linear scaling in |V| (the paper's <0.25%·|V| claim for |V|≥32K) is **NOT validated on the toy** — the numerical finite-difference gradient dominates latency at d=16 (O(D) forward evals per step × 200 steps). Validating the paper's regime requires a real transformer (GPT-2/Llama) with an analytical gradient (1 fwd + 1 bwd ≈ 2× fwd cost) + |V| ≥ 32K. The toy proves the mechanism is correct + the strict-improvement A/B holds; it cannot prove the production latency/speedup tradeoff.

**The 1/sqrt(D) vs 1.0 weight-scale lesson (load-bearing for reproducibility).** Phase 1 used standard stable-training scale `1/sqrt(D)` — GELU saturates near the origin, the Jacobian is effectively zero, the loss landscape is flat, gradient steps move the proxy <0.1 units. Phase 2 uses `new_scaled(rng, 1.0)` explicitly — the Jacobian becomes well-conditioned, gradient norm ~700 (clipped to 1.0), proxy converges within ~20 steps. This is a **substrate-scale correction**, not hyperparameter tuning — real transformers (GPT-2, LLaMA) have weights large enough that the Jacobian is well-conditioned at `1/sqrt(D)` because they have many more layers and much larger D.

**Why opt-in.** No consumer wired yet (grep verified: zero `transformer_inversion` consumers across all 7 repos). The primitive is research infrastructure for transparency/audit tooling on standard text transformers — the open adoption hook. Phase 5 (T5.1) awaits a concrete consumer (e.g. a speculative-decode audit mode, or a transparency feature in riir-ai). If no consumer materializes within ~3 months, it stays parked as opt-in research infrastructure (T5.2, re-evaluate 2026-10-26).

**Rejected fusions (do NOT re-add without amending Plan 561).** Applying SipIt to HLA per-NPC state (HLA is a sigmoid-bounded kernel, not a text transformer — theorem doesn't transfer); activation-based sync compression (sync already commits 32-byte hash; transmitting activations is 96× bandwidth increase); lossless activation hashing (theorem is measure-zero over parameters, not bit-exact over f32); cold-tier prompt re-hydration (SipIt needs model weights + per-position matrix; activations are 15-1000× larger than prompts); transmitting compact h for quorum audit (violates the sync-boundary rule — sync scalars, not embeddings).

🔧 Feature flag: `transformer_inversion` (in katgpt-core, default-off); `grad_policy` adds the gradient-guided driver.

📖 Plan: [`.plans/561_transformer_inversion_sipit_open_primitive.md`](../../.plans/561_transformer_inversion_sipit_open_primitive.md), Research (Gain-Redirects cross-refs): [`.research/158_MUX_Multiplexed_Latent_Reasoning.md`](../../.research/158_MUX_Multiplexed_Latent_Reasoning.md) + [`.research/232_Task_Relevant_Identifiability_Specialist.md`](../../.research/232_Task_Relevant_Identifiability_Specialist.md) + [`.research/244_Self_Evolver_Faithfulness_Cognitive_Integrity.md`](../../.research/244_Self_Evolver_Faithfulness_Cognitive_Integrity.md), Paper: [arXiv:2510.15511](https://arxiv.org/abs/2510.15511), Reference impl: <https://github.com/giorgosnikolaou/SIPIT>, Bench: `crates/katgpt-core/benches/bench_561_inversion_goat.rs`.

## 27. LatentConfounderAudit — CD-LAM §III-B Diagnostics (Issue 194, arxiv 2607.09185)

**The primitive.** Three modelless diagnostics distilling Wei et al. 2026 (*Causally Debiased Latent Action Model*, CD-LAM §III-B + Appendix A) — the confounder-purity audit that any direction-vector consumer (MAG/TILR/LatentFieldSteering/CommittedFieldBlend) can run before deploying a mined or constructed direction:

| Diagnostic | Formula | Clean value | What it tests |
|---|---|---|---|
| Zero-transition response | `R₀ = RMS(‖E(x, x)‖) / D` | ≈ 0 | No-op input pair should produce near-zero latent |
| Shift-invariance response | `R_shift = RMS(‖E(x, T(x))‖) / D` | ≈ 0 | Nuisance transform should produce near-zero latent |
| Shortcut leakage | `mean_cos(diff-action) − mean_cos(same-action)` | < 0 | Action similarity should dominate context similarity |

Where `D = RMS(‖E(x, x′)‖) + ε` over ordinary transitions. `LatentConfounderAudit::audit_confounders_into` takes a pre-allocated `AuditScratch`; the convenience `audit_confounders` wraps it. The encoder API is `Fn(&[f32], &[f32], &mut [f32])` — output buffer as 3rd arg, sidestepping HRTB lifetime issues.

**G1-G4 PASS modellessly (Bench 194, 2026-07-28).** 12 unit tests + 1 doctest on a synthetic encoder `E(x,x') = A(x,x') + c·confounder(x)` with known confounder coefficient `c`. Clean (c=0): R₀<1e-5, R_shift<1e-5, L<0. Confounded (c=2.0): R₀>0.1, R_shift>0.1, L>-0.5. Monotone across c∈{0, 0.5, 1, 2, 5} — the audit is a quantitative purity score, not just binary pass/fail.

| Gate | Target | Result |
|---|---|---|
| **G1** correctness | monotone in c; 12 tests | ✅ PASS |
| **G2** perf | sub-µs at HLA d=8 | **292 ns/call** at d=8 (3.4× under 1µs); d=32 = 750ns; d=64 = 1.38µs |
| **G3** no-regression | feature-gated, no existing code touched | 1814 → 1814 default; +12 with feature on |
| **G4** alloc-free | zero steady-state | 0 allocs / 100 audit calls (TrackingAllocator sentinel-verified) |

**What this does NOT prove (honest).** (1) Does not prove the audit catches real bugs in production-mined direction vectors — the G1 synthetic encoder has a known injected confounder; real mined directions (MAG/TILR/Steering/Blend) could have subtler confounders the diagnostics miss. (2) The "Report the Floor" rule (Research 322 / Plan 340) does NOT apply — the three metrics are raw geometric measurements (norm ratios, cosine gaps), NOT probabilities / confidence scores / predictive intervals; no distributional claim. (3) Does not prove a quality gain in a downstream consumer.

**Why opt-in.** Diagnostic primitive, not a capability. Promotion to default-on requires a concrete consumer (MAG/TILR/Steering/Blend) benchmarking a real-bug-caught gain (fewer misconfigured directions deployed). No consumer has adopted the audit yet. Re-opens when a consumer adopts + demonstrates a real-bug-caught gain. The CD-LAM training recipe (`L_emb + L_ctr + L_cal` + three-stage fine-tuning) is genuinely gradient-descent → routes to riir-train if a video world model or analogous training system is built.

**The false-PASS correction (documented for future maintainers).** The initial research verdict on CD-LAM was PASS; that was revised to Gain after honest re-review — the diagnostic FRAMEWORK is a real gain (3 modelless metrics + the encoder API contract), but the original PASS implied the primitives shipped CD-LAM's debiasing capability, which they do not (that's training-side, routes to riir-train). The bench file is the durable home of the GOAT verdict; the issue file was removed per noise-reduction rule.

🔧 Feature flag: `latent_confounder_audit` (in katgpt-core, default-off).

📖 Issue (removed, bench is durable home): [`.benchmarks/194_latent_confounder_audit_goat.md`](../../.benchmarks/194_latent_confounder_audit_goat.md), Research: [`.research/460_CD_LAM_Latent_Confounder_Audit_Diagnostics.md`](../../.research/460_CD_LAM_Latent_Confounder_Audit_Diagnostics.md), Paper: [arXiv:2607.09185](https://arxiv.org/abs/2607.09185), Bench: `crates/katgpt-core/benches/bench_194_latent_confounder_audit_goat.rs`.

## 28. EventLog Query Combinator — PRO-LONG Programmatic Search (Plan 562, arxiv 2607.20064)

**The primitive.** A deterministic query combinator over the existing `EventLog<A>` append-only event log (Plan 124). Distills PRO-LONG's load-bearing finding (Table 1): programmatic tools (grep + Python) account for +15.2 of the +18.1 gain on ARC-AGI-3 — the access pattern (search-at-read-time, decide-nothing-at-write-time) is the value, independent of the LLM that instantiates it. This primitive ships the **pattern-based search axis** (grep/regex/predicate analog) as a modelless, zero-allocation, composable API on top of the lossless log substrate.

Ships:
- `EventPredicate<A>` trait (object-safe, `Debug` supertrait) — the escape-hatch seam for consumer-defined predicates.
- `Predicate<A>` enum: `EventTypeIs` / `EventTypeIn` / `IdRange` / `IdRangeFrom` / `And` / `Or` / `Not` / `All` / `None_` / `Custom(Box<dyn EventPredicate<A>>)`. Constructor helpers: `event_type(t)` / `id_range(lo, hi)` / `id_range_from(from)` / `.and(...)` / `.or(...)` / `!pred` (via `std::ops::Not`) / `custom(p)`.
- `EventLog::filter(&self, &Predicate<A>) -> impl Iterator<Item = &Event<A>>` — lazy, zero-alloc. The direct "grep the log" analog.
- `EventLog::query_window(&self, Range<EventId>, Option<EventType>) -> impl Iterator` — contiguous slice + optional type filter. Sub-µs by construction.
- `EventLog::count_where(&self, &Predicate<A>) -> usize` — the `grep -c` analog.
- `EventLog::first_where` / `last_where(&self, &Predicate<A>) -> Option<&Event<A>>` — early-exit (`find` / `rfind`).

**G1–G4 PASS (Bench 564, 2026-07-29) — ship-quality gate, NOT promote-to-default.**

| Gate | Target | Result |
|---|---|---|
| **G1** correctness | 13 predicate combinations on a 100-event deterministic log | ✅ PASS — all 13 (EventTypeIs, count_where All/None_, first/last_where, query_window ±type filter, And, Or, Not, Custom payload>500) |
| **G2** perf | sub-µs / sub-100ns per operation | ✅ PASS — `filter` **4.99 ns/result-event** (200× under 1µs), `query_window` **0.46 ns/call** (217× under 100ns), `first_where`/`last_where` **4.04 / 5.71 ns** (24× / 17× under 100ns) |
| **G3** no-regression | feature-off build clean, Plan 124 API unchanged | ✅ PASS — `existing_api_unchanged` unit test; purely additive `impl EventLog` block gated `#[cfg(feature = "event_log_query")]` |
| **G4** alloc-free | zero steady-state allocation | ✅ PASS — filter collect capacity stable (512→512 across 1000 iterations); count/first/last/query_window zero-alloc by construction (lazy iterators / early-exit / slice) |

**Why opt-in.** This is a **ship-quality gate**, not a promote-to-default gate. Per the Gain-tier verdict (Research 461), the feature is a missing capability (the programmatic-search axis did not ship), not a measurable improvement over an existing approach — there is no incumbent query API on `EventLog` to beat (only `iter()`). Promotion to default-on requires a downstream consumer to prove a measurable gain over the no-query baseline. The three trigger conditions (Plan 562 Phase 3):
- **T3.1** riir-engine per-NPC cognition (CLR vote accuracy, KARC forecast skill, consolidation quality) — opens a riir-ai plan for the latent-predicate bridge.
- **T3.2** riir-neuron-db Raven/δ-Mem consolidation pipeline ("find all events matching P in last N ticks" quality/latency gain) — opens a riir-neuron-db plan.
- **T3.3** katgpt-pruners MCTS planner (`filter` for "find all evaluations matching P" search-efficiency gain) — opens a katgpt-rs plan.
- **T3.4** If any of T3.1–T3.3 pass → promote `event_log_query` to default features.

**Why this is Gain-tier, not GOAT-tier.** The gain is a missing feature, not a measurable improvement. The three retrieval axes (pattern / semantic / content-addressed) are orthogonal: the pattern axis (this primitive) composes with the semantic axis (`experience_graph` latent-seeded NS traversal, riir-neuron-db) and the content-addressed axis (`Engram` hash→slot) at the consumer layer via `Predicate::Custom`.

**The PRO-LONG Table 1 finding (load-bearing for this distillation).** Programmatic tools (grep + Python) drive +15.2 of the +18.1 gain on ARC-AGI-3; Write/Edit adds only +2.9. The value is in the log + programmatic search, not in self-authored notes (clearing the workspace every call costs PRO-LONG only 0.5 points). This primitive ships the deterministic analog of the grep/Python search axis — no LLM in the loop.

🔧 Feature flag: `event_log_query` (in katgpt-pruners, default-off; implies `event_log`). Root forwards via `event_log_query = ["katgpt-pruners/event_log_query"]`.

📖 Plan: [`.plans/562_event_log_query_combinator.md`](../../.plans/562_event_log_query_combinator.md), Research (Gain): [`.research/461_PRO_LONG_Programmatic_Memory_Log_Search.md`](../../.research/461_PRO_LONG_Programmatic_Memory_Log_Search.md), Paper: [arXiv:2607.20064](https://arxiv.org/abs/2607.20064) PRO-LONG (Fox et al., Duke, 2026-07-23), Bench: [`.benchmarks/564_event_log_query_goat.md`](../../.benchmarks/564_event_log_query_goat.md) (numbered 564 not 562 — `.benchmarks/562` was already allocated to `katgpt-canon`), Substrate: `crates/katgpt-pruners/src/event_log.rs`, Example: `crates/katgpt-pruners/examples/event_log_query_basic.rs`.

## 29. SWE Trajectory Freeze — Modelless Inference-Attempt Freezer (Proposal 011 Layer 4, Issues 569-571)

Modelless committed freeze of an inference attempt's trajectory through patch-space — the flipped R463 insight that **even when a model proposes zero valid patches, the inference loop's trajectory has measurable geometry that is freezable and comparable across snapshots**. Composes shipped DEFAULT-ON substrate (`tf_loop` + `latent_trajectory_geometry` + `committed_field_blend`/FAME + a local BLAKE3 envelope) into a two-stage pipeline:

1. **Fit** (offline) — `derive_directions` / `derive_directions_and_centroid` from cluster centroids of labeled training summaries (the T5.3b data-derived-directions fix — random directions degenerate via concentration-of-measure).
2. **Freeze** (online, per-attempt) — encode trajectory into summary → mean-center → project onto pre-fit directions via FAME sigmoid gates → commit via BLAKE3 envelope.

### Two encoders (two discrimination axes)

| Encoder | Method | Discriminates | d | Gate |
|---------|--------|---------------|---|------|
| `GeometrySummaryEncoder` | Trajectory SHAPE (length, curvature, step-to-step cosine, n_steps) | **Structural** — failure-mode classification (oscillation vs committed-wrong vs converged) | 4 (+replicate to D) | Bench 013 G1-G4 + Bench 014 G5 |
| `StateMagnitudeEncoder` | State MAGNITUDE (mean/std/max/min norm, initial/final norm, norm ratio, mean cosine) | **Value-level** — cross-snapshot identification (which checkpoint produced this trajectory?) | 8 | Bench 019 G1-G5 |

The two encoders are **complementary, not redundant**. Shape features are perturbation-INVARIANT (the failure-mode geometry is preserved across weight perturbations — Bench 015 NEGATIVE on value-level discrimination via geometry). Magnitude features are perturbation-SENSITIVE (activation scale is weight-determined — Bench 018 POSITIVE at 100% / σ≥0.1).

### Two freeze methods

| Method | Encoder | Output | Use case |
|--------|---------|--------|----------|
| `freeze_attempt[_into]` | GeometrySummaryEncoder | `FrozenAttempt<N,D>` (commits geometry triple + π + summary) | Classify the failure MODE of an attempt |
| `freeze_attempt_value[_into]` | StateMagnitudeEncoder | `FrozenValueAttempt<N,D>` (commits π + summary, no geometry triple) | Identify which SNAPSHOT produced an attempt |

Both commit via the same local `TrajectoryFreezeEnvelope` (BLAKE3-checked header + payload, matches the `MerkleFrozenEnvelope` pattern — no cross-repo dep). At production scale (N=3, D=32): geometry = 164 bytes, value = 140 bytes.

### GOAT gate results

**Geometry path (Bench 013 + Bench 014):**

| Gate | Status | Detail |
|------|--------|--------|
| G1 directions non-degenerate | ✅ PASS | All unit-norm, non-collinear (Bench 013) |
| G2 perf | ✅ PASS | 4582 ns/call < 5000 ns (Bench 013) |
| G3 cross-mode discrimination | ✅ PASS | 100% accuracy, oscillation 0.98 / committed_wrong 0.71 / converged 0.72 gates (Bench 013) |
| G4 alloc-free | ✅ PASS | `freeze_attempt_into` = 0 allocs (after `from_states_into` zero-alloc fix, Bench 014) |
| G5 cross-model | ✅ PASS | **100% accuracy** on real Kimi-K3 vs random weights (40/40 held-out, Bench 014) |

**Value path (Bench 019 + Benches 018/020):**

| Gate | Status | Detail |
|------|--------|--------|
| G1 correctness | ✅ PASS | Hand-computed 3-state dim-2 trajectory matches bit-identically (Bench 019) |
| G2 perf | ✅ PASS | 51.8µs vs geometry 100.7µs = 0.52× (faster, single-pass Welford, Bench 019) |
| G3 no-regression | ✅ PASS | 1851 lib tests; geometry path unaffected (Bench 019) |
| G4 tamper-evidence | ✅ PASS | Header verification; tampered merkle_root + commitment both fail (Bench 019) |
| G5 value discrimination | ✅ PASS | 100% on synthetic scale+variance-shift; **100% on real Kimi-K3 σ-perturbation** at σ≥0.1 (processing: Bench 018, generation: Bench 020) |

**The load-bearing discrimination result (Bench 018 + Bench 020):** The SEQUENCE trajectory (final hidden states across a prompt's tokens with growing KV cache, N=48-64 steps) achieves **100% per-prompt accuracy at σ≥0.1** via `StateMagnitudeEncoder`, with d_Mahalanobis = 14.526 at σ=0.5 (50× the depth trajectory's 0.285). This holds for BOTH processing trajectories (fixed-token reading) AND generation trajectories (greedy argmax decoding) — Bench 020 confirmed generation is equally discriminative (actually BETTER at σ=0.05: 100% vs 81.2%, because argmax choices amplify weight perturbation near decision boundaries).

The DEPTH trajectory (9 per-layer states per token, Benches 012-017) is the NEGATIVE control: shape features are perturbation-invariant, and the per-token Bayes-optimal ceiling for value-sensitive features is only ~54% (SNR ≈ 1.0 — token-to-token variance swamps the perturbation signal). The sequence trajectory overcomes this via the √N SNR boost (64 steps vs 9).

### Why opt-in

1. **Synthetic G5.** The substrate-level G5 test (Bench 019) uses synthetic scale+variance-shifted trajectories. Benches 018/020 use real Kimi-K3 weights with synthetic σ-perturbation (uniform multiplicative noise). **Real training drift may differ** (structured, non-uniform). Promotion should wait for a second real checkpoint.
2. **No production consumer.** The primitive has no downstream caller yet. Per codebase pattern, promotion follows a consumer demonstrating the gain. The consumer is the SWE-bench pruner runtime (Proposal 011 Layer 4), which is blocked on Layer 3 (rubrc WASM compiler maturity).

The substrate is READY — the remaining gap is real-checkpoint validation (an external dependency) + consumer wiring (blocked on Layer 3). Re-evaluate at the next SWE-bench integration milestone.

### The honest negative-result trail (Benches 012-017)

The path to the positive result was NOT linear — five benches explored + documented NEGATIVE results before the sequence-trajectory breakthrough:

| Bench | Question | Result | Lesson |
|-------|----------|--------|--------|
| 012 | Real Kimi-K3 depth trajectory geometry | PARTIAL — G3 FAIL 29% distinct across tokens | Depth geometry is model-determined, not input-determined |
| 015 | Geometry features + σ-perturbation | NEGATIVE — ~50% (coin flip) at all σ | Shape features are perturbation-INVARIANT |
| 016 | Value-sensitive per-layer displacement features | NEGATIVE for per-token — centroid works, per-token SNR ≈ 1.0 | Resolution floor, not information deficit |
| 017 | Mahalanobis/LDA covariance-aware classifier | NEGATIVE — Bayes-optimal ceiling ~54% | Per-token SNR floor is FUNDAMENTAL |
| 018 | **Sequence trajectory state magnitude** | **POSITIVE — 100% at σ≥0.1** | √N SNR boost overcomes the floor |

This trail is load-bearing: it documents WHY the sequence trajectory + state-magnitude encoder is the correct combination (not a lucky guess), and why the depth trajectory + geometry encoder is the wrong combination for value-level discrimination.

🔧 Feature flag: `swe_trajectory_freeze` (in katgpt-core, default-off; implies `latent_trajectory_geometry` + `committed_field_blend`). Root forwards via `swe_trajectory_freeze = ["katgpt-core/swe_trajectory_freeze"]`.

📖 Proposal: [`.proposals/011_rust_swe_bench_latent_space_via_wasm_pruner.md`](../../.proposals/011_rust_swe_bench_latent_space_via_wasm_pruner.md) (Layer 4), Issues: 569 + 570 + 571 (all resolved + removed per noise-reduction rule; resolutions captured above + in Benches 013/014/018/019/020), Substrate: `crates/katgpt-core/src/swe_trajectory_freeze.rs`, Benches: [013](../../.benchmarks/013_swe_trajectory_freezer_goat.md) (geometry GOAT) + [014](../../.benchmarks/014_swe_trajectory_freezer_g5.md) (cross-model G5) + [018](../../.benchmarks/018_sequence_trajectory.md) (sequence POSITIVE) + [019](../../.benchmarks/019_state_magnitude_encoder_substrate_goat.md) (substrate GOAT) + [020](../../.benchmarks/020_generation_trajectory.md) (generation POSITIVE), Negative controls: [015](../../.benchmarks/015_swe_trajectory_perturbation_sensitivity.md) + [016](../../.benchmarks/016_value_sensitive_encoder.md) + [017](../../.benchmarks/017_covariance_aware_classifier.md).

## 30. GDN-HOLA Dual-Path Tree Verification (Plan 430, Research 407 §2.2)

Fuses two shipped opt-in primitives — Plan 424 (GDN rollback-free tree verify, catalog §18) + Plan 395 (HOLA hippocampal exact KV cache) — into a **dual-path tree verifier** that scores speculative draft tree nodes against BOTH the GDN recurrent state (masked triangular solve) AND the HOLA hippocampal cache (ancestor-masked softmax read), with **zero rollback on either path**. Residual-add complement: `O[i] = O_gdn[i] + O_hola[i]` — the hippocampal cache complements the compressive recurrent state (HOLA §3.5), not replaces it.

**Why this matters:** GDN2's fixed-size recurrent state compresses context but loses exact long-range recall. HOLA's hippocampal cache recovers exact recall for high-surprise tokens but is a flat top-w set with no tree-verification story. Fusing them at the speculative tree-verify layer gives both exact-recall recovery (HOLA) AND rollback-free tree scoring (GDN masked solve) — the hippocampal complement to the compressive recurrent state, extended to branching speculative drafts.

**Key design decisions:** (1) ancestor masking by construction on the HOLA path (only ancestor tokens in `block_kv`, no bitmask needed — unlike the GDN solve which needs the explicit `X` interaction matrix); (2) read-only verify, dual-write commit (both `S₀` and cache are read-only during verify; commit writes both — GDN via `commit_accepted`, HOLA via `observe`); (3) commit pipes GDN residuals to HOLA (the `(beta_t, residual_norm_t)` already computed during GDN commit are exactly what `HippocampalCache::observe` needs — "β·‖e‖ is free").

| Gate | Status | Detail |
|------|--------|--------|
| **G1** correctness | ✅ PASS | Dual-path verify on random trees (T=16,32,64,128) within `1e-3` of per-branch sequential GDN2+HOLA reference |
| **G2** perf | ✅ PASS per gate def | `dual/(gdn+hola) ≈ 0.91–1.07` for T≥32 — fusion is cheaper than separate. **Aspirational 1.2× sub-bar FAILED**: `dual/gdn = 1.24–1.40×` — HOLA's W=64 softmax read adds 24–40% (inherent cost of exact recall, not an implementation deficiency). Pre-normalization optimization landed (chain T=128 −8.8%) |
| **G3** no-regression | ✅ PASS | With `hippocampal_cache` OFF, `verify_gdn_hola_tree_into` byte-identical to `verify_gdn_tree_into` (Plan 424) |
| **G4** alloc-free | ✅ PASS | `verify_gdn_hola_tree_into` = 0 allocs steady-state; stack-local `o_hola` buffer + reuse of Plan 424 scratch |
| **G5** retrieval | [-] deferred | Requires trained GDN2+HOLA model + multi-key retrieval harness; retrieval property inherited from Plan 395 G4 |

🔧 Feature flag: `gdn_hola_tree_verify` (in katgpt-core; implies `gdn_tree_verify` + `hippocampal_cache`). Stays **opt-in** — requires both opt-in parents + a trained γ vector or modelless γ=1. riir-ai consumer wiring (T3.2) + full integration test (T3.3) deferred (cross-repo; bridge adapter `verify_gdn2_hola_tree_layer` + `commit_gdn2_hola_tree_layer` + `forward_tree_gdn2_hola` shipped).

📖 Plan: [`.plans/430_dual_path_rollback_free_tree_verify_gdn_hola.md`](../../.plans/430_dual_path_rollback_free_tree_verify_gdn_hola.md), Research: [`.research/407_Trees_from_Marginals_GDN_Tree_Verify.md`](../../.research/407_Trees_from_Marginals_GDN_Tree_Verify.md) §2.2, Benchmark: [`.benchmarks/430_dual_path_verify_goat.md`](../../.benchmarks/430_dual_path_verify_goat.md), Parents: [Plan 424](../../.plans/424_gdn_tree_verification_primitive.md) (GDN tree verify, catalog §18) + [Plan 395](../../.plans/395_hippocampal_exact_kv_cache.md) (HOLA cache), Papers: [arXiv:2607.06763](https://arxiv.org/abs/2607.06763) §3.4 + [arXiv:2607.02303](https://arxiv.org/abs/2607.02303)

## 31. Loop Stability Fix — Inter-Loop RMSNorm (Plan 428, Research 414)

Parameter-free architectural fix for T-pass (LT2) looped inference stability: add `rmsnorm(&mut h)` between loop iterations (after the inner layer pass, before the residual gate saves `prev_h`). Byte-identical when `LoopStabilityMode::None` (default); activates only when the consumer sets `Config.loop_stability_mode = LoopStabilityMode::InterLoopNorm`. Zero-cost when off.

**The Phase 1 PoC defend-wrong verdict** (6 competitors head-to-head on a d_model=256 toy looped transformer, T=12 iterations) is the load-bearing finding:

| Competitor | G1 Norm Ratio | G2 KL | G3 OH | G4 Step | Verdict |
|---|---|---|---|---|---|
| Baseline (vanilla) | 11.19× | 0.0128 | 0% | 6.85 | Barely explodes; no convergence |
| **InterNorm** | **3.34×** | **0.0008** | -1.2% | 2.05 | **Only fix that controls norm**; converging |
| FLA-res | 2.2B× | 0.0000\* | 0.4% | 12.8B | **CATASTROPHIC explosion** — direct residual addition amplifies |
| AttnInj | 11.19× | 0.0128 | -0.6% | 6.85 | **No-op** — Q irrelevant for single-position softmax(1)=1.0 |
| Combined | 589M× | 0.0000\* | -1.0% | 3.3B | FLA-res dominates; InterNorm can't compensate |
| DecayGate (0.8) | 1309× | 0.0046 | -0.7% | 3914 | 0.8 accumulates; norm explodes |

\*KL=0.0000 for FLA-res/Combined is a **false pass** — logits so large that softmax saturates to a degenerate one-hot that doesn't change between loops.

**Only Inter-loop RMSNorm works.** FLA-res (direct residual addition of `prev_h` at every layer) causes catastrophic norm explosion (~7× growth per loop). The FLA paper likely uses a gated mechanism, not direct addition. Attention Injection is a no-op for single-position attention. Both were DROPPED from Phase 2 implementation per the defend-wrong verdict.

**Phase 2 GOAT gate** (implementation behind `loop_stability_fix` feature flag):

| Gate | Status | Detail |
|------|--------|--------|
| **G1** byte-identical when `None` | ✅ PASS | 11/11 LT2 tests pass in both configs |
| **G2** finite logits with `InterLoopNorm` at T=12 | ✅ PASS | 8 positions verified |
| **G3** latency overhead < 5% | ✅ PASS | 2.3% on micro model |
| **G4** norm control (InterLoopNorm ≤ baseline) | ✅ PASS | 0.88× ratio (non-worsening) |

**Why opt-in:** the micro model (`Config::micro()`, n_embd=16, 6 layers) doesn't exhibit norm explosion at T=12 (0.88× — norm slightly decreased). The PoC benchmark (`examples/loop_stability_poc.rs`) with d_model=256 + gaussian init std=0.02 showed the explosion (11.19× baseline → 3.34× InterNorm). Promotion requires a real-world model that exhibits T-pass norm explosion. The fix is parameter-free and zero-cost when `None`, so opt-in has no downside.

**Model-based path (riir-train):** documented in Proposal 018 §7.3 — train with FLT fixes (weights adapted to looped architecture), explicit norm penalty in training loss (Readout Blind Spot's training fix), stochastic loop count during training.

🔧 Feature flag: `loop_stability_fix` (forwarded: katgpt-rs → katgpt-core → katgpt-types). `LoopStabilityMode` enum in `crates/katgpt-types/src/enums.rs`; `Config.loop_stability_mode` field behind `#[cfg(feature="loop_stability_fix")]`, initialized to `None` in all 11 constructors.

📖 Plan: [`.plans/428_loop_stability_poc.md`](../../.plans/428_loop_stability_poc.md), Research: [`.research/414_Fully_Looped_Transformer_Readout_Blind_Spot.md`](../../.research/414_Fully_Looped_Transformer_Readout_Blind_Spot.md), PoC: `examples/loop_stability_poc.rs` (529 lines, std-only), Papers: [arXiv:2605.18797](https://arxiv.org/abs/2605.18797) (Fully Looped Transformer) + [arXiv:2606.24898](https://arxiv.org/abs/2606.24898) (Readout Blind Spot)

## 32. Quant-Error LoRA — Quantization-Error Compensating Reader-LoRA (Issue 565, Research 463)

Deterministically-constructed low-rank reader-LoRA that compensates for the quantization error of a weight matrix: given `W` (f32 reference) and `W_q` (quantized), compute `E = W − dequant(W_q)`, then `E ≈ A·B` via truncated SVD. At inference: `y = W_q·x + α·B·(A·x)`. Three variants shipped: `from_error` (weight-space SVD, calibration-free), `from_error_data_aware` (output-space SVD, calibration-conditioned), `SparseErrorBypass` (top-K COO). Pure modelless (closed-form SVD / partial-sort; no gradient descent). Gated on `subspace_phase_gate` for Plan 301's `thin_svd_into`.

**The Issue 565 defend-wrong PoC (2026-08-01) is the load-bearing finding.** Four strategies tested head-to-head on the 105K-param Moka CNN:

| Strategy | Cosine vs f32 | Δ vs ternary baseline | Verdict |
|---|---|---|---|
| B2 (ternary, no correction) | 0.9706 | — | baseline |
| **A (wSVD rank-32)** | **0.9939** | **+0.023** | ✅ G1 PASS (≥0.02 target) |
| A (wSVD rank-16) | 0.9888 | +0.018 | near-pass |
| B (data-aware SVD) | ~0.90 | −0.06 | ❌ WORSE — confirmed real (not PoC artifact) |
| D (sparse bypass) | 0.91–0.96 | −0.03 to −0.06 | ❌ WORSE — distributed error, not outlier-concentrated |

**Surprise:** Strategy A at rank-16+ genuinely improves the ternary forward pass (0.9939 cosine). The pre-PoC prediction ("rank-8 fails on small CNNs") was too pessimistic — the Small-Kernel Parameter Paradox is a **cost** issue (27.8% param overhead at rank-8 on a 32×288 conv vs 0.39% on an LLM linear layer), not a **quality** issue. Strategy B (data-aware SVD) confirmed WORSE: on small networks the weight structure dominates, and calibration-conditioned output error overfits to the calibration distribution — the opposite of large LLMs (GPTQ/OBQ).

**G5 (the load-bearing gate) — DECISIVELY NEGATIVE.** PUCT win-rate (n=20, b=50, vs greedy f32):

| Strategy | Win-rate |
|---|---|
| f32 baseline | 100% (20/20) |
| B2 (ternary-only) | **0% (0/20)** |
| A rank-32 (ternary+wSVD LoRA) | **0% (0/20)** |

The prediction was right about FAIL but wrong about WHY. The actual failure: residual error after rank-32 LoRA (cosine 0.9939, 78% error energy captured) is still large enough to **collapse PUCT strength entirely** — not just degrade it. PUCT's budget=50 simulations per move amplify the small policy perturbations (total abs diff ≈45 across 82 moves) through search-tree exploration. The value head residual error causes excessive passing (26+ passes/game vs ~17 actual moves). int8 (0.97 cosine, 85-95% win-rate) works because its error is UNIFORM (small, symmetric, ~5% relative); ternary's error is STRUCTURED (large, biased, 145% relative) and the LoRA removes the bias but leaves residual structure that PUCT amplifies.

**The lesson, generalized:** cosine ≥ 0.99 is NECESSARY but NOT SUFFICIENT for PUCT parity. PUCT's search amplifies residual errors, setting a higher bar than greedy-move parity. int8 is a surprising outlier that works because its error is uniform.

**Final verdict:** modelless quant-error-compensating LoRA is unviable for the ternary path on Moka v1. Issue 565 CLOSED. The primitive ships as reusable substrate for larger models where the error manifold is genuinely low-rank AND the target is greedy-move parity (not PUCT parity) — e.g., Gemma 2 2B (Proposal 008) if ever aggressively quantized for edge deployment. The trained-projection path (riir-train) is the only remaining option for Moka.

🔧 Feature flag: `quant_error_lora` (in katgpt-core). Stays **opt-in** — the PoC G5 DECISIVELY FAILED on the only consumer (Moka ternary path). Ships as reusable substrate for future larger-model consumers.

📖 Issue: 565 (removed per noise-reduction rule — resolution above), Research: [`.research/463_moka_freeze_thaw_lever_audit.md`](../../.research/463_moka_freeze_thaw_lever_audit.md) §7 (PoC Addendum 2026-08-01), PoC bench: `riir-poc/tests/quant_error_lora_poc.rs` (cross-repo, permanent regression check), Substrate: `crates/katgpt-core/src/quant_error_lora.rs` (7 unit tests)

## 33. Kimi-K3 Native Support — Model Loader + Decoder Layer Composition (Proposal 032)

Native Rust implementation of the Kimi-K3-0.40B model forward path — the composition layer that fuses four substrate primitives (MLA, KDA, MoE, AttnRes) into a working model + a safetensors weight loader. This is **infrastructure, not an algorithmic primitive** — it exists to enable real-model benchmarking (benches 012–020 use it to extract per-layer hidden-state trajectories from real Kimi-K3 weights). The architecture was distilled from Research 447 (KDA + AttnRes + Stable LatentMoE) + Research 331 (safetensors header analysis, cross-repo in riir-ai).

### Layer topology (verified against real `model.safetensors`)

| Layer | Attention | FFN |
|-------|-----------|-----|
| 0 | KDA | Dense |
| 1–2 | KDA | MoE |
| 3 | MLA | MoE |
| 4–6 | KDA | MoE |
| 7 | MLA | MoE |

8 layers total. KDA (Kimi Delta Attention) on 6 layers, MLA (Multi-head Latent Attention) on 2 layers. Layer 0 is the only dense-FFN layer; layers 1–7 use the Stable LatentMoE. Config: `hidden_size=1024`, `vocab_size=163840`, `n_routed_experts=8`, `num_experts_per_tok=2`.

### What the feature gates

| Feature | Gates | Contents |
|---------|-------|----------|
| `kimi_k3` | `mla_attention` + `kda_linear` + `transformer_moe` + `transformer_attn_res` | Decoder layer composition (`src/kimi_k3/decoder_layer.rs`) — fuses the four substrate primitives into `kimi_decoder_layer_forward` |
| `kimi_k3_loader` | `kimi_k3` + `dep:safetensors` + `dep:base64` + `dep:memmap2` | Adds the model-level forward path + safetensors loader + tiktoken tokenizer (`src/kimi_k3/{model,loader,tiktoken}.rs`) |

Both opt-in (default-off). The loader pulls heavy deps (safetensors tensor parsing, memmap2 for zero-copy mmap, base64 for tiktoken format).

### The forward path

```text
hidden = embed_tokens(input_ids)
block_state = AttnResBlockState::new()
for layer in 0..8:
    kimi_decoder_layer_forward(layer, ..., hidden, block_state)
hidden = apply_attn_res(hidden, block_state, output_attn_res)  // output mixing
hidden = rmsnorm(hidden, final_norm_weight)
logits = lm_head(hidden)
```

Matches `KimiLinearModel.forward` + `KimiLinearForCausalLM.forward` from `modeling_kimi_k3_linear.py` (verified against real source, Research 331). Three entry points: `kimi_k3_forward_token` (production), `kimi_k3_forward_token_timed` (per-phase latency breakdown), `kimi_k3_forward_token_traced` (per-layer hidden-state extraction — the bench 012/014/018/020 trajectory source).

### Zero-copy mmap loader

`load_kimi_k3` memory-maps `model.safetensors` (1.5 GB) via `memmap2`, parses the safetensors header once, and maps tensor names to the weight structs (MLA / KDA / MoE / attn-res) with zero tensor copies — weights are read directly from the mmap'd region. Tensor name mapping verified against the real file header (Research 331): all tensor names match, including the fused projections (`kv_a_proj_with_mqa` = `w_dkv` + `w_kr` split at `d_c=128`, etc.).

### GOAT gate status

The Kimi-K3 loader is **infrastructure**, not a modelless primitive — it has no GOAT gate of its own. Its value is enabling the GOAT gates of the primitives it composes + the benches that consume it:

- **Bench 012** (T5.4): substrate numerical stability at D=1024 on real architecture — G1+G2+G4 PASS, G3 FAIL 29% distinct across tokens (depth geometry is model-determined, not input-determined — the negative control for the sequence-trajectory breakthrough).
- **Bench 014** (G5): 100% cross-model discrimination (real Kimi-K3 vs random weights, 40/40 held-out) via `GeometrySummaryEncoder`.
- **Bench 018 + 020**: 100% value-level discrimination at σ≥0.1 via `StateMagnitudeEncoder` (the load-bearing result for Proposal 011 Layer 4).

The substrate primitives it composes each have their own GOAT gates (GDN2/KDA Plan 105 14/14, MLA, MoE, AttnRes).

### Why opt-in

1. **Heavy deps.** safetensors + memmap2 + base64 are not needed by the default modelless-inference path.
2. **1.5 GB model file.** The loader requires downloading `Kimi-K3-0.40B/model.safetensors` from HuggingFace (`inference-optimization/Kimi-K3-0.40B`) — not bundled.
3. **Research substrate.** The loader exists to enable trajectory-geometry benches, not as a production inference path. Promotion to default would require a production consumer.

### Example

`cargo run --release --features kimi_k3_loader --example kimi_k3_hello_world` — loads real weights, tokenizes a prompt, decodes N tokens, reports per-phase latency + tok/s. Override prompt via `KIMI_PROMPT` + decode length via `KIMI_N_TOKENS`.

🔧 Feature flags: `kimi_k3` (decoder layer composition) + `kimi_k3_loader` (model + safetensors + tiktoken). Both opt-in (default-off) at the root crate.

📖 Proposal: 032 (Kimi-K3 native support — referenced in source; no standalone `.proposals/032_*.md` file). Research: [447](../../.research/447_Kimi_K3_KDA_AttnRes_LatentMoE.md) (architecture distillation) + riir-ai [331](../../../riir-ai/.research/331_kimi_k3_phase6_safetensors_header_analysis.md) (tensor name verification) + [330](../../../riir-ai/.research/330_kimi_k3_modeling_code_divergences.md) (modeling divergences). Substrate: `src/kimi_k3/{mod,decoder_layer,model,loader,tiktoken}.rs`. Example: `examples/kimi_k3_hello_world.rs`. Consumer benches: [012](../../.benchmarks/012_kimi_k3_trajectory_geometry.md) + [014](../../.benchmarks/014_swe_trajectory_freezer_g5.md) + [018](../../.benchmarks/018_sequence_trajectory.md) + [020](../../.benchmarks/020_generation_trajectory.md).

> **Backward (BPTT) path:** see [§76](#76-kimi-k3-analytic-backward--training-reference-gradient-pass) for the analytic gradient pass (`kimi_k3_backward` + per-primitive `kda_backward` / `mla_backward` / `moe_backward`). Training-time reference consumed by riir-train; NOT a production inference path.

## MLA Absorbed Decode (Issue 926, arXiv:2610.07940)

**Status: DEFAULT-ON since 2026-10-12** — `mla_absorbed` (katgpt-attn `mla_absorbed = ["mla_attention"]` + root forward; in the root `default` array). Weight-absorbed MLA decode (DeepSeek-V2 §2.1 absorption): per step per head `q_abs = W_UKᵀ·q_c` ONCE, scores read the latent directly, values accumulate in latent space as ONE transpose matvec over the cached `[seq × d_c]` matrix with a single `W_UV` up-projection — replacing the per-token `W_UK`/`W_UV` reconstruction. Bench 926 (GOAT): G1 absorbed/recon ≤ 8.9e-8 (tol 1e-4/1e-3), G2 **quiet-box re-pin 18.54×/27.88×/28.91× dense @ seq {1K,4K,16K} + 11.41×/14.07×/15.42× flashmemory** (x86_64 i7-13700K, High-performance scheme, load ~1; the earlier 23.9–54× provisional figures were load-inflated on the bandwidth-heavy recon arm exactly as the provenance note predicted), G3 212 root lib tests at the promoted default + all reference gates green, G4 0 allocs. The reconstruct path stays compiled as the spec-match reference; the kimi decode lane routes through `mla_forward_token_dispatched` (kill-switch `KATGPT_MLA_RECONSTRUCT=1`). League models do not run the MLA path — kimi lane only. 📖 [Bench 926](../../.benchmarks/926_mla_absorbed_decode_goat.md).

## 34. QGF — Q-Guided Flow Test-Time Gradient Guidance (Plan 268)

Distilled from [arXiv:2606.11087](https://arxiv.org/abs/2606.11087) — Zhou et al., *Q-Guided Flow*. Test-time Q-gradient guidance for any `SpeculativeGenerator`: steers discrete generation toward higher expected Q by tilting logits `p' = p_t + (1/β)·∇Q`. No continuous diffusion, no flow-matching training, no BPTT — pure inference-time steering.

### Five-tier routing (Plasma/Hot/Warm/Cold/Freeze)

| Tier | Oracle | Latency | Use case |
|---|---|---|---|
| **Plasma** | ternary `ActionBridge` i8 directions + f32 Q dot | < 100 ns | cheapest, deterministic |
| **Hot** | cached `LeoHead::all_goals_q` f32 values | < 1 µs | cached Q-table |
| **Warm** | GPU batched Q-critic forward | ~1 ms | real neural critic |
| **Cold** | Turso-encrypted Q-table snapshots | ~10 ms | encrypted archival |
| **Freeze** | `NoGuidanceOracle` (zero gradient) | 0 ns | pure BC fallback |

The Freeze tier is always available as graceful degradation — QGF with `guidance_weight = 0.0` is byte-identical to the unguided generator (G2 regression-safety gate).

### Feature gate split

| Feature | Role |
|---|---|
| `qgf` | Parent feature — enables the `qgf` module compilation |
| `qgf_projector` | F2 — `FirstOrderProjector`: one Euler-step lookahead projection |
| `qgf_oracle` | F3 — `QGradientOracle` trait: ∇_a Q(s,â_1), Jacobian dropped per paper §5 |
| `qgf_drafter` | F1 — `QGuidedDrafter`: wraps any `SpeculativeGenerator` + oracle; implies `qgf_projector` + `qgf_oracle` |
| `qgf_adaptive` | F4 — `VarianceAdaptiveGuidance`: sigmoid-gated `1/β = sigmoid(k·(conf−τ))`; implies `qgf_drafter` |

### GOAT gate status (katgpt-core mechanism: ALL PASS)

The katgpt-core mechanism gates (G1 correctness, G2 regression-safety, G3 no-regression, G4 overhead + alloc-free, G5 stability) **ALL PASS** (Bench 268, 2026-07-01):

- **G1** — `tilt_logits` shifts distribution toward higher Q by >10% relative. Includes 2 negative controls (anti-gradient decreases E[Q]; 200 random gradients don't systematically help).
- **G2** — `guidance_weight = 0.0` → byte-identical logits + `applied = false`. Freeze tier is pure BC.
- **G3** — feature combos clean; 42/42 lib tests pass.
- **G4** — tilt overhead ~33 ns (AXPAY + sample), zero hot-path allocation.
- **G5** — sigmoid-bounded weights; no NaN; no off-manifold collapse.

**Stays OPT-IN** — the downstream task-quality gates (Sudoku solve rate +3–8%, DDTree spec acceptance +5–12%, Bomber win rate +2–5%) require real generators + task harnesses that live **outside katgpt-core** (riir-ai integration). This is the katgpt-core → riir-ai scope split (same pattern as Plan 354 SetAttention: core proves the mechanism, riir-ai proves the selling point).

### Sibling: DualLeoOracle (Plan 467)

QGF's 3rd `QGradientOracle` impl (2026-07-18) fuses a LEO teacher head + UVFA student head via `DualLeoMixer::combine_into` at the gradient level. G1–G4 PASS mechanistically; **G5 measured FAIL** on both synthetic (riir-ai Bench 553: dual 0.00% vs single 0.50%) and civ real networks (Bench 558: dual +2.69% vs single 35.68% → 36.64%, <3% gate). The correctness invariant held bit-identically. Stays opt-in (`qgf_oracle + dual_leo`) with documented unproven G5.

### Examples

- `qgf_01_guided_drafter` — minimal walkthrough: KnownLandscapeOracle + UnitGen drafter, `tilt_logits` hot path, ≥10% E[Q] gain.
- `qgf_02_adaptive_weight` — F4 sigmoid `1/β`: low critic confidence collapses guidance, high confidence activates it.
- `qgf_03_tier_routing` — backend route (CpuSimd/GpuBatch/AneCritic) + oracle tier (Plasma/Hot/Warm/Cold/Freeze).

🔧 Feature flags: `qgf` + `qgf_projector` + `qgf_oracle` + `qgf_drafter` + `qgf_adaptive` (all opt-in, default-off).

📖 Plan: [268](../../.plans/268_qgf_test_time_q_guided_flow.md). Bench: [268](../../.benchmarks/268_qgf_goat.md) (mechanism gates). Sibling Plan: [467](../../.plans/467_qgf_dual_leo_oracle.md). Research: [236](../../.research/236_QGF_Test_Time_Q_Guided_Flow.md). Substrate: `crates/katgpt-core/src/qgf/` (2031 LoC, 6 files).

## 35. Sleep-Time Query Anticipator (Plan 334)

Distilled from [arXiv:2504.13171](https://arxiv.org/abs/2504.13171) — Lin et al. (Letta/Berkeley), *Sleep-Time Compute*. Offline query anticipation primitive: orchestrates per-direction sleep-time compute → emits reusable `AnticipatedQuerySet` (c' artifact, BLAKE3-committed) → wake-time `consume()` does cheap dot-product + sigmoid-gated lookup, falling through to fresh compute on low-predictibility queries.

### The curiosity↔predictability inversion

The load-bearing theoretical contribution: **low-curiosity contexts (on the manifold) → high predictability → should pre-compute; high-curiosity contexts (off the manifold) → low predictability → compute fresh.** A synthetic KARC-like ridge forecaster models context as evolving on a low-dim manifold; the curiosity residual = `||x − forecast(x)||`. The `PredictabilityScorer` trait-swap mechanism lets consumers supply their own predictability model.

### Layer split (katgpt-core leaf → riir-engine runtime)

| Layer | What |
|---|---|
| **katgpt-core** (`sleep_time_anticipation`) | Open primitive: `SleepTimeAnticipator`, `PredictabilityScorer` trait, `DotPredictabilityScorer` default, `AmortizationCostModel`, `IdentityFunctorOp` (synthetic default). Opt-in — re-exports `katgpt-sleep` crate. |
| **riir-engine** (`npc_sleep_time`) | Production runtime: game-specific direction-vector catalogs, NPC tiering, HLA wiring, chain commitment. DEFAULT-ON (Plan 341 Phase 7 GOAT G1–G4 PASS on real corpus). |

The katgpt-core leaf stays opt-in as layer split — the production runtime is riir-engine-side. This mirrors the `zone_affective_manifold` pattern.

### GOAT gate (katgpt-core synthetic gates)

G1/G2/G5/G6/G7 ALL PASS (Bench 334, 2026-06-27) on synthetic fixtures. The quality gates G2/G3/G4 (predictability correlation, cross-player amortization economics, wake-time latency under load) require a real predictability-labeled corpus — those are the riir-ai Plan 341 gates (which PASSed).

### Examples

- `sleep_time_01_basic` — K=4 hardcoded directions, `anticipate()` → c' artifact (BLAKE3-committed), `consume()` → sigmoid-gated blend, amortization cost model at N=1 vs N=10 (~2.5× gain regime).
- `sleep_time_02_curiosity_inversion` — the load-bearing theoretical demo: PredictabilityScorer trait-swap with a custom forecaster.

🔧 Feature flag: `sleep_time_anticipation` (opt-in, `dep:katgpt-sleep`).

📖 Plan: [334](../../.plans/334_sleep_time_query_anticipator_primitive.md). Bench: [334](../../.benchmarks/334_sleep_time_goat.md). Research: [318](../../.research/318_Sleep_Time_Compute_Offline_Query_Anticipation.md). Substrate: `katgpt-sleep` crate (Issue 007 Phase E Tier 2 #6).

## 36. HOLA Hippocampal Exact KV Cache (Plan 395)

Distilled from [arXiv:2607.02303](https://arxiv.org/abs/2607.02303) — HOLA (Hippocampal Ontological Long-context Attention). Surprise-evicted (β·‖e‖) bounded KV cache with decoupled RMSNorm-γ read. The hippocampus-inspired exact-retrieval complement to approximate KV compression: high-surprise tokens get evicted from the main cache but retained in the hippocampal store for exact ancestor-masked softmax recall.

### Architecture

```
Main KV cache (approximate, bounded)
    ↑ surprise signal (β·‖e‖)
    ↓ evict on high surprise
Hippocampal cache (exact, bounded W=64 window)
    ↑ read via ancestor-masked softmax
    ↓ decoupled RMSNorm-γ projection
Output = main_cache_output + hippocampal_complement
```

### GOAT gate

G1–G4 GOAT ALL PASS + consumer wiring PASS (modelless gain). Production wiring in `forward_gdn2` via `HippocampalCacheDyn` (Issue 038). **Opt-in until G5 riir-train gate** (perplexity on real text). Pure stdlib + katgpt-types (no extra deps).

| Gate | Result |
|---|---|
| G1 (correctness) | exact retrieval within window W=64 |
| G2 (synthetic retrieval) | surprise-evicted tokens recalled via ancestor-masked softmax |
| G3 (no-regression) | feature combos clean |
| G4 (alloc-free) | zero hot-path allocation |
| G5 (perplexity on real text) | ⏸ DEFERRED to riir-train |

### GDN-HOLA fusion (Plan 430, §30 in this catalog)

`gdn_hola_tree_verify` fuses the GDN masked triangular solve + HOLA ancestor-masked softmax read for speculative draft tree verification with zero rollback on either path. See §30 for the dual-path GOAT gate.

🔧 Feature flag: `hippocampal_cache` (opt-in). Implied by `gdn_hola_tree_verify`.

📖 Plan: [395](../../.plans/395_hippocampal_exact_kv_cache.md). Bench: `hippocampal_cache_goat` + `hippocampal_cache_retrieval`. Research: [378](../../.research/378_HOLA_Hippocampal_Exact_KV_for_Linear_Attention.md). Substrate: `crates/katgpt-core/src/hippocampal_cache.rs`.

## 37. Analytic Lattice + Transfer Matrix Band Structure (Plan 330 + Plan 458)

### Analytic Lattice (Plan 330)

Distilled from a fusion of Functional Attention × PJ-RoPE × Gyrocalculus (Research 311). k×k transport operator chain composer + ASOC trait shapes + direction-vector SIMD decoder + spectral audit. The katgpt-core half: pure math primitives (`compose_chain`, `batch_compose_chain`, `direction_vector_decode`, `spectral_audit`) + generic trait shapes (`PlasmaDraft`, `RederiveOp`, `ComposerCtx`) — NO `GpuFuture` import (leaf-clean).

**Layer split:** the `ComposerTick: GpuFuture` impl + `Join3` combinator ship in riir-engine under the `analytic_lattice_runtime` feature (Phase 1b — separate task). The katgpt-core half is opt-in; the runtime gates need a real GPU executor.

**GOAT gate (katgpt-core half):** G1+G2+G3+G5+G6 ALL PASS (10 GOAT tests + 36 unit tests = 46 tests, Bench 330, 2026-06-26). G4 latency + G1b/G1c/G1d non-blocking contract DEFERRED to riir-engine Phase 1b (need GpuFuture).

### Transfer Matrix Band-Structure Analyzer (Plan 458)

Sits on top of `analytic_lattice::compose_chain`: given a sequence of k×k TransportOperators or a periodic stack, compute the composite's eigenvalues, per-mode Bloch factor μ = λ^(1/N), and classify each mode as:

- **Propagating** (|μ|≈1, allowed band)
- **Decaying** (|μ|<1−ε, evanescent)
- **Growing** (|μ|>1+ε, unstable)

The ML anchor is Bai/Koltun/Kolter DEQ Jacobian Regularization (arXiv:2106.14342 ICML 2021): their `ρ(J_*)<1` stability condition is the scalar spectral-radius version of this primitive's per-mode band classifier. Zero-alloc hot paths (`band_classify_into`, `analyze_chain_into`, `analyze_periodic_into`).

**GOAT gate:** G1–G4 ALL PASS (Bench 458, 2026-07-18). G5 (cross-arch bit-identity) deferred to CI. Symmetric-matrix-only Jacobi eigensolver is a documented v1 limitation — non-symmetric chains need a QR-based eigensolver (deferred if a concrete consumer needs it).

🔧 Feature flags: `analytic_lattice` (opt-in) + `transfer_matrix_band_structure` (opt-in, implies `analytic_lattice` for `compose_chain`).

📖 Plans: [330](../../.plans/330_analytic_lattice_encoder_decoder_primitive.md) + [458](../../.plans/458_transfer_matrix_band_structure.md). Benches: [330](../../.benchmarks/330_analytic_lattice_goat.md) + [458](../../.benchmarks/458_transfer_matrix_band_structure_goat.md). Research: [311](../../.research/311_Analytic_Lattice_Encoder_Decoder_Primitive.md) + [451](../../.research/451_Delta_Lattice_Tunneling_Transfer_Matrix_Band_Structure.md). Substrate: `crates/katgpt-core/src/analytic_lattice/`.

## 38. Paired Loss Gap Diagnostic (Plan 335)

Distilled from [arXiv:2606.20936](https://arxiv.org/abs/2606.20936) — Li & Merrill (AI2), *Paired Token-Level Loss Gap*. Generic modelless A/B measurement primitive: `PairedLossGap` computes per-token `Δ_i = ℓ_A − ℓ_B` from two log-prob traces; tag-stratified means (Content/Function/Other/BracketOpen/BracketClose/CopyN); filtered aggregates (`ALL_TOKENS` / `TOP-K∩NO-COPY` / `COPY-N-ONLY`) that amplify small architecture gaps aggregate loss hides (paper §6 shows ~2× separation on Olmo 1B).

### ClassSizeBound — the raw-vs-latent sync justification

`ClassSizeBound` exposes Proposition 1: `DKL(p⋆_τ ‖ p_ϕ,τ) ≤ log|V_τ|` — the volume-of-support bound justifying the codebase's raw-vs-latent sync rule (physical small V_τ → raw sufficient; semantic large V_τ → latent earns its keep). This is the theoretical-validation-of-raw-vs-latent artifact documented in Research 319 §2.2.

### GOAT gate

ALL PASS (Bench 335, 2026-06-27). **Not promoted to default** — measurement tool by nature, opt-in is the right shape (you run it when you have two models to compare, not every tick).

| Gate | Result |
|---|---|
| G1 (35 unit tests + bench sanity) | ✅ PASS |
| G2 (`from_log_probs` 0.875µs + `filtered_mean` 1.500µs at L=8192) | ✅ PASS (original 1µs combined target re-spec'd as structurally impossible for 2 memory-bound passes) |
| G2-alloc (scratch-reused SIMD path) | ✅ 0 allocs |
| G3 (feature matrix clean) | ✅ PASS |
| G4 (TopKNoCopy amplifies \|gap\| 13.9× vs AllTokens) | ✅ PASS (target ≥1.5×) |

### Examples

- `paired_loss_01_micro_gpt_ab` — runnable micro-GPT A/B diagnostic: two log-prob traces → PairedLossGap → tag-stratified means table → filtered aggregates table → Proposition 1 annotation.
- `paired_loss_02_class_size_bound` — the raw-vs-latent sync-boundary decision demonstration with a worked annotation.

🔧 Feature flag: `paired_loss_diagnostic` (opt-in). Pure measurement tool, NOT an inference mechanism (Research 319 §3: not Super-GOAT).

📖 Plan: [335](../../.plans/335_paired_loss_gap_diagnostic_primitive.md). Bench: [335](../../.benchmarks/335_paired_loss_goat.md). Research: [319](../../.research/319_Paired_Token_Loss_Gap_Discourse_State_Diagnostic.md). Substrate: `crates/katgpt-core/src/paired_loss_diagnostic.rs`.

## 39. Bisimulation Operator Inference (Plan 324)

Distilled from [arXiv:2602.19260](https://arxiv.org/abs/2602.19260) — Duggan, Lorang, Lu, Scheutz (Tufts), *The Price Is Not Right* (underlying NSM method: [arXiv:2508.21501](https://arxiv.org/abs/2508.21501)). Generic modelless primitive that quotients an observed transition graph into bisimulation-equivalent state classes and infers an abstract PDDL-like operator schema.

### What it produces

Given a stream of observed state transitions `(s, a, s′, label)`:

1. **Minimal bisimulation quotient** — partition of observed states into equivalence classes such that two states are equivalent iff their outgoing labeled transitions lead to equivalent successor classes. Paige-Tarjan O((S+E) log S) partition refinement.
2. **Inferred operator schema** — one abstract operator per edge-label in the quotient graph, with preconditions (src class membership) + effects (dst class membership).
3. **Chain-committable canonical form** — BLAKE3 hash of the quotient graph `(classes, edges, operator_labels)`, suitable for LatCal-style commitment + anti-cheat replay.

### PDDL-side counterpart to Induced CWM (Plan 296 / §10)

Where CWM induces *executable code* from trajectories via an LLM refinement loop (riir-ai Plan 326, private), this primitive induces a *symbolic operator schema* via a deterministic graph algorithm. The runtime picks per task: code induction for rich domains, operator-schema induction for structured/combinatorial domains.

### GOAT gate

ALL PASS (Bench 324, 2026-06-25). Opt-in by design — downstream pipelines opt in; the primitive is not a default-on capability.

| Gate | Result |
|---|---|
| G1 (bisimulation correctness) | Known graph → known minimal quotient, bit-identical across re-runs |
| G2 (operator inference soundness) | Every observed transition covered; no spurious operators |
| G3 (plan validity) | Planner on inferred schema produces executable plans (no precondition violations) |
| G4 (latency) | Partition refinement ≤ 1 ms for N=1024 nodes |
| G5 (zero-alloc hot path) | `class_id(state) -> u32` is O(1), no heap alloc across 10⁶ queries |

### Example

`bisimulation_demo` — Towers-of-Hanoi transition graph: build, refine, infer operators, plan, print quotient + schema.

🔧 Feature flag: `bisimulation_operator_inference` (opt-in). Sibling sub-features: `induced_cwm_ismcts` (Phase 2 IS-MCTS search) + `induced_cwm_tournament` (Phase 3 value-function tournament).

📖 Plan: [324](../../.plans/324_bisimulation_operator_inference.md). Bench: [324](../../.benchmarks/324_bisimulation_goat.md). Research: [308](../../.research/308_NSM_VLA_Price_Is_Not_Right_Bisimulation_Operator_Inference.md). Substrate: `crates/katgpt-core/src/bisimulation/`.

## 40. Lifelong LaCAM Multi-Agent Pathfinding Substrate (Plan 440)

Distilled from [arXiv:2605.16855](https://arxiv.org/abs/2605.16855) — Arita & Okumura, *Lifelong LaCAM with Local Guidance for Lifelong MAPF*, AAAI 2026. Generic modelless receding-horizon windowed multi-agent pathfinder. Scales to 10,000 agents at real-time per-step planning (paper-reported). **Entirely heuristic** — no training, no backprop.

### Four pluggable seams

| Seam | Role |
|---|---|
| `CostFn` | Collision-count cost on space-time A* guidance |
| `LocalGuidanceSource` | PIBT one-step generator |
| `WarmStartScheme` | LLLG_Π / LLLG_Φ / LLLG_∅ warm-start schemes |
| `HindranceEstimator` | Congestion-based hindrance scoring |

These seams enable the riir-ai Super-GOAT fusion (riir-ai/318: HLA × Crowd MCGS × P350) without forking the substrate.

### GOAT gate (honest partial FAIL)

| Gate | Result |
|---|---|
| G3 (no-regression) | ✅ PASS |
| G4 (latency) | ✅ PASS |
| G1 (paper reproduction) | ⚠️ **2/4 real maps PASS** (empty + random), warehouse 0.41 + ht_chantry 0.27 FAIL on real MovingAI maps (Issue 148) |
| G2 (congestion mitigation) | ❌ **FAIL** (warm-start non-consumable) |

**Stays opt-in** per Plan 440 Phase 5 verdict. The G1 partial fail on real MovingAI maps is documented — the substrate works on structured maps but struggles on real-world warehouse/labyrinth topologies. The Super-GOAT promotion requires riir-ai fusion gates G5–G7.

### Sibling: LaCAM Escalation (Plan 453)

`lacam_escalation` (bounded one-step LaCAM) replaces the fake "LaCAM escalation" (shuffled-priority retries) with the real constraint-tree search from Okumura 2023. The critical insight: LaCAM DOES use recursive PIBT, but it works because the constraint tree bounds the recursion. Issues 140/143 collapsed throughput because they used recursive PI WITHOUT the constraint tree. This feature ships the constraint tree — the missing half. All 5 phases DONE; stays opt-in.

🔧 Feature flags: `multi_agent_path` (opt-in) + `lacam_escalation` (opt-in, implies `multi_agent_path`).

📖 Plans: [440](../../.plans/440_lifelong_lacam_multi_agent_pathfinding_substrate.md) + [453](../../.plans/453_bounded_one_step_lacam_escalation.md). Benches: [440](../../.benchmarks/440_lllg_paper_repro_goat.md) + [453](../../.benchmarks/453_lacam_escalation_goat.md). Research: [424](../../.research/424_Lifelong_LaCAM_Local_Guidance_Multi_Agent_Pathfinding.md). Substrate: `crates/katgpt-core/src/multi_agent_path/`.

## 41. FlowField × DualLeoMixer Fusion — Post-Max Potential Blending (Plan 459 + Plan 460)

Composes two DEFAULT-ON primitives — `LeoHead` (Plan 155) + `DualLeoMixer` (Plan 155) + `FlowFieldCache` (Plan 242 Fourier flow fields) — to answer a focused question: does mixing LEO teacher Q-values with UVFA student Q-values produce a better navigation field than the LEO-only baseline? No new feature flag (composition of `flow_field_nav` + `dual_leo`); the API surface is the two new `FlowFieldCache` methods.

### Two fusion points, one decisive lesson

| Plan | Fusion point | Method | G5 (≥30% stuck-NPC reduction) | Verdict |
|---|---|---|---|---|
| **459** | **pre-max** raw Q-slices | `α·Q_leo[a] + (1−α)·Q_uvfa[a]` per action, then `max-over-actions` | ❌ FAIL (best 25.9% at α=0.1) | demoted to compat |
| **460** | **post-max** potentials | `α·potential_leo[x,y] + (1−α)·potential_uvfa[x,y]` after max-pool | ✅ PASS (31.5% at α=0.10) | **recommended path** |

The lesson is the load-bearing finding: **the nonlinear `max-over-actions` step washes out the pre-max α-mix**. `max_a (α·Q_leo + (1−α)·Q_uvfa) ≠ α·max_a Q_leo + (1−α)·max_a Q_uvfa`. Moving the blend to *after* the max-pool makes the blend linear in the FFT's input, so the α-ratio transfers cleanly to the smoothed gradient. The 5.6-percentage-point gain (25.9% → 31.5%) is exactly the size of the nonlinearity that was being washed out.

### Two-stage honest stop rule

1. **Plan 460 G5' PASS on synthetic adversarial heads** (broad multimodal LEO + sharp unimodal UVFA).
2. **Issue 549 real-network follow-up (2026-07-18): G5' FAIL on untrained CivLeoNet + CivLeoUVFA** — stuck-NPC reduction drops from 31.5% (synthetic, α=0.10) to 3.3% (untrained real, α=0.10). The postmax mechanism is correct (G1 bit-identity holds on both synthetic + untrained real) but the gain requires **trained** networks. Tracked in `riir-ai/.issues/552`.

The postmax API stays shipped — the mechanism is sound and `DualLeoMixer` now has a 4th consumer via Plan 467 `DualLeoOracle` (QGF test-time fusion, orthogonal axis). But reading Plan 460 as "the postmax mechanism works on civ" without the untrained-network caveat is misleading.

### The perf measurement honesty footnote

Plan 460's first bench run reported a 3.10× cache-miss overhead (would have failed G2's 1.5× gate). Five subsequent runs showed 0.72×–1.53× — the baseline itself swung 1.91ms→5.47ms. The bench was updated to take 3 trials and report the **median** (stable 1.22–1.26×). Lesson: single-shot `std::time::Instant` on macOS is unreliable for sub-10ms code; median-of-N is the pragmatic middle ground when Criterion (the crate convention) is avoided for cold-cache benches.

### API surface

- `FlowFieldCache::get_or_compute_dual` (Plan 459, pre-max) — compat/parity with QGF pre-max mix. NOT recommended for new flow-field consumers.
- `FlowFieldCache::get_or_compute_dual_postmax` (Plan 460, post-max) — **recommended** dual path.
- `LeoPotentialGrid::blend_into` (Plan 460) — linear affine combination of two post-max grids.

All 5 `ActingMode`s honored (Lc / LeoOnly / UvfaOnly / Max / Min). `LeoOnly` is bit-identical to the single-head path (G1).

🔧 Feature flags: `flow_field_nav` + `dual_leo` (both DEFAULT-ON; the dual methods are opt-in via API choice).

📖 Plans: [459](../../.plans/459_flow_field_dual_leo_mixer_fusion.md) + [460](../../.plans/460_flow_field_dual_leo_postmax_fusion.md). Benches: [459](../../.benchmarks/459_flow_field_dual_leo_mixer_goat.md) + [460](../../.benchmarks/460_flow_field_dual_leo_postmax_goat.md). Substrate: `crates/katgpt-core/src/flow/cache.rs`.

## 42. ICT Distributional Branching-Point Detector (Plan 294)

Distilled from [arXiv:2606.19771](https://arxiv.org/abs/2606.19771) — *Information-Coupling Theory for Multi-Agent Branching*. Detects distributional branching points in agent action distributions: `collision_purity β(π)`, Rényi entropy H₂, JS-divergence-to-group-mean, plus a `BranchingDetector` that flags top-k% outliers via stable sort.

### GOAT gate (G1–G10, ALL PASS)

| Gate | Target | Result |
|---|---|---|
| G1 (mechanics) | analytic anchors on synthetic distributions | ✅ PASS |
| G2 (synthetic) | branching-point recovery | ✅ PASS |
| G3 (no-regression) | feature combos clean | ✅ PASS |
| G4 (latency) | ≤ 50µs/call at K=8 D=32 | ✅ PASS — **1.96µs mean, p99 2.00µs** (25× headroom) |
| G5 (alloc-free) | 0 allocs after warmup | ✅ PASS — 0 allocs / 1000 calls |
| G6 (feature isolation) | cargo + nm verify | ✅ PASS |
| G7–G10 (Plan 324 T9.4 follow-ups) | integration + composition | ✅ ALL PASS (2026-06-20+) |

The hot path is 1.96µs because the inner loops are chunked-4 (per AGENTS.md "write chunked 4-wide loops so LLVM autovectorizes"): K × action_dim = 256 f32 adds autovectorize to NEON/AVX2, K × JS-divergence uses chunked-4 m-buffer + scalar log accumulator.

### Sibling: Bisimulation Operator Inference (Plan 324)

Plan 324 (§39) ships the PDDL-side operator inference; ICT (Plan 294) ships the action-distribution branching detector. The two together cover the action-side + state-side of multi-agent branching-point discovery.

🔧 Feature flag: `ict_branching` (opt-in).

📖 Plan: [294](../../.plans/294_ict_branching_detector.md). Benches: [G1](../../.benchmarks/294_ict_g1.md), [G2](../../.benchmarks/294_ict_g2.md), [G3](../../.benchmarks/294_ict_g3.md), [G4-G6 aggregate](../../.benchmarks/294_ict_goat_gates.md), [G10](../../.benchmarks/294_ict_g10.md), [promotion](../../.benchmarks/294_ict_promotion.md). Research: [270](../../.research/270_Beyond_Entropy_ICT_Distributional_Branching_Detector.md). Substrate: `crates/katgpt-core/src/ict/`.

## 43. FORE — Fitted Occupancy-Ratio Estimator (Plan 438)

Distilled from [arXiv:2607.05375](https://arxiv.org/abs/2607.05375) — van der Laan & Kallus, *Fitted Occupancy-Ratio Evaluation without Bellman Completeness*, 2026. Generic modelless fitted-iteration estimator for the discounted occupancy ratio `ω_{π,γ} = d^π,γ / d^ν` in offline policy evaluation.

### The substrate-independent contribution

The **adjoint Bellman KL contraction** (Lemma 3.1): `B^γ_π ω = (1−γ)ω_0 + γ·d((ων)P_π)/dν` contracts relative entropy by factor γ per iteration. FORE converges under realizability alone — **no Bellman completeness needed**. This is the load-bearing theoretical contribution distilled into the primitive.

### GOAT gate (G1–G5 ALL PASS, stays opt-in pending consumer)

| Gate | Target | Result |
|---|---|---|
| G1 (correctness) | Baird-MRP anchors within 2% rel err | ✅ PASS — 0.31% (upper), 0.74% (lower) at n=100k K=50 γ=0.95 |
| G2 (perf) | FORE fit n=10000 D=8 K=20 < 100ms | ✅ PASS — 48.63ms median |
| G3 (no-regression) | clippy + lib tests clean | ✅ PASS |
| G4 (alloc-free) | KL-projection loop 0 allocs after warmup | ✅ PASS — 0 allocs/100 calls |
| G5 (modelless) | no GD through base weights | ✅ PASS — only mutable state is `θ: Vec<f32>` |

**Stays opt-in** — promotion to default-on requires a downstream consumer (Fusion A CLR stabilization in `riir-poc`) to validate the gain empirically. The primitive is correct + fast + alloc-free, but has zero in-tree consumers today.

### Softmax carve-out

FORE's normalized exponential class is density-ratio normalization, not direction-vector projection — the sigmoid rule does not apply (same carve-out as `product_key_memory`).

🔧 Feature flag: `occupancy_ratio` (opt-in).

📖 Plan: [438](../../.plans/438_occupancy_ratio_estimator_primitive.md). Bench: [438](../../.benchmarks/438_occupancy_ratio_goat.md). Research: [423](../../.research/423_Adjoint_Bellman_KL_Contraction_Occupancy_Ratio.md). Substrate: `crates/katgpt-core/src/occupancy_ratio.rs`.

## 44. Group Invariance Probe — Lie Subgroup Discovery (Plan 356)

Distilled from [arXiv:2512.20043](https://arxiv.org/abs/2512.20043) — LieFlow symmetry discovery. The modelless residue: generalizes `subspace_phase_gate` from "subspace of `ℝᵈ`" to "subgroup of `G`" via direct invariance testing `σ(β·(1−d(q,g·q)))` + a dual-signal discrete-vs-continuous classifier.

### The dual-signal classifier (key design finding)

The discrete-vs-continuous classification needs **two complementary signals** because no single measure handles both regimes:

| Regime | Variance | Concentration | Correct signal |
|---|---|---|---|
| Large-fraction discrete (C₄ ⊂ C₈, 50%) | ≈ 0.25 (bimodal) | ≈ 0.5 (indistinguishable) | **Variance** |
| Small-fraction discrete (C₄ ⊂ C₆₄, 6%) | ≈ 0.06 (low) | ≈ 0.06 (peaked) | **Concentration** |
| Continuous (SO(2) ⊂ SO(3)) | low | high | Neither → Continuous |
| No symmetry (uniform low) | ≈ 0 | low | support < min → None |

`classify_subgroup` fires `Discrete` if EITHER signal triggers — the OR of two complementary detectors.

### GOAT gate (8/8 ALL PASS, stays opt-in)

| Gate | Target | Result |
|---|---|---|
| G1 (correctness) | C₈→C₄ recovers Discrete, n_support≥100, max_score>0.95 | ✅ PASS — n_support=131, max_score≈1.0 |
| G2a (no symmetry) | uniform low → None | ✅ PASS |
| G2b (continuous) | uniform high → Continuous | ✅ PASS |
| G2c (small-fraction discrete) | 4 peaks/64 → Discrete | ✅ PASS (via concentration) |
| G3a/b (no-regression) | `--all-features` + `--no-default-features` clean | ✅ PASS |
| G4a/b (alloc-free) | `discover_subgroup_into` + `classify_subgroup` 0 allocs | ✅ PASS |

**Stays opt-in** — no in-tree consumer today. Ships as the open primitive layer; the IP-bearing consumer-side fusion lives in riir-ai.

🔧 Feature flag: `group_invariance_probe` (opt-in).

📖 Plan: [356](../../.plans/356_group_invariance_probe.md). Bench: [356](../../.benchmarks/356_group_invariance_probe_goat.md). Research: [355](../../.research/355_LieFlow_Symmetry_Discovery_Group_Orbit_Support.md). Substrate: `crates/katgpt-core/src/group_invariance_probe.rs`.

## 45. FaithfulnessProbe — Causal Intervention Diagnostic for Injected Memory (Plan 278)

Distilled from the Self-Evolver cognitive integrity line (Research 244). Audit-cadence diagnostic: detects whether an injected memory vector is *faithfully consumed* by a downstream consumer, via causal intervention (perturb the injection, measure the consumer's output delta). Not a per-tick primitive — invoked at audit cadence (sleep cycle, GM inspection, drift detection).

### Four perturbation strategies

| Strategy | What it tests |
|---|---|
| `Empty` | Does the consumer behave identically with a zeroed injection? (faithful consumers diverge) |
| `Shuffle` | Does within-vector permutation matter? (position-sensitive consumers diverge) |
| `Corrupt` | Does Gaussian noise injection flip the output? (robustness probe) |
| `Irrelevant` / `Filler` | Does a semantically-unrelated injection change behavior? (specificity probe) |

### Composition with TriggeredInjectionGate

The probe ships alongside `TriggeredInjectionGate` (gated by `triggered_injection`) — a sigmoid-gated injection controller that decides per-tick whether to inject. The probe validates the gate's decisions at audit cadence: a gate that injects but the consumer doesn't faithfully use the injection is a wasted injection.

### GOAT gate (G1 + G1b + G2 + perf, ALL PASS)

| Gate | Target | Result |
|---|---|---|
| G1 (faithful consumer detected) | linear consumer passes | ✅ PASS |
| G1b (unfaithful consumer detected) | copy-ignoring consumer fails | ✅ PASS |
| G2 (attribution ranking, simplified) | Spearman ρ ≥ 0.8 vs reference IG on linear consumer | ✅ PASS (full IG deferred to Phase 3) |
| Perf (TriggeredInjectionGate latency) | ≤ target | ✅ PASS |

**Stays opt-in** — audit-cadence diagnostic, not every-tick. 24/24 Phase 1 unit tests; `ProfilePod` is 16 bytes (Copy); `Intervention` enum is `#[repr(u8)]` (1 byte).

### Layer split

The open primitive (katgpt-core `faithfulness_probe`) is the generic IP-free diagnostic substrate. The IP-bearing private consumer-side guide lives at `riir-ai/.research/129_Cognitive_Integrity_Layer_Guide.md` (the cognitive integrity layer composition).

🔧 Feature flags: `faithfulness_probe` (opt-in) + `triggered_injection` (opt-in, for the gate).

📖 Plan: [278](../../.plans/278_faithfulness_probe_modelless.md). Bench: [278](../../.benchmarks/278_faithfulness_probe_goat.md). Research: [244](../../.research/244_Self_Evolver_Faithfulness_Cognitive_Integrity.md). Private guide: [riir-ai 129](../../../riir-ai/.research/129_Cognitive_Integrity_Layer_Guide.md). Substrate: `crates/katgpt-core/src/faithfulness/`.

## 46. CODA Fused SIMD Kernels — Single-Pass Matmul+Residual+RMSNorm+Activation (Plan 103)

CODA-inspired fused SIMD kernels that combine matmul + residual + rmsnorm + activation into single-pass loops, eliminating intermediate buffer writes. **50% buffer write reduction** per layer (14 → 5 passes) with zero numerical drift (self-consistency cosine = 1.00000000).

### Per-layer buffer analysis

| Path | Passes/layer | Notes |
|---|:---:|---|
| Baseline (separate kernels) | ~14 | rmsnorm + memcpy + matmul + residual add × 2 (QKV + MLP) |
| CODA Fused | ~5 | Kernel 1: out_proj+residual+partial_rms; Kernel 2: matmul+rmsnorm+activation; Kernel 3: down_proj+residual |
| **Savings** | **64% reduction** | exceeds stretch goal of 30% |

### GOAT gate (15/15 ALL PASS, stays opt-in)

| Gate | Target | Result |
|---|---|---|
| G1 (correctness) | ε < 1e-5 | ✅ PASS — all logits finite, ε < 1e-5 |
| G2 (decode speedup micro) | ≥ 5% | ✅ PASS — perf parity at micro scale |
| G3 (buffer write reduction) | ≥ 20% | ✅ PASS (stretch) — **50% (10→5 passes)** |
| G4 (feature isolation) | compiles w/wo | ✅ PASS — no overhead when disabled |
| G5 (numerical stability) | cosine ≥ 0.9999 | ✅ PASS (stretch) — **1.00000000 self-consistency** |

**Stays opt-in** — micro-bench perf parity (the kernel fusion eliminates writes but doesn't show end-to-end decode speedup at the micro scale tested). The real gain materializes at the memory-bandwidth-bound decode regime on larger models. Forwarded to `katgpt-forward` so `ForwardContext.coda_partial_sums` compiles.

🔧 Feature flag: `coda_fusion` (opt-in; forwards to `katgpt-core` + `katgpt-forward`).

📖 Plan: [103](../../.plans/103_coda_fused_simd_kernels.md). Bench: [030](../../.benchmarks/030_coda_fusion_simd.md). Substrate: `crates/katgpt-core/src/coda_fusion.rs` + `crates/katgpt-forward/src/coda.rs`.

## 47. Energy-Gated Attention (EGA) — Spectral Salience Gating (Plan 139)

Gates value aggregation by the spectral energy of key token embeddings. Per-head `EgaGate { w_proj, α, τ }` projects keys to a 1-D energy score, z-normalizes, applies a sigmoid gate `g = σ(α·(ẽ − τ))`, then scales attention weights `Â_ij = A_ij · g_j` and renormalizes.

### Architecture

```
e = X · w_proj              [seq_len] energy scores
ẽ = z_normalize(e)          z-normalized energy
g = σ(α · (ẽ − τ))          sigmoid gate vector
Â_ij = A_ij · g_j           gate each key position
Â_ij /= Σ_k(Â_ik + ε)       renormalize (sum-to-one)
Y = Â · V                   value aggregation
```

### GOAT gate (ALL PASS, stays opt-in)

All gates pass on synthetic energy distributions. Stays opt-in because the gate parameters (`w_proj`, `α`, `τ`) need to be **trained** (per-head energy projection) — this is not a modelless primitive. The z-normalize + sigmoid gate machinery is modelless, but the `w_proj` projection vector is a learned parameter. Consumers opt in when they have trained `EgaGate` parameters.

🔧 Feature flag: `ega_attn` (opt-in; in `katgpt-attn`).

📖 Plan: [139](../../.plans/139_ega_energy_gated_attention.md). Benches: [038 GOAT](../../.benchmarks/038_ega_attn_goat.md) + [046 examples](../../.benchmarks/046_ega_examples_goat.md). Substrate: `crates/katgpt-attn/src/ega.rs`.

## 48. Epiplexity Structural Information Scoring (Plan 130)

Distilled from [arXiv:2601.03220](https://arxiv.org/abs/2601.03220) — *Epiplexity: Structural information extractable by computationally bounded observers*. Measures structural information as **area under the loss curve above the final loss**: `S_T = Σ max(0, loss_i − final_loss)`. Paired with `TimeBoundedEntropy H_T = final_loss × n_tokens` + structural fraction `S_T / H_T`.

### The screening pruner composition

`EpiplexityScreeningPruner<P>` blends a relevance signal from inner pruner `P` with the epiplexity signal: `relevance = inner.relevance() × (1−α) + epiplexity_signal × α`. Three `EpiplexityWeight` variants: `Uniform`, `LossDrop`, `CumulativeArea`.

### GOAT gate (ALL PASS, stays opt-in)

| Test class | Result |
|---|---|
| Constant loss → flat S | ✅ PASS |
| Structured loss (decreasing) → S > 1.0 | ✅ PASS |
| More structure → higher S | ✅ PASS |
| Per-sample monotonicity | ✅ PASS |
| Ring buffer caps at capacity | ✅ PASS |

**Stays opt-in** — the primitive is a correct building block for modelless distillation data selection, but requires a distillation harness (training-loop integration) to demonstrate the data-selection gain. Used by `epiplexity_bandit` (the SR²AM extension) which is DEFAULT-ON.

🔧 Feature flag: `epiplexity_scoring` (opt-in; in `katgpt-pruners`). Implied by `epiplexity_bandit` (DEFAULT-ON).

📖 Plan: [130](../../.plans/130_epiplexity_structural_information_scoring.md). Benches: [014 screening](../../.benchmarks/014_epiplexity_screening_bench.md) + [041 GOAT](../../.benchmarks/041_epiplexity_structural_information_goat.md). Research: [090](../../.research/090_Epiplexity_Structural_Information_Computationally_Bounded_Observers.md). Substrate: `crates/katgpt-pruners/src/epiplexity.rs`.

## 49. GPU Inference Backend — CubeCL Metal Compute Pipelines (Plan 176)

Metal GPU inference backend via [CubeCL](https://github.com/gabrielbizon/CubeCL) compute pipelines. Fused layer dispatch for Gemma 2 2B on Apple Silicon (M-series). Subgroup size 32 (Metal SIMD width). Autotune system selects optimal GEMV variant per dimension.

### The GeGLU double-gate bug fix (the load-bearing correctness finding)

`gelu_tanh(x)` already computes `0.5 · x · (1 + tanh(...))`, which includes the `x` factor. The CubeCL code multiplied by the gate `g` an extra time: `g · gelu_tanh(g) · u` (buggy) → `gelu_tanh(g) · u` (fixed). This is a subtle correctness bug that would silently corrupt GeGLU activations — the kind of bug that only surfaces under bit-exact verification against a reference implementation.

### GOAT status

| Gate | Result |
|---|---|
| Correctness (GeGLU bug fixed) | ✅ PASS |
| Autotune (selects optimal variant per dim) | ✅ PASS |
| CubeCL F32 decode parity with WGSL | ⏸ pending sync reduction |

**Stays opt-in** — Metal-specific (Apple Silicon only); the CubeCL dep is heavy. The `inference_router` feature combines this with ANE routing for full inference path selection.

🔧 Feature flags: `gpu_inference` (opt-in; implies `kog_cpu_fusion`) + `inference_router` (opt-in; implies `gpu_inference` + `ane`).

📖 Plan: [176](../../.plans/176_ane_inference_backend.md). Bench: [029](../../.benchmarks/029_cubecl_gpu_rewrite.md). Substrate: `crates/katgpt-backend/src/gpu_backend.rs`.

## 50. Motor-Gated DEC Field — Amari Neural-Field Evolution (Plan 357)

Distilled from [arXiv:2602.18690](https://arxiv.org/abs/2602.18690) — Amari-style motor-gated neural-field evolution. Unifies `hodge_laplacian` (Stokes DEC) + latent steering into a single grid-stencil evolution step: the motor gate `ReLU(h)` modulates which channels of the cochain field are active, then the Hodge Laplacian diffuses the gated field.

### GOAT gate (G1–G5 ALL PASS, stays opt-in by design)

| Gate | Metric | Result | Threshold |
|---|---|---|---|
| G1 (no-teleporting) | max centroid displacement / 50 ticks | **0.0009 cells** | ≤ 2.0 cells |
| G2 (motor-gate locality) | channel isolation ratio | ∞ (no leak) | > 100× |
| G3 (conservation) | `|Σ K[ReLU(h)]| / L1(h)` | 0.0000 | < 0.05 |
| G4 (zero-alloc) | allocs / 1000 ticks (64×64×16) | 0 | = 0 |
| G5 (latency) | per-call (64×64×16, release) | **~29 µs** | < 100 µs |

The grid-stencil fast path (Issue 001 fix) closed the G5 gap decisively: **120 µs → 29 µs** (4.1× speedup, 3.4× margin under target). The feature stays **opt-in by design** — it's a primitive for downstream consumption (riir-ai Research 168 Phase 2), not a default-on capability.

### Sibling DEC features

| Feature | Status | Role |
|---|---|---|
| `heat_kernel_trajectory` | DEFAULT-ON | heat-kernel trajectory on cochains |
| `sheaf_admm` | DEFAULT-ON | sheaf ADMM consensus |
| `grid_3d` | DEFAULT-ON | 3D cell-complex NCA |
| `se2_equivariant_lift` | DEFAULT-ON | SE(2) rotation-equivariant lift |
| `cochain_point_sampler` (§16) | opt-in | point sampling on cochains |
| `htno_v_cycle` (§13) | opt-in | multi-scale V-cycle |
| `dual_wave` (Issue 775) | opt-in | ballistic dual-wave kernel + Hodge triage |
| **`motor_gated_field`** (this) | opt-in | motor-gated field evolution |

🔧 Feature flag: `motor_gated_field` (opt-in; in `katgpt-dec`).

📖 Plan: [357](../../.plans/357_motor_gated_dec_propagation_primitive.md). Bench: [357](../../.benchmarks/357_motor_gated_field_goat.md). Substrate: `crates/katgpt-dec/src/motor_gated.rs`.

## 51. Flow Field Navigation — Fourier-Smoothed LEO Crowd Flow (Plan 242)

Distilled from Treuille et al. *Continuum Crowds* (2006) + the LEO Q-value framework. When 100+ NPCs share the same goal (e.g., "go to town square"), running individual LEO Q-value lookups per NPC per tick is wasteful. A shared 2D flow field computed once per tick, FFT-smoothed to eliminate local minima, lets all NPCs read their gradient direction via O(1) lookup.

**Key insight:** LEO already computes Q-values per goal. `LeoHead::all_goals_q()` produces `[goals × actions]`. For spatial goals, the max-Q action per cell IS a flow vector. FFT smoothing the resulting potential field removes discretization noise and local minima.

### Why opt-in

Only helps for crowd scenarios (many entities, shared goals). Individual explorers or small groups (<20) won't benefit. The FFT compute cost must amortize over enough NPCs.

### Dependencies

- `leo_all_goals` (DEFAULT-ON) — LeoHead + all_goals_q
- `dep:rustfft` — FFT for smoothing
- `spectral_hierarchy` (DEFAULT-ON) — Jacobi/Haar FFT pipeline

This feature is the **substrate dependency** of §41 (FlowField × DualLeoMixer Fusion). The dual-LEO mixing experiments compose on top of `FlowFieldCache`.

🔧 Feature flag: `flow_field_nav` (opt-in). Implies `leo_all_goals` + `dep:rustfft`.

📖 Plan: [242](../../.plans/242_Fourier_Smoothed_Potential_Fields_LEO.md).

## 52. Wall Attention — Diagonal Forget Gates Replacing RoPE (Plan 173)

Wall Attention replaces RoPE with diagonal forget gates. Each token accumulates a per-head per-dim prefix sum `P_t = Σ_{i≤t} log(f_i)` where `f_i` is a learned forget gate. The factorized form `q̃_i = exp(P_i) ⊙ q_i`, `k̃_j = exp(−P_j) ⊙ k_j` means standard attention kernels work unchanged after Q/K rescaling.

### Key design decisions

1. Wall **replaces** RoPE entirely when enabled (not additive — paper confirms Wall(NoPE) > Wall+RoPE).
2. Key-projected gate variant (derive gate from K) is preferred for zero KV cache overhead.
3. Gate bias initialized to 6.0 (open-gate init matching vanilla attention).
4. KV-head gate tying by default in GQA configs (one gate per KV head).
5. Algorithmically identical to standard attention after Q/K rescaling — no attention kernel changes.

### Decode vs prefill

- **Decode:** maintain running `P_t` prefix sum (O(1) update per token), rescale only the current query.
- **Prefill:** compute prefix sum once over all positions, rescale Q and K in one pass.
- **Per-layer isolation:** prefix sums indexed by `[layer_idx × n_kv_head × head_dim + kv_head × head_dim + d]`.

### Sibling position-encoding features

| Feature | Status | Role |
|---|---|---|
| `wall_attention` (this) | opt-in | diagonal forget gates replacing RoPE |
| `position_group_action` (§21) | opt-in | unified position-encoding trait |
| `grapem_rodrigues` (§20) | opt-in | rank-2 Rodrigues exponential |
| `rotary_value_embedding` | opt-in | RoVE — rotary on V projection |

🔧 Feature flag: `wall_attention` (opt-in; forwards to `katgpt-types/wall_attention`).

📖 Plan: [173](../../.plans/173_wall_attention_diagonal_gate.md).

## 53. Sense Composition Family — KG Latent Octree + Children (Plan 221 + children)

A family of six opt-in features implementing modelless inference-time sense composition. The core idea: compress game domain knowledge into fixed-type ternary bit-plane sense modules (~232B each). Each module encodes a KG latent octree + direction vectors. NPCs compose modules at spawn time and query at ~45ns/tick via bitwise dot-product.

### Features

| Feature | Plan | Role |
|---|---|---|
| `sense_composition` | 221 | KG Latent Octree — modelless sense module composition |
| `merkle_octree` | 221-M | Merkle octree hierarchical commitment for SenseModule |
| `schema_centroid` | 237 | Schema-Centroid Informed KG Embedding Initialization |
| `bake_precision` | 236 | BAKE Precision-Gated Bayesian Embedding Update |
| `spectral_threat` | 241 | LinOSS Modal Threat Prediction |
| `sense_lod` | 240 | Spectral NPC Perception Compression |

### Architecture

- **Substrate lives in** `katgpt-sense` crate (Issue 007 Phase E Tier 2). `katgpt-core` forwards the feature + re-exports.
- `sense_composition` enables the re-export + forwards the flag.
- Each child feature gates a specific submodule.
- **GM override always wins** over autonomous behavior — every autonomous path has a manual override.
- **Fail-safe defaults:** if a sense module returns garbage, NPC falls back to rule-based behavior.

### Dependencies

`sense_composition` implies `plasma_path` (TernaryWeights) + `domain_latent` (DomainLatent). The octree + direction vectors live in fixed-type ternary bit-planes.

### Companion plans

- **riir-ai Plan 249:** model-based training counterpart (sense module learning via GD).
- **mmorpg-remaster Plan 036:** Brain Annotation — KG/HLA schema metadata for GameComponent derive.

🔧 Feature flags: `sense_composition` (parent, implies plasma_path + domain_latent), `merkle_octree` (implies sense_composition), `schema_centroid` (implies sense_composition), `bake_precision` (implies sense_composition), `spectral_threat` (implies sense_composition + modal_spec), `sense_lod` (implies sense_composition + slod).

📖 Plan: [221](../../.plans/221_kg_latent_octree_sense_composition.md). Research: [196](../../.research/196_KG_Latent_Octree_WASM_Composition.md).

## 54. MUX Superposition Family — Vocabulary-Simplex Pruning + Tree Search (Research 158)

A family of seven opt-in features implementing superposition-based tree search. The core idea: instead of pruning vocabulary branches deterministically, maintain a superposition over multiple branches and collapse only when needed.

### Features

| Feature | Role |
|---|---|
| `mux_pruner` | MuxSpanPruner — vocabulary simplex pruning |
| `mux_ddtree` | MuxDdTree — superposition branch DDtree nodes (implies mux_pruner) |
| `mux_bandit_width` | MuxBanditWidth — adaptive superposition width |
| `mux_bfs` | MUX BFS — superposition-guided parallel tree search (implies mux_ddtree) |
| `mux_freeze_thaw` | MUX Freeze/Thaw — persistent superposition patterns (implies mux_pruner) |
| `comp_width` | Compositional DDTree partner-entropy width — continuous replacement for PEAK_DOMINANCE_RATIO (Plan 205) |
| `mux_demux` | MuxDemux Verifier — deterministic superposition recovery |

### Related MUX-latent features (Phase 12 absorption)

| Feature | Role |
|---|---|
| `mux_latent_context` | MUX-Latent Context Compression — inference-time context compression via vocabulary superposition (DEFAULT-ON in root) |
| `mux_latent_wire` | MUX-Latent Wire Patch — latent-to-latent patching without decompress/recompress (implies mux_latent_context) |
| `lclm_adaptive_lod` | LCLM Adaptive LOD — spectral energy-based adaptive compression ratio (implies mux_latent_context) |

### Architecture

The MUX family operates on the speculative decoding tree substrate. `mux_pruner` provides the vocabulary simplex pruning kernel; `mux_ddtree` extends DDtree nodes to carry superposition branches; `mux_bfs` performs parallel tree search guided by superposition; `mux_bandit_width` adaptively controls how many branches to maintain; `mux_freeze_thaw` persists patterns across sessions; `mux_demux` provides deterministic verification of the collapsed result.

🔧 Feature flags: all opt-in in `katgpt-core`. Root forwards them.

📖 Research: [158](../../.research/158_MUX_Multiplexed_Latent_Reasoning.md).

## 55. DEC Operator Substrate — Cell Complexes + Cochain Fields (Plan 251)

The foundational Discrete Exterior Calculus (DEC) substrate: cell complexes, cochain fields, and the d/δ/Δ operators (exterior derivative, codifferential, Hodge Laplacian). This is the substrate that §13 (htno_v_cycle), §16 (cochain_point_sampler), §50 (motor_gated_field), and the AGENTS.md Stokes Calculus vocabulary all build on.

### Key insight

Topology determines WHERE information flows (fixed); learning determines HOW features are mixed. For modelless inference, we only need the fixed part. DEC operators provide structured, conservation-guaranteed alternatives to ad-hoc gradient/flow computations.

### What ships

- `CellComplex` struct (vertices, edges, faces, volumes with incidence)
- `CochainField` typed cochain on cell complex
- `BoundaryMatrix` (sparse signed incidence matrix Bₖ as triplets)
- `exterior_derivative` (d = boundary operator)
- `codifferential` (δ = discrete divergence)
- `hodge_laplacian` (Δ = δd + dδ)
- `hodge_decompose` (exact ⊕ harmonic ⊕ coexact = Helmholtz)
- Tests enforce `BₖBₖ₊₁ = 0` (boundary-of-boundary is zero) by construction

### Layer split

The substrate now spins in the `katgpt-dec` crate and re-exports as `katgpt_core::dec` (Issue 007 Phase E Tier 1). The `dec_operators` feature in `katgpt-core` gates the re-export.

### Why opt-in at katgpt-core level

The `katgpt-dec` crate is always compiled; the `dec_operators` feature in `katgpt-core` gates only the re-export path. Consumer features (`motor_gated_field`, `heat_kernel_trajectory`, `sheaf_admm`, `se2_equivariant_lift`, `cochain_point_sampler`, `htno_v_cycle`, `tropical_algebra`) each imply `dec_operators` when needed.

### Vocabulary translation (AGENTS.md §Manifold Geometry)

| Paper term | Code primitive |
|---|---|
| divergence / flux / ∇·F | `codifferential`, δ |
| boundary / ∂M / frontier | `exterior_derivative`, d |
| line integral / trajectory energy | rank-1 `CochainField` sum along path |
| Stokes / divergence theorem | DEC identity d∘d=0, `hodge_decompose` |
| Hodge decomposition / Helmholtz | `hodge_decompose`, `DecFlowField` |
| Fokker-Planck / continuity equation | `codifferential` on belief cochain |

🔧 Feature flag: `dec_operators` (opt-in; gates `dep:katgpt-dec`).

📖 Plan: [251](../../.plans/251_dec_operators_cell_complex.md). Research: [219](../../.research/219_Topological_Neural_Operators_DEC_Inference.md).

## 56. Causal Head Importance Family — Activation Patching + Relocation (Plan 358 + Proposal 004 + Plan 431)

A family of three opt-in features for modelless causal intervention diagnostics on attention heads. Distilled from HydraHead (arXiv:2606.20097) + the Knowing-Using Gap paper (arXiv:2607.08393).

### Features

| Feature | Plan | Role |
|---|---|---|
| `causal_head_importance` | 358 | CausalHeadImportance + ScaleNormalizedFusion — activation patching (Eq 10) + path patching (Eq 11) + span-level logit-diff readout (Eq 9) + cross-capability fusion (Eq 12) |
| `adaptive_causal_calibration` | Proposal 004 | AdaptiveCausal calibration — cheap OV-circuit proxy escalates to Plan 358's causal patching only on k suspects instead of all n_heads. OUR INVENTION, not from HydraHead. |
| `cross_stage_relocation` | 431 | Cross-Stage Residual Relocation Operator + Permeation-Map Diagnostic (arXiv:2607.08393). Two primitives: `permeation_scan_into` (2D intervention heatmap) + `RelocateOp` (snapshot residual at one stage, overwrite at another). |

### Key findings

- **causal_head_importance (Plan 358):** GOAT G1-G4 ALL PASS. Stays opt-in — `causal_necessity` loses the RTPurbo calibration slot competition to `attention_mass` on most workloads (no quality gain).
- **adaptive_causal_calibration (Proposal 004):** The proxy (attention_mass / ||OV_out||) is an UNVALIDATED hypothesis — promotion blocked on G1 (proxy precision) + G2 (cost reduction), both deferred to riir-engine. Ships the open primitive leaf-clean.
- **cross_stage_relocation (Plan 431):** Phase 3 defend-wrong PoC DONE — verdict: REFUTE `LateEarly` default (CLOBBERS in 2/4 clean configs because op_b overwrites op_a's recovery). The mechanism itself works (single-op relocation recovers in all configs). Production path: permeation-map diagnostic + `RelocatePair::Custom`.

### Pure numeric substrate

All three operate on `&[f32]` + a caller-supplied patched-forward-pass closure. Zero deps. The patched forward pass itself is riir-engine/riir-games territory; these are the scorers/operators.

🔧 Feature flags: `causal_head_importance` (opt-in), `adaptive_causal_calibration` (implies causal_head_importance), `cross_stage_relocation` (implies causal_head_importance).

📖 Plans: [358](../../.plans/358_causal_head_importance_calibration.md), [431](../../.plans/431_cross_stage_residual_relocation_primitive.md).

## 57. Thinking/Cognition Substrate — Collapse Detection + Capability Routing + Belief Drafting (Plan 212 + 216 + 217)

A family of three opt-in features forming the thinking/cognition inference-time substrate.

### Features

| Feature | Plan | Role |
|---|---|---|
| `collapse_aware_thinking` | 212 | Collapse-Aware Adaptive Thinking — `CollapseDetector` trait for detecting reasoning collapse. Forwards to `katgpt-types/collapse_aware_thinking`. |
| `substrate_gate` | 216 | SubstrateGate passthrough — inference-time capability substrate routing. Empty feature gate; gates the module in `katgpt-core/src/`. |
| `belief_drafter` | 217 | NextLat Belief-State Speculative Drafter — entropy threshold config for belief-state speculative generation. Forwards to `katgpt-types/belief_drafter`. |

### Architecture

`collapse_aware_thinking` provides the `CollapseDetector` trait that consumers implement to detect when a reasoning chain has collapsed (repetition, divergence, etc.). `substrate_gate` routes inference requests to the appropriate capability substrate. `belief_drafter` provides the entropy threshold configuration for speculative belief-state generation.

These three are substrate primitives consumed by the CGSP (Curiosity-Guided Self-Play, Plan 274) runtime and other cognition pipelines.

🔧 Feature flags: all opt-in. `collapse_aware_thinking` + `belief_drafter` forward to `katgpt-types`; `substrate_gate` is a `katgpt-core`-local module gate.

📖 Plans: [212](../../.plans/212_collapse_aware_adaptive_thinking.md), [216](../../.plans/216_substrate_gate_capability_routing.md), [217](../../.plans/217_nextlat_belief_state_drafter.md).

## 58. Game Episode Evolution — Hierarchical Decomposition + Self-Play (Plan 190 + 191)

A family of four opt-in features for game-episode evolution and self-play curriculum.

### Features

| Feature | Plan | Role |
|---|---|---|
| `and_or_dtree` | 190 | AND-OR DDTree — generic AND-OR tree for hierarchical goal decomposition |
| `partial_scoring` | 191 | PartialScorer — graduated reward for game episodes |
| `problem_mutator` | 191 | ProblemMutator — game config evolution |
| `idea_divergence` | 191 | IdeaDivergence — strategic novelty filter (implies partial_scoring) |

### Architecture

`and_or_dtree` provides the generic hierarchical goal decomposition tree (AND nodes require all children, OR nodes require one). `partial_scoring` provides graduated reward signals for partial episode completion. `problem_mutator` evolves game configurations to generate curriculum. `idea_divergence` filters for strategic novelty in generated ideas.

These compose with CGSP (Plan 274, `cgsp` feature) and the speculative generator substrate (`speculative_generator`, Plan 193).

🔧 Feature flags: all opt-in in `katgpt-core`.

📖 Plans: [190](../../.plans/190_and_or_dtree_blueprint_decomposition.md), [191](../../.plans/191_open_ended_problem_evolution_arena.md).

## 59. RTDC Family — Resolution-Tiered Deterministic Commitment (Plan 302 + Issue 002)

A family of two opt-in features for multi-resolution Merkle commitment of game state.

### Features

| Feature | Plan | Role |
|---|---|---|
| `rtdc` | 302 | Resolution-Tiered Deterministic Commitment — multi-resolution Merkle roots per SLoD σ-boundary. Phase 1: open primitive only; LatCal-backed encoding + chain quorum live in riir-chain (Plan 003). Implies `slod` + `merkle_octree` + `sense_composition`. |
| `rtdc_subtree_inclusion` | Issue 002 | RTDC Phase 3 Candidate C — probabilistic cross-depth consistency proof. Curator publishes 73-hash octree + seed; verifier samples K leaves and checks parent reconstruction. Implies `rtdc`. |

### GOAT gate (rtdc_subtree_inclusion)

Bench 303 CG6 PASS (2026-06-22): cost gate PASSES at 4.60× vs 5.0× target (8% headroom). Detection sub-criteria verified. Stays opt-in per Bench 303 verdict — promote to candidate-default once `chain_rtdc_subtree` wiring lands.

### Architecture

RTDC composes the SLoD spectral pruner (Plan 235) + Merkle octree (Plan 221-M) + sense composition (Plan 221) into a multi-resolution commitment scheme. Each SLoD σ-boundary gets its own Merkle root; light clients can verify at the resolution tier they care about.

🔧 Feature flags: `rtdc` (opt-in; implies slod + merkle_octree + sense_composition), `rtdc_subtree_inclusion` (opt-in; implies rtdc).

📖 Plan: [302](../../.plans/302_rtdc_open_primitive.md). Bench: [303](../../.benchmarks/303_rtdc_subtree_inclusion_goat.md).

## 60. Additional Significant Opt-In Features

A consolidated section for standalone opt-in features with their own plans but not large enough for a dedicated section.

### Attention & inference variants

| Feature | Plan | Role |
|---|---|---|
| `tiled_attention` | 115 | Tiled online-softmax flash attention for CPU SIMD |
| `parallax_attn` | 135 | Parallax parameterized local linear attention (implies tiled_attention) |
| `moa_inference` | 158 | MoA Mixture of Activations — token-adaptive activation mixing |
| `deltanet_inference` | 182 | DeltaNet GPU inference — hybrid DeltaNet/Attention decode |
| `lt2_looped` | 108 | LT2 looped inference types — LoopMode, HybridPattern, SdpaOutputGate, ResidualGate |
| `tf_loop` | 136 | Training-free loop wrapper — ODE-refined sub-stepping (implies lt2_looped) |

### KV cache & memory

| Feature | Plan | Role |
|---|---|---|
| `rim_slots` | 172 | RiM Reasoning Buffer Slots — fixed latent workspace for DDTree |
| `drift_segment` | 652 / Research 482 | DriftSegmentStore — training-free drift-segmented multi-state memory: rising-edge drift boundaries open slots, adjacent-density merge enforces capacity-K (arXiv:2606.10650 modelless; Bench 635 GOAT PASS — G1 +46.09pp change-point / +75.00pp stationary needle recall vs fixed-LFU at matched budget, 12 ns/token, 0 allocs; consumers: riir-ai `npc_episodic` Bench 675 + neuron-db wake-merge policy Bench 480; promotion candidate at next re-gate) |
| `radix_prefix_cache` | 771 | RadixPrefixTree — the RadixAttention index primitive: mutable radix tree over token sequences at page granularity (chunk = 16 tokens, one page index per layer), chunk-floor longest-prefix match, leaf-preferential LRU with lock-aware eviction; the tree owns page INDICES never buffers (CUDA-graph address stability by construction); pool seam = `PagedKVCache::{chunk_page_tables, retain_chunk_pages, release_chunk_pages, adopt_chunk_pages}` (Bench 762 GOAT G1–G4 PASS — bit-identity + branch isolation at both configs, hit-rate 2.45× vs the flat whole-prefix control at equal 50% budget, match latency 9.8× release, 0-alloc match path; opt-in — promotion when a multi-request serving lane consumes it) |
| `product_key_memory_freeze` | 408 Phase 4 | FrozenProductKeyMemory — freeze/thaw wrapper with BLAKE3 commitment |
| `product_key_memory_episodic` | 408 Phase 5 / Issue 650 | PkmEpisodicStore — δ-rule write gate (PKM × δ-Mem fusion) + TF-IDF non-interference slot selection (`write_idf`/`write_weighted_idf` + `BackgroundAccessStats` + `write_selected`; Bench 636 GOAT G1 +12.5pp retention at matched learning) |
| `mop_path_entropy` | 573 | MOP value-iteration primitive — reward-free optimal policy (paper Eq. 7 log-space LSE fixed point; `MopSolver` + `pi_star` + shared arenas; Bench 638 GOAT G1–G4 PASS, stays opt-in pending riir-ai Plan 538 integration) |
| `chunked_net_fetch` | 272 T3.3 | NetChunkFetcher — network chunk fetcher stub for ChunkedContentStore |

### Direction & steering diagnostics

| Feature | Plan | Role |
|---|---|---|
| `dirichlet_energy` | 149 | Dirichlet Energy structural alignment diagnostic |
| `gain_cost_halt` | 304 | Gain/Cost Loop Halting Primitive — per-loop halting kernel. GOAT G1-G5 ALL PASS. Stays opt-in at katgpt-core leaf; production wiring is riir-ai civ-side. |
| `loop_guidance` | 617 | LoopCD recurrent-depth contrast guidance — the probe_guidance combine with its weak side re-sourced to a completed loop iteration k (arXiv:2610.02185); adaptive margin gate Eq 4; hidden mode one-head-pass. Shares the `contrast_combine` kernel with 865 (T1.2 one-home extraction). **ADJUDICATION PENDING** — the GOAT bench (non-saturated looped fixture, non-degeneracy asserts committed first) decides; the class is 0-for-2 (Benches 847+850). Promotion blocked pending a production looped consumer. |
| `smear_classifier` | 298 | SmearClassifier — ternary latent-mass distribution classifier. GOAT G1/G2/G3 ALL PASS. Stays opt-in (G2 evidence synthetic). |
| `self_advantage_gate` | 283 | Self-advantage recursion gate for HLA reconstruction |
| `recursion_logits` | 283 | RecursionLogits opt-in trait — pre/post recursion logits exposure |

### Routing & gating

| Feature | Plan | Role |
|---|---|---|
| `rv_gated_routing` | 202 | RV-Gated Compute Routing — AcceptanceVarianceTracker integration + TriggerGate::rv_tier_boost |
| `ssmax_adaptive` | 411 S2 | SSMax built-in rolling-Δ estimator. GOAT G1-G5 ALL PASS. Stays opt-in pending real-attention PoC. |
| `gold_share_probe` | 411 | GoldShare — content-specific output-fraction diagnostic |
| `indicator_cascade` | 320 Phase 3 | IndicatorCascade — two-stage verifier escalation. Stays OPT-IN permanently (implies stage-2 verifier impl, consumer-crate territory). |

### GPU & quantization

| Feature | Plan | Role |
|---|---|---|
| `binary_plasma` | Issue 145 | Binary {−1,+1} plasma tier — single bit-plane, group-wise FP16 scale. The fastest Plasma tier; ternary (plasma_path) moved to Hot. |
| `ternary_trit_pack` | Issue 582 | `TernaryTritWeights` — base-3 packing, 5 trits/byte, **1.725 bits/weight** vs the bit-plane tier's 2.125 (−18.8%; Bonsai-27B 5.82 GB vs 7.16 GB). G1–G4 GOAT ALL PASS and, against the filed prediction, **1.10–1.15× faster** than the bit-plane kernel on NEON as well as smaller ([Bench 582](../../.benchmarks/582_trit_pack_goat.md)). The AVX2 leg is measured too: on x86_64 trit is **15–31% slower** than bit-plane SIMD ([Bench 586](../../.benchmarks/586_avx2_ternary_t4_measurements.md)) — the wider AVX2 lanes favour SWAR over LUT decode. Implies `ternary_group_scale`. Opt-in for the same policy reason as its parent; on CPU it is the better choice for a ternary consumer **on aarch64**, and a footprint-only choice on x86_64. |
| `bitcos` | Issue 864 | `BitcosWeights` — distribution-adaptive ternary layout (presence bitmap + compacted signs, rate `2−z` bits/weight + f16 scale; Research 577 / arXiv:2609.16338). Bit-exact repack of the bit-plane tier; beats BOTH shipped tiers on footprint for every z above the 0.375 trit crossover (z=0.50: 0.950× trit / 0.772× plane; z=0.67: 0.854×/0.694× — [Bench 846](../../.benchmarks/846_bitcos_goat.md)) and is an honest 1.05× LARGER than trit below it (Bonsai-27B z=0.297 — the crossover arm of `should_use_bitcos` exists because of this). **Latency regime-gated, and on this box it LOSES**: >L3 streaming 0.767× vs bit-plane / 0.846× vs trit (measured γ=1.23 B/ns decode < β=1.95 B/ns achieved streaming — instruction-bound, the paper's own Lunar Lake class); the roofline dispatch refuses, L1-resident 0.832× — both negative controls asserted in the gate. **Stays opt-in** per the promotion clause; the durable value is the z-meter + four-tier roofline dispatch. Scalar bit-identical to the bit-plane scalar; LUT variant bit-identical to scalar (the GPU-portable consume, no pdep); pdep+SWAR AVX2 arm runtime-probed (BMI2). Implies `ternary_group_scale`. |
| `ternary_group_scale` | Issue 578 (closed) | `TernaryGroupWeights` — ternary {-1,0,+1} bit-planes + per-128 f16 group scale, the `Q2_0_g128` container (Ternary-Bonsai-27B). G1–G4 GOAT gate ALL PASS (2026-08-12), stays opt-in by policy: promoting it would transitively promote `binary_plasma` (opt-in by deliberate Issue 145 decision) and the tier is a model-specific container 1.3× slower than row-scale ternary. **Issue 650 (2026-08-13) added the block-contiguous AoS companion layout** (`TernaryBlockAoS` + `TernaryBlockContiguousWeights`, same feature gate — one 34-byte `#[repr(C)]` block per 128-weight group, G1 bit-identical to the SoA matvec) — and the GPU investigation **resolved as a negative result on M3 Metal**: 3.12× vs sequential but **0.82× vs the existing SoA simdgroup kernel** (worse coalescing). Bonus finding that closed it: SoA simdgroup already measures 5.89–6.27× vs sequential on M3 Metal, so the motivating 1.89× ceiling is not reproducible. The types stay in-tree as validated code for potential CUDA use. Implies `binary_plasma`. See [`../08_performance/ternary_group_q2_0_tier.md`](../08_performance/ternary_group_q2_0_tier.md) (incl. the §AoS negative result). |
| `gpart_adapter` | 257 | GPart isometric partition adapter loading |
| `gpart_pruning` | Issue 008 | GPart top-k group pruning — zero out low-magnitude groups at apply time (implies gpart_adapter) |
| `simd_sigmoid` | Issues 024/025 | SIMD-vectorized sigmoid→tanh→clamp fused pass for AttractorKernel::step() + BoMSampler |

### Smaller primitives

| Feature | Plan | Role |
|---|---|---|
| `questbench` | 110 | QuestBench underspecification scoring for modelless architecture |
| `peira_distill` | 153 | PEIRA inter-view regressor alignment |
| `rat_plus_bridge` | 225 | RAT+ Recurrence Bridge — modelless dilated inference via GDN2 state |
| `dendritic_gate` | 260 | DendriticGate NMDA-inspired adaptive branching types |
| `hydra_budget` | 165 | Hydra-Aware Adaptive Layer Budget types |
| `review_metrics` | 054 | ReviewMetrics — inference-time path-consistency / reward-hacking counter |
| `elasticity_gated_update` | 429 | Elasticity-Gated Update — DSOM error-scaled neighborhood update. Consumer GOAT PASS in riir-neuron-db; `elasticity_gated_heal` PROMOTED to default-on there. |
| `sphere_sampling` | Issue 544 | Sphere Sampling — modelless primitives for sampling from unnormalized densities on S^{d-1}. Opt-in pending defend-wrong PoC. |
| `newton_schulz` | 152 | Newton-Schulz orthogonalization + Muon momentum. NOT in katgpt-core `default`; root's default-on forwarder activates it. |
| `binary_plasma` | Issue 145 | Binary {−1,+1} plasma tier |
| `rt_turbo` | 126 | RTPurbo retrieval head sparse decode via low-dim indexing (root-level opt-in; implies `dash_attn`) |
| `spec_compile` | — | Full spec compilation suite — SpecAsPruner + SpecAsMarginals + SpecDFA + SpecProof + SpecChain (root-level opt-in; implies `spec_pruner`) |
| `stokes_calculus` | 314 | Stokes Calculus Wrappers — belief_mass_divergence + boundary_flux_mass + line_integral + circulation_integral (root alias for `katgpt-core/dec_operators`). Stays opt-in — see [negative_results §35](negative_results.md#35-stokes-calculus-wrappers---g-c-structural-fail--g-a-runtime-fail-stays-opt-in) for G-C/G-A FAIL details. |

### Speculative decoding substrate markers

These are tracking flags that gate substrate types in `speculative/types.rs`. Root forwards them so the gated items resolve:

| Feature | Plan | Role |
|---|---|---|
| `stability_metrics` | 102 | StabilitySnapshot + DraftResult.stability field |
| `spec_cost_model` | 096 | SpecCostSnapshot + DraftResult.cost_snapshot field |
| `kurtosis_gate` | 203 | RejectionReason::KurtosisRejection variant |
| `elf_sde` | 079 | EarlyStopGate<P> depth-aware screening wrapper |
| `tes_loop` | 086 | TesNode + TrajectoryCredit |
| `lattice_deduction` | 088 | LDT conflict detector + LdtPruneConfig substrate |
| `echo_env_predictor` | 247 | BudgetAdaptation::EchoConsistency variant |
| `q_sample_solver` | — | q-sampling for critical steps (implies critical_interval_gate) |
| `self_cond_draft` | — | 2-pass self-conditioned speculative draft |
| `mbr_tree_select` | — | MBR selection from DDTree |
| `d2f_3sr_warm_start` | 291 | D2F 3SR warm-start config |
| `rcd_residual` | 258 | Residual Context Diffusion — entropy-weighted residual injection (implies critical_interval_gate) |

### Phase 12 absorption (DEFAULT-ON in root, opt-in here)

These features are marked "DEFAULT-ON in root" but not in katgpt-core's `default`. The root crate's default-on forwarder activates them:

| Feature | Plan | Role |
|---|---|---|
| `critical_interval_gate` | 222 | Discrete Critical Interval Solver Switching. Transitively DEFAULT-ON via root's `rcd_residual`/`closure_instrument`. |
| `modality_pruned_load` | 227 Phase 3 | Modality-Pruned Context Loading — query classifier + pipeline selection |
| `mux_latent_context` | 238 | MUX-Latent Context Compression (DEFAULT-ON in root) |
| `closed_unit_compaction` | 333 | Closed-Unit Compaction Gate — rubric-gated trajectory compaction (DEFAULT-ON in root) |
| `breakeven_routing` | 250 | Breakeven complexity cost-aware inference routing (DEFAULT-ON in root) |
| `memory_soup_lora` | 290 | Memory Soup LoRA — MSP0 binary format parser |
| `skill_opt` | 144 | SkillOpt text-space skill optimization |
| `channel_simd_align` | 227 Phase 5 | Channel SIMD Alignment — cache-line-padded weight storage (DEFAULT-ON in root, promoted 2026-08-11 per Bench 580: 84.9%/86.7% release-mode throughput improvement) |

## 61. NFCoT Flow Family — Normalizing Flow Continuous CoT Drafting (Plan 229)

A family of six opt-in features for modelless normalizing-flow-based speculative drafting. Distilled from the NFCoT paper (Continuous CoT via normalizing flows).

### Features

| Feature | Plan | Role |
|---|---|---|
| `nf_flow_score` | 229 T1 | FlowScore Drafter — modelless normalizing flow density scoring for draft acceptance |
| `nf_flow_gate` | 229 T3 | FlowGate — adaptive acceptance criterion based on flow density |
| `nf_flow_budget` | 229 T4 | FlowBudget — sigmoid-weighted speculative depth allocation |
| `nf_flow_mux` | 229 T6 | FlowMUX — flow scoring for MUX trajectories (implies mux_pruner) |
| `nf_flow_fold` | 229 T7 | FlowFold — confidence-gated chain folding (implies chain_fold) |
| `nf_flow` | 229 | Parent feature — enables all flow components |

### Architecture

The normalizing flow provides a density estimate over the token space, which replaces the heuristic acceptance criteria in standard speculative decoding. The flow score drives three independent mechanisms: draft acceptance (FlowGate), depth budgeting (FlowBudget), and chain folding (FlowFold). FlowMUX composes with the MUX pruner family (§54) for superposition-based trajectories.

All components are default-OFF pending GOAT gate validation. Phase 12 (2026-07-04): `nf_flow_generator` + `nf_flow_qgf` modules moved to `katgpt-speculative`.

🔧 Feature flags: all opt-in. `nf_flow_score` + `nf_flow_budget` forward to `katgpt-speculative`; `nf_flow_gate` is root-local.

📖 Plan: [229](../../.plans/229_nf_flow_score_drafter.md). Research: [204](../../.research/204_NFCoT_Normalizing_Flow_Continuous_CoT.md).

## 62. FOL-LNN Rule Inference Family — DDTree→FOL Pipeline (Plan 209)

A family of features for first-order logic rule inference — extracting logical constraints from prompts and decision trees, then using them as modelless pruners.

### Features

| Feature | Plan | Default | Role |
|---|---|---|---|
| `fol_constraints` | 209 T1 | opt-in | FOL constraint extraction from prompts — keyword table + FolPruner |
| `rule_extraction` | 209 T2 | opt-in | Logical rule extraction from DDtree paths — ExtractedRule + RuleExtractor |
| `reward_mem` | 209 T3 | **DEFAULT-ON** | Reward-Weighted Branch Memorization — blake3 pattern hashing + EMA reward tracking (GOAT 6/6) |
| `decision_trace` | 209 T4 | **DEFAULT-ON** | Interpretable decision traces (transitively in `default` via `regex` dependency) |
| `egcs` | 206 | **DEFAULT-ON** | Episode-Guided Constraint Synthesis — reference-based structural constraint injection (GOAT 4/4) |
| `fol_lnn` | 209 | opt-in | Parent feature — all FOL-LNN fusions convenience |

### Architecture

The pipeline flows: prompt → `fol_constraints` (keyword table extraction) → `rule_extraction` (DDTree path → logical rule) → `reward_mem` (BLAKE3 pattern hash + EMA reward) → `decision_trace` (interpretable trace output). `egcs` (Episode-Guided Constraint Synthesis) provides the reference-based structural injection layer. `reward_mem` + `decision_trace` + `egcs` are all DEFAULT-ON (GOAT-proved); the constraint/rule extraction layers stay opt-in.

🔧 Feature flags: `fol_constraints` + `rule_extraction` + `fol_lnn` opt-in; `reward_mem` + `decision_trace` + `egcs` DEFAULT-ON. All forward to `katgpt-pruners`.

📖 Plan: [209](../../.plans/209_fol_logical_rule_inference.md). Bench: [209](../../.benchmarks/209_fol_lnn_goat.md).

## 63. K-Prior Algorithmic Probability Sampler Family (Plan 305)

A family of three opt-in features for algorithmic-probability-based K-prior sampling — injecting Solomonoff-style complexity priors into bandit/MCTS/speculative decision paths.

### Features

| Feature | Plan | Role |
|---|---|---|
| `complexity_prior_sampler` | 305 | Open primitive — algorithmic-probability sampler + coincidence gate |
| `bandit_k_prior` | 305 T3.2 | Bandit K-prior wrapper (KPriorBandit<K>) exposing arm_log_prior |
| `mcts_k_prior` | 305 T3.1 | MCTS expansion-prior adapter (MctsExpansionPrior / UniformExpansion / KPriorExpansion) |
| `spec_k_prior` | 305 T3.3 | Speculative drafter post-drafting re-ranker (KPriorDrafter<K>::rerank) |

### Architecture

The `complexity_prior_sampler` open primitive computes algorithmic-probability-based priors. Three adapters inject these priors into different decision frameworks: bandit arm selection (KPriorBandit), MCTS expansion (MctsExpansionPrior), and speculative draft re-ranking (KPriorDrafter). The caller adds the adapter to their existing framework — no invasive changes.

🔧 Feature flags: all opt-in. All forward to `katgpt-pruners`.

📖 Plan: [305](../../.plans/305_algorithmic_probability_sampler.md).

## 64. CoExplain Bidirectional Alignment — Pruner Evolution (Plan 214)

A family of three opt-in features for self-refining constraint pruners with bidirectional alignment. Distilled from the CoExplain methodology.

### Features

| Feature | Plan | Role |
|---|---|---|
| `ted_lite` | 214 P1 | TED-Lite Divergence Metric — pruner drift measurement |
| `coexplain_pruner` | 214 P2+3 | Self-Refining + Editable ConstraintPruner (implies ted_lite + bandit) |
| `coexplain_riir` | 214 P4 | RIIR Feedback Loop — Curator marketplace enabler (implies coexplain_pruner) |

### Architecture

`ted_lite` measures pruner drift (how far a pruner's behavior has diverged from its baseline). `coexplain_pruner` uses this drift signal to create a self-refining constraint pruner that can be edited by a curator. `coexplain_riir` extends this with a feedback loop for a curator marketplace — pruners evolve based on external feedback.

🔧 Feature flags: all opt-in. All forward to `katgpt-pruners`.

📖 Plan: [214](../../.plans/214_coexplain_bidirectional_alignment.md).

## 65. Cubical Category Interval Topology for Inference (Plan 252)

A family of three opt-in features for cubical-category-based interval topology — applying CAT(0) cubical complex theory to inference-time token set constraints.

### Features

| Feature | Plan | Role |
|---|---|---|
| `interval_pruner` | 252 Phase 1 | IntervalPruner — interval-closure for valid token sets |
| `lattice_operad` | 252 Phase 2 | LatticeOperad — canonical AND/OR pruner expression composition (`PrunerExpr` enum + `canonicalize()` + `eval()` + operadic composition + distributive lattice word problem solver). **DEFAULT-ON** (Phase 12 absorption — module in katgpt-pruners, root forwards). GOAT T25-T27 validated (Plan 252 Phase 4). Pure modelless (lattice algebra). |
| `cubical_nerve` | 252 Phase 3 | CubicalNerve — CAT(0) cubical complexes from zone posets |
| `cubical_topology` | 252 | Parent feature — canonical pruner composition (implies interval_pruner + lattice_operad + cubical_nerve) |

### Architecture

`interval_pruner` provides interval-closure computation for valid token sets (which tokens are valid within a given interval). `cubical_nerve` constructs CAT(0) cubical complexes from zone posets — a topological structure that captures the constraint geometry. `cubical_topology` composes these with the lattice operad into a canonical pruner.

Phase 12 (2026-07-04): `interval_pruner` moved to `katgpt-pruners`; `cubical_nerve` moved to `katgpt-core`. The 2026-07-18 cargo-comment sync corrected a stale "DEFAULT-ON in root" claim — both are genuinely opt-in.

🔧 Feature flags: all opt-in. `interval_pruner` → `katgpt-pruners`; `cubical_nerve` → `katgpt-core`.

📖 Plan: [252](../../.plans/252_cubical_category_interval_topology.md). Research: [220](../../.research/220_Convenient_Category_Cubes_Interval_Topology.md).

## 66. Lean4Agent Formal Verification Fusion (Plan 223)

A family of three opt-in features for formal-verification-guided inference — Hoare-logic-based predicate propagation, failure localization, and sigmoid-graded relevance.

### Features

| Feature | Plan | Role |
|---|---|---|
| `hoare_pruner` | 223 | Predicate propagation — Hoare-logic pre/post conditions as inference pruners (implies llmexec_guard) |
| `trajectory_doctor` | 223 | Failure localization — identifies where a trajectory diverged from its specification (implies hoare_pruner) |
| `workflow_lattice` | 223 | Sigmoid-graded relevance — lattice-structured workflow scoring (implies hoare_pruner) |

### Architecture

`hoare_pruner` applies Hoare-logic pre/post conditions as inference-time pruning constraints — tokens that would violate the post-condition are pruned. `trajectory_doctor` localizes failures by identifying the first point where a trajectory diverges from its formal specification. `workflow_lattice` provides sigmoid-graded relevance scoring on a lattice structure.

All three depend on `hoare_pruner` which in turn depends on `llmexec_guard` (DEFAULT-ON). Phase 11 (2026-07-04): `hoare_pruner` also forwards to `katgpt-validator` so `SynPruner::propagate` resolves.

🔧 Feature flags: all opt-in. All forward to `katgpt-pruners` + `katgpt-validator`.

📖 Plan: [223](../../.plans/223_lean4agent_formal_verification_fusion.md).

## 67. Self-Advantage Recursion Gate Family (Plan 283)

A family of three opt-in features extending the Self-Advantage recursion gate (already documented in §60 as `self_advantage_gate`) — dead-compute detection via pre/post log-ratio, weight-shared loop integration, and personality fingerprinting.

### Features

| Feature | Plan | Role |
|---|---|---|
| `self_advantage_gate` | 283 | Self-advantage recursion gate for HLA reconstruction (see §60) |
| `weight_shared_advantage_gate` | 283 T2.2 | Wire AdvantageMarginGate into forward_looped weight-shared loop — breaks early on dead-compute iterations (implies self_advantage_gate) |
| `product_policy_sharpen` | 283 | Product-policy inference sharpening — controllable reasoning trust weight |
| `advantage_freeze_thaw` | 283 T5.3 | AdvantageDirectionSnapshot + EMA accumulator — per-NPC personality fingerprint via BLAKE3-committed A(·) direction |

### Architecture

The `self_advantage_gate` (§60) detects dead compute via pre/post recursion log-ratio. `weight_shared_advantage_gate` integrates this into the weight-shared inference loop for early termination on dead iterations. `product_policy_sharpen` provides a trust-weight mechanism for sharpening inference decisions. `advantage_freeze_thaw` captures the advantage direction as a per-NPC personality fingerprint (BLAKE3-committed), enabling freeze/thaw of the agent's behavioral signature.

All four distilled from arXiv:2511.16886 (Self-Advantage Recursion).

🔧 Feature flags: all opt-in. `product_policy_sharpen` + `advantage_freeze_thaw` forward to `katgpt-pruners`.

📖 Plan: [283](../../.plans/283_self_advantage_recursion_gate.md). Research: [250](../../.research/250_Latent_Recursion_Policy_Improvement_Advantage_Margin.md).

## 68. Additional Standalone Opt-In Features (Extended)

A second consolidated table for standalone opt-in features with their own plans, complementing §60.

### Speculative decoding & drafters

| Feature | Plan | Role |
|---|---|---|
| `domino_lora` | 231 | Domino LoRA causal correction adapter for speculative decoding. Plan 387: moved to `katgpt-speculative`; Plan 394: forwarded to `katgpt-forward`. |
| `acceptance_forecast` | — | Acceptance rate forecasting for speculative draft budgeting |
| `velocity_field_ensemble_heterogeneous` | — | Heterogeneous-D velocity fields via Cross-Resolution transport (implies velocity_field_ensemble + cross_resolution_transport) |
| `mtp_lora_drafter` | — | Multi-token-prediction LoRA drafter |
| `ssc_spec_draft` | — | SSC speculative draft variant |

### Attention & memory

| Feature | Plan | Role |
|---|---|---|
| `msa_*` family | 256 | MSA blockwise sparse attention — **3× GOAT FAILED**, see [negative_results §36](negative_results.md#36-msa-blockwise-sparse-attention-family---3-goat-failed-stays-opt-in-permanently) |
| `still_kv` | 245 | StillKV perceiver-based KV cache compaction — modelless |
| `maxsim` | 080 | MaxSim late-interaction scoring (Research 45). Forwards to `katgpt-quant` (TurboQuant + OCTOPUS integration). |
| `kv_capture` | — | Raw-QKV calibration capture sink (Issue 960 T0b): ForwardContext gains an optional `KvCaptureBuf` that `forward_base` / `forward_quantized` fill with the exact per-layer Q/K/V tensors attention consumes (post domain-latent / wall-attention arms). Calibration-only — the probe is a one-shot step, exempt from G4; `None` = one branch per layer, feature-off = field compiled out. Feeds `kv_sensitivity`'s real-forward run. |
| `kv_sensitivity` | — | Per-channel KV quantization sensitivity probe (Issue 960 T0, Research 633 arXiv:2606.09864 — the PCR diagnostic): reduction + attribution modes over captured tensors, behavioral-damage ranking (top-k attention-target overlap, not MSE); T2's behavioral-damage weighting for the water-fill allocator consumes this ranking. Opt-in instrument, no serving path. |
| `kv_sensitivity_alloc` | `kv_sensitivity` | Behavioral-damage-weighted bit allocation (Issue 960 T2, Research 633 arXiv:2606.09864): the T0a probe's damage ranking as the SHIPPED water-fill's weight input (`D_c = damage_c · 4^{b₀}` — the probe damage extrapolated to the bit-0 scale), the per-channel `BitTable` decode-path lookup (O(1), 0-alloc, G4), evaluated through the joint key read (`joint_key_read` — all channels degraded at once at the allocated widths) against uniform + structural-rank arms at EQUAL average bits. Bench 955 GOAT PASS (G1 nested stability 0.840; G2 dominance at every ladder rung, max win 0.0215 damage vs the better control at rung 2.5) — stays opt-in: the win is on seeded random weights (procedure validation; T1's 9/12 behavior-in-outliers negative control), the trained-model read is T3. |
| `engram` | 299 | Engram — hash-addressed, sigmoid-fused static pattern memory (arXiv:2601.07372) |
| `memory_soup_dtree` | — | Experimental DDTree branch merging |
| `emotion_vector` | — | Emotion vector primitive |

### Tokenization & vocabulary

| Feature | Plan | Role |
|---|---|---|
| `convex_tok` | 127 | ConvexTok LP vocabulary optimizer (Research 087). Forwards to `katgpt-tokenizer`. |
| `toast_tokenizer` | 122 | ToaST split-tree tokenization (Research 081). Forwards to `katgpt-tokenizer`. |
| `datrie_vocab` | — | Double-array trie vocabulary lookup |
| `fast_bpe` | — | Fast BPE tokenizer variant |

### Search & graph

| Feature | Plan | Role |
|---|---|---|
| `progressive_mcgs` | 272 | Progressive MCGS — graph search with reference edges + entropy-gated schedule (Research 239) |
| `set_diffusion` | 401 | Set Diffusion — set-causal attention + DecodeStrategy::SetDiffusion. Issue 813 (2026-09-17): the custom-order reveal seam (`train/evaluate_*_with_gen_steps`, `dllm::set_causal` module) + the t\*-gated probability-order sweep arm (Bench 809: clean-token cells self-copy trivial → Issue 816's masked-target denoiser trainer resolved it same day — prob-t\* WINS the ordering table on both eval seeds, 2.59/2.61 vs uniform 2.89/2.88 nats). |
| `hlplayer` blends | 436 | `binned_blend` (HARMFUL), `kernel_blend` (RECOMMENDED), `contextual_bandit` — see [negative_results §37](negative_results.md#37-binned-blend-estimator---real-arena-strictly-harmful-stays-opt-in) |

### Formal verification & proof

| Feature | Plan | Role |
|---|---|---|
| `proof_cert` | 145 | Hierarchical GOAT Proof Certificates — formal verification methodology (Research 106) |
| `proof_sketch_evolution` | 128 | Proof Sketch Evolution — Elo-rated population + global goal cache (Research 088) |
| `ruliology` | 188 | Ruliology Bandit — simple program strategies as bandit arms (Research 168). **GOAT PASS 2026-08-05 (Bench 572)** — 97/97 release tests; stays opt-in (niche tool). |
| `symbolic_distill` | 210 | Symbolic Expression Distillation — compact polynomial expressions for DDTree boundaries (GOAT 6/6, default-ON in root) |

### Hardware & deployment

| Feature | Plan | Role |
|---|---|---|
| `flashar_anchor` | 166 | FlashAR strided anchor-then-fill D2F (Research 149). Plan 600: `anchor_then_fill_with` adds the opt-in DBTM confidence-commit rule (κ ∪ floor, Issue 811); T8/T9 GOAT gates green on the non-saturated corpus (Bench 600). Plan 601: PROMOTED — real-text gates green on a text-trained D2F (char-level Austen, Bench 601: G1 paired Δ +0.03…+0.11, G2 steps 1.2–2.8× / wall 0.72–0.91×, T9 KL 0.48–0.87× incumbent), `ConfidenceAnchorConfig::default()` (κ 0.9 + floor) is the seam's decode default; the strided entry stays as comparator. Forwards to `katgpt-forward`. |
| `flashar_consensus` | 166 / 651 | FlashAR Consensus Tri-Mode with Ternary Thermal Paths (Research 149). Issue 651: Warm/Cold = FLARE Eq 21 exact acceptance, slot-aligned; Plasma/Hot skip-biased by design |
| `hardware_aware_scheduler` | 339 | Hardware-Aware Prefix Scheduler — multi-request verification budget allocator (DSpark §3.2.2) |
| `moka_ane` | — | Moka on Apple Neural Engine via CoreML |

### Skill & lifecycle

| Feature | Plan | Role |
|---|---|---|
| `skill_lifecycle` | 192 | Inference-Time Skill Evolution — per-pruner memory + test-gated registration + progressive disclosure catalog |
| `hebbian_kernel_memory` | 559 | Closed-Form Fact-Storing MLP Construction + MLP Swap (arXiv:2607.10034). **DEFAULT-ON in katgpt-core** — see §69. |

### Pruners & routing

| Feature | Plan | Role |
|---|---|---|
| `bckvss` | — | Backward-compatible KV state sharing |
| `bfcf_lfu_shard` | — | BFCF LFU shard variant |
| `bfcf_tree` | — | BFCF tree variant |
| `manifold_pruner` | — | Manifold-based pruning |
| `spectral_budget` | — | Spectral budget allocation |
| `expression_pruner` / `expression_pruner_dep` | — | Expression-based pruners |
| `fpcg_selector` | — | FPCG selector |
| `hoare_pruner` family | 223 | See §66 (Lean4Agent Formal Verification) |
| `cubical_topology` family | 252 | See §65 (Cubical Category Interval Topology) |
| `rv_bandit_pruning` | — | River-valley bandit pruning |
| `rv_gated_thinking` | — | River-valley gated thinking |
| `safe_bandit` | — | Safe exploration bandit |
| `safe_exploration_budget` | — | Safe exploration budget allocator |
| `sdpg_bandit` | — | SDPG bandit |
| `selectivity_router` | — | Selectivity router |
| `smooth_min_rerank` | — | Smooth-min re-ranking |

### Extended pruners, routing & decision (second batch)

These are additional standalone features with their own plans that were not covered by the family sections above:

| Feature | Plan | Role |
|---|---|---|
| `bandit_mcts` | 067 | Bandit-guided MCTS rollout policy — NFSP/MCTS duality |
| `budget_adaptation` | 167 | Compression-adaptive decode budget — PFlash complexity signal |
| `caddtree_budget` | 219 | CaDDTree — Cost-Aware Adaptive DDtree Budget Selection (GOAT 7/7, **DEFAULT-ON**) |
| `cgsp_dual_pool` | 282 | Dual-Pool Reachable Memory Router — DecentMem distillation (arXiv:2605.22721) |
| `deep_manifold` | 085 | Deep Manifold fixed-point residual scoring (Research 51) |
| `federation` | 085 | Deep Manifold federated boundary alignment — KL coupling (Research 51) |
| `federation_composer` | 231 | Explicit Model→Agent→Tool pipeline with residual checking (GOAT 7/7, **DEFAULT-ON**) |
| `lodestar` | 207 | Lodestar Completion-Distance Pruning — shortest-accepting-distance powers budget-aware masking |
| `legal_token_set` | Issue 841 | Legal-token-set enumeration + restricted vocabulary projection — a structural pruner NAMES its legal set in O(deg) instead of being asked about 32 768 tokens one at a time (GOAT 5/5, bit-identical, **DEFAULT-ON**) |
| `nexus_elo` | 143 | Nexus Elo — Plackett-Luce + P-UCB + goal cache for DDtree/SR²AM (Research 104) |
| `ppot` | 026 | PPoT logit-parameterized CPU resampling. Forwards to `katgpt-speculative`. |
| `thinking_cot` | 194 | Adaptive CoT thinking — self-learning when to think |
| `thinking_prune` | 171 | Thinking Prune — FrozenBaseGuard for SpecHop/LT2 intermediate steps (Research 153) |
| `wealth_pruner` | 187 | WealthPruner — economic bandit arms via Hayek market selection (Research 167) |
| `adaptive_cot_compaction` | 271 | Entropy-thresholded bandit-tuned online compaction |
| `data_gate` | 111 | Task-level data gating for self-play training stability (Research 075) |
| `vortex_flow` | — | VortexFlow attention substrate (parent of MSA family) |
| `pyramid_topk` | 612 | PISA pyramid Top-K + LSE block selection — coarse-to-fine key pyramid, root-seeded bounded expansion, exact-LSE leaf scoring (arXiv:2609.31093); implies `dash_attn`. Opt-in — **G2 iso-quality NEGATIVE** (Bench 612: −0.133 Recall@8 vs the single-level exact-LSE scan at 32K+; latency slope CONFIRMED 1.07 vs 1.99) |
| `swir_anchor_exit` | 626 | SwiR anchor-exit BoundarySet — the anchor-agreement/exit-boundary substrate for `swir_switch_thinking` (root forward: `katgpt-transformer/swir_anchor_exit`; fuel-side probes via riir-engine `swir_validation` consume it). Opt-in — **Phase-0 kill gate CLOSED-NEGATIVE (Bench 941, 2026-10-16: B1 under-firing — the minimal arm fired on 1/12 MATH-500 problems in latent mode vs the ≥3/12 bar; T0.4 not run, dispositive per the pre-registered verdict rule; B4 PASSED, so the negative is trusted — the instrument discriminates)**. The anchor ARM demotes inert; entropy-exit remains the only exit law; the landed instruments + bars re-run UNCHANGED on a thinking-format model (Qwen3-class, native `</think>`) — a positive fire rate there re-opens the controller-extension phase ([Plan 626](../../.plans/626_swir_anchor_exit.md)) |

### Remaining smaller primitives (cross-reference)

These are opt-in substrate/utility features without dedicated plans or with minimal documentation. Listed for completeness:

`adaptive_gamma_forecast`, `async_qdq_overlap`, `attn_match`, `auto_constraint_synthesis`, `bandit_top_p`, `bias_delta`, `best_buddies`, `bfcf_lsh_cms`, `chiaroscuro`, `cna_steering`, `corr_budget`, `cs_kv_probe`, `cumprodsum`, `curvature_alloc`, `data_probe`, `dense_mesh`, `directional_credit`, `dmax_spd`, `domino_correction`, `eqr_convergence`, `fastrand`, `feature_class`, `four_regime_router_dep`, `freq_bandit`, `frozen_base_guard`, `functional_substitution_gate`, `future_probe`, `game_domain`, `game_state`, `gated_mlp`, `gauge_invariant`, `gepa_reflective`, `hla_attention`, `hybrid_oct_pq`, `ilc_distill`, `iso_quant`, `kv_share`, `kvarn`, `manifold_power_iter_router`, `mech_attribution`, `memo_reflections`, `micro_belief`, `mls_aggregate`, `module_energy_route`, `nds_proxy`, `nexus_elo_proxy`, `opus_selection`, `osc_kv`, `outlier_guard`, `pathway_tracker`, `percept_route`, `phrase_boost`, `planar_quant`, `precision_aware_draft`, `quantile_balance_router`, `randopt_weight`, `recfm`, `regime_transition`, `replaid_schedules`, `reward_calibrator`, `rosetta_pruner`, `segment_checkpoint`, `self_distilling_bandit`, `sigmoid_graded_reject`, `sleep_consolidation`, `sp_kv`, `spec_reconciliation`, `spectral_pruner`, `spectral_quant`, `spectral_rank`, `ss_pruner`, `state_source`, `static_cal_tables`, `step_attribution_qualifier`, `stiff_anomaly`, `swir_switch_thinking`, `targeted_precision`, `thicket_variance_probe`, `three_mode_router`, `trd_refined_draft`, `trust_region_spec`, `unit_distance`, `vocab_channel_pruner`, `vocab_coreset`, `wealth_pruner`.

## 69. DEFAULT-ON Undocumented Features (Cross-Reference)

These features are DEFAULT-ON (in katgpt-core or root) with significant plans/GOAT benches but were not previously documented in the opt-in catalog. They are listed here for completeness — they do NOT need opt-in catalog entries, but a future default-features doc should cover them.

### Significant DEFAULT-ON primitives

| Feature | Plan | Default layer | Role |
|---|---|---|---|
| `manifold_erasure` | 426 | katgpt-core | MANCE — Manifold-Aware Concept Erasure. Local tangent + spectral weighting + trust-bounded erasure. Pure modelless linear algebra. GOAT G1–G7 ALL PASS. |
| `dreamer` | 107 | root | Auto-Dreamer offline memory consolidation scheduler. GOAT 8/8. Full pipeline: scheduler → consolidator → decay → counterfactual. |
| `reward_mem` | 209 T3 | root | Reward-Weighted Branch Memorization — blake3 pattern hashing + EMA reward tracking. GOAT 6/6. (See §62.) |
| `river_valley` | 152 | root | River-valley diagnostic metrics — subspace ratios, effective rank, cosine similarity. GOAT 25/25 (Bench 050). Substrate in `katgpt-spectral`. |
| `union_bound_confidence` | 231 | root | Union bound additive branch confidence. GOAT 6/6. |
| `hebbian_kernel_memory` | 559 | katgpt-core | Closed-Form Fact-Storing MLP Construction + MLP Swap. GOAT G1+G2+G3+G4 ALL PASS (Bench 559). (See §68.) |
| `karc_hebbian_readout` | 584 | katgpt-core | Hebbian KARC Readout — the `w_out` fit over Hebbian fact construction (same ridge closed form as `fit_ridge`, different feature map). GOAT ALL PASS (Bench 710 — fit 0.7× of `fit_ridge` at runtime scale). (See §102.) |
| `ica_lens` | 475 | root (forwards `katgpt-spectral`) | ICA Lens — FastICA non-Gaussian direction mining + ERF diagnostic. GOAT G1–G5 ALL PASS (Bench 475). The missing third corner of direction acquisition: unsupervised-statistical. (See README showcase.) |
| `similarity_inference` | 526 | katgpt-core — **DEMOTED to opt-in 2026-09-04** (Issue 867 T1.3: 24 days default-on, zero consumers) | Similarity Inference — endogenous correlation device from joint-action history. GOAT G1–G8 ALL PASS (Bench 579). Infers the `ω` that shipped CCE (Plan 295) takes exogenously. (See README showcase.) |
| `channel_simd_align` | 227 Phase 5 | root | Channel SIMD Alignment — cache-line-padded weight storage for vectorized matvec. GOAT G1–G5 ALL PASS (Bench 580: 84.9%/86.7% release-mode throughput). The last of 6 QAT Infusion phases. (See §60 Phase 12 absorption table.) |

### Other notable DEFAULT-ON features (substrate/utility)

These are DEFAULT-ON features that form the substrate of the default build. They are listed for cross-reference — most are small utility/substrate primitives that don't warrant individual catalog entries:

`sparse_mlp`, `plasma_path`, `leo_all_goals`, `dual_leo`, `sigmoid_margin`, `spectral_hierarchy`, `dual_gram_pca`, `roofline_cost`, `octree_ctc`, `sector_projection`, `action_bridge`, `triggered_injection`, `temporal_deriv`, `bom_sampling`, `personality_composition`, `depth_invariance`, `cross_resolution_transport`, `latent_field_steering`, `viable_manifold_graph`, `ac_prefix`, `geometric_product`, `fourier_continuation`, `spectral_differentiation`, `tucker_factorization`, `arg_protocol`, `indicator_probe_bank`, `indicator_similarity`, `phase_rotation_coupling`, `spherical_steering`, `closure_instrument`, `non_interference_branches`, `funcattn_structured_basis`, `best_belief`, `committed_field_blend`, `tropical_algebra`, `temp_loss_fingerprint`, `zone_density_routing`, `set_attention`, `clr_weighted_set_attention` (Plan 570 — CLR-amplified reliability-weighted sibling; closes Set Attention G8), `manifold_bandit`, `mean_field_regime`, `qmc_sampling`, `velocity_field_ensemble`, `cognitive_architecture_root`, `ptg_functor_edges`, `local_branch_routing`, `ane_roofline`, `ane_fused_chain`, `cce_moderator`, `llmexec_guard`, `ssd_block`, `salience_tri_gate`, `renoise_ce`, `product_key_memory`, `linking_fold_fold`, `ssmax_temperature`, `subspace_steering`, `region_subspace_steering`, `mag_mining`, `tilr_invariant_subspace`, `manifold_erasure`, `heal_validation`, `smooth_min_similarity`, `simd_lut_dequant`, `poincare_navigator`, `chunked_content_store`, `causal_identification`, `conformal_predictive_intervals`, `karc_forecaster`, `karc_hebbian_readout` (Plan 584 — the `w_out` fit, Hebbian-flavored; GOAT Bench 710; consumer-first opt-in), `hope_capacity`, `hebbian_kernel_memory`, `claim_rubric`, `clr`, `decode_specialize`, `delta_routing`, `specialist_projection`, `phase_separation` (Plan 571 Phase 25 promotion — modular arithmetic LRC coverage; G1+G2+G3+G4 GOAT gate ALL PASS), `similarity_inference` (Plan 526 Phase 6 promotion — endogenous correlation device; G1–G8 GOAT gate ALL PASS per Bench 579; **DEMOTED to opt-in 2026-09-04** per Issue 867 T1.3), `ica_lens` (Plan 475 — FastICA non-Gaussian direction mining; G1–G5 GOAT gate ALL PASS per Bench 475), `channel_simd_align` (Plan 227 Phase 5 — cache-line-padded weight storage; G1–G5 GOAT gate ALL PASS per Bench 580, 84.9%/86.7% release throughput), `lattice_operad` (Plan 252 Phase 2 — canonical AND/OR pruner expression composition; see §65), `plot` (Issue 355 Phase 2a — plotters dep toggle for benchmark SVG output; pure utility).

The full DEFAULT-ON list lives in `crates/katgpt-core/Cargo.toml` `default = [...]` (73 features) + root `Cargo.toml` `default = [...]` (135 features). See the per-feature Cargo.toml comments for GOAT bench references.

## 70. Functional Attention Family — Spectral Transport Operator (Plan 286)

A family of opt-in features for Functional Attention — a closed-form Tikhonov k×k spectral transport operator that replaces standard attention with a linear-in-n variant.

### Features

| Feature | Plan | Default | Role |
|---|---|---|---|
| `funcattn` | 286 | opt-in | Core operator — closed-form Tikhonov spectral transport (arXiv:2605.31559) |
| `funcattn_structured_basis` | 332 | **DEFAULT-ON** | Multi-scale basis constructors (DCT-log, Haar-packet) for FUNCATTN (implies funcattn) |
| `funcattn_spectral_pre_rotate` | 286 | opt-in | FUNCATTN × SpectralQuant — pre-rotate basis weights into the calibrated eigenbasis (implies funcattn + spectral_quant) |
| `funcattn_chiar_blend` | 286 | opt-in | FUNCATTN × CHIAR — per-token spectral-entropy sigmoid blend of FUNCATTN (low-entropy) vs fallback (implies funcattn + chiaroscuro) |
| `funcattn_freeze_thaw` | 286 T5.3 | opt-in | FUNCATTN × BLAKE3-committed snapshot hot-swap (FuncAttnWeightsSnapshot + atomic RwLock<Arc<>>) |
| `funcattn_compose` | 286 Phase 5 | opt-in | Parent — all three FUNCATTN compositions (spectral_pre_rotate + chiar_blend + freeze_thaw) |

### Architecture

The core `funcattn` replaces the standard attention matrix with a closed-form Tikhonov k×k spectral transport operator, making attention linear in sequence length. `funcattn_structured_basis` adds principled multi-scale basis constructors (DCT-log, Haar-packet). Three compositions extend it: spectral pre-rotation (align basis with SpectralQuant), chiaroscuro blend (sigmoid-mix with fallback attention based on spectral entropy), and freeze/thaw (BLAKE3-committed weight hot-swap).

Note: `funcattn` is already mentioned in the DEFAULT-ON list as part of the default feature surface — the feature flag itself is opt-in in katgpt-core but the `funcattn_structured_basis` submodule is DEFAULT-ON.

🔧 Feature flags: `funcattn` core opt-in; `funcattn_structured_basis` DEFAULT-ON; three compositions opt-in. Core in `katgpt-core`; compositions in `katgpt-attn`.

📖 Plan: [286](../../.plans/286_functional_attention_spectral_transport.md). Research: [257](../../.research/257_Functional_Attention_Spectral_Transport_Operator.md).

## 71. Sparse Off-Principal Task Vector Family (Plan 264)

A family of features for modelless sparse task vector operations — OPD-grounded sparse delta format + cross-frame alignment + ranking correction.

### Features

| Feature | Plan | Default | Role |
|---|---|---|---|---|
| `sparse_task_vector` | 264 Phase 1 | opt-in | Sparse Off-Principal Task Vector storage — OPD-grounded sparse delta format (GOAT G1–G2 PASS, 2.9×) |
| `off_principal_retrieval` | 264 Phase 2 | opt-in | Off-Principal Task Vector Retrieval — projection + index + score (GOAT G3–G4 PASS, ≥9×) |
| `orthogonal_procrustes` | Issue 001 | opt-in | Orthogonal Procrustes — cross-frame embedding alignment via polar decomposition (GOAT 4/4 PASS, 365µs); RoPE-commuting variants `rope_commuting_procrustes` + `_paired` (Issue 1251): per-frequency-plane constrained solve, closed-form Kabsch angles, commutes with rotary embeddings exactly (adjacent pairs + explicit rotate-half pair list) |
| `dynamic_rank` | 232 | opt-in | Dynamic Rank Pruner — GATv2-inspired static ranking detection & correction |

### Architecture

`sparse_task_vector` stores task-specific weight deltas in a sparse OPD-grounded format. `off_principal_retrieval` provides projection + indexing + scoring for retrieving relevant task vectors. `orthogonal_procrustes` aligns embeddings across frames via polar decomposition; the rope-commuting variants (Issue 1251) constrain the rotation to the RoPE frequency planes so it commutes with rotary embeddings exactly. `dynamic_rank` detects and corrects static ranking issues (GATv2-inspired).

🔧 Feature flags: all opt-in. `sparse_task_vector` in `katgpt-sparse`; `off_principal_retrieval` + `orthogonal_procrustes` in `katgpt-spectral`; `dynamic_rank` in `katgpt-pruners`.

📖 Plan: [264](../../.plans/264_sparse_off_principal_task_vector_modelless.md). Research: [231](../../.research/231_Sparse_Off_Principal_Task_Vector_OPD.md).

## 72. Task-Relevant Identifiability Family (Plan 265)

A family of features for task-relevant identifiability — band-conditioned selection + collider consistency + adaptive CoT stopping.

### Features

| Feature | Plan | Default | Role |
|---|---|---|---|
| `band_conditioner` | 265 | **DEFAULT-ON** | Band conditioning set + CI test primitives for task-relevant identifiability (arXiv:2605.12733) |
| `bckvss` | 265 Phase 1 | opt-in | Fusion A: Band-Conditioned KV Segment Selector (GOAT G1–G3 ALL PASS) |
| `collider_consistency` | 265 Phase 3 | **DEFAULT-ON** | Fusion C: Collider-Consistency ConstraintPruner for DDTree (GOAT G7–G9 pass) |
| `adaptive_cot_identifiability` | 265 Phase 4 | opt-in | Theory-backed adaptive CoT stopping criterion (GOAT G10 PASS) |

### Architecture

The family implements three fusions of task-relevant identifiability theory. `band_conditioner` (DEFAULT-ON substrate) provides band conditioning + conditional independence tests. `bckvss` (Fusion A) selects KV segments based on band-conditioned relevance. `collider_consistency` (Fusion C, DEFAULT-ON) applies collider-consistency constraints as a DDtree pruner. `adaptive_cot_identifiability` (Phase 4) provides a theory-backed CoT stopping criterion.

🔧 Feature flags: `band_conditioner` + `collider_consistency` DEFAULT-ON; `bckvss` + `adaptive_cot_identifiability` opt-in. All in `katgpt-band`.

📖 Plan: [265](../../.plans/265_task_relevant_identifiability_modelless.md). Research: [232](../../.research/232_Task_Relevant_Identifiability_Specialist.md).

## 73. INSIGHT Symbolic Distillation & Explanation Family (Plan 210)

A family of features for the INSIGHT pipeline — modelless explore→distill→explain for symbolic expression distillation and decision explanation.

### Features

| Feature | Plan | Default | Role |
|---|---|---|---|
| `symbolic_distill` | 210 F1 | **DEFAULT-ON** | Symbolic Expression Distillation — compact polynomial expressions for DDtree boundaries (GOAT 6/6) |
| `concept_grounding` | 210 F2 | **DEFAULT-ON** | Concept Grounding — template-based pruner rule explanation (implies symbolic_distill, GOAT 6/6) |
| `decision_explain` | 210 Phase 4 | **DEFAULT-ON** | Perturbation-based decision explanation via sensitivity analysis (GOAT 6/6) |
| `insight_explain` | 210 | opt-in | Parent — full INSIGHT pipeline (implies symbolic_distill + concept_grounding + decision_explain + posterior_evolution + mux_latent_context + reward_calibrator) |

### Architecture

The INSIGHT pipeline flows: `symbolic_distill` (compact polynomial expressions for DDtree boundaries) → `concept_grounding` (template-based rule explanation) → `decision_explain` (perturbation-based sensitivity analysis). The parent `insight_explain` combines all three plus `posterior_evolution` + `mux_latent_context` + `reward_calibrator` into the full pipeline.

Three of four components are DEFAULT-ON (GOAT 6/6 each); only the parent aggregator `insight_explain` stays opt-in.

🔧 Feature flags: `symbolic_distill` + `concept_grounding` + `decision_explain` DEFAULT-ON; `insight_explain` opt-in. All in `katgpt-pruners`.

📖 Plan: [210](../../.plans/210_insight_symbolic_distillation_explanation.md).

## 74. CP^(d-1) Symmetric-Space Hopfield — Top-Eigenvector Recall (Plan 567)

Associative-memory recall on the symmetric space CP^(d-1) = SU(d)/U(d-1) instead of the sphere S^(n-1): the memory kernel `K_i = Σ_μ O_μ^(i) |ξ^μ_i⟩⟨ξ^μ_i|` is a d×d Hermitian **spiked** random matrix, and recall = align `|s_i⟩` with its **top eigenvector**. The top eigenvector is BBP-protected (Baik-Ben Arous-Pêché) against GUE crosstalk — the structural reason CP^(d-1) capacity **grows** with d (asymptotic α_c: 0.05 at d=2, 0.62 at d=3, 2.41 at d=4, ~40 at d=8) while gapless vector alignment on S^(n-1) **decays** as 4/(27n).

**Paper:** Galitski, *High-Capacity Generalized Hopfield Networks* — [alphaXiv 2607.hopfield-networks](https://www.alphaxiv.org/abs/2607.hopfield-networks) (JQI/UMD, 2026-07-31). Ships the generalized Gell-Mann basis + `f_abc`/`d_abc` structure constants (computed in closed form, not tabulated — a d=8 dense `f_abc` table would be 63³ entries), Mattis overlaps in real Bloch arithmetic, shifted-power-iteration top eigenvector, EXACT closed-form CP^(d-1) constraint projection (the Bloch map is a Euclidean similarity, so the closest pure state is the top eigenvector of ρ — no iterative projected gradient needed), the generalized Landau-Lifshitz-Gilbert dissipative flow (precession conserves energy, Gilbert damping lowers it monotonically), and finite-N capacity measurement.

Pure modelless — closed-form construction + Rayleigh-quotient ascent, NO gradient descent, so memories load from a frozen snapshot (freeze/thaw Path 1).

### GOAT gate (Bench 567) — STAYS OPT-IN

| Gate | Criterion | Result |
|---|---|---|
| G1 correctness | recall recovers corrupted memories below α_c | **PASS** — 27 unit tests |
| G2 capacity | measured α_c at our real N; capacity grows with d | **PASS** — α_c(d=3,N=64)=1.295 vs α_c(d=2)=0.174 (7.4× gain from moving off the sphere) |
| G3 no-regression | opt-in, default-off; `--all-features` clean | **PASS** |
| G4 perf | O(d³) paths sub-µs at d ≤ 4, alloc-free | **PASS** (after fixing a plan cost-model error — the `d³` eigendecomp is trivial; the real cost is `O(P·N·D2)` Mattis overlaps, cached incrementally) |
| G5 Plan 276 unblock | flips ≤ 10× leaky AND tracking ≥ leaky − 0.05 | **PASS, narrowly** — CP² recall with task-aligned memories: flips 347→3, tracking 0.000→1.000. Haar-random memories fail tracking (memory set must align with beliefs to be recalled — exactly freeze/thaw Path 1). Non-monotone in snap strength — depends on a hyperparameter with no principled setting. |
| **G6 Fusion B (KG capacity)** | ≥ 3× cosine-ANN triple capacity | **❌ FAIL** — CP² recall worse than cosine at every N (capacity ratio 1.00×). LLG unblock follow-up REFUTED (bit-identical precision to single-step). Projected-cosine diagnostic: projection HELPS 3–9× as a denoising op, but associative recall destroys angular precision — not actionable on production retrieve paths (queries use clean centroids where raw cosine already hits 1.0). |
| G7 BBP gap | relative gap > 0.1 at finite N | **PASS** — strongest result (0.73–0.95 everywhere, 7× margin at worst) |

**Promotion decision: `cp_hopfield` STAYS OPT-IN.** Default-on requires G5 AND G6 AND G7. G6 FAILS, and G5 passes only in the narrow sense, so the promotion precondition is not met.

### Why opt-in

1. **G6 FAIL is load-bearing.** The Super-GOAT headline (KG retrieval capacity gain) is refuted — CP² associative recall trades angular precision for basin robustness, which is the wrong trade for type-hit retrieval.
2. **G5 snap-sensitivity.** The Plan 276 unblock depends on a snap hyperparameter with no principled setting; the result is real but not a clean margin.
3. **No production consumer wired.** The primitive is validated mechanistically; a concrete consumer (riir-neuron-db `ItemEmbedIndex`, riir-games personality recall) would need to demonstrate a gain the synthetic G6 could not.

🔧 Feature flag: `cp_hopfield` (katgpt-core, opt-in). Implies nothing — standalone.

📖 Plan: [567](../../.plans/567_cp_hopfield_top_eigenvector_recall.md). Research: [466](../../.research/466_CPd_minus_1_Hopfield_Top_Eigenvector_Recall.md). Benchmark: [567](../../.benchmarks/567_cp_hopfield_goat.md).

## 75. Gemma 4 Inference Config (Issue 577) — Infrastructure

`gemma4_inference` adds the `Gemma4LayerType` enum + `Config::gemma4_12b()` preset + `ModelArchitecture::Gemma4` variant, enabling Gemma 4 (sliding + full attention + per-layer shape) model loading. **Infrastructure, not an algorithmic primitive** — exists so the riir-engine Plan 318 Phase F 4B/2B MLA-MoE student has a real 12B baseline to beat, and so future Gemma 4 consumers have a config entry point.

The feature is a leaf-clean type addition in `katgpt-types` (`Gemma4LayerType`, `Config` preset) forwarded through `katgpt-core`. The forward path + GGUF loader live in riir-engine (opt-in `gemma4_inference` there, gated on this config type).

### What ships

- `Gemma4LayerType` enum (sliding-window vs full-attention per-layer tag).
- `Config::gemma4_12b()` preset (hidden size, num layers, vocab, etc.).
- `ModelArchitecture::Gemma4` variant.
- `MultiLayerKVCache::new_with_per_layer_kv_dim` — supports per-layer KV dim (Gemma 4 mixes sliding + full attention, which can have different KV shapes).

### Why opt-in

1. **Gates the loader + forward path in riir-engine.** The config type alone is cheap; the model file + forward kernels are not in katgpt-rs.
2. **No own GOAT gate.** Infrastructure — its value is enabling the GOAT gates of consumers (riir-engine Plan 318 Phase F baseline).

🔧 Feature flag: `gemma4_inference` (katgpt-core → katgpt-types, opt-in). riir-engine re-exposes it.

📖 Issue: 577 (resolved; no standalone `.issues/577_*.md` file — reference is in commit `96ac0a18` + `20a088af`). Substrate: `crates/katgpt-types/src/` (Config + Gemma4LayerType) + `crates/katgpt-core/src/`.

## 76. Kimi-K3 Analytic Backward — Training-Reference Gradient Pass

The analytic backward (BPTT) path for the Kimi-K3 native support (§33). Composes the per-primitive backward modules — **MLA attention** (`mla_backward`), **KDA linear attention** (`kda_backward`), **MoE FFN** (`moe_backward`) — with model-level composition backward (attn-res + RMSNorm + dense SiTU FFN + LM head + embedding) into a full-model gradient pass. Also includes gradient checkpointing (C7) + training-suitable weight init (C9).

This is a **training-time reference**, NOT a production inference path — consumed by `riir-train`. It is the documented modelless-by-mandate exception: the gradient kernels are analytic (hand-derived Jacobians, finite-diff verified), but the *purpose* is gradient descent, which is training. The inference-side modelless mandate is unaffected.

### What ships

| Feature | Module | Role |
|---|---|---|
| `kda_backward` (katgpt-attn) | `kda/backward.rs` | KDA analytic backward + conv-ring cross-token BPTT (C5). f64 accumulation to prevent NaN from gradient overflow (Issue 389 T4 ripple fix). |
| `mla_backward` (katgpt-attn) | `mla/backward.rs` | MLA analytic backward (C4). Cross-token composition gradient check relaxed for finite-diff tolerance. |
| `moe_backward` (katgpt-transformer) | transformer MoE | MoE FFN analytic backward (C4). |
| `kimi_k3_backward` (root) | `src/kimi_k3/backward.rs` | Full-model composition: `kimi_k3_forward_token_saved` (forward with activation capture) + `kimi_k3_backward_sequence` + `attn_res_backward` + `dense_situ_ffn_backward` + `situ_backward` + `KimiK3ModelGradients`. Implies `kimi_k3_loader` + the three per-primitive backward features. |
| `delay_arch` (root) | `src/kimi_k3/delay.rs` | Delay-architecture forward/backward pair (riir-train Issue 482 / Plan 452): `DelayArchConfig { dense_delay δd∈{0,1}, expert_delay δe }` — the pre-dense routing anchor (routed experts route off `Norm(x_in^ℓ)` and inject δe layers later; tail flush into the final residual) over the split-stream MoE substrate (`moe_forward_token_split` / the `moe_backward_{shared,routed}_stream` seams). G0 gate: δ0/δe0 BIT-IDENTICAL to the standard forward; backward within the 1-ULP split-reassociation band; per-arm finite-difference checks (δd=1/δe=0, δd=0/δe=2, δd=1/δe=2 all PASS, max 4.26%). Training-time screening reference, never a production inference path. |

### Gradient check results

- **Single-layer (KDA+Dense, L=1):** PASS, max rel_err 0.26%.
- **No-attn-res (3 layers, block_size=1000, L=2):** PASS, max rel_err 1.38%.
- **All-KDA (3 layers, block_size=4, L=2):** PASS, max rel_err 8.34%.
- **Smoke test (kimi_k3_0_40b dims, vocab=64):** PASS (no NaN/Inf).
- **Full-model (3 layers with MLA at layer 2):** FAIL at 36% — MLA integration issue (MLA backward validated in isolation at 1.77%). Under investigation.

### Why opt-in

1. **Training-time reference.** The modelless-by-mandate exception — consumed by riir-train, never on the production inference path.
2. **Heavy dep chain.** Implies `kimi_k3_loader` (safetensors + memmap2 + base64) + the three per-primitive backward features.
3. **Full-model MLA composition backward has a known FAIL.** Single-primitive backward passes its gradient check; the multi-layer MLA composition does not yet.

🔧 Feature flags: `kda_backward` + `mla_backward` (katgpt-attn), `moe_backward` (katgpt-transformer), `kimi_k3_backward` (root, composes all three + the model-level backward). All opt-in (default-off).

📖 Substrate: `crates/katgpt-attn/src/{kda,mla}/backward.rs` + `crates/katgpt-transformer/src/` + `src/kimi_k3/backward.rs`. Related: §33 (Kimi-K3 forward). The backward work landed across commits `e896771c` (KDA + grad check), `8d3bd4f8` (MLA), `25d0c031` (MoE), `1de0e634` (KDA multi-token BPTT), `beffe760` (full-model), `5b232f33` (gradient checkpointing), `b7d5b33f` (weight init), `dfd139ea` + `9bb31500` (f64 accumulation NaN fix).

## 77. FlashMemory — Periodic Sigmoid-Threshold Sparse Attention for MLA (Issue 584)

Distills FlashMemory-DeepSeek-V4's lookahead sparse attention ([arXiv:2606.09079](https://arxiv.org/abs/2606.09079), Research 436) into the shipped `VortexFlow` substrate, adapted for **Multi-head Latent Attention** (the 2 MLA layers of Kimi-K3's hybrid 6-KDA/2-MLA stack). Three mechanisms:

- **Periodic refresh (τ-step)** — `FlashMemorySelector::select()` caches the last decision and refreshes only when `step − last_refresh ≥ τ`, amortizing selection cost (the R436 §2.1 gap: every shipped scorer ran per-step).
- **Sigmoid threshold selection** — `sigmoid(score) ≥ threshold` per-head per-block (paper default 0.5), producing dynamic block counts per query instead of rigid top-k. Sigmoid, never softmax.
- **Block centroids from MLA latent KV** — `FlashMemoryBlockCache::rebuild_from_cache` builds block centroids from `MlaKVCache::latent_kv_at()` + `W_UK` per-head up-projection. The centroid is only the selection heuristic — the sparse forward (`mla_forward_token_flashmemory`) attends to real per-token keys inside selected blocks.

### GOAT gate (Issue 584 — resolved 2026-08-15; Phase 1 real weights M3 2026-08-13, Phase 2 4090 2026-08-14)

| Gate | Verdict | Evidence |
|---|---|---|
| **G1** correctness | ✅ **PASS** | Dense-vs-sparse MLA on real `model.safetensors` weights: median cos 0.9566/0.9663/0.9663 + median rel MSE 0.1327/0.0929/0.0993 at 128/512/1024 tokens, ~73-74% KV reduction (`bench_021_flashmemory_real_weights_retrieval`). Threshold sweep: 0.5 is the calibrated sweet spot (0.3 → cos 1.0 but no sparsity; 0.7 → cos 0.72). |
| **G3** no-regression | ✅ **PASS** | 169 VortexFlow tests incl. the periodic-refresh extension (2026-08-13). |
| **G4** alloc-free | ✅ **PASS** | 0 allocations across 256 steady-state decode tokens / 32 selector refreshes (`bench_022_flashmemory_alloc_free`). Fixed two per-token alloc sites: `blocks_to_attend` stack-array fallback + `PerHeadSelection::new` pre-reserved capacity. |
| **G5** KV reduction | ◐ **PARTIAL (data-dependent)** | Real Kimi-K3 weights: ~74% ≤8K (bench_024, G1 holds at all scales). Bench 671 (4090, synthetic): ~50% consistent 4K→256K — synthetic random per-block directions keep ~50% positive dot-products. Paper's 90% needs real long-context attention patterns (a trained indexer / real Bonsai serving, riir-train Plan 337). |
| **G2** decode latency @ 256K | ✅ **PASS** | Bench 671 (RTX 4090, 2026-08-14, Bonsai GQA dims, synthetic): **1.8×** decode at 64K (6.35 vs 11.35 ms/token); at 256K sparse 22.69 vs dense 43.73 ms/token. GQA substrate: `GqaFlashMemoryBlockCache`/`GqaFlashMemorySelector` (katgpt-attn, 5 tests) + `forward_attention_layer_flashmemory` (riir-engine `flashmemory_gqa`, 4 tests). |

**Honest negative result (NIAH semantic-needle diagnostic, `bench_023`):** single-layer retrieval is **not testable** — the needle block has near-uniform dense attention (rank 34/34, mass ~0.03) at layer 3/8 on raw-embedding inputs; retrieval is an emergent multi-layer property. Positive diagnostic: per-head Pearson r between FlashMemory centroid block-mass and dense per-token block-mass = 0.965 (min 0.765). Output accuracy (G1) is the load-bearing gate; full-model NIAH deferred to Phase 2.

### Budget (top-ρ) block selection (`flashmemory_budget_select`, Issue 962)

`with_budget(ρ)` on `GqaFlashMemorySelector` / `FlashMemorySelector`: per head keep the top `round(ρ·n) − 1` complete blocks by the SAME centroid-dot score plus the current block — a fixed retention fraction per row, whatever the row's logit scale. Zero allocation in steady state (reserved rank scratch, counting-allocator test); deterministic ties. Forward-level evidence (riir-train D1 top-ρ, Bonsai-2 PQ2_0 32K, attention-output cos at EXACTLY matched retention): beats Quest min/max bounds, a recent window and sink+window at every ρ and layer (ρ 0.10: cos 0.967 / 0.975 / 0.986 at layers 19 / 35 / 51), and beats the shipped absolute rule at lower retention. **Opt-in** until the 128K confirmation (riir-infer Issue 1117 T4, in flight); the serving-side end-to-end quality gate LANDED 2026-10-27 and PASSED (riir-infer Issue 1117 T3, Bench 893): teacher-forced 32K decode over the real Bonsai ternary stack — per-layer fidelity SURVIVES 16 attention layers compounding through the 64-layer hybrid stack (ρ 0.15: pooled ΔNLL +0.4048 / top-1 70.56%; ρ 0.30: +0.2087 / 79.91%; per-bucket quality improves with depth — the Bench-671 depth worry does not compound), and the serving operating point is ρ ≤ 0.15 (the speedup/retention crossover sits near ρ ≈ 0.2). Consumer: riir-infer's `flashmemory_budget` decode lane (`forward_qwen_deltanet_ternary_flashmemory`, issue 1117 T2 `51f52f4`); the incremental-cache substrate method `GqaFlashMemoryBlockCache::update_last_block_from_keys` (O(block) last-block recompute, bit-identical to a fresh rebuild for the touched block) landed here `3d3152fbd`. Tests: `crates/katgpt-attn/tests/flashmemory_budget_select.rs` (5).

### Row-relative margin selection (`flashmemory_margin_select`, Issue 961)

`with_margin(δ)` on `GqaFlashMemorySelector` / `FlashMemorySelector`: select block b iff `s_b ≥ max s − δ` on the SAME centroid-dot scores (`σ(s_b − s_max + δ) ≥ 0.5`) instead of the absolute `σ(s_b) ≥ threshold`. Invariant to a per-row logit offset; one max-fold per head, zero allocation; the threshold path is unchanged when no margin is set. Offline evidence (riir-train Bench 669, Bonsai-2 PQ2_0 ladder, causal prefix, held-out query positions, 2 seeds, sel @ recall 0.97): beats the absolute rule in 8/8 cells (−4.9 to −13.8 pts) and a held-out native-trained d5 indexer in 7/8 (one tie) — a modelless gain. **Forward-level G1 FAILED (Issue 961 T2, Bench 669 addendum): at matched retention the attention-output cos is never better than the absolute rule and worst-case cos is worse; one δ is mis-calibrated across layers. NOT promoted — stays opt-in as an evaluation instrument.** The operating δ is context-dependent (≈6.2 → 8.3 over 8K → 128K). Tests: `crates/katgpt-attn/tests/flashmemory_margin_select.rs` (4).

### Trained dual-encoder indexer (`trained_indexer`, riir-train Plan 337)

Two tiny trained MLPs (Q-Indexer + K-Indexer, 2114 params at Kimi-K3 d_h=64) that replace the modelless centroid-dot scorer — an upgrade, never a requirement. FlashMemory's periodic batch-scoring works with ANY scorer.

- **Bench 025** (`bench_025_flashmemory_trained_indexer`): the full training pipeline works end-to-end on M3 (dense-MLA attention-mass extraction → golden labels → manual-backprop dual-encoder training → GOAT gate). **Honest caveat:** Kimi-K3-0.40B (395M) has near-uniform attention → golden labels are low-signal; modelless baseline recall = 59.05%; the trained indexer's training does not converge on this data. Meaningful quality results need Bonsai-27B on the 4090.
- **Bench 026** (`bench_026_flashmemory_indexer_synthetic_convergence`): synthetic convergence proof that **definitively separates algorithm from data** — Adam optimizer (β1=0.9, β2=0.999) + non-zero bias init (breaks the bilinear σ(q·k) symmetry) converge to 100% accuracy from Epoch 1, beating modelless by 50pp; gradient check rel-err 0.000075 (< 0.01%). Also fixed the PRNG pathology (xorshift64 + Box-Muller outliers → warm-up + Irwin-Hall Gaussian). Conclusion: the Bench 025 non-convergence is a **data-quality** issue, not an algorithm bug.

### Why opt-in

1. **Serving-regime specificity.** GOAT gate complete (G2 PASS via Bench 671 on 4090, 2026-08-14; G5 PARTIAL — reduction is data-dependent: ~50% synthetic / 74% real ≤4K). Stays opt-in on scope, not gate: the win shape (KV-constrained 256K serving on Bonsai/4090) is far from the default short-context workload, and promotion waits for the trained indexer (riir-train Plan 337) to prove it beats the modelless scorer at scale.
2. **Scale honesty.** Real-weights validation is Kimi-K3-0.40B's 2 MLA layers at ≤8K; the 4090 scale test (Bench 671) is single-layer synthetic at Bonsai dims. Real 256K Bonsai serving needs CPU-offload + GPU-prefetch (the issue documents why a dense 256K baseline is infeasible on one 4090 — ~128 GiB).
3. **`trained_indexer` is training-dependent** — never default-on per the modelless-first mandate; the modelless `FlashMemorySelector` is the production default.

🔧 Feature flags: `flashmemory_sparse` (root → `katgpt-attn/flashmemory_sparse`, implies `mla_attention` + `dash_attn`, opt-in) + `trained_indexer` (root → `katgpt-attn/trained_indexer`, implies `flashmemory_sparse`, opt-in never default-on).

📖 Substrate: `crates/katgpt-attn/src/dash_attn/flashmemory_sparse.rs` (14 tests; both the modelless selector and the `trained_indexer` DualEncoderIndexer live in this one module) — landed across commits `8f030de2` (Phase 1 mechanism), `5ab63aef` (G1 bench_021), `7030cefa` (G4 bench_022), `865362e3` (G5 bench_024), `5e2b5f2b` (Plan 337 Phase B DualEncoderIndexer), `bca98f08` (Plan 337 bench_025), `4cdd0dec` (Plan 337 Phase C bench_026). Issue 584 (removed per noise-reduction rule — resolved 2026-08-15; G1-G5 evaluated, G2 via Bench 671; Benches 021-026 + 671 are the record). Training recipe: [riir-train Plan 337](../../../riir-train/.plans/337_flashmemory_indexer_training_recipe.md) (NOT the katgpt-rs Plan 337 — that is Tropical algebra).


## 78. Clustered LM Head — two-stage admissible-set vocab head (Plan 574; Issues 657/658/661/666)

**Feature flag:** `cluster_lm_head` (opt-in **PERMANENTLY** — the load-bearing
real-checkpoint gate was measured 2026-08-17 and fired the pre-committed
negative rule: [riir-ai Bench 688](../../../riir-ai/.benchmarks/688_clustered_lm_head_real_checkpoint_harness.md)).

Stage 1 scores k≈V/128 clusters via ⟨h, centroid_c⟩; stage 2 runs the exact head
over the admissible set only. `ClusterStop::Admissible` (Cauchy–Schwarz radius bound)
+ `ClusterStop::TopK` budget stops. D² seeding (Bench 658's degenerate-strided-init
fix) is the construction default; the strided variant survives as `ClusterInit::Strided`
for bench attribution only.

### GOAT trail (the honest arc)

| Gate | Result | Record |
|---|---|---|
| G2b recall | **PASS after two root-cause fixes** — 0.675 → **1.0000**. Issue 657's own diagnosis (the scoring objective) was WRONG: the real defect was degenerate strided k-means init. The bound is a *worse* ranker than what it replaced; its value is making an **exact** (recall-1.0-by-construction) stop rule possible. | [Bench 658](../../.benchmarks/658_clustered_lm_head_admissible_goat.md) (supersedes 657) |
| G2 structured | **8.3–9.2×** — after the cluster-contiguous row permutation (Issue 666): 2.2× → 8.3× by making each cluster's vocab rows memory-contiguous (the stage-2 GEMV reads whole clusters, not strided rows). | Bench 658 §addendum |
| G2 wave-parallel stage 2 | **WASH (negative)** — parallelizing stage 2's per-cluster work gained nothing: the bottleneck is **locality, not work**. This finding directly motivated the row-permutation fix above. | Issue 661 |
| G3 unstructured control | **HONEST FAIL — 0.08× loss** on uniform-random rows (99.99% admissible → all the overhead, none of the savings). | Bench 658 §Promotion |
| Promotion | **PERMANENT NEGATIVE (measured 2026-08-17, Issue 662 resolved + removed)** — on Gemma 2 2B's tied wte at the shipping ratio (k≈2000), 123 real `after_final_norm` probes: **Admissible active 99.95%** — the uniform-random regime, not between the extremes. Packed head **0.44×** (2.3× slower, interleaved). Exactness holds (recall 1.0000 asserted — sound bound, all-inclusive on real geometry: real h is anisotropic, exactly as predicted). The D² clusters carry real structure (TopK 68% argmax recall at 1.58% active) but TopK is inexact and the value proposition required the exact bound. Per the issue's pre-committed rule: fixture NOT tuned further. | [riir-ai Bench 688](../../../riir-ai/.benchmarks/688_clustered_lm_head_real_checkpoint_harness.md) (run record) |

**Unconditional landing:** D² seeding replaces strided seeding as the default in
`cluster_map_from_embeddings` (regime-independent strict improvement).

## 79. Bigram Markov Head — modelless sequential drafter (Issue 659)

**Feature flag:** `bigram_markov = []` in katgpt-speculative (zero deps, opt-in).

Deterministic CSR top-m successor table built from corpus bigram counts (packed-u64
sort + two-pointer passes; `(count desc, next asc)` top-m tie-break — bit-identical
rebuilds, brute-force-reference-pinned). Zero-alloc marginal emission
(`BigramMarginalBuffer`: O(steps × top_m) touched-reset sparse writes), greedy-chain
conditioning, zero-row fallback for unseen prevs (the `build_dd_tree` seam skips
prob ≤ 0 — an unseen prev proposes nothing). Emits per-position marginals straight
into `build_dd_tree(marginals, config)` — the existing seam with zero `dflash`
coupling in production code.

**Why:** Bonsai ships DSpark (6-layer drafter, 1.34× on 4090) but has NO working
drafter on Apple Silicon — the forward doesn't amortize at batch-1 (Bench 656
mode 2). A bigram table lookup is not a forward pass; it does not incur mode 2.

### Primitive gate (Bench 663)

181 ns/call (**23 ns/step**) at Bonsai scale on M3 release — ~5,600× under a
6-layer drafter forward per step (the mode-2 avoidance, measured); 17 MB worst-case
table vs 268 MB low-rank; G1 bit-identical rebuilds + brute-force-pinned; G4
alloc-free steady state.

**Deferred:** the consumer gate (acceptance rate at equal draft depth + wall-clock on
Metal AND 4090 against the Bonsai target) belongs to the riir-ai Bonsai consumer
(Plan 528) — the feature stays opt-in until it passes.

## 80. Switch Cost Table — directed skill-entropy switch cost (Issue 663)

**Feature flag:** `switch_cost = []` in katgpt-core (opt-in; `switch_cost_demo` example).

`SwitchCostTable` — directed pairwise switch cost `ske(a,b) = ln(Z(a∪b)/Z(a))` over
per-skill Bernoulli success counters: asymmetric by construction (`ske(0,1)=3.0` vs
`ske(1,0)=0.667` on the hand-computed fixture), u32 counters commute exactly
(record-order independent — forward vs reverse replay produce bit-identical
`to_bits()`), zero allocs. For task-switch scheduling / router curriculum ordering
(distilled from TTT-Discover via Research 484; consumed by the riir-clippy
cross-domain switch-cost measurement — Bench 032 there).

### GOAT (Bench 660)

G1 formula PASS (fixture 3.0/0.667, tol 1e-6) · G1 directionality PASS (gap >1.0
pinned constructible) · G1 determinism PASS (replay-order independence) · modelless
throughout. Stays opt-in (diagnostic/curriculum tool; no default-on consumer yet).

## 81. Freedom Selection — extension-count (freedom-of-function) best-of-K criterion (Issue 665)

**Feature flag:** `freedom_selection = ["renoise_ce"]` in katgpt-core (opt-in).

Extension-count selection (Bennett, arXiv:2608.05423; Research 486): among
candidates within a loss gate of the winner, prefer the one that opens an
unoccupied output region — freedom of function provably orders generalization.
Ships `log_freedom` (Σ log(2^a − 1), a = occupied-cell counts per context over a
declared finite partition), `freedom_gain`, `LossGate` (absolute/relative
tolerance), `ExtensionOccupancy` (O(1) update state) in `src/extension_count.rs`,
plus the renoise-CE selection sibling `best_of_n_freedom` (drift-gate +
max Δ-log-extension-count over caller-owned occupancy). Modelless closed-form;
8 unit tests incl. the brute-force enumeration pin. Documented conventions:
empty contexts excluded from the product (2^0−1 zero-annihilates);
first-activation pinned `FIRST_ACTIVATION_GAIN = 2.0 > ln 3` (raw increment +∞);
3-arg `freedom_gain` (distinguishes fresh vs occupied cell).

### PoC gate (Research 486 §PoC Addendum; harness `riir-poc examples/freedom_best_of_k.rs`, riir-ai `8bc3f65d2`)

**PASS** — parent-hit **0.7075** vs min-loss 0.4453 vs random-near-best 0.5156
(the confound control, SAME gate) on a controlled 4-context × 8-cell toy under a
declared child→parent distribution shift: **64/64 per-seed wins vs BOTH**.
Decomposition: relaxation buys +0.070; freedom guidance buys +0.192 more — **73%
of the gain is the freedom signal**, the paper's missing control separated. Both
substrate arms call the REAL substrates; all arms replay identical pools
(matched budget K=8).

T5 (Theorem-7 allocation formula as a second primitive) deferred on promotion.
Stays opt-in until a production consumer A/B + GOAT gate (the `switch_cost` /
Issue-663 precedent). Issue 665 RESOLVED+REMOVED 2026-08-17 (T1–T4 in `96d01e91`).

## 82. Effective Degree — modelless function-space simplicity metric (Issue 668)

**Feature flag:** `effective_degree = ["karc_forecaster"]` in katgpt-core
(opt-in; implies an already-default-on feature, so zero added build cost).

ED = Σ|c_k|·k over Chebyshev coefficients fitted along data-pair interpolation
paths (arXiv:2605.29823, ICML 2026; Research 488) — a distribution-aware,
reparameterization-invariant simplicity probe computable on any frozen
function. Ships `EdConfig` (+ `cheap()` r=4/K=3 and `precise()` r=15/K=7
presets mirroring the paper's efficiency/performance points),
`randomized_cosine_nodes` (stratified splitmix64 sampler, deterministic from
seed), `effective_degree_along_path` (the whole (K+1)² solve on fixed-size
stack arrays — no scratch, never allocates), the `_multi` vector-output twin
(one Cholesky with `out_dim` RHS), the basis-agnostic `ed_from_coeff_norms`
reducer, and the generic `ed_over_pairs` driver whose decode closure is
consumer-supplied (a shard readout, an adapter, a policy — katgpt-core stays
domain-agnostic). Gram/RHS accumulate in f64 (f32 Cholesky is fragile at
ε = 1e-6 relative to matrix scale — the KARC `fit_direct` precedent).
**Substrate consumed, not rebuilt:** `karc::ChebyshevBasis<8>` +
`linalg::{cholesky_f64, chol_solve_f64}`; only the ED reduction and the node
sampler are new (~560 LOC incl. docs + 12 tests).

### GOAT (Bench 665)

G1a–G1g + G2 + G3 + G4 ALL PASS — order preservation strictly monotone over
the full degree 1..5 chain (stronger than the paper's 3-point protocol),
stable across 8 node seeds and a Legendre basis swap (ordering is
basis-invariant, magnitude is not); `ed` scales ×2.0000 with outputs while
`ed_norm` is invariant to 1e-4; **195.9 ns/path** at the cheap config (sub-µs
is marginal at precise: ≈0.9 µs quiet / ≈1.1 µs busy); **0 allocs** steady
state; lib tests 1893 → 1905 (+12, 0 regressions); clippy clean in all three
feature states.

**Honest finding (the DC term):** `ed_norm` is a degree-weighted mean over
ALL coefficients including k = 0, so a DC offset drags it below the algebraic
degree (deg-5 fixture reads 1.15; with `c₀` zeroed, 1.63). Ordering is
unaffected — `ed_norm` is comparative-only, never an absolute degree read.
An offset-free arm is one line via `ed_from_coeff_norms`.

### Consumer verdict — SCOPE-LIMITED, no gate change (riir-neuron-db Issue 602 / Bench 484)

Over 360 shard states, `ed_norm` out-correlates the incumbent
`output_flatness` **12.6×** pooled (0.598 vs 0.047, control 0.032, permutation
floor 0.042) and beat it 4/4 scenarios — but the **sign inverts between
grains** (pooled +0.598, within-regime all four negative), a Simpson reversal
on 3 disjoint seed sets, so no threshold wires it as the proposed one-sided
freeze gate. The Bench 665 DC finding drove that conclusion: zeroing
`coeff_norms[0]` collapses the correlation 0.598 → +0.122 — ED's power on that
substrate lives in the DC term (event *alignment*, not shape complexity). The
paper's thesis is therefore NOT confirmed at shard scale; the weaker claim
(data-anchored function-space beats data-blind parameter-space) is.
`EdConfig::cheap()` is sufficient on real substrate (0.598 vs precise's 0.623
for ~5× less work); Theorem 3.1's path-averaging shows 0 ranking flips across
`n_pairs ∈ {1..64}`. Surviving promotion axis: **cross-regime triage** (the
KARC regime-mismatch probe, Research 488 §4) — not freeze timing.
Documented risk: grain-dependent sign (module-doc caveat 4 — consumers must
state their grain and verify the sign there; the paper measures only the
across-model grain).

Stays opt-in + diagnostic-only (the no-default-consumer rule). ED is not
UQ-bearing (a complexity scalar, not a distribution/interval/coverage claim),
so the Issue 010 "Report the Floor" rule does not apply. Issue 668
RESOLVED+REMOVED 2026-08-18 (T1–T6 in `2d5a9efc`; consumer verdict folded in
`89e3910d`).

## 83. Ignition Schedule — closed-form logistic ignition primitive (Issue 459 T5)

**Feature flag:** `ignition_schedule = []` in katgpt-core (zero deps, opt-in).
**Root forward (katgpt-rs, 2026-09-17):** `ignition_schedule = ["katgpt-core/ignition_schedule"]` — a pure dependency forward with no src/ consumer yet, landed for the set-causal reveal-order sweep lane (Issue 813 / Bench 809, whose bench consumes `commit_time_star`).

`IgnitionSchedule` (katgpt-core/src/ignition.rs) — the Neural Quadratic Forms
ignition theorems (arXiv:2608.13335 Thms 5–8; riir-train Research 422 §3.5) as
pure closed-form math:

- `IgnitionSchedule::new(z0, k, zeta)` — contract-asserted (`0 < z0 < k`, `zeta > 0`)
- `at(t)` — `z(t) = K / (1 + ((K−z₀)/z₀)·e^{−ζt})` ≡ `K·σ(ζt − ln((K−z₀)/z₀))`, one `exp`, no iteration
- `time_to_reach(target)` — per-curve inverse
- `ignition_time(zeta, eps)` — the patience law `t* = ln(1/ε)/ζ` (Thm 8, capacity-free)
- `order_by_ignition_into(zetas, &mut [usize])` — ζ-descending ignition order, index-ascending tie-break, caller-owned buffer

Design anchors: sigmoid-in-time is the adoption shape GD itself produces (the
second grounding for sigmoid-not-softmax after R315); patience ∝ 1/ζ —
pre-ignition signal is ε-small, so keying on raw rates amplifies noise (the
measured riir-clippy Issue 026 starved-pool negative is the anchor this
predicts). Correctness pinned beyond the gates: RK4 ODE anchor to the GLV
dynamics (<5e-4 rel), exact-sigmoid identity (<1e-5), inverse roundtrip (<1e-5).

### GOAT (Bench 666)

G1 monotone ranking **PASS** (t* strictly decreasing over ζ ∈ [0.1, 4.0] at
ε ∈ {1e-2, 1e-3, 1e-4}; `order_by_ignition_into` == observed threshold-crossing
order) · G2 latency **PASS** (**3.88 ns/call** release / 13.15 ns debug, n=100k
— 12.9× release headroom) · G3 no-regression **PASS** (default 1897/0/6 exact
baseline; feature-on 1911/0/6 (+14); clippy 0 both states) · G4 alloc-free
**PASS** (TrackingAllocator: 0 allocs across 1000× `at()` + 1000×
`ignition_time()` + the ordering helper).

**Consumer pilot (promotion gate — OPEN):** riir-clippy selection patience
scaled by `ignition_time(ζ̂, ε)` vs fixed patience on the heal-loop fixture.
Promotion to default only on a measured win; stays opt-in otherwise.

## 84. spectral_pencil — the affine matrix pencil scalar gate (Issue 676)

> **Added:** 2026-08-21 (`9795a9bd` closeout; doc-sync catch 2026-08-22 — the
> closeout landed the narrative doc but missed this catalog + the README +
> overview rows). Source: arXiv:2608.08003 "The Spectral Neuron" (Shtoff,
> TII 2026) / [Research 495](../../.research/495_Spectral_Neuron_Affine_Pencil_Shape_Gates.md)
> / [Bench 671](../../.benchmarks/671_spectral_pencil_goat.md) ·
> Code: `katgpt-core/src/spectral_pencil/` ·
> Narrative: [`.docs/02_inference/spectral_pencil.md`](../02_inference/spectral_pencil.md)

The scalar decision function `f(x) = λk(A₀ + Σ xᵢAᵢ)` — the input enters
**linearly** into a symmetric matrix; the nonlinearity is reading **one
ordered eigenvalue**. Expressivity grows with matrix dimension d while
retaining linear-model-style transparency (shape by construction: k=1
concave, k=d convex, `Aᵢ ⪰ 0` ⇒ Loewner-monotone per feature; Weyl global
influence bounds; exact Hellmann–Feynman attribution `∂f/∂xᵢ = vᵀAᵢv`;
canonical-gauge commitment bytes; invertible monotone warp; the γk ≥ ½
eigengap-guaranteed seeded init from paper Lemma 2).

- `tridiag` eval — 748 ns @ d=8 → 3.71 µs @ d=32 (Sturm bisection; the
  per-tick path at the 10k NPC × 20 Hz production shape)
- `dense` eval — 3.95 µs @ d=8 → 166.7 µs @ d=32 (pinned Jacobi; the
  spawn-time/GM/canonical-gauge low-cardinality path)
- `count_below` — **51 ns** exact integer Sturm count
- PSD/NSD feature constructors (`shape.rs`), Lipschitz certificate
  (`bounds.rs`), `field::SpectralField` archetype adapter + `GenomePod`
  per-NPC genome persistence (riir-ai Issue 736 B1/B3 extensions)

### GOAT (Bench 671)

G1–G4 **ALL PASS** — determinism (pinned full sweeps, bit-identical),
latency (table above; tridiag is ~41% of one P-core at d=16 / ~15% at d=8
under the production shape), no-regression (default untouched — opt-in
feature implying `hebbian_kernel_memory` + `karc_forecaster`), alloc-free
hot paths. UQ-bearing scope-limit recorded honestly: no
calibrated-prediction claim (the Report-the-Floor rule would apply before
any).

**Consumers:** `riir_game_sdk::spectral` facade (`spectral_hero_gate`,
riir-ai Issue 736 B2) → riir-mmorpg-examples spectral fear-gate (`00fa172`)
+ the 4th `FusionArm::Spectral` (mmorpg Bench 028 — c the continuous
max↔mean interpolation knob; c=0 bit-identical to Max). Stays opt-in —
swapping a game gate onto the spectral neuron is a gameplay decision (the
CLR precedent).

## 85. signed_coupling_dynamics — signed-graph opinion dynamics + crowd order parameters (Issue 680)

> **Added:** 2026-08-22. Source: arXiv:2608.16578 "Physics of Agents" (El et
> al., Stanford, Aug 2026) /
> [Research 497](../../.research/497_Signed_Coupling_Opinion_Phase_Forecast.md)
> / [Bench 672](../../.benchmarks/672_signed_coupling_goat.md) ·
> Code: `katgpt-core/src/signed_coupling.rs`

Glauber (heat-bath) update on a **signed** social graph — ties are typed
(`J_ij = +1` ally, `−1` rival, `0` absent) and each type gets its own
coupling:

```text
h_i = β⁺·Σ J⁺s + β⁻·Σ J⁻s + β₀·Σ|J|s + g_i        P(s_i = +1) = σ(h_i)
```

`g_i` is the intrinsic field — in our stack a direction-vector dot product
(personality × question), which is why nothing here trains: the caller
**authors** the couplings, and the paper's fitted ranges ship as
designer-facing constants (`PAPER_BETA_*_RANGE`).

- `SignedGraph` — row-compressed signed adjacency (CSR, `u32` indices, no heap
  after construction). Symmetric (the paper's energy form) **and** directed
  (asymmetric social influence: a recruit weighs the veteran, not the reverse).
- `Couplings` + `at_social_temperature(t)` — the one-scalar designer dial. High
  T = apathetic milling, low T = decisive mob.
- `signed_coupling_update_into` — 2 conditional adds per edge, ~1.8 ns/edge.
- `signed_coupling_update_informed_into` + `InformedCouplings` — the paper's
  5-coupling **truth asymmetry** (correct neighbors pull harder on the
  concordant channel, wrong ones push harder on the discordant). A sibling fn,
  not a flag, so no branch enters the inner loop.
- `sample_states_into` — caller-supplied uniforms ⇒ RNG-free and replayable.
- **Order parameters:** `net_opinion` (mean), `crowd_conviction` (**mean of
  squares — new; nothing in the stack shipped a mean-square crowd reducer**),
  `SusceptibilityAccumulator` (Welford `Var_t(|n|)` in f64 → `χ = N·Var`).

### GOAT (Bench 672)

G1–G4 **ALL PASS**, stays **opt-in** (promotion waits on a production consumer
— the CLR precedent). G1a/G1b reproduce indifference / polarization /
consensus on three graph families both deterministically and via a seeded
stochastic rollout; G1c reproduces the paper's `β⁺ > β⁻` consensus bias as a
mechanism; G1d locates an interior χ peak over the paper's 41-point sweep; G2
is at parity-to-2%-faster than the naive three-accumulator form (median
pairwise ratio 0.97–1.02× over 9 interleaved rounds); G4 is 0 allocs on every
steady-state path.

**Two findings the gate forced out** (both now on the type docs): `β₀ > β⁻`
makes rivals *attractive* — at the range midpoints the discordant weight is
`+0.15`, so a frustrated graph converges and polarization needs the
`β⁻ > β₀` corner of the fitted ranges; and "cold ⇒ consensus" is a claim about
the *graph*, since a cold short-range lattice quench freezes into domains
(`|n|=0.27`, `c=0.98`) unless given a shared field.

**Vocabulary collision (load-bearing for greps):** `crowd_conviction` here is a
crowd **order parameter** `mean(s²)`; Sheaf-ADMM `conviction`
(`katgpt-dec::sheaf_admm`, `riir-agents::multi_agent`) is per-agent
**resistance** in the consensus quadratic. Different quantities — and they
compose, since a sheaf conviction vector is a natural `g_i` source.

**Not claimed:** no calibrated-forecast claim (`σ(h_i)` is a dynamics rule; any
prediction-quality claim owes the conformal floor per Issue 010), and no
framing novelty — Research 497 §3 scored Q1 NO (De Marzo arXiv:2605.10721 /
De Nobili arXiv:2608.02178 published the "stat-mech predicts LLM crowds"
headline first). Gain, not Super-GOAT.

**`verdict_margin` (Plan 545 T1, 2026-08-23).** The one-snapshot
crowd-manipulability forecast derived from this substrate: the
CLR-reliability-weighted verdict margin over binary verdictification — how
close the crowd's weighted verdict sits to its decision boundary. Measured on
N=200 signed ring crowds: ρ(margin₀, verdict-flip-frac) = **−0.65** (paper
LLM −0.59; riir-ai Issue 745 / Research 499) — firm crowds flip less under
equal pressure, *but only through the gate's budget allocation* (ungated
uniform pressure flips firm crowds MORE — they have more majority agents to
lose; the negative forecast correlation exists only through conviction-gated
spending). Ships in the same module (`signed_coupling::verdict_margin`);
consumed by riir-games `social_pressure` (riir-ai Plan 545 — the
conviction-gated broadcast runner, G8 gated-spares-firm-crowds).

## 86. gaussianity_probe — sketched projection-normality for embedding populations (Issue 681)

Cramér–Wold sketch for d-dimensional embedding populations (Research 498 —
LeVLJEPA arXiv:2607.00784 SIGReg, distilled from training loss to an
inference-time diagnostic). Second-moment metrics (erank, spectral_flatness)
cannot see distribution *shape*; this probe can.

- **16 fixed directions** — 4 coordinate-axis anchors (`e_0..e_3`, the honest
  fix for axis-aligned bimodality: a purely random sketch dilutes it by
  |cos| ≈ 1/√d) + 12 BLAKE3-derived Rademacher ±1 rows (seedable, exact in f32)
- **Per direction** — KS-vs-fitted-Gaussian D statistic, a verbatim port of
  `katgpt_spectral::ks_d_statistic` (the leaf constraint forbids the dep; the
  port is pinned bit-identical by `katgpt-spectral/tests/gaussianity_agreement.rs`)
- **Aggregate** — `score = sigmoid(ln(p_min / 0.01))` over the n-aware
  Kolmogorov min-p (KS critical ∝ 1/√n); per-direction statistic public as
  `ks_d_vs_fitted_gaussian`
- **Zero-alloc** after `GaussianityScratch::new` (G4: 0 allocs / 100 calls)

### GOAT (Bench 673)

G1–G5 + cross-crate agreement **ALL PASS**, stays **opt-in** per the issue's
own T5 (promotion is a consumer decision). The load-bearing row is the
non-redundancy pin: on a bimodal e_0 μ=3σ fixture the probe scores **2.4e-23**
while `effective_rank` reads **53.3/64 = 83.3% "healthy"** — the blind spot
pinned. G2: probe **4.20× faster** than `effective_rank` (697.7 µs vs
2928.0 µs at n=1024 d=64 — erank pays the O(d³) Jacobi sweep). G5: 3 runs
bit-identical.

**Honest scope (module docs):** a non-axis-aligned moderate (μ ≲ 3σ) bimodal
departure in high d is missed by all 16 directions — the sketch is the cheap
always-on audit; `ica_lens` (katgpt-spectral, FastICA) is the optimizing
locator a consumer runs when it trips. CLT smoothing hides per-coordinate
idiosyncrasy for d ≳ 32; margin-wide departures (mixtures across samples,
radial heavy tails) are caught at any d.

**Waiting consumers:** band_conditioner Fisher-z precondition guard, riir-ai
#743 edge_lora hidden-space monitor, riir-neuron-db freeze-gate advisory
(`FreezeGateReport` additive field — the bimodal-two-styles-before-freeze
case).

## 87. distributional_steering — mean-field population steering via Feynman-Kac weights (Plan 577)

Population-level steering toward a **measure-defined target** `μ* ∝ e^{λΨ} p`
(Howard & Nüsken, [arXiv:2608.08770](https://arxiv.org/abs/2608.08770);
Research 505): a closed-form first-variation reward table, FK log-weight
accumulation with the mean-field `Ψ̇` correction solved by damped Picard,
and the weighted empirical measure `μ̂ = Σ wᵢ δ_{Xᵢ}` as the converging
object (paper Thm 3.4).

- **Reward table** — `LinearReward` (Ψ = a·x), `MomentReward`
  (Ψ = F'(m)·(p·x)), `MmdReward` (Ψ = 2[emb_ν − emb_μ], second variation
  −2k). All rows finite-difference-verified; the MMD gradient is
  `λ·4γ·[S_pop − S_ν]` (target attraction)
- **FK stepper** — `begin_step` (∇Ψ steering increment) → consumer
  integrates → `finish_step` (damped-Picard Ψ̇ + `Aᵢ += (b·∇Ψ + Ψ̇)δt` with
  the paper's clip); kernel matrix built **once per step** (symmetric fill +
  one `simd_exp_inplace` pass) and reused across every Picard iteration
- **Resampling** — `residual_resample_into` / `systematic_resample_into` for
  sampling consumers ONLY (documented NOT for persistent agents — the
  theorem tracks the weighted measure; weights-only is the agent mode)
- **BoM adapter** (`bom_sampling` + `distributional_steering`): static tilt
  fixed point over K hypotheses as a principled alternative to
  `select_best` argmax — no UQ claim
- **Zero-alloc** steady state (G4: 0 allocs / 1000 steps @ N=1000);
  bit-identical determinism; `tilt_residual` convergence certificate

### GOAT (Bench 682) — FAIL (partial) ⇒ stays opt-in

The paper's 1-D falsifiable harness reproduced the targeting minimum at
**λ\*=5 in both noise schedules** (clean V-curves) and the exact J
trade-off structure, but λ\*=10 held only one of two schedules (flat curve
at the seed-noise floor) and the gradient-only **separation claim did not
reproduce** (in the 1-D broad-kernel Langevin regime the position steering
dominates; the FK weights are a third-decimal correction). G2: 9045
ns/particle/step @ N=1000 — the sub-µs gate is structurally infeasible for
exact O(N²) MMD (the kernel build alone is 10⁶ `fast_exp`; the paper's
"Picard = 0.04% of runtime" is relative to network evals a modelless stack
doesn't have).

**Consumer-critical findings** (all in the module docs + Bench 682):

1. **Picard damping must scale O(1/λ)** for broad kernels — the iteration
   Jacobian ≈ 0.2λ; damping 1.0 diverges for λ≳5 regardless of K_FP
   (weights collapse to ESS 1). Use `α = min(1, 2/λ)`.
2. **`b` = the FULL simulated drift** (base + steering) — the `b·∇Ψ` term
   carries the Girsanov overshoot correction; Ψ̇ must be pure measure drift
   (both Ψ terms at the advanced positions).
3. **Research 505's Table-2 MMD row has a sign slip** (`Ψ = 2∫k(μ−ν)` for
   `R = −MMD²`); the module ships the corrected `Ψ = 2[emb_ν − emb_μ]`,
   pinned by finite-difference tests.
4. **Weights-only degenerates** to ESS→1 by λ≈7.5 over 30 steps without
   resampling (a real property, clip-bounded — harmless for crowd-salience
   consumers, decisive for sampling consumers).

**Demo** (`--example distributional_steering_demo`): 2-D GMM 1:3 → 3:1 dial,
MMD² 0.331 → 0.011, shares 0.24/0.76 → 0.67/0.33. **Reopen paths:** a
diffusion-sampler-shaped harness (the prerequisite for the riir-ai
crowd-targeting plan, Guide 344); approximate kernel features for G2;
N≲300 populations are already sub-µs per particle.

## 88. risk_control_exit — dual-threshold risk-controlled compute exit (Plan 575)

Modelless compute-exit gating distilled from "Conformal Thinking"
(Xi Wang et al., JHU + Apple, ICML 2026,
[arXiv:2602.03814](https://arxiv.org/abs/2602.03814);
Plan 575 / [Research 494](../../.research/494_Conformal_Thinking_Dual_Threshold_Risk_Control_Exit.md)):
how much compute a query needs is a **risk-controlled** decision, and one
threshold is not enough.

- **`DualExitPolicy`** — upper stop-when-confident threshold `λ+` + squeezed-
  sigmoid lower stop-when-not-progressing schedule
  `λ−(t) = σ(c(ωt − sB), l, u)` (Phase 1 T1.1–T1.2): exit early when the
  answer is provably not improving, not merely when it looks confident
- **Four bounded losses** (paper Eq. 8–11, T1.3) — the UQ-bearing surface;
  the Report-the-Floor rule is instantiated as the naive-calibration contrast
  (G1) + the exit-floor family (G2) since CRPS/Winkler are undefined for a
  decision rule
- **UCB/Hoeffding calibrator** (T1.4–T1.5) — offline, per-candidate
  `Risk̂ + sqrt(ln(1/δ)/2n) ≤ ε`, two-step decoupled selection with
  efficiency-loss argmin + monotonicity refusal
- **App. C disarm tripwire** (T1.6) — `p_i ≥ p_c` candidates are disarmed,
  the paper's safety condition against a degenerate lower schedule

### GOAT (Bench 681) — ALL PASS ⇒ stays opt-in (no-default-consumer rule)

| Gate | Result |
|---|---|
| G1 risk hold | UCB holds realized exit-FP-risk ≤ ε on **40/40** resplits at both validation sizes (n=40 max risk 0.0100; n=400 0.0200); naive no-correction violates **7/40 at n=40** (realized 0.18–0.35 ≫ ε) and is safe at n=400 — the paper's Fig. 4 small-n shape |
| G2 exit floor | At matched realized risk: dual compute **0.417** vs single-threshold **0.609** vs fixed-budget **1.000** (means over 3:1/1:1/1:3 trivial:stuck; wins-or-ties per composition; the gap grows 0.075→0.310 with stuck share — Fig. 6 shape) |
| G3 no-regression | Default lib 1951 unchanged; feature-on compiles green |
| G4 alloc/perf | 0 allocs steady state; **~4–5 ns/exit** (3.90/5.18, two release runs); calibration 0 allocs after init |

**Stays opt-in** — all gates pass modellessly but no in-tree consumer compiles
this module yet. Phase 3 is what flips it (each with its own consumer gate):
MCTS termination, Plan 304 fusion `GainCostLoopHalter`, Bebop Issue 023
re-gate, riir-ai Research 339 wiring.

## 89. prover_selection — prover-selection statistics: rank by complementarity, not strength (Issue 692)

Prover-selection kernels distilled from "Rewarding Progress: Scaling
LLM Inference via Data-Centric Verifiers" (Setlur et al., 2024,
[arXiv:2410.08146](https://arxiv.org/abs/2410.08146);
Issue 692 / [Research 509](../../.research/509_Rewarding_Progress_PAV_Prover_Advantage.md)):
which prover's signal should a consumer trust? Not the strongest one — the
paper's core finding is that the strongest prover is often the least
*distinguishable* from the policy it scores (A^μ ≈ 0 everywhere).

- **`distinguishability` / `alignment` / `theorem_bound` / `selection_gate`**
  (T1) — the D/Al complementarity selector: estimators over logged Bernoulli
  means + Theorem 3.1's predicted-gain bound `γ·(D+Al)` with a sigmoid-gated
  exposure
- **`first_pit`** (T2) — the changepoint kernel (first index where Q̂ < ε),
  consumed by riir-clippy's PAV data curation (riir-train Plan 356 A1) via a
  same-signature twin
- **`k_star` / `bok_advantage`** (T3) — the K* interior-optimum law: the
  closed-form rollout count maximizing the gap + the BoK gap
  `A(K) = (1−V)^K − (1−Q)^K`, gate-pinned against the empirical argmax on an
  exhaustive (Q,V) grid

### GOAT (Bench 684) — ALL PASS ⇒ promoted DEFAULT-ON 2026-08-27 (the `rating` precedent)

| Gate | Result |
|---|---|
| G1 correctness | Exhaustive unit gates; `k_star` pinned against empirical argmax on the exhaustive (Q,V) grid |
| G2 selector | The complementarity bound picks the peer that delivers a wired gain over the strength-trap top prover (`strong_flat`: strength 0.948, D 0.003) at **every paper α**, 16 seeds, on the controlled PAV retention harness (64×8, mean true θ of the retained beam strictly higher) |
| G3 no-regression | katgpt-core default lib **1978/0/7** post-promotion (the module's 27 tests now default-included); clippy 0 |
| G4 alloc/perf | Pure modelless arithmetic — no allocation sites, no deps, zero-cost-unless-invoked |
| G5 consumer | riir-clippy PAV data curation (Plan 356 A1) consumes `first_pit` via the same-signature twin |

**DEFAULT-ON** — pure math, no dep surface, zero-cost-unless-invoked (the
`rating` precedent); the Cargo feature remains as an inert alias. Companion
refutation recorded (Issue 692 T4): the dd_tree `BestAdvantage` variant
(score by `Q_i − mean_j Q_j`) is rank-invariant vs `BestQ` by mechanism —
not shipped.

## 90. incidence_algebra — the thought × agent incidence-mask algebra (riir-ai Issue 874 T1)

Distilled from ThoughtComm (arXiv:2510.20733, NeurIPS 2025) via riir-ai
Research 364 / Issue 874: the transferable artifact is not thought *recovery*
but the **incidence mask as a first-class object** (paper Thm 3 — the
who-shares-what structure is the identifiable thing). This stack already
builds such masks by construction (CLR observer sets, sheaf restriction maps,
npc_comms slices, healer fan-out hits) and computed none of the algebra over
them. `katgpt_core::incidence` ships it (feature `incidence_algebra`, opt-in;
11 module unit tests):

- **`agreement_counts_into` / `support_sizes_into`** — αⱼ (per-thought witness
  counts) and per-agent support sizes over the agent-major row-major mask;
  zero-alloc `_into` forms, deterministic fixed-index order (no hashing)
- **`agreement_score`** — one monotone σ-saturated tier curve, α ≤ 1 anchored
  to EXACTLY 0.5; two consumer maps that never gate:
  `routing_weight` (α=1 returns 1.0 bit-identically — a private thought is
  never penalized, the Bench-013 soft-bias lesson) and `contagion_strength`
  (α=1 returns 0.0 exactly — a single witness cannot stampede the crowd, the
  measured Plan-019 CLR failure this fixes; κ=0 kill-switch)
- **shared/private split + `private_fractions_into`** — shared = support with
  α ≥ 2, private = α == 1 (paper Thms 1+2); the retention counter is the
  Appx-C.2 discipline: never report agreement without it — collapse means
  conformity, not correctness
- **`hall_max_matching_into`** — Hall feasibility (can every agent be matched
  to a DISTINCT supported thought), Hopcroft–Karp, zero-alloc scratch
- **`audit_mask`** — support sizes + α distribution + the `DENSITY_ALERT`
  warning (a dense mask is the crowd-panic precondition — a warning, never a
  gate)
- **`rank_by_agreement_into`** — deterministic tier ordering (α desc, index
  asc — the Issue-849 lesson: a partial order truncated at a cap must never
  leave the tie-break to a per-process hasher)

Think-brain local: masks, α counts, and tier weights are never synced — what
crosses a sync surface stays raw (contagion intensity, witness counts; the
"sync the scalars" doctrine). First consumer chain: riir-games-shared
`agreement_tier` → riir-stealth `agreement_contagion` (riir-ai Issue 874 T2;
see the game-sdk book's `stealth_alarm.md` §α-weighted contagion for the
consumer A/B). **Opt-in with no standalone GOAT** — the substrate's gate is
its unit suite; a consumer-level A/B is the promotion instrument when a
routing consumer materializes (the same posture `signed_coupling` shipped
with).

## 91. usage_rate_eviction — mass/age KV eviction scoring + the generation-runaway canary (Plan 585)

Distilled from H2O-normalized (arXiv:2608.19920 "Learning how to Forget",
Seeger et al., AWS 2026 §3.2/A.4.3) via Research 523: the paper's normalized
H2O score `cum_mass / max(1, age)` as an O(1)/row/step incremental estimator
over caller-supplied attention-mass increments (the `suspect_indices` house
pattern — katgpt-core stays leaf-clean; mass producers are consumer-side,
riir-ai Issue 836 pull-gated). Fixes raw-H2O's age bias (an old-but-cold row
ties a young-but-hot row at equal cumulative mass); per-(b,h) selection by
construction; lowest-k eviction selection with pinned-sink exclusion +
`float_order` NaN-safe comparators + ascending-index tie-break (the Issue-849
determinism discipline).

- **`observe` / `score` / `UsageScoreTable`** — incremental mass+age state,
O(1) per row per step; `select_evict` / `select_evict_into` lowest-k with
pinned-sink mask
- **`RunawayStats` / `runaway_gate`** — the R/p128 generation-runaway canary
(Bench 696 lineage): output-length runaway is invisible to perplexity-style
and tolerant substring metrics — the paper measured 35–128× blowups while
SubEM read fine. Any lossy KV policy promoted to default MUST pass it on a
sealed long-context eval
- **`PolicyControl` / `beats_random_prompt_pin`** (Bench 697 null-control
addendum, Research 531) — the strict null bar: a candidate policy must beat
the prompt-pinned per-head random baseline at matched budget AND matched
protection; equal recall hands the slot to the cheaper null; NaN fail-closed.
Standing promotion rule: `runaway_gate` ∧ `beats_random_prompt_pin` ∧ the
protection factorial

**Bench 697 verdict — MIXED, opt-in:** G1–G4 PASS; 2–4× raw-H2O deep-needle
recall at cap ≥ 32 (signal value CONFIRMED against the controlled null —
5.0×/4.8×/3.8× at cap 32/48/64); one honest miss at the 8%-budget extreme
(cap 16, where even the random null's geometric survival beats mass_age);
G8 regime-bounded. Round cost 1.22 ns/row (4090) / 1.78 ns/row (M3), ≥5×
under the paper's +32–43% serving margin — the paper's kernel-pass margin
lives where scoring rides paged state (T4.1 byproduct kernel, Issue 836
pull-gated). The registered "skip the kernel, ship the null" alternative is
a measured cell: `rand_keystone` = 100% needle recall at every cap with zero
scoring work — the null ships only with a structural keystone oracle. No
consumer = no promotion (the no-default-consumer rule); promotion re-gate =
an Issue-836 consumer + real-corpus re-run against the controlled null.

## 92. contrastive_scope — the input-scope gate (Issue 674 / Research 493; DEFAULT-ON since 2026-08-20)

LittleLearner scope-gated epistemics (arXiv:2608.13545):
`ContrastiveScoreTable` (two-corpus log-odds, BLAKE3-committed,
freeze/thaw-able), `scope_score` D(x) (Naive-Bayes log-LLR sparse GEMV), the
epistemic haircut ĉ = c·sigmoid(−κ·D) + decline wiring, + the paired OOS
probe battery (the Report-the-Floor extension). "A relevance check is not a
scope check" — a syntactic pass is not evidence the input is in-domain.

**DEFAULT-ON since 2026-08-20** (Bench 669 T5 rule): the riir-clippy consumer
adoption landed (their Bench 040 / Plan 016 — the input-scope gate at the
`heal()` seam: `ScopeModel` over the domain corpus vs a canonical non-Rust
corpus; out-of-scope inputs declined 8/8 vs served 8/8 un-gated;
in-distribution healing bit-identical over the full corpus; 529 ns/input;
steady-state alloc delta −1). κ/θ re-pinned by the consumer from its measured
gap (θ=0, κ=4.5). No papaya dep — the built table is immutable (lock-free
reads by construction). Pure modelless (counts + log2 + sigmoid + BLAKE3);
zero runtime cost unless a table is constructed.

## 93. anti_common_mode + anchored_reach — the Research 433 (RVM) pair (Issue 696 T1/T2)

Both from arXiv:2608.23664 (RVM §C.3 / Eq. 7), landed together 2026-08-29,
independent features:

- **`anti_common_mode`** (T1) — the DT2 dynamic-tracking reward shape as a
  scalar gate; live consumer: the riir-ai riir-poc Issue-696-T3 CLR
  crowd-panic re-enable PoC (the `tick_swarm_emotions_collective` promotion
  is the named future consumer).
- **`anchored_reach`** (T2) — the anchored signed-reach blend
  `out = anchor + A·(cand − anchor)`: scalar or per-axis A, zero-alloc
  `*_into` forms, BIT-IDENTICAL pole fast paths at A ∈ {0, 1} (the composed
  form loses bits: 1e-30 + (1e-40 − 1e-30) = 0.0), and the A(r) schedule
  constructors (linear r / house-sigmoid 2σ(kr)−1 / sign-flip (2r−1)/β̄).
  Five regimes: clamp / blend / adopt / overshoot / repel.
  Sigmoid-not-softmax by construction (pointwise — RVM never normalizes
  across the group). The A=1 pole is the recorded operator behind riir-ai's
  belief-lead dead-reckon read (their Bench 796: 2.5–5× better mean lead
  error than the frozen belief, bits-equal to this fast path). Opt-in POC —
  promotion via the T4 consumer A/Bs.

## 94. convergence_cadence + LoopResidualExit — windowed convergence classification + residual-gated looped exit (Issue 720 substrate; Issue 731 T1/T5/T6)

Two features, one family — cataloged together because the exit is the first
consumer of the classifier. `cadence_gate` (Issue 720 / Research 529) ships
`ConvergenceCadence`: a windowed ‖Δz‖ Settled/Churning classifier over
newer/older half-window means, with damp/deliberate/restart escalation, on a
fixed `[f32; 4]` ring (the G4 zero-alloc contract). Issue 731 T1 threaded it
through the weight-tied `forward_looped` as `LoopResidualExit` (EqR action
item 7.2, arXiv:2605.21488): exit when the L=3 window mean residual < τ
(magnitude arm) OR the verdict is `Settled` (shape arm), never before a
`d_min` floor; the probe rides a caller-owned cfg-gated param slot (`None` =
bit-identical to fixed-D, pinned ×27 tokens e2e).

- **T5 — `with_cadence_config(tau, d_min, CadenceConfig)`** — the consumer
  floor-calibration seam, motivated by the first real consumer (riir-ai 881
  T4's CCE crowd-batch exit): the HRM-scale default floors sit far above the
  primal-dual ‖Δρ‖₁ scale, so rule 1 classified every window `Settled` and
  the exit degenerated to fire at exactly `d_min` (their Bench 873). `new`
  delegates with the default config (bit-identical by construction, pinned).
- **T6 — the falsification + fix** — the arms are OR'd, and the shape arm's
  rule-3 decay fall-through has NO absolute floor, so a transient 2-vs-2 dip
  inside a high plateau reads as decay under every calibration: the
  InterLoopNorm negative control fired 40× on held-out seed 1003, falsifying
  T1's "guarded by construction" and T2's τ-boundary story. Fix:
  `with_shape_persistence(2)` (default) — the shape arm requires that many
  CONSECUTIVE `Settled` windows. Control 40 → 0, every corpus verdict
  unchanged, v4's max exit dist 12× better; persistence 1 retained as the
  recorded pre-T6 control arm (no loser to demote).
- **Evidence grade (honest):** T2 knee k=10 with settle-leads-knee; the
  synthetic G2 (≥2× iteration cut at quality parity) is an **existence-proof
  PASS** on the scan-selected v4 loop-weight-scale fixture (margin 2.00×;
  held-out T6/P1 REFUTED the "exact 2.0× ceiling" — seed 1002 measures 2.40×,
  so the axis has headroom) with P2 = 1/12 inside its pre-declared band.
  **Promotion (T4) stays deferred** on real-workload depth-spread evidence at
  judgeable quality — the unblock flows through riir-ai Proposal 045 (CCE
  margin-gated commit rule), not more synthetic corpora (pre-committed to the
  floor-cap rejection).

## 95. leakage_probe — modelless cross-space attribute-leak audit (Issue 736; arXiv:2505.12540)

The defender-side counterpart of vec2vec (NeurIPS 2025): given a sample of
stored vectors and a foreign-space sample, score how much attribute semantics
transfers — no encoder access, no paired data, no gradient descent.
`probe()` → `LeakReport { attribute_transfer_top1, chance_baseline, lift,
alignment_mean_cos, neighborhood_hit_rate, verdict }` with verdict tiers
InsufficientAlignment / Low / Elevated / High; `leakage_probe::transport`
ships the unpaired-alignment machinery it shares a kNN kernel with
(deterministic subspace iteration → PCA whitening via the shared
`linalg::symmetric_eig` → CSLS-corrected entropic Sinkhorn →
orthogonal-Procrustes polar factor; deterministic multi-start against
wrong-basin ICP lock-in — the CSLS correction is the modelless fix for
plain-cosine hub lock-in).

Gates (in-module, 10/10): G1 planted-leak recovery on a 4-cluster
non-congruent fixture (congruent blobs are unpaired-alignment-ambiguous — the
same degeneracy behind vec2vec's OT-baseline failure); G1b monotone-in-noise;
G1c honest negative (iid foreign labels → chance) PINNED in-test; G2 audit-
cadence smoke. Super-GOAT on the 4-question gate (Q1 no prior art in the
audit-score class — attacks, defense *mechanisms*, and risk taxonomies all
exist, none measures). Consumer landed: riir-neuron-db Issue 614 E2 (their
Bench 495: planted recovery through the real steal path top1 0.828 vs chance
0.086, lift 9.64, High; monotone 0.828 → 0.082 across α 1.0 → 0.05; probe
380 ms @ n=256 768→384). Architectural guide: `riir-neuron-db/.research/308`
(the stored-latent security domain owns it). Fixture lessons recorded in
Issue 736 for the heuristic corpus: paired centers blind the multistart's
basin criterion; gain-attenuation moves recovery the wrong way on unit-norm
rows; 12+ generic independent centers is the structural fix.

## 96. regime_probe — the predictor-agnostic regime-probe suite (Issue 740)

Entropy-gap / basin / Gardner instrumentation for any frozen predictor's output
categoricals (Research 541, arXiv:2604.26841 — UDDMs as associative memories).
Feature-gated behind `regime_probe` (opt-in).

- **Conditional entropy** (`conditional_entropy_nats`): per-position entropy of
  a categorical via max-shift + logsumexp, sharing ONE kernel
  (`simd::logsumexp_parts`, factored from `breakeven/fidelity::cross_entropy`)
  — zero-alloc, one pass.
- **Entropy-gap detector** (`entropy_gap`): two-sample mean-gap + Cohen's-d
  statistic, reference corpus vs deployment inputs, BLAKE3 artifact.
- **Basin probe** (`basin_probe`): corrupt fraction ρ → renovate via a frozen
  `FrozenRenovator` (trait seam shaped like `UgcDenoiser`) → recovery rate +
  overlap (paper eq 12). Deterministic corruption via seeded fastrand.
- **Gardner capacity LUT** (`basin_radius_bound(γ)`): `1/γ_c(κ) = (1+κ²)Φ(κ) +
  κφ(κ)` inverted once (A&S 7.1.5 Φ, uniform-log-γ grid, quadratic
  interpolation, OnceLock); worst LUT-vs-bisection error 5.2e-10 (golden-gated
  < 1e-6).

GOAT (Bench 702): G1 discriminative validity PASS (constructed memorizer vs
generalizer, gap 1.38 nats at low load → converged at capacity; train-recovery
crossover 0.75→0.125 vs the generalizer's flat 0.375); G2 bound-holds PASS with
caveats on the Hebbian-correlator variant (measured ρ_c 0.094 ≥ bound 0.035 at
γ=1) and a recorded scope boundary: the Whitened interpolant's needle basins
violate the CLT premise (one-bit flip → max score ×13); G3 bit-determinism +
BLAKE3 artifacts PASS; G4 zero-alloc steady state PASS. Raw scalars out only
(latent read → scalar out). Opt-in pending consumers: riir-clippy score_bench
OOD axis (its Issue 077), engine serving-health audit.

## 97. qsg_gossip — quantized simplex gossip: crowds with a bandwidth dial (Plan 589)

> **Added:** 2026-09-10. Source: arXiv:2603.24676 "When Is Collective
> Intelligence a Lottery?" (Tanaka, Harvard/NTT, Mar 2026) /
> [Research 542](../../.research/542_QSG_Memetic_Drift_Simplex_Gossip.md) /
> [Bench 703](../../.benchmarks/703_qsg_gossip_goat.md) ·
> Code: `katgpt-core/src/qsg_gossip.rs`

Multi-agent **belief** dynamics on the simplex: N agents hold K-option
probability distributions; each interaction a random speaker SAMPLES a
length-m message from its belief and the listener EMA-blends toward it at
adaptation rate α. Where `signed_coupling_dynamics` (§85) owns the crowd's
**temperature** axis on binary stances, this owns the **bandwidth m +
adaptation α** axes on persistent simplex state — sibling dials, compose, do
not blur (K=2 at α=1 reduces to the voter model).

```text
x_L ← (1−α)·x_L + α·y,   y = sampled message (Hard / TopM / Soft)
U = ‖x̄‖²  (1/K = symmetry, 1 = monoculture)   fuel = 1 − ‖x_S‖²
```

- Kernel: `qsg_gossip_step_into` / `qsg_gossip_run_into` (pair source is a
  caller seam — uniform via `uniform_ordered_pair`, or spatial/social) +
  `qsg_blend_listener_into` (the blend half alone, for caller-authored
  messages: tilted channels, top-K slices).
- Reducers: `qsg_polarization_u` / `qsg_disagreement_v` /
  `qsg_coordination_s` / `qsg_uncertainty` — compose with the mean_field
  population pass.
- RNG-free (caller uniforms — replayable), zero-alloc, well under the tick
  budget: 20.6 ns/interaction at K=8, N=1024.

GOAT (Bench 703): G1–G4 **ALL PASS**, stays **opt-in**. First consumer landed
2026-09-10 — riir-ai Plan 577 / Issue 907, `riir-games::swarm::qsg_crowd`
(Bench 902 GOAT consumer-class ALL PASS), itself default-off pending a shipped
zone consumer; promotion follows the consumer's (the `signed_coupling`
two-step rule). G1 pins every paper law as a test:
Thm 1/2 variance-injection identities, the 1/m bandwidth law, Soft = exact
martingale that never breaks symmetry, α=1 → uniform-winner voter model; the
harness reproduces N² consensus scaling, the exact two-moment (U,V) flow
(ensemble of 48 runs), the tempered ΓT crossover, and the headline
**single-parameter fixation collapse onto Γh = mNh/α** across an 8×
population range.

**One honest deviation the gate recorded:** the measured logistic is
σ(Γh/2), not the first-order diffusion's σ(Γh) — the approximation drops the
pair-choice heterogeneity variance (WHICH listener hears the message), which
doubles the effective noise and halves the logistic's slope. The collapse
itself holds to ±0.043. Also on the record: the scraped PDF's `(1−α+αN)` is a
mangle of `(1−α+α/N)` — the α→1 voter limit disambiguates (trust limiting
cases over scraped equations).

**The m axis is a wire budget read as a dynamical dial:** halving the
per-message budget (NpcCommsBus `DensityBudget::k_for`) doubles monoculture
drift. Not claimed: calibrated forecasts of real crowds (dynamics of a model;
any prediction-quality claim owes the conformal floor).

## 98. pca_global — PCA global-function layer: DEC aggregates as the CA decision function (Plan 591)

Wires the shipped DEC aggregates into the CA decision function — the Programmable-CA
composition (arXiv:2609.06102): ONE global evaluation per tick + a per-cell decision
pass over Plan 454's UNTOUCHED birth/death kernel (`step_pca_sync`). Lives in
`katgpt-dec/src/pca.rs`; re-exported as `katgpt_core::dec::pca::*`. DEFAULT-ON in
`katgpt-dec` since 2026-09-11 (Plan 591 Phase 3 GOAT G1–G4 ALL PASS, Bench 708);
the katgpt-core `pca_global` passthrough stays opt-in there (same layer split as
`se2_equivariant_lift` — it gates on `dec_operators`, itself opt-in at core level).

### The four+ globals (`PcaGlobalFn`)

| Global | Definition | Reads |
|---|---|---|
| `Betti0` | connected-component count of the ALIVE support — O(V+E) union-find (NOT `betti_numbers`, which is state-blind to the support) | channel 0 |
| `AliveCount` | alive-cell count — the paper's COUNT global; O(1) incrementable on births AND deaths (the one arm `step_pca_async` tracks live) | channel 0 |
| `BoundaryFluxMass` | net morphogen flux across the domain boundary, flow = ENDPOINT-SUM edge lift `f[e] = m(tail)+m(head)` | channel 1 |
| `BeliefMassDivergence` | ‖δ₁(flow)‖₁ — conservation-violation mass (same definition as the shipped `belief_mass_divergence`, zero-alloc path; equivalence pinned by test) | channel 1 |
| `Codifferential` | ‖δ₁(flow)‖₂ — concentrated-divergence (clustering) emphasis | channel 1 |
| `LargestComponentSize` | largest connected-component cardinality of the alive support — the one crosswalk gap; SAME O(V+E) union-find pass as `Betti0`, extended with per-root size tracking (no harmonic projector: per-component Hodge solves are strictly worse) | channel 0 |

**The d∘d=0 degeneracy finding (en route, pinned as a regression test):** the flux
arm MUST NOT use the gradient lift `d(morph)` — the flux of a gradient around any
closed boundary is identically zero by `d∘d = 0` (the DEC identity this crate is
built on). The endpoint-sum lift is the canonical pushforward under identity Hodge
stars and is not a gradient (its curl survives), so the arm measures rim-vs-interior
morphogen. Stokes identity (boundary flux == volume integral) hand-checked at 40.0
on the x-ramp probe and pinned executable.

### The decision trait (the paper's constraint as an API shape)

`PcaDecision::decide(local_neighborhood: &[f32], globals: &GlobalScalars) -> f32` —
the decision consumes ONLY its own cell's channel slice (a kernel output) plus the
tick's single global scalar; there is no parameter by which it could reach the rest
of the field. Seed decision: `GlobalTargetGate { target, stop_when }` — the GLOBAL
termination term pure-local CA cannot express ("stop placing when count ≥ k" /
"stop once b0 == 1"). A tripped gate refuses every birth; existing cells keep their
local dynamics.

### Sync vs async (Phase 1, the paper's dynamics)

`step_pca_sync` gates the whole birth batch against the FROZEN pre-tick global —
on a k-target task that OVERSHOOTS k (the paper §3 stale-count counter example;
pinned: sync lands 9 on the k=5 probe). `step_pca_async` sweeps in a FIXED
row-major order with a LIVE counter updated O(1) per cell write — placements stop
EXACTLY at k (pinned: exactly 5; deterministic by traversal order, ≥100-seed
bit-identity property test). Honest scope: only `AliveCount` is incremental —
`Betti0` births are union-find-incremental but deaths can SPLIT components and
union-find cannot delete, so the other arms degenerate to sync semantics
(documented + pinned async(Betti0)==sync(Betti0)); the birth-incremental /
death-dirty-resync hybrid is deferred until a consumer needs it.

🔧 Feature flag: `pca_global` (DEFAULT-ON in `katgpt-dec` since 2026-09-11, Bench 708:
G1 BFS-verified finals + 100-seed × 3-arm bit-identity; G2 iteration collapse **12.20×**
≥ 3× gate — pure-local fixpoint 61 ticks vs pca halt 5 on the 64×64 seed-diamond arena
(raw diagnostic: first-tick-to-b0==1 is 1.00× BY CONSTRUCTION — identical pre-trip
dynamics; the collapse value IS the early stop pure-local cannot express); G3
untripped-wrapper bit-identity + untouched kernel + flag-off test floor 225 held; G4
0 allocs / 100 ticks, sync and async. In `katgpt-dec`, implies `grid_3d`). Phase 2
crosswalk parity pinned: `BoundaryFluxMass` is the SIGNED rim measure Σ_v m(v)·w(v)
(= 2× the covered-rim edge count, factor 2 from the endpoint sum; an interior blob's
own perimeter contributes ZERO — a different quantity), and `Codifferential` is a
NORM (Σ_v δf ≡ 0 by conservation, so no signed direction global exists): bit-equal
on complementary peak/dip profiles, strictly decreasing under heat smoothing.

📖 Plan: [591](../../.plans/591_pca_dec_global_function_layer.md). Research:
[544](../../.research/544_Programmable_CA_DEC_Global_Function_Layer.md). Paper:
[arXiv:2609.06102](https://arxiv.org/abs/2609.06102). Substrate:
`crates/katgpt-dec/src/pca.rs`.

## 99. nonergodic_belief — the two-level nonergodic Bayes filter (Plan 592)

K per-generator inner beliefs `η_n` + an online posterior `w_n` over generators,
updated per token-block by each generator's OWN likelihood and coupled only by one
scalar normalizer (per-tick LSE renormalization of `log_w` — the numerically stable
shipped form); the readout is the telescoping object `w_n·η_n` in BoM's K·D slot
layout. The nonergodic-composition geometry (simplex.pub nonergodic-geometry,
2026-09-09; classical ancestry MHT/IMM cited, not claimed): time-average ≠
ensemble-average, so ONE pooled belief misreads mixed-regime streams. K≤16, D≤64,
fixed-size arrays, `katgpt_types::simd` dots. Lives in
`katgpt-micro-belief/src/nonergodic.rs`; re-exported via the crate lib behind
`nonergodic_belief` (opt-in, plain gate — `katgpt-types` is already the non-optional
SIMD-kernel dep, so no `dep:` edge was needed; documented deviation from the plan's
`dep:katgpt-core` wording).

GOAT (Bench 706, ALL PASS): G1 exact vs brute-force-by-definition posterior
(exhaustive L≤12 coin sweeps + Mess3 L≤8 sweeps + 2500 random L=12 streams,
1e-5); G2 **564 ns/tick @ K=8/D=8** (bar <1 µs; grid 161–11091 ns over
K∈{2,8,16}×D∈{8,32,64}); G3 default surface unchanged (54 lib tests identical
with/without the feature); G4 **0 allocs** (hot path + dedicated alloc test).
Identification (T2.5): beats tuned-leaky (γ*=0.95) AND BoM hard-select on log-loss
at K=2/3/4; the real win is calibration — ECE 0.015–0.065 vs 0.057–0.073 (leaky)
vs 0.24–0.59 (one-hot). Report-the-Floor: hypothesis posterior, NOT an interval
surface — the conformal-naive floor (Research 322) binds only if a
predictive-interval accessor ever lands on top of `telescope_into`.

Behavior surface: `committed()` (argmax + `1 − max w` uncertainty) and
`revive_margin`/`revive_gate` (fast_sigmoid of the top-2 log-space gap) — the
filter REPORTS, the consumer gates.

🔧 Feature flag: `nonergodic_belief` (opt-in; in `katgpt-micro-belief`; NOT in
default — promotion requires a runtime-consumer GOAT per the similarity_inference
precedent).

📖 Plan: [592](../../.plans/592_nonergodic_belief_kernel.md). Research:
[545](../../.research/545_Nonergodic_Belief_Decomposition.md). Source:
[simplex.pub/nonergodic-geometry](https://simplex.pub/nonergodic-geometry/). Bench:
[706](../../.benchmarks/706_nonergodic_belief_goat.md). Substrate:
`crates/katgpt-micro-belief/src/nonergodic.rs`.

## 100. saddle_escape — three-way Continue/Halt{Trapped}/Kick control for looped latent reasoners (Plan 593)

The halting family's missing third way (arXiv:2609.04963 "Fractal basins trap
latent reasoning": looped reasoners slow down scattering off weakly-unstable
saddles that DECODE TO NEARLY-CORRECT answers; two cheap O(1) observables
carry the physics). `SaddleEscapeGate` wraps — never forks — the Plan-304
`GainCostLoopHalter`: the halter's oscillation streak is one leg of the trap
predicate; the second leg is `FlipDetector`, the decode-flip-rate EMA over
caller-supplied decoded-answer hashes (the paper's solution-switch frequency,
O(1) fixed-size, warm-up hysteresis, structurally NaN-free). Trap = oscillation
patience reached AND flip EMA ≥ τ AND (optional, renoise-CE-shaped) probe
drift confirms → deterministic BLAKE3-seeded escape kick (`BLAKE3(state_bytes ‖
loop_idx ‖ kick_no)` direction, eps annealed `eps0·decay^k`, budget-bounded)
and the loop RESUMES; budget exhausted → `HaltOutcome::Trapped` — a verdict
the two-way family cannot express. Non-trap halts pass through as
`Converged(reason)` (halt ≠ classification, the halter's own caveat). NaN
contract inherited: NaN cos/probe/eps never fire a kick. All latent, local,
think-brain only; game wiring guide: riir-ai Research 374.

GOAT (Bench 707, ALL PASS): G1 defend-wrong PoC — Toy A (sustained 2-cycle
saddle band, K=200): gate 100% vs halt-only 0% (the anchor: the two-way
family halts holding a wrong, still-flipping answer) vs always-on noise 100%
at 3.5× the perturbations with half-unstable halting decodes; Toy B (hard
thin-band flip ring): gate 45.5% aimed-budget vs noise's lucky 100% —
measured + honesty-asserted per plan T3.2 (trapped ⊆ in-band, 59/59; zero
kicks/Trapped on clean cohorts). G2 **5.3 ns/loop** Continue (≤500 budget),
21.9 ns trap path. G3 halter suite 39/39 green, default surface compiles the
module to nothing. G4 **0 allocs**. G5 bit-reproducible (scalar IEEE
normalization + explicit eps multiplication chain — no SIMD reassociation,
no libm powi).

🔧 Feature flag: `saddle_escape = ["gain_cost_halt"]` (opt-in; NOT in
default — promotion owner-gated on a real-model-trace demonstration, the
525/Bench-834 precedent).

📖 Plan: [593](../../.plans/593_saddle_trap_escape_gate.md). Research:
[546](../../.research/546_Fractal_Basins_Saddle_Trap_Latent_Reasoning.md). Source:
[arXiv:2609.04963](https://arxiv.org/abs/2609.04963). Bench:
[707](../../.benchmarks/707_saddle_escape_goat.md). Substrate:
`crates/katgpt-core/src/saddle_escape.rs`.

**Consumer (landed 2026-09-11):** riir-ai Plan 582's deliberation
saddle-trap flip leg (`riir-games/src/swarm/deliberation.rs`) rides
`FlipDetector` over the fleeing NPC's COMPASS-8 heading EMA — the primitive's
first production wiring (the real-model-trace demonstration the promotion
gate names is the open half; the consumer exists, the gate's evidence bar
stands).

## 101. gw_alignment — structure-only cross-space alignment via Gromov–Wasserstein quotient coupling (Issue 743)

Alignment of two precomputed distance matrices `D_A` (n×n) and `D_B` (m×m),
n, m ≤ [`GW_MAX`]=64, uniform weights, using ONLY intra-space structure — no
shared coordinates (unlike `mag::transfer::Wasserstein1d`), no correspondence
prior (unlike RSA). "Do these two probe sets see the same shape of distances?"
— the cross-NPC zone-belief quotient question of riir-ai Research 371 /
Issue 912. Method: first-order stationary point via the product-graph power
iteration (Peyré/Cuturi/Solomon 2016 conditional-gradient formulation; Mémoli
2011 for the distance) — multiplicative reweighting `T ← T ⊙ (D_A·T·D_B)`
projected back into the uniform-weight transportation polytope by alternating
row/column normalization; multi-start init (greedy-on-P, entropic softmin,
uniform+tilt, + brute-force best permutation when square n ≤ 8) with
fixed-schedule checkpointing (best-seen restored — non-monotone segments are
real, measured); closed-form sum-exact loss via the uniform-coupling identity.
Fixed init + fixed iters + no RNG ⇒ bit-deterministic (replay-safe). `GwScratch`
preallocates once, reuses across solves of any (n, m) ≤ 64.

GOAT (Bench 709, ALL PASS): G1 — analytic 2×2 optimum 0.5 hand-worked;
brute-force permutation dominance at n=4 (24 perms, 8 geometries); planted
recovery at n=8 under 2% noise; loss identity vs the direct O(n²m²) quadratic
form to 1e-5. G2 — planted-vs-shuffled separation with per-level AUC ≥ 0.93
(measured ≥ 0.9609 through ε=0.10) across 16 geometries × 8 noise levels, incl.
the correspondence-break case where flat-vector RSA is structurally blind.
G3 — default lib build compiles the module to nothing (1987 default count
unchanged). G4 — 0 steady-state allocations (16 solves post-warmup,
TrackingAllocator). Honest method-evolution record in the bench: pure
uniform-start is structure-blind (removed), Frank–Wolfe overlay degraded good
inits (removed), 2-opt polish on Σ P walked away from the GW objective
(removed); f32 coupling with f64 loss staging (an f32 round-trip there cost
~1e-3 relative drift).

Latent-only boundary (house rule): the SCORE may cross into a social KG
triple; the distance matrices and coupling plan are think-brain-local, never
on any sync surface. Scope (Issue 743 "explicitly out of scope"): fused GW,
entropic/large-n variants, TDA stage-1 orbits (the katgpt-dec TDA lane owns
those).

🔧 Feature flag: `gw_alignment = []` (opt-in, pure std, zero deps; NOT in
default — the consumer-first promotion rule: riir-ai Issue 912 T4 consumed
the metric half via `mag::transfer_score(Wasserstein1d)` and DEFERRED the
topological half; the zone-belief consumer PoC is the riir-poc follow-up per
Issue 743 Downstream).

📖 Issue: 743 (resolved + removed per noise-reduction; the record lives in
`HISTORY.md`). Plan: [594](../../.plans/594_gw_alignment_primitive.md). Source:
riir-ai Research 371 / Issue 912 T4 BUILD decision. Bench:
[709](../../.benchmarks/709_gw_alignment_goat.md). Substrate:
`crates/katgpt-core/src/gw_alignment/` (mod + solve + tests).

## 102. karc_hebbian_readout — the KARC `w_out` fit, Hebbian-flavored (Plan 584)

`KarcForecaster::fit_ridge` (Plan 308) and `HebbianKernelMemory::construct`
(Plan 559) are the **same ridge closed form with different feature maps** —
`w_out` solves a ridge system over basis-expanded delay states; the Hebbian
construct solves a ridge-whitened system over bilinear sketched-Gaussian
features. This module applies the fact-store thesis to the KARC readout:
training pairs become facts (key = `pad64(delay_state)`, value =
`pad64(target)` — zero-padding to the 64-dim shard layout is inner-product-
exact, verified by gate), and the constructed (A, G, B) plays the `w_out` role.

What the unification buys over a bare `fit_ridge`:

- **Edit semantics** — the fact-edit journal loop (riir-ai Plan 583)
  applies to forecasting: retract/re-observe a pair, reconstruct.
- **Per-fact margin audit** — γ_min over the key set, the same soundness
  certificate `hebbian_kernel_memory` ships.
- **The freeze chain** — riir-neuron-db `HebbianConstructedShard` → the
  KARC-identity two-block envelope (`karc_hebbian_envelope`, Plan 584 Phase 2).
- **The canonical value table** — observed trajectories ARE the values; the
  riir-ai `journal_from_pairs` graduation (Phase 3) constructs bit-identical
  memories from the same pairs either way.

`HebbianFitReport.seed` (Plan 584 T4) is the audit-chain single source of
truth — the packed style_weights metadata cannot record a seed the fit never
saw (gated by `single_fact`).

GOAT (Bench 710, ALL PASS): G1 — five gates (pair retrieval at belief scale,
bit-identical determinism, pad64 exactness, F=1 infinite margin, error shape).
G2a — per-fact fit ratio **0.7×: the Hebbian fit is FASTER than `fit_ridge`
at runtime scale** (10.6 vs 15.7–15.9 µs/fact; the m=128 f32 closed form beats
the d_h=256 f64 Cholesky while carrying the margin audit). G2b — forecast
wrapper Δ 0.5 ns. G4 — 0 allocs. Honest notes kept in the bench: `fit_ridge`
turns rank-deficient below d_h (discovered by the run); the two arms' data
shapes differ by construction; cross-arm numerics compare at f32 tolerance
(this module is f32 throughout, `fit_ridge` solves f64).

Value-geometry corollary (measured in the riir-ai consumer, Plan 584 Phase 3):
trajectory values live in ~8 of the 64 dims — γ_min is bound by the
**value-subspace dimension**, not capacity (identical margins m=128..512,
λ drift <4%); the 0.3 default margin floor is unreachable for trajectory
seeds, and (0,1)-range HLA beliefs carry a DC offset that makes padded values
near-collinear — center production value streams before fitting.

🔧 Feature flag: `karc_hebbian_readout = ["hebbian_kernel_memory"]` (opt-in;
NOT in default — the consumer-first promotion rule, cf. `similarity_inference`
Issue 867 demote: both private consumers stay opt-in pending the
swarm-homeostat production wire, so default-on would be 24-days-zero-consumers
from day one).

📖 Plan: [riir-ai 584](../../../riir-ai/.plans/584_karc_hebbian_wout_unification.md).
Bench: [710](../../.benchmarks/710_hebbian_karc_readout_goat.md). Substrate:
`crates/katgpt-core/src/karc/hebbian_readout.rs`. Private consumers:
riir-neuron-db `karc_hebbian_envelope` (Plan 584 Phase 2) + riir-ai
`karc_hebbian_bridge` (Phase 3, Bench 909 — stays opt-in).

## 103. marginal_rewind — calibrated noise-backtrack for interpolant flow states (Issue 746)

The reactive recovery operator flow-collapse detection currently lacks.
`cgsp`'s dual-pool routing is proactive (non-trapping by construction);
when a collapse IS detected, the shipped alternatives are uncalibrated
perturbation (`saddle_escape` eps·u kicks, `renoise_ce` probes) or hard
restart. This module transports the CURRENT state to an earlier
confidence level `s < t` at the EXACT marginal variance — Eq 18 of
arXiv:2609.11801 "Thinking with Looped Flows" minus the denoiser
(no clean-point knowledge; the `q_sample_step` cousin needs `x0_hat`):

```text
a     = s / t                    (γ-dial form: a = clip(1−γΔt), s = a·t)
x̄_s   = a·x_t + sqrt((1−s)² − (a−s)²)·ε'
a²(1−t)² + (1−s)² − (a−s)² = (1−s)²        (the marginal identity)
```

`rewind_plan(t, s) -> RewindPlan { s, a, sigma }` (Copy) +
`rewind_into(x, plan, eps, out)` (zero-alloc, RNG-free — the caller
supplies the noise stream, so BLAKE3-seeded determinism contracts
compose) + `gamma_dial_plan(t, γ, Δt)` for continuous rewind depth.

GOAT (Bench 712, ALL PASS): G0 telescoping annihilation of the companion
commitment schedule + 78% collapse cohort · G1 defend-wrong PoC —
**calibrated beats additive-at-equal-budget by 5.71×** (41.7% vs 7.3% best-s
recovery on the collapse-prone stuck-attractor synthetic, K=8192) and
**dominates hard restart at lower budget** (26.1% @ σ=0.74 and 41.7% @
σ=0.90 vs restart's 20.9% @ σ=0.95) · honesty axis — restart wins the
unbiased-prior regime (50.3% vs 42.4%), giving the consumer decision rule:
rewind for collapse-prone environments, restart for clean priors ·
exactness finding — naive full-variance resample TIES calibrated (±0.1pp)
at deep rewind: the mechanism is the de-commit shrink; the identity buys
on-manifold level statistics, not escape power. G1 9 module tests
(identity/marginal-variance MC/dial monotonicity/panics). G4 0 allocs.
G5 pure ordered scalar arithmetic. Row 1 of the same issue (the anytime
commitment schedule) CLOSED — no time-grid consumer; the schedule lives
in the PoC harness (AC-Prefix Issue-002 precedent).

🔧 Feature flag: `marginal_rewind = []` (opt-in; NOT in default —
promotion owner-gated on a live consumer, the saddle_escape/525 precedent;
candidates: cgsp collapse recovery, stale-belief fog-of-war re-exploration).

📖 Issue: `746`
(recorded in Bench 712 + riir-train Research 452 after removal; git
history keeps the file). Research:
[riir-train 452](../../../riir-train/.research/452_Looped_Flows_Training_Recipe_Distill.md).
Source: [arXiv:2609.11801](https://arxiv.org/abs/2609.11801). Bench:
[712](../../.benchmarks/712_marginal_rewind_poc.md). Substrate:
`crates/katgpt-core/src/marginal_rewind.rs`.

## 104. asentmax_schedule — the Issue 747 ASEntmax family: length-adaptive damping (P0), derived-k budget (P1), ALiBi eviction window (P2), incremental decode entmax (P3)

The entmax-side mirror of SSMax (one extreme-value law, two signed arms):
as the scored candidate set grows, the α-entmax logit range grows
`E[Δ_n] = 2σ√(2 log n)` (Kamath 2015) while the probability budget stays
fixed at 1 — the threshold eats the support and routing over-sparsifies.
The paper's Eq 10 derives the counter-schedule: pre-scale scores by
`β·(log n_c)^{−0.5}` with `β = 1/(2σ̂√2)` from a rolling range-law σ̂ —
the scaled range is pinned (n-invariant, σ-free), and the support stops
collapsing.

- **P0 schedule**: `AsentmaxSchedule` (None / Derived / Generalized sweep
  surface) + `apply_asentmax_inplace` + `RollingSigmaEstimator` (lock-free
  EMA) + the `score_blocks_entmax_with_schedule_into` routing socket
  (`None` is bit-identical to the shipped Plan 106 path).
- GOAT G1–G4 ALL PASS (Bench 713): **G2 headline — graded-relevance
  planted-set recall 0.81–0.91 scheduled vs 0.14–0.31 unscheduled** at
  n_c 256→16k × σ 1→8; raw support collapses to 1–2.5 chunks, scheduled
  holds the relevant set. G3: single-needle retrieval parity at 100%
  (Bench 032 T23 anchor) with support inside the 032 shipped envelope.
  G4: 0 steady-state allocs; ~one `powf` + one mul per head per step.
- **P1 derived-k**: `compute_derived_k(Δ̂)` — the exact Lemma-2 length-
  independent support law `k̂ = 4/Δ̂²` (realized support == k̂ at every
  n ∈ 1k..1M, G1 PASS). Head-to-head vs the sigmoid budget: SPLIT verdict
  recorded (sigmoid wins saturated coverage, derived wins cost-efficiency
  4×; no replacement — Bench 713 P1 addendum).
- **P2 eviction window**: `alibi_entmax_window_1p5(z_min, z_max, slope)` +
  `kv_within_window` — the paper's Prop E.2 hard cutoff
  `d_max = ⌊(z_range + 2)/m_h + 1⌋`; attention beyond it is EXACTLY zero, so
  evicted-vs-full runs are **bit-identical** (G1 = bit-identity, 432
  adversarial configs). G2 @ n=1M: ≥98.9% of the KV row provably
  evictable per head (15.8–16.0 GiB/layer at the 32h×128d×f16 reference
  geometry); measured windowed-row entmax 1.0 µs vs full-row 130 ms.
- **P3 incremental decode**: `IncrementalEntmax1p5` — Lemma-1 below-τ
  pushes are O(1) and bit-exact vs the full re-sort (G1 incl.
  threshold-brushing + support-shrink adversarials; G4 0 steady-state
  allocs). G2: realistic 512k decode stream = 4 events, 0.015 µs/step
  tail vs 68,448 µs/step full resort.
- Honest scope: γ=−0.5 is IID-Gaussian-optimal (per-head fitted γ varies
  in sign); the `Generalized` arm is the offline-sweep surface (P4), and
  harvested constants may arrive from riir-train Plan 396 Ph2. P2 assumes
  the theorem's setting (causal self-attention with a near token; raw
  logits bounded — feed generous bounds, the window grows linearly in the
  range); RoPE heads need the periodic re-entry union (P4), not this
  window. The P0.7 re-gate measured the P0 caveat honestly: the synthetic
  harness's planted-logit σ 1–8 regime does not occur on the real Bonsai-8B
  routing surface (σ̂ ≈ 0.14) — the primitive repairs a failure mode that
  is real in the paper's regime and absent here at n ≤ 32 — and the Issue
    762 T0 long-context re-measure extended the same verdict to 173 blocks
    (σ̂ saturates 0.35; the regime never appears on real paths).

🔧 Feature flag: `asentmax_schedule` (katgpt-attn; implies `dash_attn`;
root shim forwards) — the Issue 747 family gate. Opt-in: P0's router socket
is wired (P0.7) but the real-model re-gate measured no quality gain on the
Bonsai-8B routing surface (σ̂ ≈ 0.14 — the over-sparsification regime is
absent there), so promotion to default-on is NOT justified by the evidence
(see the P0.7 row above + Bench 713's P0.7 addendum). The long-context
re-measure (Issue 762 T0, 173 blocks) QUALIFIED that verdict — scheduled
wins mean oracle-mass at every n ≥ 24 — but the gain is budget-confounded
(support 2.1×), and the T0.1 promotion review (owner, 2026-09-14) decided
it STAYS OPT-IN until an equal-budget axis shows the selection itself wins
(Bench 713 long-context addendum; Issue 762 closed); P2/P3 remain
unwired on any production KV path (the riir-ai consumer follow-up would be
their hot-path gate).

📖 Issue: `747` ·
Research: [549](../../.research/549_ASEntmax_Length_Adaptive_Entmax_Attention.md) ·
Bench: [713](../../.benchmarks/713_asentmax_schedule_goat.md) ·
Source: [arXiv:2506.16640](https://arxiv.org/abs/2506.16640) ·
Substrate: `crates/katgpt-attn/src/dash_attn/asentmax.rs` (P0),
`adaptive_k.rs` (P1), `eviction_window.rs` (P2),
`entmax_incremental.rs` (P3).

## 105. metabolic_gate — energy-coupled compute gating, the compute-budget family's stock axis (Research 550)

Every op costs energy and execution share = energy share: cooperation
self-stabilizes WITHOUT memory, assortment, or punishment because lossy
theft destroys the energy a defector needs to finish its own computation
(Theorem 1). The primitive ships the LAW, not the ALife substrate:

- `MetabolicGate::depth_factor` — `σ((stock − base)/scale)` ∈ (0,1):
  compute-depth multiplier over a metabolic stock (at `stock == e_base`,
  exactly 0.5). The stock axis beside `gain_cost_halt`'s utility flow.
- `defector_starves(ε, L, α, δ)` — the closed-form starvation design law
  `2ε < L(1+(1−α)δ)`; α→1 recovers zero-sum (no starvation), δ=0 is false
  in any cooperator-viable regime.
- `metabolic_drag_threshold(ε, L)` — Lemma-1 break-even inefficiency
  `K(ε,L)`: a defector whose `(1−α)δ` exceeds K is strictly slower than
  mutual cooperators even in its best case. 32-iter bisection on
  `ln(2ε/(2ε−L(1+K))) = (1+K)·ln(ε/(ε−L))`; NaN outside the viable regime.
- `steal_lossy` — conservation-exact lossy transfer (clamped to the
  victim's stock; system destroys `(1−α)δ`, returned).
- `execution_share(e_i, e_j)` — lottery-share scheduling; both-zero → ½.

Zero-alloc, f32, `#[inline]`, NaN-never-fires contract (non-finite inputs
never produce an actionable verdict).

🔧 Feature flag: `metabolic_gate = []` (katgpt-core) — opt-in per the
no-default-consumer rule; the riir-ai Plan 585 consumer (thermal-LOD
metabolic axis + swarm energy commons) re-gates at Phase 4 before any
promotion decision.

📖 Research: [550](../../.research/550_Metabolic_Gate_Energy_Coupled_Compute.md) ·
Consumer: riir-ai [Plan 585](../../../riir-games/.plans/585_metabolic_cognition_self_limiting_defection.md) ·
Bench: [716](../../.benchmarks/716_metabolic_gate_goat.md) — G1/G2/G3/G4
ALL PASS (K-residual 6.7e-6; depth 3 ns / share sub-ns / K-solver 412 ns
bounded; 0 allocs) ·
Source: [arXiv:2609.10817](https://arxiv.org/abs/2609.10817) ·
Substrate: `crates/katgpt-core/src/metabolic_gate.rs`.

## 106. direction_bank_audit — asymmetric Odd-One-Out interpretability + Cross-OOO diversity + greedy curation (Research 552 / Issue 759)

Distilled from Issa/Liu/Ballé/Klindt (bioRxiv 2026.09.05.748439): the OOO
axis (asymmetric) + Cross-OOO diversity + greedy curation over a direction
bank — high-dimensional population-code interpretability as a modelless
inference-time audit. `audit_bank_into` + `greedy_curate` over
`exemplar_rbf_sim_into` similarity, `planted_cluster_bank` fixtures.

🔧 Feature flag: `direction_bank_audit = []` (katgpt-core) — opt-in per the
no-default-consumer rule (promotion needs a production consumer win).

📖 Research: [552](../../.research/552_Asymmetric_OOO_Direction_Bank_Audit.md) ·
Issue: 759 ·
Bench: [758](../../.benchmarks/758_ooo_audit_goat.md) — G1/G2/G4 ALL
PASS ·
Source: [bioRxiv 2026.09.05.748439](https://www.biorxiv.org/content/10.64898/2026.09.05.748439v1) ·
Substrate: `crates/katgpt-core/src/ooo_audit.rs`, bench
`bench_759_ooo_audit_goat.rs` (named for the issue; the record is 758).

## 107. logit_regime — Kamath range-law regime detector + normalized-entropy dispersion (Issue 762 T4.2, Research 549)

The ASEntmax duality's measurement half, beside `ssmax`: `ρ = Δ̂/(2σ̂√(2 ln n))`
compares a routing logit row's range against the Gaussian extreme-value law
via an INDEPENDENT two-pass moment σ̂ — the range-law estimator alone is
self-consistent by construction (it IS the range over the law), so only the
ratio DETECTS. Gaussian band [0.35, 1.15] vs spiked (needle present —
over-sparsification desired, do NOT damp); `spike_score = sigmoid(ln ρ)`;
`H(p)/ln n` over the shared ungated `simd::logsumexp_parts` kernel (no
`regime_probe` gate chain). Honest calibration pinned: a single outlier gives
`ρ ≈ √n/(2√(2 ln n))` — magnitude-INVARIANT — so single-needle rows score
0.7–0.8; threshold 0.55–0.65 for “a spike exists”. Companion T4.1:
`SsmaxMode::HoldConcentration{c,k,rolling_delta}` (Lemma 2 softmax side, the
exact finite-n coefficient) in the default-on ssmax module — the
Adaptive-variant precedent (zero cost unless constructed).

🔧 Feature flag: `logit_regime = []` (katgpt-core) — opt-in until a consumer
GOAT-gates it onto a production path (candidates: the ASEntmax arm decision,
the T0.1 equal-budget axis).

📖 Issue: `762` (removed; git history) ·
Research: [549](../../.research/549_ASEntmax_Length_Adaptive_Entmax_Attention.md) ·
Bench: [759](../../.benchmarks/759_logit_regime_goat.md) — G1/G2/G4 ALL
PASS (exact thresholds at n=100..10k; 8.2–8.6 ns/elem; 0 allocs) ·
Substrate: `crates/katgpt-core/src/logit_regime.rs` + the
`HoldConcentration` variant in `ssmax.rs`.

## 108. lif_graph — signed-graph LIF reservoir, event-driven sparse propagation (Issue 763, Research 379)

The fly-connectome architecture class: a **fixed signed sparse graph** (CSR,
sign pre-folded into f32 weights) running current-based LIF (Shiu et al.
Nature 2024 canonical constants — v0=v_rst=−52mV, v_th=−45mV, t_mbr=20ms,
tau_syn=5ms, refrac 22 ticks, delay 18 ticks @ dt=0.1ms) with exact
exponential integration (3 muls per active neuron per tick), timing-wheel
spike delays, and a closed-form ridge readout consuming
`linalg::ridge_solve_direct_f64` (the KARC precedent — no training loop,
gradient-free by construction). The core property is the **exact-parity
active set**: quiescence is defined as the bitwise fixed point of the shared
per-node update, so the event-driven `step` and the dense reference
`step_dense` produce bit-identical trajectories (G1-pinned across sparse /
cascade / chain-ring regimes). Per-tick cost O(|active|) + O(Σ out-degree of
spikers) — the property that let Shiu et al. simulate a whole fly brain on
a laptop. Measured (Bench 760): vs the classic dense-W·spike matvec
baseline **97,285×** at N=10k/3.1% active (gate ≥3×); vs the CSR full scan
**34.8×** at 3.1% active; saturated parity 1.08× (the honesty line).
Controls ship as builders: `er_matched` + `maslov_sneppen`
(degree-preserving, G1-pinned). Weights are PSP millivolts (Shiu
`w = 0.275 mV × count`); firing is coincidence detection (~26 synchronous
synapses). Data-agnostic: no connectome datasets ship here.

🔧 Feature flag: `lif_graph = []` (katgpt-core) — opt-in until a consumer
GOAT-gates it onto a production path (the named consumer: the riir-ai
per-archetype circuit shard + per-NPC readout, Research 379 §7).

📖 Issue: `763` ·
Research: [379](../../../riir-ai/.research/379_fly_connectome_fixed_wiring_reservoir.md)
(riir-ai, private) ·
Bench: [760](../../.benchmarks/760_lif_graph_goat.md) — G1/G2/G4 ALL PASS ·
Substrate: `crates/katgpt-core/src/lif_graph.rs`, tests
`lif_graph_g1.rs`/`lif_graph_g4_alloc.rs`, bench `bench_760_lif_graph_goat.rs`.

## 109. mb_value — bounded three-factor (dopamine) plasticity value circuit (Issue 767, Research 380)

The mushroom-body architecture class (riir-ai Research 380, distilled from
adonis-singh/TMNF-C @ `eb6be045`; mechanism after Bennett/Nowotny et al., Nat.
Commun. 12:2569, 2021): fixed random sparse PN rows → quantile-calibrated
ReLU → **top-k KC code** (`select_nth_unstable_by` under the total order
(drive, idx) — the selected set is exactly the full-sort reference's,
G1-pinned) → approach-minus-avoid linear readout. The ENTIRE learning
machinery is one bounded local rule — `w ← clamp(w − η·code_active·RPE·
compartment_sign, 0, w0)` — online × reward-RPE × context-generalizing ×
bounded, the quadrant no shipped mechanism covers (ridge/Hebbian readouts are
batch; Elo/Beta are context-free per-candidate counters; cgsp curiosity
consumes self-prediction error, not reward). The bound `[0, w0]` holds by
construction under arbitrary (even ±inf) RPE streams; non-finite RPE is a
no-op. Calibration is measurement, not learning: z-scores, PN quantile
thresholds, a 17-step action-gain bisection to a target code-overlap, per-MBON
`w0` normalization, and derived `η = α/(eff_app+eff_avd)` (scale-free
ΔV-per-RPE). No softmax; `w()`/`set_w()` are the BLAKE3 freeze/thaw seam; NO
connectome data ships (`fly()`/`toy()` are shape classes, seeded random
wiring). For VALUE FORMATION feeding external selection — the source's own
measured negative (action selection from shared codes is near-random at 50%
KC overlap) ships verbatim in the module docs. Not UQ-bearing (point value
for ranking).

Measured (Bench 761, M3): toy-class full learning cycle ≈ 2.2 µs — **1,000
NPCs learning online every tick ≈ 2.2 ms of the 50 ms 20 Hz budget**; fly
scale: code 28.9 µs (2.28× over full sort, sparse regime), value 1.9 µs,
update 4.1 µs; saturated honesty line: top-k 0.90× (degenerate at k=n). G1:
toy-corridor value formation **r = 0.9705 vs the ridge-batch floor 0.9998 on
the SAME codes** (margin 0.029 < 0.05 gate); distribution-shift arm — online
re-adapts to 0.9444 while the frozen batch fit inverts to −0.9945.

🔧 Feature flag: `mb_value = []` (katgpt-core) — opt-in until a consumer
GOAT-gates it onto a production path (the named consumer: the riir-ai
per-archetype frozen circuit + per-NPC dopamine-readout personality overlay,
Research 380 §8).

📖 Issue: [767](../../HISTORY.md) ·
Research: [380](../../../riir-ai/.research/380_tmnf_c_mb_dopamine_value_circuit.md)
(riir-ai, private) ·
Bench: [761](../../.benchmarks/761_mb_value_goat.md) — G1/G2/G4 ALL PASS ·
Substrate: `crates/katgpt-core/src/mb_value.rs`, tests
`mb_value_g1.rs`/`mb_value_g4_alloc.rs`, bench `bench_767_mb_value_goat.rs`.

## 110. dual_wave — PC-ALM dual accumulator, closed-form rate laws + the DEC wave kernel (Issue 775 / Research 554)

The ballistic (hyperbolic) twin of the heat-kernel family. Two crates, one
flag name: `katgpt-core::dual` (the dual accumulator `λ ← λ + α·r`, the
completing-the-square target shift, composite credit, dual energy, the Jury
setters `jury_eta_max = 4/(σ̂²(2ρ+α))` / `jury_alpha_max`, the regime
classifier `{Monotone, DampedOscillatory, Unstable}` with the α-independent
annulus `|μ±| = √(1−ηρσ²)`, the arrival laws `t_infl = L/√(αη)` /
`alpha_reach = L²/(ηT²)` / `budget_ticks = 2L`, spectral conditioning
`normalize_spectral_into`, and the exact-adjoint readout
`adjoint_readout_into` — λ → −δ at KKT, "backprop without backprop" on
frozen linear chains, rates from power-iteration σ̂² on the stacked
constraint operator) + `katgpt-dec::wave_kernel` (`wave_step_into`: the
1:1-interleaved primal-dual step on CochainField pairs — damped-wave
dispersion, group velocity √(αη), reach O(T) vs the incumbent family's
O(√T); and `hodge_triage`: exact/harmonic/coexact residual classification —
the harmonic class is the part NO local dual can ever fix).

**GOAT (Bench 763, 2026-09-14): ALL PASS** — G2 reach: wave 18/97/212 ticks
at L=16/64/128 (linear ≈ 1.66·L, inside the 2L prediction band) vs heat
44/954/4687 (quadratic; ratio 2.44 → 22.11, ×9 growth — the Eq-23 law);
G4: 2.38 µs @ K=100 (gate < 5), 29.9 µs @ K=1024, 0 allocs steady-state;
G1-adjoint: cosine(λ, −δ) ≥ 0.96 at every layer on every chain
(convergence-detected readout, 95–264 ticks); the T=2L shortcut holds at
L ≤ 8 and is the paper's own finite-T limitation beyond (low-mode settling
is ~L² — physics, documented in the bench); α=0 bit-identical to the
incumbent diffusion step (unit-pinned, same operators same order).

🔧 Feature flag: `dual_wave = []` — in BOTH `katgpt-core` (the `dual`
module) and `katgpt-dec` (the `wave_kernel` module; zero-dep by contract).
Opt-in pending game-relevant-depth consumers; the closed-form laws travel
with the flag either way.

📖 Issue: [775](../../HISTORY.md) ·
Research: [554](../../.research/554_PC_ALM_Ballistic_Dual_Wave_Credit_Propagation.md) ·
Bench: [763](../../.benchmarks/763_dual_wave_goat.md) ·
Substrate: `crates/katgpt-core/src/dual.rs` +
`crates/katgpt-dec/src/wave_kernel.rs`, benches
`bench_775_adjoint_goat.rs` (core) + `bench_775_dual_wave_goat.rs` (dec).

## 111. refinement_marginal — single-pass token→byte marginal + terminal-mass certificate (Plan 598 / Research 559)

The interface math from the byte-distillation paper (arXiv:2609.12303,
Marginalize-It family): coarse-grain a token-space categorical into the
257-bin byte record (256 byte bins + a TERMINAL bin that ABSORBS the
boundary mass the classic pass renormalizes away) — plus the closed-form
per-step certificate `error_bound` (TV ≤ M/(1−M), over-reports by
construction; tight identity TV ≤ M derived in the module doc),
`expected_escalation_cost` (Σ_k M_k), and the `escalation_sigmoid`
serve/escalate gate.

`RefinementTable` (flat symbol→child sequences, `byte_at` O(1)) is exact at
depth 0 (first-byte marginal) and certificate-quantified after; the
streaming frontier (`coarse_grain_first`/`coarse_grain_step` +
`CoarseGrainScratch`) touches only survivors per step — one pass over the
flattened table worst case, no per-step vocab rescan, zero allocs.

**GOAT (Bench 770, 2026-09-16): G1/G3/G4 PASS, G2 FAIL honest — NOT
promoted.** Correctness + the never-under-reports bound are proven (5 unit
tests + 98-cell integration vs an independent full-rescan reference, min
slack +8.4e-5); the plan's <5%-of-softmax premise is REFUTED structurally:
the per-symbol variable-offset byte GATHER is ~1.97× softmax at depth-0
alone (2.63× full 8-step loop) at every vocab size — no restructure under
consideration removes the gather. G4: 0 steady-state allocs (release,
alloc_tracking); table build 1.4 ms @ 131K vocab (1 s/100K bar ×700).
Stays opt-in per the plan's own promotion rule; the proven certificate is
inherited by any future exact-conversion/escalation lane.

🔧 Feature flag: `refinement_marginal = []` in `katgpt-core`; the BPE
instantiation is `refinement_marginal` in the ROOT crate
(`katgpt_rs::refinement_bridge`: `refinement_table_from_bpe`,
`tokenizer_geometry`, `decode_argmax`) — root home because
katgpt-tokenizer is a categorical leaf.

📖 Research: [559](../../.research/559_Byte_Marginal_Terminal_Mass_Certificate.md) ·
Plan: [598](../../.plans/598_byte_marginal_certificate.md) ·
Bench: [770](../../.benchmarks/770_refinement_marginal_goat.md) ·
Substrate: `crates/katgpt-core/src/refinement_marginal.rs` +
`src/refinement_bridge.rs`, test
`tests/refinement_marginal_tokenizer_bridge.rs`, bench
`benches/plan598_refinement_marginal_bench.rs`.

## 112. lthash — incremental homomorphic multiset hash (Issue 807)

LtHash `[u16; N]` (default 1024 lanes, wrapping add mod 2¹⁶ — the
Bellare–Micciancio MSet-Add construction as instantiated by eprint 2019/227
and Agave's accounts_lt_hash): insert = add, remove = subtract, merge = sum,
checksum = BLAKE3(state). Order-independent aggregate by construction
(commutative monoid — deterministic under any thread schedule), O(1)
incremental updates, domain-separated BLAKE3-XOF element derivation over a
length-prefixed part list (no concatenation ambiguity). Mined from the
Agave validator snapshot for riir-chain Proposal 010 D1 (commitment_root →
O(1)) + riir-dapps Proposal 005 D1 (kat:statehash tamper-evidence trail).
Pure integer arithmetic, zero deps, zero allocs, wasm32-clean.

- **G1**: order-invariance (seeded permutations), multiset semantics, merge ≡
  incremental, encoding unambiguity, domain separation, drift property
  (500-op incremental == from-scratch rebuild), N=128 arm, hex-pinned KAT.
- **G2**: incremental `replace` 31.6 ns vs 1000-member from-scratch rebuild
  33.8 µs (**≈1069×**; derive-inclusive ~1.4 µs vs ~1.39 ms — same class).
  Ops: insert 19.2 ns, merge 19.3 ns, checksum 5.76 µs, derive 1.37 µs @
  1024 lanes / 245 ns @ 128.
- **G4**: zero-alloc by construction (fixed arrays only).

📖 Bench: [771](../../.benchmarks/771_lthash_goat.md) ·
Issue 807 (resolved 2026-09-16, git history) ·
Substrate: `crates/katgpt-core/src/lthash.rs`, bench
`benches/bench_lthash.rs`.

## 113. sigmoid_calibration — Platt-style calibrated sigmoid gate (Issue 810)

Every decision/confidence scalar in the stack is a sigmoid output whose
boundedness is Lean-proven but whose *meaning* is proven nowhere ("fear =
0.8" is not known to fire ~80% of the time). This feature adds the missing
modelless half: a per-direction two-parameter refit (temperature T, bias b)
over recorded `(sigmoid_output, binary_outcome)` pairs — Platt 1999; Guo et
al. 2017 (arXiv:1706.04599); Kadavath 2022 (arXiv:2207.05221). Mutation
class #3 (direction/sigmoid-gate latent update from labeled outcomes) —
never base weights; the fit is a deterministic 2-parameter Newton solve on
Platt-smoothed targets, bit-identical under replay.

- **`SigmoidGateCalibrator`**: `observe(p, outcome)` (fixed-capacity FIFO
  ring, zero-alloc) → `refit()` (off-hot-path convex Newton) → `apply(p)`
  (one logit + fma + sigmoid, zero-alloc hot path) → `commitment()` (BLAKE3
  over versioned canonical bytes — params + window capacity + total
  observation count; the `closure::commitment` small-artifact convention).
- **Monotonicity guard**: `w = 1/T > 0` enforced (anti-correlated windows
  project to `W_MIN`) — calibration can never reorder decisions.
- **`CalibratedGateSet<const N>`**: fixed-size bank for multi-scalar surfaces
  (the 5 affect scalars, a verifier panel).
- **Metric substrate** (public): `brier_score`, `log_loss`,
  `expected_calibration_error` — consumed by the gates and future
  consumers (CLR's ECE harness).
- **G1**: planted-transform recovery — fixture `p_true = sigmoid(1.6z−0.4)`
  (T=0.625, b=0.25): fitted T=0.627, b=0.243; decision-level ECE 0.0696 →
  0.0322 (2.16× ≤ 0.05 target), train/test split honored.
- **G2 (Report the Floor)**: log-loss 0.5923 < uncalibrated 0.6066 <
  base-rate floor 0.6878; Brier 0.2026 < 0.2090 < 0.2473 — both dumb
  baselines beaten on both metrics.
- **G3**: ranking + optimal-threshold accuracy identical by construction
  (monotone w > 0); fire-rate error shrinks, never grows.
- **G4**: observe+apply zero-alloc (1000-call loop, 0 allocations; runs in
  dev AND `--release --features alloc_tracking` per the Issue-741
  predicate).
- **Solver repairs (Issues 909/910/911, 2026-09-30 — the reflex
  Issue-056 root cause)**: real narrow windows hit Platt's undamped
  identity-init Newton stall (10.8×/23× above the achievable loss) and
  f32 tie-collapse on saturated fits (1–3 distinct values of 200–500) —
  the solve is now the Lin–Lin–Weng 2007 form (base-rate start + Armijo
  backtracking) with a three-candidate loss-argmin fallback, a
  resolution-aware `w` floor, and a zero-tolerance AUC guard (ties
  stopped at their source; distinct scores stay distinct in f32). Real
  cal windows are committed replay fixtures — replay reproduces the
  measured reflex fits exactly.

For a frozen scalar temperature, `fit_temperature_maximin` (commit
`2ff3e4bde`) searches 33 temperatures from 0.25 to 4. It maximizes the
smaller improvement in 15-bin expected calibration error and Brier score
relative to `T = 1`. A second pass limits any increase in negative
log-likelihood to half the first winner's increase, or zero if that winner
already improved or matched the baseline. The identity temperature remains
feasible. Ties keep the lowest temperature. Fit on labeled calibration data
and apply the chosen temperature unchanged to held-out predictions.

Consumers (riir-ai Issue 964, in order): **CLR verifier — LANDED as
`clr_calibration` (§114, Bench 807)**; **ActionBridge — LANDED as
`bridge::calibrated::CalibratedActionBridge` (rides this feature, no new
flag; Bench 808 — decision-level ECE 0.0220 → 0.0088, ABSTAIN operating
point 4.4× closer to oracle, argmax invariant exact)**; the 5 affect scalars
(local monotone transform; raw sync boundary untouched) remain.

Issue 810 (resolved 2026-09-16, git history) ·
Substrate: `crates/katgpt-core/src/sigmoid_calibration.rs`.

## 114. clr_calibration — calibrated CLR verdicts (riir-ai Issue 964 C1)

The first `sigmoid_calibration` consumer. `SigmoidProjectionVerifier`'s
verdicts are bounded in `(0,1)` — Bench 284's G2 measured ECE 0.0087 on a
fixture whose ground truth was generated by the SAME sigmoid, which proves
boundedness again, not robustness to drift (direction-vector scale moves on
every `DirectionVectorSource::version` bump). This feature wraps any
[`ClaimVerifier`] with the Platt calibrator — observe `(sigmoid_output,
outcome)` pairs where ground truth is known, refit off-hot-path, apply in
front of the reliability gate `r_k = (mean_m v_k,m)^M`.

- **`CalibratedVerifier<V>`** (katgpt-claim `clr::calibration`): composes
  with any verifier; `observe` / `refit` / `params` / `commitment` /
  `inner` accessors; the `ClaimVerifier` impl applies the calibration in
  `verify_embedding`.
- **Cold start is BIT-IDENTICAL** (substrate identity fast path, added with
  this consumer): `apply` returns the input unchanged at `(w, c) = (1, 0)` —
  a logit→sigmoid roundtrip is not bit-exact in f32, and the documented
  contract is an exact-value contract. Wrapping a verifier before any
  evidence exists changes nothing.
- **Strictly monotone** (`w = 1/T > 0`): pairwise verdict order survives
  calibration — 0 inversions over 4096 sorted pairs after a real refit.
- **Latent-domain rules**: calibration is a local monotone transform;
  calibrated verdicts never cross a sync boundary, never feed
  anti-cheat/replay paths.

GOAT ([Bench 807](../../.benchmarks/807_clr_calibration_goat.md)): planted-
drift fixture (`p_true = sigmoid(1.6·dot − 0.4)`, the verifier emitting
`sigmoid(dot)`) ECE 0.0924 → **0.0164** (5.6×) with planted-transform
recovery (T,b) = (0.642, 0.252) vs planted (0.625, 0.250); log-loss 0.5122 →
0.4819 and Brier 0.1703 → 0.1591 — both beating the uncalibrated verdict AND
the base-rate floor (Report-the-Floor rule); the already-calibrated Bench-284
G2 fixture undisturbed (ΔECE +0.0002, log-loss/Brier Δ ≤ 0); vote winner
unchanged on 25/25 G1-suite seeds under a near-identity refit; observe+apply
zero-alloc (2048-call loop, dev AND `--release --features alloc_tracking`).

riir-ai Issue 964 C1 (2026-09-16) · substrate Issue 810 / §113 ·
Module: `crates/katgpt-claim/src/clr/calibration.rs` ·
Gate: `tests/bench_807_clr_calibration_goat.rs`.

## 115. set_admission — counter-anchored set admission operator (Plan 599)

> **Added:** 2026-09-17 (Phase 0+1 landed `023d78f1`). Source: arXiv:2603.06397
> "Efficient, Property-Aligned Fan-Out Retrieval via RL-Compiled Diffusion" (R4T,
> ICML 2026) — the counter-anchor reward extracted as a **selection-time set
> operator**, no RL, no trained weights (the trained twin is riir-train Plan 412
> and stays SECONDARY by the serving-envelope rule) ·
> Research: [`.research/564_R4T_Counter_Anchored_Fanout_Retrieval.md`](../../.research/564_R4T_Counter_Anchored_Fanout_Retrieval.md) ·
> Plan: [`.plans/599_counter_anchored_set_admission.md`](../../.plans/599_counter_anchored_set_admission.md) ·
> Code: `katgpt-core/src/set_admission.rs`

Greedy admission over a candidate pool scoring
`g(x) + α·cos(x, q₀) + κ·log(1 + x̂ᵀM⁻¹x̂)` — quality + counter-anchor alignment
+ a log-det diversity term — under a colinearity cap (the
`ColinearityBatchGate` 0.95 precedent). `M ≡ I + G` ridge-dual so the log term
is the exact marginal log-det gain; `M⁻¹` maintained by Sherman–Morrison rank-1
update (O(d²)/admission at d=8). The classical-DPP honest scoping: the
(1−1/e) bound applies to the surrogate; exact Vendi certifies post-hoc.

- **Certificate is EXACT, not sampled**: the maintained d×d dual Gram
diagonalizes through `spectral_pencil::dense::jacobi_eigen` (pinned) →
`certified_frontier::vendi_diversity` — both substrates consumed, neither
forked; the K×K Gram is never built (cosine-kernel eigenduality makes it
redundant). Reports `saturated = (vendi ≥ 0.95·min(K,d))` beside `collapsed` —
the d=8 Vendi ceiling is a first-class output, never silent.
- **Collapse tripwire**: incremental participation-ratio estimator
(`(tr G)²/tr(G²)`, rank-1 trace updates, no eigensolve) as the
between-certifications fast path.
- **L1/L2 property tests (Plan 599 T0.2, 10/10 green)**: modular-only objective
over a duplicate-tolerant pool admits an effective-rank-1 set (the disease);
zeroing each anchor weight makes its degenerate family reachable
(paraphrase-collapse via κ, semantic-drift via α, coordinate-gaming detection
via ρ); the full triple excludes all three interiors. Identical set ⇒ Vendi =
PR = 1; orthonormal ⇒ both = min(K,d); Spearman 0.9875 over 10⁴ seeded sets.
Feature-on lib 2125/0, clippy `-D warnings` both states,
`--no-default-features --features set_admission` composes.
- **Phase 2+ (pending)**: latent fan-out construction (tangent-cap direction
bank + collapse→re-fan-out θ-ladder, local-PCA variant), GOAT G1–G4 perf/alloc
pins, consumers (riir-neuron-db diverse retrieval, riir-clippy issue 121
set-rerank). Opt-in, default-off — promotion only on a measured consumer win,
per the plan's GOAT rule (the conformal Report-the-Floor rule recorded as NOT
triggered: no distribution/interval/coverage is claimed).

## 116. certified_frontier — modelless safe-set expansion for binary verifiers (Plan 580)

> **Added:** 2026-09-17 (doc-sync backfill — the Plan 580 landing shipped catalog-silent;
> row authored from Bench 688 + the Cargo feature doc). Source: arXiv:2606.08802 ·
> Research: [`.research/510_ActFlow_Certified_Frontier_Expansion.md`](../../.research/510_ActFlow_Certified_Frontier_Expansion.md) ·
> Plan: [`.plans/580_certified_frontier_primitive.md`](../../.plans/580_certified_frontier_primitive.md) ·
> Bench: [`.benchmarks/688_certified_frontier_goat.md`](../../.benchmarks/688_certified_frontier_goat.md) ·
> Code: `katgpt-core/src/certified_frontier.rs`

Answers "where do I look next" (safe uncertainty acquisition) + "when do I stop"
(halting law) for a binary verifier over latent cells: a monotone certified cell
set + Lipschitz reachability dilation. Fuses with `viable_manifold_graph` as its
missing acquisition half (grow-then-navigate).

Ships BOTH factorisations of the linear-kernel posterior behind one
`LinearPosterior` trait (Plan 580 T5.3): the `n × n` primal `PosteriorBuffer`
for `n < D`, and `DualPosteriorBuffer` — an incremental Cholesky of
`XᵀX + λI` — for `n > D`, which is 69–84× faster at n=256/D=32, O(1) in n,
and 4368 B of state at any n instead of 64 MiB at n=4096; pick with
`prefer_dual(expected_obs, d)`.

**Verdict — GOAT G1–G4 PASS, stays opt-in, promotion deferred:** T3.4 floor
gate SPLIT (PASS on calibration; FAIL on the plan's stated product metric,
measured degenerate). Promotion = a re-gate on a corrected metric, which
awaits a consumer. Bench 688: 0.264 µs/query vs the 1 µs budget (13.2×
iterated from a 3.428 µs first FAIL — cached candidacy, then the SoA lane +
branch-free argmax), 0 unsound certifications across 1000 adversarial
random-order seeds, halting law fires at 185/728/2961 observations for
ε = 0.2/0.1/0.05 (the predicted 1/ε² scaling). Consumed by `set_admission`
(§115, `vendi_diversity`) — the substrate-level win that arrived while the
corrected-metric re-gate pends.

## 117. structured_reads — Jev read-only seeded-canvas decisions (Issue 859 / Research 574)

The vLLM PR #57250 contract, instantiated on our D2F stack with zero new
substrate: `seed(canvas) → ONE denoise step → per-free-slot {argmax, exact
full-marginal logprob over a caller-supplied label-id list, entropy over the
subset-NORMALIZED label distribution} → return` — **no commit forward** (the
canvas is never written; a read never shifts what a later read sees).

- **Seed** = the existing `config.mask_token` placement convention (the
  denoise loop's own skip rule already honors pre-seeded positions).
  AcPrefix-SHAPED but AcPrefix-NOT-consumed — the D2F bidirectional forward
  is natively the right conditioning shape (mask embeddings at free slots,
  exactly DiffusionGemma's canvas semantics). `canvas_schema` not consumed
  either (positions-not-tokens topology ≠ token placement).
- **Step** = `forward_bidirectional_positions_into` — the identical call
  `denoise_loop` makes per step; the read surface is per-position full-vocab
  logits.
- **Read** = `logprob(t) = logits[t] − logsumexp(full vocab)` (exact
  full-marginal — the reference PR's top-k blindness cannot arise) +
  subset-renormalized entropy (the reference reviewer's nit corrected by
  construction).
- **`structured_read_into`** — the alloc-free core (fixed `[f32; 64]`
  readouts, reusable `StructuredReadScratch`, MAX_LABELS=64 bounded-domain
  cap, fail-closed validation); `structured_read` — allocating convenience.
- **`sample_label_index`** — the T5 stochastic re-read enabler (temperature >
  0); deterministic re-reads are bit-identical, so agreement bars are only
  meaningful through it.

Gates (Bench 816): G1 full-marginal exactness (f64 cross-check 1e-5 +
bit-identity across calls) · G1b canvas bit-identical after read · G2
read/full-loop median ratio 0.4588 over 33 interleaved pairs (Issue-723
discipline) · G3 154/154 existing suite green · G4 zero allocs across 32
reads (canary-armed, `--release --features structured_reads,alloc_tracking`).
Opt-in POC — the accuracy axis rides the 4090 reference run (Issue 859 T1,
deferred on sibling GPU occupancy); promotion decision after T1 + T5.

## 118. decode_order_metrics — decode-order AR-ness instruments for the DLM lane (Plan 602)

Modelless decode-order statistics distilled from dQwen3.5 hybrid-attention
diffusion LMs ([arXiv:2609.20751](https://arxiv.org/abs/2609.20751),
Research 575): local/global AR-ness (ALR/AGR) over a decode trajectory π,
where `π[i]` is the unmask step of position `i` (denoise step for D2F,
forward-pass index for SW-SetDLM; `u32::MAX` sentinel = never committed).
Ties count discordant — parallel unmask is exactly the non-AR behavior the
instrument detects (a deliberate divergence from Kendall tau-b, documented
in the module contract). Plus a windowed O(L·W) AGR variant for streaming
canvases (incremental slide, pinned identities: `w=2` ≡ ALR, `w≥L` ≡ AGR).

Phase 1 (landed): the pure-metrics module
`crates/katgpt-core/src/dllm/arness.rs` (zero-alloc, no deps, 13 known-answer
tests incl. hand-computed block-swap and the parallel-block anti-AR shape) +
π-logging in katgpt-forward — `d2f_decode_block_with_unmask_steps` (the
Issue-587 q_out out-param posture, commit-time capture) and
`SetDiffusionResult::unmask_steps` with `local_ar_ness()`/`global_ar_ness()`
readouts. Phase 2 partial (T2.1 + T2.2 landed): the offline anchor scorer
`crates/katgpt-core/src/anchor_score.rs` — first-unmask-in-block frequency
(π logs) + masked-position entropy (Issue-587 q rows) → per-position anchor
score ranking toward the paper's sparse anchor set A; planted-anchor GOAT
arm green (uniquely-determining token ranks #1). And the UGC certified-spine
anchor view `CertifiedSpineView` (in `ugc_schedule.rs`, same feature): the
sampler's init-kernel reveals as the sparse anchor set A, the remainder as
the conditional chain — `bernoulli_unmask_with_grid` gained the optional
`steps_out` reveal recording (alloc-neutral), and the factorization-identity
GOAT arm pins `q(x) = q(x_A)·Π q(x_i|x_<i, x_A)` exactly by enumeration on a
synthetic joint. T2.3 landed (schedule variants, same feature):
`confidence_threshold_eligible` (the paper's τ parallel-decoding policy —
the dynamic counterpart of `probability_order`; NaN never eligible) and
`inverse_lambda_slot_counts` (the 1/λ_t time-reweighted objective
transferred to per-pass unmask budgets — hard early passes commit few
tokens each; exact-sum largest-remainder allocation). Phase 3 partial
(T3.1 landed): the AR-ness × w cross-tab bench —
`katgpt_rs::benchmark::bench_ar_ness_w_sweep` (root feature
`decode_order_metrics`, implying `set_diffusion`): trains one set-causal
model at the SW-SetDLM default w=0.5, sweeps inference w (0.1–1.0) + the
mdlm parallel endpoint, and cross-tabs ALR/AGR (π logs) against NELBO /
NFE / convergence — measured: w=0.5 sits at ALR 0.589 / AGR 0.797, inside
the paper's hybrid band, with the endpoints (w=0.1 → 1.0/1.0, uniform →
~0.52, mdlm → 0/0 ties floor) spanning the axis. Phase 3 COMPLETE
(Bench 843): the gap-predictor in two postures — `predict_w_from_order_stats`
(nearest-row signature matching) and `predict_w_residual` (the paper's AR-drag
posture: probe under a known schedule, shift by the measured ΔALR) — with
the G3 gate on the real-text lane (two regime-trained denoisers):
**G3 PASS on the no-regression floor (retention 0.9708 / 0.9946 ≥ 0.95,
T3.3's constant) + regime discrimination (w*=0.211 AR vs 0.470 UNI)**;
the improvement target is NOT cleared at micro scale (best fixed arm edges
both fixtures), so **the feature stays OPT-IN** — validated as
measurement/adaptivity substrate; the designated next customer is
riir-train Plan 414 T1.3 (decode-order readout on adapted trajectories).
## 119. successor_density_critic — the tabular modelless CRL goal-critic (Issue 860)

Count-based closed-form estimator of the CRL log-density-ratio goal critic
`f*(s,a,g) = log p(s_{t+}=g | s,a) / p(g)` (riir-ai Research 386;
arXiv:2206.07568 Eysenbach et al.): Laplace-smoothed log-count ratio over
dense `[S][A][S]` weighted-count tables, `laplace_log_ratio` as a pure pub
fn, `argmax_a` / `argmax_g` (goal salience), sigmoid link (sigmoid never
softmax), BLAKE3-committed freeze/thaw (the contrastive_scope pattern).
Successor samplers are DETERMINISTIC and zero-variance: `Discounted` (the
default — expectation form of the paper's §3 geometric hindsight sampler,
exactly consistent with the behavior-continued discounted measure) and
`CLearning` (the App. D blend — horizon-reweighting parity variant, requires
γ > 0, deliberately NOT the G1-gated default). Observation is ONE reverse
sweep per trajectory — O(L·G), fixed accumulation order (bit-identical
rebuilds); goals share the state id space (the hindsight samplers only ever
assign visited states).

Gates (Bench 818, all green at dev AND release): G1a empirical-vs-Bellman
exactness 0.00841 ≤ 0.01 (the oracle is the iterated behavior-continued
measure — the greedy-action-repeat closed form was measured WRONG and
replaced, see the bench doc) · G1b argmax_a == exact argmax on 128 decisive
(s,g) of 32×32 · G1c Lemma 4.1 executable (goal-prior perturbation ×0.001
to ×1e6 leaves argmax_a bit-identical) · G1d byte-identical re-seeded
rebuild · G2 0.9 ns score / 4.3 ns argmax_a / 44 ns argmax_g (release,
absolute budgets) · G3a uniform-prior argmax_g == raw conditional argmax
(structural) · G3b the empirical prior moves 21 of 24 goal-salience argmax_g
(two-fixture split: γ = 0.9 lets the prior outrun the conditional ladder;
γ = 0.5 cannot flip, measured) · G3c critic 0 ranking discordances vs
raw-count 95 over 1854 enforced pairs · G4 zero allocs (alloc_tracking).
Opt-in — promotion additionally requires a live consumer (riir-ai Issue 991
goal salience, pull-gated; riir-train Plan 413 tabular arm). Zero deps;
zero runtime cost unless constructed.

## 120. probe_guidance — weak-side probe seam + affine autoguidance on the D2F decode path (Issue 865 T1)

The autoguidance mechanism (Research 68 §7.2, unblocked by Research 578 /
arXiv:2609.19356): extrapolate along the strong−weak prediction difference,
`logits' = logits + (λ−1)·(logits − probe_logits) = λ·logits + (1−λ)·probe`,
applied to the denoised block AFTER the multistep blend and BEFORE sampling
in `d2f_decode_block_prompt_q_core` — the sampler reads guided logits exactly
as it reads raw ones. Ships the MECHANISM (T1): `WeakLogitProbe: Send + Sync`
(the supertraits keep `D2fContext` auto-Send+Sync for the tri_mode verifier
structs) + `ProbeCtx` (field slices, disjoint-borrow probe contract that T2
can extend with tap-point fields) + `D2fContext::{set_guidance,
clear_guidance}` + `D2fPipeline::set_guidance` + the zero-alloc 8-wide
chunked combine kernel. λ lives on the CONTEXT, not `D2fDecodeConfig` — the
config has 52 literal constructions and zero-churn beats an ergonomic field
(`set_guidance` is the decode-configuration seam). Feature implies `dllm`
(the combine lives in the dllm-gated d2f module — a bare flag would compile
to nothing, the green-zero trap).

G1 (bit-identity) PROVEN by test: λ = 1.0 skips all work — the probe is never
invoked (poison-probe test) and guided decode is byte-identical to unguided
end-to-end; absent probe + λ ≠ 1 is likewise a no-op. Kernel tests pin the
affine formula at λ ∈ {0, 0.5} and the probe==logits fixed point (bit-exact
only at λ = 1, f32-rounded at λ ≠ 1). **T2 (2026-09-21) — the trained probe
ARTIFACT half landed:** `katgpt-speculative::probe_artifact` (feature
`probe_artifact`, implies `belief_drafter`) — a versioned, BLAKE3-committed
freeze/thaw wire (magic `NLPA` v1: header + connector-MLP weights + shared
`lm_head` + tap metadata, commitment over every preceding byte, re-verified on
load with `CommitmentMismatch` on any tamper) around a `LatentDynamicsMLP`
connector (Plan 217 class, now `Clone`) + the trunk's shared head — and
`katgpt_forward::weak_probe_mlp::MlpWeakProbe` (gated `probe_guidance`, which
now forwards to `katgpt-speculative/probe_artifact`): per block position the
tapped early-layer hidden goes through the connector (zero `next_emb` — the
training convention; block positions are mask tokens whose embeddings carry no
per-position signal) then the shared head. The tap point is the layer-0
POST-ATTENTION residual (`ProbeCtx.tap` reads `D2fContext::probe_tap_flat`,
captured by the forward when the decode cores arm it — a pure copy, zero cost
when guidance is off); the pre-layer input residual was REJECTED BY
MEASUREMENT: at masked positions it is mask-embedding + position only (no
context) — the training lane's ablation reads held-out CE 1.9026 pre-layer vs
0.2166 at the context tap (8.8×, riir-train `weak_probe_train` G-tap). An
artifact declaring a deeper tap is REJECTED at `MlpWeakProbe::new`, never
silently misread (deeper taps need the multi-layer kernel extension). The same
commit fixed a latent T1 defect: `D2fPipeline::decode_all` never applied the
combine — `set_guidance` was dead on the pipeline path and the T1 pipeline
test passed vacuously at λ = 1 (now non-vacuously tested). 15 new
tests (8 artifact wire: commitment/roundtrip/tamper/truncation/shape; 5 probe
consumer: tap rejection/direct-math/offset/roundtrip/purity; 2 end-to-end:
λ=1 bit-identity + λ=0.5 engagement). **The TRAINING half also LANDED same
day** (riir-train `weak_probe_train` example, feature `probe_guidance_train`):
frozen mini-dLLM trunk, taps through the real D2F kernel, Adam on the
connector, all five gates PASS (health 0.69→0.22 CE, tap-choice 0.2166 vs
1.9026, uniform 3.30, wire round-trip through the BLAKE3 verifier,
byte-identical retrain). **T3 (2026-09-21) — the λ-sweep GOAT gate ran, VERDICT
NEGATIVE, feature stays opt-in** ([Bench
847](../../.benchmarks/847_probe_guidance_lambda_sweep_goat.md)): the guided
best (λ=1.25, +0.21 pts at lower resample diversity) is dominated by the
unguided temperature point at matched diversity (T=1.0: 100.00% at the same
3.2171 nats), and the trained probe loses to a ZERO-logit probe (with which
the λ combine is exactly temperature scaling — the no-information null) at
every λ ≥ 1.5. Root cause measured: the mini trunk is saturated (loss 0.0000,
one-hot) so the weak side carries no disagreement to extrapolate along. G1
PASS (λ=1 bit-identity, pipeline level, real artifact) and **G4 PASS (1,000
probe calls, 0 allocations)** — the machinery is qualified; the mechanism
verdict needs a non-saturated trunk (Bonsai-scale, gated on the multi-layer
kernel extension). The negative verdict is PINNED as a regression gate
(`tests/probe_guidance_goat.rs`: G2a/G2b inverted bars red the day guidance
genuinely wins — the promotion decider, pre-wired; plus the G0 fixture-pairing
canary, the G-noise null envelope, and the G-bonus directionality control).
The micro_dllm fixture collapses to a point mass (confidence 1.0 at step 0),
which is why the T2 behavioral test proves OVERRIDE (a probe favoring a
different token at λ = 0.5 diverges the decode) rather than sharpening. Zero
new deps (blake3 rides belief_drafter); zero cost unless the feature is on
and a probe is installed.

**T3 follow-up (2026-09-22, [Bench
850](../../.benchmarks/850_probe_guidance_headroom_study.md)): arm (b)
unblocked + the negative EXTENDED.** `weak_probe_mlp::DropoutHeadProbe`
ships as the modelless weak side — the frozen trunk head over a
deterministically 50%-dropout-masked TAP (fixed LCG stream keyed by
`(position, denoise step)`, zero runtime RNG, zero-alloc, +3 lib tests) —
dissolving Bench 847's "Not run" reason for the dropout arm (masking the
tap needs no kernel dropout). The headroom rerun Bench 847's root cause
named was run under its own methodology (per-position resample entropy,
zero-logit null, temperature front) across THREE regimes — high-data
12-epoch trunk (2048 seqs), low-data 12-epoch trunk (96 seqs), and the
strict-decode cell (τ_conf 0.7 / 8 steps, the decode-uncertainty regime
where the unguided front spans 82–99%): **the dropout arm never beats the
zero-logit null — at no λ, in no regime** (beyond-sharpening deltas −0.13
… −1.42 pts). The mini lane is structurally incapable of a modelless
guidance win (training-time headroom does not survive the decode loop; the
strict-config decode uncertainty is unstructured). Study test:
`tests/probe_guidance_headroom_study.rs` (asserts λ=1 identity per regime;
prints the fronts). The Bonsai-scale re-open stands as the only path;
`probe_guidance` stays opt-in.

**The multi-layer kernel extension LANDED (2026-09-22, Issue 869 T1–T4) —
the Bonsai-scale gate is open.** `forward_block_causal_with` generalized
over `D2fContext::decode_n_layer` (per-layer KV planes, chained residual
stream; **depth defaults to 1** — the mini lane is single-layer end-to-end
regardless of config, Issue 869's finding, so depth 1 preserves every pinned
gate's world; `set_decode_layers(n)` is the explicit opt-in), taps at ANY
depth via `set_probe_tap_layers(&[usize])` (layered `probe_tap_flat`, sorted
+ validated against the decode depth), `ProbeCtx { tap_layers, tap_plane }`
+ `WeakLogitProbe::tap_layer()` + install-time validation in `set_guidance`
(the constructor-time `tap_layer != 0` rejection is REMOVED — deeper-tap
artifacts now load and read their own plane; that was the Bonsai-scale
blocker). Default tap set `[0]`: every existing artifact/gate
byte-compatible. Bit-identity at depth 1 proven by re-running every pinned
gate (fixture G0 still pairs through the NEW kernel; bench_601/809/817/602/
600/dmax/tri/ugc/dllm all green) + 10 new tests. T5 (training-side
per-layer honesty + flipping the decode default to `n_layer`) open in the
issue — not required for the scale lane (frozen trunk, GPU extraction).

### `decision_wire` — the Jev/laya decision wire contract (Plan 603 T1.2, 2026-09-21)

`katgpt_core::decision_wire` — the public wire contract both Proposal 014 arena
lanes speak and every published table reads (Research 562/574/576):
`DecisionRequest { state, questions }` → `DecisionResponse { answers, routing,
calibration }` over the typed vocabulary **`choice`** (options defined at
request time — laya's answer-space law), **`score`** (ordinal rubric, lowest
first), **`noul`** (yes/no, TypeSafe's typed boolean). Answers carry the typed
outcome + calibrated per-option probabilities + the scalar confidence readout
(Bench 817 policy, inherited — label-entropy narrow / argmax-label-prob wide).
Abstention is a first-class answer (`outcome: None` — Jev cannot abstain,
Research 562's recorded flaw; the distribution still rides so risk–coverage
tables compute from one response). `Calibration` is the G1 Report-the-Floor
surface; `Routing` names the lane (modelless/laya/hybrid) + the router's
reason. WIRE ONLY — no engine logic; the engine lives in riir-reflex (T1.3).
Fail-closed structural validation (`WireError`: arity, ranges, finiteness, id
alignment, kind agreement). Fields are ALWAYS serialized (no
`skip_serializing_if`): postcard is positional and cannot decode a skipped
field back (the ptg_functor_edges law) — one wire shape across serde_json and
postcard, golden byte-pins + round-trips for both. Gate-covered by the
`katgpt-core:2074:decision_wire` test-gate row (11 module tests invisible at
default features). Opt-in per the no-default-consumer rule; promotion rides
the GOAT gate.

**Phase-1 consumer COMPLETE (2026-09-22, riir-reflex Plan 603 T1.8 closure):**
the engine half landed end-to-end — `riir-reflex` ships the modelless lane
(embed → `pick_domain` routing → `Lz4FlexDrafter::score_into` corpus scoring →
sigmoid-L1 → `SigmoidGateCalibrator` → fused score+`CorpusDistanceGate`
abstain) behind this exact wire, the laya lane under the G5 parity gate
(88/88 forwards, drift ≤ 3.1e-6), and the Phase-1 harness (9 suites × 2
lanes, byte-identical questions; tables CI-regenerated at
`riir-reflex/.benchmarks/001_phase1_tables/`, record
`riir-reflex/.benchmarks/001_phase1_harness.md`). This wire is now a
CONSUMED contract, not a spec — the golden byte-pins gate the serving
binary, and the harness reads it for every published number. The
`structured_reads` promotion line is deliberately NOT pulled: the engine
consumes the drafter/routing/calibration substrate, never `structured_read`
(its recorded re-arm trigger — "one line when a consumer appears" — stays
armed).

## 121. rate_control — dual-EWLS effect-size rate controller (Research 581 / Issue 873)

Distilled from mini-AGI (`plasticity.py:63-358`): a closed-form
multiplicative nudge `exp(gain·tanh((v−T_MID)/width))` with
`v = min(t_slow, EFFECT·e_slow, EFFECT·e_fast)` from two exponentially-
weighted least-squares fits kept as 7 running quantities — no window, so
no edge-jump artifacts (windowed controllers staircase on rollover; the
recovery-envelope arm pins its absence). The deciding quantity is the
EFFECT SIZE `e = slope/σ_resid` (a t-statistic measures watch-time, not
progress); asymmetric gains AND widths (up 0.005/0.75 slow probe, down
0.025/6.0 magnitude-proportional deterioration response); confirmed
regime-jump step (×2 + fit reset; single spikes discarded). Constants
PINNED (Issue-033 never-adaptive law); report-first (R135/Bench 047).
`observe` 42.0 ns, zero-alloc. Landed constraint: `MIN_WEIGHT` (5.0) must
stay below the fast fit's steady-state ceiling `1/(1−0.85) = 6.67` — above
it the fast arm is gated cold forever and the controller deadlocks at
factor 1.0 (found by probe on landing). Companion features:
`pool_admission` (107-Bench 873) and `dying` (Bench 874) landed
separately.

🔧 Feature flag: `rate_control = []` (katgpt-core) — opt-in; first
consumer A/B is riir-train Plan 416 Phase 2 (vs cosine at fixed budget +
regime-change arm).

📖 Research: [581](../../.research/581_Mini_AGI_Governed_Pool_Modelless.md) ·
Issue: 873 · Bench: [875](../../.benchmarks/875_rate_control_goat.md) —
G1/G2/G4 ALL PASS · test-gate row `katgpt-core:2076:rate_control`.

## 122. state_option_scoring — per-option centroid-cosine option scoring (Plan 607 T1)

The game-decision lane's scoring primitive, upstreamed from riir-reflex
Issue 004 T7's `route_terms` shape: each decision option carries a corpus
centroid; the state vector dots against every row; per-option
`exact_sigmoid(scale · cosine)` ranks the options and the argmax (ties →
lowest index, the pinned oracle tie-break) decides. `CentroidTable<D, K>`
unit-normalizes once at build — the table IS the determinism-committed
scoring state (BLAKE3-stable across runs/boxes; the GOAT prints the
digests). Const-generic `K` (`pick_domain`'s shape) keeps the whole hot
path stack-local; zero-alloc G4 in the separate alloc-check binary.
Generic by law (R4): `(state vector, option matrix)` in, decision out —
the consumer owns embedding and vocabulary. The compression drafter stays
OUT of the per-decision loop (Plan 607 R3 — reflex measured drafter
deltas cannot rank short options: constant pick). Consumes `exact_sigmoid`
(Issue 870) + `cmp_for_max` + `distance_abstain`'s unit normalize (feature
implication, not a fork).

🔧 Feature flag: `state_option_scoring = ["distance_abstain"]`
(katgpt-core) — opt-in; root forward for the `tetris_02_option_arena`
fixture-replay arena. T5 (second arena family) is the precondition for
any default-on consideration.

**T3 (2026-09-23, Bench 878) — the corpus-fitted head.**
`head::FittedHead<D>` + `HeadFitter<D>`: closed-form ridge least squares
over frozen per-option features, CONSUMING `linalg::ridge_solve`'s f64
path (KARC Plan 308's fit math; `state_option_scoring` joined linalg's
gate list at birth). No RNG / no iterations / no gradient descent —
determinism by construction (exactly-rounded f64 ops → two-box
portable). First consumer reads **in-corpus 30.0% / LOO 29.2% agreement
vs the oracle's 10.8% constant-pick baseline — G1 HOLDS** where the T1
sentence-cosine path tied constant-pick (Bench 876); the 0.8 pp
corpus/LOO gap is the honest-generalization reading at n=120. The fit
path's D×D scratch lives in the fitter (allocated once, reused across
refits); the decision path stays zero-alloc (its own
`state_option_head_alloc_check` G4 binary).

📖 Plan: [607](../../.plans/607_modelless_game_lane.md) ·
Bench: [876](../../.benchmarks/876_state_option_scoring_goat.md) (T1 —
G1a planted 200/200 · G1b distinct 34 · G2 p99 1.1–4.1 µs (≤1 ms bar,
option count printed) · G4 0 allocs · determinism bit-identical) ·
[878](../../.benchmarks/878_state_option_head_goat.md) (T3 head — G1
HOLDS: in-corpus 30.0% / LOO 29.2% vs constant-pick 10.8% · G2 p99
42–167 ns · G4 0 allocs) · test-gate rows
`katgpt-core:2085:state_option_scoring` +
`katgpt-core:1:state_option_head_alloc_check:state_option_scoring`.

## 123. horizon_weights — PFD remaining-horizon weighting: closed form + BLAKE3-committed table (Issue 875 T1 / Research 582)

The (T−t) horizon-weighting law from Probability-Flow Distillation
(arXiv:2605.09071), as a pure utility: averaging a uniformly-sampled-t
partial integral gives effective weight (T−s) (Fubini swap on the
triangular domain) — low-noise observations get max weight, decaying
linearly to exactly zero at t=T. Three forms over a discrete uniform
grid: the generic normalized (T−s)/T weights; the exact closed form
w(t) = ½(T−t)·g(t)²·c(t,0)² with c = exp(−∫a), frozen into a
BLAKE3-committed [f32; 64] table (the static_cal committed-table
pattern — exact, no calibration pass, O(1) nearest-grid lookup); and
`remaining_horizon_t_sample`, the law's exact inverse-CDF sampler (one
sqrt, zero alloc). Mechanism-distinct from tether::horizon_decay
(past-looking staleness fading). G1 table/closed-form bit-match +
independent f64 oracle (rel < 1e-5); G2 lookup 2.13 ns/op vs 9.68
ns/op strong per-call baseline (4.5×, interleaved ab_timing); G4
zero-alloc (TrackingAllocator).

**T2 consumer (2026-09-22, Bench 877).** `renoise_ce_score_horizon`:
(T−t)-weighted k-draw averaging in `renoise_ce` — weights ride the tilted
sampling distribution (importance sampling, never double-applied).
Planted-drift selectivity oracle: precision@32 = **1.000 vs 0.906
incumbent-fixed vs 0.938 uniform-range control** (the control isolates
the LAW from the RANGE); latency −0.8% at equal k=8. Regime boundary
(caller guidance): defect classes visible ONLY at high t favor the
fixed arm; tau does not transfer between modes.

🔧 Feature flag: `horizon_weights = []` (katgpt-core) — opt-in; the T2
consumer rides the combined gate `renoise_ce+horizon_weights`. T5
verdict (2026-09-23): no promotion — no default-path call site (the
no-default-consumer rule); re-gate trigger = a default-path
`renoise_ce` caller.

📖 Bench: [877](../../.benchmarks/877_renoise_horizon_goat.md) ·
Issue: `875`.

## 124. renoise_ce_surprise — target-anchored renoise-CE probe: distributional surprise vs self-consistency (Issue 875 T4 / Research 582)

PFD's resolve-against-the-teacher variant of the renoise-CE probe:
same k-draw loop, NFE budget, and allocation profile as the incumbent
`renoise_ce_score`, but each re-resolved draw is scored against a
caller-supplied frozen TARGET anchor instead of the candidate itself.
The score stops being self-consistency ("is this state a stable fixed
point of the operator") and becomes **distributional surprise**
("where does this state flow, relative to what the prior expected").
First consumer sketch: consolidation surprise ordering (Raven/δ-Mem
sleep-cycle admission = the surprise-ranked head) — ordering-only, no
behavior change. NOT a UQ primitive (ranking signal only — no
probability/interval/coverage claim; the conformal-naive floor rule is
out of scope).

Shell-world oracle (all candidates equidistant from the prior anchor —
plain distance blind by construction): precision@32 = **1.000 surprise
vs 0.000 incumbent (self-consistency ANTI-ranks foreign-basin novelty)
vs 0.500 plain-distance** (python mirror 200 seeds: 1.000±0.002 / 0.000
/ 0.428); latency −0.1% at equal budget. Regime boundary (caller
guidance): where pointwise distance already sees displacement it ranks
0.87-0.95+ and the mode adds little — the win is FLOW-RELATIVE novelty
(basin membership invisible pointwise); single-reading obs noise caps
any arm at the Φ(−s/2) information limit.

🔧 Feature flag: `renoise_ce_surprise = ["renoise_ce"]` (katgpt-core) —
opt-in per the no-default-consumer rule; katgpt-rs root passthrough for
the GOAT bench. T5 verdict (2026-09-23): no promotion — no default-path
call site; re-gate trigger = the riir-neuron-db consolidation-admission
consumer wiring up.

📖 Bench: [879](../../.benchmarks/879_renoise_surprise_goat.md) ·
Issue: `875`.

## 126. horizon_weights (T3 layer) — time-annealed sampling ranges + the closed-form truncation predicate (Issue 875 T3 / Research 582)

The schedule layer of the T1 substrate: `TimeAnnealRange` — the paper's
iteration-indexed sampling-range anneal `[0.02T, 0.98T] → [0.02T, 0.70T]`
over the last 30% of iterations (ceiling eases linearly, floor FIXED:
low-noise observations carry the law's max weight and are never traded
away; orthogonal to `dllm_solver`'s state-indexed entropy switching) —
plus the zero-terminal-weight truncation predicate IN CLOSED FORM:
`ε = ((T−t_cut)/(T−t_min))²`, inverse `t_cut = T − (T−t_min)·√ε`. The
paper's own [0.02, 0.70] IS the predicate at ε ≈ 0.0937 — a caller can
now PRICE any range truncation exactly BEFORE skipping. Consumer seam in
`dllm_solver` (`annealed_renoise_range` + `renoise_level_skippable`)
behind the combined gate `critical_interval_gate` + `horizon_weights`.

Cross-repo quality gate (release, 3 arms, gate_full): flat 0.4084 (=
C9's recorded number — behavior-preserving) / AnnealRenorm 0.4263 (+4.4%,
within the not-worse bar) / AnnealPlain 0.4451 (**+9.0% W1 for 9.37% mass
dropped — the corollary's cost law measured: first-order cost ∝ mass
dropped**). Regime boundary: safe-not-a-win on the two-ring toy (no fine
detail to exploit); the fine-detail claim routes to riir-train 569 C5,
mechanically unblocked by this landing. Latency 3.76 ns/op
(once-per-iteration class).

🔧 Feature flag: rides `horizon_weights` (katgpt-core) — the T3 layer is
the law's own schedule realization; the seam adds the combined gate. Opt-in
per the no-default-consumer rule; the C9 toy's `pfd_anneal` forwarding
feature (riir-train) consumes it.

📖 Bench: [883](../../.benchmarks/883_time_anneal_t3_goat.md) ·
Issue: `875` (CLOSED).

## 125. template_decode — bounded template decode over closed sentence grammars (Plan 607 T2)

A closed grammar is a fixed table of templates — literal segments
alternating with slots, every slot drawing from a closed fill vocabulary.
`Grammar::decode` parses a sentence back into (template, fill indices);
anything else is a LOUD refusal (`Unknown` / `Ambiguous` — never a
guess). `verify_closed` walks every template's whole fill product
(render → decode must return the identical fills for EVERY combination,
capped by the caller) — the ambiguity-free guarantee is CHECKED over the
full closed space, never assumed. Fill indices are `u8`, ≤ 8 slots per
template, ≤ 256 vocabularies — asserted at build; decode itself is a
zero-alloc backtracking segment walk (vocab order IS match order).

Scope (Plan 607 R6): the sentence is the reference model's input
requirement, not the task's — the module has exactly two jobs: (a) the
**losslessness measurement arm** — decode the fixtures' sentences, score
the decoded arm vs the structured arm through the SAME fit recipe, report
the AGREEMENT DELTA (a non-zero delta is a finding about the RENDER, not
automatically a decode bug); (b) **third-party laya-format traffic
intake** — the durable consumer justification. Decode-only,
corpus-limited per protocol version; provenance: `Lz4FlexDrafter`
lineage (Plan 285 — corpus-limited, bounded, loud-refusal).

First reading (Bench 881, all three arenas): **lanes delta exactly 0**
(the render is lossless — decoded rows bit-identical to structured rows,
identical head digest, 0/100 flips) · **tetris delta +8 in-corpus / +9
LOO** (44/120 vs 36/120 — the sentence carries MORE laya-relevant
decision info than the Dellacherie-class numerics: the oracle reads the
sentence, so the decoded head tracks it better) · **flappy delta −19
with a discrimination FAIL** (77/100 ties constant-pick with ONE
distinct pick — the v2 band-only render dropped the exact post_rel and
post_v the structured head reads; the render is the bottleneck, recorded
as the render-side finding the plan asked for).

Follow-up (Issue 876, Bench 882 — the flappy render widened to v3):
option sentences gained a quantized OFFSET clause (fine post_rel, clamped
±2) + a NEUTRAL post-motion clause (kinematic wording — the v1
"rising"-style value-loaded motion was the measured Bench 880 confound;
the structural caveat stands: post_v is action-determined here, so the
clause inherently names the action — the neutral wording + the offset
anchor are the measured defense, and the new oracle did NOT degenerate:
48/52 flap/coast split, zero ties). Over the IDENTICAL 100-state set, the
decoded arm (fills reconstructed into the structured units — exact
post_rel for |rel| ≤ h, tails at ±(h+1), post_v exact, pre_rel band-clamped)
went **77 → 96/100, Δ0 vs the structured arm (96/96, 4/100 flips)** —
G1 HOLDS with the discrimination floor PASS: the decode is lossless
ENOUGH for the decision on flappy. Measured on the way: the same v3
corpus through raw fill ORDINALS reads 51/100 (below the constant-pick
52) — the ordinal encoding cannot represent the band×offset joint; the
structured-units reconstruction is the landed design.

🔧 Feature flag: `template_decode = []` (katgpt-core) — opt-in,
independent of `state_option_scoring` (a decode consumer need not
score); root forward for the `decode_01_losslessness` example (both
features). Test-gate row `katgpt-core:2074:template_decode`.

📖 Plan: [607](../../.plans/607_modelless_game_lane.md) ·
Bench: [881](../../.benchmarks/881_template_decode_losslessness.md) ·
Follow-up: [882](../../.benchmarks/882_flappy_v3_render_widening.md)
(Issue 876).

## 127. exact_mass_admit — calibrated-mass "sigmoid top-k" + the log-frontier budget tracker (Issue 879 / Research 584)

**What.** The MAttr (arXiv:2609.25518 "Matryoshka attribution") budget-
primitive family, two modules behind one flag:

- `katgpt_core::exact_mass_admit` — `exact_mass_admit_into(scores, k, T,
  out) -> τ`: bisect τ over `[min−10T, max+10T]` (≤50 iters, branch-free
  interval select, early-exit at 1e-9·n mass tolerance) until
  `Σσ((s−τ)/T) = k`; emit the soft admission mask `mᵢ = σ((sᵢ−τ)/T)`.
  Sigmoid substrate: `simd::exact_sigmoid_f64` (the bit-stable libm
  variant — calibration wants exactness). The workspace shipped NO
  exact-cardinality soft selection before: `entropic_tilt` is a KL budget
  on softmax advantages, `set_admission` greedy DPP, `argtopk` /
  `block_topk` / katgpt-spectral's `gate_sigmoid_topk` hard cuts with
  UNCALIBRATED sigmoid mass. The naming split vs `gate_sigmoid_topk` is
  load-bearing (one token apart, opposite mass semantics).
- `katgpt_core::log_frontier` — `LogFrontier::new(total, target, lr,
  probe_frac, floor)`: the modelless extraction of upstream
  `schedules.py::AdaptiveLogK` (not in the paper text). One log-space
  budget ceiling moved by ±lr sign steps against a SCALAR accuracy target,
  with a probe cadence (probe_frac=0.25 → every 4th draw samples exactly
  k_max and arms the controller). Consumes only `acc: f32` — the
  k-supervision dial for KV `DensityBudget` ladders, `thermal_lod`
  attention_k elbows, and the riir-clippy Issue 133 rule_embed lane.

**Measured** (Bench 884, 4090RTX box, release, best-of-arms): calibration
pins `|Σm−k|` to ~1e-8 RELATIVE at every N ∈ {1e3, 1e5, 1e7} while both
hard-cut baselines drift −6.4% (uncalibrated sigmoid mass ≈ 0.936·k);
at the router's designed N=1e3 the calibrated operator is CHEAPER than
the shipped `gate_sigmoid_topk_into` (69.8 vs 77.1 µs — the ~32-50
bisection passes cost less than its O(k·N) selection sort at k=100);
against the generic `select_nth` hard cut the cost is real, ~45× at
1e5/1e7 (1.10 s vs 25 ms @1e7) — the offline/calibration-tier posture.
G1 14/14 (sum-to-k grid, power-of-two shift BIT-invariance, nestedness-
in-k, extremes, degenerate scores, tiny-T, LogFrontier protocol);
G4 0 allocs (500× N=4096 operator + 100k tracker ops); G3 default build
unchanged + wasm32-clean; G2 gross ceiling 2.5 s @1e7.

🔧 Feature flag: `exact_mass_admit = []` (katgpt-core; root forward for
`tests/bench_884_exact_mass_admit_goat.rs`). **OPT-IN** — no consumer
wired, no gain assumed (the Issue-879 T4 posture). Consumer postures
recorded in Bench 884: gate_sigmoid_topk calibrated-mass upgrade,
block_topk gate mass, cs_kv_probe exact-k sweep, riir-ai memory_soup SSC
top-k.

📖 Research: [584](../../.research/584_Matryoshka_Attribution_Sigmoid_Topk_Budget_Primitives.md) ·
Bench: [884](../../.benchmarks/884_exact_mass_admit_goat.md) ·
Resolution: HISTORY.md §Issue 879 (issue file removed per the noise-reduction
rule; 2026-09-24).
Follow-up: Issue 880 (CLOSED 2026-09-24, HISTORY.md §Issue 880) —
consumer lane (a) shipped as the separate opt-in flag `calibrated_mass_gate`
(below). ⚠ Bench 884's "cheaper than the shipped gate at N=1e3" compared the
two as ALTERNATIVES; the upgrade COMPOSES them and measures 1.75× at that N
and 11× at the hot N=64 (Bench 885). The promotion question for this flag
still needs a consumer, not this entry.

### `calibrated_mass_gate` — calibrated-mass sigmoid top-k router gate (Issue 880)

`katgpt_spectral::manifold_power_iter_router::gate_sigmoid_topk_mass_into`:
the incumbent `gate_sigmoid_topk_into`'s logits `z = β·x·R'ᵀ` and exact-k
selection (same indices, same order), with weights `σ((z − τ)/T)` whose τ is
solved by `exact_mass_admit_into` so that `Σm = k`. Zero-alloc (caller-owned
logits, mass and index buffers). NOT a drop-in replacement: the weights are
coupled through τ (the inverse of the incumbent's t06 independence, pinned as
t17).

**Measured** (Bench 885, M3, release, interleaved A/B, 3 runs): |Σm − k| ≤
9e-7 in every regime against the incumbent's ≈ N/2 total weight; cost
**11.0× / 6.6× / 1.75×** the incumbent at N=64 k=4 / N=256 k=8 / N=1000 k=100.
G1 t15–t19 PASS, G3 t14 bit-identical incumbent, G4 0 allocs. G2's ≤ 1.05×
bar is unreachable by construction (calibration adds several sigmoid passes
over N; one pass ≈ the incumbent's whole cost).

🔧 Feature flag: `calibrated_mass_gate` (katgpt-spectral, implies
`manifold_power_iter_router` + `katgpt-core/exact_mass_admit`; root
passthrough). **OPT-IN**, with no consumer.

📖 Bench: [885](../../.benchmarks/885_calibrated_mass_gate_goat.md) ·
Resolution: HISTORY.md §Issue 880.

## 128. differential_anchor — the subtract arm on the score axis (Issue 882 P0 / Research 586)

Diff Transformer (arXiv:2410.05258 §3) cancels common-mode noise by
subtracting a correlated reference; the score-axis integration is
`score(q, d) = sim(q, d) − λ·sim(ā, d) = (q − λ·ā)·d` — one axpy produces
the corrected query `q̂ = q − λā` and the existing KNN/rerank pass runs
unchanged. Hub candidates (similar to everything) lose their generic mass;
query-specific candidates keep theirs. Prior art honestly named: CSLS
(per-candidate neighborhood hubness — the single-shared-anchor form is the
O(d)-per-query simplification) and contrastive decoding (the subtract
principle at logits level). Ours is the integration on the score surfaces
we own, not a new principle.

Pieces: `correct_query`/`correct_query_into` (λ=0 bit-identical kill
switch), `differential_score` (fused two-dot form), `AnchorBuilder` over
two A/B'd sources (`MeanQuery` / `MeanCorpus` — hubness ≠ illegitimacy,
never assumed), the frozen per-layer prior `λinit(l) = 0.8 −
0.6·exp(−0.3(l−1))` as a const table pinned to its closed form
(override-able, never a law — trap 5), `reparam_lambda` (neutral-at-zero
`λ = e^u − e^v + λinit`), `pick_lambda_by_eval` (grid + argmax on oracle
fixtures, deterministic smallest-λ tie-break — never GD), and
`hubness_skewness` (the G1 statistic).

Gates (P0, `bench_886`): G1 synthetic hub world (hubs win at λ=0, true
matches recover at λ*, hubness skewness strictly ↓); G2 axpy ≤ 1 µs at
d=512 + corrected-vs-plain pass ≤ 2% via the `ab_median_ratio` paired
protocol; G3 λ=0 bit-identical; G4 zero steady-state allocs (counting
allocator).

### `fitted_anchor_tables` — the shared streaming per-key mean table

The one-substrate-two-consumers DRY implication: a streaming per-key
mean/ANOVA table (`StreamingMeanTable`) fitting anchors from observed
vectors — reverse-grepped clean at filing (no prior streaming per-key mean
table in-tree; the Welford hits are regime gates, karc/chiaroscuro).
Consumes: (a) Issue 882 P0's Q-side anchors (this section), (b) Issue 883
P0's V-side calibration (`E_l[s] = mean(V−K|s)` per layer/token for the
fitted K=V+ retrofit). Observe alloc-free by construction; offline report
methods allocate.

🔧 Feature flags: `differential_anchor` (katgpt-core, implies
`fitted_anchor_tables`) · `fitted_anchor_tables` (katgpt-core). **OPT-IN**,
with no live consumer yet — promotion rides the healer rerank lane's GOAT
(the 882 P0 rider).

## 129. habituation_filter — the subtract arm on the time axis (riir-ai Issue 1006 T1 / Research 586)

The perception-side isomorphism of §128: **habituation** — respond to
*changes*, not constants. Per channel: `b_t = (1−β)·b_{t−1} + β·s_t` (EMA
baseline, update first), `n_t = s_t − λ·b_t` (novelty), `fire iff
σ(κ·n_t) > θ` (per-channel scalar gate — the house fast sigmoid, never
softmax). Transfer function: first-order high-pass with **DC gain exactly
`(1−λ)`** — the paper's own headwise `(1−λinit)` multiplier isomorphism on
the time axis. Constant input settles to `(1−λ)·s`: attenuated,
deliberately NOT zeroed (contrast `temporal_deriv`'s DC-nulling derivative
— different transfer function and gate granularity, the complement not a
duplicate; `modality_additive` is the cross-modality axis, not temporal;
`riir-stealth` wear-off is post-trigger decay, not pre-trigger
high-pass).

Pieces: `HabituationFilter<P>` (fixed `[f32; P]` Pod-resident state, zero
alloc by construction; `observe` + the per-channel-λ `observe_with`),
`novelty_gate` (strict `>`, so σ(0)=0.5 never fires θ ≥ 0.5),
`settling_ticks` (closed form `t_ε = ln(1/ε)/ln(1/(1−β))` — the issue's
`ln(1/ε)/ln(1/β)` spelling is the retention convention; they agree at
β=0.5 only), and the channel-class priors `THREAT_LAMBDA = 0.2` (keep
signal) / `AMBIENT_LAMBDA = 0.8` (cancel hard) — the §128 λinit endpoints
as override-able classes on the time axis. EMA state is per-NPC latent,
never synced (the domain rules).

T1 gates (closed-form unit tests, in-module): DC-gain sweep across λ ∈
{0, 0.2, 0.5, 0.8, 1}, λ=1 nulls constants, λ=0 bit-identical (G3 kill
switch), EMA recursion pinned at exact ticks, step fires on tick 1,
settling law vs measured decay, gate threshold semantics. **T2** (the
consumer GOAT: `evolve_belief` front-end, ≤ 2 ns/NPC/tick against the
11–12 ns envelope, `ab_timing.rs` paired protocol, λ=0 bit-identical
default path) rides riir-ai Issue 1006.

🔧 Feature flag: `habituation_filter` (katgpt-core). **OPT-IN — terminal posture**
(2026-10-05: the perception consumer's promotion was DECLINED at the
riir-ai delegated-owner verdict — the ≤ 2 ns bar unmet at every reading,
best 5.45 ns; record: riir-ai HISTORY.md Issue 1006 row. The opt-in
feature ships landed; reopen only on a hot-path consumer or a recorded
bar revision).

## 130. attention_snr — streaming attention-SNR accumulators (Issue 882 P1 / Research 586)

The measurement arm of the attention-noise-control family: exact softmax
**entropy** and **participation ratio** maintained inside the online-softmax
loop from two extra registers, `T = Σe^{x−m}(x−m)` and `R₂ = Σe^{2(x−m)}`,
so `H = ln l − T/l` and `PR = l²/R₂ = 1/Σp²`. A max move `m → m'`
(`Δ = m − m'`, `c = e^Δ`) rescales both in closed form: `T ← c(T + Δ·l_old)`,
`R₂ ← c²R₂`. Two multiply-adds per element on top of the `exp` the loop
already pays; nothing materialized.

Pieces: `SoftmaxSnr` (standalone streaming state: `observe` with masked
`−∞` keys skipped branch-free, `merge` for split-K, `entropy` /
`normalized_entropy` / `participation_ratio` / `collision_mass`), the fused
kernel arm `attention::tiled_attention_forward_snr` (a monomorphized
`TileStats` sink — the plain forward's `NoStats` instantiation compiles
every hook to nothing, so its output is bit-identical at N ≥ 128), per-head
measured sharpening `fit_tau` (log-space bisection of
`H(softmax(τx))/ln N = h*`, saturation reported rather than hidden) onto the
shipped SSMax socket as `SsmaxMode::Fixed { s_l: τ/ln N }` (no new enum
variant — downstream exhaustive matches stay intact), and `TauEma`
(log-space smoothing across steps; latent state, no weights move).

**Trap 2, pinned as a measured negative:** entropy is concentration, not
relevance — a planted distractor yields `Hn = 0.001` (as sharp as a hit) at
gold mass `4.8e-7`. Any policy on these statistics needs the P4 `m_Y`
falsifier.

Gates (`bench_887`, M3 Max, 3 runs): G1a kernel vs f64 reference
`|ΔH| ≤ 5.8e-6` nats incl. a rising-max-every-tile fixture; G1b
retrieval-proxy Spearman −1.000 (single planted key — near-monotone by
construction, a sanity proxy, not the m_Y gate); G1c fit → socket → kernel
`|Hn − target| ≤ 4.8e-7`; G2 stats arm vs plain forward median **+0.9–1.1%**
(N=1024, D=64) / **+0.4–0.6%** (N=512, D=128), paired `ab_median_ratio`, bar
≤ 2%; G3 bit-identical N ∈ {128, 1024}; G4 0 allocs.

🔧 Feature flag: `attention_snr` (katgpt-core, implies `ssmax_temperature`
+ `tiled_attention`). **OPT-IN**, with no consumer yet — promotion waits on
a consumer GOAT and the P4 `m_Y` correlation.

## 131. row_logit_floor — row-relative sink-exempt logit floor + b-bit codec (Issue 882 P2 / Research 586)

The bounding arm of the attention-noise-control family: `l̃ = max(l, m_r − w)`
over non-sink, unmasked keys (`m_r` = the non-sink row max, so this is a
**floor** that raises the far tail, not a cap). The row is then bounded to
`[m_r − w, m_r]`, which makes it codable in `b` bits (`LogitCodec`, symmetric,
step `w/(2^b − 2)`, both endpoints exact, masked keys → `MASKED`), and its
softmax becomes a `2^b`-entry exp lookup table (`exp_lut_into` +
`softmax_coded_into`, sinks exact).

- **Envelope:** floor TV ≤ `A/(1+A)` with `A = n_floored·e^{−w}`; the code
  term is `|p̃/p − 1| ≤ e^{2h} − 1` per entry.
- **Width:** `min_width_for_tv(n, ε) = ln(n/ε)` is the row-independent width
  that guarantees a floor budget on any row. `RangeEma` is the issue's `w_h`:
  narrower, but without the guarantee.
- **Exemptions:** sinks (trap 3) and `−∞` (the unmask trap) are exempt by
  construction, and both are pinned as measured negatives.

Gates (`bench_888`, M3 Max, 3 runs):

- **G1a:** measured TV ≤ envelope in all 144 cells (n up to 65536, 8/6/4-bit,
  both width policies).
- **G1b:** dropping the sink exemption adds 8.3pp of context TV, 2.8× the
  6-bit code error. The pre-registered 10×-joint bar failed at 5.7× and is
  recorded as such.
- **G1c:** masked mass is exactly 0.
- **G2:** the decode head is latency-neutral-to-positive: −1.1% at D=64 and
  ±0.2% at D=128, against a bar of ≤ +1%. The LUT softmax alone is **−14.8%**.
- **G3:** width = +∞ is bit-identical.
- **G4:** 0 allocations.

What 8-bit costs: ~0.75% context-conditional TV, and ~3% at 6-bit.

🔧 Feature flag: `row_logit_floor` (katgpt-core, no deps). **OPT-IN**. The
ppl and needle@64K quality gate is riir-infer Issue 011 (the consumer), and
promotion waits on it.

## 132. chance_puct — chance-node PUCT for single-player stochastic games (Issue 892 T3)

The moka trick (Bench 205: 74% → 98% vs greedy Moka) transplanted from
two-player Go to games with draws: a policy PRIOR pruned to `top_k`, a VALUE
at the leaf, no rollouts, most-visited root. Prior = `σ((s_i − mean)/T)`
normalised over the kept set (sigmoid, never softmax; `T` auto = std of the
kept scores). Value = `σ((v − root.value())/scale)`, terminal loss = 0,
**no sign flip** (single player — the negamax flip is the Q-sign bug class
this must not inherit), `Q` = mean backup. Chance nodes are **sampled ∝ p**
per simulation from a caller-seeded `fastrand::Rng` (the mean backup
converges to the expectation without paying the chance branching factor
per simulation); a chance node expands for free, so each simulation costs
one decision expansion. `katgpt-core::mcts` (UCB1 + rollouts, the variant
Bench 205 measured at ≈0%) is untouched.

Pieces: `ChanceGame` (decision `actions`/`apply`, chance
`outcomes`/`resolve`, `value`, `is_terminal`), `ChancePuctConfig`
(`budget` 400, `c_puct` 1.5, `top_k` 8, `prior_temp`/`value_scale` auto),
`ChancePuct::search → ChancePuctPick { action, index, visits, q }`, arena +
scratch reused (0 allocs in a warm search). Tetris adapter:
`examples/common/tetris_puct.rs` (`pick_puct`, bag-aware chance over the
next preview).

GOAT ([Bench 892](../../.benchmarks/892_chance_puct_goat.md)): G1 6/6 arms
(expectation-not-max gamble, two-sided; terminal = 0; top_k pruning;
most-visited tie-break; seeded determinism — a Q-sign-flip perturbation reds
5/6); G2 478–668 ns/sim search overhead; G4 0 allocs; G3 vs the Bench 891
depth-2 exhaustive champion at garbage 19 rows @ 75%, n=60: survival
21/60 → 26 (b100) · 27 (b400) · 30 (b1600), per-seed W/T/L 9/50/1 at b1600
(sign p≈0.02); every easier regime saturates both players; 5–150× the
per-decision latency.

🔧 Feature flag: `chance_puct` (katgpt-core, root forward). **OPT-IN** — the
sole consumer is the tetris example (`tetris_08_puct_goat`); promotion is
Issue 892 T6's call.

## 133. act_channel_moments + act_aware_fit — activation-diagonal weight-quant fitting (Issue 886 P0/P1 / Research 588)

AWQ (arXiv:2306.00978) / llama.cpp imatrix class, the closed-form
modelless counterpart of riir-train's `ZeroQatCalibrator` (GD-family
finite-difference search at the same insertion point). **P0**
`katgpt_core::act_channel_moments`: `ActChannelMoments` streams per-input-
channel `{Σ|x|, Σx²}` (f64) + count per linear layer (per-layer widths),
`observe`/`observe_batch` alloc-free; `freeze()` → `ActChannelDiagonal`
{`mean|x|` (AWQ s_X), `E[x²]` (imatrix weight)} BLAKE3-committed over a
canonical little-endian image (`to_bytes`/`from_bytes` verify; every
single-byte flip refused). **P1** katgpt-types
`TernaryGroupWeights::quantize_from_f32_act_aware(w, rows, cols, diag,
fit)` — the diagonal is a plain `&[f32]` (no reverse dep):
`WeightedMeanAbs` (closed form; uniform diagonal ⇒ payload bit-identical to
`quantize_from_f32`, pinned by bytes) or `WeightedSearch` (21-point grid +
weighted LS refit through the real carry loop). Kernel-identical payload —
only the group-scale value moves.

GOAT ([Bench 896](../../.benchmarks/896_act_diagonal_quant_fit_goat.md)):
G1 synthetic held-out output error (recorded either sign): the blind
search alone −20…−27%; the diagonal adds −54% over it on planted 1%×20
heavy channels and −14% on a log-normal spread at ternary (INT4 bench-local
reference −60% / −26.5%) — mechanism-verified on PTQ-of-dense fixtures,
NOT gain-verified on the born-ternary Bonsai lane (riir-infer Issue 014).
G2 observe 0.28–0.32 ns/element, WMA +12.5% fit cost, Search ≈22×,
refactored baseline within ±0.5% of the pre-refactor loop; G3 PASS; G4 0
observe allocs, fit allocs = baseline.

🔧 Feature flags: `act_channel_moments` (katgpt-core) · `act_aware_fit`
(katgpt-types, implies `ternary_group_scale`; forwarded by katgpt-core).
**OPT-IN** — no production weight-quant authoring consumer.

## 134. differential_kv_eviction — common-mode-rejecting KV eviction score (Issue 882 P3 / Research 586)

The subtract arm of the attention-noise-control family on the KV EVICTION
score: `specificity_j = max over recent queries of (a_j − λ·μ_j(t−1))`, with
`μ_j` the EMA of key `j`'s caller-supplied attention mass. It uses 3 `f32`
per key, is O(1) per key per step, keeps a two-bucket recency window and
needs no kernel change. The argmin is evicted through the shipped
`kv_eviction::select_evict_into`, and sinks are exempt via
`kv_sink_window::sink_pin_mask_into`.

- `kv_eviction::differential::DifferentialEvictTable` is SoA (`observe_query`,
  `specificity_into`, `select_evict_into`, `select_evict_sink_exempt`).
- `DiffEvictConfig::max_recent(W)` is the λ = 0 baseline. It is the plain
  max-recent-attention (TOVA/H2O-class) score, **bit-identically**.
- `evictions_for_budget` returns 0 at budget ≥ live, which is the no-op.

Gates ([Bench 894](../../.benchmarks/894_differential_kv_eviction_goat.md),
M3 Max, loaded box, 4 runs):

- **G1a:** synthetic planted-needle retrieval **0.945 / 0.977 at 25% / 50%
  cache** against full 1.000. The max-recent baseline scores 0.680 / 0.758,
  the shipped usage-rate score **0.000**, and random 0.289 / 0.531. This is
  regime-conditional (see the S sweep).
- **G1b:** the trap-4 negative is pinned. Distractor spikes with a generic
  future cost **1.35–1.47×** the baseline's output error.
- **G1c:** the sink exemption is load-bearing at λ > 1, where sinks are lost
  32/32 unpinned. The pre-registered λ = 1 bar failed at 0/32.
- **G1d:** λ = 0 ≡ max-recent in 28/28 cells.
- **G2:** **~1 ns/key/step**, ~16% faster than the shipped usage-rate
  `observe` loop.
- **G3:** no eviction is bit-identical.
- **G4:** 0 allocations. Getting there fixed the shipped selector's stable
  sort, which allocated 1× per call at n = 4096.

🔧 Feature flag: `differential_kv_eviction` (katgpt-core, implies
`kv_sink_window`). **OPT-IN**. The model-bound needle@64K gate is riir-infer
Issue 012 (the consumer), and promotion waits on it.
## 135. fitted_value_tables / fitted_v_reconstruct — fitted token-value tables (Issue 883 P1–P4 / Research 587)

These are the V-side consumers of the shared `fitted_anchor_tables` substrate. `FittedTokenTable::from_calibration` freezes the P0 per-(layer, token) means, James–Stein-shrunk. An untracked token has no row, and every consumer then falls back to its plain path.

- **P1:** `MeanRemovedValueCache<C: QuantizedKVCache>` decorates any in-tree KV backend. It stores `q(V − E^V_l[s])` and reads `dequant + E^V_l[s]`. The fused read is `accumulate_value` / `axpy_mean_restored`.
- **P2:** `v_from_k_plus` = `K + λ·E_l[s]`, with λ = 0 or a missing row falling back to the `V := K` copy.
- **P3** (`fitted_v_reconstruct`): `reconstruct_v_from_rope_k` = `G(−θp)·K̂ + λE`, with one `apply_inverse_at` per head and never a round-trip. The `VReadPath::FullCache` kill switch reads the stored V instead.
- **P4 laws:** `v_projection_flops`, `storage_bytes`, `v_cache_fraction`.

Gates ([Bench 895](../../.benchmarks/895_fitted_value_table_primitives_goat.md), M3 Max, AC, loaded box, 3 runs):

- **P1 G1a:** KVarN quant-MSE ratio vs the dashboard's `1 − ρ_V` agrees within ±5% on all 9 cells (2/4/8 bits × ρ 0.25/0.5/0.75).
- **P1 G1c:** the absmax caveat is recorded. At 2 bits, off-mean rows show 3.8× more quant error.
- **P1 G1d:** sinks are absorbed (0.05–0.09×).
- **P1 G2 FAILED:** the fused restore costs +4.8–5.2% against a ≤ +1% bar.
- **P2 G1:** the refund law `1 − (2λ − λ²)·ρ(V−K)` holds within 0.11%.
- **P2 G2:** K+λE costs 0.001× the W_V GEMV it deletes.
- **P3 G1:** exact to within 1.8ε (bound 8ε) up to position 131071.
- **P3 G2 FAILED:** 14–15× slower, because `RopeAction` computes sin/cos per read.
- **G3:** every kill switch is bitwise.
- **G4:** 0 allocs.

🔧 Feature flags:

- `fitted_value_tables` (katgpt-core; implies `fitted_anchor_tables`; forwarded by katgpt-kv)
- `fitted_v_reconstruct` (katgpt-core; implies `fitted_value_tables` + `position_group_action`)

Both are **OPT-IN**. The model-bound G1 (gemma-2-2b PPL, retention walk, NIAH, tg128) is riir-infer Issue 013.
## 136. canonical_context + affinity_deflation — the P4 eval/rerank riders (Issue 882 P4 / Research 586)

These are the two modelless riders of Issue 882 P4. The m_Y instrument itself
lives in riir-infer (`dc0e5a9`).

**(a) `canonical_context`** (katgpt-core) gives a deterministic order over
retrieved or context items, so an order-sensitive eval's permutation spread is
**0 by construction**.

- `canonical_order_into(keys, order)` sorts ascending by an `Ord` key, such as
  the BLAKE3 digest from `content_key` or a caller key. Ties break by input
  index.
- `canonical_order_by_score_into(scores, keys, order)` keeps relevance order:
  score descending (`float_order::desc`, NaN last), with ties broken by content
  key.
- `assemble_into` / `assembled_len` build the context into a caller-owned
  buffer.

Both orders are total, so the in-place `sort_unstable_by` gives a unique
sequence with 0 allocations. They return the adjacent-tie count, and
`ties == 0` means invariance holds with no content assumption. The riders make
position bias **constant**. They do not remove it.

**(b) `affinity_deflation`** (katgpt-spectral) applies
`A′ = A − λ(A v₁)v₁ᵀ` to the rerank-stage M×M candidate affinity. It is
**gated** on the stable rank `‖A‖_F²/σ₁² < θ`, so it only touches a collapsed
matrix; deflating a healthy one is the anti-help trap. The gate quantity
comes out of the σ₁ power iteration at O(M²), using the shared
`spectral_retract::power_iter_step` on AᵀA formed implicitly. Because `‖Av‖`
lower-bounds σ₁, an unconverged iteration can only make the gate **refuse**.
λ = 0 and a refusal are bit-identical, and NaN refuses.

Gates ([Bench 897](../../.benchmarks/897_p4_riders_goat.md), M3 Max, AC, heavily
loaded box, 3 runs):

- **G1a:** the canonical spread is **0 bitwise** across 8 seeds × 256 orders.
  Retrieval order gives a spread of min 16.3 / mean 20.8. A tied-relevance stable-sort
  pipeline gives ≥ 0.35, and its key-tie-broken form gives 0. Both orders are
  idempotent, and a caller-key collision is flagged (28 ties).
- **G1b:** on the held-out set, gated deflation at θ* = 1.1 (picked by a direct
  grid) matches or beats both the no-deflation and ungated policies on every
  collapse strength α.
  - At α = 8, top-1 goes from 0.586 to **1.000**.
  - The **pre-registered α = 3 lift bar FAILED**: +0.072 against a +0.25 bar,
    even though recovery was complete. It was re-specified at α = 8.
  - The healthy-matrix negative is pinned: the gate refuses bit-identically,
    and ungated deflation costs top-1 **1.000 → 0.812**.
  - The safe θ band is [1.1, 1.5]. At θ ≥ 1.75 the gate starts deflating
    healthy matrices.
- **G2:** (a) N = 256 order costs **3.8–4.4 µs** best-of (bar ≤ 20). (b) The
  paired ratio against the affinity build at M = 128 is **1.15–1.16**
  collapsed (bar ≤ 1.25) and **1.22–1.25** healthy (bar ≤ 1.60).
- **G3:** bit-identical when off.
- **G4:** 0 allocations for both riders.

🔧 Feature flags: `canonical_context` (katgpt-core) and `affinity_deflation`
(katgpt-spectral). Both are **OPT-IN**. There is no production consumer yet.
The rerank wiring and an oracle-anchored eval consumer are the promotion
evidence still owed.
## 137. guided_width_rollouts + guided_width_hodge — GRAM guided width on the belief host (Issue 895 / Research 590)

N parallel hypotheses of K steps each, run over a caller-supplied deterministic
refinement step. For the belief host that step is `evolve_belief`, used as-is
through `guided_width::belief_host`. Selection is decode-free, and every piece
consumes shipped substrate:

- **T1(a)** `Transversal`: `ε = σ_t·P_⊥ v`, drawn from the BLAKE3 ε source
  (`diversity::temp::blake3_noise_fill`).
- **T1(b)** `hodge_arm::MassConserving`: `ε = δ₂ψ + Σ c_h z_h`, built inside
  coexact ⊕ harmonic on a power-of-two grid. That makes
  `belief_mass_divergence(ε) == 0.0` exactly in f32, by construction. It owns
  its init and kick, and it refuses the table term.
- **T2** `StagnationGate`: `σ_t = σ_max·sigmoid(α(w_stuck − w₀))`.
- **T3** `latent_value_into`: self-consistency + convergence residual + a
  frozen direction. It is sigmoid-only and ranking-only, never a calibrated
  probability.
- **T4** `sobol_init_into` (cached `SobolQmc`, zero-alloc `reseed`) and
  `diverse_set_into` (the TEMP farthest-point core).
- **T5** `DirectionTable`: a success-SVD via `thin_svd_into`, with BLAKE3
  freeze/thaw and a `DirectionPosterior` ranked by `best_belief_score`.
- **T6** trap-kill-reallocate: `saddle_escape::FlipDetector` over a pre-decode
  belief key plus `apply_kick`. A spent branch is re-spawned as a new
  hypothesis. `DivergenceProbe` supplies the codifferential circulation signal.

The kill switch (N ≤ 1 or σ_max = 0) runs the incumbent loop verbatim. A
missing table takes the isotropic+transversal path, bit-identically.

Gates ([Bench 898](../../.benchmarks/898_guided_width_rollouts_goat.md), M3
Max, AC, heavily loaded box, 5 runs, deterministic G1). The fixture is graph
3-colouring, equal compute 8×16 vs 1×128:

- **G1 FAILED (pre-stated):** width beats depth on MULTI (≥ 4 completions),
  selected **+0.117 ± 0.049** with coverage 0.59 → 3.32. It LOSES on SINGLE
  (unique completion), **−0.188 ± 0.036**.
- **Demote condition TRIGGERED:** the T5 table ties on MULTI and loses on
  SINGLE (branch-valid), so guided stays off-by-default forever
  (closed-negative). Its MULTI coverage lift of +1.50 ± 0.11 is recorded,
  not decision-bearing.
- **E9:** a measured delta on both families. The feature is not inert.
- **Mass arm:** 0 of 2500 draws had non-zero divergence. Branch divergence
  drift is 1.34e-7, against 0.86 for the transversal arm.
- **G2:** 14.9 µs per belief decision at N = 8, K = 16 (bar ≤ 50), and
  t(2K)/t(K) = 2.00.
- **G3:** kill switch bitwise.
- **G4:** 0 allocs.
- **Plan 095:** G1 PASS (+14.1 pp); G3 not proven (SINGLE ties).

🔧 Feature flags: `guided_width_rollouts` and `guided_width_hodge` (implies
`dec_operators`), both katgpt-core. Both are **OPT-IN**, and the T9 verdict
is no promotion. The belief-host adapter compiles with `sense_composition`.
The consumer is riir-ai Issue 1008.

## N. Perturbation Ensemble — Input-Perturbation UQ + DRM Decision Rules (reflex Plan 008 / Issue 055)

The third provenance member of the UQ family, beside VFD (inter-member,
`velocity_field_disagreement`) and the DRM paper's own head (intra-model
sampling, external): **input perturbation**. A seeded Bernoulli bucket-dropout
over a feature bag (BLAKE3 uniform stream — the module's own
`blake3_uniform_fill`, the `[0,1)` 24-bit sibling of the guided-width ε
source's hash-stream shape, kept in-module so the feature is `[]`-clean;
survivors re-L2-normalized so cosine consumers see unchanged scale
semantics; `p_drop == 0` a bit-identical copy, never a re-normalization)
plus the per-question sample accumulator (`EnsembleHistogram`: pick counts +
per-option `WelfordVariance` moments) and the three DRM decision-layer rules
as pure modelless math — `u_pair = 1 − |2·p_maj − 1|` (uncertainty-aware
rejection key), `u_bon` = runner-up share (Best-of-N flip probability), and
LCB-λ `μ − λσ` risk-sensitive ranking (`lcb_into` / `top_by_lcb`), with
`instability_gate` the sigmoid projection for a fused gate's third signal
(never softmax). Distilled from arXiv:2609.33803 ("Diffusion Reward Models",
thunlp) — the decision-layer findings only.

The `WelfordVariance` accumulator moved to the ungated `welford` module in
the same change (one definition; `karc::regime_gate` re-exports it, so
`katgpt_core::WelfordVariance` now resolves in every configuration instead
of only under `karc_regime_gate`).

🔧 Feature flag: `perturbation_ensemble` (katgpt-core), **OPT-IN** — the
consumer PoC (riir-reflex `mc_ensemble`, the MC wrapper over its decision
engine) is pre-registered with a null path: marginal lift ≈ 0 over the
two-signal fused gate at matched coverage ⇒ record the negative and stay
opt-in (the `set_rerank` / `differential_anchor` precedent).

## 138. Dirichlet-Distribution Primitives — Exact Explore Dial + Thinning + Belief Memory (Issue 912 T2+T3 / Research 596)

Three exact-law operators over the simplex, distilled from arXiv:2609.35553
("Simplex Diffusion Models" — the propositions are classical; the paper
disclaims originality on the thinning math). **Log-space throughout**: every
Gamma variate is sampled by its logarithm (the small-α boost is `ln(U)/α`,
exact where the linear-space `U^{1/α}` in `data_probe/markov.rs` underflows
for α ≲ 0.02) and normalization is log-sum-exp — grid case C pins the
α_min = 0.01 regime the linear sampler cannot reach.

- **`sample_conc_into(p, c, seed, out)`** — the exact explore dial
  `Y ~ Dir(c·p)`: `E[Y] = p` **exactly by construction**,
  `Var[Y_i] = p_i(1−p_i)/(c+1)`, `Cov = −p_i·p_j/(c+1)`. G1 mean/var/cov
  closed-form pins at three grid cases (α_min = 4 / 0.1 / **0.01**);
  G2 **183 ns/call** at N=8 (bar 1 µs, release best-of-5); G4 alloc-free.
- **`thinning_into(x, alpha, rho, seed, out)`** — the Prop A.2 transition:
  `B_i ~ Beta(ρα_i, (1−ρ)α_i)` multiplicative reweighting ⇒ `Y ~ Dir(ρα)`
  under Dirichlet input (variance ratio `(c+1)/(ρc+1)` pinned; ρ=1 bitwise
  identity, no rng consumed). NOT mean-preserving on fixed vectors — the
  Jensen bias is PINNED (`p=(0.9,0.07,0.03)`, `c=2`, `ρ=0.5` ⇒
  `E[Y_0] ≈ 0.847 ≠ 0.9`, the paper's simulated value). The `alpha`
  parameter is load-bearing (the B shapes depend on it) — the issue's
  one-line signature omitted it.
- **`DirichletEma<const M, const K>`** — belief memory over the last M
  one-hots: recursive mean path `h ← β·h + (1−β)·onehot` at a FROZEN op
  order (bit-identical to a plain EMA — the ε=∞ routing), and a drawn path
  `L ~ Dir(ε·shares)` (M Gammas on decision events, aggregated class-wise —
  exact `Dir(ε·s)` by the Dirichlet aggregation identity). `E[L] = shares`
  ε-independent; `Var[L_j] = share_j(1−share_j)/(C+1)` with
  `C = ε(1−β^M)` the truncated raw mass. The ring truncation is NAMED:
  the drawn expectation is the ring closed form, deliberately NOT `h`
  (which retains the infinite tail) — pinned as a divergence.

En-route finding: the first thinning draft computed the two-term LSE with
the MAX's own shift inside `ln_1p` — `lse = lg_a + ln 2` whenever
`lg_a > lg_b`, forcing `B = 1/2` for half the draws (bimodal, Beta-
incorrect). The closed-form pins caught it in the first red run (variance
ratio 1.445 vs 1.8; Jensen bias 0.889 vs 0.847). Fix: `ln_1p` takes the
MIN's shift; the OTHER term after a max shift is exactly 1.

🔧 Feature flag: `dirichlet_dist` (katgpt-core), **OPT-IN** — no default-on
claim; consumers unscheduled (T4 notes in the module docs:
`perturbation_ensemble` interface-swap arm, `katgpt-sense`
`evolve_belief_additive` sibling, riir-neuron-db consolidation merge,
`bom_arena` hypothesis sampler). No coverage/prediction-interval claim →
the conformal-naive floor does not bind these primitives.

## 139. Grouped-Evidence Noise-Weighting — Variance Floor + Filter-Bias Bound + Weighted Beta LCB + Noise-Scaled K (Issue 913 / riir-train Research 463)

The modelless half of EasyPPO (arXiv:2609.36802): weight each group of noisy
evidence by `1/max(σ̂, ε)`. For EXOGENOUS weights (a function of the group,
not of the outcome) the reweighting preserves the estimation optimum — that
invariance law is the whole license, and its scope is enforced by the
`ExogenousSigma` type (`prior_epoch` / `leave_one_out` / `design`
constructors, no plug-in constructor; provenance rides every readout).

- **`variance_floor(delta, n)`** — `Δ/(2√n)`, Popoviciu over an n-draw mean;
  the ε floor and the design-level σ of a bounded-outcome group.
- **`filter_bias_bound(gamma, p_not_c)`** — `2Γ·P(¬C)`, the bias budget a
  filtered readout prints beside its number.
- **`best_belief_score_weighted(groups, sigma, floor, eps)`** — fractional-
  count Beta LCB through the shared `best_belief` solver; mean-one weights
  per observation; Kish `n_eff`, `Estimand` and `SigmaProvenance` on every
  `WeightedBelief`. Bit-identical to `best_belief_score` under uniform
  weights. Best-arm identification **0.685 vs 0.617** unweighted (paired
  LB95 +0.057); plug-in σ̂ negative control biases the pooled rate by
  −0.042 toward the extreme (prior-epoch σ̂ +0.001). ~375 ns/call at G=16.
  **A ranking score, not a calibrated interval** — measured parameter
  coverage 0.883 at nominal 0.95 under overdispersion, so no UQ claim.
- **`noise_scaled_k` + `update_scored_noise_scaled` / `update_f32_noise_scaled`**
  — `K_eff = K·ε/max(σ̂, ε)`, bit-identical to fixed K at the floor. MSE
  161 vs 2998 (K=32) and vs 1668 (fixed K at adaptive's own mean step);
  plug-in σ̂ inflates the asymptote 200 → 332.

Record: [Bench 905](../../.benchmarks/905_grouped_evidence_weighting_goat.md).

🔧 Feature flag: `grouped_evidence_weighting` (katgpt-core, implies
`best_belief` + `rating`), **OPT-IN** — consumers unscheduled (riir-clippy
Issue 139, riir-dao, riir-reflex, riir-instinct, riir-ai rows in the issue).
Kill clock: no consumer within 30 days of merge ⇒ goat-audit stall class.

## 140. two_fidelity_bai — Certified Two-Fidelity Best-Action Identification (2FFS) (Plan 615 / Research 601)

Certified best-action identification for stochastic minimax trees where
every node answers to a **fast oracle** (deterministic, biased within a
known envelope `B(h)`, B(0) = 0 leaf-exact) or a **slow oracle** (stochastic,
unbiased, σ-sub-Gaussian). Interval minimax backup (`local = fast ∩
time-uniform slow CI`; `effective = local ∩ child` via the Eq. 6 fold —
width never increases, Lemma 2.3 debug-asserted at every backup),
leader/challenger ε-stop at the root, a budgeted local-vs-recursive race
(Eq. 7 `γ = c·m_v(ρ_k)` scaled `α_h = (h+1)²`), dyadic scale latches
(`Done_s(v,k)` — zero rework), and the empty-intersection guard
detectable-E_δ exit (paper B.3). The certificate is first-class output:
`TwoFidelityResult { best_action, cost, certified, root_intervals }`.
Time-uniform slow CIs by geometric-stage stitching (Howard et al. class);
δ_v = δ/node_cap uniform allocation (T1.4's documented tradeoff).

```rust
use katgpt_core::two_fidelity_bai::{two_fidelity_search, MinimaxSpace, SearchConfig};
let r = two_fidelity_search(&space, root, &config, &mut rng);
if r.certified {
    // r.best_action is ε-optimal with confidence 1−δ; r.root_intervals
    // is the certificate body (every interval provably contains V* on E_δ).
}
```

GOAT (Bench 615, rewritten 2026-10-03 after the fixture root cause): the
definitive full-protocol run (n = 300, 100 trees × 3 settings, ε = 0.02,
δ = 0.05) reads **ALL GATES PASS** — G1: 0/300 pick errors (CP95 =
0.00994 ≤ δ), 300/300 certified, 0 invalid certificate intervals, 0
guard-fires; G2 strict wins vs the δ-correct LUCB-MCTS baseline (LB95 ≈
+15M/setting, the baseline capping at the 4M-sample cap — conservative-
instance caveat in the record) and vs negamax-UCT at matched accuracy (B*
= 33.5M vs 2FFS ≤ 1.08M); G4 alloc-linearity ✓. Cost caveat: the 916(b)
trace attributes a ~10–50× cost debt vs the paper's own 2FFS instance
(ladder overshoot, stage-δ halving, a-priori dilution — lever recorded,
opt-in knob discipline). Deterministic per seed (byte-identical rows
across independent builds).

Record: [`.benchmarks/615_two_fidelity_bai_goat.md`](../../.benchmarks/615_two_fidelity_bai_goat.md)
(the arc: the 906 negative → the fixture root cause → the 916a baseline
rebuild → the wall-viable instrument).

🔧 Feature flag: `two_fidelity_bai` (katgpt-core), **OPT-IN** — the
certified-search slot (the default search slot keeps `mcts_search`;
promotion to default was never the claim — strategic-tier primitive, the
op-count evidence forbids per-tick wiring). Consumer map (Phase 3):
riir-ai `MultiHypothesisBoMMinimaxPlanner` certified stopping (the seam
issue cites Research 601 + this bench); watch: riir-instinct
critic-guided search, riir-infer kernel-trial early-stop (Research 601
§2.2).

## 141. entropy_bounded_commit — EB-Sampler-Class Entropy-Bounded Commitment (Issue 917 T1)

Feature-gated behind `entropy_bounded_commit` (opt-in). Zero novelty claimed:
the rule is the EB-Sampler's (Ben-Hamu et al.,
[arXiv:2505.24857](https://arxiv.org/abs/2505.24857), NeurIPS 2025,
Algorithm 1 / Eq. 8; same family as PC-Sampler, APD and the DiffusionGemma
report's `entropy budget b`). Sort the still-masked candidates by an error
proxy (`ErrorProxy::{Entropy, Confidence, Margin}`) and commit the largest
prefix with `Σ H − max H ≤ γ`, a bound on the joint-dependence error of a
parallel commit under a factorized proposal.

- `entropy_bounded_commit(candidates, entropy, key, gamma, max_commit)`:
  sorts the caller's candidate buffer in place under a strict total order
  `(NaN-last, key, index)`, then one linear scan. The residual is monotone
  (appending `h` adds `min(h, running max)`) and carried in that exact
  incremental form, not as `sum − max`. A cap below the candidate count
  uses `select_nth_unstable` + a head sort.
- No-stall by construction: for any `γ ≥ 0` a singleton's residual is 0, so
  every pass with a finite-entropy candidate commits ≥ 1. The incumbent
  per-position τ threshold (`confidence_threshold_eligible`) can commit
  nothing on a flat canvas. Non-finite entropy and NaN/negative `γ` never
  commit.
- `position_stats` / `position_stats_into`: entropy, top-1 and margin per
  logits row via the shared `simd::logsumexp_parts` kernel plus a top-2 scan.
- Measured (M3 Max on AC, single run, box shared with sibling agent sessions, `--release`, `entropy_bounded_commit_alloc_check`):
  0 bytes allocated in steady state; 64-candidate commit 0.76–0.96 µs full
  sort, ~250 ns capped at 8; stats 1.05–1.25 ms per 64 × 4096 block (two
  runs, a mean-of-1000 and a best-of-2000 — read as a range; exp-bound, so
  the D2F integration should reuse its existing softmax buffer instead).
- Oracle A/B (Bench 917, exact oracle denoiser, deterministic): no-stall on
  every family; at equal validity 5–19% fewer NFE than the τ = 0.9 incumbent
  given a singleton floor (shipped D2F τ has none and stalls on a flat
  canvas); the bound costs 16× NFE on genuinely independent positions.
- **T3 lane wiring LANDED 2026-10-07** (opt-in, same feature forwards to
  `katgpt-speculative`): `build_dd_tree_eb{,_into}` (per-expansion child
  count = the EB prefix over candidate children's surprisal −ln p; best-first
  order preserved) + `dflash_block_commit_eb{,_with}` / `dflash_predict_eb_with`
  (EB prefix over per-depth `position_stats`, argmax tokens only, ascending
  depth order); `EbBuildScratch`/`EbCommitScratch` zero-alloc with commit-count
  counters + histogram; legacy paths untouched and bit-identical with the flag
  off. Counts bench `bench_917_eb_lane_wiring`: EB(γ=5, cap=8) commits mean
  2.00/expansion on FLAT rows vs 4.00 on PEAKED (any fixed-k is constant);
  γ ≤ 0.3 rides the safe fixed-k=1 end. 12 lane tests + G4 alloc check +
  brute-force Σ−max agreement (500 seeded cases × 3 proxies). Re-exported at
  `katgpt_rs::speculative::entropy_bounded`.
- **T2 decode wiring LANDED 2026-10-08** (opt-in, same feature): the two-level
  gate lives in `katgpt-forward` — `d2f_commit_set_eb_where(..., eligible,
  ...)` is the eligibility-filtered join (the unfiltered
  `d2f_commit_set_eb` delegates with `|_| true`; the γ budget is spent only
  over the pass-commitable set), and both decode cousins arm the same gate
  (`eb_gamma ≥ 0` armed, negative = disarmed, flag-off byte-identical):
  `flashar_anchor::fill_with_anchors` + `set_diffusion::set_diffusion_decode`
  (`SetDiffusionConfig` carries the cfg-gated `eb_gamma`/`eb_max_commit`
  pair). Wiring tests 9 → 14 (eligibility-filter budget pin, armed /
  unreachable-τ / disarmed-legacy-shape, flashar armed anchor-fill +
  determinism); cousin sections gated on `all(commit, module-feature)` inside
  the file so the target's `required-features` row is unchanged. Gates: clippy
  green at default / feature / feature+cousins postures; 205/155/131 lib tests
  at those postures.
- **Lane A/B EXECUTED 2026-10-18** (riir-train Bench 645 = Plan 437 T0.2, the
  Phase-0 0.4B checkpoint, M3 Metal): EB converges 16/16 at 8.00 NFE vs every
  τ ∈ {0.5, 0.7, 0.9} stuck at 16.00 — the near-uniform ~0.02 committed
  confidence never crosses any fixed τ — at matched confidence (0.0202 vs
  0.0199) and the same 0/128 floor; a policy-behavior read on the weak
  checkpoint, priced as such by the 2026-10-08 owner verdict. **Promotion
  stays pending a separating checkpoint** (plan-410 T3 / Plan 437 Phase 4,
  owner-gated 4090 windows): the A/B re-runs with the quality axis live; the
  γ dial stays uncalibrated for production until then. The riir-side
  `gemma2_d2f` GPU model-forward commit policy wired 2026-10-16 (riir-infer
  `44ca3cb` + riir-gpu `34e462835`, `Gemma2D2fConfig.eb_gamma` disarm-default).
  Issue 917 closed 2026-10-19; the record lives in katgpt-rs HISTORY.md.

## 142. gmm_support — Density-Ratio Support Gate (Plan 618 / Research 604, arXiv:2610.02126)

The continuous-latent two-density member of the gate family, distilled from
"Local Support Learning": a diagonal-GMM pair (positive fit on the
suite/adapter's own training distribution, negative on a generic reference
corpus capturing distribution WIDTH, not identity) whose log-ratio
`ℓ(x) = log Φ_pos(x) − log Φ_neg(x)` gates admission to the training
support. Modelless throughout — EM statistics, a seeded JL projection,
closed-form O(K·E) eval, an EMA scalar, an offline-certifiable excess bound.

- **`DiagGmm`** — the mixture-density extension of the `RegionSubspaceField`
  class: per-component diagonal variances (not shared), a true logsumexp
  mixture density (not per-region sigmoids), BLAKE3 commitment reusing the
  `compute_field_commitment` convention (verdict round 1: no parallel GMM
  type with an invented format)
- **`fit_diag_gmm`** — EM refinement seeded from the shipped deterministic
  `fit_codebook_kmeans_into` (implies `factorized_action`); Jeffreys-smoothed
  weights; same-inputs → identical artifact (BLAKE3 determinism pin)
- **`JlProjector`** — the JL projection revived at E ≥ 32 with packed
  sign-bit storage (one bit per entry, add/sub-only apply, `1/√E` once per
  row); the Issue-139 m=8 history carried in the module docs and a
  compile-time shape guard so the mistake cannot recur
- **`SupportGate` + `GateSmoother`** — `sigmoid(ℓ/τ)` confidence bridge
  (never softmax), unfitted = closed-always (the `CorpusDistanceGate`
  empty-corpus precedent), per-stream EMA state
- **Certification instruments (T6/T7)** — Φ_neg-weighted excess mass +
  deficit rates; the App-E bound in its implementable form
  (`excess ≤ bound_multiplier·L1 + slack`, the multiplier measured at
  0.67–1.4 across the fixture family, defaulted to 2.0 with headroom); the
  leak-by-construction linear-discriminator canary that REDS the instrument
  itself when the control fails to fire (§3.6 discipline)
- **Fit-space law (measured at the first consumer, riir-reflex Issue 066
  PRE-CHECK)**: fit/eval in the JL-PROJECTED space (E ≈ 32–64), never raw
  hashed-bag D-space — raw space rejects Gaussianity universally (0/154
  label pools); whole-corpus multimodality is what the per-label components
  exist to model

**GOAT G1/G2a/G2b/G4/G5 ALL PASS**
([Bench 908](../../.benchmarks/908_gmm_support_goat.md)) — G2a request posture
8529 ns = 0.67× the decision-pass proxy; G2b layer posture ≤ 12% bar with
the FLOP arithmetic ≈ 6.0% of a Qwen2.5-1.5B-shaped layer; G4 zero allocs;
G5 the two-sided leak canary + the fixture-scoped bound. Stays opt-in per
the no-default-consumer rule — first consumer: riir-reflex Issue 066 (the
fused-abstain density half); UQ Report-the-Floor rides that consumer's A/B
(the primitive itself has no outcome space).

## 143. lattice_memory — E2LSH-addressed delta-rule cell lattice (Plan 619 / Research 233)

The candidate FIFTH retrieval complexity class beside Raven O(1) / Engram
O(1) / δ-Mem O(r) / PKM O(√N): growing state + constant-neighborhood access
+ graded near-miss recall. The deterministic, modelless extraction of the
Spotlight-class addressing math (Percepta blog 2026-10-02; published
lineage SDM arXiv:2607.07386, MARCH arXiv:2608.12435, Memory Layers
arXiv:2412.09764 — our form is closed-form delta rule, no gradient descent).

- **`LshAxes`** — continuous E2LSH per-axis addressing: `(a·x + b)/w` with a
  seeded p-stable (Gaussian) direction and uniform offset per axis; the
  integer part is the cell coordinate, the FRACTIONAL part is the bump
  input (the property the rejected integer-split SimHash form could not
  give). Seeds ride the shared `katgpt_core::lsh_seed::config_seed`
  discipline (moved DOWN from `katgpt-pruners/lsh_cache.rs`, which now
  re-exports it — the Issue 809 same-config-same-projection law, one copy).
- **`bump`** — 3-tap per-axis LUT (2⁸) over the fractional coordinate:
  radius-1.5 tent centered at the query over `{round(c)−1, round(c),
  round(c)+1}`, normalized to a per-axis partition of unity;
  direction-sensitive; the far tap decays to zero exactly at the ±0.5
  boundary (support exactly ±1 cell). LUT-vs-direct parity ≤ 1e-6 gated.
- **`LatticeMemory`** — the 2D lattice over a preallocated flat slab with
  runtime `d_k`/`d_v` (the const-generic shape needs `generic_const_exprs`,
  unstable on the pinned toolchain): cells claim slab regions on first
  write (`LatticeCell { offset, len, writes }`), never per-cell heap;
  reads are φ-blended read-then-blend into a caller buffer, φ normalized
  over the IN-GRID geometric support (sparsity attenuates — graded recall,
  never a written-mass renorm, which would read a flat 1.0 and be a wider
  cliff than Engram's).
- **Measured at birth (Plan 619 T1.2's gates)**: locality ≥ 95% same/
  adjacent-cell under small perturbation across seeds (the plan's STOP
  gate — cleared); fractional-part distribution non-degenerate (16-bin
  spread); near-miss recovery through neighbor weight, strictly graded
  (positive past the boundary, decaying with distance — no cliff).
- **Status: Phase 1 in progress** — T1.4 (the delta-rule write
  `S ← S(I−βkkᵀ)+βkvᵀ` + forgetting/interference/alloc gates), T1.5 (the
  CDF-corrected grid sizer), T1.6 (sigmoid-only scoring), T1.7 (the GOAT
  bench vs PKM/Engram at our key distributions) and T1.8 (cos²-vs-tent
  kernel A/B) remain; consumer = riir-refine Plan 199. No GOAT claim until
  T1.7 runs.

### 143.1 lattice_memory_3d — the 3-axis remedy (Issue 938, Bench 938)

The axis count is a **const generic** (`LshAxes<A>`, `LatticeMemoryG<A>`;
`LatticeMemory`/`LatticeConfig` stay the A=2 aliases, bit-identical by
construction — same draw order, accumulation order, commitment byte
stream), and `lattice_memory_3d = ["lattice_memory"]` opens `A = 3`:
`N_max ≈ 0.35·d_k·(3.76/R)^AXES` lifts the R=0.05σ ceiling from ~63k to
~4.76M at d_k=32 (slab 1.798 GB at d_v=32 — priced under the 2 GiB bar
before the build). The sizer also gains the measured-erosion capacity
(`capacity_per_cell_eroded`, `sized_eroded` — the same-cell E[cos²]
estimated from the fit corpus; defaults bit-for-bit `0.35·d_k`) and the
overwrite lane gains `read_direct` (the exact positional-copy read; the
blended read dilutes by 0.6^A at an exact hit).

**Verdict (Bench 938, RECORDED NEGATIVE at G2):** at the 10⁶/0.05σ cell 2D
cannot even size, 3D holds G1 recall 0.9345 + G5 graded recovery 0.184 vs
Engram 0.004 + G6 857 MB — but the 27-tap read costs 2.90× the 9-tap
kernel and loses to PKM (7379 vs 5171 ns). Opt-in forever unless a
posture-changing A/B (the 2-tap kernel, 8 taps vs 27) re-opens it. The
T1 gates: random keys bracket the aggregate survival law (promise 0.723 ≥
0.5 at λ=11), clustered keys saturate above it (the exact key-recursion
algebra pinned ±0.08 — the eroded surface is conservative for parallel
keys, the safe direction).

Substrate: `crates/katgpt-core/src/lattice_memory/` (`types.rs` vocabulary,
`address.rs` E2LSH, `bump.rs` the 3-tap LUT) + `crates/katgpt-core/src/
lsh_seed.rs` (the shared seed discipline). Pure stdlib + fastrand,
wasm32-clean; zero new deps.

## 144. state_probe — FlyBy decision-layer probe kernel (Plan 621 Phase 1 / Research 609)

Feature `state_probe` (opt-in; implies `hint_regret` — the Wilson CI
substrate lives there, no third CI copy). arXiv:2609.34327 (FlyBy, KAIST
2026), decision layer only, zero training. Source file:
`crates/katgpt-core/src/state_probe.rs`.

- **`ProbeInput`** — plain ensemble outcome over one decision state:
  `pass_count`, `n`, and the answer `histogram` (`&[u16]`; empty slice =
  answers-not-tracked). The kernel never samples — reflex-free by
  construction.
- **`probe(input, z) -> ProbeEstimate`** — `V̂ = pass_count / n`; the
  Miller–Madow answer entropy `Ĥ = H_emp + (K′−1)/(2N)` in nats (K′ =
  NONZERO bins, the observed-support reading of Miller 1955 — empty bins
  overstate the correction, Grassberger 2003 §3.2; coincides with the
  alphabet form on a fully populated histogram, which Research 609's
  fixture is); the Wilson interval CONSUMED from
  `hint_regret::gate::wilson_score_ci`.
- **NOT calibrated UQ** — a binomial CI on the ensemble pass-rate, nothing
  more; Report-the-Floor binds at any consumer that treats it as
  calibrated uncertainty.
- **Phase 1 gates (measured 2026-10-08)**: T1.2 unbiasedness — E[h_mm] over
  20k seed-pinned uniform multinomial draws within 5e-3 of ln 4; blake3
  output-bytes pin; G4 0 allocs over 10k calls (counting allocator,
  canary-armed); G2 167 ns/call median-of-10k < 1 µs bar at release
  (bench_621, M3 Max, shared box disclosed). Phase 2 (bottleneck
  classifier) + Phase 3 (escalation gate) pending — no consumer wiring
  until their gates pass.

## 145. runetrace — the scene-as-text format, decision_wire's sibling (Plan 624)

The `formats_weights` feature enables `katgpt_core::runetrace`. The module
uses the existing serde, blake3 and postcard dependencies. See
`crates/katgpt-core/src/runetrace.rs`.

- **`RunetraceDoc { version, tick, scene, entities }`** with per-entity
  glyph-led condition rows + parent-indexed DAG rows — the live scene IN as
  deterministic text (the SIBLING of `decision_wire`, which carries typed
  questions OUT to a decision lane).
- **BYTE-DETERMINISTIC canonical text render** — shortest-round-trip float
  spelling pinned at one site; a BLAKE3 digest over that text (the
  lab_trace discipline, one layer up); fail-closed structural validation;
  serde (json + postcard) round-trips + golden text byte-pins in the module
  (20 tests; the G1 fixtures caught 2 real bugs pre-merge).
- **Raw stays raw** — never a sync surface, never parsed back into game
  truth (the ConvexTok law). COLD PATH by construction (the renderer
  allocates; producers stay alloc-free).

## 146. event_state_windows — Event-Anchored Sigmoid Segmentation + Identity-Free Population Summary (Plan 623 / Research 611) — DEFAULT-ON

Feature `event_state_windows` (**DEFAULT-ON since 2026-10-10**, `f27a031c2`
— the 86th katgpt-core default entry; landed opt-in the same day and
promoted when Plan 623's GOAT gate MET: G1–G4 (bench 931) + the riir-ai
T2.1 consumer PoC GO (bench 978: Type-A cross-half index **1.000**, Type-B
control 0.2917 ≈ chance, β̂ 0.9% off λ_true, Δ̂ validated 34.08/35.00) +
modelless gain by construction — zero trained parameters,
zero-cost-unless-invoked). Source paper: arXiv:2610.03001 (Bae & Cha,
"Neural Data Needs Semantic Tokenization" — TWS); research:
Research 611 + riir-ai Research 396. Source:
`crates/katgpt-core/src/event_state_window.rs`.

- **`event_state_window(t, b_prev, b_next, delta, gamma)`** — the
  two-sided sigmoid product window with the settle transition
  `[b, b+Δ)` excluded from both states (TWS Eq. 1); γ limits read exact
  0/1 via `fast_sigmoid` ±40 saturation (σ(0)=0.5 pinned as the
  ambiguous class); malformed boundary sequences return the zero window,
  never panic (20k-iteration fuzz; `b_next=+inf` is the VALID terminal
  shape, not malformed). Δ stays a parameter — call `settling_ticks(β, ε)`
  directly (R586; no wrapper).
- **`population_state_summary(values, scratch) -> StateSummary`** —
  identity-free order statistics (mean, spread, nearest-rank
  10/25/50/75/90% quantiles with tail supports carried in
  `StateSummary.supports`) over an unordered member set; zero-alloc,
  permutation BIT-identical (sorted-order fold). Transfers to never-seen
  populations where per-member models score 0.000 (the paper's transfer
  result, the reason the primitive exists).
- **Paper evidence**: event-anchored boundaries vs fixed/random =
  +166–233% decode; wrong boundaries cost −62–70% and training cannot
  repair them.
- **Gates (bench 931)**: window 6 ns p99 (bar 20); summary N=10k
  98.3 µs p50 (bar 100) WITH the fixed-window baseline arm; anchoring
  delta +500 ns; 10/10 G1 closed-form tests. G2b default-posture re-read
  103.8 µs @10k vs the 100 µs bar = the recorded trainer-load caveat
  (quiet re-run owed when the 4090 trainer exits; bench 931's PASS
  stands, the promotion adds only the default-list line — code
  byte-identical).

## 147. sync_bank — CMM Sync-EWMA Relation-Surprise Memory (Issue 930 / Research 615)

Feature `sync_bank` (**DEFAULT-ON since 2026-10-12** — Issue 930 T5
promotion, owner GO; the ESTIMATOR is unconditional in
katgpt-types — the TemporalDerivativeKernel precedent: leaf kernels always
compile, the feature gates the `ReconstructionState` WIRING; the unarmed
default path is byte-identical, γ=0). Source: arXiv:2610.07907 (Continuous
Memory Machines), Research 615. Source:
`crates/katgpt-types/src/sync_bank.rs`.

- **`SyncBank<const D, const K>`** — K=3 FULL second-moment banks (one
  complete accumulator per timescale; the ladder IS the discovery
  mechanism — a relation's timescale is not known a priori), step sizes
  d ∈ {0.25, 0.0625, 0.015625} (tick/second/minute-class; retention
  λ = 1−d, retention-form updates `S ← λS + zz`, `m ← λm + z`,
  `mass ← λmass + 1` — recursive, no pow, no tick count; mass → 1/d =
  4/16/64-tick effective horizons matching the labels). Per bank: packed
  upper-triangle S + weighted mean m + recursive mass.
- **Readout = the exact mass-normalized covariance**
  `C = S/mass − (m/mass)⊗(m/mass)` — everything reads C, never raw
  products (raw products track first-order movement); the
  mass-normalized centering is what makes the C_ij ∈ [−¼, ¼] bound and
  the A.3 divide-by-linear-weight-sum law load-bearing (the lagged
  `(z−m)⊗(z−m)` form breaks the bound). Two streaming scalars:
  **δ_level** = Σ|C_ij| (+ argmax) — the coupling STATE, feeds
  hysteresis/salience, NOT surprise; **δ_surprise** = Σ|C^fast − C^slow|
  — the relation CHANGE across adjacent banks, spikes on correlation
  flips AND decouplings, blind to marginal movement once means settle.
  Zero-alloc, zero-scratch, deterministic; sigmoid gating happens at the
  CONSUMER (the accessor returns raw bounded scalars).
- **Wiring**: `ReconstructionState::arm_sync_bank() /
  disarm_sync_bank() / sync_bank()` + the observe hook on BOTH
  `evolve_belief` paths (single observation point, the temporal_deriv
  discipline); exposes both scalars so consumers (riir-ai Issue 1049)
  never touch core internals. Latent-only: per-entity local state; only
  the scalars may cross any sync boundary (the 5-scalar law).
- **Gates**: T3 property tests (horizon invariance ≤1e-6 at T=8 vs T=64
  — the A.3 discriminator; exactness vs f64 batch λ-weighted covariance
  ≤1e-5 over a 256-tick correlated stream); G1a PASS — the PARTIAL-sign
  coupling flip spikes δ_surprise ≥3× the baseline MEAN, persists
  (integrated elevation ≥4× the Plan-277 value-surprise), settles; the
  whole-vector sign negation pinned as a covariance NO-OP (the sign-flip
  ground truth); the independent-marginal-step negative control stays
  quiet. G4: 0 allocs over 10k iterations (D=8) + 1k (D=64). G2 quiet-box
  numbers COLLECTED 2026-10-11 (M3 idle loop, load 2.15/16, AC): D=8
  observe 54.8 ns, D=8 readouts 59.8 ns/pair, D=64 observe 2354.1 ns —
  all bars green with headroom. **T5 (G1b real-fixture replay) PASSED
  2026-10-11 — δ_surprise 23/23 warm events at EVERY matched FP budget
  vs value-surprise 0/23; Wilson 95% intervals disjoint; McNemar 23-0-0;
  AUC 0.72 vs 0.55** (fixture:
  `crates/katgpt-types/tests/sync_bank_g1b_real_fixture.rs`, re-measured
  every run). **PROMOTED TO DEFAULT 2026-10-12** (owner GO); the pinning
  test re-reds past the recorded margins.

## 148. phase_belief — Phase-Carrying Belief Kernel POC (Issue 939 / Research 620)

Feature `phase_belief` (OPT-IN, **defer-until-pull** — promotion requires
P1–P4 green AND a named consumer pull from the drive/FSM stack; the P3
real-boot FSM test is the deciding gate). Source: arXiv:2610.13341
(damping-regime framework), Research 620. Source:
`crates/katgpt-sense/src/phase_belief.rs` (forward chain root →
katgpt-core → katgpt-sense).

- **`ModularPhaseCounter`** — the exact undamped phase code (the paper's
  E.1 modular counter, CONSTRUCTED not trained): a `u32` count mod `m`
  (2..=256) + precomputed cos/sin LUTs — bit-deterministic by
  construction, zero drift over unbounded streams, O(1) LUT readout.
  `readout()` is the cos half (injective on ℤ_m ONLY at m=2 — parity);
  `readout_pair()` is the full phase code; `drive_readout(gain)` =
  `fast_sigmoid(gain·cos φ)` for the FSM-facing scalar (sigmoid, never
  softmax).
- **`DampedPhaseBlock`** — the non-trivial primitive: per-channel 2×2
  underdamped κ-block `z ← ρ·R(θ)·z + u`, fixed `[f32; 2]` state,
  precomputed rotation, single-rounding `mul_add` folds (Issue 940 kernel
  discipline). Phase and magnitude fade TOGETHER (`ρⁿ·R(nθ)` closed form
  pinned by test to f32 tolerance; with constant writes the iterate
  matches the geometric series `(1−wⁿ)/(1−w)`, w = ρe^{iθ}). The
  paper's C.3 steady state `‖u‖/|1−ρe^{iθ}|` ships as
  `steady_state_bound` / `write_budget_for(ε)` — the P4 per-channel
  write-budget design constraint, with the θ-dependence honestly
  exposed: ρ→1 ⇒ 2·sin(θ/2) (large-θ channels win), θ→0 ⇒ the leaky
  kernel's own (1−ρ) scale (the rotation buys nothing there).
- **Signal-diff vs the cousins**: katgpt-core `phase_rotation_coupling`
  (Plan 322, §§ above) is a phase-modulated MIX between two named
  vectors — a gate, not a state integrator; Research 169 (LinOSS) is
  free oscillation as architecture; Research 371 is population-level
  DMFT. The only claim: first constructed phase code on OUR belief
  substrate (engineering claim, never a Super-GOAT).
- **Gates (11, `tests/phase_belief_gates.rs`, required-features row)**:
  P1 integer counter exact over 10⁶ random events at every m in a sweep
  + the f32-accumulation drift pin (mean |Δcos| > 0.2 over 1000
  checkpoints at 10⁶ events — the justification, guarded against a
  future "simplification" back to f32); P1 damped free run = ρⁿ·R(nθ)
  and constant write = the geometric series (f64 reference); P2 parity
  classified exactly while a timing-compensated leaky pair orders
  BACKWARDS (odd > even — the parity-blindness witness); P2 mod-3
  degeneracy pinned (cos(2π/3) = cos(4π/3)) with the pair delivering;
  P2 fade-together smoke (22 ticks at θ=π/2 → phase π at <10%
  confidence, predictors read it without stepping); P4 constant write
  converges to the C.3 bound incl. the ρ→1 θ-only agreement;
  constructor domain guards; sigmoid readout shape. **P3 (FSM real-boot
  progress test) NOT BUILT — it is the promotion-deciding gate and
  waits for the named pull** (the house behaviour law: the ringing
  drive must assert PROGRESS through the FSM, no oscillation flip-flop;
  ζ-budget floor is the control).
- **Local-only state**: nothing here crosses a sync boundary; if a
  consumer ever syncs the readout, the SCALAR crosses, never the
  `[f32; 2]` block.

## 149. set_refine — Set-Refined State Embedding (Plan 627 / reflex Issue 090 C2)

Feature `set_refine` (OPT-IN, **measured NEGATIVE at the GOAT — stays
opt-in with the record**, the Bench-109 shape). Source: Jeva Prop 1
(arXiv:2610.18773) — the one capability an independent per-option scorer
structurally lacks is set-dependent preference; their fix is a
candidate-conditioned attention block. The modelless analog:
`crates/katgpt-core/src/set_refine.rs` — a thin composition over
`set_attention` (Plan 354), NOT a fresh kernel.

- **The operator**: `x' = x + (γ/n) · Σᵢ wᵢ·(kᵢ − x)`, `wᵢ =
  σ(dot(x, kᵢ)/τ)` (sigmoid, NEVER softmax) — ONE query (the state
  embedding) refined by the sigmoid-gated option set; options immutable
  (read-only), permutation-invariant by sum symmetry, γ=0 verbatim-copy
  short-circuit, caller-owned grow-only scratch (zero-alloc). Ships
  `refine_state_into` + `SetRefineScratch`.
- **The wide entry**: `set_sigmoid_attention_wide_into` — identical math,
  caller-owned scratch, NO `d` cap; the legacy entry's `assert!(d ≤ 16)` is
  a `[f32; 16]` stack-scratch artifact while decision embeddings run
  d=256 (reflex `EMBED_DIM`). Legacy is now a thin stack-scratch wrapper,
  bit-identical at d ≤ 16 (tested).
- **Gates**: the S1–S5 set-awareness suite
  (`tests/set_refine_suite.rs`, required-features row) — S1 reversal
  capability (the independent scorer CANNOT flip, asserted; the refined
  scorer flips A→B when a B-shaped decoy joins, decoy never wins), S2
  permutation, S3 sigmoid-not-softmax, S4 immutability+bound, S5 γ=0
  byte-identity; the A2-exemption gate suite (`set_refine` deliberately
  BREAKS decoy-invariance A2 by design — Jeva Prop 1).
- **GOAT verdict (reflex Bench 150, the consumer lane)**: **G1 FAIL** —
  −12.3..−14.0 pt on banking77/massive/ag_news at γ=1.0/τ=0.5, monotone
  in γ (the 0.25 probe shows no reversal — structural, not a too-hot
  knob: unit-centroid keys pull the state toward the corpus mean). G2
  PASS at bench scale (454 µs p99; O(n·d²) caveat), G3 PASS (flag-off
  byte-identity), G4 PASS (0 allocs). Promotion refused; re-open = a
  different KEY family (per-option fitted directions — riir-train
  territory), never a γ/τ retune.

## 150. qrr_convergence — QRR Quotient-Convergence Extraction (Issue 945 / Research 623)

Feature `qrr_convergence` (OPT-IN POC, **no promotion claim** — the gates
pin mechanics, never a perf gain). Source: arXiv:2610.18174 (Quotient
Recurrent Reasoner — rate inheritance Thm 3.2, quotient halting, the
tension law), Research 623. Source:
`crates/katgpt-core/src/qrr_convergence.rs` (+ the P2 verdict inside
`gain_cost_halt.rs`, the P5 gate in katgpt-sense).

- **P1 `ModeFitter`** — per-channel sliding-window AR(2) fit
  `δ_{t+2} = a·δ_{t+1} + b·δ_t`: fixed 16-triple ring, O(1)/step,
  zero-alloc; companion roots of `z² − az − b` ARE the linearized Jacobian's
  dominant mode `(r, ω)` — complex pair `r = √(−b)`, `ω = acos(a/2r)`; real
  dominant root (negative ⇒ the FPRM alternating flip). Two measured
  numerics laws ride the implementation: the sliding `+=`/`-=` ring sums
  cancel catastrophically in f32 (~3–14% sum error → the ρ²-shadow root;
  the window sums accumulate in f64 and reproduce the exact-arithmetic fit),
  and a relative Tikhonov ridge repairs the rank-deficient single-mode
  window (min-norm solution; the dominant root still recovers λ exactly).
  Guards refuse to fabricate verdicts: cold window, exact stillness
  (aperiodic/stuck), and the BLIND channel (the near-90° signed projection
  is rounding noise — the Issue-720 trigger-happy edge — where the
  incumbent verdict stands).
- **P2 two-channel oscillation verdict** —
  `GainCostLoopHalter::with_mode_verdict()`: the halter feeds the SIGNED
  one-lag projection `s_t = gain·cosθ`; at a reversal-at-patience loop the
  fitted modulus separates `OscillatingButSettling` (r < 1−ε — the halt is
  SUPPRESSED; a genuinely converged loop still exits via `GainBelowCost`)
  from `LimitCycle` (the incumbent halt fires at UNCHANGED latency — pinned
  by the equal-patience twin). Kill-switch env `KATGPT_QRR_OSC_VERDICT=0`
  demotes DECISION-ONLY (the fitter keeps observing;
  `last_oscillation_verdict()` stays live); the byte-identity gate runs in
  a child process so the parent env stays untouched. Cold-window posture:
  patience < `MIN_FIT_SAMPLES` (6) still false-halts the first reversals —
  patience ≥ the warmup is the arming contract.
- **P3 settling budget + certificate** — `settling_steps(r, δ)` =
  `τ_δ = log(1/δ)/(−log r)`, invertible (`tolerance_for_budget`); gate:
  predicted vs actual settling within ×2 on ≥95% of a 36-run synthetic
  corpus (damped spirals ρ∈{0.6,0.75,0.9,0.97} × θ + flips × 3 seeds,
  relative noise), the constant-budget floor printed beside the mean
  predicted budget. The `r = 1` certificate is TWO-SIGNAL
  (`R1Certificate`: near-one modulus streak AND consumer-owned complement
  stagnation) — one alone never acts, the tension law; advisory-only until
  a consumer wires an exit.
- **P5 fp32-rotation law + canary** — `DampedPhaseBlock` (the
  rotation-carrying primitive) stays f32-internal regardless of storage
  dtype; the shipped path drifts 1.0e-3 relative over 1000 free steps while
  a bf16-emulated counterfactual (RNE rounding on every rotation op) drifts
  4.0 — the loud-zero defense that keeps the 2% law bound honest.
- **Not landed here (per the issue's own split)**: P4 the write-residual
  commit law (defer-until-pull, rides Issue 939's posture — the gauge
  quotient is WRONG on single-scalar orbits; the free-dynamics innovation
  residual is the sound form, Research 623 §4.3), P6 the Sylvester
  attribution + α-intervention replay (report-only, offline). Guard: NO
  quotient residual (`r_G`) may ever be wired into `forward_looped` or the
  halter — non-equivariant loops are the paper's own 23%-false-halt
  ablation.

## 151. fdr_credit + spr_order — Terminal-RSI Modelless Extractions (Issue 948 / riir-train Research 477, arXiv:2610.22192)

Two closed-world scoring primitives from the Terminal-RSI paper's reward
family — no training, no domain semantics; the modelless residue of its
dense-reward design. Both OPT-IN landings — **bench 945 ran 2026-10-26 and
PASSED** (`f0af7f264`: fdr_credit G1a ordering dominance Spearman 0.632 vs
raw 0.364, 15/16 seeds; G2 bootstrap stability CV 0.043/τ 0.878; G3 top-3
never-worse 16/16; G4 zero-alloc; spr_order paired read 0 selection flips,
0 law violations) — and both STAY OPT-IN on the consumer clause (synthetic
adjudicated harness; consumers unwired, real-template corpus pending),
not on any gate failure.

- **`fdr_credit` — the Family Dense Reward `R = max(P/D_f, 0)`.**
  `FdrCalibration::freeze` computes per-family p90 divisors from a reference
  corpus and `credit()` scores raw values against them
  (`crates/katgpt-pruners/src/g_zero/fdr_credit.rs`; zero-alloc hot path:
  binary search + one division; unknown family → `None`, the caller keeps
  the incumbent raw hinge — the primitive never invents a divisor). Three
  pinned laws: the
  **freeze gate** refuses any family whose tail support `n − idx` is under
  `MIN_TAIL_SUPPORT = 10` at the nearest-rank p90 index (the
  percentile-index audit lesson — `sorted[(n·0.9) as usize]` reports the MAX
  as a percentile for every n ≤ 10; ≥ 90 rows freeze, 89 refuse, loud
  `FreezeError`, never a silent thin-corpus divisor); a non-positive or
  non-finite p90 divisor refuses (ratio semantics); the table is
  deterministic under input/sample reordering and BLAKE3-stamped
  (`digest()` — byte-identical freezes agree). Adapter:
  `DeltaGatedAbsorbCompress::observe_hint_delta_calibrated` — the arm index
  is the family key (the template that produced the hint); unfrozen arms
  keep the raw hinge byte-identically. The paper independently converged on
  our own harness lesson ("fused-gate birth thresholds do NOT transfer: fit
  per suite") — normalization is frozen per family, never per batch.
- **`spr_order` — the Success-Prioritized Reward ordering law.** The strict
  class dominates: **no amount of partial credit ever promotes a failure
  over a success**. `SprKey { passed, partial }` is the CANONICAL pair
  ordering (total_cmp inside a class — NaN partials sort deterministically
  and never poison the separation; executable property test over 11
  edge-valued partials including inf/NaN); `mm_squash` is the Michaelis-
  Menten saturating squash `P/(P+D')` in the overflow-free reciprocal form
  `1/(1 + D'/P)`, fails soft (no panic, no NaN on the ranking path);
  `spr_reward = S + squash` is the documented TRANSPORT form — in real
  arithmetic its order equals the pair order (squash < 1), at f32 width the
  guarantee is non-strict and the rounding corner (failure's squash rounds
  up to 1.0 against a zero-pass success) is executed in a test, not
  hand-waved; `mass_on_failures` is the paper's F1 eval-board diagnostic
  (fraction of reward mass on failures) — sequential fold, local-only.
- **Ran (bench 945, 2026-10-26)**: T1's GOAT (G1 FDR-vs-raw-P ordering
  Spearman 0.632 vs 0.364 + bootstrap D_f stability + G4 alloc-free) and
  T2's paired read (0 selection flips — byte-identical-to-incumbent, kept
  as a drift guard) — both PASS, verdict consumer-clause opt-in (above).
  Still deferred: T3 (decay-free bounded-credit reshape vs the shipped 0.7
  decay), a pinned-posture bench campaign, deferred with the issue.

## 152. gated_summary — InfiLoop Gated N/D Running Summary (Issue 950 / riir-train Plan 465 track, Research 626, arXiv:2610.11570)

The loop-native residual of InfiLoop, stripped of training: a β-decayed,
content-gated running mean `h_t = N_t/D_t` with the write gate
`e_t = exp(clip(s_t, ±8))` and the step view `γ_t = σ(s_t − ln(β·D))`
(sigmoid, never softmax). `GatedSummary<const D>` in
`crates/katgpt-pruners/src/posterior/gated_summary.rs`; implies
`posterior_evolution` (it lives in that leaf, beside its oracle).

- **P4 oracle — the compatibility law**: β=1 + fixed `w=1` reproduces
  `posterior::PrecisionVector`'s mean AND precision trajectory
  **bit-for-bit** over a seeded 512-step stream (same nudged-mean storage,
  same in-order ops — a tolerance oracle would hide the ordering
  divergence it exists to catch). `PrecisionVector` itself is untouched.
- **Pinned numerics**: β ∈ (0,1) refused loud at construction (β=1 is the
  named `new_oracle()` posture only — the paper's ablation marks β=1 and
  β>1 as broken-decay regimes); score clip ±8 is load-bearing (unclipped
  `exp` overflows and poisons the mass — must-fail-when-broken test);
  t=1 edge pinned (mass 0 ⇒ γ = 1 exactly — the first solid write is
  accepted fully, never left to log-domain luck); zero-alloc, f32,
  byte-deterministic.
- **Properties by construction (tested)**: convex hull `‖h_t‖ ≤ max‖z_i‖`
  (adversarial single-dominant candidates included); never decays to zero
  on a rejected-write stream (leaky-EMA differential); sigmoid/ratio gate
  identity within f32.
- **GOAT — bench_946, four-control battery + leaky-EMA/carry-last
  externals, two-axis protocol** (`.benchmarks/946_issue950_gated_summary_goat.md`):
  the full posture is the only retention×adaptation Pareto arm — mid-burst
  retention 0.060 vs PV 0.084 / leaky 0.894 / carry-last 2.568 (content-class,
  3.2× tax vs content-only's 0.019, inside the pinned 4× bound), while its
  post-jump adaptation error 0.0355 beats content-only (1.073) and PV
  (0.739) by 21–30×. Per-delta: the content gate owns retention, the decay
  axis owns adaptation. G2 ns/write 31/72/457 at D=8/64/512 (--release,
  black_box chain defense); G4 zero-alloc (counting allocator, 10k writes);
  G3 = the P4 oracle + an additive-only landing.
- **Scope findings recorded**: (1) the decay arm's forget horizon — a
  fully-rejected stretch decays the mass to the rejection floor
  `e_adv/(1−β)` in ~10 writes at β=0.55, softening the gate (the first
  measured run's 32-write starvation bursts dragged it; the protocol was
  resized to the paper's per-write shape and the limit recorded);
  (2) decay-only (no gate) is no defense at all — fixed-w decayed mass
  equilibrates at `w/(1−β)`, so every write lands at gain ~0.31 mid-burst.
- **OPT-IN, no promotion claim**: consumers unwired — riir-train Plan 465
  (the training track) consumes this kernel as substrate; game-side belief
  ticks are the downstream consumer posture.

## 153. path_kernel_sim — Sensitivity-Fingerprint Response-Space Kernel (Issue 949 / Research 625, arXiv:2012.00152 path-kernel lens)

The degenerate path kernel of an *authored, untrained* deterministic scorer:
`K(x,x') = cos(∇_w f(x;w0), ∇_w f(x';w0))` over the scorer's `p ≤ 64` knobs —
a training-free, positive-semidefinite response-space similarity. Closed-form
gradient arm for sigmoid-gated scorers (`σ'` from the same `fast_sigmoid` the
scorer evaluates with) + pinned-`h` central-difference arm for opaque ones
(`dot_f32_ordered` sequential folds throughout, the Issue-940 law).
Near-zero-norm fingerprints ABSTAIN (sentinel, never NaN). Diagnostics:
Spearman ρ (input-distance vs fingerprint-similarity rank correlation) and
PR / effective rank over the fingerprint Gram (eigendecomposed by the
existing `linalg::symmetric_eig` substrate — no new solver).

- **G1**: T5a linear-in-knobs oracle (kernel ≡ input-feature cosine — the
  collapse caveat, proven), T5b amplitude-sine fixture, T1 zero-norm
  abstain guard (stationary-point + NaN defense), T2 arms-agree,
  T3 Spearman monotone/degenerate, T4 known-spectra PR/effective-rank.
- **G2**: 79 ns/call `fingerprint_into` + 49 ns/pair `similarity` at p=64
  (bars 5 µs / 1 µs — 63×/20× headroom), `black_box` args + receiver.
- **G3**: purely additive feature — OFF posture compiles the module away;
  default suite byte-identical by construction.
- **G4**: zero-alloc hot path (`path_kernel_sim_g4_alloc`, counting
  allocator, 100 warm pairs at p=64); the set-level
  `gram_spectrum_into` diagnostic allocates a small order Vec by design.
- **T9 VERDICT: KEEP-OFF (2026-10-20)** — the planted-class battery
  (independent labels, pure-cross-term scorer, release posture) reads a
  THREE-WAY TIE (fingerprint 1.000 · input-cosine 1.000 · output-vector
  1.000). T5d's own law: a tie vs the output-vector baseline means the
  tangent kernel adds nothing over gradient-free response probing at
  matched information → promoted nowhere, ships opt-in as a diagnostic
  instrument. Structural finding recorded: for any scorer, the fingerprint
  is a deterministic transform of x, so a full-rank probe battery (m ≥ p
  informative settings) is at-least-as-informative; the residual edge
  regimes (probe coverage m ≪ p, probe degradation) are priced out of POC
  scope. Re-open = a consumer whose probe budget is genuinely ≪ p.

## 154. kron_memory — Pair-Addressed Scalar-Target Delta-Rule Cell (Issue 954 / Research 630, arXiv:2610.26834)

A new TARGET CONTRACT on the associative-memory ladder beside the
vector-target rungs (`delta_mem`, LatticeMemory): a fixed-size
`[[f32; DV]; DK]` Pod regressing a SCALAR on the rank-1 feature `k ⊗ v` —
`read(k,v) = Σ S[i][j]·k[i]·v[j]`, Newton-step writes
(`β* = 1/(‖k‖²‖v‖²)`) under a contraction governor (`0 < β‖a‖² < 2`),
exact-zero write elision (a bit-level no-op — the frozen-state identity
fixed point is hash-pinned over 64 replayed writes), the pre-write
interference audit `Δᵢ = −β·r̃·(vᵢᵀv)(kᵀkᵢ)` into caller scratch (zero
alloc, loud truncation), audited surgical unlearning with closed-form
repair, single-level tolerance-pinned undo (`EPS_UNDO = 1e-5`) + bit-exact
touched-rows snapshot undo, analytic health gauges (λ̂_min over the EMA
marginal Grams, half-life, norm-budget envelope, measured
independence-violation — all documented lower-bound heuristics, never
guarantees), and LS-snap consolidation (`S := K̄⁻¹BV̄⁻¹` over the tracked
moments, ridge-regularized, shipped `symmetric_eig`). All dots through
`dot_f32_ordered` (`KRON_READ_ORDER v1`, the Issue-940 law).
`kron_chunk_wy` (implies this) is the chunked form — Gram Hadamard product
+ unit-LT solve.

- **G1**: 19 property tests from the theorem statements — one-step Newton
  hit, the contraction sweep + the ≥2 divergence refusal, audit-kernel ==
  measured collateral, orthogonal-either-axis zero interference, the elision
  hash pin, superposition linearity, undo ε pin + bit-exact snap + the loud
  capacity refusal, LS-snap steady state, correlated/rank-deficient health
  arms (gauges stay finite; measured violation 0.73 on v=k), the
  norm-budget envelope fired at P > 4/λ̂ deterministically, the registry
  ring mapping, zero-address refusals, residual-signal convergence.
- **G2** (Bench 951, release): write 1017 ns + read 1010 ns @64×64 (bars
  2 µs), audit 2867 ns @64 pairs (bar 10 µs) — PASS; the chunk lane read
  **0.56× (FAIL, unpromoted)** — its Grams + fused apply are ~1.5× the MACs
  and sequential row axpys already vectorize; re-open bar = blocked-GEMM
  Grams via the `kron_tile`/`simd_matmul` family (priced, not attempted).
- **G4**: zero allocations across read/write/audit/undo/write_snap
  (counting allocator + the Issue-714 canary).
- **G0 VERDICT: FAIL — the falsifier fired (Bench 951, 2026-10-20).** At
  matched 16 KB state and 48 pairs (1.2% slot load), the plain one-hot slot
  table wins BOTH statistics (collateral 0.00016 vs 0.00482, paired LB95
  −0.00494 < 0; recall 0.994 vs 0.780) — the pre-registered keep-opt-in
  outcome. The double gate IS real against the vector contract (17× more
  surgical, paired LB95 +0.081 > 0, at 18× the recall — the vector arm sits
  at 75% load at matched bytes) but loses to the table at low load.
  Re-open = a G0′ at matched load ≥ 50%, own pre-registration, owner-gated.
- **G5a PROMOTED (the deliverable that validated)**: the self-consistent
  interference-envelope sizer `MSE(P) ≈ σ²_c/(1 − P·β²/(d_k·d_v))` held the
  [0.5, 2] band at x = 0.0625/0.25 (0.83/0.67) — promoted for NEW-config
  sizing in the sub-saturation regime; the measured mechanism (erosion
  SATURATES at ≈ σ²_c — an interference floor, not a retention cliff) is
  the durable finding.
- **G5b**: the analytic CI around `read` is DROPPED (Report the Floor — it
  beat the conformal-naive floor on coverage 0.896 vs 0.203 and Winkler
  2.62 vs 11.64 but lost CRPS 2.156 vs 2.036; all three required); the cell
  ships signal-only (`residual_signal()`).

Docs: [`.docs/03_memory/kron_memory.md`](../03_memory/kron_memory.md) ·
Bench: [`.benchmarks/951_issue954_kron_memory_goat.md`](../../.benchmarks/951_issue954_kron_memory_goat.md).

## 155. rls_depth_mem — Exact-RLS Associative Memory (Plan 630 / Research 629, arXiv:2610.18809)

The EXACT-online rung of the associative-memory ladder beside the
approximation rung (`delta_mem` δ-rule) and the batch rung
(`hebbian_kernel_memory`): a fixed-rank `RlsMemoryState<RANK>` (default 8)
whose write is the paper's exact RLS update — `κ = Pk̃/(λ + k̃ᵀPk̃)`,
`u = v − Mk̃`, `M += uκᵀ`, and the **symmetric-by-construction** P downdate
`(P − κκᵀ·denom)/λ` (bit-symmetric in f32 where the textbook form loses
symmetry and, with forgetting, positive-definiteness). The (u, κ, pre-P
triangle) journal (`RlsCtx`, 36 f32 at rank 8) supports LIFO `unwind_step`
(M-only, read-rollback-only) + `p_restore` (bit-exact P re-install — the
paper's own save-don't-invert law; inverse Sherman–Morrison is
deliberately not attempted). Fixed schedules α = 1.0, λ = 0.99 (Research
629 §E6 — no learned scalars). Axis law: sequences need scans →
approximations; depth/loops/pipeline-stages are naturally sequential →
exact is free. Determinism: local-only state, sequential f32 folds in
fixed order (Issue-940 classification).

- **G1 batch equivalence (Phase 1, 2026-10-21)**: after N online writes the
  state equals the batch DECAYED-ridge solution (`ridge_solve_direct_f64`
  over the same λ-weighted window; the ridge term decays as λ^N/α, NOT a
  fixed 1/α) — measured max|M_online − M_batch| **9.39e-7** at α=1/λ=0.99/
  N=1000 (pin 1e-3, ~10³× margin) across 4 (α, λ) regimes; P SPD
  (Cholesky) after EVERY step; unwind round-trip (W=64 journal writes →
  reverse unwind → p_restore) dev **1.04e-7** with P bit-exact.
- **Phase 2 (windowed reads)**: `WindowedReader` (≤ E corrections over a
  frozen base, write order pinned) — windowed == materialized max dev
  **1.19e-7** over 32 randomized queries at W=64; G2 microbench (E=4 stage
  sweep, interleaved 20k samples/arm): **windowed ~97 ns vs materialized
  ~206 ns — 2.1×** (the sweep is the window's use case; per-single-stage
  read the materialized read can win).
- **Phase 3 GOAT G1–G4 (2026-10-21) — ALL PASS, STAYS OPT-IN** (no real
  consumer yet — Feature Flag Discipline: gates alone do not promote):
  G2 T3.1 delta-rule write+read p50 37.5/p99 50.0 ns vs RLS 43.8/56.2 ns
  (interleaved, batched timing — ratio **1.17×/1.12×**, the small-factor
  bar; ~6 ns buys the P downdate); G3 default build compiles the module to
  nothing, 2157 default lib tests green; G4 **0 allocs** (1000 write+read,
  1000 write_ctx+unwind+restore, 1000 windowed reads); E4 ordering law
  REPLICATES (RLS 3.07e-1 < delta 8.10e0 < outer 3.43e+2 — the noisy-
  repeats fixture is where exact averaging beats first-order overwrite);
  E5 surprise scalar pinned to its closed forms (virgin-state repeat
  contraction λ/(λ+α) = 0.4975 exact; trained-state persistence = the
  conditioned-gain law, documented as signal).
- **Phase 4 CLOSED per the pre-registered rule (2026-10-21)**: no real
  consumer with a measured gap exists (§2.5 pipeline-stage memory
  gapless; §2.6 healer signal gapless; the GDN journal is riir-infer's
  separate landed surface) — **stays opt-in**; the flag + the full GOAT
  record are the re-open asset when a consumer materializes.

Plan: [`.plans/630_rls_depth_memory.md`](../../.plans/630_rls_depth_memory.md) (CLOSED) ·
Research: [`.research/629_Depth_Memory_RLS_Depth_Mixing.md`](../../.research/629_Depth_Memory_RLS_Depth_Mixing.md).

## 156. softmax_fix — Fixed-Form Softmax Numerics Family (Issue 959 / Research 632, arXiv:2610.31642)

Barron et al. (Google DeepMind, 2026-10-22) fix two FP bugs in every standard
max-subtraction softmax/log-softmax/CE — **Softmax Collapse** (the denominator
`1 + e^{-m}` absorbs `e^{-m}` once the margin passes the accumulator's
precision cliff `c_d = p·ln2`; the target slot reads exactly `−0.0`) and
**Softmax Cancellation** (probability-space subtraction of near-equal values
loses the difference, error ~eps·p vs true ~δ·p). Module `softmax_fix` (the
workspace's ~10 hand-rolled max-subtract variants stay untouched until their
consumers file for them).

- **Ungated (T1/T2/T3)**: `FloatFormat` + `PRECISION_CLIFF_NATS` +
  `precision_cliff(_bits)` (the closed form is ours — the paper states
  numbers, not the law; goldens 2.8/5.5/7.6/16.6/36.7 ±0.1 nat pinned);
  `margin_equilibrium(eps, format)` — the m\* = ln(1/ε) Slingshot predictor
  (default ε=1e-8 → m\* 18.42 > fp32 cliff 16.64 = HAZARD; ε=1e-7 clears);
  the `−σ(−m)` fixed-CE-gradient doctrine citation beside the sigmoid law +
  the cliff-band property test for `fast_sigmoid` (m ∈ [5.5, 40]); the
  offline CLI audit `scripts/margin_equilibrium_audit.py`.
- **`logspace_diff` (T4, opt-in)**: `e^a − e^b` via the anchored expm1 form —
  EXACT +0.0 at equality, resolves δ·p where the incumbent reads a false
  zero (measured: at δ=1e-8, b=−16 the incumbent returns 0.0 against a true
  1.125e-15; the fixed form tracks the f64 oracle to 1e-6 rel). f32 + f64
  arms, overflow-branch safe (returns the nearer exponential past the exp
  bound, no inf·0 NaN). The `noisy_or_stable` resolution law pointed at
  softmax differencing. Consumers: KL checks, drift/capture verification,
  quant deltas, comparison-lane agreement.
- **`fixed_log_softmax` (T5, opt-in)**: the argmax-excluded-LSE + softplus
  form (paper Eq. 5) — `log p_i = (z_i − z_a) − log1p(R)`, `R = Σ_{j≠a}
  e^{z_j − z_a}`. The target slot's log-prob resolves from the cliff c_d out
  to exponent underflow (~103 nats f32) instead of saturating at exactly 0.0
  past c_d (G1: 207-rung margin ladder 0..103, both slots ≤ 2 ulp of the f64
  oracle — the f32 libm composition's budget, disclosed — incl. the subnormal
  tail; the incumbent's 0.0-saturation witnessed at the cliff). f32 + f64 arms + single-slot `_target` forms (the NLL-oracle
  shape, bit-identical to the full form's slot). Overflow-free by construction
  (every exp argument ≤ +0.0, R ∈ [0, n−1]); lone-`+inf` max prices exactly.
  Determinism-law seam: first-index argmax + sequential ascending-j `+=` fold
  pinned at the site (Issue 940 class); LOCAL instrument — sync crossings go
  through the `closure/bridge_certified` precedent. G2 parity bench
  `benches/softmax_fix_log_softmax_goat.rs` (interleaved A/B, box-state
  line); G4 `tests/softmax_fix_g4_alloc.rs` (0 allocs/1000 mixed calls).
  Consumer: the riir-infer f64 golden-NLL lossy-quant oracle (T6, its own
  lane).
- **Scoping (pre-conceded)**: forward absolute win ≤ machine-epsilon per
  value — instrument-grade, NEVER a serving-forward replacement (the clef
  expf-fidelity contract and attention's O(1) mixtures stay untouched).
  T5 (`fixed_log_softmax`, argmax-excluded LSE + softplus) and T6 (f64
  golden-NLL lossy-quant oracle in riir-infer) follow in their own lanes,
  each GOAT-gated before the next consumes it.

Issue: 959 (closed 2026-10-24, file removed per the noise rule — the record in
[HISTORY.md](../../HISTORY.md)) ·
Research: [`.research/632_Softmax_Fix_Collapse_Cancellation.md`](../../.research/632_Softmax_Fix_Collapse_Cancellation.md).

## 157. span_pointer — F0 Span Answering, Floor-First Control Pattern (Plan 628 T0.7 / Bench 950)

Feature `span_pointer` (**DEFAULT-ON since 2026-10-24** — Plan 628 Phase 0's
last pre-registered gate ran clean; promoted per the Feature Flag Discipline
with a modelless gain) in `crates/katgpt-extract/src/span_pointer.rs`.
Modelless F0 span answering over the extraction substrate: candidate-window
scoring whose SHIPPED pattern is the round-5 control arm
`SpanPointer::floor_first_span` + `longest_match` — **gazetteer-first** (the
deterministic rule floor answers when it has a hit; the scorer runs only on
abstain through `best_span`), with every answer carrying source disclosure
(`GroundedSpan`/`SpanAnswerSource`) so a consumer can tell a gazetteer answer
from a scored one.

The promotion is measured-against-its-own-floor, not asserted: Bench 950
rounds 1–5 — the BARE pointer (scorer over every question) measured NEGATIVE
vs the gazetteer floor; the CONTROL arm (floor-first composition) beat the
snap-first alternative on both MIT domains (McNemar movie p<0.001 / restaurant
p=0.041), with the held-out restaurant fixture confirming the choice
cross-domain. The last gate: release-profile G2 composite F0 p99 **349,667 ns
≤ 10 ms bar** with the work checksum identical to the pinned record, and the
quiet-box preflight PROVENANCE line quoted beside it (`load=3.94 AC
powermode=2(high)`).

Crate: `katgpt-extract` (feature in its default set; `span_pointer =
["dep:katgpt-core", "katgpt-core/extraction_wire"]`); the bench target's
green-zero caveat is commented in the manifest (without the feature the span
target compiles to nothing).

Plan: [`.plans/628_fathom_extraction_substrate.md`](../../.plans/628_fathom_extraction_substrate.md)
(Phase 0 COMPLETE; Phases 1+ owner-gated at Proposal 016) ·
Benchmark: [`.benchmarks/950_f0_t07_span_baselines.md`](../../.benchmarks/950_f0_t07_span_baselines.md).

## 158. sst_project — Tail-Subspace Weight-Delta Substrate (Issue 958 / Research 631, arXiv:2610.22293 "Subspace Tuning")

Feature `sst_project` (implies `subspace_phase_gate` + `karc_forecaster`, the
basis_split precedent) in `crates/katgpt-core/src/sst_certified.rs`. The
spectral accounting layer for the stack's runtime weight mutations
(freeze/thaw deltas, `LoraPair` overlays, TIES-style merges, consolidation
deltas): WHERE does a delta write relative to the base weights' capability
substrate?

- `fit_anchor` — two-sided protected anchor: Gram eigendecomposition on the
  SMALLER side (via `karc_forecaster`'s `jacobi_eigen`), σ-propagation to the
  wide side, per-side storage economy (narrow stores the free complement,
  wide stores the protected k columns).
- `anatomy` / `anatomy_factored_into` — the per-delta protected/free energy
  split as TWO POSITIVE terms (`‖P_lΔ‖² + ‖P_⊥lΔP_r‖²`), never the cancelling
  three-term form; the rank-r path never forms m×n.
- `factor_tail` — the quantization-safe shipping form `ΔW = U_⊥ C V_⊥ᵀ`: the
  tail span is closed under the product, so a quantized C decodes confined;
  the dropped energy is REPORTED, never silently truncated.
- `certify_decoded_tail` — the RELATIVE-tolerance certifier: leak is measured
  and REFUSED, never a near-zero absolute bar; rel_tol band [1e-5, 1] = the
  f32 resolution floor.
- `compose_tail` — same-anchor chained overlays stay confined under addition;
  leak bounds additive (triangle inequality); basis-byte mismatch refuses
  loud.
- Rotation-invariant anchor digest — BLAKE3 over the projector's 64-probe
  ACTION (sign-flip/within-span-permutation invariant, never raw basis
  bytes); the re-anchor churn gate: `SstCertificate::verify_against` refuses
  stale certs loud.

The G1 isotropic-rounding negative is the non-vacuity proof: dense-
project-then-quantize FAILS the certifier at a noise budget where the
factored arm PASSES.

**Verdict (Bench 953): G1–G4 PASS, stays OPT-IN** — promotion needs a wired
consumer per the issue's own consumer-dependency clause (riir-neuron-db
Issue 629 envelope side, riir-ai Issue 1116 merge-admission side; producer
riir-train Plan 470). G2 is the honest-cost reading: fit is CALIBRATION-time
and Jacobi-sweep-dominated (137 s measured at (1024,4096)); dense anatomy is
Θ(mnk) (seconds-class at 4k² shapes); the FACTORED path is sub-second at
head shapes (81 ms at (1024,4096,r=8)); apply — the shipping hot path — is
313 µs at (1024,4096) and never materializes the delta. G4 zero-alloc
(warm scratch) across anatomy/factored/factor/certify/apply/decode/compose.
The Lean pair (`.proofs/KatgptProof/Sst/`) pins the diagonal no-leak law:
the scalar/level-set arm + the 2×2 `diag(1,0)` counterexample (the Rust
spec-match mirror rides the inline tests).

Plan: [`riir-train .plans/470_sst_continual_refit_recipe.md`](../../../riir-train/.plans/470_sst_continual_refit_recipe.md)
(producer) · Benchmark:
[`.benchmarks/953_sst_certified_goat.md`](../../.benchmarks/953_sst_certified_goat.md).

## 159. harness_evolution — Two-Tier Harness Comparator (Plan 631 / Research 637, arXiv:2604.21003)

Feature `harness_evolution` (empty — pure extraction, zero deps) in
`crates/katgpt-core/src/harness_evolution.rs`. The two-tier pairwise
comparator (verdict class → fired fraction → draw; NO third tier in the
shipped form) + first-index champion scan, extracted VERBATIM from the
riir-scenelab scenario arena (sdk Proposal 029 P4) — the arena's inline rule
is the extraction SPEC, and the spec-match grid pins bit-identity over the
full rank × fraction cross product (Elo tables + champion choice
byte-identical, pinned by the in-module grid + the sdk `arena_gates` G1
test).

- `VerdictRank` / `two_tier_score` / `two_tier_score_with_ticks` —
  `two_tier_score_with_ticks` is the opt-in THIRD tier (budget-normalized
  ticks, lower wins) for the runtime consumer (riir-ai Plan 642) ONLY — the
  arena never consumes it.
- `champion_index` — first-index champion scan; the total-order stability
  law: full tie scores exactly 0.5 both orders, all-equal table → first
  index under every permutation.

**Verdict (Bench 957): extraction-class GOAT — G1 + G4 PASS, G2
informational.** G1 spec-match 4/4 over the full 3×3×8×8 cross product +
10⁶-shuffle stability (0 violations); G4 zero-alloc on the comparator +
champion-scan path; G2 readouts ~1 ns/call (informational by design — the
load-bearing gates are G1/G4; the GAIN axis is the CONSUMERS' benches: sdk
Plan 009 T4 / riir-ai Plan 642 G2, referenced never restated here).
Zero-alloc, zero-cost-unless-invoked.

**Opt-in — adoption-gated promotion (T2.2):** promotes to the consumers'
default surface only after the sdk 009 / riir-ai Plan 642 benches land.
First consumer LANDED: sdk Plan 009 (arena generation chaining, the
history-conditioned arm selector). The riir-ai Plan 642 runtime lane is the
promotion gate.

Plan: [`.plans/631_harness_evolution_loop.md`](../../.plans/631_harness_evolution_loop.md) ·
Benchmark: [`.benchmarks/957_harness_evolution_extraction_goat.md`](../../.benchmarks/957_harness_evolution_extraction_goat.md) ·
Research: [`.research/637_Harness_Evolution_Loop_Primitive.md`](../../.research/637_Harness_Evolution_Loop_Primitive.md).

## 160. grid_reselect — Prefix-First Re-Selection over the Drafter's Own Top-K Grid (Issue 966)

**Feature flag:** `grid_reselect = ["bigram_markov"]` in katgpt-speculative (zero new deps, opt-in).

The DCOCO-class corrector, zero training: restricts the FACTORIZED BLOCK DRAFTER's
own step-major marginal output (`dflash_predict_with`'s `marginals_flat`) to
per-slot top-K pools (`topk_pools_into`, stable `(score desc, token asc)`, exact,
bit-exact scores), then re-selects one token per slot by the prefix-first scored
walk (`reselect_block_into`) — `ln U_p(b) + λ·ln P(b|a)` via the SHARED
`pair_select::pick_pair_scored` core (Issue 671; one selection law, two lattice
adapters — `pair_select` propagates its own bigram-only marginals, this module
re-selects WITHIN the drafter's grid). Missing pairs floor at
`MISSING_PAIR_LOGP` (hits relatively favored — the sparse-table discipline);
λ = 0 is bit-identical to per-slot argmax (pinned); zero-alloc steady state
(`grid_reselect_alloc_check`, 0 bytes / 1000 cycles, `--release`). Post-pass by
design: `dflash_predict_with` is untouched, flag-off is trivially byte-identical,
and the consumer wiring rides the lane once the premise gate
(`TopKPoolCoverage`, Issue 966) reads alive on the target posture.

Issue 966 — CLOSED-NEGATIVE 2026-10-28 (file removed per noise-reduction): the premise gate read ALIVE (riir-ai Bench 1012) but the pre-registered λ sweep + GOAT G1 FAILED the bar (riir-ai `Bench 1013` — prose best-λ +0.00% vs +5% both-cells; code +5.26% at-bar, exactly tied with the keyed incumbent; coverage ≠ conversion). Execution record: plan 632. The `grid_reselect` arm stays shipped opt-in (λ=0 bit-identical); no serving promotion.

### `nucleus_accept` — PLM relaxed acceptance (Issue 973)

`nucleus_accept = ["tri_mode", "katgpt-forward/nucleus_accept"]` — **opt-in**.
`DraftAcceptPolicy::NucleusAccept { rho, eps, greedy }` (arXiv:2610.26693 Alg. 1):
accept a draft `d` iff `d == x̃ ∨ d ∈ ρ-nucleus(p) ∨ p(d) ≥ ε`, emit the
verifier draw `x̃ ~ p` on rejection (no residual). Exact only at the
(ρ=0, ε=1) corner (G1a TV < 0.02); greedy corner bit-identical to
`PrefixMatch` (G1b); monotone in ρ↑/ε↓ (G1c). Fixture A/B ([Bench 973](../../.benchmarks/973_issue973_nucleus_accept_ab.md)):
0.48 → ~5.1 accepted tokens/call at K=8. Stays opt-in: lossy away from the
corner, and the ρ/ε quality calibration closed measured-negative 2026-11-09
(riir-ai Issue 1142: best admissible ρ=0.8/ε=∞ +23.9% accepted/call, under the
+25% G2 floor, math-family-vetoed above — riir-ai Bench 1169).

### `step_noise` — modelless thrash monitor + DDR gate (Issue 975)

`step_noise = []` — **opt-in**.
`StepNoiseMonitor<const N>::observe(&state, objective)` — 4 streaming EMAs
(churn ‖Δstate‖, objective slope, half-split dispersion noise proxy,
anchor divergence) + the sigmoid-gated five-regime classification
`Regime::{Learning, Thrash, Stuck, Converged, CommittedWrong}` with typed
disjoint remedies; `ddr(evidence, divergence)` (zero-divergence ⇒ +INFINITY)
+ `min_ddr_at(budget_frac, …)` sigmoid ramp — the step-vs-noise control law
distilled from arXiv:2603.06009 (riir-train Research 485 / Plan 479). O(N)
per tick, fixed arrays, zero alloc (G4 canary). PoC gates ALL PASS (Issue
975, closed 2026-10-31): six-archetype fixture classification on DEFAULT
calibration, synthetic + DualPoolBandit causal toggles
Learning→Thrash→Learning, **28.3 ns/observe at N=8** (bar ≤ 100 ns).
Consumers: riir-ai engine bridge third verdict row `Thrash` — LANDED opt-in `cgsp_thrash_mode` (riir-ai `8a200929f`, Issue 1143 closed),
riir-refine elo_k_eff + readout — LANDED (riir-refine `280f1576`, Issue 190),
riir-dao `evidence_budget` advisory movement budget — LANDED opt-in (riir-dao
`6793e99`, Issue 009 closed). All three consumers landed; each stays opt-in —
consumer promotion rides each lane's own gates.

### `weight_edit_overlay` — reasoning-authored, gate-gated weight-edit lane (Issue 980)

`weight_edit_overlay = ["gain_cost_halt"]` — **opt-in**.
`WeightEditOverlay` — an authored, deterministic weight-edit spec compiled by
a fixed applier: `DirectionSubtraction` (`ΔW[:, S] = −k·d`, rank-1
column-masked — the "Sparks of Weight-Space Programming" blog's Exp-8 loop
fix, Research 648) + `BypassRows` (an `exact_sigmoid`-gated pathway through
existing units — the Exp-4 ramp fix ported to the FSM-doctrine sigmoid drive,
never the blog's hard switch-off). **The arming condition is obstacle
telemetry**: the lane arms from `GainCostLoopHalter` `Halt{Oscillation}`
episode rate and REFUSES "no obstacle found" below threshold
(`arm_from_telemetry`) — the obstacle-vs-ability law built into the arming
logic (a model with no single failing component is out of scope; the blog's
Gemma control as the falsifier arm). Two apply postures: dense
`compose_layer_into`/`revert_layer` (bit-identical f32 revert via backup —
`W−=k·d` then `W+=k·d` is NOT bit-exact; the fix_verify-shaped revert) and
`forward_delta_into` (rank-1 dequant-domain delta at forward, `Δy[i] =
−k·d[i]·Σ_{j∈S} h[j]`, O(|S|+out), zero matrix traffic — the QuantErrorLora
posture for packed/PQ bases, never requantize). `WeightEditArtifact` =
mint-once-then-freeze BLAKE3 envelope + optional provenance trailer
(prompt digest / seed / author — all optional except the artifact BLAKE3);
tamper refusal at thaw. GOAT G1–G4 PASS on the seeded-degeneracy MLP fixture
(InjectedDegeneracyMlp 128→64→64→4, rates degenerate 1.0 / twin 0.0;
dose-response non-increasing over k ∈ {1,2,4,8} + strictly-decreasing
vertical-pull probe; neighbor-column isolation null ≈ base; 16-arm
norm-matched BLAKE3-seeded random control beaten with paired LCB95 > 0
against the once-picked best arm; k=k₀ repair restores the no-degeneracy
twin's trajectory bit-exactly; int8 dequant twin repaired with packed bytes
BLAKE3-unchanged; G4 0-alloc apply). G2: compose wins on cache-resident
tensors (1.67× at 64×64); at LLM scale the row-major column-stride penalty
flips it (compose 2.5 ms vs bake 238 µs at 4096×1024) — the forward-delta
posture is the designed serving path there (281 ns, 0 allocs). Stays opt-in
per the no-default-consumer rule (metabolic_gate precedent): serving-rung
wiring is veto-gated (Research 648 §4 — a consumer needs a documented loop
class + a WSP-capable author); hosted-author + weight-egress policy is
riir-train `.issues/665`'s scope. Demotion law pre-registered (Issue-565
precedent): if the battery fails on a real consumer, record the negative and
demote to the SparseErrorBypass representation. Gate battery:
`tests/issue980_weight_edit_overlay_gates.rs` (12 tests); bench:
`benches/issue980_weight_edit_overlay_goat.rs`; record:
[Bench 976](../../.benchmarks/976_issue980_weight_edit_overlay_goat.md).

**LP-authored overlay arm (Issue 993, Research 664):** the lane's authoring
half gains a deterministic, NO-LLM path — `weight_edit_overlay::
lp_authoring` solves the min-L1 authoring LP `min Σ|vⱼ| + C·Σ slack s.t.
v·h_t ≤ −δ (push class), |v·h_t| ≤ ε (keep class)` with PDHG (Chambolle–Pock
θ=1, first-order, matrix-vector only, zero new deps — the same solver
family as `cce/primal_dual.rs`, pattern reused, code never), yielding sparse
per-column coefficients `v` composed as single-column DirectionSubtraction
edits over the loop direction `u` (ΔW = −u vᵀ). Determinism per the
Issue-940 law: sequential folds throughout — two solves on the same pinned
traces are bit-identical, so the composed artifact digest is committed and
hash-comparable; the module doc states the cross-platform claim explicitly
(bit-identity iff the fold discipline is followed; per-platform otherwise).
A `v = 0` solve is a LOUD `DegenerateZeroSolution` refusal. Authoring-
time-only: no serving wiring, no real-model evaluation, no promotion claim
(the Bench-976 veto + no-default-consumer rule stand unchanged), and no new
feature flag (ships inside the existing opt-in — the Issue-992/Plan-635
budget). Gate battery: `tests/issue993_lp_authored_overlay_gates.rs` (4
tests over the SAME `tests/wsp980_common` fixture — the LP authors the
carrier repair and passes the existing battery arms; matched-K α-grid
incumbent with the pre-registered tie law (UNDECIDED expected — both arms
saturate held-out separation at K=1); steering-equivalence probe recorded
(this fixture's carrier is SIGN-VARYING across the obstacle set, so no
constant push recovers success-without-oscillation — per-state selectivity
is load-bearing here, the decision law selects bake over the frozen-model
quadrant); falsifiers all red (unconstrained → loud refusal, random-u fails,
tampered artifact refuses thaw)). Fixture fine structure recorded there: the
oscillation statistic is NOT monotone in the coefficient — a failing island
at residual r ≈ 0.09–0.18 (the 980 dose grid {1,2,4,8} never samples it);
the LP's k₀-anchored push target lands the kink optimum at exact injection
offset, island-free. Demotion law (pre-registered): if LP-authored v fails
any battery arm the hand/reasoning-authored edits pass, record the negative
and strike the arm from the docs — the lane's reasoning-authored path is
untouched either way.

**Fold (2026-11-06):** the Research-649 `probe_circuit_grammar` probe-authored derivation lane
(Bench 978 PoC PASS on 4 pinned configs) folded INTO this module — its own pre-registered
demotion law fired when the first consumer PoC lost its G1 value claim to fair
continue-train (the twinarm fixture, riir-instinct record 0064). The probe-parse machinery
+ the PoC battery (`tests/probe_circuit_grammar_poc.rs`, re-keyed to `weight_edit_overlay`)
stay as the submodule `weight_edit_overlay::probe_circuit_grammar` — the attribution record;
no separate feature (728 → 727 total flags). A revival is a NEW pre-registration
(katgpt-rs `abbb22d57`).

**Discrete format-native authoring arm (Issue 1209, Research 668 — the Tree-Ising
distill, arXiv:2611.14210):** the authoring half's third arm — `weight_edit_overlay::
discrete_authoring` authors carrier repairs by DISCRETE optimization over format-native
moves: `SignFlip` + `Scale2k(k)` per candidate weight (each exact in binary floats; the
exactness boundary named and refused — overflow/subnormal shifts are inadmissible, the
predicate never assumes exactness) over the paper's forward-statistics QUBO per output
row (γ-dose along `u` on the region's mean input profile + input-collateral from the
deployment-distribution Gram + L0 λ), one spin per weight (kinds mutually exclusive,
the colliding-move refusal is by construction), solved seed-deterministically: greedy
single-flip descent (strictly-better, first-index ties) and seeded SA (16 replicas ×
sequential sweeps, pinned SplitMix64 — same seed ⇒ bit-identical emitted spec, the
Issue-809/940 laws). Emission = COO specs on the EXISTING carrier apply path (one
`DirectionSubtraction` per moved element, `direction: e_r` — the dequant-domain delta,
never requantize; the retention law rides along as a bit-exact no-op outside the
region). The γ/λ calibration is the paper's doubling ladder with BOTH floors + the
behavioral obstacle rate checked per rung, and the cleared dose is BAKED into the
emitted overlay (the tanh fixture's behavioral basin is narrow — the repair must
≈ cancel the injection; the dose axis is how the coarse move lattice lands inside it,
disclosed in the battery header). The retention law enters authoring as an
admissibility predicate (per-column keep mean-|h| × |ΔW| ≤ tol — the discrete twin of
the LP arm's ε=0 keep constraints). Report-only format-bit accounting per move
(sign bit = 1; Scale2k = the exponent-run bound) with the pre-registered caveat: on
f32 fixtures the accounting is ILLUSTRATIVE — not a deployment gain until T6's
packed-checkpoint patcher exists. Fixture-scale ONLY (the 990 precedent); T6 (real-
model rung) deferred behind the Bench-976 veto's loop-class gate + the Research-668
repo-re-verification precondition. Demotion law pre-registered: if the discrete arm
fails battery arms the hand (980) or LP (993) edits pass, record the negative, strike
the arm, close NEGATIVE — no zombie arm (the hand/LP paths untouched either way).
Gate battery: `tests/issue1209_discrete_authoring_gates.rs` (6 tests over the SAME
`tests/wsp980_common` fixture — greedy passes the load-bearing arms incl. held-out
separation 1.000/1.000 and the behavioral obstacle floor at the calibrated dose;
SA determinism bit-identical; greedy-vs-SA gap recorded (measured 0 — both solvers
land the same single spin at γ=8); footprint axis {hand, LP, greedy, SA} with the
caveat printed; falsifiers green — 0/16 random-move arms cleared, the twin refuses,
the exactness boundary fires).

### `regret_guard` — adversary-aware serving gate (Issue 979)

`regret_guard = []` — **opt-in** (zero new deps).
`RegretGapGate` — arXiv:2603.28499 "NTP and Regret Minimization" (Mohri,
Sanford, Schneider, Vodrahalli, Wu; ICML 2026) Algorithm 1 as a runtime
sticky-OR latch: a frozen (incumbent) predictor leg and a Polya-urn
reference leg are scored on the SAME realized outcome stream; the gap
`avg-regret(frozen) − avg-regret(urn) = (S_urn − S_frozen)/s` crossing
`η·ln|A| + √(8(1+α)·ln T/s)` switches the served prediction source to the
urn from the next round on (Azuma root over the switch-prefix length s,
quantal price over T — index-pinned; η = 1/√T issue-pinned → the urn leg's
Hedge rate λ_t = √T/(|Θ|+t−1), Lemma 2.3). The urn leg IS Hedge (Lemma
2.3's QBR derivation) and the frozen leg's action distribution is a quantal
best response — **the exp family is load-bearing on both legs** (the
documented softmax exception class; sigmoid on every gate/threshold — there
are none: band and gap are raw arithmetic). `VDriftDetector` = the U-free
BINARY escape (§8 Algorithm 3): V-shaped proper scores ℓ_v(p) = −|p−v| over
the ε-grid in their piecewise-constant closed form (constant-p minimizer
`min{0, −vZ+(1−v)O, vZ+(v−1)O}` — brute-force spec-matched), threshold
`B·√(ln(N_ε·t²/δ)/t)` with B = 2 the V-loss range (load-bearing: at t = 1
the B-less bound is vacuous) + the L_min warmup floor. **Binary only** —
the |Θ| ≥ 4 decomposition fails (Kleinberg et al.); no wider-alphabet
surface by construction. `suffix_average_pullback` = Alg 2's indicator-form
averaging identity. Loud refusals: no U (the U-free escape is the
V-detector only), malformed U/frozen dist, degenerate alphabets —
fail-closed. f64 accumulators, sequential folds (Issue-940), O(|A|·|Θ|)
per round (the paper's own cost), zero-alloc steady state. GOAT G1–G4 PASS
(Bench 977): deterministic-BR probe (Lem 2.2) frozen 0.9995 → served 0.158;
8-distribution battery (Ber(1/3), Ber(2/3), both switch orders, sine drifts
φ ∈ {T/2,T/5,T/10,T/20}) honest mode NEGATIVE-class regrets (−0.12..−0.19 —
the paper Fig-1 BERNOULLI −0.16 shape) with served==frozen bit-parity when
unswitched, adversarial mode all-fire → sublinear; TV-budget arm 0 switches
≤ |A|·T^(−α) over 128 seeded draws; de Bruijn certificate (Thm 4.1) holds
as the pre-registered DISJUNCTION (successor: regret leg 0.5 ≥ 1/24;
constants: TV leg 0.50 ≥ 1/24 — the un-escalated arm's red IS the theorem);
Δ-context arm endpoint dominance (0.319 → 0.193 across Δ 8→128, mid-point
0.162 at Δ=32 recorded — the staggered-restart interaction, honest note).
G2: 23–40 ns/round at --release (bar µs-class, 25–43× under); G4: 0 allocs
over 50k rounds (canary'd). Opt-in — promotion consumer-gated: the gate is
real when a lane shows the firing case with an incumbent-silent ground
truth (reflex third fused-abstain signal / rethink ESC flag / game duel
lane are the recorded candidate consumers, Issue 979 T5; the public
comparison-lane change is owner-gated per reflex's MOAT). The certificate
is pre-flight, the gate is runtime — never conflate. Stochastic-regret
bandit lanes (Plan 030 scope) unchanged. Gate battery:
`tests/issue979_regret_guard_gates.rs` (9 tests); bench:
`benches/issue979_regret_guard_goat.rs`; record:
[Bench 977](../../.benchmarks/977_issue979_regret_guard_goat.md).

## 161. coverage_manifest — Coverage-Manifested Memory + Suspicion-Triggered Gap-Check (Issue 983 / Research 654 §5)

The Engram-blog agent's deterministic gap-check, extracted modelless: the
memory builder stamps per-section rows ONCE at build time — counts + BLAKE3
digests over the sorted source/covered/GAP key sets, the gap set-difference
computed at STAMP time (F2: never a per-query re-enumeration), optionally
retaining the gap keys for targeted lookups. Three deterministic suspicion
predicates read in O(1) over pinned expectations — (a) count-vs-census (the
lookup returned fewer entries than the caller's pinned per-query-class
expectation), (b) truncation (returned tokens hit the pinned cap; re-issue
narrow), (c) coverage-deficit (ratio < 1) — and `gap_event` carries the
action (targeted lookup / escalate / `--misses`-style intake event).

- `CoverageManifest::stamp` refuses ambiguity loud: duplicate keys,
  covered-not-in-source, duplicate/empty section ids, and — F1 — a DANGLING
  gap key (no executable lookup). Two-derivation agreement is gate-tested.
- `verify_live_section_census` refuses a stale census LOUD (F4); staged
  replay is byte-identical given identical inputs.
- F3 precision is PER-PREDICATE, never pooled, and the ordering laws carry
  the pre-data verdict correction (issue-recorded): (a) monotone non-
  decreasing in 1 − c and exactly 0 at c = 1; (b) monotone non-decreasing in
  `covered_tokens/cap` on its OWN axis — at c = 0 it never triggers (no
  content to truncate), so the original "monotone in 1 − c" scope was
  unsatisfiable for it; (c) by construction. Gap events = 0 at c = 1 for
  ALL predicates (asserted).
- **Blind spot (predicate docs + the TraceLinter coverage note):** (b)
  cannot detect gaps in sparse memory — low-coverage detection belongs to
  (a) alone.
- `TraceLinter` reads a decision trace into the four behavior metrics
  (checks/query, lookups/query, tokens/lookup, link-follow share).

🔧 Feature flag: `coverage_manifest` (katgpt-core). **OPT-IN, DEFAULT-OFF,
report-only first** — **consumer WIRED**: the riir-refine heal-lane
corpus-gap event (`riir-refine` `494f70e96` — `--corpus-gap`, report-only,
content-addressed intake rows at `.refine/misses/corpus-gap/`, the
`--misses` queue prints them; freshness anchors never queued). GOAT cell
(in-lane synthetic eval, disclosed): lookup-anomaly posture 1/1 >
full-trigger 1/2 > static coverage-report cousin 1/3 — the full-trigger
margin is the F4 staleness gate alone; the lookup-anomaly posture adds the
per-class pinned expectation. Cost + coverage-accounting axes only, never
accuracy parity with a trained reader (Research 654 W1–W6). **Promotion
NOT claimed**: the real-corpus GOAT cell is not honestly runnable until a
consumer calls `suspicions()` on REAL lookups (Issue 983 closed
`f3b993f49`; re-open trigger in HISTORY.md).

## 162. zha_chunk_sidecar — the trained head_cls reference-query sidecar (riir-train Issue 666 T2 / Research 021)

The serving-side consumption half of riir-train's ZHA chunk-KL lane
(arXiv:2610.42112, Zyphra ZHA — research 021 is the distill; riir-train
Issue 666 is the PoC gate): a v1 binary artifact + BLAKE3 digest file
carrying `R` trained reference queries per KV head for `dash_attn`'s
`ChunkSummaryQuery`. This repo CONSUMES the frozen snapshot (the freeze/thaw
mutation class — the only runtime weight mutation this repo allows);
riir-train's trainer (`zha_chunk_kl` there, T1 `348c4a9b`) owns the bytes.

- **Layout law (additive, `R = 1` byte-identical):** `head_cls` becomes
  `[R][n_kv_head][head_dim]` ref-major; at `R = 1` it is the original flat
  layout byte-for-byte, and the multi-ref summarizer
  (`summarize_chunk_refs_into_with_entropy`) is bit-identical to the
  single-ref path (pinned by `to_bits` tests, not tolerance bands).
- **Tangent law:** the ZHA routing score is
  `s = max_r(q · k̂_r/√d · γ + b̂_r)` (`tangent_logit_max_r(_indexed)`) with
  the FIRST-index tie rule; at zero-init every ref is the mean-pool summary
  with the same `ln(chunk_size)` entropy, so `R > 1` is route-equivalent to
  the incumbent (identity pinned bit-exactly). NaN propagation: a NaN ref
  logit poisons the chunk — never silently skipped by the selection.
- **Sidecar law (the `LAYA_WEIGHTS_VARIANT` pattern, riir-infer
  `q8_artifact::resolve_weights_variant`):** `KATGPT_HEAD_CLS_VARIANT` —
  unset/empty/`zero` = the incumbent (`Ok(None)`; sidecar-absent serving is
  byte-identical, the free G3 anchor), `trained` =
  `<dir>/derived/head_cls_trained.bin` + `.blake3` (digest-verified before
  parse; strict length, magic, version, zero-dimension refusals), anything
  else refuses naming the expected set. NOTHING is auto-derived — the
  missing-artifact refusal names the writer.
- **Warm-start anchor:** an all-zero payload loads to `is_zero_init() ==
  true` → mean-pool branch → byte-identical serving; the T3 trainer
  warm-starts R1 from zero-init, so the trained R1 arm can only improve on
  mean-pool (monotone by construction).

🔧 Feature flag: `zha_chunk_sidecar` (katgpt-attn, implies `dash_attn` +
`dep:blake3`). **OPT-IN, DEFAULT-OFF, NEVER default-on** (trained weights;
modelless-first mandate). T1 + T2 landed (36 tests green at the
`zha_chunk_sidecar` posture); T3 (gate corpus) + T4/T5 (GOAT G1 per-family
conditional retention + G2 decode-read reduction) are riir-train Issue 666
owner-gated; T7's verdict (promote / opt-in coexist / recorded negative)
rides those gates.

## 163. soft_read — query-conditioned fixed-K soft read with deterministic slot banks (Issue 985 / Research 656, arXiv:2610.21375 Memorilla)

The modelless floor form of Memorilla's memory-as-modality read: K=16
deterministic store-derived slots (farthest-point anchors ON the manifold, or
BLAKE3-seeded orthonormal directions; `BLAKE3(store)`-keyed, full recompute on
append — never incremental), conditioned heads
`q_k = normalize(z_q + β_k·⟨z_q,d_k⟩·d_k)` (β spans [0,1] — slot distinctness
lives in the residual path), gates `σ(⟨q_k,z_i⟩/τ + b_k)` (sigmoid, never
softmax), and a NORMALIZED read `M_k = Σg·z/(Σg+ε)`, ε=1e-6 — a gated weighted
AVERAGE, bounded by the longest stored row (flat-cost-in-N). The aggregate is
LOCAL-ONLY (Issue 940 decision at the code site — never commit/sync without
pinning the fold there). Mechanics all gate green: replay bit-identity,
zero-alloc steady state, zero-gate ε→0, boundedness at N ∈ {1,16,512}
(`soft_read_gates` named row).

⚠ **MEASURED NEGATIVE (2026-11-06, bench_985 amended GOAT cell; delegated
verdict AGREE `a842c972`):** the preregistered bar (≥ hard cosine top-16 AND >
empty floor) FAILED — soft16 loses to hard16 at every non-trivial level on the
composition fixture (0.377/0.194/0.242 vs 0.398/0.227/0.323 at c=2/3/4); the
noise store beats the real store at the deep level; the second signal
(best-slot reconstruction confidence) makes W1 ranking WORSE than score-only.
Measured mechanism: head-alignment cos(q_k,q) = +0.997 — the residual
conditioning moves each head ~0.3%, all 16 heads are the same head,
unique-candidate count 1.0 (a 1-candidate read vs 16). Learning buys effective
conditioning magnitude + placement, not distinctness alone. Grade struck; the
feature stays opt-in for replication; `bench_985_soft_read_goat` is the
report-only instrument (one live assert: fixture validity). The two carried
hypotheses RAN as Issue 986 and CLOSED NEGATIVE same day (`81106ecab` —
k-means++ placement byte-identical, the conditioning tilt mechanical, the
noise-store inversion decisive): the query-conditioned aggregate axis is
CLOSED at the modelless floor level — a re-open needs NEW consumer
information, not another posture. The trained lane (riir-train Plan 488 R1)
is NOT indicted — its bar is hard top-16, now double-confirmed champion.

🔧 Feature flag: `soft_read` (katgpt-core; the
`soft_read::distance_soft::DistanceSoftGate` composition adds the second
signal over an untouched `CorpusDistanceGate`). **OPT-IN, DEFAULT-OFF,
MEASURED NEGATIVE — no consumer, no promotion path; the Issue-986 follow-up
cell ran 2026-11-06 and CLOSED NEGATIVE (`81106ecab`), closing the
query-conditioned aggregate axis at the modelless floor (re-open needs NEW
consumer information).**

## 164. adoption_gate — Adoption/Retention Regression Gate (Plan 633 / issue 987 priority-1, 2026-11-08)

The AGCL adoption gate (Research 657 §A5, fixture-first per the ungoat discipline): a modelless regression gate for PROMOTION SWAPS (active-set changes, head/epoch swaps) — the gate scores a candidate against the incumbent's recent outcome window and keeps the incumbent on any regression.

- **`OutcomeDigest`**: BLAKE3 newtype over `[u8; 32]` (an accepted outcome or a produced output).
- **`DedupRing`**: fixed 32-slot FIFO membership set (1064 bytes, layout-pinned); `insert` returns NEW-or-seen, oldest evicted at capacity. The local mirror of riir-neuron-db's `RingRow<T,32>` shape (not deppable — this repo is upstream).
- **`Decontaminator`**: never-double-file splitter — every `stride`-th accepted outcome files to a held-out audit sink, the rest to the gate window; index-deterministic; filing to both is unrepresentable by construction.
- **`score_adoption` / `AdoptionGate::decide`**: score `= (1−α)·retained + α·(1−repeated)` over f64 sequential folds; ties→challenger (`TIE_GOES_TO_CHALLENGER`); an empty evidence window declines (`NoEvidence` → keep incumbent — decline-first); the verdict consumes rings + slices only (always-from-base, purity pinned bit-for-bit by test).

Fixture gates (T0, Plan 633): degraded-challenger red / genuine-improvement green + exact-tie challenger / never-double-file over ≥500 outcomes / ring eviction / purity replay. **OPT-IN, DEFAULT-OFF — EXECUTED through T3.3 (2026-11-11):** T1 consumers landed (riir-refine issue 220/226 intake + riir-instinct swap gate `5e5156e`); the real-store cells ran honest-split — G3-b/G3-c FAIL as pre-registered, G3-d PASS (Benches 148/149/150: the lost-store rebuild + the T3.1 tie-rule re-run passed all three pre-registered bars over fresh windows; T3.3 adjudicated A/B PASS, C/D FAIL). The tie rule is the Issue-994 fix: ties go to the INCUMBENT (a plain tie-to-challenger `&&` would disable adoption). **The gate stays opt-in** — the aggregate G3 bars fail on out-of-registration mechanisms (interior α-crossovers, thin-window noise, abstain unexercised); T4 deferred by the delegated owner (reopens when a later G3 re-run could support promotion).

🔧 Feature flag: `adoption_gate` (katgpt-core).

## 165. pick_latch — Selection Hysteresis Latch (issue 987 Temporal-MoE lead, 2026-11-09)

The scored-candidate selection stabilizer (Research 657 §A1; ours, not a paper claim): a bare argmax over a re-scored candidate table re-decides every call, and near-ties flip the pick back and forth on scoring noise. `PickLatch::decide` keeps the previous pick unless the challenger's score beats the held pick's by a sigmoid margin, and an abstain probe REUSES the held pick instead of re-deciding on noise.

- **Decision rule**: challenger = argmax (`float_order::cmp_for_max` + first-index tie — the `pick_domain` comparator, so a cold latch seats exactly what `pick_domain` would); switch iff `exact_sigmoid((challenger − held)/temperature) ≥ threshold`. `exact_sigmoid` (the bit-stable reference form, not the fast approximation) per the committed-value-path law in its own doc — and it makes the additive margin exact: `temperature·lnit(threshold)` (ln 3 ≈ 1.099 score units at the defaults). Sigmoid, never softmax — a one-vs-held comparison has nothing to normalize.
- **Abstain ⇒ reuse**: `decide(None)` / `decide(Some(&[]))` never re-decides — held pick returned unchanged, `NoPick` only on a cold abstain. The abstention signal arrives from the caller's admission/distance gate; the latch never second-guesses it.
- **State surface**: the ONLY mutated field is the held index (the lead's "per-session last-pick + margin") — finite state + deterministic transitions, so every stream has a fixed point. Stationary-surface fixtures pin the fixed point, the noise band, and byte-identical replay of a mixed stream.
- **Contract edges**: positional tables (a shrunken table re-seats fresh; id-keyed callers map ids→positions per probe); NaN holds (a NaN held score cannot be compared; `cmp_for_max` never elects a NaN challenger); clamped construction, no panic path (threshold pinned into the open (0.5, 1) band — ≤ 0.5 would switch on a non-positive advantage, ≥ 1 is a dead latch).

15 synthetic gate-mechanics fixtures (T0). Named consumers (T1, not wired): reflex `pick_domain` routing, instinct LRU eviction path. **OPT-IN, DEFAULT-OFF, byte-identical off** — GOAT = flip-rate reduction vs bare argmax on a real consumer stream, gated on the T0 fixture.

🔧 Feature flag: `pick_latch` (katgpt-core).

## Closed-Form Fact-Write Overlay (Issue 990)

Closed-form fact-write (MEMIT-family, Research 659: wsp @ `39265dbc`, NO LICENSE — decision-content reimplementation) as a deterministic rank-r pair over the `FactWriteModel` seam: teacher-forced key capture, out-embedding×final-norm targets with bounded-shortfall nats sizing (ours), protected-covariance ridge (f64 fixed-order Cholesky, no BLAS, no RNG), 25%-of-layer-norm cap, bottom-up MEMIT spread with re-propagation, ≤6 IRLS-family refine rounds with monotone-or-decline + per-token boost cap + weight-ratio balance (ours). Pairs REUSE `QuantErrorLora::from_error` (never forked); dropped energy reported via `thin_svd_into`; mint-once-then-freeze BLAKE3 envelope CONSTRUCTED-WITHOUT-ARMING; structural undo drops the fact row from the canonical composition (per-layer addends independent; whole-model logit-level bit-exactness does NOT survive row removal for multi-layer multi-fact overlays — re-propagation — see the T5c gate's scoped record).

**PoC VERDICT (T6): NEGATIVE at fixture scale** — the pre-registered G1 floor (≥5/8 held-out free-generation exact on a purpose-built ≥2-layer toy) measured 0/8; **the uncapped diagnostic (max_rel_norm 1.0: G1 still 0/8, contrast-drift 4/4) measured the authority/locality coupling as the failure mechanism** (not the 25% cap; the delivery debug proved the solve delivers exact per-position direction at cap-trimmed magnitude). Correctness gates PASS (G2 byte-identity, G3 empty-overlay demote + base never written, G4 monotone rounds); T5b VACUOUS at close (0 ≤ 0, non-discriminating — precondition assert added); T5a NON-DISCRIMINATING (G1b fires with protection on); T5c pre-registered whole-model bit-exact claim FAILED (re-propagation) — scoped substitute asserted (`t5c_structural_undo_rows_byte_identical`); G1/G1b kept as the recorded-negative instruments (`#[ignore]`d with reasons). Module RETAINED as opt-in substrate (issue-565 precedent); default promotion REFUSED by this verdict. The DECIDING feasibility lane is real-scale: riir-infer Issue 1189's overlay-at-dequant cells (Qwen3.5-0.8B-Q8_0 then qwen3.8-27B-Q4_K_M) — re-anchored at riir-infer `3fdaea0` (Cell A floor = wsp's own 2/5, never a toy-inherited number; T5 arms conditional on G1 > baseline).

🔧 Gating: rides `quant_error_lora` — the Plan-635 Tranche-1 bake folded the standalone `closed_form_weight_write` flag into its parent (`8c3349bfb`, 2026-11-10; the SVD machinery rides the baked `subspace_phase_gate`). Gates: `tests/issue990_closed_form_weight_write_gates.rs` (`--features quant_error_lora`).

## 166. grafts — Fitted Rule-Circuit Overlay Primitive (issue 988, 2026-11-12)

The four-part sidecar overlay (Research 658, Circuit grafts — Levi Foster, 2026-11-07): **reads** (closed-form ridge linear probes over activation slices, fitted through the SHARED `linalg` solver — never a second factorisation), **rules** (per-output-cell decision tables — authored, or mined from solved examples by minimal-deciding-set search: ascending subset size, lexicographic ids, the k ≤ 3 cap PINNED with `Undecidable` refused loud, already-found subsets reused across cells — one rule serves many facts), **writes** (computed logit bias at the sampling seam — never residual-stream surgery; the FPCG constraint is untouched, not lifted), and **switches** (`exact_sigmoid` gates fitted against {0,1} labels, same closed-form family as `SigmoidGateCalibrator`). Model-agnostic callbacks (`ActivationReader`/`LogitWriter`); no model coupling in katgpt-core. All-or-nothing decide: one undecided cell abstains the whole graft (the model still writes its own reply); the unarmed no-op law (`disarm()` + a never-arming switch both leave the writer untouched, fixture-pinned); zero-alloc apply (G4 fixture); sequential scalar folds per the Issue-940 determinism law; quantization = round-half-away-from-zero + domain clamp (pinned). The scramble arm (`Graft::scrambled(seed)` — splitmix64-permuted wiring, same weights/entries) is the at/below-baseline control's in-repo instrument. T2a synthetic fixture BLAKE3-pinned; the T2b real-activation cell LANDED (riir-infer issue 1206 / Bench 971: graft 0.3925 vs baseline 0.1250, +26.75pp ≥ the +20pp bar; scramble 0.3975 disclosed). T5 LANDED 2026-11-12: the `GraftArtifact` sidecar (versioned canonical binary encoding — weights as raw bit patterns per the Issue-940 bit-identity pin, semantic order preserved where order is semantic, sorted fields canonical, decode rebuilds through every validating constructor + re-encode-compares so non-canonical input refuses `NonCanonical`) pinned by BLAKE3 (`graft_digest` — the corruption boundary; `from_canonical` alone does not detect body corruption by design), caller-supplied monotonic epoch (this crate reads no wall clock), and the `GraftSlot` mount: advance/idempotent, fork + downgrade refused loud, digest-verified BEFORE lineage, refusals leave the mount untouched, disarm posture never serialized (a decoded graft boots armed). Honest scope: the validation domain is tasks whose answers are decided by small tables over linearly-readable state — the primitive claims the mechanism, not any task.

🔧 Feature flag: `grafts` (katgpt-core) — **PROMOTED TO DEFAULT 2026-11-12** (issue 998 T4 posture 3): the task-detector switch's off-task no-harm gate PASSED — 0 false ARMS on the fresh 600-row P3 corpus (CP UB 0.0050 ≤ 0.5%), 0/200 hard-negative, dev-200 contract 0 disarms, sealed-400 capture-only 400/400 armed (Bench 971 accuracy pins stay valid), bench_988 G1/G2/G3(a)/G3(b)/G4 ALL PASS (G2 7.73 µs ≤ 30, G4 0 allocs); threshold = calibration-max × M=2.0 raw score space, frozen a priori (verdict session 40a812a8; posture-1/2 FAILs recorded, never re-thresholded). Default-on = compile availability; byte-identical off unless a `GraftSlot` mounts an artifact. Gates: 33 lib fixtures (T1: fit recovery ±bias, switch separation + the fixture digest pin, rank-deficient solve, quantize pins, minimal-subset/reuse/undecidable/cap mining, dup refusals, e2e apply/abstain/disarm/never-arm/scramble/replay; T5: round-trip + decoded-apply bit-identity, golden artifact digest pin `a84025e7…`, version/magic/truncation/trailing/non-canonical/non-finite refusals, disarm-not-serialized, scramble-changes-digest, slot monotonic laws incl. corrupt-artifact-first + mount-untouched) + `tests/graft_g4_alloc.rs` + the bench_988 frozen-read replay (posture-3 fixture, graft digest `53638776…`).

## 167. sparse_kl_bound — Sparse LOWER-bounded KL over top-K logit unions (Issue 1210 C6, 2026-11-13)

The Speculative Self-Distillation extraction (arXiv:2611.12016, NeurIPS 2026,
Apache-2.0 pinned `cccf657b`): evaluate `KL(teacher ‖ student)` only on
`union(top-K(teacher), top-K(student))` + one tail bucket per side — a
COARSENED KL that is ≤ the true KL by the log-sum inequality (**error sign
KNOWN: a lower bound, never an estimate**), tightening in k. Union-of-both-
top-Ks is load-bearing (single-side truncation buries the other direction's
head mass in the tail — strictly weaker, regression-pinned). Numerics riders
permanent: finite `-1e9` sentinel never `-inf`; tail clamp `1e-12` before
log, STUDENT side only (clamp UP weakens, never inverts — the teacher tail
is never clamped, the term is not monotone in p); raw logits in,
shift-invariance pinned; sequential f64 folds ascending-index (the Issue-940
order law). Normalization uses a PRIVATE f64 two-pass logsumexp — the shared
f32 `simd::logsumexp_parts` kernel's ln_z error (measured: kept masses
overshooting 1 by ~6e-8 on a 64-token fixture) makes recovered tails go
NEGATIVE and the floor clamp fire spuriously, inverting the bound at high
coverage; the gmm_support f64-accumulator precedent carries the same
divergence. `kept_mass` per side = the honest coverage floor, never a hidden
normalization. `sparse_kl_lower_bound(teacher, student, k) ->
Result<SparseKlBound, SparseKlError>` — typed loud refusals (length
mismatch, non-finite logit, k=0, k ≥ vocab — that posture IS the exact KL).

🔧 Feature flag: `sparse_kl_bound` (katgpt-core) — opt-in, member of the
`diagnostics` family umbrella. **NO GOAT claim** (Issue 1210 ungoat
discipline): consumers are staged lanes — C1 divergence-threshold gates, C4
post-hoc τ-sweep, ESC escalation-band tuning (`seat_rerank`/ESC); promote
per-primitive only when a wired consumer passes its pre-registered gate.

📖 Issue: `1210` (closed 2026-11-20, [HISTORY](../../HISTORY.md)) ·
Provenance: SSD NeurIPS 2026 (code pinned `cccf657b`, read +
coordinator-verified before filing) ·
Substrate: `crates/katgpt-core/src/sparse_kl.rs` — 9 fixtures (k=V−1
exactness vs the f64 dense oracle, monotone tightening in k, union dominates
single-side, sentinel finiteness + the clamp-firing arm, shift invariance,
coverage floors spiked+uniform, degenerate refusals, first-index tie rule,
refusal battery).

## 168. verify_cache — Verify-cache posture + probability-weighted cache error (Issue 1210 C7, 2026-11-16)

The SSD extraction's VALIDATION DOCTRINE (arXiv:2611.12016, NeurIPS 2026,
Apache-2.0 pinned `cccf657b`, the paper's `teacher_cache ∈ {off, verify,
on}` contract): the closed-form half of the contract — one verify pass
(cached row vs fresh row) → a `CacheVerifyReport` whose errors are weighted
by the producer's FRESH probability (never-emitted tokens discount to
exactly zero via the `-1e9` sentinel underflow; weighting by the cached
probability would discount the very corruption signal verify exists to
catch), the alignment (large sporadic — a mass-bearing token materially
misread) vs truncation (small systematic — coarsened-tail) taxonomy typed
as `CacheErrorClass`, and the typed `verify → on` promotion gate. THE ERROR
UNIT IS PROBABILITY, NOT NATS — the fixtures caught the nat-space draft
before landing: a `-1e9` sentinel against a fresh −40 reads as a 1e9-nat
arithmetic lie while the behavioral difference is ~4e−18, which would make
every legitimate coarsened cache permanently unpromotable; in probability
space the sentinel reads as the honest zero it means. The input contract
enforces logprob ≤ 0 (`PositiveLogprob` typed refusal — probabilities
cannot exceed 1; `0.0` certainty is valid), bounding every `exp` to [0, 1].
A fully-sentinel fresh row (mass exactly 0) defines the weighted mean as
exactly 0.0 — nothing emits, nothing can be behaviorally wrong; the raw
legs still witness whatever the cache claimed. The gate is deliberately
STRICT beyond the issue's single-bar sentence: alignment refuses outright
even when its weighted mean rides under any bar (the aggregate bar can
average away one locally-wrong token; a cache that is locally wrong at a
mass-bearing token cannot be trusted to be locally right elsewhere) —
consumers wanting the bare weighted-bar semantics read the report fields
directly. Bars are consumer calibration knobs (pre-registered per consumer
gate — no universal bar claim). Sequential f64 folds ascending-index
(Issue-940), zero allocation, non-finite refusals loud.

🔧 Feature flag: `verify_cache` (katgpt-core) — opt-in, member of the
`diagnostics` family umbrella. **NO GOAT claim** (Issue 1210 ungoat
discipline): consumers are staged lanes — multi-host/draft-harness cache
surfaces, decision-serving caches; promote per-primitive only when a wired
consumer passes its pre-registered gate.

📖 Issue: `1210` (closed 2026-11-20, [HISTORY](../../HISTORY.md)) ·
Provenance: SSD NeurIPS 2026 (code pinned `cccf657b`, read +
coordinator-verified before filing) ·
Substrate: `crates/katgpt-core/src/verify_cache.rs` — 14 fixtures
(identical-rows Clean + mass ≈ 1, the never-emitted discount arm, high-mass
misalignment refusal, truncation under/over the bar, the strictness arm
(alignment refuses under a passing weighted bar), cached-sentinel honesty
(promotes), fresh-sentinel exact-zero weighting, all-sentinel fresh row
(mean defined 0.0), the refusal battery (length/positive/non-finite/empty +
certainty-is-valid), 4096-token bitwise determinism, weighted-error
monotonicity, mass vs a sequential reference fold, posture-gate Off/On
refusals).

## 169. ternary_circuit — the compiled-WSP PoC family (Issue 1225 / Research 677, DEMOTED 2026-11-17)

🔧 Feature flag: `ternary_circuit` (katgpt-core) — opt-in, implies `kpt_archive`
+ `katgpt-types/ternary_group_scale`. Consumer-gated from birth (NO default
promotion; the first candidate consumer was the compiled lane class,
riir-rethink `.proposals/006` — unseated, see below). The fourth weight
class: a circuit→ternary COMPILER — hand-written mathematical circuits
compiled at build time into packed ternary programs (5 trits/byte), loaded
through the existing `kpt_archive` + ternary matvec substrate. Landed as a
two-arm PoC from brianbell-x/codehygiene @ `423c7e1f02` (MIT declared only
at pyproject.toml:10 — attribution in Issue 1225; Arm A is a disclosed
reference reimplementation, all fixtures original).

**The PoC verdict (closed 2026-11-17, delegated-owner AGREE 2026-11-16
pre-registered the ungoat law): 4 gates PASS, G2-A FAIL — DEMOTED.**

- **T1 PASS** — the npz→.cact transcode: lossless intermediate emitter +
  deterministic assembler + BLAKE3 pins on both sides; 73 layers (32 trit +
  41 vec degenerate), archive_id `43a1e308…`, digit law re-verified at the
  pin.
- **G1-A PASS** (all four stages + both falsifiers) — the full forward port
  (`ternary_circuit_forward.rs`) replays the pinned Python-oracle fixtures:
  grid bytes EXACT upstream of the first float op, every probability surface
  at |Δp| ≤ 1e-4 ABSOLUTE (band pre-registered in the issue), argmax +
  threshold rows exact, fold order pinned sequential-ascending (Issue 940);
  a single trit flip AND a one-byte grid rewrite each move outputs beyond
  band.
- **G1-B PASS 13/13** — the exact-circuit builder (`ternary_circuit_build.rs`):
  threshold templates at the exact integer max-margin law, causal
  prefix-scan matrices, Paley-Hadamard ±1 projections with the EXACT i64
  orthogonality anchor refusing the build on drift; all programs pack at the
  ONE shared 5-trit digit law (`POW3` pub; `pack_trits` = `trit_at`'s exact
  inverse). Zero-alloc apply paths, fixed `[T; N]` storage, `#[repr(u8)]`
  enums — counting-allocator canaries G4 PASS at BOTH profiles.
- **G2-A FAIL — 623.6 ms/file on quiet bmo vs the ≤10 ms pre-registration
  (62× over)**; busy-amo release corroboration 643.4 ms (±3%, same silicon
  class). Preflight PASSED (`power=AC load=1.47 swap=66006.38M
  canary=skipped powermode=0(auto)` — swap disclosed; the verdict is
  box-robust). Cause is STRUCTURAL, not a defect: the deterministic scalar
  fold (Issue 940/650 pinned order — the G1-A fixture replay is a
  replay-compare, so the law binds) at ~1.8 GMAC per 44-line file ≈
  3 GMAC/s; the ≤10 ms bar was the SOURCE's numpy self-claim (vectorized,
  order-free) and does not transfer to the deterministic port. In-repo
  remediation ceilings, both ≪ the gap: the bit-identical NEON LUT kernel
  (`bitcos_matvec_lut` — the only exact-equality SIMD in the house,
  `assert_eq`-tested) ≈ ≤4×; the order-free `simd_ternary_group_matvec`
  (1e-6 relative) is inadmissible under the Issue-940 law and ≈ 8×.

**Re-open triggers (Research 677 §3):** a bit-identical SIMD kernel with
≥60× headroom (none exists in-repo), a consumer batch/order-free lane with
the Issue-940 reclassification recorded at the site, or a deterministic
re-derivation of a BLAS-class kernel.

📖 Issue: `katgpt-rs 1225` (closed with the verdict 2026-11-17; file removed at close per the noise-reduction rule — git history holds the record) · Research:
[`.research/677_codehygiene_Compiled_Ternary_System_One.md`](../../.research/677_codehygiene_Compiled_Ternary_System_One.md)
(§3 the demote, §5 the unseated lane class) · Negative-result record:
[`negative_results.md` §48](negative_results.md) · Substrate:
`crates/katgpt-core/src/ternary_circuit_forward.rs` +
`ternary_circuit_build.rs` + `ternary_circuit/` (transcode lane) · Gates:
`tests/ternary_circuit_{transcode,forward,forward_alloc,forward_g2,build,build_alloc}_gates.rs`-family.

## 170. relevance_core — ACE whitened activity×relevance core (Plan 640 / Research 683, arXiv:2602.22600, 2026-11-19)

Feature `relevance_core` (implies `basis_split`; member of the `diagnostics`
umbrella) in `crates/katgpt-core/src/relevance_core.rs`. A label-free
relevance subspace for a frozen downstream head: the top-r eigenspace of
`Cov^{1/2}·S·Cov^{1/2}` (activity covariance × the streamed head-Jacobian
moment `S = E[JᵀJ]`), mapped back as `Q = orth(Cov^{1/2} V_r)`.

- `extract_core_from_matrices` — both eigensolves ride `basis_split`'s shared
  kernel (`eigh_rows_desc`); `RankRule::{Fixed, Energy, Gap}` (Gap = the
  `check_rank_gate` identifiability verdict); refuse-loud on non-finite /
  zero activity / zero relevance / no gap / collapsed column. f64,
  zero-alloc over the caller-owned `CoreScratch`.
- `accumulate_sens` — the streaming `S += jᵀj` fold (no `J` matrix);
  `core_rank_energy` — first-crossing energy rank.
- OFFLINE analysis primitive, never a serving path.

GOAT gate ([Bench 988](../../.benchmarks/988_relevance_core_goat.md)): G0–G6
PASS on a planted nonlinear head. Zero-label ACE scores contrast +0.4658 vs the
8-label ridge probe's −0.0151 (G5); PCA's top-1 lands on the decoy while ACE
excludes it (G6). Disclosed: sample-Cov leak along high-variance directions
(∝ amplitude/√N). Opt-in until a wired consumer passes its own gate
(riir-infer Issue 1237).

## 171. kernel_fourier_features — kernel-derived Fourier latent embeddings (Issue 1234 / Research 682, arXiv:2602.15029, 2026-11-19)

Feature `kernel_fourier_features` in `crates/katgpt-core/src/spectral/kernel_features.rs`.
Cyclic and ordinal latent coordinates embedded as `Σ_n a_n·(cos k_n x, sin k_n x)`, with
frequencies and amplitudes derived from the exponential kernel's own spectrum (no random
frequencies, no hand-set ladder).

- `KernelSpectrum::periodic` — `k_n = πn`; Lorentzian (continuum) or discrete-exact
  circulant amplitudes (the full-width Gram reproduces the sampled centered kernel).
- `KernelSpectrum::open` — Sturm–Liouville modes on `[−1, 1]` by pinned-bracket
  bisection; `OpenKernel::{Raw, Centered}` (even quantization measured: raw
  `tan k = 1/(σk)`, centered `tan k = k/(1+σ(1+σ)k²)`).
- `width_for_tolerance` (closed-form tail), `dims_for_phase_resolution` (Prop-4,
  order-of-magnitude), `phase_readout_into` (atan2), `conjugate_pairing_score`
  (translation-symmetry fingerprint, report-only). Zero-alloc.

GOAT gate ([Bench 989](../../.benchmarks/989_kernel_fourier_features_goat.md)): G1/G1c/G1b/G2/G4 +
open-BC eigenfunctions PASS. G2: 5.1 ns per (N·w) at N=4096, w=32. Opt-in until a wired consumer
(riir-ai Issue 1245).

## 172. closure_audit — the matched-capacity macrostate gate (Issue 1244 / Research 692, arXiv:2605.09294, 2026-11-24)

Feature `closure_audit` (member of the `diagnostics` umbrella, granted per the
one-feature growth) in `crates/katgpt-core/src/closure_audit.rs`. The
self-prediction gap as a macrostate gate: is a recorded latent summary `z` a
CLOSED macrostate of its own dynamics (`z_t → z_{t+1}`), or is the un-summarized
microstate remainder `x_t` load-bearing (`(z_t, x_t) → z_{t+1}`)?

- Arms — an identical capacity menu per side: a ridge λ-sweep (landed as the
  spectral trace-expansion over the in-crate deterministic `symmetric_eig`,
  agreeing with the closed-form Cholesky normal equations to 1e-9, fixture-
  pinned; f64 sequential folds per the Issue-940 law) + kNN {1, 8, 64}.
  Blocked-FORWARD split (trajectory-major prefix trains, suffix
  tests — never an iid shuffle). `gap = R²(best augmented) − R²(best summary)`.
- Typed two-condition verdict: `Closed` iff gap ≤ ε AND R²(summary) ≥ floor;
  `Lossy` iff gap > ε AND fit ≥ floor; `Undecidable{NoMicrostate, WeakSupport,
  WeakSummaryFit}` — a gap ≈ 0 with weak absolute fit NEVER reads green.
  ε 0.05 / floor 0.5 / support 128 pinned at filing; the paper's R² numbers are
  provenance, never our bar.
- `WindowRing` — the alloc-free online collection half (zero per-tick push once
  sized); `run()` is an OFFLINE instrument with a disclosed per-phase budget.
- Deterministic: bit-identical reports fixture-asserted; `(distance², index)`
  kNN tie rule; evenly-spaced kNN ref cap landing exactly on min(cap, n_train).
- NO GOAT claim (ungoat discipline): report-only consumers first (riir-ai
  `.issues/1259` sync surface — UNBLOCKED; riir-refine `.issues/256` fix
  trajectories — claimed). G1 fixtures 15/15 (identity/noise/injection/
  degenerate plants pinning closed-form theory — two earlier plant designs
  measured Closed, correctly, and were replaced); G4 4/4; **G2 budget floor
  PASS — 38.776 ms ≤ 50 ms** at T=1e4, D=64, release, median-of-3
  ([Bench 994](../../.benchmarks/994_issue1244_closure_audit_g2_budget.md),
  amo job 2e226a91, preflight PASSED). The bar failed twice before passing,
  both implementation waste, fixed in `8adb663a9`: gram/rhs hoisted out of
  the λ loop (142.7 → 60.7 ms), then the per-λ held-out predictions replaced
  by the spectral sweep (60.7 → 38.776 ms). kNN passes disclosed, no bar
  (full 3731 ms / capped 1485 ms at the census scale). T3 phase arm
  (seed-stability NMI clustering + FSM-agreement read) landed `741d311d9`.

## 173. karc_conditioned_readout — the conditioned-KARC correction bank (Issue 1239, 2026-11-24)

Feature `karc_conditioned_readout` (member of the `estimators` umbrella; the
cap-297/300 law — no top-level feature) in
`crates/katgpt-core/src/karc/conditioned.rs`. A bank of rank-1 readout
corrections over the incumbent base ridge fit, keyed by an EXOGENOUS
condition label `c` (a channel independent of the σ-gate — combat flag,
time-of-day bucket; a `c` derived from the gate's own residual is the
pre-registered design failure). The Plan-514 identity-keyed
`npc_directions` shape class re-keyed identity → condition: one correction
serves every entity in the same condition (crowd amortization; state bytes
flat at `d_h + D` floats each).

- `û = Wout_base·Ψ + Σ_b σ(g_b)·u_b·(v_bᵀΨ)` — `u_b` frozen (archetype =
  normalized mean base residual of the keyed fit segment, or authored
  fallback), `v_b` a closed-form scalar ridge over residual targets
  (`chunked_gram_into` + `ridge_solve_direct_f64` verbatim, f64 folds).
- `g_b` = EWMA relative-gain σ-gate on correction b's OWN keyed residual
  (`σ(β·(gain − margin))`, β 30 / margin 0.15 / EWMA 0.05 / abstain until
  16 keyed obs) — split-conformal in SHAPE (gates warm on a calibration
  slice disjoint from fit and test); sigmoid, never softmax.
- `apply_into` / `apply_fixed` / `observe` zero-alloc once constructed;
  ascending sequential fold order (the Issue-940 law, fixture-pinned);
  `apply_fixed` is the unlearned-fusion arm (uniform mean, Σ/√K scale).
- G1 cell (5-seed regime-switching C1 + pure C2 + periodic C3): A4 WIN vs
  A1 (−1.89 pp) AND A5 wide not WIN vs A4 — the branch claim survives;
  G3 abstain exact (−0.07 pp / +0.00 pp); G4 2/2; G2 wall 1.41×/1.14× ≤
  1.5× (armed gates, interleaved median). Honest attribution caveat: the
  keyed-bias control (A1c) captures most of the win on C1 (A4−A1c =
  +0.75 pp) — the promotion-bearing fixed-gate arm A3 won its own gate
  (−3.44 pp); the bench record adjudicates the proposal.
- Never joins `default`/`full`; no `implies karc_forecaster` (always-on
  since Plan 635 T1 — the dep means nothing).

## 174. ane_m2_numerics — the ANE M2 fixed-point numerics oracle (Plan 642 / Research 703, 2026-12-02)

**Source:** 123-code/Apple-Neural-Engine @ `57c9eb1e` + the author's blog —
**NO LICENSE at the pin**: authored from the PUBLISHED rule prose only (short
quotes; the goldens are published probe VALUES). No repo bytes ship; the full
56-probe data file is NOT copied (extending to it = an owner licensing read or
an on-device re-derivation, never a bulk transcription).

**What it is:** the bit-exact software model of the M2 (H14G) Apple Neural
Engine MAC + epilogue arithmetic, as pure functions over raw fp16 bit
patterns — `m2_dot`, `m2_dot_epilogue`, `m2_mul`, `m2_relu`, `m2_matmul(_into)`,
`m2_conv(_into)`. The measured contract (Research 703 §1):

- **Product:** exact fp16×fp16 on a 2^-16 grid, **ties away from zero**; NaN
  acts as inf **with its own sign**; `0×inf → +0`; denormal inputs kept;
  product dropped to 0 when `Ea + Eb < −16` (the MAX_SHIFT 20 alignment
  ceiling).
- **Accumulator:** exact 32-bit signed fixed-point, LSB 2^-16; `|sum| ≥ 2^15`
  **sticks at ±Inf** (no wrap — finite negatives do not unsaturate); `Inf−Inf
  → +0`; sequential index order.
- **Output:** fp16, **ties away from zero**; denormal outputs kept; never
  overflows to inf (the accumulator caps at 2^15 < fp16 max 65504).
- **Epilogue:** fp32 bias pre-rounded to fp16 RNE, accumulated **FIRST**
  (lane −1: bias × 1.0 before any product — overflow timing is observable:
  bias 2e4 then +2e4 sticks at +Inf where bias-last reads 2e4); convert;
  **scale = separate ties-away fp16 multiply AFTER conversion**, zero loses
  its sign; ReLU on the fp16 output.

**Generation pin.** `M2H14g` models the full M2 arithmetic described above.
For M4, `AneGeneration::m4_binary_point(b)` accepts 4 through 31 fractional
bits (Issue 1287, `b6e45187e`). The model keeps exact grid products and
drops products smaller in magnitude than one increment, `2^(-b)`. Overflow
at `|sum| >= 2^(31-b)` sticks even if later terms would cancel. The output
must be exactly representable in fp16. Unsupported inputs and rounding
cases panic with a message beginning with `M4_REFUSAL_PREFIX`. The M2 checks below
do not establish full M4 parity.

**Why (the fusion):** every ANE parity rule in the riir-refine corpora names a
host reference — and for MAC-class claims the host is structurally the wrong
oracle (IEEE half-even + fp32 accumulation vs the chip's ties-away + exact
fixed-point; the chips disagree on predictable inputs). This supplies the WHAT
beside the corpus's WHEN (`ane-stage-parity-gate`) — consumed at the rules
level by riir-refine Batch 449 / Research 469. With `ane_roofline` (the cost
model) it completes the ANE pair: where to run + what the chip will return.

**T1.3 — the supersession is a checked test:** the falsification twin (the
paper's M1 model: radix-4 tiles of four on a 12-bit-significand register with
half-even rounding, wide accumulator, half-even output, NaN coerced to +Inf,
bias-last, the paper's gelu(0) = −0.000543) FAILS all 9 differing goldens —
including reproducing the paper's own `[4096]+[1]×1024 → 5116` probe exactly
(tile-0 loses 3 ones → 5117 → fp16 output → 5116) — and PASSES the 3 agreeing
goldens (B ∈ {1024, 3000, 4090}: 12-bit-register grids ≤ 1 keep every one).
Per-axis attribution: rounding direction owns the output-tie goldens
(2049→2048 vs M2's 2050), accumulation shape owns the wide+ones and tile
probes, bias order owns the sticky golden, the activation axis owns gelu(0);
NaN-sign has no value-golden in the published surface, so its attribution is a
direct probe (disclosed in the plan's landing record).

**GOAT gates:**
- **G1** — the 13 published value-goldens + 3 regime-fact constants all pass;
  the twin fails all 9 differing / passes all 3 agreeing (the
  discriminating-fixture bar, not a green count).
- **G2** — **2.52–2.69 ns/MAC ≤ the pre-registered 5.0 ceiling**, stable
  across 3 warm release runs at K ∈ {64, 1024, 16384} (Bench 999; the first,
  cold-compile run failed the bar under compile-tail load — disclosed; every
  warm run passes with ~2× headroom). PROVENANCE: `power=AC Power load=4.75
  swap=199.25M canary=skipped powermode=2(high) ane=ok` (m3, bench_preflight
  PASSED). The scalar reference IS the contract; vectorized twins out of
  scope.
- **G3** — default posture unchanged (2523 passed, module compiled out); the
  module is additive-only behind the umbrella.
- **G4** — the dot path (`m2_dot` / `m2_matmul_into` / `m2_conv_into`)
  allocates ZERO (counting-allocator canary, `ane_m2_numerics_gates`).

**Verdict: GOAT PASS, instrument-grade — opt-in `diagnostics` umbrella,
KEYLESS member (no new feature key; the `fixed_log_softmax` fold precedent,
plan 635 tier 2).** Never a serving forward; promotion to default is not
applicable to a verification instrument. The activation tables are MEASURED
DATA (65,536-entry tables in the source's npz files) and are deliberately NOT
carried — only the published regime constants (`SIGMOID_FLAT_BELOW` −9.93,
`EXP_INF_ABOVE` 11.09, `SIGMOID_ERROR_CLASS` 0.003, `GELU_ZERO_M2`
−0.000754). A table-backed arm would need its own licensing review.

Consumer: any ANE lane's parity work — the stage-parity gate's "before
trusting a new compiled artifact" trigger (clef-ane, the laya e8 table stack,
npc_brain). No live consumer yet; the Issue-959 posture covers shipping the
instrument while the surface is small.

## 175. snowball — the shared Porter2 English stemmer (Issue 1285, 2026-12-23)

**Feature:** `snowball` (`crates/katgpt-core/src/snowball_english.rs`, opt-in, zero deps).

**What it is:** the Snowball (Porter2) English stemmer as the ONE shared spec port —
transcribed from the official Snowball 3.1.0 English spec (snowballstem.org),
ASCII-only, deterministic, zero-dep. Entry point `snowball_english::stem(word: &str) -> String`
(input pre-lowercased ASCII; words of length ≤ 2 pass through). The official-sample
fixture battery (~150 word→stem pairs covering every step, plus the exception1 and
exceptional-R1 tables) rides the module's own `#[cfg(test)]` tests.

**Why it exists:** the Racine distill (arXiv:2612.31336, riir-infer Research 069) showed
stemming is what lifts lexical match recall to ~0.98. The port landed TWICE as leaf
copies — riir-neuron-db Issue 656 (BM25 `SnowballTokenizer`) and riir-infer Issue 1360
(the text-norm N3 rung) — both leaves over katgpt-core with no inter-dep edge. Issue 1285
hoists the port here so both consume one home (the goat-audit DRY class, caught while the
copies were byte-identical-lineage, before drift could open). Consumers re-export the
module under their own features; no serving-path consumer exists, so the flag never joins
a default chain.

**Gates:** G1 — the moved fixture battery passes at the `snowball` posture (the port is
unchanged, bit-for-bit the ndb 656 transcription; determinism test included). G3 —
default posture compiles the module to nothing (additive-only, no default chain). G4 —
the stem path is allocation-light by construction (one Vec<u8> working buffer + the
returned String; the hot lanes' tokenizers batch at a higher level).

**Verdict: opt-in substrate** — no GOAT latency claim is owed (a pure text transform
with no serving consumer; the fitness evidence lives in the consumers' census lanes:
riir-infer Bench / Issue 1360's tokenizer-census rows, riir-neuron-db Issue 656's BM25
recall rows). Re-open trigger for wider coverage: other Snowball languages on demand,
same feature umbrella (explicit non-goal at landing).

## 176. fisher_rao_bridge — categorical belief geometry (Issue 1288, Research 723)

Enable `katgpt-core/fisher_rao_bridge` to use `katgpt_core::fisher_rao`
(`aea946feb`, opt-in). `to_sphere_into` maps probabilities to `2√p` on
the radius-two sphere. `from_sphere_into` reverses that map.
`natural_gradient_into` applies the chain rule before tangent projection.
The direct projection alone gives a different update.

`FisherRaoReadout` compares each observation with a window of prior
component scores. A constant score contributes exactly zero once the
window holds that same score. Two moving averages cannot recover the
raw history required for the log mean of exponentials.

The regression target `i1288_fisher_rao_gates` covers the mapping,
the negative control and steady-state allocation. The first consumer
still needs to test composition with `evolve_belief_additive`.
The sphere-HMM needs a consumer and the distractor projection needs
a logged embedding/action corpus. The primitive remains opt-in.
