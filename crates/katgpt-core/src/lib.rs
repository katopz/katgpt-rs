//! katgpt-core: Shared types and SIMD kernels for katgpt-rs and riir-engine.
//!
//! This crate contains the common core shared between the two projects:
//! - **types**: Config, Rng, math utilities, LoRA, DomainLatent
//! - **simd**: NEON/AVX2 accelerated linear algebra kernels
//! - **hla**: Higher-order Linear Attention substrate (cache types + kernels)
//! - **mcts**: Generic Monte Carlo Tree Search over any `GameState`
//! - **delta_mem**: δ-mem associative memory substrate (state, hasher, multi-domain)
//! - **traits**: Shared traits for game AI and speculative decoding
//! - **speculative**: Speculative-decoding substrate types + sampling primitives
//!   (TreeNode, DraftResult, configs, LDT conflict detector, TES credit
//!   assignment, CDF/residual samplers)
//!
//! No feature flags on types/simd/hla/mcts/delta_mem/speculative — both projects
//! get the full substrate. Composition layers (root-only types like
//! `BanditRolloutPolicy`, `MemorySteeredPruner<P>`) stay in the consuming crate.

/// Standard logistic sigmoid: `σ(x) = 1 / (1 + e^{-x})`.
///
/// Numerically stable sigmoid σ(x) = 1/(1+e^{-x}), output in (0, 1).
///
/// Delegates to [`simd::fast_sigmoid`] (Cephes 6th-order polynomial exp,
/// ~1 ULP accurate, ~1.7× faster than libm `exp` on aarch64). The two-branch
/// form that previously lived here was a workaround for libm `exp`'s overflow
/// behavior; `fast_sigmoid` handles this internally via ±40 early-exits.
///
/// Always available — no feature gate — because it's a pure math utility
/// consumed across many domains (band conditioning, CGSP, faithfulness gates,
/// personality composition, etc.). Hoisted here from `band_conditioner::sigmoid`
/// (Proposal 003 Phase 0.1) so the upcoming `katgpt-band` extraction doesn't
/// drag a math utility into the band crate. Per the project rule: sigmoid,
/// never softmax.
///
/// Doctrine citation (arXiv:2610.31642, Barron et al. 2026 — Issue 959):
/// the numerically-correct CE target gradient IS `−σ(−m)` — a numerically-
/// correct softmax converges to this sigmoid at the logit margin, which is
/// the paper's own fix for Softmax Collapse. The margin band where that
/// convergence binds is the precision cliff `c_d = p·ln2`
/// ([`crate::softmax_fix::precision_cliff`]; fp32 accumulator: 16.64 nats),
/// and [`crate::softmax_fix::margin_equilibrium`] predicts from a config's
/// ε whether training saturates past it. Property test pinning
/// [`simd::fast_sigmoid`] against the exact form in that band lives in
/// [`crate::softmax_fix`] tests.
///
/// ⚠ This returns the APPROXIMATION. For committed-value paths that must not
/// inherit it (consensus scoring, reward gates, replay-pinned values), use
/// [`exact_sigmoid`] — the libm two-branch reference form.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    simd::fast_sigmoid(x)
}

/// Exact logistic sigmoid: the two-branch numerically stable form over libm
/// `exp` — no Cephes polynomial, no ±40 saturation early-exit. The
/// **bit-stable reference variant** of [`sigmoid`] for committed-value
/// paths (consensus scoring, reward gates, replay-pinned values); the two
/// differ on ~9% of `[-40, 40]` inputs and on every input past ±40, where
/// [`sigmoid`] clamps to exactly `0.0`/`1.0` while the true value is a
/// representable tiny/one-minus-tiny.
///
/// Always available — no feature gate (the [`crate::float_order`]
/// ungated-math precedent; pure math, additive API, no existing call site
/// rerouted). Per the project rule: sigmoid, never softmax.
#[inline]
pub fn exact_sigmoid(x: f32) -> f32 {
    simd::exact_sigmoid(x)
}

/// [`exact_sigmoid`] in f64 — the form callers compute in when they narrow
/// to f32 only at the end (riir-chain's congestion/forensic paths; Issue
/// 156). Narrowing first and using the f32 variant would be a numerics
/// change, not a delegation.
#[inline]
pub fn exact_sigmoid_f64(x: f64) -> f64 {
    simd::exact_sigmoid_f64(x)
}

/// Noisy-OR span aggregation `1 − Π(1−kᵢ)`, direct product form.
///
/// Generalized from the riir-games-civ salience gate's literal
/// `1 − (1−c)(1−boost)` (Research 491 distilled item 5 / Issue 672 T4 — the
/// civ site delegates here). Inputs are clamped to `[0, 1]` (each k is a
/// probability-style weight). Boundary identities: all k = 0 ⇒ exactly 0;
/// any k = 1 ⇒ exactly 1; monotone non-decreasing in every k.
///
/// **Bit-compatibility note:** for the two-term case the accumulation is
/// exactly `(1.0−k₀)·(1.0−k₁)` in source order — bit-identical to the civ
/// inline formula it replaces (pinned by the sterling module's test).
///
/// Always available — no feature gate — same rationale as [`sigmoid`]: a
/// pure math utility consumed across domains, with a DEFAULT-ON consumer
/// (civ salience gate) that must not gain a feature dependency for a
/// behavior-preserving refactor.
#[inline]
pub fn noisy_or(ks: &[f32]) -> f32 {
    let mut acc = 1.0f32;
    for &k in ks {
        let one_minus = 1.0 - k.clamp(0.0, 1.0);
        acc *= one_minus;
    }
    1.0 - acc
}

/// Log1p-stable noisy-OR for spans of MANY small weights:
/// `1 − exp(Σ ln(1−kᵢ)) = −expm1(Σ log1p(−kᵢ))`.
///
/// The direct product form underflows to `1 − 0 = 1` prematurely when
/// enough small factors accumulate (catastrophic for long spans of tiny
/// probabilities); the log1p/expm1 form keeps resolution. Inputs clamped
/// to `[0, 1]`: k = 1 yields `log1p(−1) = −∞` ⇒ the stable form returns
/// exactly 1.0 — the correct saturated limit.
#[inline]
pub fn noisy_or_stable(ks: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &k in ks {
        let kc = k.clamp(0.0, 1.0);
        sum += (-kc).ln_1p(); // ln(1 − k), stable for small k
    }
    -sum.exp_m1()
}

#[cfg(feature = "tiled_attention")]
pub mod attention;

#[cfg(feature = "newton_schulz")]
pub mod newton_schulz;

pub mod float_order;

pub mod stats;

pub mod softmax_fix;

/// ANE M2 fixed-point numerics oracle (Plan 642) — a KEYLESS member of the
/// `diagnostics` umbrella (the `fixed_log_softmax` fold precedent): no new
/// feature key, the whole module gates on the umbrella.
#[cfg(feature = "diagnostics")]
pub mod ane_m2_numerics;

/// Designed closed-form concept-geometry target constructors (Issue 1258 poc
/// substrate — helix/circle/line/lattice/digit one-hot; consumers riir-train
/// Issue 729, riir-infer Issue 1270) — a KEYLESS member of the `diagnostics`
/// umbrella (the `ane_m2_numerics` posture): no new feature key, the whole
/// module gates on the umbrella. Measurement-grade: never a serving forward.
#[cfg(feature = "diagnostics")]
pub mod geometry_targets;

/// Typed-interface composition kernel (Plan 643 — the Plan-453 compose
/// screen's hoisted substrate, FormalGen distill / Research 705). Rides
/// the `diagnostics` umbrella KEYLESS (the feature-cap law) — no own
/// feature key, the whole module gates on the umbrella. Instrument
/// posture: the rulewright's screen substrate, never a serving forward.
#[cfg(feature = "diagnostics")]
pub mod compose_screen;

/// Fused chained conditional head (Plan 644 — the byte-patch output head,
/// fused; verdict CLOSED AGREE, session fcd94f68 r3): `logits_c = W_c·h_0 +
/// b_c + Σ_{c'<c} T[c][c'][cls_{c'}]` as ONE stacked GEMM + pair-table
/// row-gathers over the pixel ports' chain-rule head; Gumbel-max sampling
/// (exact, seeded, Issue-940-pinned), typed table-memory bound with the
/// staged fallback, BLAKE3 freeze/thaw cache. Opt-in `chained_head` (own
/// key per the plan — KEYLESS in no default chain, serving-capable, not
/// diagnostics-umbrella material).
#[cfg(feature = "chained_head")]
pub mod chained_head;

#[cfg(feature = "decoding")]
pub mod relaxed_accept;

#[cfg(feature = "decoding")]
pub mod contrast_combine;

#[cfg(feature = "diagnostics")]
pub mod path_kernel_sim;

pub mod rating;

#[cfg(feature = "estimators")]
pub mod laprop;

pub mod prover_selection;

pub mod linking_fold;

pub mod best_belief;
pub use best_belief::{best_belief_score, best_belief_scores, select_best_belief};

pub mod hint_regret;

// Issue 974 (closed `d5c7c3da8`) (the ndb 640 T7 ledger): the walk-proximity
// context ranker — embedding-free relational ranking by random-walk visit
// count (arXiv:2610.17867). Proven ndb-side (mechanism: ndb bench 516; G2
// latency: ndb bench 517 — defaults 0.07–0.20 ms/call, flat in N); this is
// the ONE upstream copy, standalone over the 2-method `WalkGraphView`
// trait; store adapters stay consumer-side. Opt-in until a second consumer
// adopts it.
#[cfg(feature = "attention_memory")]
pub mod walk_rank;
#[cfg(feature = "attention_memory")]
pub use walk_rank::{
    ContextBudget, WalkGraphView, WalkRankConfig, WalkRankedHit, budgeted_context, walk_rank,
};

/// Snowball (Porter2) English stemmer (Issue 1285 — the shared spec port,
/// hoisted from the two leaf copies: riir-neuron-db Issue 656's BM25 lane
/// and riir-infer Issue 1360's text-norm N3 rung; Racine distill,
/// arXiv:2612.31336). Opt-in `snowball`, zero deps; the official-sample
/// fixture battery rides the module's own tests.
#[cfg(feature = "snowball")]
pub mod snowball_english;

// Plan 631: the two-tier pairwise comparator + first-index champion scan,
// extracted VERBATIM from the riir-scenelab scenario arena (the arena's
// inline rule is the SPEC; adoption there must keep Elo tables + champion
// choice byte-identical — pinned by the spec-match grid in-module).
#[cfg(feature = "planning")]
pub mod harness_evolution;

pub mod state_probe;

#[cfg(feature = "compute_control")]
pub mod risk_control_exit;

#[cfg(feature = "distributional_steering")]
pub mod distributional_steering;

#[cfg(feature = "twist_smc")]
pub mod twist_cache;

#[cfg(feature = "entropic_tilt")]
pub mod entropic_tilt;
#[cfg(feature = "entropic_tilt")]
pub use entropic_tilt::{
    KL_BUDGET_LN2, solve_beta, tilt_advantages_into, tilt_advantages_loo_into, tilted_weights,
};

#[cfg(feature = "estimators")]
pub mod tether;
#[cfg(feature = "estimators")]
pub use tether::{
    DEFAULT_EMA_DECAY, DEFAULT_RHO, DEFAULT_WINDOW, DEGENERATE_EPS, EvAccumulator, TetherBlend,
    TetherStats, control_variate_improves, fit_rho, horizon_decay, sse,
};

#[cfg(feature = "estimators")]
pub mod ignition;
#[cfg(feature = "estimators")]
pub use ignition::{IgnitionSchedule, commit_time_star, ignition_time, order_by_ignition_into};

pub mod conformal;
#[cfg(feature = "diagnostics")]
pub mod limit_fixture;

#[cfg(feature = "latent_geometry")]
pub mod incidence;

#[cfg(feature = "evidence_tripwire")]
pub mod evidence_tripwire;

#[cfg(feature = "distance_abstain")]
pub mod state_option_scoring;

pub mod event_state_window;

pub mod escalation_probe_gate;

pub mod state_probe_eval;

#[cfg(feature = "template_decode")]
pub mod template_decode;
pub use conformal::metrics::{
    crps, crps_interval, empirical_coverage, mean_crps_interval, mean_winkler, winkler_score,
};
pub use conformal::{
    ConformalIntervalCalibrator, DecayUnit, PointForecaster, PredictiveInterval, ResidualMode,
    ResidualRingBuffer, RingBuffer, SeasonalNaiveForecaster, SeasonalPoolForecaster,
    seasonal_naive_floor,
};

pub use conformal::KarcChannelForecaster;

pub use conformal::{
    FloorAdapter, FloorComparisonReport, OverallVerdict, PredictiveOutput, TrajectoryCorpus,
    UqMetrics, UqPrimitiveUnderTest, empirical_quantile_interval, run_floor_comparison,
};
#[cfg(feature = "coda_fusion")]
pub mod coda;
#[cfg(feature = "dec_operators")]
pub use katgpt_dec as dec;
// assign — spec-driven constrained assignment solver (Plan 620, 2026-10-07; OPT-IN pending the GOAT
// gate + consumer wiring). Spun out to the `katgpt-assign` crate; re-exported for backwards compatibility.
#[cfg(feature = "assignment")]
pub use katgpt_assign as assign;
#[cfg(feature = "dec_operators")]
pub mod dec_freeze;
#[cfg(feature = "dec_operators")]
pub use dec_freeze::CochainFreezeEnvelope;
pub mod delta_mem;
// kron_memory — the pair-addressed scalar-target delta-rule cell (Issue 954,
// Research 630, arXiv:2610.26834): Newton-step writes with a contraction
// governor, exact-zero write elision, the pre-write interference audit into
// caller scratch, audited surgical unlearning with closed-form repair, a
// tolerance-pinned undo + bit-exact touched-rows snapshot, analytic health
// gauges (lower-bound heuristics), and LS-snap consolidation. Opt-in pending
// the Bench 951 GOAT (G0 falsifier included); `kron_chunk_wy` is its chunked
// consolidation-replay arm.
#[cfg(feature = "attention_memory")]
pub mod kron_memory;
// hla — Higher-order Linear Attention substrate (cache types + streaming kernels), spun out to the
// `katgpt-hla` crate (Issue 007 Phase E Tier 2 #4); re-exported as `katgpt_core::hla` for backwards compatibility.
pub use katgpt_hla as hla;
// leaky_core — shared leaky-integrator primitive, spun out to the `katgpt-types` leaf (Issue 007 Phase E
// Tier 1 #3); re-exported here as `katgpt_core::leaky_core` for backwards compatibility.
pub use katgpt_types::leaky_core;

pub mod mcts;

#[cfg(feature = "mcts_state_action_cache")]
pub mod mcts_state_action_cache;

pub mod freeze;

#[cfg(feature = "kpt_archive")]
pub mod kpt_archive;

// Issue 1225 / Research 677 — the circuit→ternary compiled-lane family
// (T1 transcode now; Arm A forward + Arm B builder later arms).
#[cfg(feature = "ternary_circuit")]
pub mod ternary_circuit;
#[cfg(feature = "ternary_circuit")]
pub mod ternary_circuit_build;
#[cfg(feature = "ternary_circuit")]
pub mod ternary_circuit_forward;

pub mod proof_cache;

#[cfg(feature = "parallax_attn")]
pub mod parallax_attn;
pub mod thinking_mode;

#[cfg(feature = "tropical_algebra")]
pub mod algebra;
pub mod shard_embedding;

pub mod ssmax;

#[cfg(feature = "attention_memory")]
pub mod scale_invariant;

#[cfg(feature = "diagnostics")]
pub mod logit_regime;

#[cfg(feature = "diagnostics")]
pub mod sparse_kl;

// Issue 1229: the Lepski agreement cascade (adaptive_k third arm, Research 681)
// — generic selection layer; dash_attn/reflex/refine consume, never fork.
// Rides the `estimators` umbrella (no own key; feature-cap headroom).
#[cfg(feature = "estimators")]
pub mod lepski_cascade;

// Plan 641: the epiplexity marginal-gain estimator (Research 685, arXiv:2608.11746
// EpiSelect) — the ONLINE allocation half of the epiplexity family; riir-refine
// Plan 392's mining queue consumes, never forks. Rides the `estimators` umbrella
// (no own key; feature-cap headroom).
#[cfg(feature = "estimators")]
pub mod epiplexity_gain;

// Issue 1244: the closure-audit measurement primitive (Research 692,
// arXiv:2605.09294 RET) — the matched-capacity self-prediction gap as a
// macrostate gate. Member of the `diagnostics` family umbrella, granted
// individually per the one-feature growth.
#[cfg(feature = "closure_audit")]
pub mod closure_audit;

// Issue 1244 T3: the phase-clustering arm of the closure_audit family —
// Lloyd's + average-linkage agglomerative, NMI across >= 5 pinned seeds
// (Stable / StochasticBelow typed, min rule), the FSM-agreement surface.
#[cfg(feature = "closure_audit")]
pub mod closure_phase;

// Issue 1228: the reward-census instruments (I1 TD-delta + gate, I2
// hypergeometric overlap null, I3 pruning-knee census) — one feature, one
// module, the sparse_kl_bound shape; I4's readout lands in katgpt-pruners
// beside the shipped constructor.
#[cfg(feature = "diagnostics")]
pub mod reward_census;

#[cfg(feature = "diagnostics")]
pub mod verify_cache;

pub mod simd_lut_dequant;

pub mod similarity;
pub use similarity::{edit_penalty, smooth_min_similarity};

#[cfg(feature = "recos")]
pub use similarity::{recos_sim, recos_sim_ranking, recos_sim_slice, recos_sim_slice_into};

#[cfg(feature = "elasticity_gated_update")]
pub mod elasticity_gated_update;
#[cfg(feature = "elasticity_gated_update")]
pub use elasticity_gated_update::{
    ElasticityConfig, compute_error, effective_neighborhood_size, elasticity_gated_update_into,
    neighborhood_weight,
};

#[cfg(all(feature = "dec_operators", feature = "elasticity_gated_update"))]
pub use elasticity_gated_update::{
    error_weighted_graph_laplacian, error_weighted_graph_laplacian_into,
};

pub mod set_diffusion_schedule;
pub use set_diffusion_schedule::{
    PositionOffsetSchedule, ar_order, block_causal_gen_steps, mdlm_gen_steps, order_to_gen_steps,
    probability_order, uniform_order, uniform_order_with,
};

pub mod ugc_schedule;
pub use ugc_schedule::{
    UGC_MASK, UgcBlockPlan, UgcDenoiser, UgcIntervalEstimate, UgcProfile, UgcScratch,
    bernoulli_unmask_with_grid, certified_block_plan, certified_iteration_count, dp_partition,
    equal_sqrt_mass_grid, estimate_interval, estimate_profile, inv_log_reveal_odds,
    log_reveal_odds, reveal_grid_from_plan, reveal_odds,
};

#[cfg(feature = "planning")]
pub mod partition;

#[cfg(feature = "planning")]
pub mod switch_cost;
#[cfg(feature = "planning")]
pub use switch_cost::{
    DEFAULT_ALPHA, FactorizedSwitchCost, NEUTRAL_ACC, SwitchCostSnapshot, SwitchCostTable, cdf_rank,
};

pub mod extension_count;
pub use extension_count::{
    ExtensionOccupancy, FIRST_ACTIVATION_GAIN, LossGate, freedom_gain, log_freedom,
};

pub mod effective_degree;
pub use effective_degree::{
    EdConfig, EdError, EdResult, EdScratch, MAX_ED_DEGREE, MAX_ED_TERMS, ed_from_coeff_norms,
    ed_over_pairs, effective_degree_along_path, effective_degree_along_path_multi,
    randomized_cosine_nodes,
};
// simd — SIMD-accelerated linear algebra kernels (NEON / AVX2 / WASM-SIMD128 / scalar fallback), spun out
// to the `katgpt-types` crate (Issue 007 Phase E Tier 1 #2); re-exported as `katgpt_core::simd` for back-compat.
pub use katgpt_types::simd;
pub mod speculative;
pub mod traits;

pub mod lsh_seed;

pub mod prompt_backend;
pub use prompt_backend::InferenceBackend;
// types — shared configuration, RNG, math utilities, LoRA, domain embeddings, and inference types; spun
// out to the `katgpt-types` crate (Issue 007 Phase E Tier 1 #2); re-exported as `katgpt_core::types` for back-compat.
pub use katgpt_types as types;

#[cfg(feature = "cgsp")]
pub mod cgsp;
#[cfg(feature = "cgsp")]
pub use cgsp::{
    BatchQualityGate,
    BeliefGridProjectionGuide,
    BreakevenDifficultyFilter,
    Candidate,
    CgspConfig,
    CgspLoop,
    ColinearityBatchGate,
    CollapseSignal,
    ComplexityWeights,
    CuriosityConjecturer,
    CuriosityPrioritySnapshot,
    CycleResult,
    CycleStats,
    DEFAULT_BELIEF_DIRECTION_DIM,
    DEFAULT_K,
    DEFAULT_POOL_SIZE,
    DifficultyFilter,
    Direction,
    EntropyCollapse,
    HintDeltaBandit,
    NoOpBatchGate,
    NoOpDifficultyFilter,
    PoolConjecturer,
    Priority,
    QualityGuide,
    ScratchBuffers,
    SolveRate,
    Solver,
    Target,
    entropy_nats,
    structural_complexity,
    // Note: `sigmoid` is no longer re-exported here — it's now an always-on
    // top-level `katgpt_core::sigmoid` (Proposal 003 Phase 0.1). The module-local
    // `katgpt_core::cgsp::sigmoid` (in cgsp/types.rs) remains for `cgsp::*` paths.
};

#[cfg(feature = "cgsp")]
pub use cgsp::{DualPoolBandit, DualPoolConfig, PoolId, ReachableDualPoolRouter};

#[cfg(all(feature = "cgsp", feature = "gain_cost_halt"))]
pub use cgsp::{KnpcDecision, KnpcSelector};

pub mod bridge;
pub use bridge::ActionBridge;

pub use traits::{
    ActionSpaceLog, BestBuddyAligner, BinaryScreeningPruner, ConstraintPruner, DominoPruner,
    FeatureClass, GameState, NoPruner, NoScreeningPruner, RandomRolloutPolicy, RolloutPolicy,
    ScreeningPruner, StateHeuristic, best_buddies, pearson_correlation,
};
pub use traits::{GenerativeConstraintPruner, SpeculativeGenerator};

#[cfg(feature = "compute_control")]
pub use traits::RecursionLogits;

#[cfg(feature = "qgf_oracle")]
pub use traits::{NoGuidanceOracle, QGradientOracle};
#[cfg(feature = "qgf")]
pub mod qgf;

// micro_belief — per-entity recurrent state kernel (Plan 276, Research 242), spun out to the
// `katgpt-micro-belief` crate (Issue 007 Phase E Tier 1 #3); re-exported here for backwards compatibility.
#[cfg(feature = "micro_belief")]
pub use katgpt_micro_belief as micro_belief;
#[cfg(feature = "micro_belief")]
pub use micro_belief::{
    AttractorKernel, KernelConfig, LeakyIntegrator, MicroRecurrentBeliefState,
    MicroRecurrentKernelSnapshot, RecurrenceFamily, SNAPSHOT_VERSION, project_to_scalars,
};

// BoMSampler — K-hypothesis single-pass belief sampling (Plan 281, Research 248).
// Opt-in extension of MicroRecurrentBeliefState; gated on bom_sampling which implies micro_belief.
#[cfg(feature = "bom_sampling")]
pub use micro_belief::{BoMSampler, NoiseQueryConfig, QmcMethod, SeedStrategy, dot_product_scorer};

#[cfg(feature = "bom_sampling")]
pub use speculative::fill_noise_queries_gaussian_qmc_by_method;

// BoM G2 arena harness — Plan 281 T2.3: engine-side traits + synthetic reference env; riir-ai
// implements the traits over a real bomber/go sim to produce the empirical G2 gate.
#[cfg(feature = "bom_sampling")]
pub use micro_belief::{
    ArenaAction, ArenaEnvironment, BeliefPlanner, BoMMeanPlanner, BoMMinimaxPlanner,
    ComparisonResult, DeterministicPlanner, EnvHint, PlannerOutcome, SyntheticThreatArena,
    bom_mean_attractor, bom_minimax_attractor, bom_minimax_leaky, run_arena_comparison,
};

pub mod faithfulness;

pub mod pruners;

#[cfg(feature = "temporal_deriv")]
pub mod temporal_deriv;
#[cfg(feature = "temporal_deriv")]
pub use temporal_deriv::{TemporalDerivativeKernel, sigmoid_surprise_gate};

#[cfg(feature = "hippocampal_cache")]
pub mod hippocampal_cache;
#[cfg(feature = "hippocampal_cache")]
pub use hippocampal_cache::{HippocampalCache, SortedSlotCache};

#[cfg(feature = "hippocampal_cache")]
pub mod hippocampal_cache_dyn;
#[cfg(feature = "hippocampal_cache")]
pub use hippocampal_cache_dyn::HippocampalCacheDyn;

pub mod tiered_kv;

#[cfg(feature = "attention_memory")]
pub mod hga;
#[cfg(feature = "attention_memory")]
pub use hga::{GroupSummaryCache, MixedRopeSummarizer};

pub mod renoise_ce;
pub use renoise_ce::{
    Proposer, RenoiseCeConfig, RenoiseCeProbe, RenoiseCeScore, best_of_n_stability,
    renoise_ce_score, verify_and_restart,
};

pub use renoise_ce::best_of_n_freedom;

#[cfg(feature = "estimators")]
pub use renoise_ce::{RenoiseCeHorizon, renoise_ce_score_horizon};

pub use renoise_ce::renoise_ce_surprise;

#[cfg(feature = "estimators")]
pub mod horizon_weights;
#[cfg(feature = "estimators")]
pub use horizon_weights::{
    HORIZON_WEIGHT_GRID, HorizonWeightTable, TimeAnnealRange, pfd_horizon_weight_at,
    pfd_horizon_weights, remaining_horizon_t_sample, remaining_horizon_weight,
    remaining_horizon_weights, terminal_truncation_ceiling, truncated_w_mass_fraction,
};

pub use traits::{
    ActingMode, AlphaSchedule, AutocurriculumSampler, BcConfig, BcTarget, DualLeoMixer,
};
pub use traits::{AllGoalsUpdate, LeoHead, sigmoid_bounded_q};

#[allow(deprecated)]
pub use shard_embedding::{EMBED_DIM, JlProjectionMatrix, STYLE_DIM as JL_STYLE_DIM};
#[cfg(feature = "loop_stability_fix")]
pub use types::LoopStabilityMode;
#[allow(deprecated)]
pub use types::ShardEmbedding;
#[allow(deprecated)]
pub use types::sample_token;
pub use types::{
    AttentionMode, AttentionProjection, CacheLayout, CalibrationMode, Config, ConvergenceSelector,
    CopyLateShape, DashAttnConfig, DilationConfig, HlaMode, HybridPattern, InferenceOverrides,
    InferenceResult, LoopMode, LoraAdapter, LoraPair, ModelArchitecture, ResidualGate,
    RetrievalHeadRole, Rng, RtTurboConfig, SdpaOutputGate, WeightDtype, kv_dim, lora_apply, matmul,
    matmul_f16, matmul_f16_parallel, matmul_parallel, matmul_relu, rmsnorm, sample_token_into,
    softmax, softmax_scaled,
};

pub use types::DomainLatent;

#[cfg(feature = "sr2am_configurator")]
pub use types::{ConfiguratorContext, PlanningDecision};

#[cfg(feature = "data_gate")]
pub use types::{DataGate, GateDecision, ProposerTask, TaskType};

pub use types::sparse_matmul;

#[cfg(feature = "coda_fusion")]
pub use coda::{
    GateActivation, MoaConfig, compute_rstd, simd_matmul_residual,
    simd_matmul_residual_partial_rms, simd_matmul_rmsnorm_activation, simd_matmul_rmsnorm_rope,
    simd_matmul_rmsnorm_swiglu, simd_matmul_rmsnorm_swiglu_split,
};

#[cfg(all(feature = "coda_fusion", feature = "moa_inference"))]
pub use coda::{MoaActivation, moa_swiglu, simd_matmul_rmsnorm_moa_swiglu};

#[cfg(feature = "tiled_attention")]
pub use attention::{
    tiled_attention_batched, tiled_attention_forward, tiled_attention_forward_with_scores,
};

#[cfg(all(feature = "tiled_attention", feature = "attention_memory"))]
pub use attention::tiled_attention_forward_si;

#[cfg(feature = "parallax_attn")]
pub use parallax_attn::{
    ParallaxActivation, ParallaxConfig, ParallaxScratch, compute_rho, parallax_correction,
    tiled_attention_parallax_forward, tiled_attention_parallax_forward_retaining,
};

#[cfg(all(feature = "parallax_attn", feature = "sink_aware_attn"))]
pub use parallax_attn::{SinkAwareParallaxScratch, tiled_attention_parallax_forward_sink_aware};

pub use simd::SimdLevel;

#[cfg(feature = "hydra_budget")]
pub use types::{HydraBudgetConfig, HydraLayerProfile};

#[cfg(feature = "collapse_aware_thinking")]
pub use types::ThinkingBudget;

#[cfg(feature = "diagnostics")]
pub mod questbench;
#[cfg(feature = "diagnostics")]
pub use questbench::{
    CspDomain, MemoryTier, QuestBenchDecision, SyntheticCsp, UnderspecConfig, find_sufficient_set,
    generate_synthetic_csps, tier_from_score, underspecification_score,
};

#[cfg(feature = "lt2_looped")]
pub use types::{CacheStrategy, IterationMode, SubStepStrategy, TrainingFreeLoopConfig};

pub use simd::{
    DEFAULT_L3_BYTES, l3_cache_bytes, plasma_prefers_ternary, plasma_prefers_ternary_with_l3,
    simd_dot_f32, simd_matvec_plasma_dispatch, simd_matvec_plasma_dispatch_with_l3,
    simd_ternary_matmul_batch, simd_ternary_matvec, ternary_matvec_scalar,
};
pub use types::TernaryWeights;

#[cfg(feature = "binary_plasma")]
pub use simd::{binary_matvec_scalar, simd_binary_matmul_batch, simd_binary_matvec};
#[cfg(feature = "binary_plasma")]
pub use types::{BinaryWeights, GROUP_SIZE as BINARY_GROUP_SIZE};

// Issue 578: the Q2_0_g128 container — ternary {-1,0,+1} bit-planes with the per-128 f16 group scale;
// neither tier could hold it (plasma_path: zero state but per-row scale; binary_plasma: group scale, no zero state).
#[cfg(feature = "ternary_q2_q8")]
pub use simd::{
    Q2Block, TernaryQ2Weights, q2_fast_path_available, simd_ternary_q2_matvec_q8_parallel,
    simd_ternary_q2_matvec_q8_parallel_n, simd_ternary_q2_matvec_q8_parallel_pair,
};
#[cfg(feature = "decode_spin_pool")]
pub use simd::{SpinPool, SyncMutPtr, spin_pool_run, spin_row_chunks, with_spin_pool};
#[cfg(feature = "ternary_group_q8_act")]
pub use simd::{quantize_activations_q8, simd_ternary_group_matvec_q8_parallel};
#[cfg(feature = "ternary_group_scale")]
pub use simd::{
    simd_ternary_group_matmul_batch, simd_ternary_group_matvec, simd_ternary_group_matvec_parallel,
    ternary_group_matvec_scalar,
};
#[cfg(feature = "ternary_group_scale")]
pub use types::{TernaryFfnHook, TernaryGroupWeights, TernaryInputProjHook, TernaryMatvecHook};

// Issue 582: the base-3 footprint tier — same alphabet and group scale as the Q2_0_g128
// container, 5 trits per byte instead of two bit-planes (1.75 vs 2.125 bits/weight, -17.6%).
#[cfg(feature = "ternary_trit_pack")]
pub use simd::{
    simd_ternary_trit_matvec, simd_ternary_trit_matvec_parallel, ternary_trit_matvec_scalar,
};
#[cfg(feature = "ternary_trit_pack")]
pub use types::{TRITS_PER_BYTE, TernaryTritWeights};

#[cfg(feature = "peira_distill")]
pub mod peira;
#[cfg(feature = "peira_distill")]
pub use peira::{PeiraConfig, PeiraCovariance, peira_aux_loss};

#[cfg(feature = "diagnostics")]
pub mod dirichlet;
#[cfg(feature = "diagnostics")]
pub use dirichlet::{
    consecutive_adjacency, dirichlet_energy, functor_adjacency, kv_cache_dirichlet_energy,
};

pub mod spectral_hierarchy;
pub use spectral_hierarchy::{cauchy_interlacing_check, eigenspace_alignment, haar_wavelet_basis};

pub use simd::{
    ArgmaxAudit, argmaxable_witness, audit_argmaxable, compute_retrieval_margin,
    dim_capacity_ceiling, dim_capacity_floor, dim_capacity_required, dim_sufficiency_bound,
    ln_binomial, matrix_rank, sigmoid_margin_loss,
};

pub use simd::simd_gram_f32;

#[cfg(feature = "roofline_cost")]
pub mod roofline;
#[cfg(feature = "roofline_cost")]
pub use roofline::{
    ComputeBound, Dtype, HardwarePeaks, OpType, RooflineCost, gemm_cost, gemv_cost, gram_cost,
    roofline_estimate,
};

pub mod ane_roofline;
pub use ane_roofline::{
    AneBound, AneCost, AneFamily, AneOpShape, AnePeaks, Device, ane_conv3x3_cost, ane_estimate,
    ane_gemm_cost, ane_gemv_cost,
};

#[cfg(feature = "and_or_dtree")]
pub mod and_or;
#[cfg(feature = "and_or_dtree")]
pub use and_or::AndOrNode;

#[cfg(feature = "partial_scoring")]
pub use traits::{GameTrace, PartialScorer};

#[cfg(feature = "problem_mutator")]
pub use traits::{GameConfig, MutantConfig, MutationKind, ProblemMutator};

#[cfg(feature = "modal_spec")]
pub mod linoss;
#[cfg(feature = "decoding")]
pub mod mux;

// Sense substrate was spun out to the `katgpt-sense` crate (Issue 007 Phase E
// Tier 2 #7, Plan 338). `spectral_threat` stayed local (depends on `linoss`);
// it lives at `crate::sense_threat` and is re-exported through the
// `sense::spectral_threat` shim path below to preserve external consumers'
// `katgpt_core::sense::spectral_threat::*` paths bit-for-bit.
#[cfg(feature = "sense_composition")]
pub mod sense {
    pub use katgpt_sense::*;
    #[cfg(feature = "spectral_threat")]
    pub mod spectral_threat {
        pub use crate::sense_threat::*;
    }
}
#[cfg(feature = "spectral_threat")]
pub mod sense_threat;

pub mod slod;
pub use slod::{
    ScaleBoundary, SlodConfig, SlodOperator, SlodPruner, exp_map, frechet_mean,
    heat_kernel_weights, log_map, poincare_distance,
};

#[cfg(feature = "spectral_pruner")]
pub mod irrep_pruner;

#[cfg(feature = "compute_control")]
pub mod frozen_evidence;
#[cfg(feature = "compute_control")]
pub use frozen_evidence::{
    DEFAULT_DRIFT_CHAOS, DEFAULT_DRIFT_STUCK, FrozenEvidence, RecurrenceHealth, classify_drift,
    cosine, deliberate, gate_map_into, transition_into,
};

#[cfg(feature = "dual_wave")]
pub mod dual;

pub mod subspace_phase_gate;

pub mod subspace_intervention;

#[cfg(feature = "decoding")]
pub mod refinement_marginal;

#[cfg(feature = "diagnostics")]
pub mod group_invariance_probe;

#[cfg(feature = "latent_trajectory_geometry")]
pub mod latent_trajectory_geometry;

#[cfg(feature = "swe_trajectory_freeze")]
pub mod swe_trajectory_freeze;

#[cfg(feature = "diagnostics")]
pub mod latent_confounder_audit;

#[cfg(feature = "leakage_probe")]
pub mod leakage_probe;

#[cfg(feature = "diagnostics")]
pub mod nuisance_fraction;

#[cfg(feature = "diagnostics")]
pub mod interpolation_geometry;

pub mod viable_manifold_graph;

#[cfg(feature = "certified_frontier")]
pub mod certified_frontier;

#[cfg(feature = "set_admission")]
pub mod set_admission;

#[cfg(feature = "set_admission")]
pub mod set_admission_freeze;

#[cfg(feature = "attention_memory")]
pub mod kv_eviction;

#[cfg(feature = "canvas_schema")]
pub mod canvas;

#[cfg(feature = "zone_affective_manifold")]
pub mod zone_manifold;

#[cfg(feature = "zone_density_routing")]
pub mod zone_density;

pub mod ac_prefix;

#[cfg(feature = "causal_head_importance")]
pub mod causal_head_importance;

pub mod causal_id;
#[cfg(feature = "spectral_pruner")]
pub use irrep_pruner::{
    IrrepPruner, IrrepPrunerConfig, irrep_pruner_from_config, spectral_flatness,
};
pub use subspace_phase_gate::{
    IntrinsicDimMethod, JacobianSvdScratch, SvdResult, SvdResultScratch, SvdScratch,
    estimate_intrinsic_dim, jacobian_svd_at, jacobian_svd_at_into, numerical_rank,
    participation_ratio, phase_transition_gate, thin_svd, thin_svd_into,
};

#[cfg(feature = "diagnostics")]
pub use group_invariance_probe::{
    GroupAction, Matrix, SubgroupClass, SubgroupReport, classify_subgroup, classify_subgroup_with,
    commutant_basis, commutant_binary_association, commutant_of_matrices, commutant_shift,
    discover_subgroup, discover_subgroup_into, invariance_score, score_concentration,
    score_variance,
};

#[cfg(feature = "causal_head_importance")]
pub use causal_head_importance::{
    ScaleNormalizedFusion, SpanLogitDiffReadout, direct_effect_importance,
    fuse_across_capabilities, indirect_effect_importance, partition_by_causal_score,
    per_capability_score,
};

#[cfg(feature = "causal_head_importance")]
pub use causal_head_importance::{adaptive_partition, suspect_indices};

#[cfg(feature = "causal_head_importance")]
pub mod cross_stage_relocation;
#[cfg(feature = "causal_head_importance")]
pub use cross_stage_relocation::{
    ClusterClass, PermeationMap, RelocateOp, RelocatePair, RelocatingForward, permeation_scan_into,
    permeation_scan_square_into,
};

#[cfg(feature = "latent_trajectory_geometry")]
pub use latent_trajectory_geometry::{
    BifurcationResult, LatentTrajectoryGeometry, bifurcation_ratio, fast_acos, from_states,
    from_states_into,
};

#[cfg(feature = "swe_trajectory_freeze")]
pub use swe_trajectory_freeze::{
    FrozenAttempt, FrozenValueAttempt, GeometrySummaryEncoder, SWTF_MAGIC, SWTF_VERSION,
    StateMagnitudeEncoder, SweTrajectoryFreezer, TrajectoryFreezeEnvelope, derive_directions,
    derive_directions_and_centroid,
};

#[cfg(feature = "diagnostics")]
pub use latent_confounder_audit::{AuditScratch, LatentConfounderAudit, audit_confounders};

#[cfg(feature = "diagnostics")]
pub use nuisance_fraction::{
    RHO_CONVENTION, RhoError, RhoReport, RhoScratch, alignment_floor, rho_fraction,
};

#[cfg(feature = "diagnostics")]
pub use interpolation_geometry::{
    EuclideanLatentSpace, FixtureRng, GaussianMixtureSpace, ImauveScore, InterventionReport,
    LatentSpace, imauve_score, intervention_battery,
};

pub use viable_manifold_graph::{
    ClosurePredicate, GraphBuildConfig, SafeManifoldGraph, ViabilityPredicate, VolumeFieldConfig,
    build_safe_manifold_graph, manifold_curiosity_walk, manifold_geodesic, manifold_random_walk,
    pullback_volume,
};

#[cfg(feature = "certified_frontier")]
pub use certified_frontier::{
    CertifiedFrontier, DilationFeasibility, DualPosteriorBuffer, FrontierCell, FrontierConfig,
    LinearPosterior, PosteriorBuffer, SIGMOID_LIPSCHITZ, SPHERE_EXCLUSION_MAX_CENTERS,
    SphereExclusion, advance_horizon, beta_mean_variance, beta_union_bound, confidence_schedule,
    cp_upper, laurent_massart_radius, linear_information_gain, prefer_dual, should_advance,
    sphere_exclusion_coverage, spherical_cap_bound, vendi_diversity,
};

#[cfg(feature = "certified_frontier")]
pub use certified_frontier::{CertifiedManifoldGraph, certified_manifold_graph};

pub use ac_prefix::{AcPrefix, AcPrefixMask};

pub use ac_prefix::{
    keyed_gumbel_max_sample, keyed_gumbel_max_sample_masked, keyed_gumbel_max_sample_truncated,
    keyed_gumbel_noise, keyed_posterior_gumbel_noise, truncation_keep_mask,
};

#[cfg(feature = "flow_field_nav")]
pub mod flow;
#[cfg(feature = "flow_field_nav")]
pub use flow::{
    FlowField, FlowFieldCache, FlowFieldConfig, LeoPotentialGrid, blend_steering, fft_smooth,
    fft_smooth_into, flow_steering, inflate_obstacles, should_use_flow_field,
};

pub mod spectral;
pub use spectral::continuation::{
    FcConfig, FcScratch, FourierContinuationError, MAX_POLY_ORDER, fourier_continue,
    fourier_continue_into,
};
#[cfg(feature = "spectral_differentiation")]
pub use spectral::differentiation::{
    MAX_ORDER, SpecDiffConfig, SpecDiffError, SpecDiffScratch, spectral_differentiate,
    spectral_differentiate_into,
};

#[cfg(feature = "merkle_octree")]
pub mod merkle;
#[cfg(feature = "merkle_octree")]
pub use merkle::{
    HASH_SIZE, MERKLE_OCTREE_DEPTH, MERKLE_OCTREE_INTERNAL, MERKLE_OCTREE_LEAVES,
    MERKLE_OCTREE_NODES, MerkleOctree, MerkleProof,
};

#[cfg(feature = "merkle_octree")]
pub mod curator;
#[cfg(feature = "merkle_octree")]
pub use curator::{
    CuratorArm, CuratorBandit, CuratorVerdict, FrozenTarget, MerkleEnvelope, MerkleFrozenStore,
    verification_weight,
};

#[cfg(feature = "rtdc")]
pub mod rtdc;
#[cfg(feature = "rtdc")]
pub use rtdc::{
    DepthSelector, DepthTieredMerkleOctree, DepthTieredRoots, DeterministicLeafEncode, RtdcError,
    RtdcProof,
};
#[cfg(feature = "rtdc")]
pub use rtdc::{RTDC_SUBTREE_DEFAULT_K, SubtreeProof, min_k_for_95pct_confidence};

// GPart isometric partition adapter — replaces LoRA's bilinear BA with single isometric Pθ_d (Plan 257).
#[cfg(feature = "gpart_adapter")]
pub use types::{GPART_MAGIC, GPART_VERSION, GpartAdapter, GpartPair, GpartPrepared};

#[cfg(feature = "dendritic_gate")]
pub mod dendritic_gate;
#[cfg(feature = "dendritic_gate")]
pub use dendritic_gate::{DendriticGate, dendritic_sigmoid};
#[cfg(feature = "dendritic_gate")]
pub use simd::{coincidence_score, entropy_f32};

#[cfg(feature = "compression_drafter")]
pub mod compression_drafter;
#[cfg(feature = "compression_drafter")]
pub use compression_drafter::{CompressionDrafter, Lz4FlexDrafter};

#[cfg(feature = "formats_weights")]
pub mod babel_codec;
#[cfg(feature = "formats_weights")]
pub use babel_codec::{
    BabelCodec, BabelCommitment, BabelPair, CompressedLatent, FixedRuleTextCodec,
    SigmoidLatentCodec,
};

#[cfg(feature = "analytic_lattice")]
pub mod analytic_lattice;

#[cfg(feature = "attention_memory")]
pub mod lattice_memory;
#[cfg(feature = "analytic_lattice")]
pub use analytic_lattice::{
    ChainError, ComposerCtx, LatticeVector, PlasmaDraft, RederiveOp, TransportOperator,
    apply_operator_into, audit::AuditReport, audit::spectral_audit, batch_compose_chain,
    batch_compose_chain_into, compose_chain, compose_chain_into, decoder::direction_vector_decode,
    decoder::direction_vector_decode_into, decoder::direction_vector_decode_slice,
};

pub mod funcattn;
pub use funcattn::{
    FuncAttnBasis, FuncAttnConfig, FuncAttnError, FuncAttnScratch, compute_basis_into,
    funcattn_forward, pre_rotate_basis_weights_into, solve_convex_combo_dual,
};

pub use funcattn::{make_dct_log_basis, make_haar_packet_basis};

#[cfg(feature = "functional_substitution_gate")]
pub mod functional_substitution;
#[cfg(feature = "functional_substitution_gate")]
pub use functional_substitution::{HeadSubstitutionGate, iou, worst_case_behavior_delta};

pub mod cross_resolution;
pub use cross_resolution::{
    CrossResScratch, CrossResolutionBases, CrossResolutionError, project_to_spectral_into,
    reconstruct_from_spectral_into, transport_cross_domain_cross_resolution_into,
    transport_cross_resolution, transport_cross_resolution_into,
};

pub mod latent_steering;
pub use latent_steering::{
    BELIEF_AROUSAL, BELIEF_CALM, BELIEF_DESPERATION, BELIEF_DIM, BELIEF_FEAR, BELIEF_VALENCE,
    FieldSupport, LatentField, LatentSteeringError, LatentSteeringVector, apply_field_to_crowd,
    apply_latent_steering, apply_latent_steering_weighted, kernel_weight,
};

pub mod subspace_steering;
pub use subspace_steering::{
    SubspaceSteeringError, SubspaceSteeringField, apply_subspace_steering, block_energy,
    compute_block_commitment, walk_manifold,
};

pub mod region_subspace;
pub use region_subspace::{
    RegionDecomposition, RegionSubspaceError, RegionSubspaceField, compute_field_commitment,
    reconstruct,
};

pub mod phase_rotation;
pub use phase_rotation::{
    PhaseRotationError, PhaseRotationGate, PhaseRotationScratch, compute_phase_from_projection,
    compute_phase_per_channel_into, phase_rotation_gate_into,
};

pub mod grapem;
pub use grapem::{GrapemError, Rank2Plane, grapem_apply_into};

pub mod position_group_action;
pub use position_group_action::{
    AlibiAction, FoxAction, GrapeMAction, NopeAction, PositionGroupAction, RopeAction, WallAction,
};

pub mod rotary_value_embedding;

#[cfg(feature = "attention_memory")]
pub mod grape_ap;
#[cfg(feature = "attention_memory")]
pub use grape_ap::{GrapeApError, GrapeApGate, RotationSchedule, log_sigmoid};

pub mod grape_joint_lift;
pub use grape_joint_lift::{GrapeJointLift, JointLiftError, softplus};

pub mod spherical_steering;
pub use spherical_steering::{
    SlerpError, SlerpScratch, slerp_steering_into, spherical_steering_into, vmf_confidence_gate,
};

#[cfg(feature = "sphere_sampling")]
pub mod sphere_sampling;
#[cfg(feature = "sphere_sampling")]
pub use sphere_sampling::{
    COT_FLOOR, EXP_MAP_FLOOR, SphereError, TRANSPORT_FLOOR, jacobian_logdet_cot_correction,
    parallel_transport_householder_into, sphere_exp_map_into,
};

pub mod mag;
pub use mag::{
    DataSet, MagDirection, MagError, MagOperator, RankEntry, TransferMetric, apply_operator,
    calibrate_alpha, mine_contrast_direction, mine_direction, rank_candidates,
    reconstruction_error, transfer_score,
};

#[cfg(feature = "chunked_content_store")]
pub mod content_store;
#[cfg(feature = "chunked_content_store")]
pub use content_store::{
    BlobId, ChunkFetcher, ChunkRange, ChunkedContentStore, ChunkerConfig, ChunkingStrategy,
    FastCdcChunker, FixedSizeChunker, InMemoryChunkedStore, MerkleProof as BinaryMerkleProof,
    StoreStats, build_binary_merkle_proof, build_binary_merkle_root, verify_binary_merkle_proof,
};

#[cfg(feature = "closure_instrument")]
pub mod closure;
#[cfg(feature = "closure_instrument")]
pub use closure::{
    OperatorKind, PrimitiveKind, PrimitiveTransitionGraph, PtgEdge, PtgNode,
    admit::{GateResult, MotifAdmitter, RejectionReason},
    bridge::{
        DEFAULT_MOTIF_DIRS, MotifDirections, motif_embedding_to_tar_score, ptg_to_motif_embedding,
    },
    commitment, deserialize_postcard,
    metrics::{CdgScore, PriScores, compute_cdg, compute_pri, compute_tar_score, motif_multiset},
    mining::{SleepCycleClosureReport, fold_cdg_at_sleep_cycle, mine_motifs_at_sleep_cycle},
    motif::{
        FixedU32Set, MAX_MOTIF_EDGES, MAX_MOTIF_NODES, Motif, MotifMiner, RING_BUFFER_K,
        enumerate_subgraph_hashes,
    },
    serialize_postcard,
    trace::{DEFAULT_TRACE_CAPACITY, NodeId, PtgRecorder},
};

#[cfg(feature = "ptg_functor_edges")]
pub use closure::{FunctorEdgeParams, FunctorPtg, apply_functor_edge_into, functor_edge_gate};

pub mod data_probe;
#[cfg(feature = "sink_aware_attn")]
pub use data_probe::{
    CachedSinkClassification, SinkAwarePolicy, SinkClassifierConfig, SinkDiagnostic, SinkKind,
    StableRankScratch, apply_dual_policy_gate, apply_dual_policy_gate_cached,
    apply_dual_policy_gate_cached_flat, apply_dual_policy_gate_flat, classify_all_sinks,
    classify_all_sinks_flat, classify_sink_at, classify_sink_at_flat, stable_rank_update_into,
    stable_rank_update_into_flat,
};

#[cfg(feature = "gaussianity_probe")]
pub mod mi;

#[cfg(feature = "ict_branching")]
pub mod ict;
#[cfg(feature = "ict_branching")]
pub use ict::{
    AcceptanceForecastH2, BranchingDetector, BranchingReport, branching_point_mask,
    branching_point_mask_into, collision_purity, collision_purity_into, is_critical_branching,
    js_divergence, js_divergence_batch, renyi_h2, shannon_h1,
};

#[cfg(feature = "induced_cwm")]
pub mod induced_cwm;
#[cfg(feature = "induced_cwm")]
pub use induced_cwm::{
    BeliefInferenceFn, CwmCommitment, InducedCwmKernel, TransitionTestFailure, TransitionUnitTest,
    make_transition_tests_from_trajectory, verify_transition,
};

#[cfg(feature = "induced_cwm")]
pub use induced_cwm::{InformationSet, NodeStats, ismcts_search_with_inference};

#[cfg(feature = "planning")]
pub mod bisimulation;
#[cfg(feature = "planning")]
pub use bisimulation::{
    BisimulationQuotient, OperatorDef, OperatorLabel, OperatorSchema, Plan, QuotientEdge,
    StateClassId, StateId, Transition, TransitionGraph, TransitionGraphBuilder, partition_refine,
    plan as bisimulation_plan,
};

#[cfg(feature = "planning")]
pub use bisimulation::consistency::{
    ApplicationOutcome, ConsistencyGateConfig, ConsistencyRegime, ConsistencyReport,
    PromotionVerdict, promotion_verdict, rule_consistency,
};

#[cfg(feature = "occupancy_ratio")]
pub mod occupancy;

// personality_composition — Personality-Weighted Layer Composition (Plan 297, Research 276; DEFAULT-ON per Plan 297 Phase 4);
// substrate in the katgpt-personality crate (Issue 007 Phase E Tier 2 #5); re-exported here for backwards compatibility.
#[cfg(feature = "personality_composition")]
pub use katgpt_personality as personality_composition;
#[cfg(feature = "personality_composition")]
pub use personality_composition::{
    ArchetypeLabel, EntityCognitionComposition, LayerDirectionSource, PersonalityConfig,
    PersonalitySnapshot, PersonalityWeightedComposition, sigmoid as personality_sigmoid,
    sigmoid_into as personality_sigmoid_into,
};

#[cfg(feature = "committed_field_blend")]
pub mod committed_field_blend;
#[cfg(feature = "committed_field_blend")]
pub use committed_field_blend::{ArchetypeFieldSource, CommittedFieldBlend, TriArchetypeBlend};

#[cfg(feature = "jsd_topk")]
pub mod jsd_topk;

#[cfg(feature = "meld")]
pub mod meld;
#[cfg(feature = "meld")]
pub use meld::{MeldCompose, MeldLaw};

#[cfg(feature = "committed_field_blend")]
pub mod variable_rank_domain_expert;

#[cfg(feature = "engram")]
pub mod engram;
#[cfg(feature = "engram")]
pub use engram::{
    CacheResult, CacheTier, ColdFetcher, EngramConfig, EngramHash, EngramHotSwap, EngramTable,
    EngramTableBuilder, EngramTableId, HashHead, IDENTITY_KERNEL, InMemoryEngramTable, K_MAX,
    SigmoidFusionConfig, StagingEngramTable, StagingError, SurjectiveMap, SurjectiveMapLoadError,
    TokenId, TokenizerSpec, ZipfianCacheHierarchy, ZipfianStats, ZipfianStatsSnapshot,
    build_merkle_root, build_surjective_map, compress_token, conv_causal_dyn_into,
    conv_causal_into, fuse_into_hidden_state, multi_head_hash, rmsnorm_into, sigmoid_fuse_into,
    sigmoid_fuse_multi_branch_into, try_compress_token,
};

#[cfg(feature = "engram")]
pub use engram::{
    CreditAssignment, PrivilegeConfig, PrivilegeLedger, PrivilegeTrace,
    fuse_into_hidden_state_privileged, sigmoid_fuse_scaled_into,
};

pub mod product_key_memory;
pub use product_key_memory::{
    D_K_FLOOR, PkEntry, PkQuery, PkmScratch, ProductKeyMemory, SQRT_N_FLOOR, ScoreFn, score_dot,
    score_idw,
};

// Shared tabular-kernel helpers (one-hot fast path + SIMD row dot) —
// hoisted verbatim from mop::solve (Plan 573) so hmm_control (Plan 590)
// consumes the same bit-identity-hardened primitives without implying the
// mop feature. Compiled only when a consumer feature is on (a bare
// --no-default-features build must not see dead_code).
pub(crate) mod tabular_kernel;

#[cfg(feature = "cgsp")]
pub mod mop;
#[cfg(feature = "cgsp")]
pub use mop::{MopConfig, MopConfigError, MopScratch, MopSolution, MopSolver};

pub mod hmm_control;
pub use hmm_control::{HmmControlSolver, HmmInputError, HmmSolution};

#[cfg(feature = "latent_geometry")]
pub mod gw_alignment;
#[cfg(feature = "latent_geometry")]
pub use gw_alignment::{
    GW_ITERS, GW_MAX, GW_SCORE_BETA, GW_TAIL_PASSES, GwError, GwScratch, gw_coupling,
    score_from_loss,
};

pub use product_key_memory::FrozenProductKeyMemory;

pub use product_key_memory::PkmEpisodicStore;

#[cfg(feature = "gain_cost_halt")]
pub mod gain_cost_halt;
#[cfg(feature = "gain_cost_halt")]
pub use gain_cost_halt::{
    GainCostLoopHalter, HaltDecision, HaltReason, angular_change, hidden_erank, step_size,
};

#[cfg(feature = "qrr_convergence")]
pub mod qrr_convergence;
#[cfg(feature = "qrr_convergence")]
pub use qrr_convergence::{
    AlphaReplayVerdict, CacheRefusal, CacheVerdict, EnergySplit, ModeEstimate, ModeFitter,
    ModeKind, OscillationVerdict, R1Certificate, SylvesterBlocks, alpha_replay_check, energy_split,
    replay_probe_state, settling_steps, solve_sylvester, tolerance_for_budget,
};

#[cfg(feature = "gain_cost_halt")]
pub mod saddle_escape;

#[cfg(feature = "gain_cost_halt")]
pub use saddle_escape::{
    FlipDetector, HaltOutcome, SaddleEscapeGate, TrapConfig, TrapObservables, apply_kick,
};

#[cfg(feature = "guided_width_rollouts")]
pub mod guided_width;

#[cfg(feature = "decoding")]
pub mod marginal_rewind;
#[cfg(feature = "decoding")]
pub use marginal_rewind::{RewindPlan, gamma_dial_plan, rewind_into, rewind_plan};

#[cfg(feature = "metabolic_gate")]
pub mod metabolic_gate;
#[cfg(feature = "metabolic_gate")]
pub use metabolic_gate::{
    MetabolicGate, defector_starves, execution_share, metabolic_drag_threshold, steal_lossy,
};

#[cfg(feature = "ict_branching")]
pub mod structural_cot_halt;
#[cfg(feature = "ict_branching")]
pub use structural_cot_halt::{
    BacktrackRevisitHalt, ClassifiedPattern, HaltPolicy, HaltVote, Pattern, SelfLoopHalt,
    StructuralHaltDecision, StructuralHaltReason, StructuralTraceMonitor, StructuralTransition,
    compose_votes, normalized_answer_hash,
};

#[cfg(feature = "compute_control")]
pub mod convergence_cadence;
#[cfg(feature = "compute_control")]
pub use convergence_cadence::{CadenceConfig, CadenceVerdict, ConvergenceCadence};

#[cfg(feature = "compute_control")]
pub mod loop_depth_probe;

#[cfg(feature = "compute_control")]
pub mod loop_acceptance_census;

pub mod loop_alignment_probe;

/// Issue 1277 — the shaping-monitorability audit (the L1→L4 refit ladder +
/// the degree-2 companion arm over activation captures × fitted probes;
/// Research 714 §1.4–1.5). Report-only, offline; riir-train Plan 763's
/// `shaping_monitor.rs` is its training-side invocation. Unarmed builds
/// compile the lane to nothing (G3).
#[cfg(feature = "shaping_monitor")]
pub mod shaping_monitor;

/// Issue 1288 — the Fisher-Rao sqrt-bridge for categorical beliefs + the
/// self-normalized vMF log-ratio readout (Research 723 / Sphere-WM; the
/// bounded-contamination hardening of the promoted additive belief kernel
/// against stuck-sensor manufactured certainty). Zero-dep, zero-alloc,
/// Issue-940 deterministic folds; unarmed builds compile the lane to
/// nothing (G3).
#[cfg(feature = "fisher_rao_bridge")]
pub mod fisher_rao;

#[cfg(feature = "diagnostics")]
pub mod regime_probe;
#[cfg(feature = "diagnostics")]
pub use regime_probe::{
    BasinReport, BasinScratch, EntropyGapReport, FrozenRenovator, basin_probe, basin_probe_into,
    basin_radius_bound, basin_radius_from_kappa, conditional_entropies_into,
    conditional_entropy_nats, entropy_gap, entropy_gap_into, gamma_capacity, kappa_max,
    kappa_max_bisection, mean_conditional_entropy, phi_cdf, phi_pdf,
};

pub mod set_attention;
pub use set_attention::{
    SetAttentionConfig, SetAttentionError, identity, identity_into, identity_projection,
    identity_projection_into, set_sigmoid_attention_into, set_sigmoid_attention_wide_into,
};
pub use set_attention::{clr_reliability_scores, clr_weighted_set_attention_into};

pub mod set_refine;
pub use set_refine::{
    SetRefineConfig, SetRefineError, SetRefineScratch, gate_weight, refine_state_into,
};

// depth_invariance — chain-depth classifier + MagnitudeReg (Plan 306, Research 286, arXiv:2605.09992; DEFAULT-ON
// per Plan 306 T7.4). Spun out to the `katgpt-types` crate; re-exported here for backwards compatibility.
#[cfg(feature = "depth_invariance")]
pub use katgpt_types::depth_invariance;
#[cfg(feature = "depth_invariance")]
pub use katgpt_types::depth_invariance::{
    DepthInvarianceConfig, DepthInvarianceDiagnostic, DepthInvarianceKind, MagnitudeRegularization,
    Scratch, apply_magnitude_regularization, classify_chain, classify_chain_batched,
};

pub mod linalg;

// Unweighted (x, y) line fit with typed refusal. Pure arithmetic, no deps, no
// feature gate; consumed by tests/benches here and by riir-train-engine.
pub mod ols;

pub mod karc;
pub use karc::{
    BSplineBasis, ChebyshevBasis, DelayRing, FitError, FourierBasis, KarcBasis, KarcForecaster,
    KarcScratch, LowRankFitScratch, chunked_gram_into, feature_expand, feature_expand_higher_order,
    forecast_low_rank_apply, higher_order_feature_count, low_rank_fit, low_rank_fit_warm_start,
};

#[cfg(feature = "estimators")]
pub use karc::regime_gate::{KarcRegime, KarcRegimeGate, RegimeVerdict};

#[cfg(feature = "karc_conditioned_readout")]
pub use karc::conditioned::{
    BankFitScratch, ConditionedCorrection, GateConfig, KarcConditionedReadout,
    archetype_direction_into, fit_correction_into,
};

pub use karc::batched::{KarcBatchForecaster, karc_batched_matvec_into};

pub use karc::lod_tier::{KarcLodTier, is_identity_projection, project_wout_lod_into};

pub mod karc_dp;
pub use karc_dp::{KarcDpNoiseConfig, apply_dp_noise_to_wout};

#[cfg(feature = "latent_geometry")]
pub mod lif_graph;

#[cfg(feature = "estimators")]
pub mod mb_value;

pub mod hope;

pub mod hebbian_kernel_memory;

#[cfg(feature = "spectral_pencil")]
pub mod spectral_pencil;

#[cfg(feature = "spectral_pencil")]
pub mod orthogonal_factorization;

#[cfg(feature = "cp_hopfield")]
pub mod cp_hopfield;

#[cfg(feature = "transformer_inversion")]
pub mod inversion;
#[cfg(feature = "grad_policy")]
pub use inversion::InversionGradient;
#[cfg(feature = "transformer_inversion")]
pub use inversion::{
    AcceptanceRegion, InversionConfig, InversionError, InversionForward, InversionPolicy,
    InversionResult, ObservedStates, RandomPolicy, accept_observation, accept_observation_into,
    invert_sequence, invert_sequence_into,
};

#[cfg(feature = "planning")]
pub mod similarity_inference;
#[cfg(feature = "planning")]
pub use similarity_inference::{
    JointActionHistory, PayoffMatrix, SimilarityError, SimilarityPosterior, canonical_pd,
    embedded_best_response, embedded_best_response_into,
};

#[cfg(feature = "arg_protocol")]
pub mod arg;
#[cfg(feature = "arg_protocol")]
pub use arg::{
    AccessScope, CandidateIntent, CandidateKind, CompareFn, CompareResult,
    DEFAULT_AUTO_COMMIT_THRESHOLD, Evidence, EvidenceId, GainComponents, InfoKey,
    InfoOutcomeStatus, InfoRegistry, InfoType, InfoUnit, LabelId, LabelSet, LabelSignature,
    LifecycleState, MatchResult, MatchScratch, OfflineCandidateScorer, PayloadHash,
    PayloadHashCompare, PolicyConstraints, PolicyDecision, PolicyEnvelope, PolicyState, Provenance,
    RedirectTable, ResponseMode, ScoredCandidate, ShouldProceed, TaxonomyKind, TaxonomyNode,
    TaxonomyValidator, TypedOfflineCandidate, ValidationError, ValidationResult, ValidationScratch,
};

pub mod branching;
pub use branching::{
    AssignError, AssignResult, BranchBank, BranchId, BranchLifecycle, BranchRouter, BranchStats,
    BudgetCompiler, CognitiveBranch, CompiledContext, CompiledItem,
    DEFAULT_ASSIGN_MAX_INTERFERENCE, DEFAULT_BUDGET_BYTES, DEFAULT_MAX_BRANCHES,
    DEFAULT_ORTHOGONAL_EPSILON, DEFAULT_PROJECTION_DIM, DEFAULT_QUARANTINE_CENTROID_THRESH,
    DEFAULT_TAU_CURIOSITY, DEFAULT_TAU_JACCARD, DEFAULT_TAU_SNAP, DEFAULT_TAU_WRITE, EpisodicEntry,
    FailureEntry, NonInterferenceProjection, PriorityTier, ProceduralRule, RetrievedMaterials,
    RouteMode, RouteResult, VerifierGate, WriteDecision, max_orthogonal_branches,
};

pub mod branch_routing;
pub use branch_routing::{
    ColliderRouterAdapter, DotProductRouter, PostCandidateRouter, PreservationScorer,
};

// sleep_time — Sleep-Time Query Anticipator (Plan 334, Research 318, arXiv:2504.13171; opt-in until the Plan
// 341 GOAT clears on a real game corpus). Substrate in the katgpt-sleep crate (Issue 007 Phase E Tier 2 #6); re-exported for back-compat.
#[cfg(feature = "sleep_time_anticipation")]
pub use katgpt_sleep as sleep_time;
#[cfg(feature = "sleep_time_anticipation")]
pub use sleep_time::{
    AmortizationCostModel, AnticipatedQueryDir, AnticipatedQuerySet, AnticipatedSlot,
    ConsumeMatchMode, DEFAULT_LATENCY_PREMIUM, DotPredictabilityScorer, IdentityFunctorOp,
    PredictabilityScorer, SLEEP_TIME_DEFAULT_K, SleepTimeAnticipator, SleepTimeComputeOp,
    SleepTimeScratch, commit_direction, consume, consume_gate, consume_gate_with_match_mode,
    consume_with_match_mode,
};

#[cfg(feature = "diagnostics")]
pub mod paired_loss;
#[cfg(feature = "diagnostics")]
pub use paired_loss::{
    ClassGapReport, ClassGapRow, ClassSizeBound, CopyNGramTagger, FilterKind, FilterScratch,
    PairedLossGap, TokenClass, TokenTagger,
};

// The mod gate is EITHER child feature (Plan 634 T1.1's `diffusion_diversity`
// was added under a `temp_loss_fingerprint`-only gate — a consumer enabling
// only `diffusion_diversity` failed to compile, found by the reflex Issue-115
// consumer lane 2026-11-10; the temp rows keep their own narrower gates).
pub mod diversity;
pub use diversity::temp::{
    LossKernel, blake3_noise_fill, extrapolated_snapshot_schedule, lipschitz_gradient_bound,
    pairwise_bound, perturbed_loss_vector, select_diverse_subset, select_diverse_subset_in_place,
};

pub use diversity::temp::extrapolated_snapshot_schedule_qmc;

#[cfg(feature = "diffusion_diversity")]
pub use diversity::diffusion::{
    DiffusionEmbedding, LocalScratch, SPECTRAL_N_CAP, SimGraph, diffusion_similarity_local,
    neighbor_diversity_pick,
};

pub mod manifold_bandit;

pub mod mean_field;
pub use mean_field::{
    DEFAULT_CLASSIFIER, HopfParams, MeanFieldOverlap, Regime, RegimeClassifier, hopf_boundary,
    static_boundary,
};

#[cfg(feature = "factorized_action")]
pub mod factorized_action;
#[cfg(feature = "factorized_action")]
pub use factorized_action::{
    AggregatorType, EffectCodebook, FactorizedActionLatent, FilmProjectionBank, MAX_K, MAX_PATCHES,
    TransitionFactors, aggregate_action_latent_into, factor_token_into, finalize_factors,
    fit_codebook_kmeans_into, motion_input_velocity_into, patchify_1d, relevance_score,
};

#[cfg(feature = "direction_bank_audit")]
pub mod ooo_audit;
#[cfg(feature = "direction_bank_audit")]
pub use ooo_audit::{
    AuditScratch as OooAuditScratch, BankAudit, CurationResult, OooAuditConfig, audit_bank_into,
    cross_ooo, exemplar_rbf_sim_into, greedy_curate, ooo_score, select_meis_into,
};

pub mod velocity_field_ensemble;
pub use velocity_field_ensemble::{
    ClosureField, EnsembleFitScratch, Schedule, VelocityField, VelocityFieldEnsemble,
    accumulate_pair_into, stochastic_interpolant_step_into,
};

pub mod velocity_field_disagreement;
pub use velocity_field_disagreement::{VfdScore, VfdScratch, VfdVarianceSignal, vfd_score_into};

pub mod welford;
pub use welford::WelfordVariance;

#[cfg(feature = "estimators")]
pub mod perturbation_ensemble;

// ── Phase 10 absorption (Proposal 003, 2026-07-04): modules moved from katgpt-rs/src/.
// Always-on (no feature gate):
#[cfg(any(debug_assertions, feature = "alloc_tracking"))]
pub mod alloc;
pub mod cumprodsum; // Cumprodsum primitive (Plan 263) — always-on
pub mod trigger_gate; // Compute-tier trigger gate — always-on
// ── Phase 12 absorption (Proposal 003, 2026-07-04): more modules moved from katgpt-rs/src/.
// Feature-gated (mirror root feature names):
#[cfg(feature = "critical_interval_gate")]
pub mod dllm_solver; // Discrete Critical Interval Solver Switching (Plan 222)

#[cfg(feature = "decoding")]
pub mod dllm;

#[cfg(feature = "decoding")]
pub mod entropy_bounded_commit;

#[cfg(feature = "decoding")]
pub mod anchor_score;

#[cfg(feature = "decoding")]
pub use ugc_schedule::CertifiedSpineView;

#[cfg(feature = "decoding")]
pub use set_diffusion_schedule::{
    ORDER_STATS_TO_W_TABLE, confidence_threshold_eligible, inverse_lambda_slot_counts,
    predict_w_from_order_stats, predict_w_residual,
};
#[cfg(feature = "modality_pruned_load")]
pub mod pipeline_pruner; // Pipeline Pruner — modality-aware inference pipeline selection (Plan 227 Phase 3)
// ── Phase 12 T4.3: folder moves from katgpt-rs/src/.
#[cfg(feature = "breakeven_routing")]
pub mod breakeven;
#[cfg(feature = "closed_unit_compaction")]
pub mod compaction; // Closed-Unit Compaction Gate — CUCG (Plan 333)
#[cfg(feature = "latent_geometry")]
pub mod cubical_nerve; // CubicalNerve CAT(0) cubical complexes (Plan 252 Phase 3)
#[cfg(feature = "mux_latent_context")]
pub mod mux_latent; // MUX-Latent Context Compression (Research 211, Plan 238) // Breakeven complexity cost-aware routing (Plan 250)
// Feature-gated (mirror root feature names):
pub mod cce;
pub mod llmexec_guard;
#[cfg(feature = "formats_weights")]
pub mod memory_soup_lora;
#[cfg(feature = "decoding")]
pub mod mux_demux;
pub mod salience;
pub use salience::{
    DelegateToken, FoldbackTarget, SalienceDecision, SalienceTriGate, SilenceToken,
};
#[cfg(feature = "channel_simd_align")]
pub mod channel_simd;

#[cfg(feature = "attention_memory")]
pub mod bf16_convert;
#[cfg(feature = "planning")]
pub mod skill_opt;
pub mod ssd_block;

#[cfg(feature = "gdn_tree_verify")]
pub mod gdn_tree_verify;

pub mod tilr;
pub use tilr::{
    TilrError, TilrScratch, check_orthonormal, tilr_refine, tilr_refine_apply, tilr_refine_into,
};

pub use tilr::discover_invariant_subspace;

#[cfg(feature = "basis_split")]
pub mod basis_split;
#[cfg(feature = "basis_split")]
pub use basis_split::{
    BasisSplitError, PairDifferenceMoment, SplitReport, UnidentifiedReason, Verdict, Whitening,
    build_zca_whitener, check_rank_gate, held_out_leakage, project_invariant_into, split,
};

#[cfg(feature = "relevance_core")]
pub mod relevance_core;
#[cfg(feature = "relevance_core")]
pub use relevance_core::{
    CoreExtract, CoreScratch, RankRule, RelevanceCoreError, accumulate_sens, core_rank_energy,
    core_subspace_agreement, extract_core_from_matrices,
};
// Issue 1235 row (a): the ACE closed-form steering-strength controller rides
// the ACE family gate (no new feature row — feature_cap ratchet, Plan 635 Q4).
#[cfg(feature = "relevance_core")]
pub mod steer_calibration;
#[cfg(feature = "relevance_core")]
pub use steer_calibration::{SteerCalibConfig, SteerCalibError, SteerDecision, calibrate_strength};

#[cfg(feature = "formats_weights")]
pub mod sst_certified;
#[cfg(feature = "formats_weights")]
pub use sst_certified::{
    SideBasis as SstSideBasis, SstAnatomy, SstAnchor, SstCertificate, SstError as SstCertError,
    SstFactorReport, SstRefusal, SstScratch, TailFactor, compose_tail, compose_tail_into,
    fit_anchor, fit_anchor_into,
};

// Issue 972 — the cross-tail interference instrument (delta-vs-delta
// overlap inside the free tail; report-only, the same sst_project gate).
#[cfg(feature = "formats_weights")]
pub mod sst_cross_tail;
#[cfg(feature = "formats_weights")]
pub use sst_cross_tail::{
    CrossTailReport as SstCrossTailReport, CrossTailScratch, cross_tail_interference,
    cross_tail_interference_into,
};

pub mod manifold_erasure;

#[cfg(feature = "quant_error_lora")]
pub mod quant_error_lora;

#[cfg(feature = "quant_error_lora")]
pub mod closed_form_weight_write;

// Closed-form loop-depth repair (Issue 1248 FP-Solve, promoted by Issue 1260
// for riir-train Issue 713 T3). Opt-in: validated on the hermetic fixture only.
#[cfg(feature = "fp_solve")]
pub mod fp_solve;

// Surgical read-patch artifact class (Issue 996, Research 492) — keyless
// under the `formats_weights` umbrella (the Issue-1222 cap-era ride).
#[cfg(feature = "formats_weights")]
pub mod surgical_read_patch;

// Issue 980 — WeightEditOverlay (Research 648 modelless half): implies
// gain_cost_halt because the arming condition IS the halter's obstacle
// telemetry (HaltReason::Oscillation rate).
// Research 649 — the probe-authored derivation lane (fn-grammar +
// params-vocab) FOLDED into this module 2026-11-06: its own pre-registered
// demotion law fired (the twinarm consumer PoC's G1 value claim failed —
// riir-instinct record 0064). The probe-parse machinery + its PoC battery
// stay as the submodule `weight_edit_overlay::probe_circuit_grammar`
// (attribution record, no separate feature).
#[cfg(feature = "gain_cost_halt")]
pub mod weight_edit_overlay;
#[cfg(feature = "gain_cost_halt")]
pub use weight_edit_overlay::{
    ArmRefusal, ArmVerdict, EditForm, ObstacleArmConfig, ProvenanceTrailer, WeightEditArtifact,
    WeightEditOverlay, WeightEditSpec, arm_from_telemetry, blake3_seed,
    norm_matched_random_direction, paired_lcb95,
};

// Issue 979 — regret-guard: adversary-aware serving gate (arXiv:2603.28499
// Alg 1 as a runtime latch + the §8 V-drift binary escape). The two legs'
// QBR action distributions are exp-family by theorem (Lem 2.3) — the
// documented softmax exception class; sigmoid on every gate/threshold.
#[cfg(feature = "compute_control")]
pub mod regret_guard;
pub use manifold_erasure::{
    ManceConfig, ManceError, ManceScratch, ManceStepInfo, ManceTangentCache,
    covmatch_second_moment_into, leace_first_moment_into, mance_plus_plus_step_into,
    mance_plus_step_into, manifold_erasure_loop_cached_into, manifold_erasure_loop_into,
    manifold_erasure_step, manifold_erasure_step_cached_into, manifold_erasure_step_into,
};
#[cfg(feature = "compute_control")]
pub use regret_guard::{
    RegretGapConfig, RegretGapGate, RegretGuardError, RegretStep, VDriftConfig, VDriftDetector,
    VDriftStep, suffix_average_pullback,
};

#[cfg(feature = "multi_agent_path")]
pub mod multi_agent_path;

pub mod poincare;
pub use poincare::{
    FitConfig, LATENT_DIM_MAX, PHI_HIDDEN_DEFAULT, PHI_OUT_DEFAULT, PoincareAdapter,
    PoincareFitError, RIDGE_ALPHA_DEFAULT, TARGET_DIM_MAX, accumulate_pinv_into, eval_phi_into,
    fit_poincare_adapter, poincare_multi_step_into, poincare_navigate_into,
};

pub mod phase_separation;
pub use phase_separation::{
    circular_distance, from_latent_projection, from_speeds_and_tick, phase_separation,
    phase_separation_all, phase_separation_sorted,
};

#[cfg(feature = "signed_coupling_dynamics")]
pub mod signed_coupling;
#[cfg(feature = "signed_coupling_dynamics")]
pub use signed_coupling::{
    Couplings, InformedCouplings, PAPER_BETA_MINUS_RANGE, PAPER_BETA_PLUS_RANGE,
    PAPER_BETA_ZERO_RANGE, PAPER_TRUTH_GAP_RANGE, SignedGraph, SignedGraphError,
    SusceptibilityAccumulator, crowd_conviction, net_opinion, sample_states_into,
    signed_coupling_update_informed_into, signed_coupling_update_into,
};

#[cfg(feature = "latent_geometry")]
pub mod qsg_gossip;
#[cfg(feature = "latent_geometry")]
pub use qsg_gossip::{
    MAX_K as QSG_MAX_K,
    // Aliased at the flat re-export only: factorized_action already exports
    // `MAX_K` at the crate root, and the two gated modules collide under
    // --all-features (E0252 at HEAD 98823631 — Plan 589 landing bug,
    // unblocked by Plan 590's all-features gate leg). The module path
    // `qsg_gossip::MAX_K` is unchanged.
    MessageMode,
    QsgConfig,
    QsgError,
    SIMPLEX_EPS,
    UniformStream,
    qsg_blend_listener_into,
    qsg_disagreement_v,
    qsg_draw_categorical,
    qsg_gossip_run_into,
    qsg_gossip_step_into,
    qsg_init_uniform_into,
    qsg_mean_into,
    qsg_polarization_u,
    qsg_sample_message_into,
    qsg_uncertainty,
    uniform_ordered_pair,
};

#[cfg(feature = "formats_weights")]
pub mod rrq_quant;
#[cfg(feature = "formats_weights")]
pub use rrq_quant::{
    BITS_PER_STAGE, CODES_PER_BYTE, DEFAULT_DIRECT_RTN_BITS, DEFAULT_GROUP_SIZE, DEFAULT_N_STAGES,
    KS_FLAG_THRESHOLD, LEVELS_PER_STAGE, PMR_THRESHOLD_2_2, QuantStrategy, RrqStage, RrqWeights,
    peak_to_mean_ratio, select_quant_strategy,
};

#[cfg(feature = "attention_memory")]
pub mod selection_propagation;
#[cfg(feature = "attention_memory")]
pub use selection_propagation::{
    PropagationBlend, PropagationConfig, PropagationOutcome, SelectionPropagationScratch,
    propagate_selection_to_fixpoint_into,
};

#[cfg(feature = "sterling_primitives")]
pub mod sterling;

#[cfg(feature = "recirculation")]
pub mod recirculation;

pub mod contrastive_scope;

#[cfg(feature = "successor_density_critic")]
pub mod successor_density_critic;

#[cfg(feature = "estimators")]
pub mod bounded_target;
#[cfg(feature = "estimators")]
pub mod realization_gap;

#[cfg(feature = "estimators")]
pub mod anchored_reach;
#[cfg(feature = "anti_common_mode")]
pub mod anti_common_mode;

#[cfg(feature = "estimators")]
pub mod compounding;
#[cfg(feature = "estimators")]
pub use compounding::{
    BoundRefusal, ContextKey, CoverageFactor, CtxErr, CtxHist, FoldScratch, StepHist,
    compound_failure_bound, coverage_factor, coverage_factor_with, direct_bound, error_budget,
    first_step_bound, horizon_floor, scratch_capacity_hint, support_gap,
};

pub mod numeric_stability;

pub mod kinematics;

#[cfg(feature = "decoding")]
pub mod stale_residual;

#[cfg(feature = "decoding")]
pub mod cond_audit;

#[cfg(feature = "tpr")]
pub mod tpr;

// special_fn — shared Lanczos ln_gamma substrate (Plan 597 T1.1): the one
// ln_gamma in the crate, consumed by best_belief + bmr + certified_frontier
// (the last since Issue 989's cp_upper export, 2026-11-09). pub(crate),
// gated to its consumer set (2026-09-13): under --no-default-features all
// consumers compile away and the ungated module tripped dead_code — it now
// compiles to nothing with them (the cfg-gated-target discipline, not an
// #[allow(dead_code)] blanket).
pub(crate) mod special_fn;

pub mod slice_tca;

pub mod bmr;

pub mod slt;

#[cfg(feature = "attention_memory")]
pub mod graph_stable_pool;

#[cfg(feature = "compute_control")]
pub mod pool_admission;

// Sigmoid-cut mean budget (Issue 956 T2b's capped-mean bisection lifted to
// the leaf): the deterministic σ-cut count read over a scored pool, with the
// measured pool-spacing normalization. Consumers: katgpt-speculative
// lattice reopen drive, katgpt-forward d2f κ remask arm. Pure arithmetic —
// zero deps beyond fast_sigmoid, no feature gate.
pub mod sigmoid_budget;

#[cfg(feature = "estimators")]
pub mod rate_control;

#[cfg(feature = "escalation_guard")]
pub mod escalation_guard;

#[cfg(feature = "lthash")]
pub mod lthash;

// Test-only `#[global_allocator]` so `alloc::tests::*` pass when running
// `cargo test -p katgpt-core --lib`. Downstream consumers (katgpt-rs root,
// riir-engine, etc.) install their OWN `#[global_allocator]`; this static is
// `cfg(test)` so it does not exist when katgpt-core is consumed as a library
// dep — no double-declare conflict. Mirrors the root crate's
// `static GLOBAL_ALLOC: TrackingAllocator` (src/lib.rs:356).
#[cfg(all(test, any(debug_assertions, feature = "alloc_tracking")))]
#[global_allocator]
static TEST_GLOBAL_ALLOC: alloc::TrackingAllocator = alloc::TrackingAllocator;

#[cfg(feature = "sigmoid_calibration")]
pub mod sigmoid_calibration;

#[cfg(feature = "distance_abstain")]
pub mod distance_abstain;

// Issue 985 — sigmoid-gated query-conditioned fixed-K soft read with
// deterministic slot banks (the Research 656 Memorilla modelless floor;
// opt-in, quality bet under test — NOT a promoted claim).
#[cfg(feature = "attention_memory")]
pub mod slot_bank;

#[cfg(feature = "attention_memory")]
pub mod soft_read;

#[cfg(feature = "factorized_action")]
pub mod gmm_support;

#[cfg(feature = "estimators")]
pub mod dirichlet_dist;

#[cfg(feature = "estimators")]
pub mod grouped_evidence;

pub mod fitted_anchor_table;

#[cfg(feature = "diagnostics")]
pub mod act_channel_moments;

pub mod differential_anchor;

#[cfg(feature = "attention_snr")]
pub mod attention_snr;

#[cfg(feature = "attention_memory")]
pub mod row_logit_floor;

#[cfg(feature = "attention_memory")]
pub mod canonical_context;

pub mod fitted_value_table;

#[cfg(feature = "habituation_filter")]
pub mod habituation_filter;

#[cfg(feature = "compute_control")]
pub mod ladder_gate;

#[cfg(feature = "planning")]
pub mod chance_puct;

#[cfg(feature = "planning")]
pub mod two_fidelity_bai;

#[cfg(feature = "attention_memory")]
pub mod exact_mass_admit;

#[cfg(feature = "attention_memory")]
pub mod log_frontier;

#[cfg(feature = "diagnostics")]
pub mod calibration_staleness;

#[cfg(feature = "legal_token_set")]
pub mod legal_token_set;

#[cfg(feature = "decision_wire")]
pub mod decision_wire;

#[cfg(feature = "extraction_wire")]
pub mod extraction_wire;

#[cfg(feature = "formats_weights")]
pub mod runetrace;

#[cfg(feature = "attention_memory")]
pub mod kv_sink_window;

#[cfg(feature = "attention_memory")]
pub mod coverage_manifest;

#[cfg(feature = "step_noise")]
pub mod step_noise;

#[cfg(feature = "step_noise")]
pub use step_noise::{
    EwmaCom, Remedy, StepNoiseConfig, StepNoiseMonitor, StepNoiseRead, ddr, half_split_dispersion,
    min_ddr_at,
};

// The guided_width interop fn is additionally gated on the substrate it
// derives from (Issue 975: interop, never replacement).
#[cfg(all(feature = "step_noise", feature = "guided_width_rollouts"))]
pub use step_noise::regime_from_stagnation_counter;

// Plan 633 T0 / issue 987 priority-1: the adoption/retention regression
// gate (AGCL form, Research 657 §A5) — opt-in decision machinery beside
// rating/step_noise.
#[cfg(feature = "compute_control")]
pub mod adoption_gate;

#[cfg(feature = "compute_control")]
pub use adoption_gate::{
    AdoptionDecision, AdoptionGate, AdoptionVerdict, DedupRing, OutcomeDigest,
};

// selection hysteresis latch (issue 987 Temporal-MoE lead, Research 657
// §A1) — keep the previous pick unless the challenger clears a sigmoid
// margin; abstain ⇒ reuse. Beside adoption_gate in the 987 decision lane.
#[cfg(feature = "compute_control")]
pub mod pick_latch;

#[cfg(feature = "compute_control")]
pub use pick_latch::{LatchDecision, PickLatch};

// fitted rule-circuit overlay primitive (issue 988, Research 658) —
// reads/rules/writes/switches, all closed-form or authored, nothing
// trained (the Plan 025 deterministic-overlay doctrine's fitted
// instance). Consumes the SHARED leaf ridge solver (linalg — never a
// second factorisation; issue 995 tracks the attn-match dedup).
#[cfg(feature = "grafts")]
pub mod graft;

// Issue 988 T5 — the digest-pinned sidecar envelope + the monotonic
// mount (freeze/thaw envelope law; LoraPair-hot-swap shape).
#[cfg(feature = "grafts")]
pub mod graft_artifact;

#[cfg(feature = "grafts")]
pub use graft::{
    ActivationReader, CellRule, Graft, GraftApplied, GraftError, GraftExample, GraftRead,
    GraftSwitch, GraftTable, GraftWrite, LogitWriter, ReadSegment, WriteEntry, fit_read,
    fit_switch, hex32, mined_table, pack_key,
};

#[cfg(feature = "grafts")]
pub use graft_artifact::{GRAFT_ARTIFACT_FORMAT_VERSION, GraftArtifact, GraftInstall, GraftSlot};
