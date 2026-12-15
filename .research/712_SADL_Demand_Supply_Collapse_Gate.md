# Research 712: SADL — Demand-Supply Geometry of Representation Collapse

> **Source:** "SADL: On the Demand-Supply Geometry of Representation Collapse" — Junhan Sun et al. (ZJU3DV), arXiv:2611.21596, 2026-11-16. Code: github.com/zju3dv/SADL; page: zju3dv.github.io/SADL. (Repo not cloned — math-only distill over the HTML full text; no mining batch, no byte-quote claims.)
> **Date:** 2026-12-15
> **Status:** Active
> **Related Research:** 113 (representation geometry diagnostics), 258 (sink classification), 322 (Report the Floor)
> **Related Plans:** 151 (data_probe geometry), 287 (sink-aware aggregation), 634 (diffusion diversity Div_P^τ)
> **Classification:** Public

---

## TL;DR

JEPAs collapse not because the projector's regularizer is wrong but because the **encoder cannot supply** the variation the regularizer **demands**: from initialization H is dominated by a shared component (~0.01% sample-variation energy), and a BN projector places that direction in its Jacobian's null space so neither task loss nor endpoint regularizer ever acts on it. SADL reads a **demand capacity q** (detached, from the consumer's own state: normalized regularizer satisfaction × attained endpoint spread, geometric mean) and a **supply capacity k = min(excitation, transmission)**, and applies a **one-sided, deficit-proportional correction only while k < q**. Collapse rate 50%→0%, effective rank 3.4–6.4×, prediction error 1/20–1/303; the gate stays stable over 100× its weight where always-on spread pressure fails at both ends.

**Distilled for katgpt-rs (modelless, inference-time):**

1. **Excitation census** — `F_exc(U) = logdet(I + γΣ_U/e_U) / (m_U·log(1+γd_U/m_U))`, `e_U = max(‖U‖²_F/(N·d_U), ε)`, `m_U = min(d_U, N−1)`. ONE calibrated **[0,1]** score that JOINS both failure axes our shipped symptoms carry only separately: shared-mean dominance (the **uncentered**-energy normalization exposes it — `avg_cosine_similarity` sees the same axis as raw-row anisotropy, and `effective_rank`, being centered, is blind to it; MCR²-style coding rate reads a constant rep as positive-rate) and spectral concentration (`effective_rank`'s axis). The delta is **join + calibrate + anchor**, not a new axis: it equals 1 exactly at isotropy-as-rank-permits, and the bounded [0,1] scale is what makes two surfaces (different `d`) comparable — the precondition for any demand/supply coupling. Orthogonally + scale invariant when the floor is inactive. Closed-form, zero training.
2. **Transmission census** — regularized-CCA association `F_tr(H,Z) = Σᵢ log(1+γsᵢ²)/(m·log(1+γ))` over the whitened cross-covariance's canonical correlations; "aligned in 2 of 64 modes" reads low because the denominator counts ALL interface modes. Whether upstream variation actually *reaches* the consumer.
3. **Demand-supply gate law** — demand `q = √(q_reg · q_exc)` read **detached from the consumer's own state** (`q_reg = clip(1 − D(Z)/D(0), 0, 1)` normalized satisfaction + attained spread); supply `k = min(F_exc(H), F_tr(H, sg(Z)))`; act only on deficit, strength ∝ `[log((q+ε)/(k+ε))]₊²`. The paper's Table 3 is the load-bearing measurement for us: the best **constant** threshold ranges **0.5–0.9 across five settings** while the adaptive q matches the best constant everywhere — every one-sided floor/cap we ship as a hand-tuned constant is this pattern.

---

## 1. Paper Core Findings

- **The collapse mechanism is a supply deficit, not a demand error.** At init, sample variation carries ~0.01% of H's energy; after one epoch with an endpoint Demand Regularizer alone it is still 3–5% while Z already carries 30–42%. The BN projector subtracts the batch mean, so the shared direction lies in null(J_P): gradient energy there ~1e-10 (regularizer) and ~1e-9 (task) vs **42–65% for the supply term**. erank(H) sits at 15–17, mean sample cosine ~0.96 — the encoder never has to spread because nothing it lacks is requested *of it*.
- **Three measurement functions**, all closed-form over a batched matrix N×d: excitation (above), transmission (regularized CCA with relative ridge ρτ_U I, Cholesky-form via the min(d_H,d_Z) Gram), regularizer readout (normalize by D(0), the loss at a shape-matched zero input — scale-invariant to D's units).
- **Demand = geometric mean of two detached endpoint reads** (α=0.5; the log-space barycenter derivation shows α=½ minimizes the max relative deviation). Supply = **min** of excitation and transmission — k ≥ q requires BOTH.
- **One-sided gate is load-bearing.** Always-on coding rate (same excitation score, no gate, no demand): 11/2/1/1 N/O/D/C across weights — degraded/collapsed at small weights, over-regularized at large. MCR² expansion: 18/5/1/0 (it cannot separate mean from sample variation — "a constant representation still has a positive rate"). SADL: **15/0/0/0 over a 100× weight range**, worst seed 91.17%.
- **Transmission is a real branch, not decoration.** At λ_S = 0.3 it is selected on up to 63% of steps; the controlled deficit experiments (Table 32 B) show exc-only leaves a transmission deficit untouched (k_tr 0.180→0.180, held-out R² −0.018→−0.018) while SADL repairs it (0.180→0.746, R²→0.535).
- **Adaptive demand removes per-setting tuning**; the correction gradient **bypasses the projector Jacobian** (−a·J_E^T ∇_H k) and spectrally equalizes (weaker positive directions get larger relative growth, total energy preserved). Post-collapse repair works but is **non-monotone in dose** — not a knob to crank.
- **Limitations (paper's own):** the null-space argument is BN-projector-specific; k_tr is second-order only; ViT-Tiny/S scale; healthy-baseline datasets show seed-noise gains.

## 2. Distillation

### 2.1 Path 0 inventory (training-target decomposition)

| Component | Paper role | Workspace coverage (grep-verified) | Extraction verdict |
|---|---|---|---|
| `F_exc` excitation census | supply: sample-variation score | **Partial** — `data_probe/geometry.rs::effective_rank` (CENTERED spectrum entropy — blind to mean share) + `avg_cosine_similarity` (UNCENTERED raw-row pairwise anisotropy — DOES see mean dominance; the paper's own collapsed state reading mean cosine ≈0.96 is this metric firing) (Plan 151/287; Bench 050/059); `instinct arsenal_ops` Vendi hoard gate: centered-spectrum, constant floor (§3.6 below). Neither is a single calibrated score; neither carries an isotropy anchor; neither is comparable across `d`. | **Extractable** — the delta is join + [0,1] calibration + isotropy anchor (cross-d comparability), NOT a new axis. → Issue 1273 |
| `F_tr` transmission census | supply: variation reaching the consumer | **Partial** — `katgpt-core data_probe/cca.rs` (Issue 684, Research 501: SVCCA — SVD-denoised CCA, `CcaScratch`/`svcca_into`, zero-alloc, `degenerate` flag, centered internally); `data_probe/linear_cka.rs` (Issue 1258) + `riir-train drift_thermometer::linear_cka`: centered-Gram CKA (similarity, not mode-counted association capacity). | **Extractable** — logdet-normalized-over-all-modes + relative-ridge floors + [0,1], EXTENDING `data_probe/cca.rs` (reuse its pipeline, never a second CCA). Rides Issue 1273 as stretch |
| `F_reg` demand readout | normalized regularizer satisfaction | n/a — consumer-defined D; the *pattern* (normalize by D(0)) is the transferable half | **Extractable pattern** |
| Adaptive demand `q = √(q_reg·q_exc)` | demand capacity | **NOT shipped** — all existing gates carry constant floors/caps (instinct hoard: ρ_vendi=0.2, cos cap 0.95; per-suite ESC ρ tables 0.22/0.45/0.60; reflex `--gate-rho 0.60`) | **Extractable pattern** — the calibration law |
| `k = min(k_exc, k_tr)` | supply capacity (weaker branch governs) | **NOT shipped** (no min-gating across census axes) | **Extractable pattern** |
| One-sided deficit gate `S = [log((q+ε)/(k+ε))]₊²` | correction strength | **Partial shapes** — ESC rate guard (one-sided demote latch, rate scalar); `sink_classify` DualPolicy (sigmoid gate on attention-sink census) — neither deficit-proportional on a spread axis, neither demand-adaptive | **Extractable pattern** |
| Gradient routing / spectral equalization / BN null-space fix | training mechanics | n/a | **Deferred** — track (c) |
| Post-collapse repair | training rescue | n/a (non-monotone dose) | **Deferred** — track (c), recipe note |

**Signal-diffs (§3.6) on every "partial" above — one read each:**

- `geometry.rs::effective_rank` **consumes** covariance-eigenvalue entropy (Roy–Vetterli) on the **centered** matrix — blind to mean share; `avg_cosine_similarity` **consumes** raw-row pairwise anisotropy (uncentered, verified at geometry.rs:130–170 — no mean subtraction) and therefore DOES flag shared-mean dominance as cosine ≈1 (the paper's collapsed state reads mean cosine ≈0.96 — this metric already fires there). **F_exc consumes** `logdet(I+γΣ/e_U)` with uncentered energy. Honest diff: NOT a new axis — the delta is (i) ONE bounded [0,1] score joining the mean-share axis (which only avg_cosine carries today, as an unanchored pairwise scalar) with the concentration axis (only erank carries), (ii) a fixed isotropy anchor, (iii) cross-`d` comparability — erank(H)=15 vs erank(Z)=22 across different dimensions means nothing, and two differently-scaled metrics cannot feed a demand/supply comparison. Partially covered; the join+calibration is the extractable residue (Issue 1273's discriminating fixture pins where the incumbent PAIR's ordering disagrees with truth).
- instinct hoard gate **consumes** the cross-suite **centroid-set** Vendi + colinearity (8-dim simhash folds), refusing admission vs **constant** floor `ρ_vendi·min(K,DIM)`. F_exc **consumes within-corpus spread vs adaptive demand**, deficit-proportional. Diff: cross-set vs within-corpus, constant floor vs adaptive demand, binary refuse vs proportional gate. Complementary, not covered — and the hoard gate is itself a natural first *consumer* of an excitation census (the within-suite half of arsenal health is currently uncensused).
- refine `collapse_monitor` (Issue 042) **consumes** retrieval-selection concentration over the fixture set (output side). F_exc consumes embedding geometry (input side). Not covered.
- refine `batch_diversity` **consumes** kNN-graph edge diversity per mined batch (Div_P^τ), report-only — and is **measured blind** on the 8-D hashed embedding (ratio 0.994–1.0065, saturation); the trained ψ v1 read **tighter** variance than modelless. Partial.
- riir-ai `DiffusionDiversityObserver` **consumes** the same Div census over NPC conjecturer pools and applies a selection weight η **unconditionally** (no demand read, no deficit gate). Partial — the named in-stack fusion consumer for the gate law.
- `data_probe/cca.rs` (SVCCA, Issue 684) **consumes** the SVD-denoised canonical-correlation spectrum and reports `mean_rho` (mean of the retained correlations) with an energy-based subspace truncation. `F_tr` consumes the logdet over **all m modes** with relative ridge floors — "transmission in a small subspace" is explicitly penalized (their Eq. 12), no denoising truncation. Partial; nearest formal cousin, and the named extension substrate (T4 reuses `CcaScratch`, adds the mode-counted readout beside `svcca_into`).

### 2.2 Fusion map — per-family rows (surface greps actually run this session)

| Family | Surface grep (pattern / scope) | Verdict |
|---|---|---|
| **refine** | `batch_div\|div_ratio\|diversity\|spread\|centroid\|effective_rank\|collapse` over `riir-refine/src/**` — hit `collapse_monitor` (Issue 042 `--collapse-report`), `batch_diversity::print_console` (Issue 222 T1, Plan 634 T1.4 Div_P^τ), ane_pregate/behav "collapse" prose (unrelated) | **Fusion lead, report-first**: an excitation census row beside `batch_diversity`'s per-domain line (one summary line, no exit-code change — the Issue-222 posture), and as the intake gate when ψ v2 retrains (the `batch_diversity_trained` re-open trigger: n≥32 batches or ψ v2). The hashed-8-D saturation finding means the census must ride the **trained** ψ, not the hashed embedder. |
| **rethink** | `centroid\|spread\|diversity\|effective_rank\|collapse\|pick_domain\|corpus_distance` over `riir-rethink/src/**` — zero code hits in this grep (rethink's ESC lanes gate *rates/rhos*, not embedding geometry; the laya encoder surface lives substrate-side in riir-infer) | **Not-transferable today**: no embedding-geometry consumer ships rethink-side; the ESC per-suite ρ constants are the *shape* analogue of constant-demand (Table 3's 0.5–0.9 range), but ESC rho gates a correlation threshold, not spread — transferring the adaptive-demand *law* there is a separate pre-registered lane, not this distill's verdict. |
| **instinct** | same pattern over `riir-instinct/src/**` — hit `arsenal_ops.rs` hoard gate: `HoardRefusal::{NearDuplicate, Collapsed}`, `certify_set` Vendi floor, `corpus_centroid` simhash fold, `LaneState::Ready.centroid` | **Fusion lead, the strongest one**: the hoard gate already refuses *cross-suite* rank collapse; the SADL census adds the missing *within-suite* excitation stamp (per-corpus F_exc over the suite's train corpus at load/refresh — the lane already holds the corpus for `corpus_centroid`) and the calibration law for the floor. Cheap, report-first, then gate. |
| **reflex** | same pattern over `riir-reflex/src/**` — zero direct hits in this grep; the engine's `pick_domain`/`CorpusDistanceGate` live in `engine/` + `katgpt-core` substrate (the CorpusDistanceGate gates per-decision by input-corpus distance — an input-side gate, not a corpus-health census) | **Corroboration only**: no corpus-geometry consumer today; a suite-corpus excitation stamp at harness/dataset time (`fetch_datasets.sh`/`fetch_artifacts.sh` verify bytes already) is prospective, not wired. |

**Game-runtime row (priority #2):** riir-ai `cgsp_runtime/diffusion_conjecturer.rs` — `DiffusionDiversityObserver` (Div census, honest-zero immature epochs, `div_for_batch`) + `DiffusionDiversityBatchSelector` (η selection weight). The SADL law's fusion: η·deficit instead of fixed η, with demand read from the consumer pool's own attained spread. That lane is measured (Plan 634 T1.4); any gate change there needs its own GOAT cell — recorded as the follow-on consumer, not filed blind.

### 2.3 Novelty claim (pinned, §4-precondition form)

"Deficit-gated corpus-health instrumentation for the self-evolve stack (refine ψ-v2 intake + instinct per-suite excitation stamps), consuming a normalized logdet excitation census + regularized-CCA transmission census, distinguished from shipped `effective_rank`/`avg_cosine` (geometry.rs), the instinct Vendi hoard floor, `batch_diversity` Div_P, and SVCCA (`data_probe/cca.rs`) by the **demand-adaptive one-sided gate** (k<q, deficit-proportional, min-of-two-branches supply) and by the excitation census's **joined, calibrated form** — one [0,1] score carrying both the mean-share and concentration axes with a fixed isotropy anchor (the incumbents carry the axes separately, unanchored, on incomparable scales)."

### 2.4 Published prior-art (§4 searches run)

Headline + class searches this session: JEPA collapse regularization landscape → **dense published class** (MCR² arXiv:2006.08558, Yu et al. NeurIPS 2020; VICReg arXiv:2105.04906; SIGReg/LeJEPA 2511.08544; λ-JEPA 2609.35288 "Spectral Anti-Collapse Regularization"; DirectCLR (Jing et al., ICLR 2022); Seq-VCR 2411.02344; Guillotine regularization (Bordes et al., TMLR 2023); "Adaptive Regularization of Representation Rank as an Implicit Constraint of Bellman Equation" ICLR-24; Sub-JEPA 2605.09241; PhyLatent 2608.05720). Targeted deficit-gate/adaptive-demand search: **no prior art surfaced carrying the demand-adaptive one-sided supply gate with a transmission branch** — that is the paper's own contribution, which we distill (no novelty claim over the class is made or needed). Verdict-relevant consequence: **Q1 = NO at class level**; our claim is consumption + workspace fusion, which caps the tier.

## 3. Verdict

### 3.1 Tier — per track (no cascade)

**Track (a) modelless — GAIN.** Q1 no (dense published class + rich in-repo census coverage); Q2 partial (demand-adaptive gating is new in-workspace but no live consumer pulls today); Q3 no (internal robustness, not a product selling point); Q4 yes (≥3 surfaces: refine intake, instinct arsenal health, riir-ai conjecturer pools). Not Super-GOAT (Q1+Q3 fail), not GOAT (no consumer to prove a gain against — the census has no incumbent *gate* to beat, only report-only cousins). **Gain → issue, not plan** (POC/proof task per the house rule; the primitive's proof path is runnable and cheap — see §3.3).

**Track (c) training — RECIPE NOTE, no plan (Path 0.5 disposition).** The value is NOT the training loop for us: we train no JEPAs; LoRA adapters are low-rank deltas on frozen cores (the collapse class doesn't bind the same way); the two-tower ψ head is small and its v1 read tight-clustered, not collapsed. Applicability is conditional: **if a ψ-v2 retrain or distill-corpus synthesis ever reads a collapsed corpus (the census from track (a) IS the trigger), the deficit-gated spread regularizer is the named candidate** — recipe + re-open trigger recorded here, no GPU plan filed. Per-track separation honored: the training track's weakness does not touch track (a).

### 3.2 MOAT gate

`katgpt-rs` in-scope: fundamental base primitive via fusion (spectral census family sits beside `effective_rank`, `linear_cka`, `sink_classify` in `data_probe`); no game semantics, no chain/shard IP. Public classification correct — the math is generic. Consumers in private repos consume via their own features (the katgpt-core diagnostics-umbrella posture: keyless members, never a serving forward). No public/private tier conflict.

### 3.3 Filing + proof path

- **Research note** (this file) — `katgpt-rs/.research/712_SADL_Demand_Supply_Collapse_Gate.md`.
- **Issue 1273** — `katgpt-rs/.issues/1273_sadl_excitation_transmission_census_poc.md`: the POC task with its proof path pre-registered (G1 known-answer fixtures + G4 alloc + a toy gate cell + the incidence census step that must precede any gate claim).
- **PASS-Redirects** (Gain verdict — cousins get their one-line refs here instead of separate edits): `geometry.rs` (Plan 151) gets §"mean-share axis" as its known blind spot; instinct `arsenal_ops` gets the within-suite census as its named follow-on; `batch_diversity` gets the excitation axis as its ψ-v2 companion. No separate redirect edits — the issue carries the consumer wiring.

**Standing warning carried into the issue:** our surfaces have no BN projectors, so the paper's 50%-collapse incidence does NOT transfer — step 0 of the POC is an **incidence census** (measure F_exc across our real corpora first); if incidence reads healthy everywhere, the primitive ships report-only and the gate claim is refused (the ungoat law: no consumer pain, no gate).

## 4. References

- arXiv:2611.21596 (paper, HTML full text read 2026-12-15) · github.com/zju3dv/SADL (code, not cloned — math-only distill)
- In-repo: `crates/katgpt-core/src/data_probe/geometry.rs` · `.../sink_classify.rs` · `.../linear_cka.rs` · `.../cca.rs` (Issue 684 SVCCA); `riir-instinct/src/arsenal_ops.rs`; `riir-refine/src/collapse_monitor.rs` + `domains/batch_diversity`; `riir-ai/crates/riir-engine/src/cgsp_runtime/diffusion_conjecturer.rs`; `riir-infer` `lattice_census.rs`
- Prior art read: LeJEPA (2511.08544), λ-JEPA (2609.35288), Seq-VCR (2411.02344), MCR² (2006.08558), VICReg (2105.04906), DirectCLR (ICLR 2022), Guillotine (TMLR 2023), ICLR-24 adaptive rank-regularization

## Measurement implementation (2026-12-15)

Issue 1273 implemented excitation and the paired centered control in
`eb34a2479`, then added the all-mode CCA transmission readout in
`a679217cf`. The four synthetic and allocation checks passed at
`diagnostics,svd_cca`. Seven existing SVCCA G1 tests passed at
`svd_cca` alone. The synthetic hinge only tests the one-sided response.
Consumer promotion remains open.

## Paired incidence census (Issue 1273 T6, 2026-12-15)

**Verdict.** Both uncentered rule-retrieval corpora show a substantial
shared component. Centering raises excitation from 0.393 to 0.815 for
kernel rules and from 0.396 to 0.815 for Rust performance rules. This
qualifies refine for a follow-up quality comparison. These measurements
do not establish that removing the mean improves retrieval. No consumer
demand or healthy-score cutoff was pre-registered, so there is no binary
incidence rate, adaptive threshold or promotion decision.

Two independent executions of the temporary Rust readers reproduced
the same scores and matrix digests. Each row below uses
`excitation_census` at `eb34a2479`, γ = 1 and ε = 1e-12, with no zero rows.
The last column is the BLAKE3 prefix over the row-major f32 values in
little-endian order. Controls and subsets overlap.

| Population | Rows | Width | Raw | Centered | Matrix |
|---|---:|---:|---:|---:|---|
| `psi-all` | 268 | 64 | 0.438474 | 0.708175 | `f82dce3ec408a0e5` |
| `kernel-hash` | 1245 | 8 | 0.393097 | 0.815025 | `56d20e3aa4993390` |
| `perf-hash` | 680 | 8 | 0.395604 | 0.815302 | `e1bf9d1ae5525f1a` |
| `perf-matched` | 145 | 8 | 0.413608 | 0.820304 | `ed5f38846c239158` |
| `perf-psi` | 145 | 64 | 0.389789 | 0.709670 | `5409882c5de2d3e2` |
| `ag_news-Count` | 19800 | 8 | 0.931415 | 0.997148 | `ad8e7cd19b662ade` |
| `emotion-Count` | 15800 | 8 | 0.927955 | 0.989679 | `694482b704805153` |
| `sst5-Count` | 8344 | 8 | 0.961111 | 0.994105 | `de3ece22f1b294ce` |
| `massive_intent_en-Count` | 11314 | 8 | 0.970239 | 0.988424 | `d8b1d968edc0d534` |
| `banking77-Presence` | 9793 | 8 | 0.948195 | 0.986102 | `28e4ec67ded8648c` |
| `banking77-Count` | 9793 | 8 | 0.939163 | 0.981223 | `9fb658b993fe0e2c` |
| `xnli_en-Count` | 19800 | 8 | 0.947794 | 0.990647 | `11ab1bb05c11705e` |
| `prompt_injections-Count` | 446 | 8 | 0.970642 | 0.990584 | `253d83a62a151414` |
| `typed_decisions-Count` | 1100 | 8 | 0.933761 | 0.973008 | `18323f9bda8c6aa0` |
| `centroids` | 8 | 8 | 0.530730 | 0.800263 | `106bb663a73e5cb0` |
| `D3-eligible-common-tail` | 48 | 8 | 0.031218 | 0.455483 | `cb63123adeed8a73` |

### Reading and reproducing the populations

- **Rules.** On the isolated riir-refine commit `ddb7e8b02`, iterate
  `KernelOptDomain::build_corpus()` and `RustPerfDomain::build_corpus()` in
  returned order. Use `ModellessEmbedder.embed(entry.buggy_code())`.
  The shipped graph compares raw unit rows by dot product. Join
  `embedded_tables().rules()` by rule id and multiply each ψ vector by the
  reciprocal of its f32 L2 norm as in `trained_domain_report`. The frozen
  table contains 268 valid rows in artifact order. The shipped
  `trained_report_all(1, 5, tables)` independently confirmed coverage of
  **0/1245** kernel entries and **145/680** performance entries. There is
  no kernel ψ score. `perf-matched` uses the same 145 entries as
  `perf-psi`. Never treat missing directions as zero vectors.
- **Suite folds.** riir-instinct `5bb447308` and riir-reflex `f7aaefc4f`.
  On the eight arsenal suites in table order, use `prepare_seat` with
  `.raw/datasets_t20k` and pass each train document individually to
  `corpus_centroid_with(winner_bridge(suite).convention, ...)`. Across
  86,397 documents, within-suite raw scores range from 0.928 to 0.971.
  The fold has signed buckets even for nonnegative count bags.
  Banking77 uses Presence, with Count shown separately as a control.
  SST5 retains the pinned corpus warning of one cross-split and two
  train-internal duplicates. The `centroids` row uses the eight full
  train folds, unit-normalized in f32 as in the hoard check. That check
  consumes suite directions, so a within-suite score alone cannot justify
  changing it.
- **Conjecturer.** riir-ai `a33dfa80d`, Plan 646 D3
  `cgsp_diffusion_div_batch_ab` selector arm, first NPC, seed
  `0x0646_00A4`. At cycle 960 (epoch 60) retain admitted solve rates in
  candidate order including repeats, then take the newest eight in
  reverse chronological order per ascending pool slot. All 48 slots
  had eight observations. This is a deterministic replay of the civ
  consumer configuration, not production telemetry. Pairwise absolute
  differences between tails are invariant to a common shift. The low raw
  value cannot establish a deficit for this selector.

### Consumer tier

riir-refine `1f425659` exposes the paired readout under `batch_excitation`
using the graph input rows already present. Two real domain scores
reproduced the table to six decimals. The console bytes outside those
two optional lines were identical with the feature off and on. The
readout stays report-only. No ψ-v2 intake filter, suite admission change
or selector reweighting was supported by the measurements. No active
arm needed demotion.

### Paired-read cost (Issue 1273 G2, 2026-12-15)

The paired raw/centered read prices as O(N·d²) covariance plus the
symmetric eigendecomposition over the shared `SymmetricEigScratch`
substrate (f64 folds, zero-alloc after `ExcitationScratch::with_capacity`).
Release cell on exclusive amo at `a679217cf`, ignored test `census_cost`
over seeded-random N=256 rows with equal-work call budgets, job
`01a277ff-fcb6-7910-9a56-e795b89b4100`: **d=8 → 20,447 ns/call** (256
calls), **d=64 → 794,265 ns/call** (16 calls). Report-only by
pre-registration — no promotion threshold; this records the readout's
cost, it gates nothing. PROVENANCE: power=AC Power load=3.67
swap=3348.25M canary=skipped powermode=0(auto) ane=ok (swap and the
skipped canary are disclosed warns, not failures).

Issue 1273 closes with this cell. Revisit triggers, folded from the
issue's git history: ψ-v2 intake gating needs a matched-coverage retrain
plus a quality comparison; an instinct within-suite trigger needs a
measured admission error; a riir-ai selector variant needs a
translation-sensitive consumer.
