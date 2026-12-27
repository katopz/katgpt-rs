# Research 716 — Engramer sparse residual memory for frozen language models
**Status:** Distilled on 18 December 2026. Engineering gain in the Rust port. Generation speed measured negative 2026-12-19; generalization measured 2026-12-27 (engramer-rs `20adde9`) — recall transfer is total, repeated-window foil flips are structural, and the count floor removes singleton-driven flips at no recall cost.

## TL;DR

Engramer learns a short list of next-token score changes for each suffix.
Its most useful property is the ability to decline an edit. If fitting leaves
a long suffix with no correction, lookup tries a shorter one. A complete miss
leaves the model scores untouched. A successful lookup can still be wrong
when the same suffix appears in a different question.

The [Rust port](https://github.com/katopz/engramer-rs/tree/main) keeps this
rule across memory and SQLite. Prefer sparse output corrections when the
host exposes logits. The paper's protected low-rank projections lost recall,
and its learned router admitted more negative examples on unfamiliar wording.

## Provenance

Okamoto hiroki, [Engramer: Backpropagation-Free Sparse Residual Memory for Language Model Adaptation](https://github.com/Summer110622/Engramer/blob/5fa9ef421521936881c7a5ce3aa2789ae7b97ec2/paper/engramer.tex).
The [paper README](https://raw.githubusercontent.com/Summer110622/Engramer/refs/heads/main/paper/README.md)
identifies ver.0.02 as an unsubmitted, unreviewed draft dated 18 December 2026.
The README matched the shallow source checkout byte for byte at
`5fa9ef421521936881c7a5ce3aa2789ae7b97ec2` (MIT).
[Measured tables](https://github.com/Summer110622/Engramer/blob/5fa9ef421521936881c7a5ce3aa2789ae7b97ec2/paper/release002_metrics.tex)
and [reproduction scripts](https://github.com/Summer110622/Engramer/tree/5fa9ef421521936881c7a5ce3aa2789ae7b97ec2/benchmarks)
belong to the author. The independent Rust measurements below use different fixtures.

## Paper findings

The author used FP32 SmolLM2-135M on CPU, assigning 64 office IDs to
eight color labels per seed. Recall measures the top prediction for the
memorized association. A foil flip means that a rent question changed
the top prediction relative to the frozen model. It does not establish
whether either prediction was correct.

| Author's experiment | Result | Interpretation |
|---|---|---|
| Uniform vs residual memory, three seeds | Both reached 100% recall. Foil flips were 89.1% and 94.3%. Wiki flips were 2.3% and 1.4%. | A smaller effect on unrelated text can coexist with more changes to near misses. |
| Held-out wording, 64 IDs and three assignments | The learned gate raised positive accuracy from 75% to 100% and negative acceptance from 50% to 66.7%. | Report false accepts by wording family before promoting a gate. |
| Protected residual LoRA | Recall fell from 42.7% to 21.4% while Wiki flips fell from 99.2% to 32.1%. | Protection constrains the chosen anchors. It offers no universal preservation guarantee. |
| Intermediate insertion | Block 29 at strength 10 reached 87.5% recall on one seed. The strength sweep followed inspection of an earlier run. | Exploratory only. Later layers transform the correction. |

## Distillation

For each document, count continuations within its own boundaries. With vocabulary
size V, empirical frequencies f and penalty λ, the uniform fit solves one scalar
a per row. An observed token gets probability clamp(a, fᵢ − λ, fᵢ + λ).
Each unseen token contributes a to total mass. Choose a so mass sums to one,
then store nonzero log(pᵢ/a). The [reference solver](https://github.com/Summer110622/Engramer/blob/5fa9ef421521936881c7a5ce3aa2789ae7b97ec2/src/engramer/_fit.py)
tries the active lower bounds and uses bisection if that assumption fails.

For V = 4 and λ = 0.1, a singleton gives a = 1/30 and a correction of
log(27). An exactly uniform four-way row gives zero corrections. Keeping
that empty row as a match would erase the useful shorter-context result.
The Rust test `empty_long_row_falls_through` protects this distinction.

| Component | Input and extraction | Decision |
|---|---|---|
| Exact suffix | Ordered token IDs select the longest informative row. | Keep IDs and document boundaries exact. |
| Frozen reference | Frozen suffix logits replace a uniform base. Fit a shared shift and clip observed columns. | Requires a model call. Isolated suffix scores need not equal full-prefix scores. |
| Online counts | A transaction updates counts and affected uniform rows, including previously suppressed contexts. | Counts are mutable. Each reader uses a single snapshot during backoff. No learned forgetting. |
| Semantic routing | Numeric strings restrict candidates. Cosine scores and competing aliases feed a supervised sigmoid gate. | Preserve leading zeroes and identifier order. Test abstention on unseen wording. |
| Adapter projection | Activations and sparse deltas determine a reduced-rank ridge fit. | Export is possible without updating the base weights. Projection loses information. |

### Prior art and signal differences

The claim under review is narrow. Engramer fits sparse additive corrections
from suffix counts and skips empty fitted rows, whereas a count predictor
can use every observed suffix. Credit the combination to Engramer.

[Infini-gram](https://arxiv.org/abs/2401.17377) estimates continuation
probabilities from long contexts. [N-gram logit scaling](https://aclanthology.org/2025.nlp4dh-1.24/)
uses generation-time n-gram evidence. [Sequence bias](https://huggingface.co/docs/transformers/v4.44.2/en/internal/generation_utils#transformers.SequenceBiasLogitsProcessor)
accepts supplied biases. [Engram](https://arxiv.org/abs/2601.07372)
retrieves learned embeddings inside the model. These precedents rule out
a broad novelty claim for lookup or output steering.

| Closest local mechanism | Signal difference |
|---|---|
| [Research 278](278_Engram_Conditional_Memory_Latent_Lookup_Fusion.md) and [Engram forward](../crates/katgpt-core/src/engram/forward.rs) | A normalized query/key gate controls a hidden-state write. Engramer changes selected output scores. |
| [Research 587](587_Memory_Attention_Fitted_Token_Value_Tables.md) | A fitted table estimates a mean value-minus-key vector per token. Engramer estimates continuation frequencies per suffix. |
| [Research 702](702_wtable_lm_Corpus_Compiler_WSP.md) | Corpus statistics support a compiled predictor. Engramer preserves the host's scores on a miss. |
| Loyal AI "Pack of Pups" (2026-12-17) | The TRAINED half of the same conditional-memory axis: a 20.5B-entry ternary table learned in pretraining, always looked up (no decline law). Complementary posture — see [Research 718](718_Pack_of_Pups_Ternary_MoE_Engram_Validation.md). |

### Fusion and consumer checks

A prompt router could select a canonical prefix on the first step, followed by
literal suffix lookup on the generated continuation. Compare literal-only,
routed and frozen-base arms on identical prompts. Hold out entire wording
families, include swapped and zero-padded IDs, and count negative acceptance
and flips separately. Reject the combination if recall improves by editing
more negatives. This experiment has no deployment or quality verdict.

The workspace search covered research, plans, source trees and runtime docs
using `Engramer`, `suffix correction`, `n-gram bias`, `exact suffix` and
`longest matching suffix`. The following checks searched each family's
Rust source. They record transfer limits only.

| Surface and search term | Transfer decision |
|---|---|
| refine · `EvolveRecorder` | Frequent edit sequences can suggest a repair. Only verified outcomes establish success. |
| rethink · `escalation` | Escalation events and next-token frequencies are different observations. No policy change follows. |
| instinct · `EscalateSpec` | A declarative rule can express a threshold. It supplies no observations for a fit. |
| reflex · `Lz4FlexDrafter`, `SigmoidGateCalibrator` | A suffix score would need held-out calibration against existing option scores and abstention. ANSWERED NEGATIVE 2026-12-19 (riir-reflex `18ced26f`, bench 215, issue 146): the cal-split-fitted correction moved banking77 −6.60pp (LB95 −11.58pp, flips +31/−64), the negative-edit rejection law fired, the held-out family slice also declined — question retired. |
| Game runtime · `engram_bridge` | A repeated action sequence can suggest a next action. It cannot establish a physical event or replace exact state. |

### Stationary-surface check

Repeated lookup with the same tokens and snapshot is stationary.
An online update changes counts. A frozen score alone gives no evidence
of learning progress. Preserve raw token IDs at persistence boundaries.

## Verdict

**Modelless math** earns an engineering gain for the CPU implementation.
**Adaptive memory** earns a correctness result for transactional updates
and rollback. **Model-based adaptation** remains experimental. Neither a
trained model comparison nor a new training recipe follows from the port.
No new KatGPT default, dependency or feature is warranted.

## Post-distillation ledger

| Rust evidence | What it supports |
|---|---|
| [Fit and lookup](https://github.com/katopz/engramer-rs/blob/main/bench/results.json) | On the M3 Max synthetic fixture, four-worker fit was 19.13× faster and single-thread lookup throughput 26.30× higher than Python. Python materializes a dictionary while Rust borrows a slice. |
| [Rust comparison](https://github.com/katopz/engramer-rs/blob/main/bench/fit_ab.json) | Commit `6c0197b` uses singleton counts, contiguous rows and order-level parallelism. The comparison checked exact output bits on the fixture. |
| [AVX2 probe](https://github.com/katopz/engramer-rs/blob/main/.docs/001_runtime.md#avx2-evidence) | Dot products improved on the measured CPU. The mass reduction missed the 1.05× threshold at width 1,537. Keep explicit SIMD in the probe. |
| [SQLite](https://github.com/katopz/engramer-rs/blob/main/bench/README.md#sqlite-lookup-allocations) | Borrowing both blobs and using a small stack key reduced Rust allocations per 64-candidate hit from five to two. SQLite's native allocations are outside this counter. |
| [Native generation](https://github.com/katopz/engramer-rs/blob/main/bench/native/README.md) | Median times for 12 tokens were 44.33 ms uncorrected, 44.59 ms host-corrected and 44.34 ms Metal-corrected. No acceleration demonstrated. |
| [Generalization](https://github.com/katopz/engramer-rs/blob/main/bench/generalization.json) | Commit `20adde9`, eight-cell grid over repeats × count floor. Transfer 1.000; foil flips 1.000 wherever a shared-suffix row survives; `min_count` removes singleton flips at zero recall cost; unseen sequences decline 1.000. The memory boundary alone does not separate a recalled correction from a flip-prone one (identical 9.181 top weights). |

**Weakest point — answered 2026-12-27** (engramer-rs `20adde9`,
[generalization cell](https://github.com/katopz/engramer-rs/blob/main/bench/README.md#generalization-foils-on-unseen-wording)).
One familiar continuation tests recall on one prompt and cannot settle the
paper's near-miss problem; the cell now measures it. Recall transfer is
total (1.000): lookup keys on the final suffix only, so unseen wording
before the decisive tail changes nothing. The same locality is the failure
mode — probes sharing a trained suffix with a different question fire the
trained target every time (foil flip 1.000) wherever the row survives, and
the `fit_with` count floor removes exactly the singleton-driven flips
(no recall cost on repeated windows) while repeated-window flips stay
1.000: suffix-only memory cannot distinguish questions by suffix alone.
Unseen sequences decline everywhere (1.000 in all eight cells).

[Port notes](https://github.com/katopz/engramer-rs/blob/main/.research/001_Engramer.md)
and [implementation history](https://github.com/katopz/engramer-rs/blob/main/.docs/001_runtime.md).
Review used the Claude CLI fallback, session `c6a14bb0`. Round one agreed.
