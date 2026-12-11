# Issue 1267 — checkpoint atlas KG: the modelless "model atlas" over the fleet (Research 708 residue)

**Status:** GATE CELL EXECUTED — **CLOSED NEGATIVE** (pre-registered falsifier fired, anti-direction): the 22-dim DEC signature does NOT separate within- from cross-trajectory geometry on the size-matched within-architecture home contrast (within 0.004468 > cross 0.002979, permutation p = 0.9986, seed 1267; 10×3 epoch rows; the artifact + fold live in the T1/T2 rows below and the landing commit). T1 corpus-restore probe LANDED same day (zoos = dataset repos, `repo_type="dataset"`, zero `*final*` files — finals = the last epoch row; the gate's epoch corpus confirmed present, ~134 MB bounded slice). The atlas POC does not earn a corpus on its lineage claim; Research 706's cross-architecture re-open bar stays UNDECIDED. Issue file removed at the negative close (this row + git history the record).
**Claimed:** katgpt-rs-d2@amo, 1796960200, expires 2026-12-13T03:40:00+00:00

## The idea

A lineage KG over the fleet's checkpoints: **nodes** = safetensors checkpoints (WSL eval-zoo
finals, rethink laya F16 heads, future safetensors fleet checkpoints), each carrying the
**already-shipped modelless measurement fleet** as node attributes —
`katgpt-dec::lattice_signature` (22-dim, Research 706, deterministic `415c28eff9bcb2de`-class
digests), riir-infer Issue 1268 alignment-census scalars (d_Proc/Koopman/KL), riir-infer
Issue 1321 state-census scalars (CLOSED 2026-12-10 report-only, file removed — scalars come
from its HISTORY row + the committed report `i1321_bonsai25_ternary_n512_report.json`),
SST anatomy where applicable; **edges** = declared lineage (the multi-table
`riir-train/data/BASE_MODELS.md` manifest — pinned source repo + revision per row, read
@ riir-train `54b654c79b18`; zoo trajectory structure). Queries: NN-family/domain,
lineage recovery, drift-vs-parent.

## Why it is distinct (the pinned claim, Research 708 §4)

vs Theta/HuggingSANE (learned-encoder embeddings, dense-HF distribution, quantized
excluded): zero-model measurement. vs TDA-of-weights (Wagenknecht 2023, homology WITHIN
one run): cross-checkpoint lineage structure. vs ndb Plan 319 experience graph: that is
runtime experience traversal; this is checkpoint geometry.

## First cell (the proof path, pre-registered 2026-12-11; gate re-specified round 2)

**Corpus restore (the `.raw/i1263_zoo` work-dir was cleaned after Research 706 — re-download
needed):** (1) the 40 FINALS (~1.1 GB finals-only) via `huggingface_hub.snapshot_download(repo,
allow_patterns=["*final*"])` per `weightspacelabs/eval-zoo-{gpt2-lm1b,vit-cifar10,resnet18-cifar10,resnet18-cifar100}`
(verify the final-path layout per repo at fetch; ⛔ NEVER snapshot-download whole — the full
ViT zoo repo alone is ~86 GB); (2) **THE GATE'S corpus: ~3 epoch checkpoints per trajectory
for ONE zoo — `eval-zoo-resnet18-cifar10` (10 trajectories × ~45 MB F32 ≈ 1.4 GB bounded,
same bounded `allow_patterns` discipline).** Cell is an afternoon ONCE both pulls land;
zero new model deps.

> **T1 PROBE LANDED 2026-12-11 (katgpt-rs-d2@amo — bounded listing + metadata-only fetch, ZERO weight bytes):**
> the zoos are **DATASET repos, not model repos** — every `list_repo_files` call needs
> `repo_type="dataset"` (the issue's original spellings 404 as models; the search that finds
> them is `list_datasets(search="eval-zoo")`). Layout VERIFIED on all four:
> `models/model_NN/epoch_KKK.safetensors` (resnet18-cifar10: 10 trajectories × epochs 000–050
> = 510 rows; gpt2-lm1b uses `step_NNNNN` ×500; vit-cifar10/resnet18-cifar100 `epoch_KKK` ×1010/×610);
> **`*final*` matches ZERO files in every zoo** — the finals corpus is `epoch_050` (the LAST
> epoch row; `models.parquet` names it), never a name-pattern match. The gate's corpus is
> CONFIRMED PRESENT at bounded cost: `checkpoints.parquet` (510 rows) carries per-checkpoint
> `dtype=float32`, `file_size=44,745,280 B` (~44.7 MB — the ~45 MB/epoch estimate holds;
> per-trajectory 51-epoch full pull ≈ 2.2 GB, a ~3-epoch slice ≈ 134 MB), `sha256` pins per
> row, and `split=test` + seed/optimizer/LR metadata — so the gate's size-matched
> within-architecture contrast runs on the issue's pre-registered spec UNCHANGED, with the
> epoch rows selected as `{0, 25, 50}` (early/mid/late) per trajectory. Metadata + probe
> scripts staged at `.raw_i1267/` (work-dir, gitignored class — removed at cell close).
>
> **T2 GATE CELL EXECUTED 2026-12-11 (same lane, `7a31afacc` lease; corpus 30 epoch rows
> ×44.7 MB = 1.3 GB pulled 188 s; harness `crates/katgpt-dec/examples/i1267_epoch_lineage_gate.rs`
> over the REAL `katgpt-dec::lattice_signature` primitive + the i1263 reader block
> include-verbatim; release run, 10.0 s wall / 9.8 s signing, RUN digest `adfdda63cfbdf293`,
> identical on the second read — deterministic):**
>
> | leg | value |
> |---|---|
> | corpus | resnet18-cifar10, 10 trajectories × epochs {0, 25, 50} (`I1267_EPOCHS` default; the early/mid/late slice per the probe note) |
> | observed | within-trajectory mean cosine distance **0.004468** vs cross-trajectory **0.002979** — within is BIGGER (stat +0.001489, the WRONG direction for the lineage claim) |
> | permutation | 10,000 trajectory-label permutations, SplitMix64 seed 1267, one-sided add-one p = **0.9986** (9,986/10,000 draws at-or-below the observed statistic — the observed sits deep INSIDE the null, in the anti-claim tail) |
> | verdict | **GATE FAIL — CLOSED NEGATIVE** per the pre-registered rule: the size-only baseline is null by construction on this contrast (identical architectures → p = 1, never a comparator), so the signature must reject on its own and it does not — the falsifier fired in the ANTI direction (within-trajectory epoch rows are measurably MORE distant than cross-trajectory rows: epochs within a trajectory DIVERGE geometrically faster than independent seeds converge, which is the opposite of lineage-compactness). |
>
> The fallback contrast (resnet18-c10 vs c100 finals, fc excluded) is **NOT opened by a
> miss** — the issue's own clause: only if epoch rows were not retrievable at bounded cost
> (they were). Research 706's size-matched CROSS-architecture re-open bar stays UNDECIDED;
> this cell resolves the WITHIN-architecture lineage claim as a measured negative. The
> pooled-signature geometry (signatures computed per epoch row over ~60 layers each,
> 30 rows × 22 dims) is the artifact of record (Bench 1001,
> `.benchmarks/1001_i1267_epoch_lineage_gate_negative.md` — the 1000 spelling was a same-session
> re-spend of the LANDED x86 verdict's number, renumbered pre-merge with zero citations moved);
> corpus + harness are reproducible from the
> probe note's repo/layout pins (harness env knobs: `I1267_EPOCHS`, `I1267_PERMS`).

⚠ **Round-2 correction (the reviewer's catch, adopted):** a FINALS-ONLY corpus has NO
within-trajectory pairs (one final per trajectory — Research 706 §1), and a shape-tuple
baseline separates the four zoos perfectly (identical shapes inside a zoo, different
across — including c10 vs c100 classifier heads), so any finals-only gate + baseline
comparison fails BY CONSTRUCTION. The gate below therefore runs on EPOCH ROWS, where the
size-only baseline is null.

- **THE GATE — trajectory lineage, size-matched within-architecture:** for
  `eval-zoo-resnet18-cifar10`, compute the 22-dim signature per epoch checkpoint; test
  **within-trajectory mean epoch distance < cross-trajectory mean distance**, ONE-SIDED
  permutation test, α = 0.05 fixed now, 10,000 trajectory-label permutations, seed 1267
  (deterministic). The size-only baseline (parameter count + layer-shape tuple) is NULL
  by construction here — every row shares one architecture, so its distances are
  identically 0 and it can never reject (p = 1) — therefore the FAIL rule is: **the
  signature must reject at α on its own** (p < 0.05 with the correct direction); a miss
  is a measured FAIL of the atlas's lineage claim on its home contrast, closed negative.
- **Fallback contrast (only if the epoch rows are not retrievable at bounded cost):**
  same body, different task — `resnet18-cifar10` vs `resnet18-cifar100` FINALS with the
  `fc` head EXCLUDED from the signature (body shapes identical → baseline null), 20
  nodes, the same one-sided permutation spec.
- **Disclosure:** this gate is a size-matched WITHIN-architecture contrast; Research
  706's size-matched CROSS-architecture re-open bar (a two-same-param-families zoo)
  stays UNDECIDED — never claimed resolved by this poc.
- **Sanity (disclosed, NOT a gate):** NN-graph over the 40 finals' 22-dim signatures
  recovers the 4 zoo clusters — expected 40/40 on this at-ceiling corpus (Research 706
  G1); it cannot fail and adjudicates nothing.

## Refusals / gates carried forward

- GGUF/PQ2_0-ternary nodes (Bonsai-2 → Bonsai-2.5 declared edge, drift-vs-parent on league
  checkpoints) require a GGUF reader in the eval path AND pass Research 706's economics
  (delegated verdict: encoder-cell refused; no re-open trigger newly met as of 2026-12-11 —
  this issue does NOT re-open it). Laya F16 heads join as nodes only after the first cell
  reads PASS on its gate.
- Size-vs-structure: the gate above resolves the WITHIN-architecture half (the size-only
  baseline is null on epoch rows); the CROSS-architecture half (706's size-matched zoo
  re-open bar) stays UNDECIDED and is never claimed by this poc.
- **No standing consumer** — candidates only: riir-train Issue 733 (dead-lane checkpoint
  disposition: fingerprint → which family?), BASE_MODELS.md pin verification (downloaded
  base matches declared family), rethink head lineage display.
- **Close rule (pre-registered):** if the poc lands and no consumer adopts it within
  14 days of the poc landing, close as instrument-recorded (the record stays; the open
  issue does not).
- Model cards of `weightspacelabs/theta-*` unchecked — irrelevant to this poc (no Theta
  weights involved), noted for any future encoder lane.
