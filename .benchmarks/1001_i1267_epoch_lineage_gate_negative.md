# Bench 1001 — i1267 trajectory-lineage gate cell (CLOSED NEGATIVE)

> **Numbering correction (same session, pre-merge):** first landed as `1000_i1267_*` —
> a re-spend of 1000, which the LANDED x86-matrix verdict already holds (`f7e9b5fcf`,
> tracked; the .highwater read 1000 because THAT commit had consumed it — the value+1
> rule gives 1001). Renumbered 1000→1001 in its own commit before any citation landed;
> no other file ever cited the 1000 spelling (checked). The x86 holder keeps 1000.

**Date:** 2026-12-11 · **Lane:** katgpt-rs Issue 1267 (checkpoint atlas KG, Research 708 residue) · **Box:** amo (M5 Ultra, AC, load ~13/30, 3 managed sibling jobs running — count-floor read, no latency claim) · **Session:** katgpt-rs-d2@amo, epoch 1796960200

## What ran

The issue's round-2 re-specified gate, executed verbatim: the 22-dim
`katgpt-dec::lattice_signature` pooled fingerprint over **30 epoch checkpoints**
(resnet18-cifar10 zoo, 10 trajectories × epochs {0, 25, 50}), one-sided
permutation test (10,000 trajectory-label permutations, SplitMix64 seed 1267,
α = 0.05) of the atlas's lineage claim: **within-trajectory mean cosine
distance < cross-trajectory mean distance**. The size-only baseline is NULL on
this contrast by construction (one architecture → size distances ≡ 0 → it can
never reject), so per the pre-registered FAIL rule the signature must reject
ON ITS OWN.

Corpus: dataset repos (`repo_type="dataset"` — the issue's model-repo spellings
404; probe first recorded 2026-12-11), `models/model_NN/epoch_KKK.safetensors`,
F32 44,745,280 B per row per `checkpoints.parquet` (sha256-pinned per row).
1.3 GB pulled in 188 s. Harness:
`crates/katgpt-dec/examples/i1267_epoch_lineage_gate.rs` over the REAL
Issue-1263 primitive (reader block include-verbatim from `i1263_zoo_eval.rs` —
zero reader drift). Release run, 10.0 s wall / 9.8 s signing.

## Result — GATE FAIL (falsifier fired, ANTI direction)

| quantity | value |
|---|---|
| within-trajectory mean distance | **0.004468** |
| cross-trajectory mean distance | **0.002979** |
| statistic (within − cross) | **+0.001489** (WRONG direction for the claim) |
| permutations at-or-below observed | 9,986 / 10,000 |
| one-sided p (add-one MC) | **0.9986** |
| RUN digest (determinism pin, identical ×2 reads) | `adfdda63cfbdf293` |

**Verdict: CLOSED NEGATIVE.** The signature does not merely fail to reject —
the observed statistic sits deep inside the null in the ANTI-claim tail:
epochs within one trajectory are measurably MORE geometrically distant than
checkpoints from independent trajectories. The within-architecture lineage
claim ("a trajectory's epoch checkpoints occupy a compact signature region")
is measured FALSE for the pooled DEC signature on its home contrast — epoch
divergence inside a trajectory outpaces seed-to-seed divergence across
trajectories on this 22-dim pooled geometry. The atlas POC does not earn a
corpus on its lineage claim; Research 706's size-matched CROSS-architecture
re-open bar stays UNDECIDED (this cell never touches it), and the fallback
c10-vs-c100 finals contrast is NOT opened by a miss (the issue's own clause —
it armed only if epoch rows were not retrievable, and they were).

## Reproduce

```sh
# corpus (dataset repos!): 10×3 epoch rows of weightspacelabs/eval-zoo-resnet18-cifar10
export HF_TOKEN=...   # riir-train/.env
uv venv /tmp/i1267env && VIRTUAL_ENV=/tmp/i1267env uv pip install huggingface_hub
# python: hf_hub_download(REPO, f"models/model_{m:02}/epoch_{e:03}.safetensors",
#                         repo_type="dataset", local_dir=.raw_i1267/eval-zoo-resnet18-cifar10)
CARGO_TARGET_DIR=/tmp/i1267 cargo run --release -p katgpt-dec \
  --example i1267_epoch_lineage_gate            # env knobs: I1267_EPOCHS, I1267_PERMS
```

Records: the issue fold (`.issues/1267_checkpoint_atlas_kg.md` git history —
file removed at the negative close) + the landing commit on develop.
