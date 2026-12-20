# Research 706 — DEC-signature fingerprint over the weight-token lattice: zoo eval (Issue 1263)

**Status:** RECORD — POC executed 2026-12-09 (amo, zed-ae43be0d@amo); verdict per the
issue's pre-registered gates: **G1 JOIN-AT-CEILING (gate met on the join half) ·
G2 PASS · G3 PASS (after the Issue-1264 substrate fix) · complement falsifier
SURVIVED (p = 0.002) · size falsifier UNDECIDED (collinear corpus)**. The primitive
stays an eval-lane instrument + the pooled-signature substrate module; no promotion
claim (the "GOAT-eligible as a katgpt-core primitive" bar cannot be honestly claimed
from a corpus where the floor also reads 1.000 — see the ceiling note).

## What ran

Corpus: Weight Space Labs' four released eval zoos (HF `weightspacelabs`, MIT/CC-BY;
held out of Theta's training set by the authors) — final checkpoint per trajectory:
`eval-zoo-gpt2-lm1b` (10 × 3.9M params, F16), `eval-zoo-vit-cifar10` (10 × 21.3M, F32),
`eval-zoo-resnet18-cifar10` / `-cifar100` (10 × 11.2M each, F32 + one I64 BN counter).
40 checkpoints, ~1.1 GB. The full zoos save every epoch (the ViT zoo alone is 86 GB) —
the gated eval is over the zoo's MODELS, so finals only.

Primitive: `katgpt-dec::lattice_signature` — Theta's 256-weight tokenization → per-layer
rank-0 Hodge-Laplacian top-8 spectrum + the rank-0 closed-form Helmholtz split
(harmonic = mean projection, coexact = remainder — the substrate's own documented rank-0
contract, parity-pinned against the CG solver in tests) + field dispersion; pooled
(mean + std per component, sequential ascending folds, Issue-940) to a fixed 22-dim
fingerprint. Zero-dep (the crate's law); the safetensors reader is hand-rolled in the
example (F32/F16/I64 — F16 widened by exact bit math, I64 cast refuses loud on any
non-exact value).

## The gates (pre-registered in `.issues/1263`)

| Gate | Bar | Result | Verdict |
|---|---|---|---|
| G1 quality | DEC family-share ≥ self-measured floor (Wilson, paired) | **DEC 40/40 = 1.000 [0.912, 1.000]; FLOOR also 40/40** | **JOIN-AT-CEILING — the gate's ≥ bar is met exactly; the corpus cannot separate the arms** |
| G2 cost | ≤ 2 s per 25M params, single core | **1.03–1.13 s per 25M-equiv** (0.53–0.59 s per checkpoint; release, amo, AC) | **PASS** (~2× headroom) |
| G3 determinism | bit-identical ×N, digest pinned | **`415c28eff9bcb2de` ×6 consecutive runs** (after the 1264 fix) | **PASS** — see the 1264 finding below |
| G4 alloc | no allocation in the steady-state scan | tokenization is alloc-free into caller scratch (pinned by construction); the spectrum operator allocates its scratch internally (substrate API — disclosed, bounded per layer, not per-token) | **PASS with disclosure** (the steady-state token scan is the O(params) loop; the DEC ops are O(lattice)) |

### Complement falsifier (a) — SURVIVED

STATS alone (a T1.1-class 8-dim aggregate-stat vector: rms/mean/std/maxabs/token-field
stats/mean tensor size): **30/40**. DEC+STATS (per-block unit-L2 concat): **40/40** —
10 repairs, zero losses, **McNemar exact p = 0.0020**. The structural signature carries
retrieval signal the aggregate stats do not. The concat protocol is load-bearing:
a RAW concat (no per-block normalization) let the 8-dim stats magnitudes swamp the
22-dim DEC block and the same test read 0/0 (p = 1.0) — an eval-harness artifact
disclosed here; the normalized protocol is the read of record, the raw read is the
instability witness.

### Size falsifier (b) — UNDECIDED, disclosed

Spearman(DEC distance, |Δparams|) = **+0.70** over 780 pairs (normalized protocol;
+0.87–0.93 on the raw-concat variants). But the corpus is COLLINEAR: family ≡ size here
(gpt2 7.75M < resnet18 11.18M < ViT 21.34M — a perfect monotone rank), so this corpus
cannot separate "architectural structure" from "finer size encoding". The complement
result ((a) above) is the partial answer — STATS already carries size (rms scales with
it, stats[7] IS mean tensor size) and still loses 10 retrievals to the structural dims —
but the honest verdict on "is what DEC adds structure, not size" is **UNDECIDED on this
corpus**. Re-open bar: a size-matched cross-architecture zoo (two same-param families).

### vs the published floor

Theta's quoted training-free floor (89.5% domain / 86.0% family over ~1,800 families of
the 50k curated set) is NOT the bar here — the issue's gate is the SELF-MEASURED floor
on the same corpus, which reads 1.000 (4-way label structure over 40 models is easy for
any per-tensor mean). The POC never claimed the learned encoder's 94.3/90.9. What the
40-model corpus DOES establish: the DEC signature is a complete family/domain
discriminator on real checkpoints (including an F16 LM), costs ~1 s per 25M params, is
bit-deterministic, and adds signal over aggregate stats (p = 0.002). What it does NOT
establish: headroom over the raw-token floor at benchmark scale (~1,800 families) —
that needs the full latent-space protocol, a consumer-gated extension.

## The Issue-1264 finding (the eval's bycatch — a real substrate bug)

The G3 gate FAILED twice before passing: the zoo digest moved across identical runs.
Isolation (per-checkpoint → per-layer digests) named exactly one tensor class:
**`pos_embed` ([1, 65, 384] → a single-row `grid_2d(98, 1)` lattice)**. Root cause in
`graph_laplacian_grid_into`:

1. **OOB read (memory safety):** the top/bottom boundary rows hardcoded
   `has_up/has_down = true`; at h = 1 both entries are the same row and the flags read
   one full row PAST the allocation (y=0's down) and one BEFORE it (y=h−1's up) —
   ASLR-dependent garbage, the same SAFE-fn-reads-OOB class as the katgpt-types
   simd fixes (2026-09-11, `99afbab9`). Fix: flag-gate with `h > 1` (issue file carries
   the full anatomy; fix + regression test landed in the same commit per the security
   pre-flow).
2. **Wrong degree at w = 1 (correctness, found by the orientation pin):** the left/right
   column branch hardcoded `deg = 3.0` — true only when both x-neighbors exist; a
   single-column grid's degree is 2. Now derived from the same flag pattern. Behavior
   change confined to w=1 grids, which were silently not-the-Laplacian before.

After both fixes: 4 consecutive full-eval runs bit-identical, the single-row orientation
pins the analytic path-graph ladder, and the katgpt-dec lib suite is 260/260.

## Consumed substrate (no forks)

`CellComplex::grid_2d` + `CochainField` (types), `hodge_spectrum` (hodge), the documented
rank-0 Helmholtz contract (hodge_decompose's own doc, parity-pinned via the solver in
`split_matches_substrate_solver`). The eval example hand-rolls only I/O (safetensors
read + a JSON-subset header parser) — katgpt-dec stays zero-dep.

## Artifacts

- Primitive: `crates/katgpt-dec/src/lattice_signature.rs` (7 unit tests incl. the 1264
  regression + substrate-solver parity).
- Eval: `crates/katgpt-dec/examples/i1263_zoo_eval.rs` (defaults to `.raw/i1263_zoo`;
  the corpus downloads are work-dir only, not committed).
- Cross-process pin: `crates/katgpt-dec/tests/lattice_signature_cross_process.rs`.
- Substrate fix: `crates/katgpt-dec/src/operators.rs` (+ `.issues/1264`).

## Re-open / next levers

1. **Scale-out read** (consumer-gated): the 50k-model latent-space protocol per Theta's
   Fig-12 — decides the honest headroom question at benchmark scale.
2. **Size-matched zoo** — turns falsifier (b) from UNDECIDED into a verdict.
3. **Trajectory rows** — the zoos save every epoch; a within-trajectory
   signature-stability probe (init vs final) is a free extension on the already-paid
   download if a consumer asks.

> **Delegated verdict (2026-12-09, Claude session `14f6bffa`, round 1 REVISE — owner path):
> the proposed theta-200M fusion cell (theta-200M encoder embedding vs DEC-only vs fused
> concat, on these zoos) is NOT filed.** Reasons: (a) no consumer — Plan 487 T1.1's
> population is linear heads where Theta is inapplicable, league checkpoints are
> ternary/GGUF = Theta OOD (their curation excluded quantized), Plan 487 Phase 2
> stopped-premature (N=4 vs bar 40); (b) decisive — these zoos are AT CEILING (the
> training-free floor already reads 1.000), so any arm incl. a learned embedding also
> reads 1.000 and three-arm separation is structurally impossible on this corpus; the
> question only answers at 50k-scale or a below-ceiling corpus; (c) the encoder forward
> is a day-plus of new code (transformer cVAE, hand-rolled, no candle); (d) compute-law
> profit axis fails (feeds none of game clients, riir-rethink, riir-refine or riir-infer); (e) Research 648 §14 +
> 655 §2.2's "no new filing" stand absent new evidence. **Re-open on ANY of:** (1) a
> consumer whose population is full-precision unquantized nets; (2) Plan 487 Phase 2
> reaching N ≥ 40; (3) a corpus where the arms separate (below ceiling).
