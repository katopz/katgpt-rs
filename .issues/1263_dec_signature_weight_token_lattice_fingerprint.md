# Issue 1263: DEC-signature fingerprint over the weight-token lattice (fusion POC)

**Status:** open — fusion POC proposal, filed from the owner challenge 2026-12-08 ("where's the novel fusion poc aspect?"); verdict round 1 AGREE recorded in the session log (PASS-Redirects verdict for Research 655/648 `d1d41b4cf`; this issue is the challenge-driven follow-through, not part of that verdict's file set)

**Claimed:** zed-ae43be0d@amo, 1796765767, expires 2026-12-10T21:36:07Z

Unclaimed — pick up via the claim-lease protocol before implementing.

## Pinned claim

A per-checkpoint **structural fingerprint** computed by katgpt-dec operators over the weight-token lattice (layer × row × col — Theta's published tokenization, blog 2026-12-08) — per-layer Hodge-Laplacian spectrum top-k + harmonic norm + exact/coexact split of the per-token weight-magnitude field — retrieves model family/domain at or above the **published training-free floor** (raw-token mean: 89.5% domain / 86.0% family NN, Weight Space Labs "Theta", weightspacelabs.ai/theta, 2026-12-08) at O(tokens) CPU cost. This is a FUSION of three things none of which alone produce it: (a) Theta's tokenization (defines the 3D lattice + the benchmark), (b) katgpt-dec's shipped operators (`hodge.rs`, `operators.rs`, `stokes_calculus.rs` — the workspace's unique ingredient; no published WSL work uses exterior calculus for retrieval), (c) Research 655/Plan 487's zoo frame (T1.1 stat vectors get a structural-signature sibling arm).

## Prior art (searched 2026-12-08) — class is published, mechanism slot is open

- **Class prior (kills any "Hodge on weights is new" claim):** Zheng et al., "Beyond Pairwise: Diagnosing Higher-Order Merge Failures via Hodge Decomposition" (OpenReview) — combinatorial Hodge Laplacian over weight-space merging; published evidence that Hodge structure of weight spaces carries real signal. Also: Wagenknecht 2023, "Topological Data Analysis of Weight Spaces in CNNs" (UMSL dissertation). Neither computes a *per-checkpoint retrieval fingerprint* over a token lattice; that slot is the POC's open ground — stated as **novelty TBD**, not claimed.
- **Adjacent, different domain:** arXiv:2605.13834 (Hodge decomposition in neural *operator* learning — physical fields on meshes); HodgeRank (ranking); katgpt-rs Research 296 (DEC vocabulary crosswalk) + Research 219/405 (topological neural operators) — our own line.
- **Benchmark prior:** the Theta blog's Fig-12 protocol (cosine NN on the mean-pooled 128-d latents; raw-token-mean baseline 89.5/86.0; chance ~40/<1 over ~1,800 families) and the **released eval zoos** (HF, MIT) — the POC's free labeled data.

## Signal-diff vs the incumbent (Plan 487 T1.1 stat vectors)

T1.1 captures AGGREGATE per-tensor statistics (norms, singular values, flatness) — position-blind. The DEC signature captures SPATIAL structure over the lattice: how the weight-magnitude field varies across adjacent neurons (rows), 256-blocks (cols), and layers — the adjacency-sensitive component T1.1 cannot see. Complementary, not redundant; the POC measures whether the complement carries retrieval signal.

## POC design (modelless, CPU, no training — the ungoat discipline's proof path)

1. **Corpus:** Theta's released eval zoos (MIT, labeled) + 2-3 of our own checkpoints as out-of-zoo probes. Re-measure the raw-token-mean floor ourselves on the same zoos (never trust a quoted number as our bar).
2. **Signature:** per layer: scalar field f(row, col) = per-token mean |w| over the 256 weights → 2D lattice Δ (Hodge Laplacian on 0-forms) → top-k eigenvalues + harmonic norm; concatenated across layers → fixed-size vector, f64 sequential folds (Issue-940 law), BLAKE3-committed. Lattice is ≤3D — inside the DEC boundary-vs-volume win regime (AGENTS.md manifold law).
3. **Gates (pre-registered):**
   - **G1 (quality):** NN-retrieval family-share of the DEC signature ≥ the self-measured raw-token-mean floor (paired over the zoo's models; Wilson bounds). Beat the floor ⇒ GOAT-eligible as a katgpt-core primitive; tie ⇒ demote to interpretive instrument; lose ⇒ record negative, close.
   - **G2 (cost):** ≤ 2 s per 25M-param checkpoint, single CPU core, streaming zero-alloc (`--release`).
   - **G3 (determinism):** bit-identical signature ×3 runs; BLAKE3 digest pinned.
   - **G4:** no allocation in the steady-state scan.
4. **Falsifiers (named now):** (a) the Laplacian spectrum may re-encode exactly what T1.1's stats already capture (test: DEC-signature retrieval gain vanishes when concatenated WITH T1.1 stats — the complement claim dies); (b) family labels may correlate with size, and the spectrum may track size — control: size-matched pairs.

## Consumers if it clears

- **Plan 487 T1.1:** a second signature arm (structural) beside the stats arm — strengthens the retrieval-floor arm that gates every learned decode (the T2.0/T2.1 shape).
- **Standing tool:** cheap checkpoint-similarity for riir-train data triage and zoo hygiene (near-dup / lineage clustering) — the consumer the owner challenge asked about.
- **riir-refine distill:** if Hodge structure separates trajectory-related checkpoints, the merge-failure-diagnosis class (Zheng et al.) gets a modelless instrument sibling.

## Scope

- Primitive: katgpt-core candidate (DEC signature over row-major token lattices) — generic math, no game/chain/shard IP; DEC operators consumed from katgpt-dec, never forked.
- Consumer: riir-train zoo tooling (read-only analysis; Plan 487's lanes own the zoo).
- NOT in scope: any claim that this beats Theta's LEARNED encoder (94.3/90.9) — the bar is the training-free floor; the learned encoder is F-class consumption if a serving consumer ever appears.

## References

- Weight Space Labs, "Theta: A Foundation Model of Neural Networks" (weightspacelabs.ai/theta, 2026-12-08; tokenization + benchmark + zoos) — katgpt-rs Research 655 §2.2 PASS-Redirects line, `d1d41b4cf`.
- Zheng et al., "Beyond Pairwise: Diagnosing Higher-Order Merge Failures via Hodge Decomposition" (OpenReview) — class prior.
- katgpt-rs Research 296 (DEC vocabulary crosswalk), 219/405 (topological neural operators); `crates/katgpt-dec/` (shipped operators).
- riir-train Plan 487 (zoo frame, T1.1/T2.0 gates); katgpt-rs Research 648 §14 (WSP-side record).
