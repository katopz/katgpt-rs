# Research 711 — Chained-head pair tables: LatCal question (no fusion), dist-lane readiness (corroboration + one readback design claim), and the diffusion-dLLM question (speculative, no consumer)

**Status:** DISTILLED — verdict session d1808268: round 1 REVISE APPLIED (§3 score definition corrected; "no consumer" the main case; Plan 614 not-transferable + PARKED verified first-hand; §1 downgraded — isClean-preconditioned theorem, transport already deterministic; UTF-8 example withdrawn; verdict-gated wording). Round 2 REVISE APPLIED (affinity indexing fixed — scalar gathers index the drafted TARGET class + the h-free bias term added; TL;DR cross-pixel causality fixed — nothing dispatches early ACROSS pixels; §2 regraded — the within-pixel async seam is 710's own sample-independence claim, the dist-specific delta is the device-side readback cut). Prior session fcd94f68 expired at this note's round 1 BEFORE any verdict was returned — nothing lost; this session re-adjudicated from scratch.

## TL;DR

Three owner-float threads (2026-12-13) on the byte-patch fusion filing (Research 710 / plan 644 /
riir-ai issue 1329, all verdict CLOSED AGREE). The honest answers after review:

1. **"Reminds me of our LatCal 2×2 matrix… [r,g,b,a]" → NO fusion — corroboration only.** The
   shape match is aesthetic. Transport determinism is ALREADY solved by the existing law (raw f32
   bytes + BLAKE3 + freeze/thaw — byte-level transport is arch-independent); the Lean round-trip
   theorem (`latcal_fixed_roundtrip_tolerance`) is stated over Reals under `isClean` — it bounds
   round-trip for values already on the grid, NOT the quantization error of arbitrary f32 onto a
   1e-6 grid (up to 5e-7 — a lossy surface); and the client computes the trunk forward + the
   `W_c·h` stacked GEMM on-device anyway (the Issue-940 drift class), so shipping tables in any
   encoding does not make the client's OUTPUT deterministic. LatCal's home is on-chain ARITHMETIC
   encoding, not artifact transport. No chain-side file, no transport law.
2. **Zero-copy / async GPU / "riir-infer-diat" (read as `riir-infer-dist`) → readiness spec +
   corroboration of 710.** The sample-independence property — the stacked GEMM does not wait for
   stage c−1's pick WITHIN one pixel — is 710's own stated advantage ("no inter-stage stall"),
   restated here in dist vocabulary, not a new claim. Across pixels nothing dispatches early:
   pixel p's hidden comes from the trunk forward over pixel p−1's bytes. The genuinely
   dist-specific piece is a DESIGN claim: put the gathers + sample ON DEVICE inside the stage op,
   so the stage returns K bytes (3–4) instead of K·A logit rows — the host reads back bytes, not
   logits. Unmeasured. fp16 tables are a lossy surface; fp32 stays the default (768 KiB–1.5 MiB);
   everything wire/kernel shaped stays gated on issue 1329 Row 2 / Proposal 067 C7.
3. **Diffusion dLLM → speculative roadmap with NO consumer today.** The pair tables are the
   ADDITIVE cross-channel terms of the conditional (`logits_c = W_c·h + b_c + Σ T[c][c'][ŷ_{c'}]`).
   The h-free score of a drafted triple (r̂,ĝ,b̂) is the bias entries plus three SCALAR gathers,
   each indexed by the drafted TARGET class:
   `Σ_c b_c[ŷ_c] + T[1][0][r̂][ĝ] + T[2][0][r̂][b̂] + T[2][1][ĝ][b̂]`
   — an unnormalized learned affinity that can pre-RANK/pre-prune factorized-drafter candidates
   before a batched verify forward, and can never VERIFY (only the `W_c·h` term needs the
   verifier's hidden). And the consumer does not exist: the chained head already decodes each
   patch JOINTLY and exactly in one forward — a factorized drafter would matter only for FUTURE
   patches, which is exactly the cross-patch structure the tables cannot see. No
   factorized-within-patch drafter exists in the fleet. riir-ai Plan 614 is NOT-transferable
   (Qwen3.8-27B, ~150k vocab, blocks of 8, no chained head — pair tables at A≈150k are ≈2.25e10
   entries per pair), and the lane is **PARKED 2026-11-13** (C_K 1.204 > 1.09 park bar,
   `cc000676` — verified first-hand this session), not "ACTIVE" as R634's pre-park wording says.
   The BD3-LM-shaped mask-diffusion training row stands alone, verdict-gated, cheap cells — no
   current consumer either.

## Provenance

- Source: owner float in session, 2026-12-13, on Research 710 + plan 644 + issue 1329 (all verdict
  CLOSED AGREE, session fcd94f68). This note does NOT edit those three files (post-AGREE
  discipline); §2's async-seam note extends plan 644 T10 / issue 1329 Row 2 only after a claim.
- Grounded this session: `riir-chain/src/encoding/latcal.rs` (`LatCalMatrix` — "2×2 matrix
  representing an encoded financial token", L185–195), `latcal_fixed.rs` (`SCALE: i64 = 1_000_000`,
  `EPSILON: f32 = 0.01`); the riir-chain Lean round-trip theorem's actual form (over Reals,
  `isClean`-preconditioned — reviewer-checked against the proof, this session's round 1);
  `riir-infer-dist/src/{stage,stage_gpu,runner,multi}.rs` + `RIIR_DIST_ASYNC_FINISH`/zero-copy
  strings in `stage_gpu.rs`/`multi.rs`; riir-ai Plan 614's status line read FIRST-HAND
  (PARKED 2026-11-13, C_K 1.204 > 1.09, `cc000676`, cell riir-infer `6ada241`; Qwen3.8-27B,
  blocks of 8).
- Internal census (grep over katgpt-rs `.research/` + `.plans/`): R634 FlashMap (DFlash's
  factorized discrete-diffusion head, total-correlation KL, the shuffle test
  Δ = γ_shared − γ_shuffled — its "ACTIVE Plan 614" wording predates the park), R177 Domino
  (GOAT Gain), R316 DSpark, the R366/265/407 FMLM family, plan 635 `diffusion_diversity`
  (embedding-space batch diversity — a different diffusion, not conflated).
- Published frame: BD3-LM (arXiv:2503.09573, ICLR 2025 Oral — block discrete denoising diffusion
  × AR); frequency-guided candidate filtering (arXiv:2604.13634); llama.cpp draft-filter RFC
  (discussion 25219) — the draft-filter concept class exists.

## §1 LatCal — corroboration, no fusion (downgraded per verdict round 1)

What matches: `LatCalMatrix` holds 4 values in a 2×2; the RGBA head (K=4) has K(K−1)/2 = 6 pair
tables. Aesthetic only.

Why the proposed transport law DISSOLVES (three independent reasons, each fatal):
1. **Transport is already deterministic without LatCal** — raw f32 bytes load bit-exact on any
   arch (IEEE decode is deterministic); BLAKE3 + the Merkle freeze-envelope story (riir-neuron-db)
   already provides integrity + lineage. Fixed-point encoding adds nothing to transport
   determinism; its home is on-chain ARITHMETIC (value composition under commitment), which no
   byte-patch lane performs.
2. **The Lean theorem does not say what I wanted it to say** — `latcal_fixed_roundtrip_tolerance`
   bounds round-trip over Reals for `isClean` values (already within `EPSILON_SCALED` of a grid
   snap). Quantizing ARBITRARY weight-derived f32 onto the 1e-6 grid carries up to 5e-7 absolute
   error — a LOSSY SURFACE, governed (if ever used) by the house lossy-surface promotion rule,
   never by the theorem.
3. **Shipping tables does not make the client deterministic** — the client still runs the trunk
   forward and the `W_c·h` stacked GEMM on-device; those float computations drift across arch
   (the Issue-940 reduction-order class) regardless of how the tables arrived. The ports' own x86
   gap is a COMPUTATION gap, and no transport encoding closes it.

Verdict: **aesthetic match + corroboration of the existing freeze/thaw + BLAKE3 law — NO LatCal
fusion.** No chain-side file; if a future lane ever needs committed on-chain arithmetic over
model artifacts, THIS note is the pointer, and the lossy-surface rule governs any grid snap.

## §2 Dist-lane readiness — corroboration of 710 + one readback design claim

"riir-infer-diat" read as `riir-infer-dist` (disclosed; if a new lane was meant, this section is
its seed). Plan 644 deliberately covers no device posture (the 150k device arms measured losers,
Bench 1315), so this is a readiness spec, not a task:

- **Corroboration, not a new claim (round-2 correction)**: the fused head's within-pixel
  sample-independence — the stacked GEMM does not wait for stage c−1's pick — is ALREADY 710's
  stated advantage ("no inter-stage stall"). In dist vocabulary it means the head stage op has no
  intra-op dependency stall; across PIXELS nothing dispatches early (the hidden comes from the
  trunk forward over the previous pixel's bytes).
- **The dist-specific design claim (unmeasured)**: put the gathers + sample ON DEVICE inside the
  stage op — then the stage returns K bytes (3–4) instead of K·A logit rows, and the host reads
  back bytes, not logits. Device-side sampling is standard practice in GPU serving — the claim is
  about WHERE it fits in this engine: the fused form gets it in ONE stage op (a staged head could
  sample on device stage by stage too, paying K dispatches instead of one). Wire/readback cut,
  not a new technique.
- **Tables device-resident**: rebuilt at stage boot from weights, or loaded from a BLAKE3-pinned
  artifact (the EXISTING freeze law — §1); row gathers are device-friendly (L2-resident).
- **fp16 tables are a lossy surface** — per-family retention law if ever tried; fp32 stays the
  default (768 KiB at K=3/A=256, 1.5 MiB at K=4; `MAX_TABLE_BYTES` already governs).
- **Gated, not built**: wire transport, `dist_full_width` (plan 641) interplay, the f16-B twin —
  all issue 1329 Row 2 / 067 C7.

## §3 Diffusion dLLM — speculative, no consumer (downgraded per verdict round 1)

**The corrected score definition (rounds 1–2):** the pair tables are the ADDITIVE cross-channel
terms. The h-free score of a drafted triple (r̂,ĝ,b̂) is
`Σ_c b_c[ŷ_c] + T[1][0][r̂][ĝ] + T[2][0][r̂][b̂] + T[2][1][ĝ][b̂]` — the bias entries (h-free)
plus three SCALAR gathers, each indexed by the drafted TARGET class (T[c][c'] is an A-wide vector
over channel c's classes; summing vectors from different target channels — the round-1 form — was
wrong). It is an unnormalized learned affinity: a RANKING signal over candidate triples, never a
probability, never a verification — only the `W_c·h` term needs the verifier forward's hidden
state. Honest use: pre-rank/pre-prune candidates from a factorized drafter before the (batched,
expensive) verify forward.

**Why there is no consumer (the main case, not an edge case):** the chained head decodes each
patch jointly and exactly in ONE forward — within-patch, the exact joint IS the architecture.
A factorized drafter would matter only for FUTURE patches, and cross-patch structure is exactly
what the tables cannot see. **No factorized-within-patch drafter exists in the fleet**; the
pre-filter is therefore SPECULATIVE, NO CONSUMER — not a GOAT-tier candidate. (R634's shuffle test
Δ = γ_shared − γ_shuffled stays the pre-registered instrument IF a byte-patch factorized drafter
is ever trained; the affinity score's own GOAT cell, if ever run, must show pruned-candidate
acceptance gain at the L_eff-style metric, or the instrument dies.)

**The UTF-8 example is withdrawn**: code points are 1–4 bytes and do not align with 3-byte RGB
patches (many swaps cross a patch boundary), and continuation-byte legality is already checked for
free by the ports' deterministic UTF-8 transition mask — no learned tables needed. Any residual
table value would be semantic (language-level) affinity, which is the speculative part.

**Plan 614 is not-transferable (category error, round-1 correction):** it is Qwen3.8-27B DFlash2 —
~150k vocab, blocks of 8 tokens, no chained head. Pair tables at A≈150k are ≈2.25e10 entries per
pair — infeasible by four orders of magnitude. And the lane is **PARKED 2026-11-13** (C_K 1.204 >
1.09 park bar, `cc000676`; verified first-hand) — R634's "ACTIVE" wording predates the park.

**The training row (stands alone, verdict-gated):** a mask-diffusion variant of the pixel head —
patch-level discrete diffusion, the chained head conditioned on the observed-channel mask pattern
(2³ = 8 patterns), iterative confidence-unmask decode (the DSpark policy family). BD3-LM-shaped
(arXiv:2503.09573 — their structure; the delta is the exact factorized within-patch head + its
tables). Cells are nearly free (omni trainer: 400 steps < 1 s): AR-chained vs mask-diffusion-
chained on the same corpora — bpb, positions-per-forward, plus whatever joint-structure metric a
consumer would name. With Plan 614 parked and no factorized drafter in the fleet, this row has NO
current consumer either — it is a cheap-cells idea on the shelf, verdict-gated (the global gating
law: only credentials are owner-gated), filed so it is findable.

**How far can we go — the honest ladder:** modelless today = nothing actionable (no factorized
drafter to filter; decode policies = the existing DSpark family). Training cheaply = the
BD3-LM-cited mask-diffusion row above, consumer-less. Frontier dLLM serving (LLaDA/Dream/
Mercury-class) = out of scope for this stack (no lane, no seat in the decision-serving family).

## Fusion map (per-family rows)

| family | surface checked | verdict |
|---|---|---|
| refine | rulewright surfaces | not-transferable — no factorized-head drafter surface |
| rethink | ESC planes + encoder serving | not-transferable — no drafter head; no diffusion seat |
| instinct | `EscalateSpec`/seats | not-transferable — no drafter surface |
| reflex | engine + harness lanes | not-transferable — no spec-decode seat |
| game (riir-ai) | Plan 614 read first-hand this session | **not-transferable** — Qwen3.8-27B (~150k vocab, no chained head; tables infeasible at A≈150k) AND the lane is PARKED 2026-11-13 (`cc000676`); issue 1329 Row 2 gains §2's async-seam note after a claim |
| train (riir-train) | — | **deferred/speculative row** — BD3-LM-cited mask-diffusion pixel head; verdict-gated; no current consumer (Plan 614 parked, no byte-patch drafter) |
| chain (riir-chain) | `latcal.rs`/`latcal_fixed.rs` + the Lean theorem's isClean form | **corroboration only — no fusion** (§1); no chain-side file |
| infer (riir-infer) | `riir-infer-dist` stage seam + envs | **readiness spec** — §2; consumption via issue 1329 Row 2 / plan 644 T10 after a claim |

## Verdicts per thread

1. LatCal × [r,g,b,a]: **corroboration, NO fusion** — transport is already deterministic (BLAKE3 +
   freeze/thaw), the Lean theorem is clean-grid-only, fixed-point quantization of arbitrary f32 is
   lossy, and client computation drifts regardless.
2. Zero-copy/async/diat: **readiness spec + corroboration** — the within-pixel async seam is
   710's own sample-independence claim restated in dist vocabulary; the dist-specific design
   claim is the device-side gather-and-sample readback cut (K·A logits → K bytes); unmeasured.
3. Diffusion dLLM: **speculative roadmap, no consumer** — the affinity score is bias-only
   (ranks, never verifies); no factorized-within-patch drafter exists in the fleet; Plan 614
   not-transferable + PARKED; the mask-diffusion training row stands alone, verdict-gated;
   frontier dLLM serving out of scope.

## Routing (files this session)

- `katgpt-rs/.research/711_Chained_Head_Tables_LatCal_Transport_Diffusion_Fusion.md` — this note
  (research highwater 710→711, bump rides the commit; allocation + numbering gates at filing).
- NO edits to Research 710 / plan 644 / issue 1329 (post-AGREE discipline). §2's async-seam note
  extends plan 644 T10 / issue 1329 Row 2 only when a claim opens them. §3's training row lands in
  riir-train only if a consumer emerges — no file filed for it now (this note is the findable
  record).

## Weakest point (named)

The note has no measured positive result. The one design-grade claim (§2's device-side readback
cut — the stage returning K bytes instead of K·A logits) is unmeasured; the drain-tail gather cost
and the readback saving at real stage cadences are unknown. §1 and §3 are negative results: §1
because three independent facts dissolve the fusion (transport already deterministic; the theorem
clean-grid-only; client compute drifts anyway), §3 because the consumer does not exist and may
never (no factorized-within-patch drafter in the fleet, and the one external lane that might have
hosted the idea is parked). If a byte-patch drafter ever trains, the shuffle test + the affinity
score's own cell are the pre-registered instruments — until then this note's value is the record
that the question was asked and answered honestly.
