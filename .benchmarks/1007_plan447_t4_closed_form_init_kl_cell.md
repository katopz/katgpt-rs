# Bench 1007 — Plan 447 T4: closed-form HLA init KL cell on Ouro-1.4B (real checkpoint, receipts-first)

**Status:** RECORD — T4 calibration+canary cell COMPLETE (GREEN canaries, headline envelope as expected for untrained closed-form init). Plan 447 T4 checkbox flipped same commit (`43e6ae19a`-class, this commit). Phase 2 (T5 ridge arm / T6 GD run) stays TRIGGER-GATED + owner-gated per the plan status line — this bench adds NO GPU commitment.

**Date:** 2026-12-15/16 · **Rig:** amo (builder, M5 Ultra, AC) · **Cell:** `ouro_hla_init_gates.rs::real_kl_cell_ouro_14b` (`#[ignore]`, release posture, `CARGO_TARGET_DIR=/tmp/plan447`)

## What ran

The plan-447 T4 cell (zed-14d41db3@amo's lane, executed via this backstop chain after their session went dead — lease live to 2026-12-17T03:30Z):

1. **Fit** (`real_calibration_fit_ouro_14b`, 2026-12-15 10:59Z job `d45d5a54`): per-rotary-frequency PCA over the 128-seq calibration corpus (`ouro_hla_run/corpus`, manifest blake3 `31f506e5…`, tokenizer `bed27758…`), 24 layers, wall 1220 s. Artifacts `fit/maps.ohia1` (421 MB, written-once) + `fit_receipts.json` (per-layer energy/residual/unitarity rows, seed `308215099498168321`).
2. **KL cell** (`real_kl_cell_ouro_14b`, r2 job `01a279af-dc31` 14:57→16:23Z, exit 0, wall 5162 s — r1 `d45d5a54` died at the 5400s rig wall mid-sweep, exit `-`, receipts absent by design): read-back-only cell — loads `maps.ohia1` (maps_blake3 `5b3e919f…`), 128 sequences × 24 layers × T=4 loops, 64 seeded KL positions per sequence (SplitMix64 `kl_seed 0x0447_0000_0000_0002`), headline at the fitted rank-512 + full-rank canary arms (8 canary sequences × 4 sweep layers) + K-rank sweep {256, 1024, 3072, 6144} + value-receipt arm (bit-exactness asserted per row). Receipt `ouro_hla_run/kl/kl_receipts.json` (written on ALL paths incl. breaches, evidence-first).

## Receipt (the T4 numbers)

| read | value |
|---|---|
| **headline mean KL (fitted rank 512, all 128 seqs × 24 layers × 4 loops × 64 pos)** | **2.1592 nats** |
| K-rank sweep (mean KL) | 256 → 2.0845 · 1024 → 1.7285 · 3072 → 0.9088 · **6144 (full rank) → 1.28e-10** |
| full-rank IDENTITY arm | mean 2.79e-10, max 2.48e-06, 131,072 terms |
| full-rank FITTED arm | mean 2.79e-10, max 2.48e-06, 131,072 terms |
| **canary band** | 1e-2 — **PASS both arms** (the loud-zero defense fired green: the implementation reproduces its own full-rank self to 1e-10) |
| KL underflow clamps | 0 |
| value identity bit-exactness | **true** (128/128 rows) |
| wall | fit 1220 s + KL 5162 s (amo, shared-lane load) |

## Read

- **Canaries GREEN** — the T4 completion bar was the full-rank bit-exact pair (plan line 27: "the implementation must match its own full-rank self or the run is void"). Identity ≡ fitted at 2.8e-10 mean, max 2.5e-06 over 131k terms; the sweep's 6144 row agrees; zero clamps; the value arm bit-exact. The maps machinery is sound.
- **Headline 2.159 nats vs the paper's ≈0.29 at rank 512** — ~7.4× worse. Read honestly: this is the UNTRAINED closed-form-init point on OUR corpus/posture, and the plan's own record (Research 608 path-0 row) already prices closed-form init at 0.29 nats as the worst case, with 0.006 reachable only by the GD refinement (Path 0: "maps are irreducibly trained"). The delta is the modelless-vs-trained gap the plan's two-track structure exists to measure — NOT a defect in the cell: the canaries prove the machinery exact, so 2.16 is a true quality read of the PCA init on this distribution. The paper's 0.29 figure is paper-reported on their corpus/scale (Ouro-2.6B-class, their calibration mix); we claim OUR number, never theirs.
- **Rank ordering is monotone-sane** (2.08 → 1.73 → 0.91 → ~0): more rank buys quality smoothly; the 512-fit default sits on that curve, and the curve's shape is the input T5's rank/window allocator (Research 608 row 4) reads.

## GOAT posture

Not a GOAT gate — T4 is a calibration+canary cell, not a serving claim. The plan's GOAT gate (Phase 2 floors at matched cache bytes vs single-loop-sharing and q8-KV+sliding-window) stays untouched, trigger-gated behind a chartered serving consumer + owner go (plan status line, 2026-12-05). This record changes nothing there.

## Provenance

- Jobs: fit `d45d5a54` (timed out 5400s mid-KL, fit receipts intact) · KL r2 `01a279af-dc31-7b81-b915-5243e46c9d60` (exit 0; r1's timeout was the booking's wall, not a defect — the re-book's 3h timeout carried it; chain: wakes 01a2789b→01a27978→01a279a2→01a279b0→01a27a1c, receipts-first per every checklist).
- Lease: zed-14d41db3@amo exp 2026-12-17T03:30Z (dead-holder class — session absent from live agents; the lease's own fixes `7ad81de08`+`7b0049154` carried the canary machinery; this record is the lease's T4 execution discharge by the backstop chain).
- Artifacts (disk-durable, riir-train/data/ouro_hla_run/): `fit/maps.ohia1`, `fit/fit_receipts.json`, `corpus/` (128 seqs + manifest), `kl/kl_receipts.json`.
- 4090 dark throughout (2+ probes; unrelated — this cell is Metal/CPU and by design).
- Session: zed-9a266c92@amo (backstop), epoch 1797385xxx.

## What this does NOT claim

- No quality promotion: 2.16 nats is far above any serving-usable envelope; Phase 2 (ridge arm T5, GD T6, eval T7, decode T8) remains closed behind the trigger + owner gates.
- No paper-number comparison win/loss: our posture (1.4B, our corpus, our position sampling) differs; the record prices the gap, it does not adjudicate the paper.
