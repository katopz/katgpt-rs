# Issue 1268 — NS matmul blocked-kernel band ends at r=256; the 256 < r ≤ 1024 class runs serial per-dot (~13× cell slowdown measured)

**Status:** OPEN — filed 2026-12-11 from the riir-train Plan 493 SimpleHC cell lane (zed-c3de0ded@m3). Evidence measured today on amo (Apple M5 Ultra, 30 cores); repro posture and numbers below.

## The gap

Two thresholds leave the `256 < r ≤ 1024` matrix band on the slowest path from both sides:

1. **katgpt-rs** `crates/katgpt-core/src/newton_schulz.rs`: `matmul_symmetric` (L603) and `matmul_nn` (L678) take the blocked 8-wide kernel only when `16 ≤ r ≤ 256` (`use_blocked = (16..=256).contains(&r)`); **larger r falls to the "scalar fallback for large r"** — one full-length `simd_dot_f32` per output element, and in `matmul_nn` a full B-transpose then per-dot, zero register reuse across the j-loop.
2. **riir-train** `crates/riir-train-engine/src/optimizer_lora_muon.rs`: `MUON_PARALLEL_THRESHOLD = 1024` (L1203) gates the Issue-401 rayon Gram + matvec path; `rows < 1024` runs the serial `simd_outer_product_acc` loop and serial per-row matvec.

Consequence: every muon step at C=704 (the Plan 493 / phase7b 4M-floor cell class) pays ~12 GFLOP per layer per step on effectively ONE core — the Newton-Schulz Gram + 5 NS iterations dominate.

## Measured (2026-12-11, amo)

- Cell step pace at C=704, ns_iters=5: **~2.0 s/step** (probe: 3 runs × 100 steps = 631 s wall incl. overhead, job `e837d837`; effective ≈ 42 GFLOPS ≈ one M5 core's NEON).
- Extrapolated: 2000-step run ≈ 67 min; the 9-run classify3 cell ≈ 10 h (infeasible for a micro cell; the r3 attempt produced zero per-run output in 112 min before cancellation).
- `RAYON_NUM_THREADS=16` in the job env changed nothing material (the parallel paths never fire at r=704 — consistent with (2)).
- Same binary on m3 (M3 Max) under a multi-thread posture completed runs ~13× faster (log evidence, riir-train-i493 lane) — the gap is thread count on the serial band, not silicon.

## Proposed fix (GOAT-shaped, both halves)

- **katgpt-rs half:** extend `matmul_symmetric`/`matmul_nn` coverage above 256 (raise the blocked band's ceiling or add a blocked large-r path with the same accumulation ORDER — the Issue-940 fold-order law binds: the blocked kernel must reproduce the exact per-row sequential dot order, or the change is behind an order-preserving proof).
- **riir-train half:** lower `MUON_PARALLEL_THRESHOLD` (1024 → ~512) so r=704 takes the Issue-401 parallel Gram/matvec path; the path's determinism guarantee (thread-order-pinned sequential reduce) is already tested.
- Gates: G1 bit-identity vs the current path at r=704 (same f32 accumulation order — either prove it or pin the demote), G2 perf bar at C=704 ns_iters=5 (pre-register: ≥5× wall on the Gram+NS section, single-box quiet), G3 no-regression at the existing 16..=256 and >1024 postures, G4 alloc census unchanged.

## Consumer note

Filing from the Plan 493 lane; the fix un-blocks every 256<r≤1024 muon cell fleet-wide (the 4M-floor micro-cell band). Riir-train cross-ref lands in `../riir-train/.plans/493_simplehc_residual_arm.md`'s orchestration record.

**Claimed:** zed-32e3db3b@amo, 1796972900, expires 2026-12-12T07:30:00+00:00
**Progress 2026-12-11T07:4xZ (the claim session): the katgpt-rs half is DONE-NEGATIVE with evidence — the naive band lift (256→1024 at all four sites) FAILED its own G1 gate and was REVERTED same session.** The falsifier: `blocked_dot8_neon` accumulates EIGHT independent 4-lane FMA accumulators (chunks = len/4) reduced by `vaddvq` (a 4-way tree), while `simd_dot_f32`'s NEON backend runs FOUR accumulators over len/16 groups with a different reduction tree — same product sequence, different add reassociation, so the two postures diverge in the last ULPs and beyond (measured: thousands of elements differ on a 256×256 fixture, bounded < 1e-5 relative — reassociation noise, not garbage, but NOT bit-identical). Per the issue's own law ("reproduce the exact per-row sequential dot order, or the change is behind an order-preserving proof") there is no proof and the lift is refused. The pin test `tests/i1268_serial_band_bit_identity.rs` (2 gates, debug AND release green, clippy -D clean, 2542 lib green) now PINS the divergence + the unchanged >256 fallback authority, so any future "just raise the number" reds by construction. Re-open bar for the katgpt-rs half: a rewrite of the blocked kernel to match the per-dot reduction order exactly (a real kernel change, never a predicate edit) + this gate re-run as the bit-identity proof. The TRAIN half (MUON_PARALLEL_THRESHOLD 1024→512, the Issue-401 path is thread-order-pinned deterministic) proceeds in riir-train — that is where the C=704 gain actually lives.
