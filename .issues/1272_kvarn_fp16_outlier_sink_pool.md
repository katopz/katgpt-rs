# Issue 1272: KVarN fp16 outlier/sink pool — re-open the KV-exemption question at 2–3 bits

**Status:** open — T1+T2 LANDED (T1 2026-12-13 riir-infer 230c3b51c68f; T2 2026-12-14 riir-infer bd077af0f423; T3 the decisive cell run + T4 the falsifier adjudication remain, both league-gated on the Bonsai window). Filed from Research 159 §6 delta (2026-12-13, the vLLM RFC #46613 / PR #46812 re-visit); re-aims katgpt-rs Issue 919 T3's closed NO-GO at KVarN's operating point
**Claimed:** check-in@amo, 1797178040, expires 2026-12-15T16:07:20+00:00
**Claim renewal:** check-in@amo, 1797287074, expires 2026-12-16T22:24:34+00:00

## Premise

Upstream KVarN (vLLM PR #46812; official fork huawei-csl/KVarN, Apache-2.0) keeps a small
**fp16 outlier/sink pool** beside the quantized KV tiles; with the 4-bit-K budget split it carries
FP16-lossless AIME accuracy at `kvarn_k4v2_g128` (4-bit K / 2-bit V ≈ 3 bits avg).

**The class was already measured here — and closed NO-GO at Q8.** katgpt-rs Issue 919 T3
(closed 2026-10-07; `riir-infer/src/quant/kvq_ab.rs::ExemptQ8KvCache` — measured top-S channels
held at f16, zeroed out of their block's absmax) measured exactly this mechanism at 8.5 bpw and
promoted nothing; Research 605's adjudication names the cause: **QK-norm squashes per-channel
scale upstream of the cache, so the 487 Q8KV-gap premise does not apply on QK-normed archs.**
The upstream evidence base is Qwen3 models (QK-normed), and the league checkpoint is Qwen-derived
(QK-normed) — so the burden is on THIS issue to say why the answer could differ, not to assume it.

## Why KVarN's operating point might differ from 919 T3 (the three named deltas)

1. **Bit depth.** 919 T3 ran at 8.5 bpw, where the recoverable gap was tiny. KVarN operates at
   2–3 bits where the quantization error floor is far higher, and the paper's own decomposition
   (arXiv:2606.03458 §1.1/§1.2) says the dominant errors are TOKEN-magnitude errors — tile-level
   per-token scales, a different population than the per-channel massive activations 919 T3
   exempted.
2. **Coverage.** 919 T3 exempted CHANNELS only; 919 T4 tested sink constant FOLDING (pre-RoPE K
   context-dominated, cos 0.80–0.89 vs the 0.99 bar — NO-GO) and never sink-row EXEMPTION.
   Upstream's pool exempts outlier/sink ROWS too.
3. **Composition.** Upstream's pool rides on top of Hadamard + VarN whole-tile equalization — a
   different mechanism from the per-channel exemption alone 919 measured, and orthogonal to the
   VarN our codec already ships.

Expected class: another NO-GO on QK-normed archs unless the 2–3-bit floor changes the answer.
That is a legitimate outcome — this issue exists to measure it honestly, not to land a pool.

## Reuse, do not rebuild

- **Backend + harness:** `riir-infer/src/quant/kvq_ab.rs` — `ExemptQ8KvCache` + the
  `RawF32KvCache`/`Q8AbsmaxKvCache` arms, all under the `katgpt-types::QuantizedKVCache` trait
  with the pre-registered A/B bin. Add a 2/3-bit RTN arm beside the Q8 arms; do not write a
  second exemption backend.
- **Controls:** the falsifier MUST carry 919 T3's **seeded-random equal-budget exemption control**
  (measured set vs random set at identical bpw — isolates the measured diagonal, not the extra
  bits), plus the Bench-053 skip-VarN+group4 incumbent.
- **Census input:** the spike-census sidecars at `riir-infer/tests/fixtures/spike_census_kv/*.kvdiag.json`
  (Issue 919 T1's artifact; merge-drift artifact at riir-train Issue 614 T4).
- **The decisive run:** the deferred Issue-919 Bonsai ternary cell (`src/deltanet/ternary_kvq.rs`
  + the `spike_census_t3_kv_ab_ternary` bin) is essentially this issue's end-to-end arm — connect
  them rather than duplicating.

## Tasks

- [x] Extend the `kvq_ab` A/B harness with a 2-bit and 3-bit RTN arm (same `QuantizedKVCache`
      trait; tile-level per-token scale semantics as in `katgpt-kv/src/kvarn/`) — reuse, no new backend
      — **DONE 2026-12-13, riir-infer `230c3b51c68f`**: `KVarNRtnKvCache` in `riir-infer/src/quant/kvarn_kvq.rs` (symmetric
      pure-RTN pair: both streams at bits∈{2,3}, VarN FORCED off via `set_quant_mode` — the
      Issue-907 `quant_mode_override` knob, now forwarded by riir-infer's `kvarn_kvq_ternary`
      feature row; ungrouped `Some(0)` per-token/row scales; hadamard off) + the env-armed
      `T3_KV_RTN2=1`/`T3_KV_RTN3=1` arms in the decisive `spike_census_t3_kv_ab_ternary` cell
      (gemma cell-1 not wired: gemma-2-2b is RETIRED, riir-train Issue 617). 5 fixture gates:
      league byte pins (320,264)/(448,392) · varn-off+ungrouped posture pin at BOTH bits through
      the codec views · open-tile raw + closed-tile RTN floor band · width ordering rtn3≥rtn2 ·
      reset/pos contract. Cell-1 note: the gemma bin still compiles unchanged (feature-gated).
- [x] Add a sink-row exemption arm (outlier tokens held fp16 — the coverage delta 919 never tested;
      distinct from T4's folding) with the seeded-random equal-budget control
      — **DONE 2026-12-14, riir-infer `bd077af0f423`**: `SinkExemptRtnKvCache` (exempt rows ride a
      per-(layer, pos) f16 sidecar, the ZEROED row goes to the inner RTN cache — the tile never
      sees the outlier; disclosed K-side cost: zeroed slot can pull the channel tile zp/min down,
      min pollution — the falsifier measures the net) + `DiagKvCache::top_rows` row census +
      the `T3_KV_POOL=1`/`T3_KV_POOL_RAND=1` bin arms (equal-budget by construction, R via
      `T3_KV_POOL_ROWS`, random stream pinned seed ^ 0x1272) + the `T3_KV_G4=1` skip-VarN+g4
      incumbent arm (`new_g4_incumbent`, (2304,2304) B/FA-layer-token byte pin) + the
      PRE-REGISTERED G-P2 falsifier block in the bin (pool@b must beat BOTH g4 AND pool_rand@b
      on ppl AND MAD, or the second NO-GO vs 919 T3 records; parity = incumbent). Fixture gates
      11/11 + kvq_ab 6/6 + i1328 6/6; default lib 328/0; clippy -D clean both postures.
- [ ] GOAT cell on the outlier-dominant fixture: pool arms vs skip-VarN+group4 incumbent AND vs
      random-set control — G1 reconstruction + accumulation ratio (`kvarn/eval.rs` pseudo-decode),
      G2 store/dequant cost (bench 894/903 lanes), G3 no-regression at 4-bit
- [ ] Pre-registered falsifier: the pool must beat BOTH the incumbent and the random-set control,
      or it records a second NO-GO against 919 T3 and demotes (parity = keep the incumbent)

## Evidence

- RFC #46613: KVarN k4v2 = FP16-lossless on AIME-2026 (Qwen3-14B/30B-A3B; GLM-4.5-Air
  seed-for-seed); bit-matched TurboQuant-3bit −14.4 pts. (Upstream accuracy evidence is on
  QK-normed archs — see the 919/605 caveat above.)
- arXiv:2606.03458 §1.1/§1.2 magnitude-vs-directional decomposition (the pool's target population).
- Bench 053 (our GOAT — no pool, reconstruction-only evidence).
- katgpt-rs Issue 919 (HISTORY.md, closed 2026-10-07) + Research 605 status line (the QK-norm cause).

## References

- Research 159 §6 (delta 2026-12-13) · arXiv:2606.03458 · vLLM PR #46812 · RFC #46613 · RFC #44578
- katgpt-rs Issue 919 T3/T4 records + Research 605 (the standing NO-GO + its cause)
- riir-infer `src/quant/kvq_ab.rs` (reuse) · `tests/fixtures/spike_census_kv/` (census sidecars)
- Issue 897 (HISTORY.md — absorbed-scale negative, distinct mechanism: re-scaling vs exemption)
