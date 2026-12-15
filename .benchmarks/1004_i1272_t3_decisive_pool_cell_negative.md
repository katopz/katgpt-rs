# Bench 1004 — Issue 1272 T3: the decisive KVarN pool cell — the pre-registered falsifier FIRED (second NO-GO vs 919 T3)

**Verdict: CLOSED NEGATIVE 2026-12-15.** The fp16 outlier/sink-row pool loses at BOTH its operating
bits on the decisive cell (Ternary-Bonsai-2.5-27B-PQ2_0); per the pre-registered rule the class
**demotes — parity = keep the incumbent (skip-VarN+grouped-g4 / Q8KV)**. Nothing to demote in code:
every arm stays opt-in measurement machinery (`kvarn_kvq_ternary`), never promoted.

## Pre-registration (the authority)

The falsifier was written into `.issues/1272_kvarn_fp16_outlier_sink_pool.md` at filing
(2026-12-13) BEFORE any run: *"the pool must beat BOTH the incumbent (skip-VarN+group4) AND the
random-set control, or it records a second NO-GO against 919 T3 and demotes (parity = keep the
incumbent)"*. The run executed that rule; no post-hoc judgment was exercised.

## Cell

- `spike_census_t3_kv_ab_ternary` (riir-infer develop `bd077af0f423`), bmo **exclusive lane**,
  2026-12-15 02:19:43Z → 02:32:34Z, exit 0 (~13 min wall).
- Model: Ternary-Bonsai-2.5-27B-PQ2_0 — 64 layers (48 GDN / 16 attn), kvd 1024, hadamard fold.
- Protocol: cal 984 / eval 983 scored, seq_len 512, S=2 by max, seed 919 (harness defaults —
  the pre-registered protocol).
- PROVENANCE: bmo (M5 Ultra, AC, exclusive lane = solo), disk 501 GB free at booking.

## Arms (ppl; lower is better; f16 ceiling 4.8774)

| arm | posture (B/FA-layer-token) | ppl |
|---|---|---|
| plain / f16 | — (HybridCache / RawF32) | 4.8774 / 4.8774 |
| q8 | 2304 | 4.8804 (Δ +0.0030) |
| **g4** (the incumbent) | skip-VarN+grouped-g4 @2 — 2304 | **4.8835** |
| k4v2 | K@4-varn 612 + V@2-ungrouped 264 = 876 | 4.9670 (Δ +0.0896) |
| rtn2 (T1 floor) | ungrouped @2 — 584 | 5.0304 |
| rtn3 (T1 floor) | ungrouped @3 — 840 | 4.8916 |
| **pool2** (T2) | rtn2 + R=4 f16 rows (+64 B) | **4.9905** |
| pool_rand2 (control) | same budget | 5.0336 |
| **pool3** (T2) | rtn3 + R=4 f16 rows (+64 B) | **4.9011** |
| pool_rand3 (control) | same budget | 4.8918 |
| exempt / exempt_rand | Q8 + 2 channels f16 @9.5 bpw | 4.8798 / 4.8792 |

## The falsifier verdicts

- **G-P2@2: FAIL — loses to the g4 incumbent** (pool2 4.9905/MAD 0.06585 vs g4 4.8835), though it
  DID beat its random control (5.0336/MAD 0.09635) — the measured diagonal carries signal at 2
  bits, but the g4 champion machinery dominates the whole budget class.
- **G-P2@3: FAIL — loses to the random control** (pool3 4.9011/MAD 0.02632 vs pool_rand3
  4.8918/MAD 0.03164). At 3 bits the RTN floor alone (4.8916) is within +0.014 of f16 — the pool
  adds nothing the floor doesn't already give.

Both arms fail the BOTH-conditions rule → **second NO-GO vs 919 T3 recorded; demote; parity =
incumbent.** Consistent corroboration: G-MAIN (the 919 T3 lane itself, Q8 + channel exemption at
8.5 bpw) read NEGATIVE again (exempt 4.8798 vs exempt_rand 4.8792) — 605's QK-norm cause stands at
every depth measured.

## Side findings (routed, not adjudicated here)

- **G-K1 k4v2 FAIL** (i1328's pre-registered bar): Δppl(k4v2) = +0.0896 vs bar ≤ 0.0803 — the
  challenger's accuracy bill exceeds the bound (G-K0/K2/K3 PASS). Routed to the i1328 lane —
  not this issue's verdict.
- **Addendum 2026-12-15 (i1328 lane's adjudication, riir-infer `4f9dc6f5`)**: the arm this cell
  exercised is the backend DEFAULT k4v2 posture — V@2 UNGROUPED (census finding 2), NOT the
  task-2b grouped g128 variant (env-armed `T3_KV_K4V2_G128=1`, not set here). The exact +0.0896
  match is the known Bench-1334 ungrouped FAIL reproducing CROSS-BOX (amo Bench 1334 + bmo
  bench 1004 — two-box evidence); the g128 grouped posture itself PASSES all its bars
  (riir-infer Bench 1335, G-K1 +0.0225). The FAIL attribution here is the ungrouped posture
  only; the i1328 issue carries the corroboration row.
- Measured-vs-random ROW overlap 0/32 (and channel overlap 0/32) — the census-selected outliers
  and the seeded-random picks shared nothing, and it did not matter: neither lane beat the
  incumbent.
- The g4 incumbent costs 2304 B/FA-layer-token ≈ the whole Q8KV stream; rtn3 delivers
  comparable quality (4.8916 vs 4.8835) at 840 B (2.74×) — the 1272 T1 floor arms remain the
  interesting storage lever, independent of the pool question.

## Machinery of record

T1 riir-infer `230c3b51c68f` (`KVarNRtnKvCache`, `T3_KV_RTN2/RTN3` arms) · T2 riir-infer
`bd077af0f423` (`SinkExemptRtnKvCache`, `T3_KV_POOL/POOL_RAND/G4` arms, the pre-registered G-P2
block, `DiagKvCache::top_rows`) · cell job `01a276a9-f038-7263-b773-7c3dcf969b9a` on bmo (rig log
`~/.agent-mail/jobs/logs/01a276a9-f038-7263-b773-7c3dcf969b9a.log`, cell log `/tmp/i1272-t3-cell.log`
on bmo). Issue file removed at close — this row + the HISTORY row are the record.
