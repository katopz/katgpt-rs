# Issue 1279 — recirculation IT-recalibration joint cell (arXiv:2608.17981 v3 reopen falsifier)

**Status:** CLOSED — GATE A FIRED (the negative extends; Bench 668 Run 4, 2026-12-18). At T* = 1.5 no register-A recirc cell beats its own-T* baseline (harm, monotone in alpha; none beats it at all), pairs {PT-optimal, IT-deep} both harmful, the recalibration posture does NOT rescue recirculation on gemma-2-2b-IT. Register-B sub-3% longform gains recorded as a register split, not a flip; the DIRECTION-not-magnitude caveat stays binding. Lane closed at every reachable posture on this substrate; re-open only via the pre-registered secondary legs (paper-register harness = Run 3 pending; base-model cell = BLOCKED owner-side).
**Lease closed:** katgpt-rs-cc@amo, 1797569472, was expires 2026-12-20T04:51:12Z — claimed (d449be695) + the full T0-T5 arc landed same session (T1 riir-ai `79453bbd4`; driver `bb278e7e1`; cell job `01a28783` exit 0; the verdict above + Bench 668 Run 4).
**Progress (2026-12-18, katgpt-rs-cc@amo):** T1 LANDED riir-ai `79453bbd4` (RECIRC_POC_TEMP + RECIRC_POC_SRC/DST, default byte-identical; clippy -D on the test target green). T0 NO-OP — `gemma-2-2b-it-f16.gguf` + tokenizer already restored on disk (mtimes Oct 22-23; the retirement's restore one-liner was run by an earlier lane). Driver committed riir-ai `bb278e7e1` (`scripts/i1279_joint_cell.sh` — the pre-registered grid, T* argmin in-script). T2-T5 compute cell QUEUED: amo exclusive job `01a28783-11b3-7f20-8d5d-210f4d04fb41` (est 2h; waits for a quiet amo per the benchmark law) — gate read (T5) adjudicates from its outputs on arrival.

Paper v3 (2026-09-28) carries what the Bench 668 negative (2026-08-19) predates: the IT benefit
is posture-mediated — 3–20× larger than PT **after confidence recalibration** (Haller
independent replication, v3 footnote 3; families incl. **Gemma2**), with IT-specific DEEP layer
pairs ({33,28} of 34 on Gemma3-4B-IT ≈ 0.97L→0.82L — "response selection" class, not state
tracking). Our 12/12-harmful negative ran gemma-2-2b-**it** at T=1 on the PT-optimal pair
(11,4); the recalibration × IT-pair JOINT posture was never armed (temp-1.2 ran alone).
Gemma2 appearing in Haller's IT-benefits list makes our negative vs the current paper an
explicit, unresolved contradiction — this cell is its cheapest discriminator.

## Why this cell
- Same harness (`../riir-ai/crates/riir-poc/tests/recirculation_poc.rs`), same model register
  (gemma-2-2b-it-f16), session scale (comparable to Runs 1–2), triage-first on register A.
- Either outcome is decision-content: Gate A extends the negative across the last untested
  axis (clean close of the lane on this substrate); Gate B flips it (concrete adoption posture
  + the Bench 668 paper-scale leg finally collected).

## Tasks

- [ ] T0 — restore the model: `gemma-2-2b-it-f16.gguf` was retired from local disk
      2026-10-07 (riir-train Issue 617, closed; restore one-liner in riir-train AGENTS.md):
      `cd ../riir-train && ./scripts/data_backup.sh pull data/gemma-2-2b-it-f16.gguf`
      (~5 GB; 389 Gi free on m3 at filing). Tokenizer path likewise (`TOKENIZER_MODEL`).
- [x] T1 — harness knobs (riir-poc, default byte-identical): add `RECIRC_POC_TEMP`
      (softmax temperature for the NLL/ppl read, default 1.0) and `RECIRC_POC_SRC`/`RECIRC_POC_DST`
      explicit pair override (today only `RECIRC_POC_DST_SHIFT` exists; the pair is hardcoded
      `RecircPair::for_depth`). Keep every existing arm's bytes identical at defaults.
- [x] T2 — baselines (register A, 2×96 tokens/arm as Runs 1–2): T ∈ {1.0, 1.2, 1.5} →
      T* = argmin ppl (v3 C.2 finds T>1 ideal; our temp-1.2 arm measured +25–37%).
- [x] T3 — joint recirc × T* (register A): pair (11,4) × α ∈ {0.07, 0.15}; pair (25,21)
      (IT-deep ≈ 0.96L→0.81L of 26) × α ∈ {0.07, 0.15}.
- [x] T4 — pair-axis isolation: pair (25,21) × α=0.10 × T=1.0 (separates the deep-pair
      effect from the recalibration effect).
- [x] T5 — read the gates on register A; run register B only if any cell is borderline
      (within ±2% of baseline) or better (confirmation register), else the direction call
      stands on A alone (the recorded session-scale caveat stays binding: DIRECTION, not
      magnitude).

## Gates (pre-registered — do not retune after reading results)
- **Gate A (extend-negative):** at T*, NO recirc cell beats its own-T* baseline by >1% →
  the negative EXTENDS: "harmful on gemma-2-2b-IT across T ∈ {1, T*} × pairs
  {PT-optimal, IT-deep}"; append the table to Bench 668; the lane closes at every reachable
  posture on this substrate. Re-open only via the secondary legs (base-model cell — Qwen
  route needs a new `causal_validation` forward, Research 492 update (6); or a
  paper-register harness: 1024-token windows, prose corpora).
- **Gate B (flip-positive):** ANY recirc cell beats its T*-baseline by >1% → the
  IT-recalibration posture is real on our substrate; re-open per Bench 668 conditions —
  run the WINNING posture at paper scale (`RECIRC_POC_WINDOWS=50
  RECIRC_POC_WINDOW_TOKENS=512`, both registers) before any adoption talk; the Phase 5
  belief-recirculation fusion trigger re-arms only after that scale leg passes.

## Cost
- T0 restore ~5 GB + 8 configs on register A (3 single-stack ≈ 5 min each, 5 dual-stack
  ≈ 10 min each) ≈ 65–80 min of compute on m3, split into <30 m commands (m3-legal).
- T1 is a ~30-line riir-poc change, gated `#[ignore]`-test posture unchanged.

## Non-goals
- No Qwen3.5-0.8B-Base cell here (needs a new patched forward — Research 492 update (6)).
- No katgpt-core changes: the `recirculation` operator ships as-is (opt-in, Bench 668);
  this issue is measurement only.
