---
name: specdec-verify
description: Verification gates for integrating or tuning a speculative-decoding or multi-token-verify lane in an inference engine — parity, rejection, rollback, tree and measurement discipline to run before any speedup number is trusted
---

# specdec-verify

Procedure for agent lanes adding or tuning a speculative-decoding lane (draft/verify, tree verification, self-speculation, MTP blocks) in an inference engine. Transcribed and adapted from the NVlabs/SoloSpec agent handoff docs (`docs/BEST_PRACTICES.md`, `docs/SGLANG.md`, `docs/VLLM.md`) @ `aa145d6dd803230bbb76cb178a88358a56f60d4c` — NVIDIA-original code MIT, patch modifications Apache-2.0; adapted to this fleet's gates (bench box-state provenance, determinism law, claim leases). Trigger fires BEFORE any speedup or accepted-length number is quoted from the lane.

## The order (each gate can fail the lane)

1. **Pin the baseline.** A tuned autoregressive baseline on the SAME target weights, tokenizer and precision, same device. Record adapter/head/engine revisions, draft block width, carry inputs, sampling settings by digest. No specdec number without its AR twin.
2. **Greedy parity first.** One greedy request through the specdec path and through plain AR; the committed token IDs (including EOS) must match. Near-tied logits may resolve differently at block vs single-token scoring — a mismatch needs the replay protocol (step 6), not a shrug.
3. **Forced-rejection arms.** Force rejection at the first position, a middle position, and full acceptance. After each: re-prefill the committed prefix and compare its next logits with the running verifier's. On hybrid targets (recurrent/conv layers) also compare the recurrent and convolution state — draft state stays separate until commit, and rejection restores it along with KV.
4. **Stop and budget edges.** Place a stop token inside an accepted block; run output limits one below, at, and one above that position. Check raw IDs, returned count and finish reason; count a verifier bonus token exactly once. Repeat with EOS inside a block and a one-token budget.
5. **Sampling controls.** Exercise every advertised control on a prompt where it changes plain AR output (strong token bias, repetition penalty, a one-answer grammar). Unsupported settings must refuse BEFORE streaming starts with a typed error, and a valid request must still work afterward. Seeded requests repeat identically after unrelated traffic; unseeded requests must show no accidental seed reuse. Parallel choices need per-choice seed streams, never a shared stream.
6. **First-mismatch replay.** At the first greedy mismatch, save the common prefix and the top two target logits; replay the prefix three ways (fresh prefill, single-token decode, block verification). A tie there is a numerical-precision lead, not a race.
7. **Tree branch replay.** Give a pending root two children, attach a grandchild to each; verify each branch against an independent causal pass on its own prefix; change one branch's node and check the other's logits stay within tolerance; force the verifier to commit the non-preferred branch and check the next logits against a fresh prefill. Repeat with a second same-shape tree to exercise graph replay. Sibling isolation is the gate: no branch may see another's keys.
8. **Ragged and captured postures.** Test a ragged request after a full captured block to catch stale rows; swap two requests with different prefix lengths in eager and captured modes; on concurrent-capable ports, cancel or preempt one request and verify the other's output and cache ownership.
9. **Trace records.** Per verifier round, record request ID, proposed IDs, scorer's parents, parents the verifier consumed, committed IDs, stop reason and backend. Use only synthetic or openly shareable prompts in published traces.
10. **Measurement.** Warm both postures; same prompts, limits, concurrency, device. Prefill and decode measured separately; report committed tokens per verifier call, milliseconds per call, decode tokens/s and end-to-end tokens/s; state how bonus tokens and clipped terminal blocks are counted. Check output lengths and EOS rates when interpreting a speedup — a faster drafter that changes length distribution is a quality regression wearing a speed number. Box-state provenance rides every quoted latency figure (the fleet bench-preflight discipline); tuned-AR comparison happens at the intended concurrency, not just batch 1.
11. **One optimization at a time.** Profile draft, verify and commit separately; sweep one control (tree width, expert count, block size) per run; after each change recheck the verifier logits after rejection and the output-length distribution on the same prompts.

## Fleet hooks

- Greedy stream identity gates: the riir-infer G1-T1 pattern (bit-exact greedy stream vs plain greedy from the same reset+prefill state) is the reference shape for gate 2.
- Determinism: any sampling noise keyed for replay must be keyed on (seed, position, id) shared by draft and verify — the corpus's `gumbel-noise-keyed-seed-position-id-shared-draft-verify` law.
- Lossy draft levers (lower precision, shared experts, sparse attention) are legitimate ONLY under exact verification; retention is per-family and measured, never assumed.
- Claimed-but-stopped lanes and speedup claims route through the standing lease + verdict gates like any other perf claim.

## Exactness falsifier designs (permalloy @ `1f271380469ae04d461389d03a1b9ee9104951c8`, MIT — three tests + one law, added 2026-12-27, gate session `8e28c8d0`)

Permalloy (0xbyt4's Zig/Metal fork of mote) carries four specdec-exactness shapes none of the eleven gates above pin. Transcribe the DESIGNS, never the source:

1. **Guesser-drafter exactness test.** Run 300+ trials where the DRAFTER is an unrelated random guesser; the plain and drafted token slices must be equal (`expectEqualSlices`), AND a liveness floor must hold (`stood > 1000` — the test ran forwards of several tokens, never a green zero). This proves distribution-exactness INDEPENDENT of drafter quality — a trained-drafter test can pass for the wrong reason.
2. **Drop-bias chi-square negative.** The biasing side must be PROVEN, not asserted: 300k trials with a deliberate post-draw exclusion (drop drafts below a chance cut) reads chi² > 16.3 (the 0.999 point at 3 dof), the exact side < 16.3. A negative test that fails to detect the violation is a broken oracle.
3. **The scheduling law — schedule on the distribution, never the drawn sample.** Verbatim (permalloy `state.zig`, the `draftStepwise` tail): "Drafts drawn for speculative sampling all go into the forward. A draft left out for its value (its chance under the head, or the drafts after it) would bias the tokens: the acceptance rule is exact only for a draft that is verified whatever it is. Whether to draw one more may depend on the drafts before; leaving one out may not." Scope: this binds SPECULATIVE SAMPLING only — greedy drafts, and drafts that stand only when the row's own draw gives them, may be dropped.
4. **Runtime acceptance audit = bench-build only.** The per-row `p(draft)·q(draft)·min(p,q)·stood` audit (`PERMALLOY_PQLOG` shape — over many rows the stood share must match the mean of min(p,q) under the exact rule) belongs in a BENCH build that reads tuning knobs, never the shipped product: the product binary stays measurement-free by construction (permalloy's two-build split).

Pair with gate 5 (sampling controls): a lenient acceptance knob must refuse under an exact profile (permalloy: "Under `--profile exact` only 1 is allowed") and print its measured distortion beside itself when enabled (their TV-distance bound: the lenient rule's added standing chance equals the TV distance, exactly).
