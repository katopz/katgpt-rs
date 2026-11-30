# Issue 1255 — distillation lead: Streaming Attention Approximation via Discrepancy Theory (arXiv:2502.07861)

**Status:** OPEN — unowned LEAD (any research lane may claim per the claim-lease law; no lease taken at filing). Surfaced 2026-11-30 during the Serret arXiv:2604.00965 PASS close-out — delegated verdict AGREE round 1 (session aaa10151), rider 2: a lead parked inside a PASS-Redirect line on a different paper won't turn up in a later search.
**Claimed:** zed-m3-research, 1796055550, expires 2026-12-02T16:19:10Z

## Source

- Han et al., "Streaming Attention Approximation via Discrepancy Theory", arXiv:2502.07861 (May 2025). Cited by Serret [arXiv:2604.00965] §4 as the "streaming attention" reference. Otherwise ZERO hits workspace-wide (grep `2502\.07861|Streaming Attention Approximation|discrepancy theory` over all `**/*.md`, 2026-11-30, instrument-checked — same-scope greps hit for 2502.07864 / 2405.04434 / 2606.09079).

## Why it may matter here

- Topic: approximate attention over an unbounded token stream via maintained sketches with discrepancy-theoretic guarantees — KV-cache-side approximation carrying theory, and (per the Serret citation context) no trained model required: the modelless-compatible class this repo owns.
- Closest shipped substrate (grep-verified 2026-11-30): `katgpt-kv` (KV cache lanes), the QMC precedent QuasiMoTTo / `katgpt-spectral` (Sobol/low-discrepancy uniform sources, README key-results row: "QMC Belief Sampling G1–G6 ALL PASS"), the FlashMemory sparse-attention selectors (`katgpt-attn/flashmemory_*`, Research 436), and riir-infer's block-sparse prefill arm (`RIIR_PREFILL_SPARSE`).
- Domain route (research-skill routing rule): KV-cache/approximation primitive → katgpt-rs (this repo); any serving-consumer angle → riir-reflex comparison lanes.

## Tasks

- [ ] Read the paper (`https://r.jina.ai/https://arxiv.org/pdf/2502.07861`); classify Path 0 — closed-form/discrepancy-bound extractions vs anything training-bound.
- [ ] Vocabulary-translated cousin sweep BEFORE any verdict (sketch / coreset / mergeable summary / herding / discrepancy / streaming) — zero-hit greps void without a proven instrument.
- [ ] Verdict per the research skill: PASS (Redirect lines on the closest cousins) or Gain/GOAT filing; GOAT+ filings carry a proof path (fixture + falsification arm + pre-registered gate) or drop to issue-only.

## Notes

- Filed as a LEAD, not a claim: no `**Claimed:**` line, no owner gate involved. The boss re-fire backstop applies if it sits unclaimed.
- If graded PASS, the Redirect lines must still name this arXiv ID so future greps hit (the Serret precedent: the ID was invisible workspace-wide until 2026-11-30).
