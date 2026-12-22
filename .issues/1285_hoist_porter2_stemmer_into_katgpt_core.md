# Issue 1285: Hoist the Porter2 (Snowball English) stemmer into katgpt-core — kill the two-leaf duplication

**Status:** Open — claimed
**Claimed:** zed-b260a8a3@amo, 1797968299, expires 2026-12-24T19:38:00+00:00
**Routing:** katgpt-core generic-text lane (`crates/katgpt-core/src/`), opt-in feature `snowball` — leaf repos consume, never fork
**Source:** riir-infer Issue 1360 / riir-neuron-db Issue 656 (the Racine distill, arXiv:2612.31336, Research 069)
**Date:** 2026-12-23

## Problem

The Snowball (Porter2) English stemmer now exists as TWO independent copies of the same
648-line spec port:

- `riir-neuron-db/src/snowball_english.rs` (Issue 656, the BM25 `SnowballTokenizer` lane,
  commit `bd86105`)
- `riir-infer/src/snowball_english.rs` (Issue 1360, the N3 rung of the retrieval
  normalization ladder, commit `a0b55c10`)

Both repos are leaves over katgpt-core with **no inter-dep edge between them** (ndb's only
cross-repo dep is katgpt-core; riir-infer is upstream of the engine and forbids `riir-*`
deps) — so the duplication was structural at landing time, and both landing notes record
the same remedy: hoist the stemmer into katgpt-core behind an opt-in feature and let both
lanes consume it. This is the goat-audit DRY class (duplicated substrate in `riir-*` that
should consume katgpt-core), filed while the copies are fresh and byte-identical-lineage
(same spec transcription session line), before any drift can open between them.

## Deliverables

- [ ] **T1. katgpt-core feature `snowball`** (opt-in, zero new deps): move the Porter2 port
  to `crates/katgpt-core/src/snowball_english.rs` (or `text/snowball.rs`) unchanged — the
  port is already zero-dep, ASCII-only, deterministic, and carries its own 140+-row
  official-sample fixture battery from the ndb landing. Public API: `pub fn stem(word:
  &str) -> String` (and `stem_into` if the hot lane wants zero-alloc). G1: the existing
  fixture battery moves with the file and passes.
- [ ] **T2. Consumers re-point:** `riir-neuron-db` (bm25 `SnowballTokenizer`) and
  `riir-infer` (`text_norm` N3 rung) switch from their local copies to
  `katgpt_core::snowball_english::stem` behind their existing opt-in features
  (`snowball_tokenizer` / `text_norm` respectively). Delete both local copies in the same
  commit as the consumption lands (never keep a shim). Each repo's parity fixture battery
  re-runs at its own posture (the shared port makes drift impossible by construction).
- [ ] **T3. katgpt-rs gates:** feature row in the default block? NO — opt-in only (the
  feature-flag discipline: no consumer = no default). `README`/`count_features.py`
  surfaces + the workspace population sweep pick it up via the standing gates (run
  `./scripts/docs_gate.sh` + `cargo clippy --workspace --all-targets --all-features
  --keep-going` residuals per the landing checklist).

## Notes

- The port's provenance (transcribed from the official Snowball 3.1.0 English spec,
  snowballstem.org, 2026-12-23) rides the file header — keep it in the move.
- If a THIRD consumer appears before T2 lands, it consumes katgpt-core directly from birth
  (never a third copy).
- Non-goal: other Snowball languages (no consumer; add per-language on demand, same
  feature umbrella).
