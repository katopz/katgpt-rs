---
name: derived-suite
description: Author per-suite derived scoring machinery that boosts a benchmark suite honestly — leakage gates first, one frozen test read per suite. Use when asked to boost a suite score, author a derived lane, build per-suite retrieval or rescoring machinery, stack margin or coverage layers on an existing lane, or diagnose why a benchmark gain does not survive paraphrases. Governing doctrine is grammar-not-answers; tuning an existing shipped surface is calibration-gate's lane.
---

# derived-suite — honest per-suite machinery

## Premise

The Astra vector-DB result (jxmorris12 gist, 2026-12-07) showed dataset-specific classical
machinery beating neural embedders on fixed BEIR suites — sparse reply matrices, PMI-SVD term
vectors, stable matching, citation-margin rescoring. Its headline numbers came from structures
keyed on the test set and iterative full-test feedback; its authors disclosed both. The
transferable core is the MACHINERY (derived features + rescoring layers). The protocol is not.
This skill is the machinery without the contamination — wins are smaller, but they survive
paraphrases, reseeds and a second reader, which is the only kind of win the fleet quotes.

## Position among the doctrines (dedup anchors, by trigger text)

- **grammar-not-answers** (riir-reflex) GOVERNS: never ingest test rows at any proportion,
  echo-gate the artifact, one frozen test read. This skill EXECUTES that doctrine for authored
  machinery (features and rescoring layers, not corpora). Where they conflict, it wins.
- **calibration-gate** (katgpt-rs) governs TUNING existing surfaces — drive weights, thresholds,
  calibrators on a shipped lane, pre-registered bars. This skill is for AUTHORING new per-suite
  machinery. A derived recipe that seats is then a tunable surface: author first, tune second.
- **decision-index-beat** (riir-rethink) is the lane when the target is a named external board
  model. Combine freely — it routes the campaign, this skill builds the per-suite arms,
  grammar-not-answers polices both.

## The leakage order — gates BEFORE machinery (the founding flip)

The source tuned first and disclosed after. This procedure inverts it:

1. **FREEZE** (before any derivation): fix the holdout/test split, BLAKE3 the id list, record
   the hash. The test split is read ONCE, at the end, by the scoring harness only. All
   aggregate feedback happens on the dev/cal split.
2. **FORBIDDEN STRUCTURES** — audit every recipe for these BY NAME: no lookup keyed on test
   queries or test item ids (the ArguAna class — "no column for a new passage" is the tell); no
   prior keyed on row or corpus position (the NFCorpus class); no statistic computed over the
   test split; no threshold or weight fit on test performance.
3. **EXTERNAL PRIORS are allowed** — corpus document frequencies, citation graphs, MeSH /
   WordNet-class lexical resources. Cite the resource beside every use; never the benchmark.

## The bounded algebra — what the machinery may be

A recipe is DATA over this algebra, interpreted by one fixed interpreter — so the test-leak
audit is a one-time read of the interpreter, not a per-recipe audit of arbitrary code:

- **lexical**: word/char n-gram tf-idf, overlap counts, bidirectional reciprocal-rank fusion
  (geometric mean of the two directions, zero if either is missing).
- **latent**: truncated SVD over smoothed PMI co-occurrence contexts; drop the leading
  component before cosine comparisons (the SciFact term-space trick — the leading component
  carries frequency, not semantics).
- **graph**: top-k partner admission per endpoint; proposer/receiver optimal matching averaged.
- **rescoring**: margin bonus `max(0, best_other − base − slack)`; rarity-weighted coverage
  credit with present-count dampening; positional banding of head vs tail ranks.
- **base composition**: any layer may stack on an incumbent lane's scores (the modelless
  drafter, an encoder, corpus BM25). The stack, never the bypass — the incumbent stays quoted.

Keep the algebra CLOSED. An extension is one deliberate PR per operator, and the extension PR
itself passes the echo + audit gates below before the operator lands — otherwise each
"extension" becomes the loophole that smuggles test-fitted logic back in.

**Constants carry provenance.** Every numeric or list constant inside a recipe (thresholds,
vocabulary lists, weights) must carry a provenance tag — `cal-fit` naming the cal-split hash it
was fitted on, or an external citation. A constant with no tag refuses the recipe: data can
smuggle logic without naming a single test id, and an untagged constant is exactly how.

## The workflow — every step's gate can fail

1. **Freeze**: split + BLAKE3 + the incumbent baseline on the frozen split.
   GATE: the freeze hash is re-verified at read time — a mismatch refuses the run.
2. **Derive**: author features on dev/cal only. Every iteration carries an echo probe with TWO
   arms: (a) relabel/permute the dev probe (Sattolo-class seeded relabeling of option strings —
   the gain must survive); (b) paraphrase the dev probe — generated from train-pool text only,
   never from test items. GATE: an echo flip marks the feature benchmark-conditioned — drop it.
3. **Audit**: grep the recipe AND its intermediate artifacts for test ids, test-query texts,
   row-position priors — and verify every constant's provenance tag (above).
   GATE: any untagged hit refuses the recipe by name.
4. **Read**: ONE frozen test read per (suite, split hash) — the ledger is per suite-split, not
   per recipe; a second read on the same split refuses unless a NEW holdout is declared and the
   old read is disclosed in the new record. Paired table vs the incumbent (same split, same
   seed), paired delta with its LB95, the incumbent/naive floor row beside it, box-state
   provenance on every number.
5. **Verdict**: win + echo-survival + audit-clean ⇒ the recipe seats (harness manifest, dev
   posture). Tie or echo-flip ⇒ record NEGATIVE, demote, never re-tune against the same test
   read. If the read disappoints: the honest moves are record-and-stop, or a NEW holdout + a new
   frozen read with the old read disclosed. Iterating against the same test set is the founding
   violation class — that is the whole reason this skill exists.

## Expectation setting

Per-suite derived gains over a strong incumbent are points-scale (SciFact +2.8 over CDE is the
honestly comparable row) — never headline-scale (ArguAna +21 was a test lookup). An honest
NEGATIVE is a valid outcome: a flat read against a strong incumbent means the incumbent already
extracts what the algebra offers, which is a finding about the incumbent, not a failure of the
track. A seat is earned by echo + audit survival, never by the size of the first number.

## Provenance

Distilled from jxmorris12, "LLMs can natively read and write entire vector databases"
(gist.github.com/jxmorris12/e46b73b75415f98a3e25c435a5d6f8d8, 2026-12-07) via the distill
procedure axis — founding instance, verdict sessions 195a1860 (gist verdict) + ff6fb6f8 (this
skill + the reflex plan); queue row in `riir-refine/.distill/001_mining_queue_snapshot.md`
(epoch 1796615114). The reflex derived-lane seat this skill drives is
`riir-reflex/.plans/015_derived_lane.md`.
