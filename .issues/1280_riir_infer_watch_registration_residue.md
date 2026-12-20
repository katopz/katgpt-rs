# Issue 1280 — riir-infer-watch registration: the 21-file per-repo pin residue
**Status:** WAITING — amo job 01a2940d-4dad-7043-a7d6-66750f2124a2 checks docs and numbering.
**Claimed:** codex-ab8042c0ce52@m3, 1797780179, expires 2026-12-22T15:22:59Z
**Lease closed:** codex-bdf5dc85805a@m3, 1797775330, expires 2026-12-22T14:02:10+00:00 — visibility review only, 0c49028a4.

**Lease closed:** zed-m3-glm-riw-scaffold@m3, 1797723600, expires 2026-12-26T08:00Z — pin/sweep pass verified by zed-76170b90@m3 (2026-12-20, epoch 1797703803), the same continuation chain; the remaining item is trigger-only (no lease needed).

`riir-infer-watch` was born 2026-12-19 (m3-local, no remote; owner ask — Pack of Pups on
Apple Watch POC; repo `892c997`). Core registration landed in the same session:
`scripts/repo_set.txt` row (+ the `engramer-rs` heal — it was on disk with
BOUNDARY.md + .git but absent from the derived set), AGENTS.md count 38→40 with both birth
notes, doc-sync census row, riir-ai `BOUNDARY.md` leaf row (none-edge).

**The residue:** per the AGENTS.md rule, registering a repo is a **22-file operation** and
only `repo_set.txt` is gated — the other 21 per-repo pin files (`scripts/*_floors.txt`,
`*_expected.txt`, `number_collisions_<repo>.txt`, sweep-population rows, …) are "discovered
one red sweep at a time" (the repo_registration_gate class). This issue tracks that residue
for riir-infer-watch so it is not invisible debt:

- [x] Sweep the katgpt-rs `scripts/` pin/expected/floor files for per-repo row families and
      add an informed-empty or measured row for `riir-infer-watch` (membership + reason per
      row, both directions — the repo_registration_gate discipline).
      LANDED AT BIRTH (2026-12-19): 21 floor-family files already carry measured
      riir-infer-watch rows; `repo_registration_gate` PASSED 2026-12-20 — "every one of 24
      per-repo pin file(s) has a row for all 40 on-disk canonical repo(s), 3 declared
      SUBSET, 0 stale, 0 unregistered".
- [x] Re-run `sweep_population.py` + `numbering_drift_sweep.py` after the pin pass; any red
      names the next missing pin file.
      2026-12-20: population_sync_gate PASSED (11 predicates agree, 40 repos);
      skill_repo_set_gate PASSED (67 SKILL.md vs 40 names); numbering_drift_sweep reads
      `✓ riir-infer-watch files=2 nums=2 ... bench=3` — GREEN for this repo (floors fire
      downward only; the bench 002/003 allocations grew the count, the floor row holds).
      The sweep's reds are OTHER repos' pre-existing drift (engramer-rs population floor
      2<3; riir-auth historical collisions + a counter reset) — NOT this issue's scope;
      the engramer floor breach is the same registration family and is flagged to its
      owning lane in the session summary (2026-12-20).
- [x] 2026-12-20 (1202nd m3 pass): the FIRST ci_boundary_contract verdict against the repo (the workspace FULL predates birth 2026-12-19; every pass since ran on a box without it or was delta-concur) found the contract UNPARSEABLE — exit 2, '## Deps' is not the parser's required '## May depend on' / '## Drift ledger' sections. Fixed in-run as contract-shape completion (reshaped to the engramer-rs leaf form: May-depend-on table + Inherited + Drift ledger, content preserved verbatim); scoped re-run EXIT 0, 0 cross-repo dep edges — riir-infer-watch `78cba51` (m3-local, no remote to push).
- [x] 2026-12-20 (katgpt-rs-b1@amo): FLEET COST of the m3-local posture, measured — on amo `docs_gate.sh` reds 2/37 (`skill_repo_set_gate` + `population_sync_gate`: "repo_set.txt names 1 repo(s) absent from this box — ['riir-infer-watch']") and `numbering_drift_sweep.py` reds on the UNSEEN row; `ci_boundary_contract.sh` stays clean (39 repos — it walks what is on disk). Every non-m3 box (amo/bmo/4090) carries these reds until the remote lands; `DOCS_GATE_PARTIAL_CLONE=1` is the documented loud deferral meanwhile. This sharpens the remote item below — it is the only unblock for three standing reds fleet-wide.
- [x] 2026-12-20 Claude verdict (DO, #OwnerGate). Recommend a private remote only. Keep the full-checkout gate strict. The local clone still lists no remote. This review did not create or publish a repository.

Note: `.plans/` and `.research/` highwaters were created at 001 in the same commit as the
first allocations (the Issue-1240 freshness law); numbering gates in katgpt-rs do not walk
the new repo, but its own future gates should adopt the docs-gate family shape when it
grows `.issues/`/`.benchmarks/`.

- [x] 2026-12-20 m3 — remote HEAD is main (f4b595d, initial commit). Fetched origin/develop matches advertised 78cba51f. Doc-sync census corrected in c84d66228. Registration and skill repo-set gates passed across 41 repos.
- [ ] Verify the second checkout and both gate results from the amo job above. The checkout was absent before submission. Completion mail goes to codex-ab8042c0ce52@m3.
