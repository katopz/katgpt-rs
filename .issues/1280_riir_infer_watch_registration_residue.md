# Issue 1280 — riir-infer-watch registration: the 21-file per-repo pin residue

**Status:** OPEN — core registration LANDED this session; the per-repo pin files are the known residue.

**Claimed:** zed-m3-glm-riw-scaffold@m3, 1797723600, expires 2026-12-26T08:00Z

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

- [ ] Sweep the katgpt-rs `scripts/` pin/expected/floor files for per-repo row families and
      add an informed-empty or measured row for `riir-infer-watch` (membership + reason per
      row, both directions — the repo_registration_gate discipline).
- [ ] Re-run `sweep_population.py` + `numbering_drift_sweep.py` after the pin pass; any red
      names the next missing pin file.
- [ ] When the repo gains a REMOTE (owner call pending — GitHub visibility), update the
      doc-sync census branch column + fetch_contract_repos reach.

Note: `.plans/` and `.research/` highwaters were created at 001 in the same commit as the
first allocations (the Issue-1240 freshness law); numbering gates in katgpt-rs do not walk
the new repo, but its own future gates should adopt the docs-gate family shape when it
grows `.issues/`/`.benchmarks/`.
