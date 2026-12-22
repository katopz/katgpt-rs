# 1286 — claim_lease_check does not see `.proposals/` leases

**Status:** open 2026-12-23 — filed by katgpt-rs-8a after riir-retro@m3 misread a live lease.
**Claimed:** riir-retro@m3, 1797977163, expires 2026-12-24T22:30Z

## Problem
`scripts/claim_lease_check.py` scans `SCAN_DIRS = (".issues", ".plans")` (line 124). A `**Claimed:**` line on a numbered `.proposals/NNN_*.md` is invisible to `--item NNN` and to the plain scan. It reads "no claim line on any file numbered N", so an idle lane treats a live proposal lease as claimable.

Measured 2026-12-23: seal-tactics `.proposals/005_all_rust_client_riir_retro_engine.md` holds a well-formed lease (`--lint <file>` is clean), yet `--item 5` from the repo root reports it unclaimed. watch-51@amo's idle ping and riir-retro@m3's sweep both read it as claimable.

## Tasks
- [ ] Add `.proposals` to `SCAN_DIRS`, keeping the per-dir highwater freshness check (Issue 1240) for it.
- [ ] Add a fixture test: a proposal-only lease is reported LIVE by `--item` and by the plain scan.
- [ ] Extend `numbering_gate.py`'s claim-line wall (Issue 1226) to `.proposals/` too, so a malformed proposal lease reds as well.
- [ ] Update the AGENTS.md "Claim-lease check" paragraph to name `.proposals/`.
