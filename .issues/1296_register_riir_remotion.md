# Issue 1296: register `riir-remotion` as a contract repo
**Status:** IN PROGRESS — verifying registration in 5382644b5.
**Claimed:** codex-0207f50ce11f@m3, 1798798684, expires 2027-01-02T10:18:04Z

`riir-remotion` (github `riir-ai/riir-remotion`, private, born 2027-01-01) carries a root
`BOUNDARY.md` and is on disk on m3, but `scripts/repo_set.txt` has no row for it. Every
sweep on a box that has the clone therefore reads it as UNREGISTERED.

It is the first consumer of `riir-refab`: a Bevy 0.19 client and a headless sim. Path
dependencies, one way: `riir-refab`, `riir-games`, `riir-game-sdk` (`riir-camera-rig`),
`riir-grams`, `riir-reframe`, `seal-std`, `seal-remake` (`seal-todogram`).

- [ ] T1 row in `scripts/repo_set.txt`, name and count in AGENTS.md "Repo count"
- [ ] T2 a row in every governed per-repo pin file (`scripts/repo_registration_gate.py`
      names them); measure each floor, do not copy one
- [ ] T3 `scripts/docs_gate.sh` green with the clone present
