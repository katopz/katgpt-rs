# Issue 1261: chrono RUSTSEC-2026-0543 unmaintained — transitive via plotters; pin + replacement survey

**Status:** OPEN — filed 2026-12-07 (katgpt-rs-42@m3) during the deny_gate advisories triage (first advisories FAIL since the 0436/0192/0204 pins). chrono 0.4.44 is pinned in `deny.toml` with reason + this tracking ref. Not vulnerable — unmaintained class. The only in-tree path is plotters 0.3.7's chrono date-axis backend (root package plotting), verified `cargo tree -i chrono` single-path; no manifest declares chrono directly.

**Claimed:** katgpt-rs-ae@m3, 1796647736, expires 2026-12-07T18:48Z

- [ ] Survey the replacement axis: a plotters release that drops/replaces the chrono date-axis backend (upstream first, never a vendored fork), or a maintained plotting dep for the root charts lane.
- [ ] If plotters stalls, adjudicate the root plotting surface directly — most charts are numeric; date axes may be droppable.
- [ ] Drop the deny.toml 0543 pin in the SAME commit the lock clears chrono (membership-pin law: both directions).

Ref: RUSTSEC-2026-0543; the deny.toml advisory pin ledger (plan 298 T2.4); sibling pins RUSTSEC-2024-0436 / RUSTSEC-2026-0192 (same transitive-via-plotters family).
