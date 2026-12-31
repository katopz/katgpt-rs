# WAITING — mechanisms and parked issues awaiting a trigger (the fleet registry)

Standing, UNNUMBERED, edit-in-place index of distilled mechanisms with real
conditional value whose consumer does not exist yet. Same file, same shape, in
every repo carrying `.research/` — created on its first row. This copy is the
CANONICAL SCHEMA; the research skill's §1.56 is the pointer. Founder: SDA-v3's
delta-state norm cap waiting on riir-infer's parked GDN state-quant lane
(2026-12-30).

## Law (the full §1.56; the skill carries only the pointer)

**Class A — mechanism.** A distilled mechanism (paper/note/closed form) with conditional
value, no live consumer, and a NAMED CHECKABLE trigger (a lane re-open
condition, a profile threshold, an arming posture). Out of scope, by
disjointness: built-but-unconsumed CODE (`goat-audit` owns stalls,
`feature-gate-audit` owns flags), records a parked plan still owns (rows cite,
never duplicate), pillar-strength questions
(`riir-ai/.docs/04_supergoat_candidates` — a different axis). Keep private-tier
detail in the private repo's copy — a public file carries no serving-arm or
posture detail.

**Class B — parked issue (owner ask, 2026-12-31).** An issue whose every
remaining item waits on a named, checkable event is noise in `.issues/`: move
it to a row here and remove the file. The row then IS the record, so it carries
what still binds (measured numbers, pre-registered bars, stop lines, do-nots).
- Qualifies only when nothing in the issue is claimable today, no lease is
  live, and the trigger was checked UNFIRED in the repos that session. When
  unsure, keep the issue.
- Does NOT qualify: work that is decided and only needs a compute window, a
  credential or an owner click (a queue entry — it stays an issue); an issue a
  live plan or a script reads; a terminal issue with nothing to watch (that is
  a `HISTORY.md` record).
- `Record` names the removed file and the commit that still holds it
  (`git show <sha>:.issues/<file>`). The issue number stays spent.
- The Flip of a fired row files a NEW issue with a new number, citing the row
  and the old number, then collapses the row to `CONSUMED`.

**States.** `UNWIRED` (no consumer; trigger unfired) → `CONSUMABLE` (trigger
verified FIRED this session — the Flip is owed THIS session under the normal
verdict gates) → `CONSUMED` (collapse to a one-line pointer at the filed
artifact) or `RETIRED` (the consumer lane died; one-line reason + evidence,
then collapse). `Trigger` is a FIELD, never a state. `GATED` is banned
vocabulary here (cargo-feature collision fleet-wide). A row NEVER upgrades a
PASS to Gain — the row is the PASS's discharge of the conditional-value
obligation.

**Row shape.**

```
### <mechanism-name> — UNWIRED (<since YYYY-MM-DD>)
- **Is:** one-line mechanism.
- **Record:** repo-qualified citation (note/issue/redirect/DOI).
- **Trigger:** the named, checkable condition (live-verified at write).
- **Consumer:** repo/lane/surface that consumes it when fired.
- **Substrate:** NONE | PARTIAL | BUILT (+ pointer).
- **Flip:** the filing act the trigger demands.
- **Checked:** <YYYY-MM-DD> <evidence> (update whenever a session verifies).
```

**Rules.**
R1 — every verdict whose mechanism has conditional value with no live
consumer writes/updates the consumer repo's row in the SAME session as the
verdict (edit-in-place; no number; no `.highwater`).
R2 — pre-flight reads the target repo's `WAITING.md` beside its notes:
waiting material is PRIOR ART for the novelty gate (Q1) and a fusion surface.
R3 — any session that live-verifies a trigger as FIRED flips the row to
CONSUMABLE and owes the Flip this session; a row whose consumer lane died
flips to RETIRED with the evidence. Before writing a trigger that names a
lane, search that repo's HISTORY.md for the lane's closure (founding
worked example: the Thm 29 chunk-lane trigger was nearly written onto lanes
that closed 2026-11-17 and 2026-11-30).
R4 — a session that parks an issue writes the row and removes the file in ONE
commit, and repoints links to the old path.
R5 — the §5 reviewer checks rows: legal states, live-verified triggers,
scope disjointness, CONSUMABLE never left un-flipped.

Seeded 2026-12-30 (SDA-v3 + ESC-g* sessions). Earlier Class A material
backfills via R1 when a session touches it — never a bulk re-distill sweep.
Class B was seeded by the 2026-12-31 fleet sweep of trigger-gated issues.
