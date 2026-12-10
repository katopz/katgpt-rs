# Issue 1265: claim-lease checker — a claim line whose holder field is literally "UNCLAIMED" parses as a LIVE lease (the seal-sprints 438 blind)

**Status:** OPEN — filed 2026-12-10T08:1xZ by zed-415443e4@4090 out of the fleet lease sweep (subagent detection, 15 repos, verified first-hand). Tooling finding, no consumer code touched.
**Claimed:** zed-claude-i122@amo, 1796906400, expires 2026-12-12T13:00:00+00:00

## The finding

`E:/git/seal-sprints/.issues/438_coordination_mail_remote_state_claims_carry_mechanical_evidence.md` line 5:

```
**Claimed:** UNCLAIMED, 1796861700, expires 2026-12-16T23:55:00+00:00
```

parses as a **LIVE lease** with holder `UNCLAIMED` (verified: `parse_claim_line` returns `('UNCLAIMED', 1796861700, datetime(2026,12,16,23,55,tz=utc))`). The line was landed deliberately — commit `59b6e81` "the claim line reshaped canonical (bare UNCLAIMED + epoch + expiry on its own line) — the guidance prose moved to the Status line; the gate's MALFORMED wall red on the filing shape itself" — i.e. the writer needed the line to read NOT-MALFORMED (it was a discipline-record issue, not a work item) and the shape that survives the grammar is exactly this one. So the grammar has a hole where the DEFECTIVE-CLAIM reshape (`928c1cc4`, the 436 wrong-holder fix: `**Claimed:** UNCLAIMED, <epoch>, expires <past-ISO>` + a defective-claim note) and the 438 record shape both produce a placeholder-holder lease that:

1. reads **LIVE** to every lease consumer while naming no holder (the Issue-1226 blind class — fleet-wide the item looks lease-protected),
2. is invisible to `--lint` (parses clean), and
3. in the 438 case carries a FUTURE expiry (12-16) — the blind has 6 days of lease protection on an item whose own Status says "Guidance record — no lane owes work".

## The fix shape (for the tooling lane — never hand-edit the 438 file to silence it)

In `parse_claim_line` (scripts/claim_lease_check.py ~L170): after the 3-part split, treat a session field that equals `UNCLAIMED` (case-insensitive; the reshape vocabulary's own token) as its own class, not a lease. Two defensible verdicts — pick one, test it, keep it loud either way:

- **(a) PLACEHOLDER-CLAIM class** — parse to a new sentinel (like `"malformed"` but distinct): read time prints a `PLACEHOLDER` row (never counts as unclaimed-claimable, never counts as live); `--lint` exits 1 with the reshape = the stale-claim `fold_hint` (delete the line; the item's own Status line is the record).
- **(b) fold into MALFORMED** — simpler, but the 438 writer deliberately shaped AWAY from malformed, so this re-opens the treadmill `59b6e81` closed unless the reshape hint carries the "discipline-record: delete the claim line" guidance.

Do NOT widen the grammar to accept more shapes — the hole closes by classifying the placeholder token, never by relaxing the anchor. Self-test arms: the 438 line + the 928c1cc4 reshape (past expiry — currently EXPIRED, still wrong-holder-blind) parse to the new class; a genuine `UNCLAIMED`-named session is not a real session id shape (`zed-*@rig`), no false positive risk is known but keep the check token-exact.

## Corpus state at filing (verified 2026-12-10)

- Exactly ONE live instance fleet-wide in the scanned set: seal-sprints 438 (the 436 reshape expired 12-09 and its file was removed at close `4e9343a`; git history keeps the shape). The lease sweep that found it: 15 repos, 0 other malformed, 0 other placeholder holders.
- 438's own record stands — the blind is the checker's gap, not the record's.

Session: zed-415443e4@4090, epoch 1796892500
