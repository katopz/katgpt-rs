# Issue 1270 — claim_lease_check: renewal-row form invisible to the canonical checker

**Status:** OPEN — filed 2026-12-12 after a phantom renew-or-fold notice hit riir-train i705/i521 same hour.

**Claimed:** zed-1fecc400@amo, 1797145100, expires 2026-12-14T12:00:00+00:00

## The class

`scripts/claim_lease_check.py` parses ONLY `**Claimed:**` lines (CLAIM_RE,
line-anchored on `Claimed:`). Issue files in the fleet also carry a
renewal-row convention — `**Claim renewal:**` / `**Claim renewal N (...):**`
rows appended under the base line, each with holder + epoch + expires. The
checker ignores those rows entirely, so a file whose base line carries the
ORIGINAL claim expiry reads EXPIRED to fleet tooling even while later
renewal rows hold a live, later expiry. Measured 2026-12-12: riir-train
issue 705's base line read `expires 2026-12-12T12:00:00+00:00` (lapsed) while
`**Claim renewal 3:**` held `expires 2026-12-13T06:00:00+00:00` — a
renew-or-fold notice fired on the phantom; the lane repaired by rewriting the
BASE line to the canonical form (riir-train `621737064`) rather than trusting
the renewal rows.

## What needs to happen

- [ ] T1: teach the scanner to treat `**Claim renewal ...:**` lines (same
       holder/epoch/expires grammar as the base line) as supersessions — the LATEST
       renewal line by epoch is the live lease; earlier rows are history. The
       EMBEDDED-CLAIM detector must keep suppressing `**Lease closed:**` rows and
       template placeholders — only the `Claim renewal` bold-anchor form arms.
- [ ] T2: a fixture pins both directions — a file with base 12:00Z + renewal 06:00Z
       next day reads LIVE; a file whose latest renewal is past reads EXPIRED naming
       the RENEWAL line's expiry, never the base's.
- [ ] T3: sweep the workspace pools for files whose base-line expiry < latest
       renewal-line expiry (the pre-repair population) and report the count; lanes
       holding such files canonicalize their base lines (the 621737064 shape) — the
       checker fix and the per-file canonicalization are complementary, either
       stops the phantom class.
- [ ] T4 (alternative if the fleet prefers): declare the renewal-row form
       non-canonical in AGENTS.md's lease law — renewals REWRITE the base
       `**Claimed:**` line; the renewal-row form is retired with a lint warning
       (`--lint` flags a renewal row whose epoch > base-line epoch). Pick ONE —
       checker-honored renewals OR base-line rewrites — never both live.

## Notes

- The immediate repair (riir-train `621737064`) canonicalized the two files the
  notice hit; 521's stale line folded (its scope had executed, `7fee72e08`).
- The checker's doc header (line 13) documents the canonical grammar; the
  renewal-row convention grew in issue files WITHOUT a checker counterpart —
  the doc/tooling split is the root cause.
