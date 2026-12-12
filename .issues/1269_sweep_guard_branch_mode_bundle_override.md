# sprint!1269 — sweep_guard branch mode lacks the --bundle unmerged-tip override

**Status:** OPEN — filed 2026-12-12 (m3 leftover-sweep run, tree census at `~/.local/state/sweep-ledger/m3.jsonl`)
**Claimed:** zed-continuation@m3, 1765518100, expires 2026-12-14T05:15:00+00:00

## Finding

`sweep_guard.py` exposes `--bundle <file>` on `assess`/`delete` (tree mode) only — `branch` mode has no unmerged-tip override at all. The skill doc's gray procedure (verdict ceaf23ef-1e0c) promises "`--bundle <file>` (verified, carries the tip) AND >= 7 days quiet" for unmerged tips generally, but a branch candidate can never satisfy it through the tool: `assess_branch` refuses UNMERGED unconditionally (`sweep_guard.py:~300`), and the parser arms `--bundle` only on the assess/delete subcommands (`sweep_guard.py:~556`).

## The blocked case (measured today, m3)

`seal-remake` local branch `feature/s316-google-env-template` — tip `08e5b8e18` (2026-12-03), 1 commit unique to the branch, content SUPERSEDED on develop (`7819232a7` deliberately landed a narrower Google-env shape), sprint!316 CLOSED 2026-12-05, AND the tip already carried durably by tag `archive/feature/s316-google-env-template`. Every gray-procedure condition holds except the tool cannot accept the evidence in branch mode. The honest posture was KEEP (guard refused; no ad-hoc delete past an enforcement tool), costing nothing — a ref — but the gap means every future tag-archived/superseded branch keeps accumulating.

## Ask

Add `--bundle` to the `branch` subparser; in `assess_branch`, mirror the tree-mode arm exactly: verified bundle (`git bundle verify` + `bundle list-heads` carries the tip) AND `quiet_h >= BUNDLE_MIN_AGE_H` (168) → note instead of refusal. Extend `self-test` with the arm: unmerged branch + verified bundle + 7d quiet = CLEAR; same without the bundle = REFUSED.

## Notes

- The tag-carry variant (tip carried by any ref — tag included) is a tempting shortcut but weakens the evidence bar: a bundle is an explicit act by the deleting lane, a tag may predate the sweep intent. Keep the bundle requirement; a one-line `git bundle create` is cheap.
- Related: issue 1262 (the sb-develop exclusion) lives in the same INFRA_BRANCHES set this tool enforces — no interaction, different arm.
