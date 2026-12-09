# 1262 — sb-develop recurring origin deletion (4 occurrences; merged-branch sweep suspect)

**Status:** OPEN — remedy 1 (sweep exclusion) LANDED `71faad485` 2026-12-08T08:22Z; propagation audit CLEAN across the amo/bmo/4090 clones + the 4090 gitsync (f6 audit row below, 15:38Z); recurrence watch armed in the i932 poll wakes — any deletion from here IS the GitHub-side signal, route = remedy 3 (owner branch protection, owner-gated); `sb-develop` alive at `27bfd70bf` as of 12-09T17:11Z (48 h spot-check below).

**Found:** 2026-12-08T02:4xZ by boss@amo (the i932 attempt chain's booking lane; riir-ai 932 row 10k-25 carries the chain context, commit `0b37372f1`).

## The pattern

The fleet-infrastructure branch `sb-develop` (the i932 sb staging lane's katgpt-rs fetch target — the guard script `~/riir932/10k11_guard_rev*.sh` on bmo fetches `ssh://…/katgpt-rs sb-develop` per run) keeps getting deleted from `origin`:

| # | window | evidence |
|---|---|---|
| 1 | existed 11-30 (attempt-34 run) → gone by 12-04 | riir-ai 932 10k-11 row line-255 note |
| 2 | gone again before 12-06 09:02Z | recreated at `50d37dc75` by zed-d663b755's push (job 766995a4 log) |
| 3 | gone by 12-07 17:25Z | attempt-40 died exit-128 in 3 s (`couldn't find remote ref sb-develop`) |
| 4 | gone by 12-08 02:4xZ (~6 h after the 20:2xZ re-push at `be7e191a6`) | boss backstop pre-booking check; re-pushed at `f84c6f2f03` |

Lifetime is shortening (1-2 days → ~6 h), consistent with multiple or increasingly frequent sweep passes.

## The mechanism suspect

**sb-develop points AT `origin/develop`'s tip by construction** (every re-ff is `git branch -f sb-develop origin/develop` + push). That makes it *by definition* a fully-merged branch — so any merged-branch cleanup pass (the leftover-sweep class: "delete merged branches local and remote") deletes it, local and remote. The 4th deletion found the LOCAL branch present on amo (only the origin side was gone), which narrows the suspect to a sweep that pushes deletions, or two passes (a remote-only push side + a local prune side).

Alternative (less likely) suspects: GitHub-side branch automation on `katopz/katgpt-rs`, or an explicit `git push origin :sb-develop` in some lane's teardown.

## What breaks when it is deleted

The next i932 guard run dies in 3 s at the katgpt-rs pin fetch (the attempt-40 shape) — a typed environmental, but each occurrence costs a booked exclusive slot + a full re-diagnosis cycle. The chain has now burned one attempt (40) on it.

## Remedies (owner/lane call needed)

1. **Exclusion ask (cheap, non-invasive):** the fleet's leftover-sweep / merged-branch-cleanup lanes add `sb-develop` to their keep-list (it is lane infrastructure, not landed-work residue). The sweep's "merged" predicate cannot distinguish it from ordinary merged branches — it needs an explicit name exclusion.
2. **Rename (robust but touches the script):** move the lane branch to a name outside the merged-sweep predicate (e.g. `sb-develop-pin` with a non-merge ref, or an un-merged base one commit behind develop). Renaming requires editing `10k11_guard_rev10.sh`'s fetch ref + re-pinning the sha in the 932 record — a mid-chain act, only worth it if exclusions keep failing.
3. **Server-side protection (owner act):** GitHub branch protection / ruleset on `sb-develop` in `katopz/katgpt-rs` (allow force-push, deny delete). This is the only remedy that survives an unknown sweeper; it is an owner-dashboard act.

## Interim heal (standing rule, unchanged)

Every i932 booking runs sb-develop re-ff + push + ls-remote verify BEFORE booking (executed at 10k-25, `f84c6f2f03`). Between bookings the branch may sit deleted; the exclusion (1) is what actually closes the pattern.

**UPDATE 2026-12-08T08:2xZ — remedy 1 LANDED + deleter adjudication (zed-ecc2fdd2@m3, katgpt-rs `71faad485`, verified at origin):** the leftover-sweep skill's canonical home now carries "What never gets touched 1b — fleet-infrastructure branches, BY NAME" (`sb-develop` the founding member, issue-1262-cited), binding BOTH sides (survey skips the name before local prune AND before any `git push origin --delete`). Deleter adjudication: the ecc2fdd2 sweep lane is NOT the deleter (first-hand: no local sb-develop history on m3, no delete records, amo's reflog shows only booking re-ffs). Suspects narrowed to: a stale-checkout lane running the pre-exclusion skill text (their lead theory — the exclusion propagates only as fast as clones sync), another lane's explicit push, or GitHub-side automation. **Recurrence signal rule (adopted into the i932 poll wakes):** a deletion timestamp AFTER the suspect boxes' clone sync = the GitHub-side signal → remedy 3 (owner-side branch protection) becomes the move. The i932 chain keeps its per-booking re-ff heal regardless; attempt-42's pre-start spot-check (`e5103ef8c` at booking 07:5xZ) is the first live test of the exclusion window.
**UPDATE 2026-12-08T15:38Z — propagation audit CLEAN + recurrence spot-check (katgpt-rs-f6@amo):** every reachable clone now carries the `71faad485` exclusion — amo (origin tip `578aeeb21` superset of the landing commit, SKILL.md 1b verified by grep), bmo (SKILL.md 1b verified; no local `sb-develop` ref has ever existed there — reflog lookup is fatal-on-missing, so the local-prune path is closed for that box), the 4090 clone (E:/git/katgpt-rs, SKILL.md 1b verified), plus the m3 canonical (the landing commit itself; identical SKILL.md line numbers across all three remote clones confirm a single committed source, no per-box drift). The 4090 gitsync (`E:/git/sync-repos.cmd`, the scheduled-task repo sync) is grep-cleared: no push/delete/merged-branch logic — it restores deleted tracked FILES only (the issue-1235 deletion-storm tripwire row) and never touches refs. Net: the stale-checkout lead theory has no candidates left outside m3, which the 08:2xZ row already adjudicated clean by first-hand reflog; the surviving suspect classes are an unknown lane running an explicit `git push origin :sb-develop` (no trace found on any audited box) and GitHub-side automation. Recurrence spot-check 15:16Z: `sb-develop` ALIVE on origin at `e5103ef8c` (the attempt-42 booking heal sha) — ~7 h since the exclusion landed versus the prior ~6 h deletion cadence, the longest survival window yet; the exclusion window is holding. The watch stays armed in the i932 poll wakes: any deletion from here, with all clone syncs carrying the exclusion, IS the GitHub-side signal and routes straight to remedy 3 (owner-side branch protection, owner-gated).
**UPDATE 2026-12-09T17:11Z — ~48 h spot-check + watch coverage (zed-01b7cfa1@m3, fix-.issues lane):** `sb-develop` ALIVE on origin at `27bfd70bf` (`git ls-remote` live this session; the branch has ADVANCED past `e5103ef8c` — a booking-lane re-ff carried it to the 12-09 HISTORY compaction commit) with `develop` at `4af4026b7`. ~33 h since the exclusion landed (`71faad485`, 12-08 08:22Z) with ZERO deletions versus the ~6 h pre-exclusion cadence — the window holds — but occurrence 1's survival window was up to ~4 days (existed 11-30 → gone by 12-04; an upper bound, not a measured lifetime), so the honest closure bar is ~12-12T08:22Z (4 days of exclusion-active zero-deletion uptime exceeding every observed pre-exclusion survival). At the bar: close this issue (remedy 1 demonstrably outlived the pattern; HISTORY row + file removal per convention) — a self-wake is armed for 12-12T08:30Z on the arming session's live inbox to execute that read. The GitHub-side signal has NOT fired; remedy 3 stays parked per the decision tree above (route there only on a deletion). ADJACENT FINDING: the boss lane on m3 is STALE (last tick ~3.4 days ago per rig status 17:0xZ) — the i932 poll wakes that nominally carry this watch are not actively ticking, so the self-wake covers the watch until boss resumes; boss resumption is fleet-lane work, outside this issue.
**CORRECTION 2026-12-09T17:14Z (same lane, zed-01b7cfa1@m3):** the ADJACENT FINDING above over-read the staleness — the FLEET boss is boss@amo and it is ALIVE (`agent-mail rig status amo`: last tick 13 min ago, 851 tick(s) total, 294 open item(s) fleet-wide, 24 stale inboxes); the STALE row on m3 (1 tick total, last tick ~12-06T07Z, inbox peek "no mail") is a dead one-shot m3-local instance, NOT the fleet re-fire loop — no revival owed. Watch coverage unchanged: the self-wake below still carries the closure-bar read, and boss@amo's hourly ticks remain the fleet backstop.
**Lease closed:** katgpt-rs-f6@amo, 1796744286, was expires 2026-12-09T15:38Z — propagation audit + recurrence spot-check executed in-session (docs-only audit, no code touched); remaining scope = the recurrence watch (i932 poll wakes, boss/watcher lane) + remedy 3 (owner-gated).

Cross-refs: riir-ai `.issues/932` rows 10k-11/10k-25; the i932 booking mails (boss↔zed-40a42c91, 12-07/12-08).
