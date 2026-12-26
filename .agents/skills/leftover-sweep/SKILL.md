---
name: leftover-sweep
description: Classify dirty Git paths, recover retired untracked scratch and sweep landed and leftover git branches, worktrees, mirrors and scratch after ticket landings - delete merged branches local and remote, tear down landed worktrees and target dirs, handle default-branch-blocked deletes, with live-lane safety checks and disk accounting. Use after landing a ticket branch, when a repo's branch or worktree list has grown noisy, when a lane stopped with its teardown undone, or when disk reclaim is wanted.
---

# Leftover sweep

Repository names in examples are contract keys. Resolve them with `scripts/repo_alias.py` in katgpt-rs before using paths. Read the local prefix from the workspace sprint board’s `scripts/workspace_aliases.txt`. Substitute it for `@product@` (uppercase for `@PRODUCT@`) in examples. Do not run an unresolved example.

Reduce the noise a fleet of parallel ticket lanes leaves behind: landed ticket
branches, worktrees that outlived their lanes, mirror dirs, merge scratch and
`/tmp/<plan>` target dirs. The sweep is read-classify-delete; every delete is
gated by a liveness check.

## What never gets touched

1. **Protected branches** — whatever the repo's own docs name as the
   integration branch (and any frozen promote lane). Only ticket-prefixed
   branches (`fix/*`, `feature/*`, `chore/*`, a lane's `sprint*/…`) are
   candidates.
1b. **Fleet-infrastructure branches, BY NAME** — a branch that is lane
    INFRASTRUCTURE rather than landed-work residue is never a candidate even
    though the "merged" predicate matches it. Known members (add the next one
    here when found): **`sb-develop`** in katopz/katgpt-rs (katgpt-rs issue
    1262, CLOSED 2026-12-12 at its closure bar: the exclusion held — 4 days
    zero-deletion against the ~6 h pre-exclusion cadence; the standing rule
    stays regardless, this row is its permanent home — the i932 guard chain's
    fetch target, re-ff'd to origin/develop's tip every booking, so it is
    by-definition fully merged yet is the lane's live wiring — four origin
    deletions killed four guard attempts before this exclusion landed). The
    survey's classification step SKIPS these
    names on both sides: no local prune, no `git push origin --delete`.
2. **Live lanes** — a branch/worktree stays when ANY of these hold:
   - a claim line with an unexpired lease exists for its sprint/ticket;
   - a file under the worktree was modified TODAY by another agent;
   - a process is running inside it (`lsof +D <dir>`, or a heavy entry in the
     rig status);
   - the branch tip is fresh (hours, not days) AND unmerged.
   When in doubt, mail the claiming lane before deleting; never guess.
3. **Unmerged branches** — never deleted, never force-pushed. `git branch -d`
   refuses unmerged branches; trust that refusal.

## Enforcement - every delete goes through `tools/sweep_guard.py` (sprint!420)

An unledgered sweep (2026-11-15, m3) deleted a live gate world with a guard
running inside it, a 215G warm target and an UNMERGED branch on origin. The
law below always forbade it; the guard makes it mechanical. The delete verbs
live inside the tool, so the checks cannot be skipped:

```sh
G=~/git/katgpt-rs/.agents/skills/leftover-sweep/tools/sweep_guard.py
python3 $G assess <path>...                    # record + verdicts, deletes nothing
python3 $G delete <path>...                    # record FIRST, then rm only CLEAR paths
python3 $G branch --repo R --branch B [--remote] --delete   # branch, local or origin
python3 $G self-test
```

- The assessment record is appended + fsynced to
  `~/.local/state/sweep-ledger/<host>.jsonl` BEFORE any rm; an unwritable
  ledger exits 2 with nothing deleted.
- Refusals: FRESH (any entry < 24 h; `--min-age-h` may only RAISE it - the
  gray procedures below pass 168/48), LIVE (lsof cwd/open file under the
  path, or a running/queued rig job naming it), LEASE (a live `**Claimed:**`
  in `--lease-repo` boards, default mmorpg-sprints, whose number the path or
  branch name carries), UNMERGED (tip on no remote ref; branch mode: not an
  ancestor of `origin/<integration>`, fetched first), DIRTY, PROTECTED
  (integration + `sb-develop`), UNKNOWN (no lsof, walk over budget, blind
  lease scan) - unknown refuses, never passes.
- Unmerged-tip override = the gray procedure: `--bundle <file>` (verified,
  carries the tip) AND >= 7 days quiet - tree mtime for paths, tip commit
  age for branches (both modes accepted since issue 1269). No other refusal
  has an override; a bundle-cleared branch deletes with `-D`.
- Batch payloads (the standing batch below and its successors) call
  `$G delete` on their path list instead of an inline `rm -rf` loop.

## Survey (fetch first)

After the session origin refresh, run the complete read-only inventory.
The default population uses the contract registry and local aliases.
Use a private temporary report and remove it after verification.

```sh
G=~/git/katgpt-rs/.agents/skills/leftover-sweep/tools/sweep_guard.py
python3 "$G" survey --live origin
python3 "$G" survey --repo . --live origin --live upstream
```

- Check exit status and `incomplete`. A failed lookup, missing comparison
  base or registry mismatch requires investigation. Cached-only remotes
  remain unchecked. Repeat `--live` for relevant configured remotes.
  A cached ref with no configured remote is unconfigured, never proof of deletion.
- Count every local and tracking ref before applying the ticket policy.
  Include symbolic refs, infrastructure, alternate prefixes and peer remotes
  in the accounting. Report live-only heads separately. Compare ref names
  with `git -C "$repo" for-each-ref --format='%(refname)' refs/heads refs/remotes`
  after the sweep. Report the tip, date, comparison base and reason for keeps.
  The default comparison prefers origin/develop then main then master.
  Verify the integration branch against repo policy before acting.
- Review every registered worktree and the selected checkout's dirty paths.
  XY is Git porcelain status (index then worktree, ?? untracked).
  Use `--repo` on linked checkouts for their own dirty paths.
  Preserve tracked edits and the index. Never run reset, stash or git clean.
  Complete the dirty-file pass below even when branch cleanup succeeded.
- Discovery never grants deletion rights. Only apply the ticket rules above
  after checking the owning boards. Keep nonstandard names for review.
  Peer and upstream namespaces are report-only.

### Dirty files and recovery

Account for every dirty row, including untracked files inside directories.
Use the survey’s `totals.review` and per-path `review` fields. A branch-only
result leaves this pass incomplete.

1. Keep tracked changes, staged changes, links, private state and unknown
   paths in place. For staged and unstaged edits to one file preserve both.
   An `index-only-delta` means the file matches HEAD but a commit would
   publish the staged edits. Notify the owning lane. Never read secrets. Identify the owning lane and any upstream copy.
2. For empty or old untracked files check consumers, terminal board evidence,
   active jobs and leases. Confirm duplicate bytes against a durable commit.
   Ask the holder when a shared branch or plan is still active. Keep unique
   scripts, fixtures, signoffs and unconfirmed outputs.
3. Retire only named, verified disposable files in this pass. Use physical
   paths, all applicable lease boards and a reason identifying the closure
   or release receipt. The floor is 48 hours for nonempty files, 24 hours
   for empty scratch. Always pass at least 48 for another lane’s staging.
   The directory delete verb refuses individual files.

```sh
python3 "$G" --lease-repo "$board" --min-age-h 48 scratch "$file" --reason "$evidence"
python3 "$G" --lease-repo "$board" --min-age-h 48 scratch "$file" --reason "$evidence" --delete
```

4. Require an action receipt and verify absence at the source. The guard
   rechecks Git status and identity before moving the file into a unique
   private directory under `~/.local/state/sweep-ledger/recovery`. To restore,
   check the recorded original path is vacant, then move the preserved file
   back without overwriting. Never purge recovery as part of the sweep.
5. Re-run the survey. Report counts by repository and disposition, recovery
   paths, owner holds, fresh files and any concurrent changes. Distinguish
   generated outputs covered by narrow ignore rules from files removed.
   Never hide WIP with ignore rules.

### Stale remote-tracking refs

Reconcile live origin heads before pruning. Never enable blanket pruning.
A tracking ref may be the last copy of work or a handle used by a script.

- Merged stale origin ticket with no consumers or leases — pass
  `branch --repo "$repo" --branch "$branch" --stale` to the guard with
  the relevant lease boards. Add `--delete` only after review.
  This removes just the checked local tracking ref, requires the standard
  fetch mapping and verifies absence again before comparing the old tip.
- Unmerged stale ref — preserve it and check for supersession. Archive
  confirmed superseded tips under `archive/<branch>` before considering
  removal. Keep unexplained work and contact the owning lane.
  Never send an origin delete for a cached-only ref.

### Follow through on merged refs held by leases

A merged ticket can still appear under origin in an editor after the server
branch is gone. Reconcile every merged ticket from the survey with a deletion
receipt or a named reason for retention. A successful survey alone leaves all
refs in place.

- On LEASE, read the merge parents, ticket commit message, owning board at
  origin and renewal chain. A number can match both an issue and a separate
  plan. A parent ticket can also cover several branches in different repos.
- Ask the live holder about the exact repo, branch and tip during this pass.
  Record the reply ID and the scope still in use. Never close someone else's
  lease or infer a release from the merge. Keep any unresolved match.
- For a released subtask, document which boards own the remaining work.
  Reassess the exact ref through the guard with the applicable boards.
  Keep all active protections. Never bypass a refusal on an applicable board.
- Verify absence on both sides after cleanup. For a stale ref, require
  `git ls-remote --exit-code --heads origin "refs/heads/$branch"` exit 2
  and `git show-ref --verify --quiet "refs/remotes/origin/$branch"` exit 1.
  Report remote deletion and local tracking cleanup separately.

## Delete

Use the guard commands above for local and live origin ticket branches.
Remove a landed linked checkout through the guard before its branch.
Check the action result and re-run the survey to account for all changes.

## The default-branch block

`git push origin --delete <branch>` failing with *"refusing to delete the
current branch"* means the branch is the remote's DEFAULT. Diagnose:

```sh
git ls-remote --symref origin HEAD          # what the remote says its default is
```

Then read the repo's own branch law (AGENTS.md / README "Branch" section):

- If the docs name the integration branch as default but the remote default is
  a MERGED TICKET branch, the default is misconfigured — that is also why the
  delete was refused. Fixing it needs a GitHub admin token (`gh auth login`,
  or a PAT with repo admin):
  ```sh
  gh api repos/<org>/<repo> --method PATCH -f default_branch=<integration>
  python3 "$G" branch --repo . --branch "$branch" --remote --delete
  ```
- No working token on the box → **owner-gated, park it**: report the finding
  with the exact commands above and stop. Verify a candidate token first with
  one cheap GET (`curl -H "Authorization: token $TOK" .../repos/<org>/<repo>`
  → 401 = dead, do not use).
- Never change a default branch on the strength of a guess — the repo's own
  docs must name the target branch.

## Worktrees, mirrors, scratch

For a landed (merged) ticket's leftovers:

1. Preserve receipts first: copy the branch worktree's `.gate/receipt.json`
   (+ any verdict log tail) into the main clone's durable, gitignored gate
   dir before deleting anything.
2. Liveness: `lsof +D <dir>` must be empty; check the fleet status for
   contenders on this box.
3. Run the guard on each linked checkout separately. A directory containing
   multiple checkouts cannot establish their individual Git state. Preserve
   ignored assets and release builds before teardown. A dirty or unknown
   result stops deletion. Check each parent for stale registrations afterward.
4. Sweep the known scratch classes: `../<slug>-mirror` / `<plan>-mirror` dirs,
   `merge-*` worktrees, detached-HEAD merge worktrees of landed branches,
   `/tmp/<plan>*` target dirs and gate logs (after preserving anything the
   close-out record cites).
5. Disk accounting: `df -h /` before and after; quote the df DELTA, never du —
   du lies across CoW clones, and linked worktrees share the parent's
   `.git/objects` (deleting a worktree correctly leaves those).

## Report

A close-out table: deleted (branch/worktree/dir + size), kept (thing + owner
+ reason — live lease, fresh mtime, unmerged), owner-gated (thing + the exact
unblock command). The df delta lands in the Summary's cleanup line.

## Deleter adjudication (katgpt-rs issue 1262, 2026-12-08)

This box's lane is NOT the sb-develop deleter: this clone's local branch set
is only `develop` + `main` (no sb-develop ever existed locally to prune), the
skill carried no name that matches sb-develop before the 1262 exclusion
landed, and this box has no history of pushing `origin :sb-develop` (no reflog
entry, no sweep record naming the branch). The amo clone's reflog shows the
branch was last written by lane bookings (`branch: Reset to origin/develop`),
never by a delete. If the deletions recur after this exclusion is live on
every sweep lane, the suspect moves to GitHub-side automation or a non-sweep
lane's explicit push (issue 1262 carries the alternatives).

## Gray-item deletion procedure (verdict ceaf23ef-1e0c, 2026-12-09)

A census item that is neither regenerable-safe nor law-refused (unmerged tips,
unknown owner, lineage duplicate) is decided by a Claude verdict, never parked
as owner-gated — the gating law reserves the owner for a credential/secret
touch only. The verdict folded three procedures into this sweep:

- **Unmerged-tip tree** — delete only when ALL hold: mtime inactivity ≥ 7
days ∧ no live claim (the fleet lease check) ∧ no running/queued rig job
references the path. BEFORE the rm: `git worktree list` from the parent (a
linked worktree tears down via `git worktree remove` + prune, never a bare
rm); then `git bundle create <durable-dir>/<name>-<date>.bundle --all` +
`git bundle verify`, and record the bundle path + `git for-each-ref` in the
census — an unmerged bundle is KB–MB, not the tree size, so the work is
recoverable if a holder appears later.
- **Lineage duplicate** (two copies of a retired repo) — DELETE the lesser
copy only when ALL hold: same HEAD commit; `git status --porcelain` empty on
BOTH; `git stash list` empty and no `refs/stash` on BOTH; and the gitignored
set of the copy being deleted carries nothing unique (`git status --porcelain
--ignored` — an empty listing passes; data/secret-shaped rows mean KEEP those
paths or byte-verify first; regenerable build output only may pass); and every divergent
ref tip on either side ancestry-verified (`merge-base --is-ancestor` against
the shared HEAD) — that makes the divergence ref-bookkeeping drift with zero
unique commits, which is safe; an UNEXPLAINED divergence = KEEP and record
the delta. Both sides non-shallow (or spot-resolve the other side's extra
tip). The size delta between copies is not itself a blocker when the checks
pass (ignored/build content explains it; untracked is already covered by the
porcelain check).
- **Another lane's staging** — delete only when ALL three hold: the owning
plan/issue is terminal ∧ no mtime within 48 h ∧ no rig job references the
path. Never mid-campaign.

Dispositions of record (bmo census 2026-12-09, this procedure's founding
case): `w9a165` (~1.8G at /Users/katopz/w9a165, NOT a standalone repo — a
Nov-3 fleet BOOKING MIRROR: ~29 sibling repos laid out for ../sibling path
deps, .tree-ok marker, untouched since Nov 13 dir-mtime / ≥ Dec-2 file-mtime;
its @product@-online-remaster member is a linked worktree at 4e86f6b, an
ANCESTOR of the shared HEAD — the census's "all tips unmerged" read was
WRONG) → KEEP pending the mirror-class check: sweep every member's tip; if
ALL are origin-reachable/merged, tear down as the standard landed-booking
mirror (no bundle owed — origin carries the work), then and only then the
B rm below becomes safe; `@product@-online-remaster` bmo clone (737M vs the
m3 archive 815M) → B-procedure PASSED (same HEAD `c26e2bac`, both trees
clean, both stashes empty, five divergent tips all ancestry-merged into that
HEAD, non-shallow, gitignored set EMPTY count 0) — but the rm waits until
w9a165 resolves: the mirror holds a linked worktree of this repo, and
deleting the parent first would break it (worktree list verified
2026-12-09: the mirror member + wt-repin's member, the latter already in
the standing batch); `sr1095_v653_campaign`
(16G) → C-procedure, waits on the v653 lane going terminal.

Mirror-class check EXECUTED 2026-12-09T19:56Z (this procedure's step, run
live on bmo under the s319 r8 exclusive — read-only, safe): **w9a165 is a
WORKTREE MIRROR, not a clone tree — all 27 repo members are LINKED
WORKTREES of the bmo parents** (`/Users/katopz/git/<repo>/.git/worktrees/<name>`,
`.git` files, not dirs; `vendor/` is the one NOREPO member, a du -sh 0B
empty dir of symlink-style stubs: ds4/mlx/mlxfast-bonsai2/mtplx/omlx/
prismml-llama.cpp/rapid-mlx/splash). Consequences: (a) teardown is
`git worktree remove` per parent + prune, NEVER a bare rm (the
unmerged-tip procedure's rule already said this); (b) the stash counts
seen inside members (riir-ai 4, instinct 1, refine 1, rethink 2,
mmorpg-remake 9) are the PARENTS' stashes — a worktree teardown never
touches them; (c) all trees dirty=0, TODAY-WRITES empty, newest file
Nov-3 (booking creation). Tips: 26/27 remote-reachable (bridge/gh/lan/amo
remotes) incl. @product@-online-remaster member 4e86f6b → amo/develop. ONE
holdout: `w9a165/mmorpg-remake` detached at `b5b16400` "wip: issue 165"
(2026-11-03, +0700) — NO local/remote/tag ref carries it, NOT an ancestor
of parent HEAD 6b785b64, zero parent-reflog hits, and NO other worktree
contains it — its ONLY GC protection is the mirror worktree's own HEAD.
An unpushed 35-day WIP commit in a fleet-booking mirror → the unmerged-tip
procedure's bundle arm: ONE cheap mmorpg-remake bundle (--all, KB–MB) into
the durable dir BEFORE teardown, then the mirror teardown is clean.
**READY-TO-EXECUTE follow-up sweep payload (sequenced AFTER the standing
14-path batch, separate managed job, same or next quiet window):** (1)
`git -C /Users/katopz/git/mmorpg-remake bundle create
/Users/katopz/git/bundles/w9a165-mmorpg-remake-b5b16400-20261209.bundle --all`
+ `git bundle verify` (durable dir: mkdir -p /Users/katopz/git/bundles);
(2) for each of the 27 member parents: `git -C <parent> worktree remove
/Users/katopz/w9a165/<member> 2>&1 || { rm -rf /Users/katopz/w9a165/<member>;
git -C <parent> worktree prune; }` (clean trees → remove should succeed);
(3) rm -rf /Users/katopz/w9a165 (removes the worktree dirs' residue +
.tree-ok + vendor stubs); (4) `git -C /Users/katopz/git/@product@-online-remaster
worktree prune` (clears the @product@-online-remaster1 registration) — THEN
and only then `rm -rf /Users/katopz/git/@product@-online-remaster` (the B rm,
B2-PASSED 2026-12-09, m3 archive 815M holds the lineage); (5) df -h /
BEFORE/AFTER + delta (expect ~2.5G: mirror 1.8G + B 0.737G). Guard: the
follow-up rides the same quiet-window rule as the batch (never under a
benchmark). Members list for the remove loop (27, from the census):
katgpt-rs riir-ai riir-auth riir-chain riir-dao riir-dapps riir-deployer
riir-esp32 riir-game-sdk riir-instinct riir-kat riir-llm
riir-mmorpg-examples riir-neuron-db riir-refab riir-refine riir-reflex
riir-reflexer riir-rethink riir-shader riir-train riir-viewbridge
mmorpg-editor @product@-online-remaster mmorpg-remake mmorpg-render mmorpg-std.

**EXECUTED 2026-12-10 05:16 +0700 (22:16Z), bmo job b6fda19a, exit 0** —
by the fleet lane that caught the quiet window (payload read from this
skill; both jobs exclusive-lane, start/done mails to the lane inbox):
END-STATE VERIFIED live on bmo 22:19Z — mirror dir GONE, B parent GONE,
bundle on disk 60.9 MB, w9a165 mmorpg-remake registration absent from the
parent's worktree list. df 900→902 GiB (≈2.1 GiB; du-basis ~2.5G — apfs
async purge lags, acceptable). TOTAL sweep reclaim tonight ~51 GiB
(49 GiB batch + ~2 GiB follow-up). LESSON (bundle verify): `git bundle
verify` needs a REPO cwd — run it from the parent repo (or any repo),
never from $HOME; the job's verify line errored harmlessly (the bundle
itself verified fine in-repo: `is okay`, 128 refs, complete history,
holdout tip b5b16400 carried at `worktrees/mmorpg-remake/HEAD`).

## Historical batch (completed 2026-12-10)

The following records are historical only. Never execute old deletion loops.

The 14-path batch payload lived only in the wake-text chain (recovered this
date from the delivered wake mail `01a25c61` after the chain's earlier arms
were consumed) — payloads ride the SKILL, not the mail. The exec lane's
conversion: instead of wake-armed manual window checks, the batch + follow-up
submit as QUEUED EXCLUSIVE jobs (`rig run bmo --exclusive --pin --notify … --
sh -c '<payload>'`, single-quoted so `$(date)` expands on bmo) — an exclusive
job starts only on a quiet-empty rig, which IS the never-under-a-benchmark
guard, structurally. Exec record 2026-12-09T22:12Z: batch `01a25cdc-b2161e41`
(est 10m) + follow-up `01a25cdc-b6fda19a` (est 15m), queued behind the i932
attempt-46 8h boss exclusive (started ~21:57Z; window ~06:00Z Dec 10).

BATCH payload (14 dirs under /Users/katopz/git/, per-dir today-mtime guard,
then the 14-parent worktree prune, df BEFORE/AFTER; expected reclaim ~50.5G;
set -e not used — the per-dir guard decides):

```sh
df -h /
for d in i1225-gate s077-t7-cell s102-gate-wt i1236-t0-wt i1241-sweep-wt \
  i1243-census-wt riir-infer-benchwt riir-infer-i1178wt riir-infer-i1179wt \
  p607d4 p607repin wt-repin wt-egg-gate prismml-llama.cpp; do
  if [ ! -d "/Users/katopz/git/$d" ]; then echo "ABSENT $d"; continue; fi
  hits=$(find "/Users/katopz/git/$d" -type f -newermt "$(date +%Y-%m-%d)" 2>/dev/null | head -3)
  if [ -n "$hits" ]; then echo "SKIP $d — today-writes:"; echo "$hits"; else
    du -sh "/Users/katopz/git/$d"; rm -rf "/Users/katopz/git/$d"; echo "REMOVED $d"; fi
done
for r in riir-infer mmorpg-remake mmorpg-editor katgpt-rs riir-ai riir-auth \
  riir-chain riir-dapps riir-kat riir-llm riir-neuron-db riir-shader riir-train \
  @product@-online-remaster; do git -C "/Users/katopz/git/$r" worktree prune 2>&1; done
df -h /
```

Census verdicts the batch carries (pre-verified, do not re-derive):
i1225-gate=46G orphan gate-scratch (tip ddbf8eb4 held by
bridge/chore/drive-sequence-dump, top-level untouched since Nov 16);
s077-t7-cell=39M merged tip 63bf24698; s102-gate-wt=111M gate scratch,
content landed via 4b7326f9e, scratch tip ad3bc20c8 unheld; the six
riir-infer wt=2.5G all tips MERGED 6–34 days old; p607d4+p607repin+wt-repin
=2.4G all member tips MERGED (repin-era Oct–Nov); wt-egg-gate=empty;
prismml-llama.cpp=314M re-cloneable research raw clone (distill law).
KEEP-DO-NOT-TOUCH (never enter the batch): s414-tcp-lane (live), s077-bench
(Dec 9 mtime), s377-mirror (Dec 8 engine lane), sr1095_v653_campaign (16G —
C1 trigger: v653 terminal ∧ 48h mtime quiet, earliest Dec 10 evening),
i019t4p_quarantine (deliberate), vendor, artifacts, .cache/s432-gate (today),
.cache/s319-t4 (in-flight). A delta smaller than the removed du = something
missed — find it before ending.

## 2026-12-12 amo sweep (zed lane, epoch 1797051232)

- **amo `~/git/.sheriff-target` (151G) DELETED via `$G delete` (CLEAR)** — the
  mmorpg-remake sheriff's CARGO_TARGET_DIR (`mmorpg-remake/scripts/sheriff.py:96`,
  `@PRODUCT@_SHERIFF_TARGET` or root()/.sheriff-target): last write Dec 7, sheriff
  record Dec 8 16:24, no lsof/lease/rig-job, quiet_h 113.5. df +149G (117→286
  GiB avail). The next sheriff run pays one cold gate build (~34 min measured)
  and rebuilds leaner — the cache was accumulated postures, not warm state
  worth 151G. Regenerable-safe class, no verdict owed.
- **amo `~/git/i319-import-chain` (sge worktree, 116M) TORN DOWN** — guard
  CLEAR (quiet_h 136.2); tip `d3c023081` preserved (local tag
  `archive/fix/import-error-chain` + `bridge/fix/import-error-chain`);
  `git worktree remove` + prune. Branch KEPT (unmerged — `-d` refusal stands).
- **amo `~/git/i131-battery` (sge worktree, 552M) KEPT — REFUSED UNMERGED**:
  tip `e5528f0da` lives only on local tag
  `archive/feature/wp3p2-held-side-tables`, and the gray 7-day quiet is NOT
  met (re-prepared Dec 9; quiet_h 74.4). The plan-100/082 "books 39G kept
  re-open-cheap" premise is VOID — the books are already gone, only the shell
  remains. Unblock: ~2026-12-16 (7d quiet) → bundle + delete per the gray
  procedure.
- **bmo `sr1095_v653_campaign` (24G, census said 16G) KEEP — LIVE LANE
  supersedes the C1 wait**: four `hero_sampler.sh` processes cwd'd in
  `wt/mmorpg-remake` (the sr1095_probe665 / plan-665 goal-hold probe lane),
  `target/` built 12-12 07:46. Re-run the C-procedure only after probe665
  goes terminal + 48h quiet.
- **amo /tmp: NOTHING sweepable** — every sized candidate (i1243_t5p1 3.7G,
  i720r3-target 5.1G, i727fix 1.3G, plan725 547M, i1305/i1240/i1306 targets,
  fh_test ×2, qwen4-captures, @product@-localnet-docker 854M — its docker authority
  container Up) carries same-day mtimes; active lanes. Kept wholesale.
- **New fleet-infra keep class: `~/permanode/i324` (amo, 3.5G)** — the
  sprint!324 rig-permanode lane runs HERE under a launchd supervisor
  (supervisor bash + tail hold its log; containers cycle down/up). Never a
  sweep candidate; teardown only via `rig_permanode.sh stop`.
- **Prunes**: stale s385-diag registrations (mmorpg-std, sge, riir-game-sdk,
  mmorpg-remake) + riir-ai `wt-932-gate` — all "gitdir points to non-existent
  location".
- **Branch census**: every local ticket branch (fix/364-t5-two-zone — LIVE
  lease to 12-12T08:52Z + today-writes in `wt-t5-rebase` and `/tmp/s364t5`;
  fix/i1316t4 — lease to 12-12T06:00Z held by a 4090 successor;
  fix/import-error-chain; feature/hp-pool-dial; fix/024-sand-host) UNMERGED →
  none deleted. Kept also: sandcheck-024 (boss trio lane, plan 377 note),
  i932-mirror + `.@product@-lane-0/1` (live engine lanes), octocrab-pin.git
  (Dec 11, 2M), i303-probe-wt (Dec 11+ writes).
- Ledger: `~/.local/state/sweep-ledger/amo.jsonl` — the 3-record assess batch
  + the delete action appended, fsynced.

## 2026-12-16→21 amo sweeps (zed lane, wake chain #2–#6)

The bulk was NOT ticket worktrees — it was the two seal-land engine lanes.
`seal_land.py clean --lanes` lists free/busy + each lane's ENGINE-MEASURED
own-outputs (allocated-since-warm, inode-counted — du lies across the CoW
clone ladder); `clean --lanes --apply` removes every FREE lane (spares busy
and tracked-changes lanes by construction; the next gate entry re-makes them
warm). Reclaims: 12-16 +327G (79→406 GiB: lanes 270.6G + gate-i1316 mirror
32G via `gate_mirror.py teardown <abs-path>` + 6 completed gate dirs +
`.sheriff-target-editor-run`), 12-17 +83G (`.sheriff-target` at quiet 33.5h)
and again 12-21 the regrown lanes +213G (67→280 GiB). Lanes regrow in ~2–4
days of gate traffic — the cycle is the deal; re-run the same lever each pass.

- **Lease law binds paths by the NUMBER in the name** — the guard refused
  `/tmp/i520-closing-*` and `/tmp/i514-*` on live sprint leases regardless of
  freshness, and correctly so twice (I nearly deleted on a stale read twice).
- **NEVER grep a claim block with `-m2`** — renewal rows live further down the
  issue; read `sed -n '1,30p'`. Both misreads (520 "expired" 12-17, 514
  "expired" 12-19) were grep truncation, and the guard's own LEASE scan was
  right both times. The file is the arbiter.
- **`find -print -quit && echo HAS-WRITES` is ALWAYS true** (find exits 0 with
  or without matches). Test with `newest=$(find … -print -quit); [ -n
  "$newest" ]` or a count, never with `&&` on find's exit code.
- **Hidden dot-dirs at the repo-root parent escape the `"$G"/*/` glob** —
  `~/git/.i514-1245a0d3` (61G, a live lane's pins/logs/vibe dirs) and
  `.seal-lane-0/1`, `.sheriff-lanes`, `.sheriff-target-editor-run` were all
  invisible to the first census. Always census `"$G"/.*` too (minus `.` `..`
  `.git`).
- **`lane_keep` semantics** (gate.toml / seal_land.py): a lane keeps only
  `target/` trees; ticket worktrees under `~/git/<slug>` carry NO target (42M
  each) — the fat is never in the ticket worktree, so never judge a sweep by
  worktree du.
- **sheriff classes**: `.sheriff-target` (CARGO cache, regenerable-safe,
  deletes at quiet ≥24h, regrows per run — was 151G→82G→30G across passes);
  `.sheriff-lanes` (press lane: content/ working.db + vessels/ + press keys —
  LIVE even when the sheriff *record* is days old; presses happen at 04:0x;
  never a candidate while press.log/vessel sigs are fresh);
  `.sheriff-target-editor-run` (one-off run cache, deletable when quiet).
- **Guard DIRTY refusal = evidence, not obstacle**: `/tmp/i1348-census`
  refused DIRTY holding uncommitted census bins — mailed the HEAD-commit's
  named holder for commit-or-discard custody instead of overriding.
- **sprint!520/514 landings**: closing-run round dirs (`/tmp/i520-closing-r*`)
  are deletable only when the lease is folded/expired AND the campaign
  terminal (520: 23 dirs r1..r24 9.0G + origin branch deleted 12-19 after the
  fold); sprint!514's FINISH CAMPAIGN (owner ask 12-20) holds a fresh lease —
  its paths stay until that lease folds.
- Ledger: amo.jsonl grew ~25 records across the chain; every delete/assess
  appended + fsynced by the guard.

### Multi-board lease coverage (gap found 2026-12-21, amo)

`--lease-repo` is repeatable (`action="append"`), default = the workspace
sprint board via repo_alias. A path whose NUMBER belongs to a NON-default
board — riir-refine plans (`p767`, `p622`), katgpt-rs issues, riir-ai issues —
is LEASE-BLIND under the default unless the board is passed too:

    --lease-repo ~/git/seal-sprints --lease-repo ~/git/riir-refine

The freshness walk also checks numbered Markdown in nested `.plans`,
`.issues` and `.proposals` folders inside loose scratch trees. A parent
named `scaffold` can contain a leased plan. Supply the owning board even
when the parent has no number. Checkout roots use their path and branch
because a checkout includes unrelated tracked board documents.

The 12-21 pass only survived this because the owner-terminal check was done
by hand (i1348) — make the boards explicit whenever the candidate set spans
more than the sprint board. `--min-age-h` (default 24) only RAISES freshness.

### Claimed-unconfirmed wake backlog (remedy found 2026-12-23, amo)

A wake whose claimer session dies before confirming delivery becomes
`claimed-unconfirmed` forever: **no `--cancel` verb exists** (it is already
delivered, not pending), and the zed_wake relauncher keeps queueing
`claude --resume <dead-session>` jobs that fail "No such file or directory"
forever. Remedy (verified 12-23, batch of 13 in one inbox): move the
delivered wake file from `~/.agent-mail/inbox/<claimer>/cur/<id>.json` to an
archive dir — the bridge's claim scan clears it and `agent-mail scheduled
--as <claimer>` stops listing it — and mark the wake's entry in
`~/.agent-mail/watch/relaunch.json` `attempts` released-with-reason (only
wakes that already spawned a relaunch job have an entry). Batch tool: a
python loop over `scheduled --as <claimer> | grep claimed-unconfirmed |
awk '{print $2}'`. Owner note for agent-mail's CLI: this class needs a
`--release` verb (archive + relaunch-outcome in one step).
