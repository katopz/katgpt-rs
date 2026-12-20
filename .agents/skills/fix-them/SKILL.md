---
name: fix-them
description: Batch-fix mmorpg-sprints issues end to end. Scan .issues for unclaimed or dead-holder claims, steal stale claims with proof + inform the holder, group 2-3 same-effect issues into one batch branch (fix/NNN-NNN-NNN-slug), solve via subagents, and land through ONE gate run per batch with the rebase-until-landed loop. Speed arms consume the build-tricks skill's record-carrying rows. Use when the owner says fix-them, batch-fix, fix the issues, or asks to continue a batch from BATCH.md.
---

# fix-them — the mmorpg-sprints batch-fix lane

Repository names in examples are contract keys. Resolve them with `scripts/repo_alias.py` in katgpt-rs before using paths. Read the local prefix from the workspace sprint board’s `scripts/workspace_aliases.txt`. Substitute it for `@product@` (uppercase for `@PRODUCT@`) in examples. Do not run an unresolved example.

One pass over `mmorpg-sprints/.issues` that turns the open-issue pile into 2–3-issue
batches landed through ONE gate run each. Built for the owner's pain: a gate costs an
hour+, so issues that can share a branch share a gate. The map lives in
`mmorpg-sprints/BATCH.md` — the one-stop surface for restarts and auto_prompt successors
(the overflow handoff's Summary (4) carries `BATCH.md: <batch>`).

## Entry points

- `fix-them` / `batch fix` / "fix the issues" → a fresh cycle (steps 0 → 8).
- "continue the batch", a restart, or an overflow handoff whose Summary (4) names
  `BATCH.md: <batch>` → RESUME: fetch, read that batch row in `mmorpg-sprints/BATCH.md`,
  re-run the scan to refresh leases, continue at the row's state. Rows are
  self-sufficient (paths + commands) — never "see above".

## 0. Sync

`git fetch origin` in the mmorpg-sprints clone FIRST, then in every repo the last
BATCH.md row or this scan touches. The lease check never fetches itself — a stale
fetch reads as a clean scan.

## 1. Scan (from the mmorpg-sprints clone; any box, the sibling layout)

```sh
git fetch origin
python3 ../katgpt-rs/scripts/claim_lease_check.py
grep -H -E '^\*\*(Status|Claimed|Lease closed)' .issues/*.md
```

Partition every file: UNCLAIMED / LIVE / EXPIRED / CLOSED-unreshaped / MALFORMED /
EMBEDDED. Fix MALFORMED + EMBEDDED claim lines FIRST (`--lint <file>` prints the
reshape) — a blind claim file poisons the lease check for every lane. Emptiness
claims come from THIS scan, never from memory (terminal-scope law); box-scoped
counts say "from this box" and list every open unit found with a route.

## 2. Liveness + steal

A LIVE claim is not ownership until the holder proves alive. Probe before touching:

- Same rig: the holder's session present in `list_threads` (idle/generating = alive).
- Cross-rig: `agent-mail rig status <rig>` agent list; an inbox with undelivered
  backlog / no wake armed is dark.
- Repo activity: `git --no-pager log --grep "Session: <holder>" --since="24 hours"`
  in the batch repo; worktree/target mtimes; the holder's jobs in the rig queue.

Steal bar (evidence-first — the sprint!024 succession precedent):

- **EXPIRED** lease → claimable directly (a re-read, not a ceremony); still note the
  takeover in the Status line.
- **LIVE but dead** (holder absent from rig status AND no 24 h repo activity, or a
  dead inbox + no rig jobs) → steal:
  1. Append `**Lease closed:** <old-holder>, <epoch>, was expires <ISO> — <one-line
     evidence>` (absent-from-rig + activity dates; an owner word is the strongest
     signal and goes in the row).
  2. Replace the `**Claimed:**` line with our own lease — its OWN line,
     `<session>, <epoch>, expires <ISO+48h>`, NOTHING after the expiry token; update
     the Status line.
  3. Mail the old holder: `agent-mail send <old>@<rig> "took sprint!NNN — evidence:
     ...; shout if you were mid-flight"` — record delivery; undelivered is said in
     the row.
  4. `python3 ../katgpt-rs/scripts/claim_lease_check.py --lint <file>`, then
     commit+push BEFORE implementing (the push is the arbiter).
- **LIVE and plausibly active** → NEVER steal. Coordinate by mail or batch around
  the holder.

## 3. Group into batches (2–3)

Cluster by (a) primary repo, (b) effect area (title + the `**Repos:**` line), (c)
shared gate cost. Size 2–3 — enough to amortize the gate, small enough that one red
stays adjudicable.

- **SKIP, never batch**: owner-lane / owner-gated rows (Status names golfktp /
  owner / routed-to-owner / GATED-by-owner-ruling), standing sweep checklists (e.g.
  sprint!344), big solo lanes that need their own rig cells (e.g. sprint!024,
  sprint!414), `.issues/GOLF.md`.
- One batch = one slug, ascending numbers: branch `fix/353-358-browser-interaction`.
  Every game repo the batch touches gets the SAME branch in its own worktree
  (`git worktree add ../<slug>-<repo> -b fix/<batch> develop` — worktrees beside the
  clones so `../<sibling>` path deps resolve). **The worktree is shared, never
  per-issue**: all 2–3 issues and every subagent work inside the ONE worktree (the
  sharing boundary is the DISJOINT WRITE SET, not the tree); a lane that spawns a
  worktree per issue has misread the design. Concurrent batches in the same repo
  each get their OWN worktree AND their own target dir (the shared-target hazard);
  a SEQUENTIAL next batch in the same repo may CoW-clone a warm target (`cp -cR`)
  instead of cold-building — from the MAIN clone's `target/` (the same source the
  @product@-land engine clones from; a predecessor's target only before its teardown),
  ONLY between lanes of the same kache arming (armed/unarmed never mix), and never
  into an engine-warmed gate mirror. INSIDE one batch the shared worktree means a
  shared target dir: subagents' cargo runs serialize on the build lock and
  different feature sets invalidate each other's fingerprints — expected and
  correct (same source tree, so the want-A-got-B class does not apply); the
  batch's single gate run is still the verdict, never a reason to split worktrees. riir-* repos in the batch take NO
  branch — commit straight on `develop`, message carries `fix(i353-358): ...` so the
  numbers stay greppable there too.
- Paired landings (mmorpg-std + its consumers) → the `git-workflow` paired road: one
  branch name in every touched repo, gate the consumer halves against it, land
  back-to-back.

## 4. BATCH.md is the map (CRUD at every state change)

`mmorpg-sprints/BATCH.md` — create it if missing; update + commit at: batch proposal,
claim, worktree/target-dir creation, gate start/end, rebase, landing, teardown. One
row per batch: issues + lease state, branch names, worktree paths, CARGO_TARGET_DIR,
gate posture, state (`PROPOSED → CLAIMED → IN-FLIGHT → GATED → LANDED / EJECTED /
ABANDONED`), one-line resume note. auto_prompt successors read the row named in
Summary (4) — keep every row self-sufficient.

## 5. Claim + solve via subagents

- Claim EVERY batch issue first: own `**Claimed:**` line + Status update, `--lint`
  the file, commit+push (one commit covering the batch is fine; the push is the
  arbiter).
- One `spawn_agent` per issue. The subagent sees none of this context — its message
  carries: the issue path (it reads it), the worktree path + branch, the repo's
  AGENTS.md pointers (boundary, lint law, test gates), constraints (no develop
  commits, no sibling moves, mechanical lints via `cargo refine`, fix the root
  cause), and the expected output (files touched, why, repro/test notes). Parallel
  subagents REQUIRE disjoint write sets; same-crate overlaps serialize.
- The lane (you) integrates: review every diff, run the cheap pre-flight — scoped
  `cargo clippy` on touched crates + each issue's own repro/unit test — BEFORE the
  hour gate. Mechanical clippy findings → `cargo refine fix` (bare = dry run;
  `--verify-args "--features <set>"` for gated code).

## 6. ONE gate per batch

The batching IS the gate amortization — never a full guard per issue.

- Posture: game repos → `scripts/gate.sh` from the branch worktree (the MERGE
  TIER — scope measures affected crates; measured ~3.6 min warm vs 34 min full).
  The sheriff owns develop's full gate post-landing; a red the branch did not cause
  is adjudicated against develop's known-red signatures, never fixed by the branch.
- Box: `agent-mail rig status` first — never a gate on a BUSY/battery box. The
  box-slot law is fleet-wide (build-tricks): two slots per box, EVERY cargo
  invocation a lane makes goes through one (`scripts/box_slot.py` where the repo
  ships it), a third concurrent cargo lane is banned — wait, never race. Long
  cells go to a rig (`agent-mail rig run --est ...`).
- Gate env — build-tricks' gate arm, records there: `KACHE_DISABLED=1` (the exact
  literal), `CARGO_INCREMENTAL=0` (the free ~3× CPU cut), `CARGO_BUILD_JOBS =
  cores ÷ 2`, `--locked` (or restore a rewritten Cargo.lock before reading the
  verdict). Isolate `CARGO_TARGET_DIR=/tmp/<batch>` (disk <1 GB → the SDXC twin) —
  a shared target dir defeats even a worktree split (the want-A-got-B class).
  Hand-CoW warm (`cp -cR` of a warm `target/debug`) arms ONLY on the batch's OWN
  worktree or scratch tree — never hand-warm a @product@-land gate mirror; the
  @product@-land engine CoW-warms its mirrors itself at gate time.
- Red in-batch: fix, re-run the same gate. Eject an issue to its own batch ONLY
  when it is the sole cause of a red class — record the eject in BATCH.md
  (EJECTED). No preemptive splitting.
- Rebase-until-landed: before gating, fetch — if develop moved past the branch
  point, rebase non-interactively onto the new tip and re-run ONLY the
  moved-overlap scope; at landing `land.sh` re-runs the overlap itself. Loop until
  landed; more than 3 cycles → mail the colliding lane and sleep between attempts
  (never hot-loop).
- Mixed batches (a game branch + riir-* develop commits): the riir-* commit lands
  ONLY after the game branch's gate is green — or is written safe-standalone. The
  consumer half gates against the LOCAL uncommitted riir-* change through the
  sibling path deps — never a half-fix sitting on develop under a red branch.

## 7. Land + close + teardown

- game repositories: `scripts/land.sh` on the green receipt (landing lock, lease-push,
  overlap rerun, mirror/worktree cleanup). Hooks never bypassed (`--no-verify`
  banned; `@PRODUCT@_ALLOW_DEVELOP_COMMIT=1` only for an owner-named develop fix).
- riir-*: already on develop.
- Close each issue IN THE SAME ACT: tick the tasks, note + ref the landing hash in
  the doc, fold `**Claimed:**` into `**Lease closed:** ... discharged <hash>`, then
  REMOVE the issue file, record the removal in mmorpg-sprints `HISTORY.md`, and
  update `TASKS.md`. Update BATCH.md rows to LANDED with hashes.
- Teardown: worktrees + their `target/` + `/tmp/<batch>` + mirrors; verify with
  `df -h /` (the delta must cover the deleted `du`). Subagent leftovers ride the
  same act.

## 8. Verdict discipline

Design calls mid-fix → `request_verdict` (record the verdict in the issue/plan).
Perf claims → `cargo refine` first, GOAT-gated flag, `bench_preflight.sh`
PROVENANCE. A bad result → a Claude verdict before assuming a bug. New dep/crate/
module → the repo's `BOUNDARY.md` + the boundary-guard skill first.

## Standing speed checklist (pro-grade fast tests that still yield quality)

**The arms are `build-tricks`' rows, not re-derived here** — that skill is the
fleet's apply-now speed book, every row carrying its record; fix-them keeps only
the batch-specific rows below and obeys the same law: a trick arms only where its
record allows, and a measured negative (see build-tricks' refusal rows — sccache,
blaze, the cargo fork, kache-on-gates, flint-WATCH among them) is never re-tried
without new evidence.

1. **Merge tier, not the full guard** — scope-derived affected crates only; the
   sheriff covers develop wide.
2. **One gate per batch** — eject-on-red, never preemptive splits.
3. **Narrowed layers while iterating** — `ci_feature_guard.sh --layers/--since` for
   a few layers; the full scope once, at the end.
4. **Parallel lane drivers on a quiet box** — `guard_parallel.sh` /
   `test_gate_parallel.sh` where the repo ships one; serial when loaded.
5. **Caches + isolation** — per step 6's gate-env bullet and build-tricks' arms
   (one copy lives there, not here — never re-derive).
6. **box_slot build queue** — two slots per box, shared with sibling gates; wait
   instead of racing.
7. **Cheap pre-flight** — scoped clippy + the per-issue repro before the hour gate;
   fail in minutes, not hours.
8. **Count floors over wall-clock bars** — load-invariant verdicts are lane-safe;
   timing rows run alone, exclusive, after `bench_preflight.sh`; never quote a
   build-time or perf number without build-hygiene's preflight bar.
9. **Doc-only merges skip cargo** — the owner carve-out; batch the doc-only
   closures separately (minutes, not hours).
10. **Long cells to rigs** — `agent-mail rig run --est` with durable state +
    `--resume`; never a >20 min run that cannot resume.

## Stop rules

- BUSY box → route the gate to a rig; never gate or bench on a contender.
- No steal without dead-proof; no owner-lane touches; no riir-* feature branches;
  never `mv`/`rm` sibling repos; never trust a summary alone — re-scan.
- End with the fleet Summary format; section (4) carries `BATCH.md: <batch>` so any
  overflow successor resumes from the map.
