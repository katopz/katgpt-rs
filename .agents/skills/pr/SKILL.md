---
name: pr
description: Universal Do/Don't doctrine for opening and maintaining upstream pull requests as an agent — the trust rules distilled from real campaign rounds (slop tells, review-comment handling, CI triage, reply voice, force-push hygiene, rate ceilings). Use when opening a PR to any external repository, responding to a maintainer review, deciding whether a change is PR-worthy, writing or rewriting a PR/comment body, or triaging red CI on our PR; also when asked "how do we PR into X". Complements the campaign-specific skills (riir-refine's outbound-pr = the gated healer campaign lane; this one is the repo-agnostic etiquette + failure taxonomy).
---

# pr — upstream pull-request Do/Don't (agent doctrine)

Every rule below is something a real round paid for. Cite-the-round examples
are from mozilla/sccache PR #2977 (the worked example, 6 rounds, 3 owner
corrections, 2 CI breaks). When a campaign lane has its own skill (e.g.
`outbound-pr`), that skill's gates stack ON TOP of these — these are the
floor, not the ceiling.

## The one principle

**The PR is the fix + the verification story — nothing else.** Every other
rule is this principle applied to a surface: the diff, the body, the reply,
the cadence.

## DO

- **Do derive every factual claim from the primary source, in the same
  session.** Tool lists, config defaults, spec quotes, "their CI runs X" —
  fetch/grep the primary source before the claim is written. (Failure:
  "rsync with an exclude plugin" — rsync has no CACHEDIR.TAG support; the
  spec's own page lists it under "not directly sensitive". Caught by an
  external verdict; would have been caught by one curl.)
- **Do make the body agree with the diff.** After writing the body, re-read
  the diff and check every behavioral sentence against it. (Failure: body
  said "logs a warning", diff called `error!`.)
- **Do quote their exact numbers/defaults, not vibes.** ("defaults to 10
  GiB" not "can grow to tens of GB" — their config has the constant.)
- **Do verify at THEIR toolchain.** rustup their MSRV (rust-version field >
  rust-toolchain.toml > clippy.toml > ABSENT ⇒ refuse, never guess); run
  their CI's exact clippy flags; their fmt. The local bar is not the bar.
- **Do bench-then-PR for any perf claim.** Before/after at the target repo,
  pinned harness, box provenance (load/RAM/power beside every number). A
  number you have not measured does not ride.
- **Do answer reviews in short plain sentences.** Name the commit sha. Use
  their vocabulary. One idea per line. Open with the substance (the catch,
  the mechanism), not a pleasance ("Thanks for the quick review! Fixed all
  four:" is a ledger, not a reply).
- **Do own misreads in one clause.** "— sorry, I misread it as a main issue
  earlier" and move on. Over-apologizing reads worse.
- **Do patch existing comments (API PATCH) instead of posting duplicates.**
- **Do reply to the reviewer's inline thread, not the main PR discussion.**
  A review comment is a thread — reply with `POST /repos/{repo}/pulls/{n}/
  comments` carrying `in_reply_to: <their comment id>`, so the answer lands
  under their line where they read it. A reply posted as an issue comment or
  a top-level review comment orphans the thread and reads wrong (measured:
  the #3025 maintainer round — our first replies went to the main discussion
  and the owner called it out; the fix round went `in_reply_to` and the
  threads read clean).
- **Do re-grep the touched FILE for the pattern a review comment flagged
  before pushing.** A review comment is a CLASS signal, not a line signal.
  (Failure: maintainer flagged the hardcoded literal + manual read in the
  product; we fixed the flagged lines but 4 more literals + the same dance
  survived in the test 20 lines below — one more round.)
- **Do acknowledge an existing claimant before sending.** Read the issue's
  comments for "I'd like to work on this" — a PR over an unacknowledged
  open claim reads as sniping. One plain sentence naming the earlier offer
  ("X offered to pick this up; if you've started, glad to fold this into
  yours"), or take the design-comment-first lane on contested issues:
  post the shape on the issue, open the PR after a reply. (Caught by the
  hard verdict on our second sccache PR — darshpatel1052 had claimed the
  work two days before; our body answered his design question but never
  acknowledged the claim.)
- **Do ship the docs row in the same PR.** A new env knob, flag, or config
  surface gets its entry in THEIR docs file in the same change, in the
  file's own voice. The docs file is a reader of your surface — an
  undocumented knob is a near-certain review round (and the FC10 class:
  the sibling knobs were documented; ours weren't).
- **Do sweep the composite layers that route through your seam.** Every
  wrapper/composite/dispatch that calls what you changed is a reader — a
  gate added at a storage seam skips the healthy local tier of a
  multilevel wrapper too (the M3 catch: `MultiLevelStorage`'s read loop,
  three files from the diff, no tree-walk grep finds a call-graph edge).
  Grep for CALLERS of the modified functions, not just walkers of trees.
- **Do name the workload shape beside every number.** "Sequential" vs the
  issue's parallel repro changes the result (in-flight probes multiply
  under -j); if the issue ships a repro script, run it before/after or
  state explicitly that its workload was not measured. A ratio that
carries over only in one shape is scoped to that shape IN THE BODY.
- **Do answer every requirement the issue states.** The issue's stated
  requirements are a checklist — each gets a body answer or an explicit
  "not addressed". (Miss: the issue said "avoid overreacting to transient
  slowness"; our body never said how correlated timeouts under parallelism
  don't trip the gate at once.)
- **Do run a stale-event audit on any state machine your diff adds.** Every
  async completion path (a timeout, a cancel, a drop guard, a late response)
  that clears or resets shared gate/reservation state must carry the
  identity it belongs to — an admission id, a generation counter — so an
  OLDER read's completion cannot clear a NEWER reservation. Walk the overlap
  yourself before sending: cooldown shorter than the timeout, a read
  admitted pre-gate still pending, the reservation armed meanwhile — whose
  timeout lands next, and what does it clear? Ship the overlap regression
  in the same PR (measured: the #3025 maintainer round caught exactly this
  — our half-open recovery cleared the probe window on ANY timeout, so an
  older read's late timeout admitted a second probe while the first was
  pending; one generation counter + one identity-checked clear + one
  regression walking the maintainer's sequence closed it).
- **Do verify a zero before claiming it.** A "clean / 0 findings" claim
  carries its completion marker — the tool's build-finished/success line,
  a non-empty capture, stderr collected (never /dev/null). A command that
  dies before compiling (wrong flag order: lint `-A` flags before `--`)
  produces an empty capture that reads as a green zero. The pre-existing
  baseline is adjudicated FIRST: same command on pristine main, failures
  named, then read your tree as a delta against it.
- **Do count the staleness.** Before reusing any earlier pin, `git
  rev-list --count <pin>..origin/main` — never eyeball. The readiness
  verdict caught "two commits" that were 21, three of them
  bench-load-bearing. Re-run the gates whose inputs moved.
- **Do grep EVERY walk/scan of any tree your new file lands in.** Adding a
  file to a repo means every recursive iteration over that tree now sees
  your file — find them all before pushing, not in someone's CI. (Failure:
  a CACHEDIR.TAG broke `--debug-preprocessor-cache`'s third walk; two CI
  runs and a freebsd log line to find it.)
- **Do rebase onto current main before every push** and re-check whether a
  maintainer fixed your issue upstream mid-review (the lockfile we shipped
  was superseded by the maintainer's own identical commit the same day).
- **Do force-push with the same branch name** (`refine/<topic>`) during an
  open review round — it keeps the PR thread one diff. New commits only for
  separable concerns a maintainer might cherry-pick or drop independently.
- **Do keep fixes the maintainer can drop independently in separate
  commits** (e.g. an incidental lockfile fix as its own `deps:` commit).
- **Do check repo house style for commit prefixes** (`deps:`, `fix:`,
  whatever their history shows) and match it.
- **Do stop and report "nothing to send" as a PASS.** A clean tree at their
  posture means the gate worked. A manufactured PR is the failure.
- **Do expect first-contribution CI to need a maintainer's "approve and
  run"** (`action_required` state) — say so in the reply rather than
  re-pushing to trigger it. (Some repos auto-run on fork PRs — #3025's
  checks started within a minute.)
- **Do classify first responders by `author_association`, not by surface
  text.** Bots (Codecov, clippy, merge automation) post the first comment
  on most PRs; a scary "patch coverage X%, N lines missing" report is
  TELEMETRY, not a maintainer review — `author_association: NONE` + a bot
  login means no reply, no reaction, no re-push. Record the bot in the
  per-repo CI surface map. (Worked example: Codecov opened #3025's thread
  minutes after the send; the alarming −6.77% project delta was its own
  "HEAD has 9 uploads less than BASE" artifact — a fork PR uploads
  coverage from fewer CI jobs than main, so the project delta always reads
  as a fake regression; the real signal is patch coverage on the added
   lines, and only a maintainer's question makes it actionable.)
- **Do silence the fork's own workflows at send time.** Pushing a branch to
  the fork fires their `push`-event workflows IN THE FORK, where
  secret-dependent steps (Codecov token, deploy keys) fail loudly — and
  those runs NEVER appear on the PR's checks panel (which aggregates
  base-repo-context runs only), so the reds are invisible on the PR but
  read as "our fork CI is red" to any later agent. After the branch push:
  disable each fork workflow (`gh api -X PUT
  repos/<org>/<repo>/actions/workflows/<name>/disable`), cancel queued
  runs, note it in the send record. (#3025: `integration-tests.yml` failed
  at the Codecov upload — "Token required - not valid tokenless upload" —
  while the mozilla-side upload worked fine, proving coverage was measured
  where it matters.)
- **Do read your own diff as the maintainer will — four lenses, before the
  verdict and again before every review-response push.** A 14-round verdict
  arc on #3025 cleared the body, the bench and the root cause, and the lead
  maintainer's first review was still seven comments, all about the DIFF
  itself: (a) *parallel-path parity* — when the same accounting walks two
  paths (`get` and `get_raw`), put them side by side and reconcile every
  counter; ours drifted (`get` pushed a level onto `probed` before its
  timeout check, `get_raw` after — a timed-out level counted as a timeout
  AND a miss on one path and once on the other); prefer one shared helper
  so the paths cannot drift; (b) *self-duplication* — grep your own added
  lines for near-identical functions (`gated_get` ×3), duplicated
  budget/timeout blocks, and copy-pasted test fixtures; dedup BEFORE the
  send (each review round that patches only the flagged lines APPENDS
  another near-copy — consolidate whenever a round touches a file the
  third time); (c) *test-name vs seam* — every new test's name must match
  the seam its body exercises: a test that calls `storage.inner.get`
  directly proves nothing about the wrapper, passes green, and a reviewer
  reads it as padding; delete it or route it through the public path, and
  prove a stats/behavior test is not vacuous by mutating the code back and
  watching it go red; (d) *comment voice* — the body's voice rules apply
  to every comment the diff adds: one statement per contract, no doc
  copied from its neighbour (link it), no "leftover notes" narration
  ("… — instead, …"), no internal jargon ("in that posture", "the
  proposal"), and em dashes are a tell here too — "nobody will read such a
  long comment :)" is a review round you pay for twice.
- **Do run pristine-vs-diff adjudication from EQUIVALENT locations.** A
  clone sitting inside one of OUR cargo workspaces (`.raw/<campaign>/<repo>`)
  makes the target's integration suites fail for a path reason: their
  inner cargo builds walk up into OUR workspace ("current package believes
  it's in a workspace when it's not") while a pristine worktree in /tmp
  passes — 11 phantom reds on #3025's response round, and the older
  "sccache_cargo fails on pristine main" baseline was the same artifact.
  Run BOTH trees from workspace-free detached worktrees, diff the named
  failure sets, then delete the worktrees. A baseline measured from a
  different location than the candidate is not a baseline.
- **Do trace every wrapper and bound you add to the line that handles
  its failure — in EVERY commit.** A wrapper's tests being green says
  nothing about the wrapper: the tests may build the wrapped thing and read
  its shape while none drives a failure THROUGH the wrapper. (Failure:
  #3025, 2026-12-03 — a rebase resolution gated a two-level cache chain as
  a whole instead of each level. It compiled at default features, the tests
  were green, it was pushed, and it took no design verdict (the same
  resolution failed the per-feature checks, which CI caught days later). Three days later the lead
  maintainer showed the whole-chain gate never trips: the chain reports a
  level that outlasted its share as an ordinary error, which the wrapper
  counted as an answer and reset the gate with — and neither inner level
  had a gate of its own, so a stalled backend was cut on every lookup and
  never skipped.)
- **Do treat a rebase conflict resolution as NEW DESIGN CODE, never as
  mechanics.** Resolving a conflict is a design decision that takes the
  same verdict and the same gates as fresh code — "resolved to both sides,
  tests green, push" is how a bug ships, and it is how the #3025 wrap above
  shipped. A rebase that touches design takes the verdict and the own-diff
  read even though no maintainer commented.
- **Do put a gate or a bound where it can SEE the failure as a failure.**
  A wrapper around a composite does not observe the composite's internal
  failure modes — an inner timeout surfaces as a plain `Err(..)` result,
  i.e. as an answer. When gating or bounding a multilevel structure, wrap
  the LEAF where the timer can actually drop the future; the layer above
  only classifies. Before writing such a wrapper, answer in one sentence:
  "when the inner thing fails, what does my wrapper's match arm see?" —
  then name the test that observes it THROUGH the wrapper, and prove that
  test red by restoring the old shape.
- **Do read every comment you write AGAINST the code directly under it.**
  A comment is written from the design in your head and the code beside it
  is what shipped; the two can disagree, and the author is the last person
  to see it. (#3025: one rebase resolution gated a level on
  two lines and, directly above them, wrote "It is NOT individually gated";
  the same resolution added a 4-line comment, and the fix push after it
  restored the 2-line one it restated, eight lines below. Both were flagged
  in one review.)
  After writing or moving any comment — in an ordinary commit, in a review
  response, in a conflict resolution — read it against the lines under it;
  when restating a comment, replace the one it restates; one plain
  sentence, no internal jargon.
- **Do find where a line came from before you write its origin down.** A
  post-mortem that blames the wrong commit sends the standing rule at the
  wrong cause. On a rebased branch `git log -S` names the REWRITTEN commit
  and keeps its original AUTHOR date, so a line written last week can read
  as if it were in the PR's first commit. Check the committer date; check
  whether the upstream commit that introduced the surrounding code is an
  ancestor; and read the PRE-rebase objects (old pushed heads, the reflog).
  (#3025's round-3 post-mortem stated this origin three times: "four of
  five findings came from the rebase" — off by one — then "none" — wrong
  on the three that mattered, including the real bug — then "three, from
  the rebase lane; two from the first commit", confirmed on the pre-rebase
  objects. The first was inferred from an issue record; the second from a
  rebased `git log -S` author date.)
- **Do prove a new test discriminates BEFORE trusting its green.** Restore
  the bug (or the old design) and watch the test go red at the assertion
  that names the bug; then restore the fix and watch it go green. A
  mutation that compiles to a no-op (a closure on a path the future never
  reaches, a branch the timer pre-empts) proves nothing either way — report
  it as INCONCLUSIVE and mutate the thing the assertion actually reads
  (#3025: a `.map_err` on a caller-owned read was dead code because the
  chain drops the future at the cut; the timeout is recorded by the drop
  guard, so the gate-never-opens mutation was the one that counted).

## DON'T

- **Don't add attribution/disclosure/self-promo** — no "Generated by X", no
  tool name, no site link, no logo, no repro-advertising, no aggregate
  stats. (Owner ban 2026-11-02: AI slop + shameless self-promo; public-goods
  posture keeps it out until the grant lands.) The proof is the fix + the
  verification story.
- **Don't send a PR whose purpose is "having sent a PR".** If the scan says
  nothing, the round is a pass. A hand-authored non-evidence PR under a
  campaign banner is the Goodhart failure. (Failure: a convenience-feature
  PR sent as "evidence" — the owner's verdict: goodwill, outside the ledger,
  and it evidences nothing.)
- **Don't invent a new lane mid-round to justify a send.** Campaign/marketing
  posture is the OWNER's call (what counts as evidence, what we send into).
  Surface the options and wait if the scan came back empty.
- **Don't fix only the flagged lines.** (See the re-grep DO.)
- **Don't ship a test its own name can't cash.** A green test that
  bypasses the seam it names (calling `storage.inner.get` to "test" the
  wrapper) is the test-level green-zero: it passes forever and a reviewer
  reads it as padding — #3025's lead-maintainer round asked for its
  removal by name. Before the send, say for every new test WHICH seam its
  body goes through; for a stats or behaviour test, mutate the code back
  once and watch it go red (the vacuous-test catch on #3025 was found by
  re-running the old push order against the new stats test).
- **Don't ship near-copies in the diff.** Three `gated_get` bodies, a
  budget block pasted into `get` and `get_raw`, and a duplicated test
  fixture all survived fourteen verdict rounds and became three of the
  seven comments in #3025's first lead-maintainer review. Our own
  house rule is DRY — apply it to the outbound diff before a maintainer
  has to ask.
- **Don't trust your first root-cause read of a CI failure.**
  Reproduce
  locally, read the actual log lines (the failing stderr usually names the
  file — one freebsd log line contained the whole answer), and check whether
  the failure reproduces on a clean checkout of their main BEFORE writing
  "reproduces on main" in any reply. (Failure: we misattributed an
  `entry format 53` failure to their preprocessor rework; it was our file;
  the reply had to own it a round later.)
- **Don't expect their CI to be green, or to run at all.** First-contribution
  CI is maintainer-triggered (`action_required`) — zero runs for days is
  normal, and when runs appear, main's own pre-existing reds ride along
  (13 red jobs on our PR's first CI, all ONE upstream test broken by their
  own commit). Classify reds by grepping their logs for YOUR artifact
  names, never by job name; say so in the reply rather than re-pushing to
  trigger it.
- **Don't diagnose lockfile/dependency failures from the error text alone.**
  `--locked` failures: read the manifests of the involved crates in the
  registry (pinned reqs vs resolved versions) and check whether MAIN's lock
  is the broken thing. (Failure: "unpinned dep" — both versions pinned
  `= "0.12"`; main's lock was hand-merged inconsistent.)
- **Don't downgrade/upgrade deps inside a feature PR.** Minimal resolver
  delta, separate commit, or leave it to the maintainer.
- **Don't run repo-wide tools (fmt, tests, cargo commands) from the wrong
  working directory.** A `cargo fmt` with the wrong cwd reformats someone
  else's worktree — 52 files of sibling WIP in one incident; recovery was
  mtime triage + targeted checkout. Check `pwd` against the manifest you
  mean. Never `cargo fmt --all` in a repo with intentional drift or
  siblings.
- **Don't pile a competing PR onto another contributor's open PR** without
  an owner call, and don't argue in maintainer threads — rework or accept
  the close.
- **Don't exceed ≤3 PRs/day across the campaign, one PR per repo ever,
  never a re-PR after a close.** A repo block = permanent blacklist. Never
  CLA/DCO auto-sign — skip those repos.
- **Don't file issues on external repos** (the maintainer thread is the
  channel), don't auto-merge, don't ship dependency-bump PRs, don't send
  security findings as PRs (suggest-only, private disclosure path).
- **Don't keep persistent copies of their code.** Clones are ephemeral
  (`.raw/`, removed at close-out); only derived data (rule ids, shape
  classes, outcomes) survives in anything that ships.
- **Don't let a per-file edit tool stitch long ledger/record lines.** When
  updating round-based records, prefer appending whole rows or scripted
  replace with uniqueness asserts — three repair incidents in one record
  came from replace-instead-of-prepend edits.
- **Don't push a diff you have not read as the maintainer will.** Three
  review rounds on #3025 found diff hygiene a pre-push read would have
  caught: a comment contradicting the code under it, a duplicated comment,
  two identical match arms, a test named for behaviour its body did not
  have, and a 5-second real sleep. Each round patched the flagged lines
  and the NEXT round found the same classes elsewhere in the file. Before
  every push, read `git diff <base>..HEAD` in full — not just the
  incremental change — and hand that read to a different model or a fresh
  agent, so it is not anchored on the author's reading.
- **Don't ship a test that costs real seconds for no proof.** Sleep only as
  long as the path needs (a stall that a share cuts at 50 ms needs a
  literal a few times that, not 5 s), and name the test for what its body
  proves — a name saying "stalled" or "times out" over a body where
  nothing does is a review round. Grep new tests for `from_secs` and ask
  of each: is this wait ever actually sat through?
- **Don't trust a green feature-check without reading its warnings.** A
  `cargo check` per-feature arm passes with warnings, but CI's clippy runs
  `-D warnings` — a helper with no caller under some feature is a dead-code
  red the check arm hides (#3025: a new helper had one caller, inside a
  `cfg(any_cache_remote)` block; the no-default-features arm read PASS
  with one warning more than pristine main). Diff the WARNING COUNT against
  pristine main on every arm, and match the neighbouring `cfg_attr`
  allowance.

## The pre-push checklist (60 seconds, every push)

1. `pwd` is the repo you intend; branch is yours; base is current main — and
   the staleness is COUNTED (`git rev-list --count <base-pin>..origin/main`),
   with the gates whose inputs moved re-run.
2. Every factual claim in body/reply has a primary-source check this session.
3. Body agrees with the diff; no attribution block; no unearned numbers; the
   workload shape is named beside every number; every requirement the issue
   states is answered or explicitly not addressed.
4. Re-grep the touched files for the patterns already flagged in review; the
   composite layers routing through your changed seams are adjudicated; new
   env knobs have their docs rows; every async completion path that clears
   shared state in your diff carries the identity it belongs to (the
   stale-event walk: an older read's timeout/cancel must not clear a newer
   reservation), and the overlap has a regression.
5. Their MSRV: tests green, their CI clippy flags clean, fmt clean — every
   zero carries its completion marker (build-finished/success + non-empty
   capture + stderr collected), and the pristine-main baseline was
   adjudicated first so reds read as a delta.
6. The issue's comments checked for claimants; any claim acknowledged in the
   body.
7. Diff contains only intended hunks (`git diff` read top to bottom).
8. If perf claim: bench exists, box provenance recorded.
9. If review response: every inline comment answered IN ITS OWN THREAD
   (in_reply_to, never the main discussion), reply is short/plain,
   commit shas in the reply match what you're pushing, and the delegated
   verdict ran BEFORE the fix and the reply (diagnosis + planned fix +
   reply drafts go to the verdict first; the implemented diff goes back
   for a second round before push).
10. Own-diff read with the four lenses (the DO above): parallel paths
    reconciled counter by counter (or sharing one helper); no near-copy
    functions, blocks or fixtures in the added lines; every new test
    goes through the seam its name claims; every added comment is one
    statement, links instead of copying its neighbour, carries no
    leftover-notes narration or internal jargon, and no templating
    residue (`{EMD}`-class placeholders survive fmt, clippy and tests —
    grep the added lines for them; a verdict round caught one).
11. Pristine-vs-diff adjudication ran from EQUIVALENT, workspace-free
    locations (a clone under one of our cargo workspaces makes the
    target's integration suites red for a path reason) — the named
    failure sets are diffed, not the job names.
12. For every wrapper or bound the diff adds, in any commit: the question
    "when the inner thing fails, what does my wrapper's match arm see?" is
    answered in writing, and a test observes it THROUGH the wrapper and
    went red against the old shape. If the branch was rebased since the
    last review, each conflict resolution took the verdict as design code
    (not "resolved, green, pushed"). Any origin you are about to write
    into a record is read from the committer date and the pre-rebase
    objects, not from a rebased `git log -S` author date.
13. Every comment you wrote or moved is read against the code directly
    under it (none describes a design the code no longer has; none is a
    near-copy of another). Every new or changed test: its name states what
    the body proves, a mutation of the thing each assertion reads made it
    red (a no-op mutation is INCONCLUSIVE, not a pass), no `from_secs`
    literal is sat through for longer than the path needs, and every
    feature arm's WARNING COUNT matches pristine main — not just its exit
    code.
