# Audits — One-Off Consolidation / Rubric Audits

> **What you find here.** Point-in-time audits that informed a structural
> decision. These are historical records, not living API docs — kept here so the
> reasoning behind a refactor or rubric stays traceable.

## Workspace registration and feature counts (2027-01-02)

Issue 1301 closed with `9f42dc39f`. Both README files now reflect the
635 feature flags measured at registration, including 162 default-on.
Restoring the missing riir-remotion checkout and registering ajian-motion-rs
brought all 11 population checks into agreement across 46 repositories.
Job `b64df5ad` passed all 37 documentation checks without exemptions.

The new audit rows record initial findings at ajian-motion-rs `f713f1c`,
including nine implicit file encodings, four console scripts without
encoding safeguards and one finding in each subprocess encoding category.
Registration checks membership. It does not repair these scripts.

## Workspace registration audit (2027-01-01)

Issue 1296 closed after verifying `5382644b5`. The registration gate
found the riir-remotion entry across the governed files. With the clone
present, all 37 checks in `scripts/docs_gate.sh` passed.

## Least-squares migration audit (2026-12-30)

Issue 1294 closed in `1846d695b`. Five callers adopted the
[shared fit](../01_orientation/overview.md#least-squares-fit) from `a809910e5`
after comparison against their previous results at a relative tolerance of
`1e-9`. Bench 612 still uses its original calculation (`2de611ff6`).
Its comparison requires the full dataset selected by `PYRAMID_612_FULL_DIR`.
See [the migration record](../../HISTORY.md) for the individual decisions.

## Lease timestamp audit

The newest claim epoch decides which renewal wins. A clock set ahead can
therefore hide a later renewal. Since `a965be07e`, running
`python3 scripts/claim_lease_check.py --lint <file>` rejects an epoch more
than one hour ahead of the checker’s clock (`FUTURE-EPOCH`). A read-only
scan also flags a lease spanning more than 49 hours (`OVERLONG`, including
one hour of clock tolerance on a 48-hour lease).

Neither warning releases a live lease. Coordinate with the holder before
changing the row. Use `date +%s` for the replacement epoch, set expiry in
UTC and lint the file before pushing. Run the checker with `--self-test`
to verify both thresholds and the live-lease behavior.

## Workspace cleanup audit

The [leftover sweep](../../.agents/skills/leftover-sweep/SKILL.md) gained a
read-only inventory and targeted origin tracking cleanup in `9af093164`.
Run `python3 .agents/skills/leftover-sweep/tools/sweep_guard.py survey --live origin`
from the repository root. Each checkout reports its comparison base, refs,
worktrees and dirty paths. Unchecked peer refs and missing remotes require
separate verification. Only a confirmed missing upstream head can qualify
for targeted stale cleanup. Preserve unmerged tips and active work.

Since `59751c831`, inspect `totals.review` and each dirty path’s `review`
field before retiring scratch files. An `index-only-delta` means the
working file matches HEAD while the index holds a different version.
Preserve both and notify the holder.

For confirmed disposable untracked files, run the guard’s `scratch`
command with the owning lease boards and closure evidence. The default
run assesses the file. With `--delete`, the guard moves eligible files
to `~/.local/state/sweep-ledger/recovery`. Verify the receipt and the
source path’s absence. Restore only to a vacant original path.

In `6bc4d894d`, the guard began checking numbered documents inside loose
scratch trees. Supply each owning lease board. A neutral parent directory
can contain a leased plan even when its own name carries no ticket number.
The self-test covers both the nested refusal and a harmless numbered log.

## Cross-platform worktree verification

Issue 1278 closed with Zed `89215ae99b1`. The remote worktree probe selects
the target shell and preserves the same success, missing and completion markers
on POSIX and Windows PowerShell 5.1. The live POSIX-to-Windows test
(`a3ff1dff8`, job `01a281f9`) queued successfully, staged a worktree and read
its fixture from the payload. The executor needs a program as its first
argument. Use a command interpreter for shell builtins. Staging looks under
the remote account’s home Git directory, so confirm the repo exists there.

## Docs

| Doc | Role |
|---|---|
| [`loser_sweep_audit.md`](loser_sweep_audit.md) | Phase 0.5 — loser-sweep audit (Proposal 003) |
| [`claim_rubric_audit.md`](claim_rubric_audit.md) | Claim-rubric audit — research notes vs `Claim` fixtures (Plan 307 T4.2) |
| [`cross_repo_consolidation_audit.md`](cross_repo_consolidation_audit.md) | Cross-repo consolidation audit — riir-ai / riir-chain / riir-neuron-db (2026-07-06) |
| [`code_smell_file_size_audit.md`](code_smell_file_size_audit.md) | Code-smell + file-size audit (Issue 162 + sub-issues 164–178, 2026-07-17) — split outcomes, KEEP verdicts (weaver / tree_builder), softmax audit, stale-TODO audit |
| [`doc_status_auditors.md`](doc_status_auditors.md) | Doc-status auditors — `scripts/bench_doc_audit.py` (`.md` labels) + `scripts/cargo_comment_audit.py` (Cargo.toml inline comments); run-after-promotion discipline (Issue 180, 16-session audit cycle 2026-07-18) |
| [`sibling_doc_drift_auditors.md`](sibling_doc_drift_auditors.md) | Design record of the doc-drift auditors' current shape — dialect blindness, `(package, feature)` reachability closure, `on by transitive default`, canaried pins, the three cadence tiers (Issue 702, closed 2026-09-01) |
| [`cfg_gated_silent_zero_pass.md`](cfg_gated_silent_zero_pass.md) | `#![cfg]`-gated targets that print a green `0 passed` — corrected 19-repo measurement, the release-profile retraction, the load-bearing token table, and the open sibling T3 table (Issue 713, closed 2026-09-03) |
| [`alloc_gate_per_thread_counter.md`](alloc_gate_per_thread_counter.md) | Alloc gates counted sibling tests' allocations — per-thread `ThreadCounter`, two-sided verification, provenance of `62911111` (Issue 714, closed 2026-09-03) |
| [`percentile_index_tail_support.md`](percentile_index_tail_support.md) | The 12→0 repair campaign that took its own sites out of the population — the `TRUNC-VAR` variable-p class, the `.trunc()` hole, the exact floor-vs-nearest-rank boundary, and why the floor is not ratcheted (2026-09-03) |
| [`ci_compile_vs_execute_axis.md`](ci_compile_vs_execute_axis.md) | Compiles is not runs — CI compiled 480 test / 176 bench targets and executed none; the 4th rung after Issues 704/706/713, the 3-repo cross-workspace sweep, the two-tier resolution (scoped weekly + dispatch-only full run), and the `--all-targets` excludes doc-tests axis it found (Issue 718, closed 2026-09-04) |
| [`debug_release_profile_axis.md`](debug_release_profile_axis.md) | The profile is part of the claim — orphaned `#[cfg]` across a blank line (Issue 715) and the full gate's release Layer 6 (Issue 716), both closed 2026-09-03 |
| [`suite_membership_census.md`](suite_membership_census.md) | Which test targets does anything name — the per-target "gate nobody runs" census (865/868 class as a standing instrument), first census 2026-09-04: the 346 actionable rows land exactly on this repo's 723 and riir-train's 507 documented populations |
| [`q2_matvec_bandwidth_levers.md`](q2_matvec_bandwidth_levers.md) | Q2_0 matvec vs the M3 CPU streaming roof (Issue 937): software prefetch refuted on M3 + 4090 (retired), isolated fewer-threads peak does not transfer in-model, the decode spin pool's 11-worker macOS default confirmed; in-model ~100 GB/s of ~125 |
| [`float_reduction_order_tie_band_determinism_audit.md`](float_reduction_order_tie_band_determinism_audit.md) | Reduction-order + tie-band determinism census (Issue 940): every f32 reduction/pick feeding committed state classified (pinned / platform-lane / local), the tolerance + HashMap-order pick hazards, the NaN-panic sorts, and the fix queue — the `bridge_certified` ordered-dot pattern exists, every other committed lane lacks it |

## Watch registration verification (Issue 1280, closed 2026-12-20)

The registration pins landed in `cef44fadb`. The branch census correction
in `c84d66228` distinguishes the Watch project's development branch
(`develop`) from its remote default (`main`). For a second-machine check,
use real clones. The population walk excludes symlinked repositories.

Amo job `01a29412-3230-78f0-b1ba-77b4fd525247` tested katgpt-rs
`1bd20b7ee` with riir-infer-watch `78cba51f`. All 41 fetches succeeded,
all 37 docs checks passed, and the numbering sweep passed its ratchets.
Watch was current and had no collisions or stale counters. Four snapshots
lagged upstream in paths covered by the sweep, so the result covers only
the tested revisions of mmorpg-sprints, riir-mmorpg-examples, riir-refine
and riir-train.

## Archived training references (2026-12-27)

riir-train retired Plans 084 and 401 in `12d9929b`. The last tree containing
both plans is `0f1d3e7f`. [Research 463](../../.research/463_moka_freeze_thaw_lever_audit.md)
now links to the Go training example. [Research 554](../../.research/554_PC_ALM_Ballistic_Dual_Wave_Credit_Propagation.md)
links to Bench 597 for the PC-ALM result. Neither change alters a feature default.

## Note

These are kept under `.docs/` rather than `.research/` because each documents a
**structural decision inside this repo** (what to delete / how claims must be
evidenced / where consolidation ends), not an academic distillation. If an
audit's decision is fully absorbed into code + plans and no longer needs a
standalone record, it can be deleted; until then it lives here.

## M5 belief drafter timing

[Bench 1012](../../.benchmarks/1012_m5_drafter_signature_panels.md) closes
the issue 1297 measurement audit using probe `4f3e6d203`. Both fixed
panels failed G8 at 0.75. G2 passed every cell. The performance gate
remains unchanged. [Bench 1013](../../.benchmarks/1013_m5_belief_cache_oneshot.md)
closes issue 1298. One-shot hashing for small keys (`32126f0e6`) passed
both fixed G8 panels and all G2 cells. There were 218 individual G8 misses
across 816 cells. The panel result does not guarantee individual timings.

Issue 1299 closed with `535ebb60b`. The root default `belief_drafter`
selects one-shot hashing up to 128 bytes. Larger keys stream. Direct
`katgpt-speculative/belief_drafter` users retain the streaming option.
The default Cargo feature graph matched the tested one-shot graph exactly.
Disabling root defaults left one-shot off. (Doc-sync 1288th pass: the
feature row lives in this audit + Bench 1013 — the catalog tables do not
enumerate `belief_cache_oneshot`, which sits inside the default-on
`belief_drafter` graph, matching the overview's default-on row.)

Release job `8c353e7b` passed 339 library tests and nine drafter checks
per configuration, the outcome-cache control and strict test Clippy.
In both modes 3,072 warm misses at 124, 128 and 132 bytes allocated
nothing. A hit allocated exactly 64 bytes for its owned output.
Three timing tests were excluded from this shared job. Bench 1013
supplies the M5 panel evidence.

Issue 1300 added copy, position, round and byte-twin diagnostics in `95a492070`.
See Bench 1013 above for the individual miss distribution.
