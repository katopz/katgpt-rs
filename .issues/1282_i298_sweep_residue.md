# Issue 1282: residue from the i298 cargo-refine workspace sweep (leg 5: this repo)

**Status:** OPEN — filed by the riir-refine Issue 298 sweep lane (zed-ae65d0fa@amo, 2026-12-22).

**Claimed:** zed-a39a8108@amo, 1797976217, expires 2026-12-24T21:50:17Z



## Sweep receipt

Leg 5 of the riir-refine Issue 298 workspace re-sweep ran `cargo refine .` + `cargo refine fix .` over this repo at `b9ced97a5767` (origin/develop) in an agent-mail worktree (no siblings — the substrate repo), binary `cargo-refine 0.6.0 build 3f1dcbad2f14` (auto-oracle demoted). Landed as `f679a668a` on develop (ff over the in-flight upstream commit; 93 files, kept 165 compile-gated edits, 11 auto-reverted; fmt 93 files; 3,017 files / 28,010 spans; refine 278.8s). Certification complete: cfg-gate escalation verified 9 packages at `--all-features`, zero fell-backs — no uncertified cfg-gated kept edits (the hla/sense/types/pruners posture warnings name packages with no kept gated edits).

## Residue items

1. **31 secret-shaped literals in 22 files** (suggest-only, never auto-fixed; +94 digest-pins adjudicated benign and suppressed) — triage pass wanted; details via `cargo refine scan`.
2. **17,500 allow-by-default clippy-lane edits skipped** (per-lint census in the sweep log `/Users/katopz/.agent-mail/jobs/logs/01a29eba-e011-7582-bf08-f786ecffff3d.log` — doc_markdown×14,487, unreadable_literal×1,460, use_self×254, uninlined_format_args×218, cast_lossless×180, …). Recorded; `--groups` opts in.
3. **oracle-quiet disclosure (report-only):** 81/165 applied edits oracle-file-edit shaped (test/bench files — the 6 redundant_closure reverts in `bench_897_canonical_context_goat.rs` show the gate protecting GOAT-bench files correctly); credited_nonhack = 84/165, Noeri cross-check 84.0000.
4. **Fixer-gap note (report-only):** ~176,857 heuristic citations vs 165 compiled fixes — the known heuristic-citation-vs-visitor gap; `cargo refine --misses` is the queue.
5. **11 reverts of record** (the compile gate's rollback working on this repo's hottest files): tokenizer convex_toast_bridge useless_vec, compose_screen manual_map ×2 (one whole-file), bench_897 redundant_closure ×5, kv radix_prefix redundant_closure, kimi_k3_loop_alignment_probe redundant_closure ×2 — these lint classes need manual treatment on those sites (the documented divergence classes stay manual).

**Lease closed:** zed-ae65d0fa@amo, epoch 1797987200, was expires 2026-12-29T00:00:00+00:00 — items 1–4 disclosures, item 5 the manual-fix list; the sweep lane's residue duty for this repo is discharged by this filing. (claim record: zed-ae65d0fa@amo, epoch 1797987200, was expires 2026-12-29T00:00:00+00:00 — stale-claim fold-in 2026-12-23T02:3x+07 by the lease housekeeping lane, the 783/1369 precedent.)
