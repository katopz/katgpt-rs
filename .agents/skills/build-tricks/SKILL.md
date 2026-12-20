---
name: build-tricks
description: The fleet's standing build and test speed-trick book as apply-now arms — kache on job lanes, CARGO_INCREMENTAL=0 on gates, pilot_dylib dev loops, isolated CARGO_TARGET_DIR per plan or lane, APFS-CoW warm clones, box slots, profile discipline — each row carrying its record and its banned tiers. Use when running builds, tests or benches on any workspace repo, when wiring a job lane or gate env, when a loop feels slow, or before quoting build-time numbers. Sibling to build-hygiene (the hygiene and profile gate) — that one audits, this one applies. The apply-now half of mmorpg-sprints proposal 002; the planner automates this book later.
---

# build-tricks — the fleet's apply-now build/test speed book

Repository names in examples are contract keys. Resolve them with `scripts/repo_alias.py` in katgpt-rs before using paths. Read the local prefix from the workspace sprint board’s `scripts/workspace_aliases.txt`. Substitute it for `@product@` (uppercase for `@PRODUCT@`) in examples. Do not run an unresolved example.

The trick book proposal 002 (mmorpg-sprints) will automate, usable today by hand.
Sibling skill `build-hygiene` owns the quarterly audit, the profile discipline
and the A/B bar — run it before quoting any number. This skill is what you SET
when you actually run something.

## The law

- A trick arms only where its record allows. Every row below names its record
  (bench or verdict). Never re-litigate a measured negative without new
  evidence — a new upstream version plus a pre-registered A/B, never a vibe.
- Two build slots per box (`box_slot.py`, sprint#262). Every cargo invocation a
  lane makes goes through one; a third concurrent cargo lane is banned.

## The arms — what to set, where

### Job lanes (`rig run` on amo/bmo/4090)

- `RUSTC_WRAPPER=kache` + per-lane `KACHE_CACHE_DIR` and `KACHE_RUNTIME_DIR`
  (ADOPTED 2026-11-16, riir-refine Bench 157 — never blanket `kache init`).
- A DISTINCT `CARGO_TARGET_DIR` per lane. Armed (kache) and unarmed lanes NEVER
  share a target dir.
- Always pass `--est` so the queue tiers correctly.

### Gates and guards

- `KACHE_DISABLED=1` (the exact literal — even a disabled kache strips
  `-C incremental`; the byte-incumbent path is env-unset).
- `CARGO_INCREMENTAL=0` — a free ~3× CPU cut on gates, costs nothing
  (Bench 138's keeper half).
- `CARGO_BUILD_JOBS = cores ÷ 2` for guards; take a box slot; run `--locked`
  (or restore a rewritten `Cargo.lock` before reading the verdict).
- Use the parallel drivers where they exist — `guard_parallel.sh`
  (mmorpg-remake, sge, riir-* ports) and `test_gate_parallel.sh` (riir-train):
  lane trees with APFS-CoW warm-base clones, torn down at gate close.
- The @product@-land gate mirrors (plan 266, every game repo now) warm the same
  way: the engine CoW-clones the main clone's `target/` into the mirror's
  tree at gate time, and the D11 rerun CoW-clones each consumer's target
  before its `cargo check` — never hand-warm a mirror that the engine
  already warmed.

### bevy dev loops

- `pilot_dylib` (~−20% edit→binary) — DEV-ONLY, never in receipts, release
  lanes or guard postures (sge guard L9 asserts it; mmorpg-remake's `run_lane`
  carries the EXCLUDED row). sge: `just dev`. mmorpg-remake:
  `cargo run -p @product@-view --bin @product@-viewer --features run,pilot_dylib`
  (a direct binary launch needs `DYLD_FALLBACK_LIBRARY_PATH` — see that repo's
  AGENTS.md).

### Any plan, worktree or scratch build

- Isolate: `CARGO_TARGET_DIR=/tmp/<plan>` (or `/Volumes/SDXC1TB/tmp` under disk
  pressure); rm the dir when the plan closes (Cleanup-at-completion).
- Why it is correctness, not just speed (Bench 139 Part A): a SHARED target dir
  defeats even a git-worktree split — the gate read want-A-got-B false red, 4/4
  reproduced. The isolation law is load-bearing.
- **The isolation dir's PATH matters for worktrees** (sprint!470, 2026-12-14): a
  verify worktree placed IN `/tmp` resolves no sibling path-deps (`../riir-neuron-db`
  does not exist beside `/tmp`) — `cargo metadata --locked` fails with an artb-class
  manifest error that reads EXACTLY like a stale-lock rot. Two false-101 reads cost
  a re-diagnosis cycle before the beside-the-clones placement verified the landing
  green. A scratch WORKTREE sits beside the clones (`/Users/kat/git/.<name>-wt`);
  only pure TARGET dirs belong in /tmp. Same law as the bench cells' venue rule.

## Profile discipline (build-hygiene owns the gate; obey it here)

- dev line-tables-only + opt-3 deps; a shared opt-0 gate tree; dist fat-LTO
  strip. Never pin a new profile (the determinism law). Per-package
  `incremental = false` on the hottest-edited crates inside an incremental-on
  profile (build-hygiene §3, the makepad/relax in-source lesson).

## Measured negatives — do NOT retry without new evidence

- **sccache** — NO-GAIN on this fleet (Bench 138, m3): 0 cross-project hits,
  +14% cold populate tax; units key per-lockfile (features/cfg differ) and the
  fleet workspaces are bins + proc-macros + path deps = thin cacheable surface.
  Its `CARGO_INCREMENTAL=0` half is the keeper (above). The cache lever that
  won is kache.
- **huacnlee/cargo fork** — DECLINE (delegated verdict `4785a7a0`;
  `cargo-hc` uninstalled). The 0.14× second-worktree wall at bevy scale is
  real, but it ignores `CARGO_TARGET_DIR` and the shared-target hazard still
  reproduces under it (Bench 139 Part A F1). Worktree-per-lane rigs only, and
  that is riir-refine issue 211's owner call — not this skill's.
- **blaze** — FAIL (Bench 139): could not build either fleet workspace
  (build-script MIR gap; std-internal statics). Sealed as the SPEC for
  proposal 002's P3 fast lane, not as a tool.
- **Toolchain-replacing JIT runtimes** (makepad/relax family) — not-a-rung
  (build-hygiene): a faster "compiler" that isn't your compiler sits outside
  every pinned-toolchain gate.
- **kache on gates** — banned (`KACHE_DISABLED=1`).
- **flint** — WATCH, not adopted (row 2026-12-08, Ataraxy-Labs/flint @ `e68e3673`, v0.1.3 beta, nightly-pinned; re-check at consumption: (a) the M-milestone state — M4 hot-patching is the transformational row, (b) the debug-loop loss vs cargo+mold — 0.99 s vs 2.06 s at the row's pin, (c) the nightly pin + the native-static-lib/`--llvm` posture — they move weekly). The upside is real: content-addressed store + CoW + whole-build replay (second checkout of an already-built commit = 13.5 ms median on M4, vs our APFS-CoW warm-clone minutes), cold 2.1× / edit 8.6× on their bench box, and it independently re-built our `box_slot.py` as `scheduler.rs` machine-wide flock'd slots with upgrade leads worth borrowing even without adopting (fd-inherited slots so a killed wrapper cannot leak, top-down taking so a max build leaves low slots to eco, per-build sub-sets, dynamic jobserver lending) — plus power-mode budgets that mirror our bench_preflight discipline. The refusal battery, each with its record: the DEBUG edit loop LOSES to cargo+mold (0.99 s vs 2.06 s, their own row — our pilot_dylib loops stay incumbent); native static-lib linking WIP (uv aws-lc lesson — any fleet crate linking C statics goes `--llvm` or stays cargo); CFG/cfi/sanitizers NOT implemented (deploy posture needs `--llvm` or rustc); M0 soundness landed 2026-12-07 — the trust posture is THEIR differential gate, not ours yet. If ever evaluated: `flint --llvm` (store-only, 100% LLVM parity) is the safer surface, the backend opt-in; the cell is exclusive-box on amo/bmo at build-hygiene's pre-registered A/B bar vs the incumbent kache lane; demote-on-loss (the ungoat law). M4 (function-level hot-patching, 100–250 ms edit loops) is the mmorpg-remake dev-loop transformational item IF it lands — re-check then. Distill record: riir-refine Research 485 (the corpus took the CRC pass + the load-trust walk).

## Records

- riir-refine Benches 138, 139, 157; riir-refine issue 211.
- `build-hygiene` skill — the quarterly audit and the A/B bar; this skill
  never quotes a build-time number without its preflight.
- mmorpg-sprints proposal 002 — the planner that automates this book (`exec`
  block); plan 266 — the @product@-land engine whose lanes read this book until
  then.
