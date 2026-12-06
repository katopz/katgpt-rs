---
name: build-tricks
description: The fleet's standing build and test speed-trick book as apply-now arms — kache on job lanes, CARGO_INCREMENTAL=0 on gates, pilot_dylib dev loops, isolated CARGO_TARGET_DIR per plan or lane, APFS-CoW warm clones, box slots, profile discipline — each row carrying its record and its banned tiers. Use when running builds, tests or benches on any workspace repo, when wiring a job lane or gate env, when a loop feels slow, or before quoting build-time numbers. Sibling to build-hygiene (the hygiene and profile gate) — that one audits, this one applies. The apply-now half of seal-sprints proposal 002; the planner automates this book later.
---

# build-tricks — the fleet's apply-now build/test speed book

The trick book proposal 002 (seal-sprints) will automate, usable today by hand.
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
  (seal-remake, sge, riir-* ports) and `test_gate_parallel.sh` (riir-train):
  lane trees with APFS-CoW warm-base clones, torn down at gate close.
- The seal-land gate mirrors (plan 266, every seal repo now) warm the same
  way: the engine CoW-clones the main clone's `target/` into the mirror's
  tree at gate time, and the D11 rerun CoW-clones each consumer's target
  before its `cargo check` — never hand-warm a mirror that the engine
  already warmed.

### bevy dev loops

- `pilot_dylib` (~−20% edit→binary) — DEV-ONLY, never in receipts, release
  lanes or guard postures (sge guard L9 asserts it; seal-remake's `run_lane`
  carries the EXCLUDED row). sge: `just dev`. seal-remake:
  `cargo run -p seal-view --bin seal-viewer --features run,pilot_dylib`
  (a direct binary launch needs `DYLD_FALLBACK_LIBRARY_PATH` — see that repo's
  AGENTS.md).

### Any plan, worktree or scratch build

- Isolate: `CARGO_TARGET_DIR=/tmp/<plan>` (or `/Volumes/SDXC1TB/tmp` under disk
  pressure); rm the dir when the plan closes (Cleanup-at-completion).
- Why it is correctness, not just speed (Bench 139 Part A): a SHARED target dir
  defeats even a git-worktree split — the gate read want-A-got-B false red, 4/4
  reproduced. The isolation law is load-bearing.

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

## Records

- riir-refine Benches 138, 139, 157; riir-refine issue 211.
- `build-hygiene` skill — the quarterly audit and the A/B bar; this skill
  never quotes a build-time number without its preflight.
- seal-sprints proposal 002 — the planner that automates this book (`exec`
  block); plan 266 — the seal-land engine whose lanes read this book until
  then.
