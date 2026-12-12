---
name: optimize-game
description: Cross-repo perf harness for the game stack (seal-render, seal-remake, seal-game-editor, riir-shader) — census draw calls, meshes, textures, shaders and budgets against the browser-game reference bar, bench every claim, file findings as seal-sprints issues, and stack recurring classes back into this skill and riir-refine. Use when asked to optimize the game or render stack, when a draw-call or frame-rate question comes up in those repos, when the owner names optimize-game, or from the idle housekeeping lane (riir-refine queue item 17).
---

# optimize-game

The game-stack perf harness. One question per run — what drifted or is missing against the
browser-game reference bar — and it gets better every time it runs: findings stack into the
skill, recurring classes route to the rulewright.

## Scope

| repo | holds | census surface |
|---|---|---|
| `seal-render` | the shared canvas (`seal-scene` + `seal-render`) | draw calls, materials, shaders, ambient budgets |
| `seal-remake` | RUN viewer + wasm lane | frame cost, body LOD, bundle size, browser parity |
| `seal-game-editor` | map canvas + press/pack | frame cost, KTX2 transcode, vessel size |
| `riir-shader` | gamefx WGSL (sibling checkout, outside the workspace) | frame-time sidecars, shader regressions |

## The reference bar

The owner's target profile (browser-class game, mobile-capable): few draw calls (giant merged
level mesh, instanced repeats, ONE shared shader for billboards), KTX2-compressed textures,
toon + hand-drawn ink outline, SMAA, cheap compute-based shadows, HDR sun/glows,
vertex-shader wind on clothes/leaves/ropes, small bundle, continuous benchmarking,
WebTransport position broadcast.

**Status lives in `seal-sprints/.issues/344_*` (the per-repo checklist); the instrument lane
lives in `seal-sprints/.issues/343_*` (draw-call census + merged-scenery bench). The skill
holds the CHECKS, the issues hold the STATUS — never let them fork.**

## Protocol — every run

1. **Marker diff.** Read `optimize-game/markers.json` (this repo, seal-sprints). Per repo,
   `git log --oneline <last_check>..HEAD` — that diff is the rescan scope. No new commits
   still means: run the cheap censuses (content/vessel changes move frame cost without code
   commits).
2. **Census with instruments, never vibes.** Run what exists; every number names its
   instrument. Draw calls / pipeline switches — sprint!343's census lane (until it lands,
   the MISSING instrument is itself the finding). Frame time / fps — seal-view perf panel,
   `scripts/browser-smoke.mjs --fps`, `cargo refine --frame-time-report` (riir-shader
   `.frames.json` sidecars). Memory — body_pool RSS signal, vessel/bundle sizes from the
   press + build-wasm output.
3. **Bench law.** Latency/frame claims carry `scripts/bench_preflight.sh`'s PROVENANCE line
   (riir-reflex) + box state. Heavy or exclusive cells queue via
   `agent-mail rig run <rig> --exclusive --est ...` — NEVER benchmark a BUSY rig, GPU
   exclusivity first. `--release` only. Pre-register bars + falsifiers BEFORE the A/B;
   same-box back-to-back arms; a demoted loser keeps its record (the plan-348 shape).
4. **Findings land, not float.** Tick `- [x]` rows in sprint!344 with date + evidence ref.
   A concrete work item gets its own sprint issue — numbering law: read `.highwater`,
   bump it in the same commit, run `py ../katgpt-rs/scripts/dual_allocation_gate.py`.
5. **Markers + runlog.** Set each repo's marker to its HEAD; append one line to
   `optimize-game/runlog.md` (date, HEADs, findings, classes seen). `markers.json` is
   one shared file every lane writes — commit it through fetch → rebase → re-apply the
   marker update, NEVER a stash (verdict round 1 caution: two idle rigs writing it blind
   would conflict).

## Self-evolution — the skill stacks

A finding CLASS that recurs (≥2 runs or ≥2 repos AND mechanically detectable) gets two
destinations:

1. **Fold a check into this file** — one dated line under Checklist below. The harness
   grows by its own catches.
2. **Route to riir-refine** — bounded detector/fix classes go to riir-refine
   `.distill/001_mining_queue_snapshot.md` §Post-mining intake (rust classes → rust_perf,
   WGSL classes → shader_perf; the rulewright owns the corpus). This skill files
   candidates; it never implements corpus rules.

One-off judgements stay issue-local — a singleton in the checklist is rot. A check that
keeps firing clean for 4+ runs gets marked `[x] census-stable <date>` and demoted to the
cheap pass.

## Family map — this skill routes, never re-implements

- `optimize-rust` — micro Rust hot paths (loops, allocs, layout, SIMD). Frame-level
  game census stays here.
- `build-hygiene` / `build-tricks` — compile time, binary size, dev-loop speed, build
  caches. Not frame cost.
- `calibration-gate` — any threshold/dial this harness wants to move goes through its
  evidence loop.
- `perf-rematch` — the LLM serving league. Unrelated to game frames.
- `budget_gate.sh` (riir-game-sdk) — wall-clock budget bars. `cargo refine
  --frame-time-report` — shader sidecars. `kernel_opt` + `shader_perf` (riir-refine
  domains) — WGSL/GPU rule corpora.
- sprint!343 — the draw-call census + batching bench (this skill's heaviest instrument).
- sprint!344 — the per-repo adoption checklist (this skill's status surface).

## Checklist (grows — fold recurring checks here, one dated line each)

- [ ] Draw-call census exists and ran this sweep (sprint!343) — *instrument LANDED 2026-12-05 (seal-render `492ac63`, `SEAL_DRAW_CENSUS` arms it); the first census RUN rides the sprint!343 report leg*
- [x] AA posture census — RUN 2026-12-07 (zed-92bc746d@m3, sprint!344): one grade seam (`seal-view viewer::camera_grade`) — authored zone `None + Msaa::Off`, demo boots bevy defaults; every RUN camera + the popup overlay cameras take the grade; the canvas core pins `None + Off`; `bevy_anti_alias` (SMAA/TAA) used nowhere across the three repos; AO/DOF require `Msaa::Off`. Quality bar + cost cell remain the promotion precondition (rig lane).
- [ ] Ink-outline cost cell — selection outline exists (`OUTLINE_WGSL`); asset-wide ink
  outline does not; the UTS2 toon's outline is not drawn today — *filed 2026-12-05*
- [x] HDR/tone-curve posture census — RUN 2026-12-07 (sprint!344): `Tonemapping::None` authored everywhere (canvas in-code rationale: sheets carry final colour); filmic only on demo boots; NO `Bloom` armed anywhere — only the `dof.before(bloom)` ordering seam exists. HDR-on-authoring stays a measured cell IF wanted (rig + owner look verdict).
- [ ] Occlusion-culling posture cell — zero occlusion culling today (research 001);
  bevy 0.19 `OcclusionCulling` needs DepthPrepass (the canvas gives one when shadows>0) — *filed 2026-12-05*
- [ ] Bundle-size budget row (browser lane) + zone-entry hitch census — bundle MEASURED 2026-12-07
  (sprint!344): 85.5 MB raw / **20.4 MB gzip -9** (sprint!303 strip already applied) — AT the
  reference's <20 MB class, just over; budget-bar pin + hitch instrument still owed
- [x] Grass stays instanced, never chunk-merged — sge plan 348 measured chunking NEGATIVE
  and reverted (`dd51ee36`/`53fd107e`). Standing negative; re-test only with per-instance
  GPU culling.
- [x] Meshlet stays refused — seal-render research 001 / Issue 003 POC, every cell refuted.
  Standing negative.
- [x] Wire-bundle re-measure fires whenever seal-remake's dep closure or run-set features move
  (folded 2026-12-12, amo — the class's second catch: 12-07 pin at 20.4 MB → 12-12 re-measure 20.8
  MB after quest_drive/grammaturgy + sprint!475 joined the wasm build; row 32's falsifier fired,
  sprint!484 filed). Cheap instrument: warm `./scripts/build-wasm.sh webgpu` + `gzip -9` on
  `seal_view_wasm_bg.wasm`; compare decimal MB vs the pinned bar.

## Termination

Same loop law as optimize-rust — end every turn with exactly one of:

- `Continue optimizing remaining files.` — you ran instruments and landed findings/markers this turn
- `No optimizations this pass.` — markers clean and nothing moved

## Rules

- Sigmoid, never softmax. Numbers without box state are not measurements.
- Code fixes in game repos go through their own git-workflow (ticket branch, merge gate) —
  this harness files issues and runs instruments; it edits game code only as a measured
  perf ticket.
- Standing negatives above stay refused until their own re-open trigger fires — do not
  re-litigate them per sweep.
