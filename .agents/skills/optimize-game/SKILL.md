---
name: optimize-game
description: Cross-repo perf harness for the game stack (mmorpg-render, mmorpg-remake, mmorpg-editor, riir-shader) — census draw calls, meshes, textures, shaders and budgets against the browser-game reference bar, bench every claim, file findings as mmorpg-sprints issues, and stack recurring classes back into this skill and riir-refine. Use when asked to optimize the game or render stack, when a draw-call or frame-rate question comes up in those repos, when the owner names optimize-game, or from the idle housekeeping lane (riir-refine queue item 17).
---

# optimize-game

Repository names in examples are contract keys. Resolve them with `scripts/repo_alias.py` in katgpt-rs before using paths. Read the local prefix from the workspace sprint board’s `scripts/workspace_aliases.txt`. Substitute it for `@product@` (uppercase for `@PRODUCT@`) in examples. Do not run an unresolved example.

The game-stack perf harness. One question per run — what drifted or is missing against the
browser-game reference bar — and it gets better every time it runs: findings stack into the
skill, recurring classes route to the rulewright.

## Scope

| repo | holds | census surface |
|---|---|---|
| `mmorpg-render` | the shared canvas (`@product@-scene` + `mmorpg-render`) | draw calls, materials, shaders, ambient budgets |
| `mmorpg-remake` | RUN viewer + wasm lane | frame cost, body LOD, bundle size, browser parity |
| `mmorpg-editor` | map canvas + press/pack | frame cost, KTX2 transcode, vessel size |
| `riir-shader` | gamefx WGSL (sibling checkout, outside the workspace) | frame-time sidecars, shader regressions |

## The reference bar

The owner's target profile (browser-class game, mobile-capable): few draw calls (giant merged
level mesh, instanced repeats, ONE shared shader for billboards), KTX2-compressed textures,
toon + hand-drawn ink outline, SMAA, cheap compute-based shadows, HDR sun/glows,
vertex-shader wind on clothes/leaves/ropes, small bundle, continuous benchmarking,
WebTransport position broadcast.

The recurring checks live below. Record each sweep in
`mmorpg-sprints/optimize-game/runlog.md` and update the adjacent `markers.json`.
The original census and adoption records are in `mmorpg-sprints/HISTORY.md`
under sprint!343 and sprint!344.

## Protocol — every run

1. **Marker diff.** Read `optimize-game/markers.json` (this repo, mmorpg-sprints). Per repo,
   `git log --oneline <last_check>..HEAD` — that diff is the rescan scope. No new commits
   still means: run the cheap censuses (content/vessel changes move frame cost without code
   commits).
2. **Census with instruments, never vibes.** Run what exists; every number names its
   instrument. Draw calls / pipeline switches — the shared canvas
   census (`@PRODUCT@_DRAW_CENSUS=1`, release features `run,draw_census`). Frame time / fps — @product@-view perf panel,
   `scripts/browser-smoke.mjs --fps`, `cargo refine --frame-time-report` (riir-shader
   `.frames.json` sidecars). Memory — body_pool RSS signal, vessel/bundle sizes from the
   press + build-wasm output.
3. **Bench law.** Latency/frame claims carry `scripts/bench_preflight.sh`'s PROVENANCE line
   (riir-reflex) + box state. Heavy or exclusive cells queue via
   `agent-mail rig run <rig> --exclusive --est ...` — NEVER benchmark a BUSY rig, GPU
   exclusivity first. `--release` only. Pre-register bars + falsifiers BEFORE the A/B;
   same-box back-to-back arms; a demoted loser keeps its record (the plan-348 shape).
4. **Findings land, not float.** Record dated evidence in the runlog.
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
- sprint!344 — completed adoption sweep. Use the runlog for later measurements.

## Checklist (grows — fold recurring checks here, one dated line each)

- [x] Draw-call census exists and ran this sweep (sprint!343) — instrument LANDED 2026-12-05 (mmorpg-render `492ac63`, `@PRODUCT@_DRAW_CENSUS` arms it); first RUN 2026-12-05 (343 report leg: z1 320–349 draws, transparent 291–318 items / 2 pipelines / ~600 instances). **343 CLOSED 2026-12-10** (merged-scenery bench NOT-ADOPTED — m3 ABBA `3662f88` bars lost; occlusion cell DEMOTED — bmo `01a25f7a`, falsifier fired, `.benchmarks/013_s343_occlusion_cell.md`). **Standing re-fire rule (folded 2026-12-13):** the draw census re-fires whenever the canvas cost surface moves (mmorpg-render canvas commits or vessel-content changes); first application 12-13 (cell `mmorpg-sprints/.plans/cell_s344_draw_census.sh`, bmo exclusive — draws z1+z80 vs the 12-05 bars, pre-registered +25% transparent delta = finding). Release posture needs `--features run,draw_census` (debug has the census ungated).
- [x] AA posture census — RUN 2026-12-07 (zed-92bc746d@m3, sprint!344): one grade seam (`@product@-view viewer::camera_grade`) — authored zone `None + Msaa::Off`, demo boots bevy defaults; every RUN camera + the popup overlay cameras take the grade; the canvas core pins `None + Off`; `bevy_anti_alias` (SMAA/TAA) used nowhere across the three repos; AO/DOF require `Msaa::Off`. Quality bar + cost cell remain the promotion precondition (rig lane).
- [x] Ink-outline cost cell — DONE: sprint!410's full ladder PASSED (G0 proposal AGREE, G1–G3 `asset_outline` family `51d7254`, bench + G4 gate `e0950d0`, G2 cost cell PASS bmo exclusive added 0.97% < 5% at 32 bodies `.benchmarks/009_i410_g2_ink_cost_cell.md`, G4 owner look AGREE `c85009dc`); consumer arming = mmorpg-sprints plan 390 slice 2 (separate lane); cutout-Mask lane gated as sprint!429. *(filed 2026-12-05 → closed 2026-12-13)*
- [x] HDR/tone-curve posture census — RUN 2026-12-07 (sprint!344): `Tonemapping::None` authored everywhere (canvas in-code rationale: sheets carry final colour); filmic only on demo boots; NO `Bloom` armed anywhere — only the `dof.before(bloom)` ordering seam exists. HDR-on-authoring stays a measured cell IF wanted (rig + owner look verdict).
- [x] Occlusion-culling posture cell — RUN + DEMOTED 2026-12-10 (sprint!343's close adjudication): bmo exclusive `01a25f7a`, G1 byte-identical PASS but frame B/A geomean orbit 1.042 / sweep 1.040, 6/6 pairs lose — the pre-registered falsifier fired (the census is blind to the GPU cull it cannot see); record `.benchmarks/013_s343_occlusion_cell.md`, re-open bars in sprint!343's git record. Standing negative until its re-open trigger. *(filed 2026-12-05 → closed 2026-12-13)*
- [x] Bundle-size budget row (browser lane) + zone-entry hitch census — budget bar PINNED 2026-12-07: **20 MB (gzip -9)** at `@product@_view_wasm_bg.wasm`, falsifier = any rebuild over the bar re-opens the strip lane. FIRED 12-12 (20.8 MB after quest_drive/grammaturgy + sprint!475 joined the wasm build) → **sprint!484** (T1 byte census: embedded data only ~12.7 MB of 86.7 MB — the real lever is feature-scoping `web`; arm 4 binaryen -Oz CLOSED NEGATIVE — raises the gzip wire). Zone-entry hitch census DONE 12-11 (sprint#377 instrument + bars pinned: z1 boot 1168.1 / steady 33.3 / crossing 26.8 / arrival 27.0 ms; enforcement `SWEEP_BARS=1` landed `35c3172b`; the ARRIVAL 250 ms finding routed → sprint!486). *(closed 2026-12-13)*
- [x] Grass stays instanced, never chunk-merged — sge plan 348 measured chunking NEGATIVE
  and reverted (`dd51ee36`/`53fd107e`). Standing negative; re-test only with per-instance
  GPU culling.
- [x] Meshlet stays refused — mmorpg-render research 001 / Issue 003 POC, every cell refuted.
  Standing negative.
- [x] Wire-bundle re-measure fires whenever mmorpg-remake's dep closure or run-set features move
  (folded 2026-12-12, amo — the class's second catch: 12-07 pin at 20.4 MB → 12-12 re-measure 20.8
  MB after quest_drive/grammaturgy + sprint!475 joined the wasm build; row 32's falsifier fired,
  sprint!484 filed). Cheap instrument: warm `./scripts/build-wasm.sh webgpu` + `gzip -9` on
  `@product@_view_wasm_bg.wasm`; compare decimal MB vs the pinned bar.

- [x] Browser parity (2026-12-14, sprint!344) — use a stationary manual zone-1
  press, separate temporary relay registries per pair and an explicit hero.
  Check both directions of peer drawing and compare shared authority ticks with
  `scripts/world_dump_parity.py`. A revive crossing can invalidate a later
  same-zone snapshot. Track fixture repairs in sprint!502.

## Engine-held verdict lane (the coldwave pattern, folded 2026-12-19)

When an agent (or a lane) PROPOSES a perf change rather than measuring one it already made,
the engine — not the agent — holds the verdict. Source: Coldwave-Engine/coldwave @
`3b7ef0aeff2dcfa2c81be47e9258709f6439642f` (v0.5.0, Coldwave License; distill verdict session
`0340ea0f-d064-4d7f-a3fe-cfb9c916e12e`). Its `optimize.try` lane: perf levers live as DATA
(`optimize.toml`), each lever declaring `picture: "same"` (bit-identical output required) or
`"trade"` (a declared quality trade — the lossy-surface declaration), and trying one returns a
typed verdict `accepted | trade | rejected` with why, computed BY THE ENGINE from (a) a replay
identity test — the change must play the same game, checksum-identical every step, screenshots
within bound — and (b) a paired interleaved A/B (AB BA rounds) on the SAME recorded steps,
median of per-step ratios, accepted only when both quartiles agree in direction.

Fleet shape when a similar lane is wanted: levers as committed data rows (name, what it lowers,
quality class), the engine's own replay/AB machinery as the judge, typed verdict + shots for any
declared trade, and the agent never grades its own attempt. The paired-AB halves are the
existing bench law above (step 3) pointed at a propose/try loop instead of a sweep.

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
