---
name: doc-sync
description: Synchronize each repo's `.docs/` and `README.md` with recently succeeded plans/issues/benchmarks by diffing git history against the last documented entry. Use after landing a GOAT-passing plan, closing a batch of issues, or quarterly as a doc-hygiene gate. Covers every workspace repo and knows each repo's doc layout + where to record what, including each repo's root BOUNDARY.md contract (drift rows vs issue state).
---

# doc-sync — Keep `.docs/` + `README.md` in sync with landed work

Repository names in examples are contract keys. Resolve them with `scripts/repo_alias.py` in katgpt-rs before using paths. Read the local prefix from the workspace sprint board’s `scripts/workspace_aliases.txt`. Substitute it for `@product@` (uppercase for `@PRODUCT@`) in examples. Do not run an unresolved example.

This skill brings a repo's documentation up to date with the work that has
**landed in git but not yet been written up**. It is the doc equivalent of a
`cargo doc` rebuild: the code shipped, now make the narrative match.

**Sibling, not a lane:** the game repository comment gate is `doc-sync-sge` in the editor checkout
(mmorpg-editor — renamed from the formerly-colliding `doc-sync` name 2026-12-16; the
content is golfktp's, unchanged). Same three-kinds law — `sge`'s merge gate dispatches it
before the reviewers on every game branch. This file carries NO comment-gate procedure;
keep it that way (the 2026-12-16 round-trip measured the duplication appetite).

## When to use

- After a plan closes with a GOAT/gain verdict (promote, keep-opt-in, or honest fail).
- After a batch of issues resolves (especially negative-result issues that move a
  primitive's status line).
- After a feature is promoted to default-on OR demoted to opt-in.
- **After a gated cell lands (bench ALL PASS) on an opt-in primitive with no book record yet** — even when its carrier issue stays OPEN or its consumer wiring is in flight: the candidate doc records the LANDED half (gates, numbers, laws) and carries the open half as its ⏳ status, never silently. This is the `04_supergoat_candidates` class. Measured miss that named it: riir-ai Issue 1330's `vibe_fallback` tier — Bench 1318 gates ALL PASS 2026-12-15, no book row until an author-side write 2026-12-16 (`riir-ai 60daf5651`), because no plan had closed and no promotion had happened so every standing trigger skipped it.
- Quarterly as a doc-hygiene gate.
- **Any numbered-file work session (issue 1205 fix path 3):** run that repo's numbering gate before leaving — `py ../katgpt-rs/scripts/numbering_gate.py <repo>` (exit 1 = an un-bumped `.highwater`, a collision, or a stale/malformed allocator; fix in the same commit). riir-ai's guard layer 1.39 carries the same check every guard run; this bullet is the standing lane for repos without that layer.
- **NOT** for speculative work — only landed, committed work counts.

## `BOUNDARY.md` — the 4th doc surface (added 2026-08-21)

Every repo ships a root `BOUNDARY.md`: Owns / Does not own / May depend on
(crate-granular allowlist) / Inherited (links) / **Drift ledger**. It is a
doc-sync surface because its drift ledger is a *claim about issue state*, and
claims rot:

- **Row ⟺ open issue.** A `fixable` / `owner-call` row REQUIRES an existing
  issue file; a `by-design` row cites a decision record instead. When an issue
  closes, its row must be removed **in the same commit** — the noise-reduction
  rule extended to BOUNDARY.md. A row whose issue is gone is the boundary
  equivalent of a stale README claim.
- **Flag row-without-issue** and **issue-without-row** (a boundary issue that
  landed with no ledger row is invisible to the guard).
- **Don't hand-verify the dep tables** — run
  `riir-ai/scripts/ci_boundary_contract.sh`. It fails on an undeclared
  cross-repo dep, a stale allowlist row, an unparseable ledger, and on the 4
  split-prep invariants. `--list-deps` prints the measured graph.
- **Numbers in a contract are measurements**, so they carry a date. If a row
  cites "N symbols" or "N packages", re-measure before trusting it in a new
  decision (`riir-ai/BOUNDARY.md` D2/D3 are the pattern).
- The contract is per-repo; cross-repo rules live in ONE canonical home
  (chain admission → `riir-chain`, dep matrix + split-prep → `riir-ai`) and
  every other repo LINKS. Never copy a cross-repo rule into a second file —
  that is the duplication doc-sync exists to catch.

## The workspace repos and their doc shapes (**derived, never counted** — de-counted 2026-09-04)

Hand-typed counts went wrong twice within days and missing rows were skipped silently — **never
re-type the count or trust the census below as current**: it is a dated snapshot (provenance notes
and shape narratives live in this file's git history — `git log -p -- <this file>`); derive the
membership:

```bash
cd /Users/katopz/git && for d in */; do
  [ -f "$d/BOUNDARY.md" ] && [ -d "$d/.git" ] && echo "${d%/}"
done
```

Canonical count + product-vs-workspace split: `katgpt-rs/AGENTS.md` §"Repo count". Shape classes:
numbered folders (count) · flat numbered FILES · NAMED subfolders · no `.docs/` (AGENTS-centric) ·
empty/README-only `.docs/`. "same" = the four `.highwater` files; worktrees (`.git` FILE) never
enter the census; a repo absent from the running box is UNVERIFIABLE, not corrected.

| Repo | `.docs/` shape | README | Highwater | Branch |
|---|---|---|---|---|
| `katgpt-rs` | 10 numbered folders (01_orientation…10_audits), unnumbered files inside — the public book | large showcase + feature tables | same | develop |
| `riir-ai` | 13 numbered folders (01…12_quest_style + 13_web_family; 02_inference renumbered 12_inference, then ebf30247a renamed 12_inference→12_quest_style 09-26 and dc9540e7f added 13_web_family 10-03 — the 11-19 census check caught both shape changes; this row is their contract backstop) — the private book | large showcase + crate table | same | develop |
| `riir-chain` | 7 numbered folders (01…07_formal_verification; canonical chain self-description — riir-ai's `.docs/07_neuro_symbolic_chain/` is the fusion view, links here; 2 members: lib + chaind) | build + flags + wallet/RPC trust + merkle lesson | same | develop |
| `riir-neuron-db` | 11 numbered folders (01…11_cli) | feature gates + FV summary + license | same | develop |
| `riir-train` | 6 numbered folders (01…06_cross_cutting) | minimal: role + sibling layout | same | develop (default; `main` frozen) |
| `riir-game-sdk` | 10 numbered folders (01…10_multiplayer_topology) | boundary + leaf constraint + spatial canonical + phases + feature gates | same | develop |
| `riir-mmorpg-examples` | no `.docs/` — AGENTS.md-centric (+ README + .plans/.issues/.benchmarks) | yes | same | develop |
| `riir-refine` | 12 numbered folders (01…11_domains + 12_ane) | status + quick start + usage + feature gates | same | develop |
| `riir-unity` | RETIRED 2026-09-04 → `git/obsolete/`; lineage only | yes | same | develop |
| `riir-viewbridge` | 1 numbered folder (01_orientation) + AGENTS.md-centric remainder | yes | same | develop |
| `mmorpg-remake` | 1 numbered folder (01_orientation) | yes | same | develop |
| `riir-dapps` | 1 numbered folder (`.docs/11_kat_service/` — numbered to MIRROR the kat-service group, not a tenth sibling) + AGENTS.md remainder | yes | same | develop |
| `riir-dao` | flat numbered FILES (001_kat_account_key_authority_census) + AGENTS.md remainder | yes | same | develop |
| `riir-armageddon` | RETIRED 2026-09-02 → `git/obsolete/`; lineage only | yes | same | main (check before branching) |
| `riir-auth` | `.docs/` holds only `.highwater` — AGENTS.md-centric | yes | same | develop |
| `riir-burner` | RETIRED 2026-09-04 → `git/obsolete/`; lineage only | yes | same | develop |
| `riir-deployer` | 2 numbered folders (01_orientation, 02_runbooks) + `.docs/README.md` index | yes | same | develop |
| `katgpt-web` | no `.docs/` — AGENTS.md-centric | yes | none | main (trunk) |
| `mmorpg-editor` | NAMED `.docs/` subfolders (new-game-schema/, registry/) + ARCHITECTURE.md (internal layering) + DESIGN.md; BOUNDARY.md covers only the outer edge | yes | same | develop |
| `riir-esp32` | no `.docs/` — AGENTS.md/BOUNDARY.md-centric | yes | `.issues` 110, `.proposals` 006 | develop |
| `riir-kat` | no `.docs/`, no README — AGENTS.md/BOUNDARY.md/HISTORY.md-centric | none | same | develop |
| `riir-shader` | 4 numbered folders (01_orientation…04_size_budget) | yes | same | develop |
| `mmorpg-remaster` | flat numbered FILES (00_principal…10_quest_system) — RETIRED 2026-11-12 → `git/obsolete/`; READ-ONLY lineage | yes | same | develop |
| `mmorpg-remake` | 6 numbered folders (01…06_tooling) + top-level `.docs/README.md` | yes | same | develop |
| `riir-reflex` | 5 numbered folders (01…05_resources) + top README | yes | same | develop |
| `riir-reflexer` | 6 numbered folders (01…06_resources) | yes | same | develop |
| `riir-instinct` | 3 numbered folders (01_serving, 03_decision_flow, 05_resources — the number gaps are the seed's own) | yes | same | develop |
| `riir-rethink` | numbered folders with gaps (03/05/06/07/08/09_human_scale_ai — the seed's own; + `10_bytepatch/` added 12-12 by the bytepatch lane) | yes | same | develop |
| `riir-refab` | 1 numbered folder (001_orientation) + README | yes | same | develop |
| `riir-infer` | flat numbered FILES (001…004) + README | yes | same | develop |
| `mmorpg-editor` | 4 numbered folders (01_assets…04_signoffs) + top README | yes | same | develop (tickets per the git-workflow skill) |
| `@product@-online-remaster` | flat numbered FILES — DEPRECATED 2026-09-16: migration source only, read-only upstream | yes | same | develop |
| `@product@m-toolkit` | `.docs/` EMPTY (the riir-auth class) | yes | same | develop |
| `mirror-twin-lint` | 4 numbered folders (the mmorpg-editor shape) | yes | same | develop |
| `jup-tool` | no `.docs/` — RETIRED 2026-11-02 → `git/obsolete/` | yes | same | develop |
| `reflex-site` | no `.docs/` | yes | same | develop |
| `riir-llm` | no `.docs/` | yes | same | develop |
| `mmorpg-std` | flat numbered FILES (001_capped_supply_vocabulary) | yes | same | develop |
| `mmorpg-render` | no `.docs/` | yes | same | develop |
| `riir-ledger` | `.docs/` holds only `README.md` (no numbered files yet) | yes | same | develop |
| `zed` | flat numbered FILES (001–018, 033–043 — the vendored-editor lane records; number gaps are its own) | yes | same | develop |
| `riir-grams` | no `.docs/` — AGENTS.md/BOUNDARY.md-centric | yes | same | develop |
| `mmorpg-sprints` | no `.docs/` — TASKS/DONE/HISTORY tracker, AGENTS.md-centric | yes | same | develop |
| `riir-react` | flat numbered FILES (none yet; proposal/plan/bench numbered dirs) | yes | same | develop |
| `riir-reframe` | flat numbered FILES (001_how_it_works_flow + its SVG figures) | yes | same | develop |
| `engramer-rs` | flat numbered FILES (001_runtime) | yes | .issues/.docs/.plans (no .benchmarks highwater) | main |
| `riir-infer-watch` | no `.docs/` — plans, research and benchmarks | yes | .plans/.research/.benchmarks | develop (origin HEAD is main, initial commit only as of 2026-12-20) |
| `riir-retro` | flat numbered FILES (001…007) | yes | same | develop (private — PROVENANCE.md gate) |
| `riir-builder` | no `.docs/`, no numbered dirs | yes | none | develop |
| `riir-repack` | no `.docs/` | yes | `.issues` only | develop |
| `riir-music` | flat numbered FILES (001…004) | yes | same | develop (origin HEAD is main) |
| `riir-sec` | no `.docs/` — AGENTS.md/BOUNDARY.md-centric (private; neutral wording only in public files) | yes | .issues/.plans/.proposals | develop (origin HEAD is main) |
| `mmorpg-tactics` | flat numbered FILES (001…005) | yes | same | develop |

## The sync workflow (per repo)

### Step 0 — Enumerate the code surface (owner mandate, 2026-10-24 — do this FIRST, every run)

Baseline-diffing (Step 1) covers TEXT, never SURFACE: a book that never grew passes every
baseline range green while the code underneath tripled. mmorpg-remake held a 2-doc book over an
8-crate / ~550-file workspace for weeks — every run green, nothing doc-shaped ever committed.
Before diffing anything:

1. **Derive the surface** — workspace `members` + `[[bin]]` rows from the root manifests, and
   the crate file counts (`find crates/*/src -name '*.rs' | wc -l`). Never trust a count typed
   in any doc (including this one).
2. **Ask what no doc row covers.** A crate/bin with zero book coverage is a GAP even when every
   existing doc is accurate — the book UNDER the code is the same rot as a stale claim, just quieter.
3. **Fill gaps from code facts**: workspace members → a crates map (role from each crate's own
   lib doc); a big uncovered crate → its own numbered folder (family format: bare slugs, a README
   index per folder, a top-level `.docs/README.md` entry point). Structural maps only — module
   roles from `//!` headers, features from Cargo.toml, bins from `[[bin]]` + bin headers. Anything
   not derivable this session is "—" or deleted, never guessed. NEVER restate the repo's
   AGENTS.md lane prose — that duplication is the drift this skill exists to catch; link it.
4. **Then run the Shape-change contract below** if the fill added top-level folders — the census
   row update is part of the fill, not an afterthought.

### Step 1 — Find the last documented commit

```sh
git --no-pager log --oneline <branch> -- ".docs/**" "README.md" | head -20
```

The most recent `docs:` commit is your baseline. Everything after it is **undocumented work**.

### Step 2 — List landed-but-undocumented work

```sh
git --no-pager log --oneline <baseline>..<branch>
```

Filter for:
- `feat:` / `fix:` commits that close a plan or issue (grep the message for `Plan NNN` / `Issue NNN`).
- `docs:` commits that close research notes or benchmarks (these may already be half-documented).
- Promotions / demotions (search for `promote`, `demote`, `default-on`, `opt-in`).

Cross-reference against the repo's `.plans/`, `.issues/`, `.benchmarks/`,
`.research/` folders — read the highwater files to know the current max number.

### Step 3 — Classify each landed item

For each undocumented plan/issue, classify it:

| Verdict | What to write |
|---|---|
| **GOAT PASS + promoted to default-on** | Add to the default-features list in README. Add/update the feature table row in `.docs/01_orientation/overview.md` (or equivalent). Mark the plan's TL;DR with the promotion date. |
| **GOAT PASS + stays opt-in** | Add to the opt-in features table in README. Update the `.docs/` feature catalog. Honest about why it stays opt-in (heavy, fusion-pending, diagnostic-only). |
| **GOAT FAIL / negative result** | Add to the negative-results section (`09_feature_catalog/negative_results.md` for katgpt-rs, equivalent elsewhere). Mark the plan with the failure mode. **Keep the entry** — negative results are load-bearing. |
| **Issue closed (investigation)** | If it changes a primitive's status (e.g. "map-fidelity hypothesis exhausted"), update that primitive's README/docs entry. If it's pure investigation with no status change, it may not need a doc writeup — judge case by case. |
| **Research note (PASS/Gain/GOAT)** | If it led to a plan, the plan entry is the writeup. If it's a standalone PASS verdict with no plan (e.g. "already shipped"), add a one-liner to the relevant `.docs/` group README. |

### Step 4 — Write the updates

Apply the repo-specific rules:

#### katgpt-rs (the public engine)
- **README.md**: feature showcase entries (one `###` section per primitive with a GOAT gate table), the opt-in features table, the default-features list, the Documentation Index.
- **`.docs/01_orientation/overview.md`**: the full feature-flag table (one row per flag).
- **`.docs/09_feature_catalog/`**: opt-in features + negative results.
- **`.docs/<group>/README.md`**: the group's fusion map + file list.
- Numbering: never reuse a plan/issue/benchmark/research number. Read the `.highwater` file, use `value + 1`, write it back.

#### riir-ai (the private runtime)
- **README.md**: crate table + feature showcase.
- **`.docs/`**: 13 numbered folders — drop new docs in the right group, add one line to the group README (`12_quest_style/` holds the Quest Style Bridge; `13_web_family/` the riir.ai family records).
- **`.docs/04_supergoat_candidates/`**: a landed gated cell on an opt-in primitive with no book row = a CANDIDATE doc (bare slug, status blockquote at top) + TWO index rows in that folder's README (the fusion map table AND the doc index — one line each). Mermaid code blocks are the book's diagram convention (`01_orientation/architecture.md` the reference). Posture honestly: cell-gated-but-unpromoted stays ⏳; the folder's charter is bets, not moats — do not write it as a pillar.
- Cross-repo: if a katgpt-rs primitive was consumed, note the fusion in the riir-ai doc AND the katgpt-rs doc (bidirectional cross-refs).

#### riir-chain (7-folder `.docs/` book, reindexed 2026-08-08)
- **README.md**: build surface, feature flags, consumers, drift notes.
- **`.docs/`**: 7 numbered folders mirroring the `riir-ai/.docs/` format — `01_orientation` (what it is + feature surface + module map + how the ledger works), `02_consensus`, `03_economics`, `04_daemon` (incl. the operator runbook), `05_wallet` (trust boundaries, SIWR, node certificates), `06_operations` (rolling upgrade across protocol versions, e2e coverage, failure scenarios), `07_formal_verification` (pointer — the invariant table stays in `AGENTS.md`). Drop new docs in the right group folder and add one line to that folder's `README.md` index table. The top-level `.docs/README.md` is the entry point.
- **Division of labour with riir-ai (set 2026-08-08):** riir-chain holds the canonical chain docs; `riir-ai/.docs/07_neuro_symbolic_chain/` is a **fusion map + feature highlights** that links here and keeps only what is riir-ai's own (the Egg/Shell raw-vs-latent boundary, latent precision realms, game-layer sync strategy, CF Workers edge topology). Do not re-centralize chain internals in riir-ai — that duplication is what drifted before. Cross-link bidirectionally.
- **Module map discipline:** `01_orientation/overview.md` claims to list every `src/` and `crates/riir-chaind/src/` subtree. If a plan adds a module, add the row — a map that silently omits modules reads as "these do not exist".
- **AGENTS.md**: the FV (Lean 4) invariant table lives here (mirrored in `.proofs/README.md`), NOT in `.docs/`. Plan 016 spec self-tests live next to each spec module under `.proofs/RiirChainProof/`.

#### riir-neuron-db (11-folder `.docs/` book; 10th added 2026-07-30, 11th `11_cli/` added 2026-09-09)
- **README.md**: build surface — feature gates (default-on / transitive / opt-in / per-feature prose sections for promoted primitives) + Formal Verification summary + License. Prose sections are reserved for promoted default-on features; opt-in features get table rows only.
- **`.docs/`**: 11 numbered folders mirroring the `riir-ai/.docs/` format. Drop new docs in the right group folder (by capability: shard substrate / freeze-thaw / consolidation / vessel / specialized / zone / examples / FV / **local-kv Warm tier** / **CLI**), add one line to that folder's `README.md` index table. The top-level `.docs/README.md` is the entry point. The `05_secure_vessel/vessel_primitive.md` doc is the restored home of the old `15_vessel.md` (corrected: riir-neuron-db is "this crate", NOT katgpt-rs per Plan 006). The `10_local_kv/` folder covers the `LocalKvStore` + `CommitLevel`/`CommitBatch` + WAL compaction + BM25 (the Warm tier substrate backing per-player state recovery in riir-mmorpg-examples Plan 013, added Issue 043). The `11_cli/` folder covers the `ndb` binary (Plan 327: Warm-tier CRUD, identity login via riir-auth `account_key`, multi-node WAL-mirror sync).
- **AGENTS.md**: the FV (Lean 4) invariant table lives here (mirrored in `.proofs/README.md`), NOT in `.docs/`. The `.docs/09_formal_verification/` folder is the narrative overview; `AGENTS.md` is the authoritative invariant table.
- Cross-repo: if a primitive was consumed by `riir-ai` or `riir-chain`, the fusion is documented bidirectionally.

#### riir-train (6-folder `.docs/` book, reindexed 2026-07-15)
- 6 numbered folders (`01_orientation/` … `06_cross_cutting/`), unnumbered `.md` files inside — mirrors the `riir-ai/.docs/` format.
- Training-method research vault: adapter training, distillation/RL, data filtering, cross-cutting audits.
- `README.md` is minimal — role + sibling layout.
- Branch: `develop` (flipped from `main` 2026-09-04, `main` frozen — the census table's row wins over this section's older text).

#### riir-game-sdk (10-folder `.docs/` book; 10th added for multiplayer topology)
- **README.md**: build surface — boundary rule, leaf constraint, spatial canonical, feature gates, Phase 2/3 status table.
- **`.docs/`**: 10 numbered folders mirroring the `riir-ai/.docs/` / `riir-neuron-db/.docs/` format. Drop new docs in the right group folder (by capability: spatial-entity / tick-world / rules-ai / game-builder / zone-living-world / gm-dashboard / examples / lessons / **multiplayer-topology**), add one line to that folder's `README.md` index table. The top-level `.docs/README.md` is the entry point. The `10_multiplayer_topology/` folder covers the two-binary authority/player production model + avatar/game sync facade (the consumer pattern for the documented C1/C2/C4 chain topologies).
- **AGENTS.md**: authoritative repo-local context (phase status, boundary rule rationale, leaf-constraint argument, the canonical-failure lessons). The `09_lessons/` folder is the narrative mirror of those lessons.
- `examples/`: showcase examples are part of the doc surface (Issue 517 rule) AND documented in `.docs/08_examples/`.
- **Leaf constraint reminder**: this crate has zero sibling path deps. Docs that reference sibling repos use relative links only — never imply a code dependency.

#### riir-mmorpg-examples (no `.docs/` folder — AGENTS.md-centric)
- POC consumer of `riir-game-sdk` (orchard multiplayer: 1000-NPC swarm + cross-target Bevy binary).
- **No `.docs/` folder** — documentation lives in:
  - `AGENTS.md` — the authoritative narrative (role, topology, plans/issues/benchmarks index, canonical-failure lessons, honest POC-grade caveats).
  - `README.md` — build surface (status, build commands, env vars, Plan/Issue index).
  - `.plans/` / `.issues/` / `.benchmarks/` — individual plan/issue/benchmark files.
- The `AGENTS.md` is large (~1000+ lines) and IS the doc surface — `doc-sync` for this repo means keeping `AGENTS.md` sections current with landed plans.

#### riir-refine (12-folder `.docs/` book)
- **`.docs/`**: 12 numbered folders mirroring the `riir-ai/.docs/` format — corpus / drafter / pruner / verify / ruliology / examples / benchmarks / lessons / self-evolve / domains / **ANE substrate knowledge** (`12_ane/`, riir-ai Issue 726 T0 distillation). Drop new docs in the right group folder, add one line to that folder's `README.md` index table.
- **`AGENTS.md`**: the batch-mining progress notes + sweep records live here (the cross-repo clippy-fix record home). A landed fix slice in a sibling repo (katgpt-rs, riir-train, riir-ai) gets its progress note in the SAME commit as the fix — a later `doc-sync` run defers to the fixing session (never write progress notes for someone else's in-flight sweep).
- **README.md**: Status + Quick Start + Usage + feature gates.

#### riir-unity — RETIRED 2026-09-04 (`git/obsolete/`), lineage only
- **`AGENTS.md`**: domain boundary (no Rust crates here; UPM package is build output; no engine substrate in C#) + the Unity MCP rules + the issue log. Doc-sync = issue-log sections for resolved issues + module-map freshness (the `Packages/com.riir.viewbridge/` population + scene wiring notes).
- The Rust side of any feature lives in `riir-viewbridge` — cross-repo arcs (e.g. Issue 004) document on BOTH sides at arc close.

#### riir-viewbridge (`.docs/01_orientation/` + an AGENTS.md-centric remainder)
- **`AGENTS.md`**: workspace layout (core/derive/abi/xtask) + boundary rules (latent/raw wall, generated-bindings rule, catch_unwind) + the issue log.
- **`.benchmarks/`**: GOAT records (e.g. Bench 002 node GOAT). Doc-sync = issue-log resolution entries + benchmark cross-refs.

#### Every repo not subsectioned above (riir-dapps, riir-dao, riir-auth, riir-deployer, riir-esp32, riir-kat, katgpt-web, mmorpg-remake, mmorpg-editor)
- Follow the census-table row — these are AGENTS.md/BOUNDARY.md-centric: doc-sync = AGENTS.md/BOUNDARY.md status sections + numbering highwater + README freshness (riir-kat has no README; its AGENTS.md is the surface). The repo's own AGENTS.md supersedes this skill. The no-docs rows added 2026-10-24 (jup-tool, reflex-site, riir-llm, mmorpg-std, mmorpg-render) and the empty-book `@product@m-toolkit` ride the same treatment.
- `katgpt-web` checkout may sit on a feature branch (see census row) — sync the branch you find, and say which one in the run log.

### Step 5 — Verify

- **No broken links**: every `[...](.plans/NNN_*.md)` must point to a file that exists.
- **No stale numbers**: if a README entry says "ratio 0.01" but the benchmark says "0.27", the README is wrong — update it.
- **Numbering discipline**: `.highwater` files must be bumped when new plans/issues land.
- **Honesty**: a GOAT FAIL stays a GOAT FAIL in the docs. A "stays opt-in" primitive is documented as opt-in with the reason. Never upgrade a verdict in the docs without the benchmark to back it.

### Step 5.5 — Semantic drift lane (OPTIONAL stage — T4, Issue 977 / EGM `egm-drift-report`)

For each doc the quarter's sync actually touched (not the whole book — the touch set bounds the cost): verify the doc's **named symbols and checkable claims** against the CURRENT code state — does `fn name` still exist at the cited path, does the named feature still carry the cited default, does the named struct still own the cited field? Report ONLY differences (a clean sweep prints "No drift detected", never a per-doc recital). `feature-gate-audit` keeps ownership of the feature-gate CLAIM subset — this lane covers the general case: any named symbol/claim in a touched doc that the code no longer agrees with.

- The lane REPORTS, never auto-edits: a drift finding lands as a listed difference for the sync step (Step 4) to resolve, because the fix direction is a judgment (update the doc vs the code drifted).
- **Proof fixture (the zero-finding trap):** a deliberately drifted doc pair seeds the lane — a doc claiming a `fn drift_probe_fixture` at a path where it does not exist MUST be flagged; a run that reports nothing on the fixture fails the lane, never reads as clean docs (fixture seeded 2026-11-04, Issue 977; recovery via `git log -S drift_probe_fixture -- <this file>`).

### Step 6 — Commit (ONLY through the gate — never bare `git add` + `git commit`)

Per the global `AGENTS.md` rule: **always commit at task completion**. Use `docs:`
prefix. Stay on the repo's working branch (per the census table — `develop` for most; `main`
for katgpt-web; riir-train flipped to `develop` 2026-09-04). Do not push.

**Commit through `tools/sync_commit.sh`** — the mechanical form of the
staged-index standing lesson below (the #42 incident swept a stale sibling
index through a bare `git add` + `git commit`; prose did not stop it, this
does). The gate refuses a non-empty index up front (stale sibling state —
adjudicate it first, never auto-clear), stages only the named paths, refuses
anything staged beyond them, and commits via the partial form
(`git commit -- <paths>` — a temporary index from HEAD + the named paths), so
content staged concurrently never enters the commit and the real index is
never disturbed:

```sh
sh <workspace>/katgpt-rs/.agents/skills/doc-sync/tools/sync_commit.sh <repo> \
  "docs: sync .docs + README with recent plans (NNN, NNN, NNN)" \
  .docs README.md
```

Name exactly the paths THIS run edited — the file when the edit is one file,
the smallest containing dir otherwise; never a directory you did not touch.
`.plans/ .issues/ .benchmarks/ .research/` join the list only when the run
actually wrote there.

## Cross-repo coordination

The 5-repo (now 10-repo) family shares numbering namespaces for
plans/issues/benchmarks/research **within each repo** but NOT across repos.
When a katgpt-rs primitive is consumed by riir-ai, the fusion is documented
**bidirectionally**: the katgpt-rs doc notes "consumed by riir-ai/NNN", and the
riir-ai doc notes "consumes katgpt-rs/NNN".

Formal verification (Lean 4) has its own cross-repo pattern (Research 351):
each repo's `.proofs/` instance is self-documenting via its invariant table in
`AGENTS.md`. The `doc-sync` skill does NOT cross-port Lean files between repos
(coordinator rule C4: private proofs stay private).

## Shape-change contract (when `.docs/` grows a new top-level `NNN_*` folder)

**This is the root-cause guard for skill drift.** The recurring failure mode: a
plan adds a top-level `.docs/NNN_*/` folder to a repo, lands the commit, and
nobody updates this skill file — so the next `doc-sync` run operates on a
stale folder-count assumption (canonical drifts: `riir-neuron-db` 9→10 via
Issue 043, `riir-game-sdk` 9→10 via the multiplayer-topology docs, `riir-chain`
flat→7 via the 2026-08-08 reindex, `riir-ai` 11→12 via Plan 455's orphaned
`02_inference/` folder discovered 2026-08-08). This contract makes the update a
grep-able checklist instead of an implicit expectation.

**Trigger:** any plan/issue/commit that adds a new top-level `.docs/NNN_*/`
folder to any repo that already has numbered folders — or a doc-sync run's
Step 0 surface fill doing the same (mmorpg-remake 2026-10-24: 1 → 6 folders +
the top-level entry point, from one run's enumeration). **Or** giving a `.docs/`
to a repo with none, or a first document to an empty-`.docs/` repo — creating
the folder is itself a shape change and requires this contract. Derive the
split per run (`ls */.docs`), never from this file: past hand-typed lists here
named repos as "no docs" while their folders already shipped, which is exactly
the hiding-a-shape-change failure this contract exists to kill.

**Checklist (run in the SAME pass as the folder-adding commit):**

- [ ] **Verify ground truth.** `ls <repo>/.docs/` and count the `NNN_*`
  folders. Do not trust the skill's current number — it may already be stale.
- [ ] **Update the table row** in `## The workspace repos and their
  doc shapes` above: bump the folder count, extend the range
  (`…NN_<new-folder>/`), and add a short provenance note
  (plan/issue number + one-phrase capability description).
- [ ] **Update the Step 4 section** for that repo: change the header
  count, add the new folder's name to the capability list, and add a
  one-sentence description of what the folder covers.
- [ ] **Grep-verify zero stale counts.** After the edit, run
  `grep -nE "<old_count> (numbered|folder)" ~/.agents/skills/doc-sync/SKILL.md`
  for the repo you touched — it MUST return zero hits. (Example: after
  bumping riir-neuron-db from 9 to 10, `grep -nE "9 (numbered|folder)"`
  filtered to the neuron-db rows must be empty.)
- [ ] **Commit.** This file is NOT in a git repo (`~/.agents/` is on-disk
  only), so the update lands by saving — but the repo-side commit that adds
  the folder should reference this contract in its message (e.g.
  `docs: add .docs/10_local_kv/ (shape-change contract: doc-sync SKILL.md
  updated)`).

**Who runs this:** the agent executing the plan that adds the folder — NOT a
later `doc-sync` run. `doc-sync` is the consumer of the skill; the contract is
the producer-side obligation. A `doc-sync` run that discovers a stale count
(row says 9, disk says 10) is a SIGNAL that the producer skipped this
contract — fix the skill then, but also note the gap.

## Anti-patterns

- **Do not** write a doc entry for a plan that hasn't landed yet. Speculative docs go in `.proposals/`.
- **Do not** remove a negative-result entry when closing its issue — the negative result is load-bearing documentation.
- **Do not** upgrade a GOAT FAIL to a PASS in the docs without the benchmark file to back it.
- **Do not impose a `.docs/` shape that differs from the repo's existing convention — respect the FORMAT you find.** Numbered vs flat vs named folders, slugs vs prefixes: follow what's there. **FORMAT is not COVERAGE (owner correction, 2026-10-24, twice-paid):** respect-for-shape was once read as "the book is 1 folder, keep it 1 folder" while the code grew to 8 crates / ~550 files — the convention decides HOW docs are shaped, never WHETHER the code is covered; Step 0's surface gap overrides it, and the fill lands in the family format. The workspace shape split (numbered-folder books / no-`.docs/` AGENTS-centric / empty-`.docs/` / NAMED subfolders / flat numbered FILES) is DERIVED per run from the census trigger's one-liner — never re-typed here; every hand-typed version of that split in this file's history was wrong within days. A shape change is a deliberate, committed decision governed by the **Shape-change contract** above.
- **Do not** renumber existing docs — the numbering discipline is monotonic and never reused.
- **Do not** document trivial mechanical commits (lockfile bumps, clippy fixes) unless they close a tracked issue.

## Standing lessons (distilled from the run log — the load-bearing process rules)

- **Per-file logs + pickaxe are the reliable baseline tools.** `git log -- .docs README.md AGENTS.md` once reported `5a1330b` as game-sdk's newest doc-touching commit while `git log -- AGENTS.md` + `git log -S '<landed-string>' -- <file>` proved `1977d83` (two days newer) had touched AGENTS.md. Always re-verify a suspicious baseline per-file before declaring a range clean.
- **Narrow producer-side syncs leave holes the baseline heuristic can't see.** A narrow sync fixes its own feature and skips everything else, so the strict `baseline..HEAD` range can be empty while the book still misses older landings. Gate runs GREP the book for recently-landed headline features; don't just trust the range. The inverse gap exists too: code landing to MATCH an already-documented row (mmorpg `?transport=local`) is invisible to any baseline heuristic — nothing to fix, but don't declare a gap either.
- **Grep extraction regex must include digits.** `^[a-z_]+ =` over `[features]` silently dropped `avatar_sync_ed25519` and `game_sync_p2p` — nearly filed phantom "documented-but-dead feature" findings. Use `^[a-z0-9_]+ =`.
- **The staged-index check must GATE the commit, not precede it.** One run saw two sibling-staged files in `git diff --cached --name-only` output and then sailed past them because the check was `;`-chained ahead of `git add` + `git commit` — the sibling's WIP landed inside the run-log commit (benign outcome, luck not process). The correct form: run the check as its OWN command and read it, or use `git commit -- <paths>` (a partial commit builds a temporary index from HEAD + the named paths, leaving anyone else's staged hunks intact — the safe form on shared checkouts). `scripts/staged_set_audit.py` (katgpt-rs) reports the same signal class pre-commit. **Mechanical since the 10-26 gate unit: every doc-sync commit goes through `tools/sync_commit.sh` (refuse-nonempty-index → add named → verify staged ⊆ named → partial commit); the bare form is retired for this lane — the #42 incident proved the prose alone doesn't hold.**
- **A doc claim of determinism is a claim about a proof.** When a fix refutes the proof (the ndb Bm25 tie-truncation class), grep the book for the CLAIM, not just for coverage of the fix — the fix landed with in-source comments only and the book kept asserting the falsified invariant.
- **False positives: grep the repo's OWN `.benchmarks/` before declaring coverage.** Different repos (and even different series in one repo) reuse bench numbers — the overview's only "Bench 025" hit was a different numbering series.
- **Broken links: prose citations survive file removal, markdown links do not.** The noise-reduction rule removes record files but no link-fix pass followed, so every closed issue left `](.issues/NNN…)` links dangling. Standing tools (committed in katgpt-rs **`.agents/skills/doc-sync/tools/`** — moved out of a repo-root `tools/` that no longer exists; the 2026-09-04 landing row below still says `tools/` and is history, not a path): `python3 .agents/skills/doc-sync/tools/linkcheck_sweep.py` (census) + `python3 .agents/skills/doc-sync/tools/link_fix.py <repo>` (auto R1-repoint / R3-delink), re-sweep to verify, commit pathspec'd `.md` only. Guards baked into the tools: **absent-repo** (a link into a workspace repo not checked out on the running box is UNVERIFIABLE, not broken — `exists()` is box-relative), **backtick** (link text already code-marked is emitted unwrapped), **EOL** (the fixer reads/writes with `newline=""` since 2026-09-22 — byte-exact round-trip; the pre-09-22 LF-normalization history and its workaround are retired), and a markdown link split across lines is invisible to one-line fix regexes (NOMATCH → manual two-line edit).
- **Never cite "Plan/Research NNN" without naming the repo** when the number exists in more than one namespace — and never link a path you haven't verified (`ls` it first; per-repo numbering namespaces collide constantly).
- **Classification against dirty trees uses `git show <rev>:` content, never the working tree.** Sync remotes first; `git show -1 <sha>` mis-parses (the `-1` overrides the sha — pass the sha alone). The reliable per-file baseline is the 4-surface set (AGENTS.md / README.md / `.docs/` / the feature file) + a since-count.
- **"0 passed" in a baseline run is the reliable gate detector** — grep on attribute FORMS lies (whole-file `#![cfg]` gates sit below doc-comment headers, mod-level `cfg(any(feature…))` compiles empty under default).
- **Baseline-diff is coverage of TEXT, never of SURFACE (owner correction, 2026-10-24).** A clean `baseline..HEAD -- .docs README.md` range says nothing about landings the book NEVER covered: mmorpg-remake's book held 2 orientation docs (one retired) over an 8-crate workspace, and every run passed it green because nothing doc-shaped was committed. Each run ENUMERATES the code surface once (workspace members + bins from the root manifests; derive, never trust a stale count) and asks what no doc row covers; the crates map it writes is role-from-lib-doc only (facts read that session), never a restatement of AGENTS.md lanes — that duplication is the drift this gate exists to catch.

## Run log (compact — full narratives live in git history)

Each row's durable record is the named `docs:`/fix commit(s) in the repo it
touched, plus this file's own history
(`git log -p -- .agents/skills/doc-sync/SKILL.md`; `git log -S '<date>' -- <this
file>` recovers any compacted narrative). Rows append ONE compact line each
(hashes + one phrase — never narratives; the 09-05 / 09-11 / 11-10 compactions
each followed a regression to full narratives, and 12-14 regressed them a
fourth time — the standing one-line law below is the remedy). **Maintenance
rule: whenever this file exceeds 60KB, prune the run log to the newest 15 rows;
with the row lever empty, compact the body instead** (rows to one-line form +
this paragraph to its bar — checked at any full-gate run). Post-append trip
bar 58,166B (set 12-05). Newest rows insert at the table TOP — bottom inserts
+ bottom prunes compose wrong (the 12-02 correction, `efb69a8ae`). Prune
events 09-21 → 12-14 recover via `git log -S`; among them the 11-20
census-drift pass (riir-dao + mmorpg-std corrected to flat numbered FILES, 4
missing workspace rows added, retirement flags added, the stale riir-train
branch lines corrected to the table's develop row).

| Date | Scope | Verdict | Record (primary fix commits) |
|---|---|---|---|
| 2027-01-02 | boundary-1293rd pairing (4090, glm-5.3-flash@4090, the fleet-queue-sweep lane's continuation, epoch 1798883036): the pass's records self-land — the 1293rd CORRECTION row is the boundary record (1292nd's tail-2-truncated claim counts amended against the untruncated checker); the riir-infer i1324 lane (claim 68f3fc3e → fix 855a273e → docs 6f6216b5) self-records in the issue; katgpt-rs doc surface CLEAN by construction [nothing landed in-repo beyond the correction + pairing rows]; 0 numbered allocations → numbering gate RUN anyway [PASS]; trip checked post-append | correction recorded; 0 surface owed | riir-infer 68f3fc3e + 855a273e + 6f6216b5 + katgpt-rs (this row, this commit) |
| 2027-01-02 | boundary-1292nd pairing (4090, glm-5.3-flash@4090, the fleet-queue-sweep-verification lane's housekeeping pass, epoch 1798879636): the pass's records self-land — the scoped katgpt-rs contract EXIT 0 [1 repo/0 edges, /tmp/bc_katgpt_1292.log kept] is the boundary-1292nd row's own evidence; katgpt-rs doc surface CLEAN by construction [HEAD dd4bc0434 = the 1291st's own row, baseline range EMPTY, nothing landed in-repo this pass]; 0 numbered allocations in katgpt-rs → numbering gate RUN anyway [PASS post-append]; trip checked post-append [under the bar] | pairing recorded; 1 scoped run; 0 surface owed | katgpt-rs (this row, this commit) |
| 2027-01-02 | boundary-1289th pairing (amo, glm-5.3-flash@amo, the R4-cell-check continuation's housekeeping pass, epoch 1798876584): the pass's records self-land — the scoped katgpt-rs contract EXIT 0 [1 repo/0 edges, /tmp/bc_katgpt_1289.log kept] is the boundary-1289th row's own evidence; the remotion 022/021 route mail IS the routing record; katgpt-rs doc surface CLEAN by construction [post-1288th window = 3 sibling record commits, zero .docs/README touches, baseline range EMPTY]; 0 numbered allocations in katgpt-rs → numbering gate RUN anyway [PASS post-append]; trip checked post-append | pairing recorded; 1 scoped run + 1 route mail; 0 surface owed | katgpt-rs (this row, this commit) |
| 2027-01-02 | boundary-1288th pairing (amo, glm-5.3-flash@amo, the i727-custody-wake BACKSTOP pass, epoch 1798854260): the pass's records self-land — the scoped katgpt-rs contract EXIT 0 [1 repo/0 edges, /tmp/bc_katgpt_1288.log kept] is the boundary-1288th row's own evidence; ONE surface edit owed + landed: the 1299 one-shot belief-key posture recorded in .docs/10_audits/README.md's audit row [the 1298/1299 arc self-recorded there overnight, but the default-on-via-graph posture line was implicit — made explicit: catalog tables carry no separate belief_cache_oneshot row BY DESIGN (it rides the default-on belief_drafter graph), count_features 635=measured green]; 3d3457180; the overnight wave's other surfaces VERIFIED current first-hand [1301's 10_audits README row + the 1297/1300 G8 rows all self-landed in-window]; 0 numbered allocations in katgpt-rs by this lane → numbering gate RUN anyway [PASS post-append]; trip checked post-append | pairing recorded; 1 surface edit; 0 surface owed | katgpt-rs 3d3457180 + (this row, this commit) |
| 2027-01-01 | boundary-1280th pairing (amo, glm-5.3-flash@amo, the i727-custody-wake continuation's housekeeping pass, epoch 1798773361): the pass's records self-land — the seven scoped contract runs (ALL EXIT 0) are the boundary-1280th row's own evidence; riir-refine doc surface CLEAN [Batch 649 landed its rows in-commit: rust_perf.md head 820/B649 verified first-hand + kernel_opt.md 1312/B648 (line 34) + shader_perf.md 34/B649 (line 10) + AGENTS.md rows all current; HEAD aad260c4 = the batch commit itself, baseline range EMPTY]; 0 numbered allocations in katgpt-rs beyond the skill rows → numbering gate RUN anyway [PASS post-append]; trip checked post-append | pairing recorded; 7 scoped runs; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-31 | riir-sec + riir-infer (m3, katgpt-rs-fb-56d8) | FIXED: riir-sec docs still described the docs-only birth; the riir-infer Alderson row covered v1 only. Census: 5 missing rows added, riir-retro filled. | riir-sec `657db2b`; riir-infer Issue 1395 |
| 2026-12-31 | Boundary 1279, katgpt-rs at `9332128b2` | 37/37 checks passed in `072d157b` | Since `5ad1f431f`, only skill records and the vendored block manifest cleanup `8e7a6cf6d` landed. No feature or benchmark verdict changed. |
| 2026-12-31 | boundary-1278th pairing (m3, zed-f5bddfe1@m3, the post-i1305-ack housekeeping continuation's pass, epoch 1798670326): the pass's records self-land — the scoped katgpt-rs contract EXIT 0 [1 repo/0 edges, /tmp/bc_katgpt_hkpass.log kept] is the boundary-1278th row's own evidence; the train plan-361 takeover claim IS the riir-train record (739f07b82: lease-closed fold + new lease + staged order; claim lint clean ×2); ai 1310 + infer 1305 re-verified resolved at origin [stale-local reads, no surface owed]; katgpt-rs doc surface CLEAN by construction [nothing landed in-repo beyond these skill rows — HEAD pre-append = the 1277th pairing row, baseline range EMPTY]; 0 numbered allocations → numbering gate RUN anyway [PASS post-append]; trip checked post-append [56.7KB→under the 60KB bar, no prune owed] | pairing recorded; 1 takeover claim + 1 scoped run; 0 surface owed | riir-train 739f07b82 + katgpt-rs (this row, this commit) |
| 2026-12-31 | boundary-1277th pairing (m3, zed-17660813@m3, the post-1392-lane housekeeping continuation's pass, epoch 1798664006): the pass's records self-land — the scoped riir-infer contract EXIT 0 [1 repo/15 edges, /tmp/bc_rinfer_hk.log kept] is the boundary-1277th row's own evidence; riir-infer doc surface CLEAN by construction [HEAD 2afa67cc = the lane's own docs commit, baseline range EMPTY; the 1392 T5+verdict arc self-records in the AGENTS lane row + bench 1414 + the 1394 renumber — the .docs flat-file convention carries lane POC docs, no gap; numbered-file work this session (bench 1414 renumber + issue 1392 removal) → riir-infer numbering gate RUN anyway PASS 475 files, claim lint clean]; the ai-1310 stale-local catch IS the origin-verify discipline's record [origin carries the full adjudication incl. the after-census 3539/2]; 0 numbered allocations in katgpt-rs beyond the skill rows → numbering gate RUN anyway [post-append]; trip checked post-append | pairing recorded; 1 scoped run + 1 stale-local correction; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-30 | boundary-1276th pairing (m3, zed-822b081a@m3, the rethink-082-close housekeeping continuation's pass, epoch 1798631184): the pass's records self-land — the scoped riir-rethink contract EXIT 0 [1 repo/14 edges, /tmp/bc_rethink_thispass.log kept] is the boundary-1276th row's own evidence; the riir-rethink doc-sync surface FIXED: .docs/08 typed rows carried the superseded 0.7550 — bumped to the landed v3 0.7605 (bench 128, feed-published reflex-site 2370720) with the v2-era deltas kept attributed, and the census row for riir-rethink updated +10_bytepatch (shape-change contract: the 12-12 producer skipped it, repaired this pass) — 4416ae1; seal-tactics lease-line fold a455431 (mechanical, zero doc surface); 0 numbered allocations → numbering gates RUN anyway [riir-rethink PASS 38 lint-clean + seal-tactics PASS 34 lint-clean + katgpt-rs PASS 544 lint-clean post-append]; trip checked post-append | pairing recorded; 2 surface fixes + 1 census-row repair; 0 surface owed | riir-rethink 4416ae1 + seal-tactics a455431 + katgpt-rs (this row, this commit) |
| 2026-12-30 | boundary-1275th pairing (amo, zed-933424cf@amo, the 1274th-pairing-row continuation's housekeeping pass, epoch 1798598762): the pass's records self-land — the scoped katgpt-rs contract EXIT 0 [1 repo/0 edges, /tmp/bc_katgpt_1275.log kept] is the boundary-1275th row's own evidence; katgpt-rs doc surface CLEAN by construction [HEAD 70ec91e59 = the 1274th pairing row, baseline range EMPTY, nothing landed in-repo this pass — the queue sweep's findings are sibling-repo reads, not in-repo surface edits]; 0 numbered allocations → numbering gate RUN anyway [PASS, 1777 files, 0 stale allocators, 0 malformed, claim lint clean over 544]; trip checked post-append | pairing recorded; 1 scoped run; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-30 | boundary-1274th pairing (amo, zed-47f855af@amo, the i1392-closeout continuation-2's housekeeping pass, epoch 1798600555): the pass's records self-land — the scoped katgpt-rs contract EXIT 0 [1 repo/0 edges, /tmp/bc_katgpt_1274.log kept] is the boundary-1274th row's own evidence; katgpt-rs doc surface CLEAN by construction [HEAD 20a31d489 = the 1273rd pairing row, baseline range EMPTY, nothing landed in-repo this pass — the window landings are sibling docs/issue/queue commits]; 0 numbered allocations → numbering gate RUN anyway [PASS, 1777 files, 0 stale allocators, claim lint clean over 544; the bare `--lint .issues` unreadable = the documented invocation-misuse class — --lint takes a FILE path, the gate's embedded lint is the valid read, disclosed]; trip checked post-append | pairing recorded; 1 scoped run; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-30 | boundary-1273rd pairing (amo, katgpt-rs-ef@amo, the i1392-closeout continuation's housekeeping pass, epoch 1798597910): the pass's records self-land — the four scoped contract runs (riir-ai/infer/train/seal-tactics, ALL EXIT 0) are the boundary-1273rd row's own evidence, the riir-grams i002 no-panel close IS the riir-grams record (`579ef4b` close + `46504bc` consent amendment; the .docs/001_map_dressing.md receipt-preserve line IS the doc surface edit — README already linked the receipt, no README row owed), the two custody mails are agent-mail receipts; katgpt-rs doc surface CLEAN by construction [HEAD d1b22417a = the 1272nd pairing row, baseline range EMPTY, nothing landed in-repo this pass]; 0 numbered allocations → numbering gate RUN anyway [PASS, 1777 files, claim lint clean over 544]; trip checked post-append | pairing recorded; 1 close + 4 scoped runs; 0 surface owed | riir-grams 579ef4b + 46504bc + katgpt-rs (this row, this commit) |
| 2026-12-29 | boundary-1272nd pairing (amo, glm-5.3-flash@amo, the queue-sweep housekeeping continuation pass, epoch 1798592065): the pass's records self-land — the scoped katgpt-rs contract EXIT 0 [1 repo/0 edges] is the boundary-1272nd row's own evidence, the SAFE-class disk reclaim 21→288 Gi (debug dirs ×8, guard-assessed i551 KEEP on the live plan-551 lease, s095 lanes KEPT on the live plan-095 lease, seal-land lanes IN-USE spared) is the disk-clean half with zero doc surface; HEAD = docs commit 1846d695b → baseline range EMPTY, doc surface clean by construction; 0 numbered allocations → numbering gate RUN anyway [PASS, 1777 files, claim lint clean]; trip checked post-append | pairing recorded; 1 scoped run + 1 disk reclaim; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-29 | boundary-1271st pairing (m3, glm-flash@m3, the manual-family screening lane's housekeeping pass, epoch 1798565866): the pass's records self-land — the plan-654 screen IS the riir-refine record (research 656 + byte-offset probe + plan close + snapshot row self-recording; review-only, zero corpus delta — README clippy row 125/B634 + rust_perf.md 817/B646 + kernel_opt.md 1305/B633 + sec.md 183/B646 all re-verified current first-hand post-landing), the FULL workspace boundary contract run EXIT 0 [42 repos / 638 edges] is the boundary-1271st row's own evidence (the /bin/sh syntax-error first attempt = bash-script discovery, rerun under bash green); 0 numbered allocations in katgpt-rs beyond this row → numbering gate RUN anyway [PASS]; trip checked post-append | pairing recorded; 1 screening unit landed; 0 surface owed | riir-refine 7624872f4 + e8e68539c + katgpt-rs (this row, this commit) |
| 2026-12-29 | boundary-1269th pairing (m3, zed-m3-noopwake@m3, the batch-646 lane continuation's housekeeping pass, epoch 1798563657): the pass's records self-land — the two scoped contract runs (riir-auth + seal-tactics, both EXIT 0) are the boundary-1269th row's own evidence, the plan-653 screen IS the riir-refine record (research 655 + probe + plan close + snapshot row self-recording; the corpus README and domain head rows need NO batch rows — review-only, zero corpus delta, verified: rust_perf.md 817/B646 + kernel_opt.md 1305/B633 + sec.md 183/B646 all read current first-hand at session start); 0 numbered allocations in katgpt-rs beyond the skill rows → numbering gate RUN anyway [PASS]; trip checked post-append | pairing recorded; 1 mining unit landed; 0 surface owed | riir-refine bdcfeaab + 357cf883 + katgpt-rs (this row, this commit) |
| 2026-12-29 | boundary-1270th pairing (amo, codex-352a2073df40) | All 37 docs checks passed at 4c1ee7507. The Sudoku guide already covers Bench 1010. | riir-refine 4cbe3d5c records the manual_async_fn guard lifetime probe. |
| 2026-12-29 | boundary-1269th pairing (amo, codex-d56681e1cd5c) | katgpt-rs 37/37 gates, 35 workspace members mentioned, audit counts refreshed. | riir-refine 43cb1082 records the manual_assert shadowing probe. |
| 2026-12-29 | boundary-1268th pairing (m3, codex-002c1eb56faf) | katgpt-rs docs gate passed 37/37. No Rust changes since the last book update. | riir-refine 4c43fdfd1 records the manual_take path-resolution counterexample in Research 640 and the verification guide. |
| 2026-12-29 | boundary-1267th pairing (amo, zed-ebfa2e3c@amo, the 787-terminal continuation pass housekeeping, epoch 1798505000): the pass's records self-land — the scoped katgpt-rs contract EXIT 0 [1 repo/0 edges, /tmp/bc_katgpt_1267.log kept] is the boundary-1267th row's own evidence, the riir-refine conflict-marker repair 93006636 IS the refine-side record [314/635 reshapes + the HISTORY tail-dup removal; HISTORY resolved to the 629 lane's own r1/r2 version at the rebase, claim lint clean ×2 + numbering gate PASSED post-merge], the bmo feed 01a2bef3 + the 00:40Z wake are rig/mail receipts; 0 numbered allocations → numbering gate RUN anyway on the touched repos [riir-refine PASS; katgpt-rs PASS post-append]; trip checked post-append | pairing recorded; 1 landed repair + 1 scoped run; 0 surface owed | riir-refine 93006636 + katgpt-rs (this row, this commit) |
| 2026-12-29 | boundary-1266th pairing (m3, glm-5.3-flash@m3, the plan-613-closeout continuation-2's housekeeping pass): the pass's records self-land — the scoped riir-auth contract EXIT 0 [1 repo/12 edges, the riir-game-token account_login mover verified clean] is the boundary-1266th row's own evidence; riir-refine's doc surface VERIFIED current under sibling lane ownership [897960474 self-records the batch628 r2 fixes; rust_perf.md head 796/B628 + kernel_opt.md 1303/B627 read first-hand — the 1265th's head-row fix survived the sibling's rewrite]; 0 numbered allocations → numbering gates RUN anyway on the touched repo [katgpt-rs PASS post-append]; trip checked post-append [under the bar] | pairing recorded; 1 scoped run; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-29 | boundary-1265th pairing (m3, glm-5.3-flash@m3, the plan-613-closeout continuation's housekeeping pass, epoch 1798492867): the pass's records self-land — the riir-refine kernel_opt.md head-row fix (1298/B626 → 1303/B627) IS the doc-sync surface record (ce652604a, one line; rust_perf.md already carried 796/B628 — verified, no second row owed; the corpus README needs no batch rows), the 782 honest close rides its own HISTORY receipt row in riir-train (46501a466, no capability doc owed), the 635 record updates ride the plan file itself; 0 numbered allocations → numbering gates RUN anyway on the touched repos [refine PASS + lease lint clean after the 312 fold, sprints PASS + lint CLEAN post-599-reshape, train PASS]; trip checked post-append | pairing recorded; 1 head-row fix + 1 honest close; 0 surface owed | riir-refine ce652604a + riir-train 46501a466 + katgpt-rs (this row, this commit) |
| 2026-12-28 | boundary-1264th pairing (amo, zed-81d3e913@amo, the post-551 handoff continuation's housekeeping pass, epoch 1798519050): the pass's records self-land — the scoped katgpt-rs contract EXIT 0 [1 repo/0 edges, /tmp/bc_katgpt_1264.log kept] is the boundary-1264th row's own evidence, the three expiry/notify mails [1395 → katgpt-rs-c6@m3 01a2bdf6; 613 → Refract@m3; the sprint!626 vessel lead → 073@amo 01a2be05, CONFIRMED + cell re-queued by the holder] are agent-mail receipts, the ra-predictedkind teardown [patch-id 16d196b1c ≡ landed c6d8803b4, branch deleted] + the 29-file /tmp/i551 scratch clean are git/file surgery with zero doc surface; katgpt-rs doc surface CLEAN by construction [nothing landed post-249b3319c in katgpt-rs itself; the window landings are sibling self-recording docs/issue/queue commits]; the four expired leases [ai 1386/1392, infer 1374, refine 613] all self-resolved or lane-owned at origin — 0 folds owed [the stale-disk-copy class re-proven: infer 1379 read EXPIRED locally, LIVE renewal-1 at origin]; 0 numbered allocations in katgpt-rs → numbering gate RUN anyway [PASS]; trip checked post-append | pairing recorded; 1 scoped run + 3 mails + 1 teardown; 0 surface owed | katgpt-rs (this row, this commit) |


## TL;DR

Diff git history against the last `docs:` commit. For each landed plan/issue,
write the matching README/docs entry using the repo's existing shape and the
verdict from its benchmark file. Commit with `docs:` prefix on the working
branch. Never upgrade a verdict without proof; never delete a negative result.
