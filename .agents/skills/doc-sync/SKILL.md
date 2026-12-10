---
name: doc-sync
description: Synchronize each repo's `.docs/` and `README.md` with recently succeeded plans/issues/benchmarks by diffing git history against the last documented entry. Use after landing a GOAT-passing plan, closing a batch of issues, or quarterly as a doc-hygiene gate. Covers every workspace repo and knows each repo's doc layout + where to record what, including each repo's root BOUNDARY.md contract (drift rows vs issue state).
---

# doc-sync — Keep `.docs/` + `README.md` in sync with landed work

This skill brings a repo's documentation up to date with the work that has
**landed in git but not yet been written up**. It is the doc equivalent of a
`cargo doc` rebuild: the code shipped, now make the narrative match.

## When to use

- After a plan closes with a GOAT/gain verdict (promote, keep-opt-in, or honest fail).
- After a batch of issues resolves (especially negative-result issues that move a
  primitive's status line).
- After a feature is promoted to default-on OR demoted to opt-in.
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
| `seal-remake` | 6 numbered folders (01…06_tooling) + top-level `.docs/README.md` | yes | same | develop |
| `riir-reflex` | 5 numbered folders (01…05_resources) + top README | yes | same | develop |
| `riir-reflexer` | 6 numbered folders (01…06_resources) | yes | same | develop |
| `riir-instinct` | 3 numbered folders (01_serving, 03_decision_flow, 05_resources — the number gaps are the seed's own) | yes | same | develop |
| `riir-rethink` | numbered folders with gaps (03/05/06/07/08/09_human_scale_ai — the seed's own) | yes | same | develop |
| `riir-refab` | 1 numbered folder (001_orientation) + README | yes | same | develop |
| `riir-infer` | flat numbered FILES (001…004) + README | yes | same | develop |
| `seal-game-editor` | 4 numbered folders (01_assets…04_signoffs) + top README | yes | same | develop (tickets per the git-workflow skill) |
| `seal-online-remaster` | flat numbered FILES — DEPRECATED 2026-09-16: migration source only, read-only upstream | yes | same | develop |
| `sealm-toolkit` | `.docs/` EMPTY (the riir-auth class) | yes | same | develop |
| `mirror-twin-lint` | 4 numbered folders (the seal-game-editor shape) | yes | same | develop |
| `jup-tool` | no `.docs/` — RETIRED 2026-11-02 → `git/obsolete/` | yes | same | develop |
| `reflex-site` | no `.docs/` | yes | same | develop |
| `riir-llm` | no `.docs/` | yes | same | develop |
| `seal-std` | flat numbered FILES (001_capped_supply_vocabulary) | yes | same | develop |
| `seal-render` | no `.docs/` | yes | same | develop |
| `riir-ledger` | `.docs/` holds only `README.md` (no numbered files yet) | yes | same | develop |
| `zed` | flat numbered FILES (001–018, 033–038 — the vendored-editor lane records; number gaps are its own) | yes | same | develop |
| `riir-grams` | no `.docs/` — AGENTS.md/BOUNDARY.md-centric | yes | same | develop |
| `seal-sprints` | no `.docs/` — TASKS/DONE/HISTORY tracker, AGENTS.md-centric | yes | same | develop |
| `riir-react` | flat numbered FILES (none yet; proposal/plan/bench numbered dirs) | yes | same | develop |
| `riir-reframe` | flat numbered FILES (001_how_it_works_flow + its SVG figures) | yes | same | develop |

## The sync workflow (per repo)

### Step 0 — Enumerate the code surface (owner mandate, 2026-10-24 — do this FIRST, every run)

Baseline-diffing (Step 1) covers TEXT, never SURFACE: a book that never grew passes every
baseline range green while the code underneath tripled. seal-remake held a 2-doc book over an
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
- Follow the census-table row — these are AGENTS.md/BOUNDARY.md-centric: doc-sync = AGENTS.md/BOUNDARY.md status sections + numbering highwater + README freshness (riir-kat has no README; its AGENTS.md is the surface). The repo's own AGENTS.md supersedes this skill. The no-docs rows added 2026-10-24 (jup-tool, reflex-site, riir-llm, seal-std, seal-render) and the empty-book `sealm-toolkit` ride the same treatment.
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
Step 0 surface fill doing the same (seal-remake 2026-10-24: 1 → 6 folders +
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
- **Baseline-diff is coverage of TEXT, never of SURFACE (owner correction, 2026-10-24).** A clean `baseline..HEAD -- .docs README.md` range says nothing about landings the book NEVER covered: seal-remake's book held 2 orientation docs (one retired) over an 8-crate workspace, and every run passed it green because nothing doc-shaped was committed. Each run ENUMERATES the code surface once (workspace members + bins from the root manifests; derive, never trust a stale count) and asks what no doc row covers; the crates map it writes is role-from-lib-doc only (facts read that session), never a restatement of AGENTS.md lanes — that duplication is the drift this gate exists to catch.

## Run log (compact — full narratives live in git history)

Each row's durable record is the named `docs:`/fix commit(s) in the repo it
touched, plus this file's own history
(`git log -p -- .agents/skills/doc-sync/SKILL.md` — rows carried full
narratives until the 2026-09-05 compaction; `git log -S '<date>' -- <this
file>` recovers any of them). **Re-compacted 2026-09-11** — the rows appended
after 09-05 had regressed to full narratives again; same recovery applies.
**Re-compacted 2026-11-10 (amo, the idle-loop lane)** — the 11-09/11-10 rows · 11-25b (this lane: trip FOUND at 59,739B entry / 21 rows; prune-to-15 21→15, + this append = 16 standing)
regressed to narratives a third time (the documented cycle: rows born compact,
grown narrative, compacted); all 15 compacted to the one-line form, 62.4→50.1KB
— the row-prune lever plus the narrative-compact lever together, so the
"prune lever exhausted" notes of 11-10 are superseded by this run.
New rows append ONE compact line each (hashes + one phrase — never narratives; the 09-05 and 09-11 compactions both followed regressions to full narratives). **Maintenance rule: whenever this file exceeds 60KB, prune the run log to the newest 15 rows** (checked at any full-gate run); every removed row is recoverable via `git log -S '<date>' -- <this file>`. Prune events: 09-21 · 09-23 · 09-28 · 10-12 · 10-26 (two lanes) · 10-30 · 11-12 (25→15, 62,051→57,511B, trip) · 11-13 (trip-preempt) · 11-15 ×3 (trip-preempts; the 11-15 census-unit run also disk-clean ASSESSED list-only — /private/tmp ~126Gi of >48h per-plan target gates DELETION OWES OWNER APPROVAL) · 11-15 ×2 more (the census-unit row and this row; 14 rows standing) · 11-16 ×3 (the sdk055 row's trip + two more trip-preempts; 15 rows standing) · 11-17 (the boundary-494 pairing row; 15 rows standing) · 11-20 (m3 delta lane: trip TRIED at 60,694B; the prune-to-15 lever EMPTY — 13 rows standing, 14 after the append) · 11-20 again (the SAME lane's body compaction + census drift fixes, DISCHARGED: 62,101→53,304B — the census table compacted to shape facts with provenance moved to git history, and the drift fixes landed with it: riir-dao + seal-std shapes corrected to flat numbered FILES (disk had `.docs/001_*.md` each), 4 missing workspace rows added (riir-ledger README-only / zed flat 001–018+033–038 / riir-grams no-.docs / seal-sprints no-.docs), mmorpg-remaster + jup-tool retirement flags added per katgpt-rs AGENTS.md, the stale riir-train `main` branch lines in Step 4 + Step 6 corrected to the table's develop row) · 11-25 (the auto-prompt continuation lane: trip at 60,063B; 22→15, + this append = 16 standing) · 11-25 again (the 602nd pairing's trip: 60,188B entry; 18→15 rows standing) · 11-26 (this lane: trip at 59,765B entry; 19 rows + this = 20, prune-to-15 → 15 standing, the 627/626/625/634/622 pairing rows dropped) · 11-27 (this lane: trip at 59,249B entry; 17 rows + this = 18, prune-to-15 → 15 standing, the 640/642/643 pairing rows dropped) · 11-28 (this lane: trip at the post-append measure; 15+this=16 → prune-to-15, the boundary-664 pairing row dropped) · 11-30 (the boundary-783rd pairing's append tripped at 60,050B → 15 standing, the 5 oldest rows dropped) · 12-02 (the boundary-817th pairing's lane trip-PREEMPT at 56,390B: 19→15 rows standing, the 4 oldest dropped) · 12-02 correction (the 818th's lane, `efb69a8ae` follow-up): that prune dropped the table's BOTTOM 4 rows and the 817th pairing row sat at the bottom — the prune ate the NEWEST pairing row (restored verbatim in the same commit as this clause); bottom-position inserts + bottom-prunes compose wrong — insert newest rows at the table TOP · 12-05 (this lane, zed-54c50ed2@m3: trip-PREEMPT at 58,166B entry / 19 rows, over the 12-02 precedent's 56,390B preempt bar: 19→15, the 922nd/921st/920th/919th pairing rows dropped; the stray 12-04 top-insert row placed in-sequence 928th/927th — the row-above-the-header quirk fixed) · 12-09 (the 981st's post-append trip: 23 rows / 61,412B — the 979th+980th+916th-AMENDED pairing rows stacked it past 60KB between lane checks; 15 standing, the bottom 8 dropped incl. the 964th–959th run; recoverable via git log -S)

| Date | Scope | Verdict | Record (primary fix commits) |
| 2026-12-10 | delta unit + the boundary-997th pairing row (4090, the zed-378f74a7 overflow-successor housekeeping pass, epoch 1796881865): zero book surface owed — the pass's acts are the gitsync-triggered refresh + the read-only unclaimed-set itemization ×9 repos (concurs the 996th classes; +3 new adjudications: riir-reflexer .issues EMPTY = stale boss count, katgpt-rs 1262 watch live to its 12-12T08:30Z closure bar, auth 010 trigger-fired-but-code-landed with close = dapps Plan 063 T8c owner deploy) + the space tripwire heal (+46G SAFE-class: 3 stale riir-infer plan-twin targets incl. the closed i1191-t4 dir + 17 idle incremental caches; the today-hot mtime guard held — wt727 + riir-train-wt-i720r1 untouched); zero numbered files allocated in .docs; boundary 997th delta-concur NO script run (the moved set docs/tracker-only, the 992nd FULL covers); benches NOT owed (census/docs/disk pass); 60KB trip CHECKED post-append | pairing recorded; boundary-997th delta-concur; tripwire healed +46G; zero book surface | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-996th pairing row (m3, zed-42b44a0f@m3 — the s377-lane successor housekeeping pass, epoch 1796880935): zero book surface owed — the pass's acts are wake re-arm hygiene (two wakes re-armed from the live inbox per the overflow-successor law: 01a25e6e-784e s377 backstop 07:40Z + the i1262 closure read 12-12T08:30Z; dead-inbox originals cancelled), the fleet lease sweep ×16 repos at fresh refs (0 expired / 0 malformed / 0 embedded; the train 734 flag resolved by an active train lane mid-pass — hands-off), the unclaimed-set re-adjudication at source (every count to a gated/routed/owner class — the itemization in the boundary pairing row), and the one-batch mining law verified at source (plan-450 exp 12:31Z + plan-459 exp 12-11 live); zero numbered files allocated anywhere; boundary 996th delta-concur NO script run (fetch 0 moved / 35 current, zero manifest/BOUNDARY surfaces, the 992nd FULL covers); benches NOT owed (mail/census/skill rows); 60KB trip CHECKED post-append (this file pruned-to-15 same pass — the 981st + 916th-AMENDED bottom rows dropped, git log -S recovers; boundary 17 standing at ~52KB, under) | pairing recorded; boundary-996th delta-concur; wakes re-armed; 0 fresh claimable | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-995th pairing row (m3, zed-d71461df@m3 — the i442/36-lane implementation pass, epoch 1796876426): the pass's landing is self-recording — sge HISTORY row `0890b781c` (the tutorial-case arc) + seal-sprints GOLF/issue rows `9347a137`+`c5c91fa7`; the sge `.docs/` book has ZERO starter-case/testing-store coverage (grep verified) and the tools README one-liner stays accurate post-change — no book surface owed; zero numbered files allocated in .docs (the 442 lease line rode the existing issue; highwaters untouched); boundary 995th delta-concur NO script run (fetch 0 moved / 35 current, zero manifest/BOUNDARY surfaces, the 992nd FULL covers) + scoped `--repo seal-game-editor` ×1 exit 0 (96 edges); numbering gates seal-sprints + seal-game-editor PASSED (claim lint clean both); benches NOT owed (correctness + seed work, zero perf-relevant code); df 295Gi no tripwire; 60KB trip CHECKED post-append (boundary pruned-to-15 same pass as needed) | pairing recorded; boundary-995th delta-concur; i442 landed; zero book surface | seal-sprints 9347a137+c5c91fa7 + seal-game-editor 5b1529646+0890b781c + katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-995th pairing row (amo, zed-48209619@amo — the i678-T9-att2 run-5 wake-lane's housekeeping pass, epoch 1796878402): zero book surface owed — the pass's acts are the fleet lease sweep (0 expired / 0 malformed ×15 repos at fresh FETCH_HEADs) + the fresh-file spot-check (ai/sprints post-04:15Z items all claimed or standing gated classes) + the mining one-batch-law verification at source (plan-450 live on amo exp 12:31Z); riir-train commits this window are tracker-only (9f7e67e0d the i737 census note — .issues row append, no .docs/README surface; the repo's 6-folder book + minimal README untouched); zero numbered files allocated in .docs; boundary 995th delta-concur NO script run (0 moved / 35 current, the 992nd FULL covers); benches NOT owed (docs/census/lease pass); 60KB trip CHECKED post-append | pairing recorded; boundary-995th delta-concur; lease sweep clean ×15; zero book surface | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-994th pairing row (m3, zed-5c756b57@m3 — the s377-lane continuation housekeeping pass, epoch 1796877091): zero book surface owed — the pass's acts are tracker/claim work riding seal-sprints (`12d2bee9` sprint!441's missing TASKS row naming the amo holder that won the 4-min claim race; `c854a525` sge#377.fu1's stale premise corrected + claimed — the seed ships 4 kinds × 49 seeded rows, the file test-held, residual = a real-content row-count smoke) + wake hygiene + 4 stale-clone ff-merges (sge/katgpt-rs/zed/sprints); zero numbered files allocated anywhere; boundary 994th delta-concur NO script run (fetch 4 moved, zero manifest/BOUNDARY surfaces in any, the 992nd FULL exit 0 covers); benches NOT owed (records/claims; the lane's booked bench is the bmo re-adopt job f61c2c97); 60KB trip CHECKED post-append | pairing recorded; boundary-994th delta-concur; 441 row landed; fu1 corrected+claimed | seal-sprints 12d2bee9+c854a525 + katgpt-rs (this row, this commit) |
| 2026-12-10 | act-2 unit + the boundary-993rd pairing row (4090, zed-378f74a7@4090 — the stop-rejection continuation, epoch 1797226800): the pass's doc acts — the riir-train raw no-claim census ITEMIZED first-hand (169 terminal / 95 gated / the OPEN bucket resolved to .plans records + 726 routed-class + 729) and the **i729 stale-claim repair landed** (riir-train `492a3285d`: the Status "claimed (zed-i729@m3, 48h)" prose reshaped to the verified no-live-lease state + the leftover-m3 fold row's NOT-discharged list corrected — s2 fold already landed `5da04d560`, the 4090 teardown verified GONE this pass, the bins disposition owner-tier and not on this box); riir-infer 13 no-claim issues adjudicated individually (1302 live-sibling hands-off; 1268 item (3) unblocked-but-premise-collapsed — the i1254 stores gone from the box, a 34h-class re-capture lane, left unclaimed with the state in the boundary row); zero numbered files allocated; zero book surface owed (the acts are record repairs + census, self-recording here); boundary 993rd delta-concur NO script run (zero manifest/BOUNDARY surfaces, the 992nd FULL exit 0 covers); benches NOT owed (census/records); 60KB trip CHECKED post-append (both tables preempt-pruned to 15 standing this pass) | pairing recorded; boundary-993rd delta-concur; i729 prose repaired; raw sets itemized | riir-train 492a3285d + katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-992nd pairing row (4090, zed-378f74a7@4090 — the post-summary housekeeping/queue-sweep pass, epoch 1797222000): zero book surface owed — the pass's acts are fleet hygiene (riir-train ff to fc7ca3518 + numbering gate PASSED; 3 stale clones ff-merged riir-ai/seal-render/seal-sprints; the contract FULL 992nd exit 0 37/578 recorded in the boundary pairing row), the expired riir-train 734 lease ROUTED (holder notice mailed 01a25e28-2af1 per the train owner law, no idle-lane claim), and the orphan plan-485 scratch teardown (4 root dotfiles + the run log, plan never landed, 11 days stale); zero numbered files allocated anywhere; the train 177 boss-count adjudicated to the hands-off raw set (the 2026-09-04 owner law verified verbatim at riir-refine SKILL.md Discipline §); benches NOT owed (docs/census/routing pass, zero perf-relevant code; box busy — att2 v4 exclusive); df no tripwire; 60KB trip CHECKED post-append (58.0KB entry, under) | pairing recorded; boundary-992nd FULL exit 0; 734 routed; scratch torn down | riir-train fc7ca3518 (ff) + katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-991st pairing row (amo, zed-aca66d2b@amo — the i678-T9-att1 booking pass, epoch 1796866898; the continuation of the overflowed e96accd1 T9 lane): zero book surface owed — the pass's acts are the T9 att1 4090 booking (window script f38d4c202 + the claim-line re-anchor + rig job 01a25d9c-bc0d-7c62-957b-fb0b5e688b36 --exclusive --est 6h, the end-mail waking the live inbox) and the lane's own scratch teardown (/tmp/t9-script-wt + /tmp/t9-claim-wt removed; the anneal worktree + target kept for the window); zero numbered files allocated anywhere; boundary 991st delta-concur NO script run (fetch 0 moved / 35 current, zero manifest/BOUNDARY surfaces — the lane's own riir-train push is bookkeeping-only, the 990th FULL exit 0 covers); benches NOT owed (booking ops); df 219Gi no tripwire; 60KB trip CHECKED post-append (both tables pruned-to-15 same pass) | pairing recorded; boundary-991st delta-concur; T9 att1 booked 01a25d9c-bc0d-7c62-957b-fb0b5e688b36 | riir-train f38d4c202 + katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-990th pairing row (m3, zed-a7855352@m3 — the B5 housekeeping continuation pass, epoch 1796865522; the boundary run number re-based 989th→990th at push — the amo idle lane's 989th landed first, a2187d72f, the dual-allocation arbiter): zero book surface owed — riir-refine's book is current through Batch 481 (the landing carried its own count-web doc surface), seal-remake HISTORY current (the predecessor's 60a397ca2 catch-up), the three routed sibling doc gaps stay routed (fyi 01a25d6b delivered to the auditing lane ~1h prior, the takeover window not yet earned); the pass's landing is riir-infer i1306 T0+T1 (claim a274cabf + the design cell 3793065a — the merlin log-gauge port, the freeze falsifier reproduced 0.649 vs 2.3e-7, the honest freeze-regime-only scoping); the fleet boss-cache counts reconciled ×16 repos via read-only sweeps (every count adjudicated to standing gated/live classes — the deltas are staleness: refine 453 closed today + 378 superseded, sprints stale-high behind the 12-06→12-10 landings, remake/167probe one census double-counted, rethink counting open-Status docs not no-claim files); i218's poller verified STOOD-DOWN by the 12-09 owner directive (no polling — the owner watches the PR); mining yields one-batch law (Batch 481 landed 12-09; plan-450 exp 12:31Z + plan-459 exp 12-11 live); online search NOT owed (i222's remaining axes are internal corpus-geometry constraints, not externally unblockable); the train owner law verified verbatim at SKILL.md L343-347 (the raw set hands-off), the train i720 dual-lease anomaly routed to both holders (2 mails delivered); boundary 990th FULL ×1 exit 0 (the window's seal-remake Cargo.toml s414 feature flip measured — the same verdict the amo lane's 989th measured independently); two stale seal clones ff-merged; benches NOT owed (the design cell is the i1306 lane's own pre-registered scope, no perf claim); zero numbered files allocated in .docs; 60KB trip CHECKED post-append (both files under, no prune owed); df 286Gi no tripwire | pairing recorded; boundary-990th FULL exit 0; i1306 T0+T1 landed | riir-infer a274cabf+3793065a + katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-989th pairing row (amo, zed-cfb1e7b7@amo — the s341-continuation housekeeping pass, epoch 1797213240): zero book surface owed — the pass's acts are the boundary FULL run (989th, exit 0 35/557 — recorded in the boundary pairing row), the wake-lease adjudications (s343 live to 12-11, i1300 renewed to 06:30Z, plan-375 live to 06:25Z — scratch kept, no teardown act), and the one-batch mining yield verified at source; the lane's own landings (s341 harness one-liners 647d910a) were already doc-synced by seal-remake 60a397ca's catch-up; zero numbered files allocated anywhere; benches NOT owed (docs/census/wake ops); df 219Gi no tripwire; 60KB trip CHECKED post-append | pairing recorded; boundary-989th FULL exit 0; wake leases adjudicated live — scratch kept | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-988th pairing row (m3, zed-8c29fc98@m3 — the s436-continuation housekeeping pass, epoch 1796861891): zero book surface owed — the pass's acts are wake hygiene (the s436 N=100 booking wake re-armed from the live inbox 01a25d50, 14:00Z; the predecessor's dead-inbox copy 01a25d3a cancelled; the i1262 watch left to its sibling owner zed-481e53d9, wake 01a25d42), the delta fetch (×20 repos = 0 moved / all current at 00:16Z, 11 min after the 987th census), the raw no-claim census ×21 repos first-hand (reconciles the stale boss-cache counts against the 987th's adjudicated standing classes), and the first-hand expiry read (nothing claimable before 06:25Z — the 06:25Z item is the live s433 lane's own plan-375 lease; train 734 routing-restricted); zero numbered files allocated anywhere; boundary 988th delta-concur NO script run (zero manifest/BOUNDARY surfaces, the 984th FULL covers); benches NOT owed (docs/census/wake ops); 60KB trip CHECKED post-append (both files under, boundary pruned-to-15 same pass) | pairing recorded; boundary-988th delta-concur; wake re-armed 01a25d50 | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-987th pairing row (m3, zed-481e53d9@m3 — the s433/i1262 continuation lane's housekeeping pass, epoch 1796921136): zero book surface owed — the pass's acts are the i1262 wake re-arm (agent-mail ops: new wake 01a25d42 from the live inbox, dead 01a25c46 cancelled), the fleet lease census ×17 repos (0 walls), two clean ff-merges (riir-infer +3, seal-remake +13 — the 973rd-CORRECTION stale-clone class), and the ai-1323 routing mail to the s433 natural-owner lane; zero numbered files allocated anywhere; boundary 987th delta-concur NO script run (fetch 0 moved / 35 current, zero manifest/BOUNDARY surfaces, the 984th FULL covers); benches NOT owed (docs/census/wake ops); df 319Gi no tripwire; 60KB trip CHECKED post-append (doc-sync pruned-to-15 same pass: 60,220B trip, the 983rd pairing row dropped) | pairing recorded; boundary-987th delta-concur; wake re-armed; i1323 routed | katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-985th pairing row (amo, zed-55378f18@amo — the s414 backup-watch lane's housekeeping pass, epoch 1796849000): zero .docs book surface owed — the pass's landing is riir-infer issue-file work (i1305 claim `7f08960f` + T0 census record `73085168`, EXL3 first-lane + config decode + tensor pins; no .docs surface, no numbered .docs allocation — the record rides the issue file); zero manifest/BOUNDARY surfaces (fetch 0 moved / 35 current, the 984th FULL covers); benches NOT owed (docs/census pass); 60KB trip CHECKED post-append (prune executed same pass where over) | pairing recorded; boundary-985th delta-concur; i1305 T0 landed | riir-infer 7f08960f+73085168 + katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-986th pairing row (m3, zed-6fcf5089@m3 — the s390-lane housekeeping pass, epoch 1796854000): zero .docs book surface owed — the pass's landing is SELF-RECORDING (plan 390's task rows ticked with the landing hashes + the T2 N/A finding + the i205-class race note ride seal-sprints `9826ca84`; the seal-view code carries its own module docs + feature-row comments; no README/.docs surface moved in any touched repo — the 984th census covers); zero numbered files allocated (the T2 runs-side-family follow-up deliberately NOT filed this pass — the next slice owner act decides file-or-close); boundary 986th delta-concur NO script run (zero manifest/BOUNDARY surfaces — the body_ink forward rides an existing declared edge); benches NOT owed (correctness + feature work, no perf claim — the T5 frame-cost cell is the continuation's booked work); 60KB trip CHECKED post-append (prune executed same pass where over) | pairing recorded; boundary-986th delta-concur; s390 T1+T3 landed; T2 N/A recorded | seal-remake 2ed135aba + seal-sprints 9826ca84 + katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-984th pairing row (m3, zed-9ea116b6@m3 — the s319-lane housekeeping pass, epoch 1796856800): zero .docs book surface owed — the pass's acts are tracker/record work riding their own repos (seal-sprints 693937e4 r7-verdict + 432-close + 4a165d84 434-close; seal-remake 34cd6984c + seal-game-editor a9e112332 BOUNDARY.md rows through the docs-only carve, ticket worktrees torn down same session); zero numbered files allocated in .docs (the 434 allocation rode .issues with its highwater bump); boundary 984th FULL ×1 → 2 repairs → exit 0 35/557; benches NOT owed (docs+rows, no perf claim); 60KB trip CHECKED post-append (51.1KB boundary / 56.5KB doc-sync, both under — prune not owed) | pairing recorded; boundary-984th 2 repairs exit 0; s432 closed; 434 closed | seal-sprints 4a165d84 + seal-remake 34cd6984c + seal-game-editor a9e112332 + katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-982nd pairing row (m3, zed-glm-m3@m3 — the post-summary housekeeping continuation, epoch 1797194500): the pass's doc acts — the 3 lapsed-lease folds (riir-infer 1267 c4fdd565, riir-ai 1311+1316 0df3980c0, riir-ai 1310 73934db77+4bf4fb227) + **sprint!430 filed with its TASKS.md line** (seal-sprints 7e8ed58b + ae7bcfe2 + 1b0396a6 — the mirror grammar trap; the seal-sprints push needed the detached-worktree cherry-pick lane twice, the sibling's dirty files preserved untouched) + **riir-infer 1254 CLOSED verdict-conditioned** (b11bf4c1 — HISTORY row the receipt, file removed; Bench 1317 landed the holder's unwritten paired-re-read record 9fb7ffe3; the verdict's REVISE conditions executed: infer-1318 filed + the loader arm LANDED 365ca2f3/cac6fa9f with the gate ledger reshaped, 1298's A1 plain-RoPE condition rider, the self-map ceiling named) + the i1310 g2 re-cell booked at the full 11-sibling transitive mirror closure (01a25bbf-349a); zero numbered files allocated in .docs (row appends + issue/bench filings per the numbering gates, all highwaters bumped in-commit); boundary 982nd delta-concur NO script run (zero manifest/BOUNDARY surfaces); benches NOT owed (docs/lease-only — the g2 re-cell IS the booked bench); 60KB trip CHECKED post-append (53.9KB entry, under) | pairing recorded; boundary-982nd delta-concur; s430 filed+tasked; 1254 closed; 1318 landed | seal-sprints 7e8ed58b+ae7bcfe2+1b0396a6 + riir-infer 9fb7ffe3+b11bf4c1+365ca2f3+cac6fa9f + riir-ai 73934db77+4bf4fb227 + katgpt-rs (this row, this commit) |















## TL;DR

Diff git history against the last `docs:` commit. For each landed plan/issue,
write the matching README/docs entry using the repo's existing shape and the
verdict from its benchmark file. Commit with `docs:` prefix on the working
branch. Never upgrade a verdict without proof; never delete a negative result.
