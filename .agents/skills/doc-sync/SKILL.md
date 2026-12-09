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
New rows append ONE compact line each (hashes + one phrase — never narratives; the 09-05 and 09-11 compactions both followed regressions to full narratives). **Maintenance rule: whenever this file exceeds 60KB, prune the run log to the newest 15 rows** (checked at any full-gate run); every removed row is recoverable via `git log -S '<date>' -- <this file>`. Prune events: 09-21 · 09-23 · 09-28 · 10-12 · 10-26 (two lanes) · 10-30 · 11-12 (25→15, 62,051→57,511B, trip) · 11-13 (trip-preempt) · 11-15 ×3 (trip-preempts; the 11-15 census-unit run also disk-clean ASSESSED list-only — /private/tmp ~126Gi of >48h per-plan target gates DELETION OWES OWNER APPROVAL) · 11-15 ×2 more (the census-unit row and this row; 14 rows standing) · 11-16 ×3 (the sdk055 row's trip + two more trip-preempts; 15 rows standing) · 11-17 (the boundary-494 pairing row; 15 rows standing) · 11-20 (m3 delta lane: trip TRIED at 60,694B; the prune-to-15 lever EMPTY — 13 rows standing, 14 after the append) · 11-20 again (the SAME lane's body compaction + census drift fixes, DISCHARGED: 62,101→53,304B — the census table compacted to shape facts with provenance moved to git history, and the drift fixes landed with it: riir-dao + seal-std shapes corrected to flat numbered FILES (disk had `.docs/001_*.md` each), 4 missing workspace rows added (riir-ledger README-only / zed flat 001–018+033–038 / riir-grams no-.docs / seal-sprints no-.docs), mmorpg-remaster + jup-tool retirement flags added per katgpt-rs AGENTS.md, the stale riir-train `main` branch lines in Step 4 + Step 6 corrected to the table's develop row) · 11-25 (the auto-prompt continuation lane: trip at 60,063B; 22→15, + this append = 16 standing) · 11-25 again (the 602nd pairing's trip: 60,188B entry; 18→15 rows standing) · 11-26 (this lane: trip at 59,765B entry; 19 rows + this = 20, prune-to-15 → 15 standing, the 627/626/625/634/622 pairing rows dropped) · 11-27 (this lane: trip at 59,249B entry; 17 rows + this = 18, prune-to-15 → 15 standing, the 640/642/643 pairing rows dropped) · 11-28 (this lane: trip at the post-append measure; 15+this=16 → prune-to-15, the boundary-664 pairing row dropped) · 11-30 (the boundary-783rd pairing's append tripped at 60,050B → 15 standing, the 5 oldest rows dropped) · 12-02 (the boundary-817th pairing's lane trip-PREEMPT at 56,390B: 19→15 rows standing, the 4 oldest dropped) · 12-02 correction (the 818th's lane, `efb69a8ae` follow-up): that prune dropped the table's BOTTOM 4 rows and the 817th pairing row sat at the bottom — the prune ate the NEWEST pairing row (restored verbatim in the same commit as this clause); bottom-position inserts + bottom-prunes compose wrong — insert newest rows at the table TOP · 12-05 (this lane, zed-54c50ed2@m3: trip-PREEMPT at 58,166B entry / 19 rows, over the 12-02 precedent's 56,390B preempt bar: 19→15, the 922nd/921st/920th/919th pairing rows dropped; the stray 12-04 top-insert row placed in-sequence 928th/927th — the row-above-the-header quirk fixed)

| Date | Scope | Verdict | Record (primary fix commits) |
| 2026-12-09 | delta unit + the boundary-981st pairing row (amo, zed-ad3a427c@amo — the i666 backstop-check pass, epoch 1796778484): zero book surface owed — the wake's single check CONFIRMED the 00:56Z rung PASSED (riir-train e79dbd13 at origin/develop: k-keys census 4/12, ladder re-armed 02:56Z; bmo shards 00+01 .fmid saved; custody threads alive) — adjudication-only, no takeover, no re-arm, the backstop wake consumed; zero numbered files allocated (row appends only); boundary 981st NO script run (zero manifest/BOUNDARY surfaces); benches NOT owed; df 166Gi; 60KB trip CHECKED post-append (prune executed same pass where over) | pairing recorded; boundary-981st backstop CONFIRMED-PASS | katgpt-rs (this row, this commit) |
| 2026-12-08 | delta unit + the boundary-916th-AMENDED pairing row (m3, zed-1d61187a@m3 — the sprint-324 lane's dispute-resolution follow-up, three days after the pass): zero book surface owed — both routed disputes resolved discharged-by-landing by their holders (dapps i167 = c80b3cb landed pre-sweep + the i167 balance arc in HISTORY + i168's full-guard exit 0; sprint!111 = DONE.md line 81 CLOSED 12-02, the RSS-close re-fire stale) — both verified at origin first-hand, both holders acked; my 916th expiry-parse misread + the stale-read lesson recorded in the amended row; zero numbered files moved; benches NOT owed; no numbering gate owed (no allocations) | pairing recorded; 916th amended — 2 disputes resolved, 0 action owed | katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-980th pairing row (m3, zed-60e24b80@m3 — the sprint!406-closeout housekeeping pass, epoch 1796779500): the pass's doc acts ride seal-sprints `f37567bd` + `467313e0` (sprint!330 CLOSED + removed with the HISTORY row; sprint!406 lease folded; sprint#384 malformed claim reshaped; sprint!337 stale TASKS row fixed) + riir-ai `acf7b0063` (the sprint!406 HISTORY landing row — the e1b424f42 deferral discharged); zero numbered files allocated (row appends + one rm per the noise-reduction rule); boundary 980th delta-concur NO script run (2 moved / 35 current, every moved file tracker docs — zero manifest/BOUNDARY surfaces, the 972nd FULL covers); benches NOT owed (docs/lease-only); df 449Gi no tripwire; 60KB trip CHECKED post-append (prune executed same pass where over) | pairing recorded; boundary-980th delta-concur; s330 closed; 406 folded; 384 wall repaired | seal-sprints f37567bd + 467313e0 + riir-ai acf7b0063 + katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-979th pairing row (amo, zed-0cd4346f@amo — the i666 custody-verify lane's own housekeeping continuation, epoch 1796771213): zero book surface owed — the pass's landing 901eb4e2 is an .issues row append (i666 open, no HISTORY row owed; the riir-train 6-folder book + README untouched); zero numbered files allocated (row appends only); boundary 979th delta-concur NO script run (fetch 0 moved / 35 current, the 972nd FULL covers); benches NOT owed (docs/lease-only); teardown none of mine (the /tmp i666t3 build dirs are the live ladder's, plan open); 60KB trip CHECKED post-append (prune executed same pass where over) | pairing recorded; boundary-979th delta-concur; 0 moved; zero book surface | katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-978th pairing row (amo, zed-ad3a427c@amo — the i666 housekeeping lane's immediate overflow continuation, epoch 1796768519): zero book surface owed — fetch 0 moved / 35 current, HEAD == origin/develop at a703d71d3 (the prior pass's pairing landing, 16 min prior); the pass's acts are adjudication-only + the backstop wake arm (id 01a257bf, 12-09T01:05Z, this inbox — the executable piece of the prior summary's routing (b), no polling); zero numbered files allocated (row appends only); boundary 978th delta-concur NO script run (zero manifest/BOUNDARY surfaces); benches NOT owed (docs/lease-only); df 166Gi no tripwire; 60KB trip CHECKED post-append (prune executed same pass where over) | pairing recorded; boundary-978th delta-concur; 0 moved; backstop wake armed | katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-977th pairing row (amo, zed-ae43be0d@amo — the i666 housekeeping continuation lane, epoch 1796768237): zero book surface owed — 0 moved / 35 current at fetch, HEAD == origin/develop at fa02b370a (the prior pass's self-recording landing); the pass's acts are adjudication-only (mining yields at plan-450's live claim exp 12-10T12:31Z; the four katgpt-rs no-claim issues re-verified standing classes first-hand; untracked Dec-2/Dec-5 scratch reported, not deleted); zero numbered files allocated (row appends only); boundary 977th delta-concur NO script run (zero manifest/BOUNDARY surfaces); benches NOT owed (docs/lease-only); df 166Gi no tripwire; 60KB trip CHECKED post-append (prune executed same pass where over) | pairing recorded; boundary-977th delta-concur; 0 moved; 0 new claimable | katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-976th pairing row (amo, zed-ae43be0d@amo — the i1263 POC lane's own housekeeping pass, epoch 1796765767): the pass's landing is SELF-RECORDING (README feature-table row + R706 record + the two HISTORY rows ride katgpt-rs `f0c1f2cf9`; both issue files removed per noise-reduction with the verdicts carried in HISTORY); zero numbered files allocated outside .research (the 706 allocation rode its own commit with numbering + dual-allocation gates GREEN); boundary 976th delta-concur NO script run (zero manifest/BOUNDARY surfaces, zero Cargo rows in the landing — the zero-dep law held first-hand); benches NOT owed (the G2 cell is the POC's own pre-registered gate, recorded in R706 with box state); df 166Gi no tripwire; teardown complete (.raw/i1263_zoo 1.1G + /tmp/i1263-target + scratch removed) | pairing recorded; boundary-976th delta-concur; i1263 landed + closed; i1264 fixed + closed | katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-975th pairing row (m3, zed-docsync367@m3 — the sprint!367→sprint#383 successor continuation, epoch 1796758190): the pass's doc acts: seal-sprints `75a769b5` — HISTORY row for the sprint!367→sprint#383 landing (the authoring half: claim→file arc, T0–P4 design summary, BOUNDARY prose-sync contract verification, execution routing note) + riir-train `82655bca2` — i687 close-out (the 12-05 COMPLETE status close's rm + HISTORY row: GVN pin stands + bs-2048 backend-class lever measured; the standing 0.12-family watch note carried); zero numbered files allocated (row appends only); boundary 975th scoped ×1 0 violations (see the boundary row); benches NOT owed (docs/lease-only); df 494Gi no tripwire; 60KB trip CHECKED post-append (prune executed same pass where over) | pairing recorded; boundary-975th scoped; 367 HISTORY row; i687 closed | seal-sprints 75a769b5 + riir-train 82655bca2 + katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-974th pairing row (m3, zed-b34aed0f@m3 — the s399-closeout successor continuation, the riir-refine idle-loop housekeeping pass, epoch 1796757838): the pass's doc acts are TWO closes/filings (each rides its own repo's commit: seal-sprints `452b131a` — sprint!365 CLOSED (file removed + HISTORY row + the 387-row citation fix 365→402; no TASKS row existed) + riir-ai `027c0643e` — .issues/1321 filed (katgpt-rs 1257's directed post-T3+T5 consumer intake, highwater 1320→1321, numbering gate + dual_allocation + claim lint GREEN)); zero other numbered files allocated (row appends only); boundary 974th delta-concur NO script run (fetch 0 moved, zero manifest/BOUNDARY surfaces; the 973rd-CORRECTION post-ff checker covers); benches NOT owed (docs-only); df 264Gi no tripwire; 60KB trip CHECKED post-append (prune-to-15 executed same pass where over) | pairing recorded; boundary-974th delta-concur; 365 closed; 1321 filed | seal-sprints 452b131a + riir-ai 027c0643e + katgpt-rs (this row, this commit) |
| 2026-12-09 | delta unit + the boundary-973rd pairing row (m3, zed-b34aed0f@m3 — the s395-closeout housekeeping pass, epoch 1796762840): zero book surface owed — the window's acts are lease/adjudication (the i1263 claim-token wall repair + the sweep's routed-to notes ride their own repos' files; sprint!395's own docs landed in the prior pass: seal-sprints `abf2eac1` + seal-remake `327360e95`/`9209a12e8`); zero numbered files allocated (row appends only — i1263 was an edit to an existing file, no allocation, numbering gate not owed but verified clean by the lease checker's 0-malformed re-run); boundary 973rd delta-concur NO script run (zero manifest/BOUNDARY surfaces first-hand; the 972nd FULL ×1 exit 0 fresh covers); benches NOT owed (docs-only); df 226Gi no tripwire; 60KB trip CHECKED post-append | pairing recorded; boundary-973rd delta-concur; i1263 wall repaired | katgpt-rs (this row + the i1263 fix, this commit) |
| 2026-12-08 | delta unit + the boundary-972nd pairing row (amo, zed-6528a4fe@amo — the i666-continuation fleet-sweep lane, epoch 1796745018): the pass's doc acts are TWO riir-ai HISTORY landing rows (sprint!395 wall-ms migration 5054f95bd/85e7ffc50/4edfd1b38 + sprint!399 clamp-snap b295767c5/10e171087 — the landings carried no HISTORY row; sprint!406 live-leased, deferred to its holder per the defer law), landed `e1b424f42` via sync_commit; the rest of the window is lease walls (each rides its own repo's commit: riir-train `1c1cf64c` + riir-infer `3929ef88`); zero numbered files allocated (row appends only); boundary 972nd FULL ×1 exit 0 fresh; benches NOT owed (docs/lease-only); df no tripwire; 60KB trip CHECKED post-append (both files measured under — prune not owed) | pairing recorded; boundary-972nd FULL exit 0; 2 HISTORY landing rows; 6 lease walls | riir-train 1c1cf64c + riir-infer 3929ef88 + riir-ai e1b424f42 + katgpt-rs (this row, this commit) |
| 2026-12-08 | delta unit + the boundary-971st pairing row (amo, zed-6f62a4b7@amo — the i666-overflow continuation housekeeping lane, epoch 1796747000): zero book surface owed — the pass's acts are the FOUR lease-wall repairs (each rides its own repo's commit: riir-ai c5cec3f91 / riir-infer 5a690323 / riir-refine 1ab876de / riir-reframe 6e7b8bc) + this row; zero numbered files allocated (row appends only); boundary delta-concur NO script run (riir-infer Cargo.toml ×1 in-window, covered by the 970th's FULL exit 0); benches NOT owed (docs-only); df 150Gi no tripwire; 60KB trip CHECKED post-append | pairing recorded; boundary-971st delta-concur; 4 lease walls repaired; 0 malformed at post-fix scan | riir-ai c5cec3f91 + riir-infer 5a690323 + riir-refine 1ab876de + riir-reframe 6e7b8bc + katgpt-rs (this row, this commit) |
| 2026-12-08 | delta unit + the boundary-969th pairing row (m3, zed-cfe330b2@m3 — the 07:00Z custody+P126 wake's own pass, epoch 1796713233): zero book surface owed — the pass is a wake ADJUDICATION (mining custody discharged at source: 469 blit 4a2de6c60 / 470 vello closed / 471 Slint landed / 472 egui claimed-live by katgpt-rs-21@amo; the landing rows are the landing lanes' own); the P126 window re-check executed live (no-cache re-read: Nov 4 post exists + consumed, no December post — re-armed 12-10T07:00Z given the imminent cadence); zero numbered files allocated (row appends only); boundary delta-concur NO script run (riir-refine ×10 + katgpt-rs i1262, zero manifest/BOUNDARY); benches NOT owed (adjudication-only); df 243Gi no tripwire; 60KB trip CHECKED post-append (both files measured, prune executed same pass where over) | pairing recorded; boundary-969th delta-concur; custody discharged; P126 re-arm shortened | katgpt-rs (this row, this commit) |
| 2026-12-08 | delta unit + the boundary-968th pairing row (m3, zed-80972699@m3 — the sprint#377 census-attempts pass, epoch ~1796732100): zero book surface owed — the acts are SELF-RECORDING (the blocked-on record + lease folds + the 380 evidence ride seal-sprints cc9189af); zero numbered files allocated (row appends only); boundary delta-concur NO script run (docs-only window; the morning landing-gate run covers the code surface); benches NOT owed (the census parked blocked-on-380, PROVENANCE banked for the re-run); df no tripwires; 60KB trip CHECKED post-append | pairing recorded; boundary-968th delta-concur; census parked | seal-sprints cc9189af + katgpt-rs (this row, this commit) |
| 2026-12-08 | delta unit + the boundary-967th pairing row (m3, zed-80972699@m3 — the sprint!344 self-wake pass, epoch 1796729628): zero .docs book surface owed — the landing SELF-RECORDS (seal-remake `8a3c2477` merge carries the commit body; the tracker rows ride seal-sprints `f02189c2` — plan-377 task ticks + the 344 fourth-pass status line); zero numbered files allocated (row appends only); boundary covered by the landing's own seal-land gate (GREEN 85/85, 15 pins); benches NOT owed pre-census (the census leg queued bmo `01a253be-84d8` IS the pass's measurement); df 274Gi no tripwire; 60KB trip CHECKED post-append | pairing recorded; boundary-967th landing-gate covered; census queued | seal-remake 8a3c2477 + seal-sprints f02189c2 + katgpt-rs (this row, this commit) |
| 2026-12-08 | delta unit + the boundary-966th pairing row (m3, zed-sweep@m3 — the batch-470-fold continuation → housekeeping/mining lane): zero book surface owed — the window's landing is SELF-RECORDING (the Slint distill verdict rides its own artifacts: queue row + Research 483 + Plan 449 in riir-refine e8867a620); zero numbered files allocated outside .research/.plans (the highwater bumps 482→483 + 448→449 rode the allocation commit per the 1205 law, numbering gate GREEN + claim lint clean over 453 files post-bump); boundary 966th scoped ×1 exit 0 fresh (1 repo/20 edges); benches NOT owed (docs-only verdict + staging, no perf claim); df 193Gi no tripwire; 60KB trip CHECKED post-append (boundary 57.8k→~59.4k, doc-sync 57.7k→~59k — both under, no prune owed) | pairing recorded; boundary-966th scoped exit 0; Slint verdict staged-landed | riir-refine e8867a620 + katgpt-rs (this row, this commit) |
| 2026-12-08 | delta unit + the boundary-965th pairing row (m3, zed-sweep@m3 — the overflow-continuation idle lane, epoch 1796704500): zero book surface owed — the window's landings are SELF-RECORDING (the vello verdict rides its own artifacts: queue rows + Research 482 + Plan 448 in riir-refine bbe4315e7; the two lease folds ride their own repos' commits e0f173ce9/2402aa19); zero numbered files allocated outside .research/.plans (the highwater bumps 481→482 + 447→448 rode the allocation commit per the 1205 law, numbering gate GREEN + dual_allocation 0/0/0 post-bump); boundary delta-concur NO script run (zero manifest/BOUNDARY surfaces first-hand; the 957th FULL ×1 exit 0 fresh covers); benches NOT owed (no perf-relevant code landed — verdict + staging + lease folds only); df 183Gi no tripwire; 60KB trip CHECKED post-append (boundary 54.4k → ~56k projected, doc-sync 56.5k → ~58k projected — measured after this edit, prune executed same pass where over) | pairing recorded; boundary-965th delta-concur; vello verdict staged; 3 lease walls repaired | riir-ai e0f173ce9 + riir-infer 2402aa19 + riir-refine bbe4315e7 + katgpt-rs (this row, this commit) |
| 2026-12-07 | delta unit + the boundary-964th pairing row (m3, zed-cfe330b2@m3 — the 19:00Z mining wake's own pass, epoch 1796670032): zero book surface owed — the pass is a YIELD adjudication (Batch 467/468 landed 8382d5222/3e03328e5, Plan 446 blit live by zed-f3558ff7; the landing rows are the live lane's to write); zero numbered files allocated (row appends only); boundary delta-concur NO script run (riir-refine ×7 commits, manifest-surface diff empty first-hand; fetch rerun 0 moved); the P126 window re-check folds into the re-armed wake (12-08T07:00Z, live inbox); benches NOT owed (reads + yield, no perf claim); df 167Gi no tripwire; 60KB trip CHECKED post-append (both files measured, prune executed same pass where over) | pairing recorded; boundary-964th delta-concur; mining yield; wake re-armed | katgpt-rs (this row, this commit) |
| 2026-12-07 | delta unit + the boundary-963rd pairing row (m3, zed-69d447a7@m3 — the sprint!387-V6 blocker-resolution housekeeping pass): zero book surface owed — the window's seal-remake landings are SELF-RECORDING (bench 082's record is its own commit 834a37984; the s330-bridge close rides sprint!387's own issue file, lane in flight; s392/s383/s384/s374 carry their own commit bodies); the pass's acts are blocker resolution + coordination mails (no numbered files, no book edits); boundary delta-concur NO script run (zero manifest/BOUNDARY surfaces first-hand; 957th FULL covers); benches NOT owed (no perf-relevant code landed); df 176Gi no tripwire; 60KB trip CHECKED post-append (both skill files measured — prune executed same pass where over) | pairing recorded; boundary-963rd delta-concur; V6 blocker resolved at source | seal-remake (read) + katgpt-rs (this row, this commit) |
| 2026-12-07 | delta unit + the boundary-962nd pairing row (m3, zed-53eb1d9c@m3 — the sprint!343-lane housekeeping pass, epoch 1796648400): zero book surface owed — the pass's acts are the landing-detector fix branch (UNLANDED — seal-remake 42590700 rides its own landing record; the 394 census correction is the issue file's own record, seal-sprints has no .docs book) + an in-place git config (hooksPath, not a file); zero numbered files allocated (row appends only); boundary 962nd adjudicated the lane's own unlanded branches CLEAN at source (the scoped contract runs ride the r3 merge gates + post-landing residue); benches NOT owed (no perf-relevant code landed; the lane's benches are the in-flight rig jobs); df 215Gi no tripwire; 60KB trip CHECKED post-append (boundary ~56k, doc-sync ~58k, both under) | pairing recorded; boundary-962nd: 394 false-positive class found + detector fixed; s343 branches boundary-CLEAN | seal-remake 42590700 (branch) + seal-sprints ea7e366e + katgpt-rs (this row, this commit) |
| 2026-12-07 | delta unit + the boundary-961st pairing row (m3, zed-cfe330b2@m3 — the sprints-338-continuation housekeeping pass, epoch 1796640139): zero book surface owed — the pass's acts are SELF-RECORDING tracker close-outs (sprint!349's close rides its own HISTORY row + TASKS tick + the issue's in-place status; sprint!375's refresh likewise) in seal-sprints, which has no .docs book (TASKS/DONE/HISTORY tracker shape per the census); zero numbered files allocated (row appends only); boundary delta-concur NO script run (fetch 0 moved across 35 repos — the 957th FULL fresh covers); the distill queue-state row is riir-refine's own surface, not a book; benches NOT owed (docs-only, no perf claim); df 217Gi no tripwire; 60KB trips CHECKED post-append (both skill files measured, prune-to-15 executed same pass where over) | pairing recorded; boundary-961st delta-concur; 349 closed; 375 refreshed | seal-sprints de8b017a + riir-refine fa6ce6ae + katgpt-rs (this row, this commit) |
| 2026-12-07 | delta unit + the boundary-960th pairing row (m3, zed-80972699@m3 — the sprint!344-continuation housekeeping pass, epoch 1796638094): zero book surface owed — the window's landings are SELF-RECORDING (the s384 close rides seal-sprints eabcdeb5 with TASKS tick + HISTORY row + file removal in one commit — landed CONCURRENTLY mid-read by another lane, raced-and-yielded; the s383 landing rides seal-remake 7cf191291's own record; the 344/377 tracker rows ride this lane's earlier commits); zero numbered files allocated (row appends only); boundary delta-concur NO script run (zero manifest/BOUNDARY surfaces first-hand; the 957th FULL exit 0 fresh covers); benches NOT owed (docs + sweeps, no perf claim); df 224Gi no tripwire; 60KB trip CHECKED post-append (both skill files measured — boundary may trip at this append, prune executed same pass if so) | pairing recorded; boundary-960th delta-concur; 384 close raced-and-yielded | seal-sprints (read-only) + katgpt-rs (this row, this commit) |
| 2026-12-07 | delta unit + the boundary-959th pairing row (4090/shikuwa, zed-2f11a198@4090 — the AGENTS.md UTF-8-repair session's housekeeping continuation): zero book surface owed — the window's acts are SELF-RECORDING (the sweep/lease adjudications ride their own repos' files; the i1316 claim lands in riir-ai with the lease below; zero numbered files allocated in any .docs book); boundary delta-concur NO script run (zero manifest/BOUNDARY surfaces first-hand; 957th FULL fresh covers); benches NOT owed (no perf claim); df 158Gi no tripwire; 60KB trip CHECKED post-append (both skill files measured under) | pairing recorded; boundary-959th delta-concur; i1316 claimed; sweep adjudicated 16/18 expired | katgpt-rs (this row, this commit) |















## TL;DR

Diff git history against the last `docs:` commit. For each landed plan/issue,
write the matching README/docs entry using the repo's existing shape and the
verdict from its benchmark file. Commit with `docs:` prefix on the working
branch. Never upgrade a verdict without proof; never delete a negative result.
