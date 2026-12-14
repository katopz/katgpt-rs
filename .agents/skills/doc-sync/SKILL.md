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
New rows append ONE compact line each (hashes + one phrase — never narratives; the 09-05 and 09-11 compactions both followed regressions to full narratives). **Maintenance rule: whenever this file exceeds 60KB, prune the run log to the newest 15 rows** (checked at any full-gate run); every removed row is recoverable via `git log -S '<date>' -- <this file>`. Prune events: 09-21 · 09-23 · 09-28 · 10-12 · 10-26 (two lanes) · 10-30 · 11-12 (25→15, 62,051→57,511B, trip) · 11-13 (trip-preempt) · 11-15 ×3 (trip-preempts; the 11-15 census-unit run also disk-clean ASSESSED list-only — /private/tmp ~126Gi of >48h per-plan target gates DELETION OWES OWNER APPROVAL) · 11-15 ×2 more (the census-unit row and this row; 14 rows standing) · 11-16 ×3 (the sdk055 row's trip + two more trip-preempts; 15 rows standing) · 11-17 (the boundary-494 pairing row; 15 rows standing) · 11-20 (m3 delta lane: trip TRIED at 60,694B; the prune-to-15 lever EMPTY — 13 rows standing, 14 after the append) · 11-20 again (the SAME lane's body compaction + census drift fixes, DISCHARGED: 62,101→53,304B — the census table compacted to shape facts with provenance moved to git history, and the drift fixes landed with it: riir-dao + seal-std shapes corrected to flat numbered FILES (disk had `.docs/001_*.md` each), 4 missing workspace rows added (riir-ledger README-only / zed flat 001–018+033–038 / riir-grams no-.docs / seal-sprints no-.docs), mmorpg-remaster + jup-tool retirement flags added per katgpt-rs AGENTS.md, the stale riir-train `main` branch lines in Step 4 + Step 6 corrected to the table's develop row) · 11-25 (the auto-prompt continuation lane: trip at 60,063B; 22→15, + this append = 16 standing) · 11-25 again (the 602nd pairing's trip: 60,188B entry; 18→15 rows standing) · 11-26 (this lane: trip at 59,765B entry; 19 rows + this = 20, prune-to-15 → 15 standing, the 627/626/625/634/622 pairing rows dropped) · 11-27 (this lane: trip at 59,249B entry; 17 rows + this = 18, prune-to-15 → 15 standing, the 640/642/643 pairing rows dropped) · 11-28 (this lane: trip at the post-append measure; 15+this=16 → prune-to-15, the boundary-664 pairing row dropped) · 11-30 (the boundary-783rd pairing's append tripped at 60,050B → 15 standing, the 5 oldest rows dropped) · 12-02 (the boundary-817th pairing's lane trip-PREEMPT at 56,390B: 19→15 rows standing, the 4 oldest dropped) · 12-02 correction (`efb69a8ae`): a bottom-prune ate the NEWEST pairing row (restored verbatim same commit); bottom inserts + bottom prunes compose wrong — insert newest rows at the table TOP · 12-05 (this lane, zed-54c50ed2@m3: trip-PREEMPT at 58,166B entry / 19 rows, over the 12-02 precedent's 56,390B preempt bar: 19→15, the 922nd/921st/920th/919th pairing rows dropped; the stray 12-04 top-insert row placed in-sequence 928th/927th — the row-above-the-header quirk fixed) · 12-09 (the 981st's post-append trip: 23 rows / 61,412B — the 979th+980th+916th-AMENDED pairing rows stacked it past 60KB between lane checks; 15 standing, the bottom 8 dropped incl. the 964th–959th run; recoverable via git log -S) · 12-11 (the boundary-1027th pairing's append tripped > the 12-05 bar 58,166B at 58,627B entry → the 1006th then 1010th bottom pairing rows dropped by prefix, 11 standing; git log -S recovers) · 12-11 (the boundary-1030th pairing's pass: entry 59,040B > the 12-05 bar, prune-to-15 lever EMPTY at 13 rows → BODY COMPACTION executed, the 13 standing run-log rows compacted to one-line form + this append, git log -S recovers) · 12-11 (the boundary-1037th pairing's lane: preempt-prune at 21 rows incl. append → 15 standing, the bottom 6 [the 1022nd/1021st/1020th/1019th/1012th/1011th pairing rows] dropped; git log -S recovers) · 12-11 (the boundary-1044th pairing's lane: 17 rows incl. append → 16 standing, the bottom pairing row dropped; git log -S recovers) · 12-11 (this lane, zed-c1e98160@m3: the T8-gate re-derivation + seal-std HISTORY catch-up's append preempt-pruned at the 1030th-pass bar — 18 rows incl. append → 15 standing, the 1033rd/1032nd/1031st bottom pairing rows dropped; 57,725B standing; git log -S recovers) · 12-11 (this lane, zed-e30ffb47@m3: post-append over the 12-05 58,166B bar at 16 rows incl. append → the bottom 1035th pairing row dropped, 15 standing; git log -S recovers) · 12-12 (the boundary-1073rd pairing lane: 17 rows incl. append → 15 standing, the 1055th+1054th bottom pairing rows dropped; git log -S recovers) · 12-12 (the boundary-1081st pairing lane: 17 rows incl. append at 60,499B → 15 standing, the bottom 1063rd+1062nd pairing rows dropped; git log -S recovers) · 12-13 (this lane, zed-7767b935@m3: post-append over the 12-05 58,166B bar at 16 rows incl. append → the bottom 1067th pairing row dropped, 15 standing; git log -S recovers)

| Date | Scope | Verdict | Record (primary fix commits) |
|---|---|---|---|
| 2026-12-14 | doc-sync sweep lane (amo, zed-fleet-docsync@amo, epoch 1797233692): 14-repo last-commit-vs-HISTORY drift census → 3 repos fixed + 1 path repair; reflex plan-015 COMPLETE row + the stale "pilot T7 pending" AGENTS line + the phantom `.plans/derived_recipes.json` path fixed to `.benchmarks/209_derived_pilot/recipes.json` (the semantic-drift lane caught it on the fresh row — reflex `4729569` + `f7aaefc`); kat 12-10..11 landed-halves row (net-intent mainnet classification + genesis_auth_v2, the Plan-063 S5 `provider_unsupported`/browser-open half, the sprint#464 T8 prelease release wire — `3988977`); mmorpg-examples 12-09..14 substrate re-sync row (wave-seam drop, assets_dir anchor, the i1192 produce-rename test unbreak — `ef2b2ba`); DEFERRED to live holders: i138 reflex row (riir-rethink@amo claim to 12-16), plan-517 T5 tally + dao 517 pin (zed-51c7cdb5@amo claim to 12-15); instinct/reflexer/refab/shader = style-only or no drift, skipped per the trivial-commit anti-pattern; i932-mirror adjudicated KEEP (the sb-exclusivity law's named amo verification venue, active through today's r11/r12); kat numbering gate honest exit-2 (the designed empty-walk refusal — 0 allocator-serial files per its own floors row); reflex numbering gate PASS (154 files, claim lint clean) | 4 commits pushed; 1 stale claim found + fixed | riir-reflex 4729569 + f7aaefc + riir-kat 3988977 + riir-mmorpg-examples ef2b2ba + katgpt-rs (this row, this commit) |
| 2026-12-14 | delta unit + the boundary-1104th pairing row (amo, zed-bf77afc8@amo — the i727 custody backstop successor's housekeeping pass, epoch 1797231338): zero .docs book surface owed — katgpt-rs baseline = the 1103rd pairing commit ef51e66a6 (HEAD == origin, nothing landed after); the pass's acts self-record (riir-infer i1243 re-claim + handover + booking-spec rows 3eadb889/90a0c1cb) + the boundary-1104th FULL run (exit 0, 36/565) + the ×16-pool lease sweep (i1243 re-claimed under this pass's lease; seal ×4 lapses lapsed-not-dead, m3 live cluster); zero numbered files allocated in .docs anywhere; numbering gate katgpt-rs PASS (1756 files, claim lint clean 527); mining NOT owed (Plan 498 live); benches NOT owed (docs-only); census 2-active-excl-self < cap 3; trip CHECKED post-append | pairing recorded; 0 book surface owed | riir-infer 90a0c1cb + katgpt-rs (this row, this commit) |
| 2026-12-14 | delta unit + the boundary-1103rd pairing row (amo, zed-3ed34f39@amo — the i727 custody-lane overflow successor's housekeeping pass, epoch 1797223418): the pass's book surface = its OWN batch's count-web one-landing (riir-refine B521 / Plan 497 landed `0de4ed49` post-rebase: AGENTS ×2 + README ×2 + .docs/11_domains kernel_opt+rust_perf heads + health_views 2271 + pins_manifest 1226/670 — corpus batches self-record per the count-web law, never a separate .docs entry) + ONE repair set: .plans/497 kept ITS number (the sibling dunno lane's 05:2xZ allocation lost the first-allocation race and self-renumbered 497→498 at `337fe225` — my 04:45Z claim e09f30ed was the arbiter's winner; the rebase was clean, zero citation moves owed on my side) + .benchmarks/.highwater 187→188 bump (the i274 allocation f9778da8 landed without its bump) + issue 286 (tensorfold license mislabels, the verdict condition) + the .issues/286/.highwater bump; the pass's sweeps = numbering gate riir-refine PASS post-repair (1221 files, 12 collisions ≤ ratchet 12, claim lint clean over 501) + ×pools lease sweep CANONICAL (riir-refine 2 live / 0 expired — 241 + 481 foreign); zero numbered .docs files allocated anywhere; mining = the batch itself (one-batch law executed — B521 the queue head, B519/B520 landed this morning by the m3 lanes); benches NOT owed (suggestion-only corpus delta, no GOAT cells asserted); boundary-1103rd scoped exit 0 recorded in the sibling row; df 146Gi no tripwire; trip PREEMPT-PRUNED post-append (16 rows incl. append over the 58,166B bar → the bottom pairing row dropped, 15 standing; git log -S recovers) | pairing recorded; B521 count web = the book surface; 497 first-allocation held; 188 + ratchet repairs | riir-refine 0de4ed49 + katgpt-rs (this row, this commit) |
| 2026-12-14 | delta unit + the boundary-1102nd pairing row (m3, zed-4cb9d32d@m3 — the i218 poller-termination successor's housekeeping pass, epoch 1797210664): ONE queue-state repair owed and landed — the riir-refine mining snapshot's B518 LANDED row moved to the queue-state TOP (it sat at line 3559 inside the bottom addendum region, invisible to a top-reading B519 lane; newest-first invariant per the 12-02 bottom-insert correction) + the discharged 12-13d delta-sweep staging claim folded to Lease closed (its pool landed as Batch 518 / Plan 494 `ee4867fc5`, expiry 12-15T22:22Z never reached; `02225f5bb` pushed, lint clean); the riir-refine .docs book otherwise zero-owed first-hand (baseline = B518's own count-web landing `ee4867fc5`; only the i218 issue-file commit after); the pass's sweeps = numbering gate riir-refine PASS (1216 files, claim lint clean over 498) + the ×20-repo lease sweep CANONICAL fetch-fresh (51 live / 0 expired / 0 malformed / 0 embedded / 0 placeholder — train 17, seal-sprints 18, infer 7, refine 3, all foreign-accounted; refine 278 expires 06:00Z today, the next sweep adjudicates if lapsed); 0 fresh claimable box-actionable (the refine pool adjudicated at source: 218 external-waiting stand-down, 222/232/256 data-gated, 242 owner-credential, 278 lease-held; the wider pools per the 1099th/1100th/1101st source adjudications — the only landing since was this pass's docs commit); mining NOT owed (B519 sibling-owned per the 1100th/1101st — the handoff lane idle on m3, the amo lane live; the queue top now reads the landing state honestly for it); benches NOT owed (docs-only since B518, corpus-only per its own B368-class disclosure); boundary-guard sibling-owned (the 1101st full run exit 0, 36/563, recorded); df 108Gi no tripwire; census 3-active-incl-self at cap 3 (2 excl. self); trip PREEMPT-PRUNED post-append (16 rows incl. append over the 58,166B bar → the bottom de0b26af pairing row dropped, 15 standing; git log -S recovers) | pairing recorded; queue-state repair landed 02225f5bb; 0 book surface otherwise owed | riir-refine 02225f5bb + katgpt-rs (this row, this commit) |
| 2026-12-14 | delta unit + the boundary-1101st pairing row (m3, zed-820c01f2@m3 — the riir-refine idle-loop overflow successor's housekeeping pass, epoch 1797210140): zero .docs book surface owed — the delta repos since the 12-13 sweep lane ALL self-record at source (riir-ai drain_deadline PROMOTED row in AGENTS.md §riir-net [promotion commit 7f8ee2020's own surface]; seal-remake SEAL_SAND sprint!024 in the AGENTS kill-switch line; riir-infer bytepatch crate row in the AGENTS workspace layout [crate 11ed3a3d]; riir-music plan-001 COMPLETE status row [T2b open owner-gated, named]; riir-reframe plan 011 + BOUNDARY metal row landed with the work [in-flight, the speculative-docs anti-pattern]; sdk riir-hunt-reach zone_reach_probe = the sprint!485 falsifier instrument self-recording in seal-sprints; dapps i464/plan-517 in-flight; mmorpg-examples + reframe mechanical lint fixes); the pass's acts = the boundary-1101st FULL run (exit 0 first-hand, 36 repos / 563 edges — the 562→563 delta = the train→bytepatch wsdep edge, post-1097th) + the DUAL-1100th renumber adjudication (amo 6dccd4588 first allocation wins, mine renumbered 1101st) + these rows; zero numbered files allocated in .docs anywhere; mining NOT owed (B519 sibling-owned per the 1100th); benches NOT owed (docs-only); df 108Gi no tripwire; trip PREEMPT-PRUNED post-append (17 rows incl. append over the 58,166B bar → the bottom 7767b935 sweep-lane + 1081st pairing rows dropped, 15 standing; git log -S recovers) | pairing recorded; boundary-1101st full exit 0 (36/563); dual-1100th adjudicated; 0 book surface owed | katgpt-rs (this row, this commit) |
| 2026-12-14 | delta unit + the boundary-1100th pairing row (amo, zed-9ac30016@amo — the i727 wake-chain custody continuation successor's housekeeping pass, epoch 1797209410): zero .docs book surface owed — the pass's acts self-record (the 00:36Z poll fold 12d82e5dc in riir-train plan 734; the sibling i745 claim-commit push 28f0f6bf0 — was UNPUSHED on the shared clone, pushed so the claim arbitrates; wake custody link-45 01a271f7 verified on the successor inbox zed-9ac30016, original-owner zed-b3c4a539 reads no mail — no re-arm) + the boundary-1100th scoped re-run (exit 0 clean, 1 repo / 33 edges — the 744 close left no rot) + the ×15-pool sweep (0 expired / 0 malformed; boss counts adjudicated gated at source — train rig-bound recipe class, ai 643 device-window + 652 executed + 654 owner-orderable, react 007 live-lane-routed, rethink 008 PARK, dapps/chain owner-credential, seal-* skip-per-box-posture); zero numbered files allocated in .docs anywhere; mining NOT owed (B519 sibling-owned, the live mining lane zed-023fa6f5 generating); benches NOT owed (docs + census, zero perf code; amo managed exclusive running); df not re-read this pass (103Gi at the 00:27Z prior); trip PRUNED post-append (16 rows incl. append over the 58,166B bar → the bottom 1080th pairing row dropped, 15 standing; git log -S recovers) | pairing recorded; boundary-1100th exit 0 clean; i745 claim pushed; 0 fresh claimable | riir-train 12d82e5dc + 28f0f6bf0(push) + katgpt-rs (this row, this commit) |
| 2026-12-14 | delta unit + the boundary-1099th pairing row (amo, zed-54985430@amo — the riir-train 727 overflow successor's housekeeping pass, epoch 1797208066): zero .docs book surface owed — riir-train's landed surface since e1abc9272 is the sibling i742 lane's in-flight feat series (the speculative-docs anti-pattern) + the pass's own boundary filing (self-recording in .issues/744 + the BOUNDARY drift row); the pass's acts = the wake custody (link-44 01a271ed re-armed from the live inbox zed-54985430 per the dead-inbox third-subclass law, due 01:00Z, predecessor 01a271ea cancelled) + the boundary-1099th finding filed+routed (b0e7ed76d) + the highwater bump repair (e31e4d0b7) + the ×4-pool lease sweep CANONICAL first-hand (train 15 / infer 7 / ai 2 / rethink 1 all LIVE, 0 expired, 0 malformed; unclaimed pools adjudicated gated at source — train = the rig-bound 4090 recipe class, ai = owner/league-window/chained/deferred-trigger, infer = paused/window-gated/rig-bound/train-owned, rethink = 041 owner + 066 rides-train-705-live + 068 parked); mining NOT owed (B518 landed ee4867fc; the live sibling mining lane zed-01d5c91d owns the next claim, no double-claim); online search NOT owed (the one blocked lane is 4090 hardware, not web-unblockable); benches NOT owed (docs + boundary filing, zero perf code; amo not quiet — managed exclusive job running); numbering gate riir-train PASS ×2 (971 pre-bump, 972 post-bump, claim lint clean); df 103Gi no tripwire; trip CHECKED post-append | pairing recorded; boundary-1099th exit 0 loud; 744 filed+routed; 0 book surface owed | riir-train b0e7ed76d + e31e4d0b7 + katgpt-rs (this row, this commit) |
| 2026-12-13 | delta unit + the boundary-1098th pairing row (amo, boss-run housekeeping zed-7047b775@amo, epoch 1797260600): zero book surface owed — the pass's acts are the boss re-tier (two >2h bmo jobs demoted in place, no repo touch) + the read-only sweeps (×15 pools 0 expired / 0 fresh claimable; ~45-file delta all claimed-live/closed/self-gated, 0 box-actionable unowned) + these rows; zero numbered files allocated in .docs anywhere; mining one-batch law NOT re-derived this pass (sweep lane only, the 481 custody unverified-since-12-12 noted for the next mining lane); benches NOT owed (zero perf-relevant code); df 112Gi no tripwire; trip PRUNED post-append (17 rows → 15 standing, the bottom 2 dropped; git log -S recovers) | pairing recorded; boundary-1098th delta-concur; boss incident executed; 0 fresh claimable | katgpt-rs (this row, this commit) |
| 2026-12-13 | delta unit + the boundary-1097th pairing row (amo, zed-fb931fe7@amo — the boss-refired housekeeping continuation, epoch 1797191000): ONE book surface owed — riir-ai plan 640's stale "IN PROGRESS 2026-10-22" status corrected to LANDED (`f56da220b` merge on develop verified ancestor, 2e18a38f5); plan 617 re-read NOT stale (the IN PROGRESS line correctly carries its two deferred lanes + the discharged routing duty); the pass's other acts self-record (reframe b200216 lease fold, seal-sprints d5c25c3f stale-line fold); zero numbered files allocated in .docs anywhere; benches NOT owed (docs + lease hygiene); trip CHECKED post-append | pairing recorded; boundary-1097th delta; 640 status landed 2e18a38f5; 0 book surface otherwise owed | riir-ai 2e18a38f5 + riir-reframe b200216 + seal-sprints d5c25c3f + katgpt-rs (this row, this commit) |
| 2026-12-13 | delta unit + the boundary-1096th pairing row (amo, zed-d24ace33@amo — the Batch-509 mining lane's housekeeping pass, epoch 1797182603): book surface = the batch's OWN self-recording surfaces — the corpus count web IS the doc write (AGENTS §Role ×2 + README ×2 + .docs/11_domains rust_perf+sec, all landed in `a057f58f`); the .docs book otherwise untouched (corpus batches self-record in the domain docs per the count-web law, never a separate .docs/ entry); zero numbered .docs files allocated; numbering gate riir-refine PASS first-hand (1211 numbered files, claim lint clean over 494); the 232 re-census delta landed in-issue (3f6b6efb); mining = the batch itself (one-batch law executed); benches = the T8 cell routed bmo-exclusive, verdict pending | pairing recorded; boundary-1096th delta; count web = the doc surface; 0 book surface otherwise owed | riir-refine a057f58f..3f6b6efb + katgpt-rs (this row, this commit) |
| 2026-12-13 | delta unit + the boundary-1094th pairing row (amo, zed-53605c21@amo — the i1305 plan-643 overflow-successor's housekeeping pass, epoch 1797210000): zero .docs book surface owed — the lane's acts (router comparator bfba5183 + plan-643 re-entry row 2f214740 + research 058 e0036de1) self-record in plan 643/research 058; the .docs book untouched (in-flight plan, the speculative-docs anti-pattern); zero numbered files allocated in .docs anywhere; numbering gate riir-infer PASS first-hand (360 files, 0 duplicates, claim lint clean over 53); mining law concurs at source (B507 landed; the live sibling lane owns the 486 queue head); benches NOT owed (docs-only) | pairing recorded; boundary-1094th delta; 0 book surface owed | katgpt-rs (this row, this commit) |
| 2026-12-13 | delta unit + the boundary-1093rd pairing row (m3, zed-6aa637b6@m3 — the lease-cluster wake continuation successor's housekeeping pass, epoch 1797166931): zero .docs book surface owed — the pass's acts are the wake handover [stale 01a26f52 + 01a26f66 cancelled from the SUCCESSOR inbox zed-6aa637b6 first-hand — the predecessor-side 3× refusals were wrong-inbox calls, Zed re-pointed the wakes at handoff; fresh wake 01a26f7f armed 12-14T06:05Z from THIS live inbox via send_message deliver_at, verified sole scheduled item] + the fresh lease spot-checks [seal-sprints 26/0, katgpt-rs 1/0, riir-refine 6/0 — 0 expired; cluster lapses 14:10Z–18:49Z today + 06:00–07:00Z + 485 12:00Z 12-14 all covered by the wake] + these rows; zero numbered files allocated in .docs anywhere; the 1092nd census (4 min prior) covers the fresh-unclaimed sweep [0 fresh claimable]; mining one-batch law concurs at source (B507 plan 485 exp 12-15T10:38Z + 481 exp 19:00Z custody live); benches NOT owed (docs-only); df 101Gi no tripwire; trip PRUNED post-append (17 rows incl. append over the 58,166B bar → 15 standing, the bottom 1074th + 1079th pairing rows dropped; git log -S recovers) |
| 2026-12-13 | delta unit + the boundary-1092nd pairing row (m3, zed-ebee7640@m3 — the lease-cluster wake continuation's housekeeping pass, epoch 1797166596): zero .docs book surface owed — the pass's landings self-record in their files: riir-music e9b3872 [T2b scope verdict → plan 001 status row self-records; .docs/003 license wall read first-hand: it scopes DELIVERY-engine licenses, the teacher-checkpoint research-only scope is not its surface] + riir-reframe 8062229 [revenue DEFER row → issue 007 self-records]; the pass's acts = Protocol H sync sweep [katgpt-rs clean-behind ff-merged] + the ×15-pool lease sweep [0 expired / 0 malformed, 23 live lines] + the fresh-unclaimed census ALL adjudicated gated [0 fresh claimable; refine 222's T2 axis-c corrected first-hand: n = batch SIZE, not batch count] + the 1326 routing mail (01a26f7a → plan-734 custody zed-84089d0c@amo) + the wake custody verification [01a26f66 + dup 01a26f52 both in zed-ebee7640/later, due 12-14T06:05Z; scheduled --as takes the BARE inbox name]; zero numbered files allocated in .docs anywhere; numbering gates riir-refine + katgpt-rs PASS first-hand [1200 + 1753 files, claim lint clean]; benches NOT owed (docs-only); census 3-active-incl-self at cap 3; df 116Gi no tripwire; trip CHECKED post-append |
| 2026-12-13 | delta unit + the boundary-1090th pairing row (amo, zed-b06ad457@amo — the riir-reframe 003-custody handoff successor's housekeeping pass, epoch 1797164142): zero .docs book surface owed — the pass's acts self-record in their files: the riir-dapps i171 expired-lease fold (1486012; DEPLOY.md's claim-limiter posture row verified landed pre-fold), the riir-refine 453 G4 re-open prereg (ed35b484 — follow-up-lane authoring in the plan file, no .docs surface), the ×16-pool lease sweep (the one expired found + folded, 0 remaining), the two routing mails (ai 1329 → Pixel-rs@m3, music 001 T6 → boss@amo); zero numbered files allocated in .docs anywhere; numbering gate riir-refine PASS first-hand (1201 files, claim lint clean over 490) + dapps checker re-read 0 expired post-push; wake custody verified (01a26f3a 12-14T11:45Z delivering to the predecessor lane's live inbox); benches NOT owed (docs-only); trip PRUNED post-append (18 rows incl. append → 15 standing, the bottom 1073rd/1071st/1072nd pairing rows dropped; git log -S recovers) |
| 2026-12-13 | delta unit + the boundary-1087th pairing row (amo, zed-8df504ce@amo — the i1305/plan-643 continuation successor's housekeeping pass, epoch 1797149800): zero .docs book surface owed — the stage-2 T5 landing self-records in plan 643 (the lane record + the T5 row + the premise correction, commits f95a05da..9bbe6575); the .docs book untouched (in-flight plan, the speculative-docs anti-pattern); zero numbered files allocated in .docs anywhere; numbering gate riir-infer PASS first-hand (355 numbered files, 0 tracked duplicates, claim lint clean over 50); benches NOT owed (numerics-transcription, no perf claim); trip CHECKED post-append | pairing recorded; boundary-1087th delta; 0 book surface owed | riir-infer f95a05da..9bbe6575 + katgpt-rs (this row, this commit) |


## TL;DR

Diff git history against the last `docs:` commit. For each landed plan/issue,
write the matching README/docs entry using the repo's existing shape and the
verdict from its benchmark file. Commit with `docs:` prefix on the working
branch. Never upgrade a verdict without proof; never delete a negative result.
