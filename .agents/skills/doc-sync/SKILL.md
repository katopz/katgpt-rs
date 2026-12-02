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
New rows append ONE compact line each (hashes + one phrase — never narratives; the 09-05 and 09-11 compactions both followed regressions to full narratives). **Maintenance rule: whenever this file exceeds 60KB, prune the run log to the newest 15 rows** (checked at any full-gate run); every removed row is recoverable via `git log -S '<date>' -- <this file>`. Prune events: 09-21 · 09-23 · 09-28 · 10-12 · 10-26 (two lanes) · 10-30 · 11-12 (25→15, 62,051→57,511B, trip) · 11-13 (trip-preempt) · 11-15 ×3 (trip-preempts; the 11-15 census-unit run also disk-clean ASSESSED list-only — /private/tmp ~126Gi of >48h per-plan target gates DELETION OWES OWNER APPROVAL) · 11-15 ×2 more (the census-unit row and this row; 14 rows standing) · 11-16 ×3 (the sdk055 row's trip + two more trip-preempts; 15 rows standing) · 11-17 (the boundary-494 pairing row; 15 rows standing) · 11-20 (m3 delta lane: trip TRIED at 60,694B; the prune-to-15 lever EMPTY — 13 rows standing, 14 after the append) · 11-20 again (the SAME lane's body compaction + census drift fixes, DISCHARGED: 62,101→53,304B — the census table compacted to shape facts with provenance moved to git history, and the drift fixes landed with it: riir-dao + seal-std shapes corrected to flat numbered FILES (disk had `.docs/001_*.md` each), 4 missing workspace rows added (riir-ledger README-only / zed flat 001–018+033–038 / riir-grams no-.docs / seal-sprints no-.docs), mmorpg-remaster + jup-tool retirement flags added per katgpt-rs AGENTS.md, the stale riir-train `main` branch lines in Step 4 + Step 6 corrected to the table's develop row) · 11-25 (the auto-prompt continuation lane: trip at 60,063B; 22→15, + this append = 16 standing) · 11-25 again (the 602nd pairing's trip: 60,188B entry; 18→15 rows standing) · 11-26 (this lane: trip at 59,765B entry; 19 rows + this = 20, prune-to-15 → 15 standing, the 627/626/625/634/622 pairing rows dropped) · 11-27 (this lane: trip at 59,249B entry; 17 rows + this = 18, prune-to-15 → 15 standing, the 640/642/643 pairing rows dropped) · 11-28 (this lane: trip at the post-append measure; 15+this=16 → prune-to-15, the boundary-664 pairing row dropped) · 11-30 (the boundary-783rd pairing's append tripped at 60,050B → 15 standing, the 5 oldest rows dropped) · 12-02 (the boundary-817th pairing's lane trip-PREEMPT at 56,390B: 19→15 rows standing, the 4 oldest dropped) · 12-02 correction (the 818th's lane, `efb69a8ae` follow-up): that prune dropped the table's BOTTOM 4 rows and the 817th pairing row sat at the bottom — the prune ate the NEWEST pairing row (restored verbatim in the same commit as this clause); bottom-position inserts + bottom-prunes compose wrong — insert newest rows at the table TOP

| Date | Scope | Verdict | Record (primary fix commits) |
<<<<<<< ours
| 2026-12-02 | delta unit + the boundary-826th pairing row (amo, zed-f524d34f@amo — the i1291 close-gate adjudication pass, the s283 FSM-yield continuation lane): book surface = the two riir-ai issue files SELF-RECORDING (i1291's takeover + close-gate adjudication rows and i1267's GUARD-RED routing row carry their own receipts + commit 61af021b4; the salience fix carries its verification receipt in the commit body) + these skill rows; the acts are the close-gate RED adjudication (two new-shape reds: salience fixed in-campaign, G3 routed to i1267/golfktp per 1171 s7) + the gates (claim lint clean ×2, numbering gate RUN+PASSED 1456 files, dual_allocation 0/0/0, clippy -p riir-games-civ --all-targets --all-features clean, rustfmt no-op, staged_set one-episode, push verified) + these skill rows; zero numbered files moved (zero allocations); benches NOT owed (test-premise fix + routing, no perf claim; the census job owns the box); 60KB trip CHECKED post-append (boundary ~60k, this file measured post-append — boundary may trip, prune if so) | i1291 takeover + close-gate adjudication landed 61af021b4; G3 routed | riir-ai 61af021b4 + katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-825th pairing row (amo, zed-2656c8bc@amo — the i569 C2 landing continuation pass, the overflow continuation of the C2 claim lane): book surface = riir-train f6e98240 SELF-RECORDING (the issue 569 C2 checkbox carries the landing record + measured bars in the C4 in-issue precedent — no separate bench doc allocated; the lease fold rode the same commit, lint clean) + these skill rows; the acts are the C2 code+toy gate landing (the weight law + the averaged-KL composer + the toy gate SMOKE PASS bit-identical dev/release, timeavg w1 0.4465/f2 0.363 vs fixedt 0.6499/0.188) + the gates (train numbering gate RUN+PASSED 935 files 0 advisories post-fold, release --lib row 1892/0 whole-crate, clippy -D ×2, refine dry-run 0 mechanical owed); zero numbered files moved (zero allocations); benches NOT owed (correctness-ordering gate, no perf claim); 60KB trip CHECKED post-append (both files measured below, prune if either trips) | C2 landed train f6e98240; numbering gate RUN+PASSED | riir-train f6e98240 + katgpt-rs (this row, this commit) |
=======
| 2026-12-02 | delta unit + the boundary-828th pairing row (m3, zed-ea6457b2@m3 — the sprint#051 WP3 landing's housekeeping pass): book surface = seal-sprints plan 051 closed DONE (the WP3 landing record written into the plan's WP3 row — commits 12da874ef/5d60332/012c0816e, batteries, the two en-route finds, the honest residue; the Status flipped READY→DONE; the lease FOLDED into the **Lease closed:** row per the grammar, lint clean; TASKS.md sprint#051 row ✅ closed with the full record + residue) + the numbering gate RUN+PASSED (144 files, 0 stale/malformed allocators) + the seal-sprints pairing commit ac0dacd pushed; the landing itself is self-recording (each repo's commits carry their own gates + module docs); the boundary fresh EXIT-0 rode the same window (this row's pair); benches NOT owed (no perf claim — the market op gained one BTreeSet::contains, the sweep rides the desk's existing walk, the rules parse is memoized); 60KB trip CHECKED post-append (boundary ~57k + this row, doc-sync ~57k + this row — measured below, prune if either trips) | 051 closed DONE ac0dacd; lease folded; numbering gate RUN+PASSED | seal-sprints ac0dacd + seal-remake 012c0816e + seal-std 5d60332 + riir-ai 12da874ef + katgpt-rs (this row, this commit) |
>>>>>>> theirs
| 2026-12-02 | delta unit + the boundary-824th pairing row (m3, zed-370fde4a@m3 — the sprint-closeout-resume fleet queue sweep's pass, concurrent with the 822nd/823rd amo windows): book surface = seal-sprints plan 051 reconciled under the takeover claim c6a8dd5 (the compile-fix ask marked DISCHARGED citing the holder's own commits; the D1 tile-over-instances ledger record written — WP1 COMPLETE; WP3 staged as the open cross-repo lane NOT covered by the lease; the TASKS.md sprint#051 row refreshed to the true WP state — still open, same section, no count move) + the seal-sprints numbering gate RUN+PASSED (144 files, claim lint clean) + the plan-file claim lint clean at the takeover; the acts are the origin lease sweep + the auth-005 standing-verdict correction (recorded DEFER stands, no verdict owed) + the cargo check verification + these skill rows; zero numbered files moved by this lane (zero allocations); benches NOT owed (docs + dev-profile check, no perf claim; m3 quiet); 60KB trip CHECKED post-append (both files measured below, prune if either trips) | 051 reconciled + D1 recorded c6a8dd5; pairing recorded | seal-sprints c6a8dd5 + katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-823rd pairing row (amo, zed-fa87ae8d@amo — the Plan-434-closeout continuation's 2nd housekeeping pass): zero book surface owed — the pass's deltas are self-recording records (the turso verdict artifacts ride their own files: Research 468 born-complete + plan 435 STAGED + the snapshot VERDICT + POOL-correction rows; the skill rows are this commit); the acts are the verdict ping-pong (AGREE `eb2022d2` round 1 + closing, both R1 conditions + the yield correction folded) + the gates (dual_allocation 0/0/0, numbering gate RUN+PASSED 1097 files) + the x16 sweep (routed: dapps 130/044 mail, infer 1250 reshape note, refine pool row d2af1ea5) + these skill rows; numbered files allocated: .research 468 + .plans 435 (bumps ride the allocation commit 11bf0444); benches NOT owed (docs + record delta, no perf claim; the exclusive gate owns amo); 60KB trip CHECKED post-append (boundary ~54k + this row, doc-sync ~55k + this row — measured below, prune if either trips) | numbering gate RUN + PASSED | riir-refine 11bf0444 + d2af1ea5 + katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-822nd pairing row (amo, zed-fa87ae8d@amo — the Plan-434 closeout continuation's housekeeping pass): riir-refine book surface verified SELF-RECORDING at source for Batch 445 (AGENTS ane head 29 + .docs/11_domains/ane.md standing line + HISTORY L5 ledger row + snapshot LANDING row + pins_manifest ane_rules 29 + ecosystem.md all first-hand) — ONE catch fixed: README's .docs book line still read "11 numbered folders" (12_ane/ never counted) → 12 in the same commit as the lease folds (747a80c2, plans 427/434 discharged claims folded to Lease closed rows, lint clean; sync_commit gate, named paths only); zero numbered files moved (zero allocations); numbering gate RUN+PASSED (1095 files, claim lint clean) + dual_allocation green pre-push; benches NOT owed (docs + record delta, no perf claim; the exclusive gate-i1291 job owns amo); 60KB trip CHECKED post-append (boundary 50,0 → measured post-append; this file measured post-append) | README count catch fixed 747a80c2; folds landed; numbering gate RUN+PASSED | riir-refine 747a80c2 + katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-821st pairing row (amo, zed-249a9254@amo - the i185 lane's overflow-continuation housekeeping pass): book surface = ONE line - chain incident_response.md's TxRejection grep class gains REJ_CPI_FAILED (479a1995, the i185 wire addition; the HISTORY row in 474facaa is the primary record, self-recording); the acts are the fresh EXIT-0 boundary run + the fleet lease sweep x16 repos (zero claimable box-actionable - train pile classified gated/rig-bound) + these skill rows; zero numbered files moved (zero allocations); numbering gate RUN+PASSED for riir-chain (137 files, claim lint clean) this pass; benches NOT owed (docs + vocabulary delta, no perf claim; amo's queued exclusive owns the box); 60KB trip CHECKED post-append (both files pruned-to-15 in-commit) | chain doc one-liner landed 479a1995; pairing recorded | riir-chain 479a1995 + katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-820th pairing row (amo, zed-8dd377a2@amo — the s255 overflow-continuation housekeeping pass): zero book surface owed — the pass's deltas are sibling lanes' self-recording records (ai i1293 fix/verdict/close ride their issue files + HISTORY rows; i1268 rides its issue + the deleted bench rows; infer plan-639 status line rides the plan; refine 427 claim rides the snapshot + plan file; sprints 297/298/257/263 ride their own files; my 08e15190/31c7cedc ride their issue/plan files) and this pass landed none of its own book surface (the acts: the origin-synced lease sweep + the dep-neutral delta read + these skill rows); zero numbered files moved (zero allocations); numbering gate not owed; benches NOT owed (docs+python harness, no perf claim; amo contended); 60KB trip CHECKED post-append (both files under, no prune) | numbering gate not owed | katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-819th pairing row (m3, zed-af201e54@m3 — the sprint-291 housekeeping continuation's pass): zero book surface owed — the pass's deltas are sibling lanes' self-recording records (Batch 443 verified in-commit: AGENTS/pins_manifest/.docs/queue-snapshot LANDING row + the discharged claim row; plan 726 rides its own plan file with the highwater bump repair landed 7e1b5e987 by the gate; bench-111 rides its RESULTS/aggregate; i002/i569 ride their issue files); the acts are the fresh EXIT-0 boundary run + the origin-verified lease sweep + these skill rows; zero numbered files moved by this lane (zero allocations); numbering gate not owed (no numbered files touched); benches NOT owed (no perf claim; m3 contended, never a busy-box bench); 60KB trip CHECKED post-append | zero book surface owed; pairing recorded | katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-818th pairing row (m3, zed-87eb95c9@m3 — the sprint-291-scan lane's overflow-continuation housekeeping pass): zero book surface owed — the pass's deltas are sibling lanes' self-recording records (the 286 close rode its own issue removal + HISTORY row last turn; the 289 rider's record rides the fold act after land) and this pass landed no book surface (the acts: the origin-verified lease sweep + the stale-clone corrections + the s289 wake verification + these skill rows); zero numbered files moved (zero allocations — the seal-sprints numbering gate RUN + PASSED, claim lint clean over 143 files); benches NOT owed (no perf claim); 60KB trip CHECKED post-append (boundary ~54KB, this file ~53KB — both under, no prune) | numbering gate RUN + PASSED (seal-sprints) | seal-sprints (gate run) + katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-817th pairing row (amo, katgpt-rs-c1@amo — the s255 overflow-continuation housekeeping pass): zero book surface owed — the delta is lane-owned or self-recording (85bb8522e = the i1291 lane's own posture test, its guard re-run 1b94bef8 queued on the same lane; ad5003d1 = a bench record that self-records; 19b053e55/5ab55e15a/9d798fe25/a748518c6 = claim/routing/docs rows riding their own issue files; fd2a00c5 = a checkbox flip on a landed record; 1b6b69e = a HISTORY close row); zero numbered files moved (zero allocations); numbering gate not owed; benches NOT owed (docs/test delta, no perf claim; sheriff exclusive owns the box); 60KB trip CHECKED post-append (both files under) | numbering gate not owed | katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-816th pairing row (amo, zed-d53b51a4@amo — the s255 housekeeping continuation's 2nd pass): zero book surface owed — the pass's deltas are sibling lanes' self-recording records (Batch 442's AGENTS/.docs/queue-snapshot/pins_manifest count web verified in-commit `71fd37a0`; the i1272 close carried its own HISTORY + file removal `469583e0a`; i1290's landing is its own record; sprint!296's close rode seal-sprints `83e5e6b`; the Batch-442 follow-through docs commit `e961f9f15` landed itself); the acts are Protocol H (stale gate worktree registrations pruned ×3 repos, 34-repo fetch, zero zombie kills) + the dep-neutral delta read ×5 commits + the 1292 routing mail + these skill rows; zero numbered files moved (zero allocations); numbering gate not owed; benches NOT owed (no perf claim; sheriff exclusive owns amo); 60KB trip CHECKED post-append (boundary 54,344B entry / this file measured post-append, both under) | zero book surface owed; pairing recorded | katgpt-rs (this row, this commit) |
| 2026-12-01 | delta unit + the boundary-815th pairing row (amo, zed-54a83382@amo — the i1289-close housekeeping continuation's pass): zero book surface owed — my lane's i1289 close was SELF-RECORDING (a93c5a511 carried the HISTORY row at close); the window's sibling landings (i1267 T4 51a6946a9, i1291 eda3279df, docs(663) 9b7ae34a0) are their lanes' own records; the acts are the dep-neutral delta read + the chain pre-lapse verification + the numbering gate RUN+PASSED (1457 files, claim lint clean) + these skill rows; zero numbered files moved by this lane; benches NOT owed (behavioral fix, no perf claim; sheriff exclusive owns amo); 60KB trip CHECKED post-append (both files pruned-to-15 in-commit) | numbering gate RUN + PASSED | katgpt-rs (this row + the prunes, this commit) |
| 2026-12-02 | delta unit + the boundary-814th pairing row (amo, zed-d5307f29@amo — the s255 housekeeping continuation's pass): zero book surface owed — the pass's deltas are sibling lanes' self-recording records (Batch 441's AGENTS/.docs/queue-snapshot rows verified first-hand at source; the new claims ride their own issue files; the 257 renew-or-fold probe is mail-not-book); the acts are the fresh EXIT-0 boundary run + the doc-sync verify + the lease sweep + the 257 probe mail + these skill rows; zero numbered files moved (zero allocations); numbering gate not owed; benches NOT owed (no perf claim; s111 exclusive owns amo during the run); 60KB trip CHECKED post-append | zero book surface owed; pairing recorded | katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-813th pairing row (amo, zed-2179183e@amo — the sprint-255 continuation's housekeeping pass): zero book surface owed — the s255 landing's records are SELF-RECORDING (sge tripwire test + yaml comment 2bd4ff40d; seal-sprints HISTORY row 5bc83c5 landed with the work; the lane convention is issue/plan-recorded, no sge book row names the tripwire); the acts are the lease sweep + two routing mails (Batch 441 → the idle refine-loop lane; 01:10Z self-wake for the guard-port lapse) + these skill rows; zero numbered files moved (zero allocations); numbering gate not owed; benches NOT owed (test-file landing, no perf claim; the s283 guard + queued sheriff own the box); 60KB trip CHECKED post-append | zero book surface owed; routing done | katgpt-rs (this row, this commit) |
| 2026-12-02 | delta unit + the boundary-812th pairing row (amo, zed-75052e0b@amo — the sprint!283 yield lane's housekeeping pass): zero book surface owed — the pass landed no book-shaped records (the s283 landing aeff505d1's riir-ai HISTORY row DEFERS to the active landing lane per the 793rd precedent, route verified first-hand: no aeff505d1 row yet, lane live via guard 7ea5afbc); the acts are the lease audit + the e2e first-party verdict handover mail 01a232b2 + the 1289 routing mail + these skill rows; zero numbered files moved (zero allocations); numbering gate not owed; benches NOT owed (behavior/FSM landing, no perf claim; docs-only dirt this pass); 60KB trip CHECKED post-append | numbering gate not owed | katgpt-rs (this row, this commit) |
| 2026-12-01 | delta unit + the boundary-810th pairing row (amo, zed/katgpt-rs-b1@amo — the fleet-queue housekeeping continuation pass): zero book surface owed — the pass's deltas are sibling lanes' self-recording records (i1264's claim+T1 rows ride the issue file; the 432 folds + 433 wip claim ride refine's own files; train lease folds 251b1d48 are their own record; reframe 002 verdicts fold into the issue; rethink i066 s3 claim rides its file) and this pass landed none of its own book surface (the acts: mirror-s241v2 teardown, the 726 highwater/push routing mail, these skill rows); zero numbered files moved by this lane (zero allocations — the 726 counter finding is the filer's, routed by mail); numbering gate not owed here; benches NOT owed; 60KB trip CHECKED post-append both files | numbering gate not owed | katgpt-rs (this row, this commit) |
| 2026-12-01 | delta unit + the boundary-809th pairing row (amo, zed-645266bd@amo — the i1284-chain fleet-queue sweep pass): zero book surface owed — the pass's deltas are sibling lanes' self-recording records (Batch 438's AGENTS chain rode its own landing; i1017's HISTORY row landed with its close ed2aa4dad; reframe 002's verdicts fold into the issue file; the lease folds 470/517/515/402/512/491/666 + remake s060/s080 are their own records; infer 1259/1254 renewals are the holders' commits) and this pass landed none of its own book surface | zero book surface owed; pairing recorded | katgpt-rs (this row, this commit) |
| 2026-12-01 | delta unit + the boundary-808th pairing row (amo, zed-99b767c1@amo — the boss-run housekeeping pass, the incident-mail-drain lane): zero book surface owed — the acts are mail consumption + source reads (all five incident inboxes resolved SUPERSEDED/MOOT: i932 wake stack under bc9b734e's live claim, 1226/1234/1237 closed+removed, 223 landed+closed, sge 293 healed); git-hygiene + /tmp + disk audit are report-only with zero acts (all residue live-lane, all dirs queue machinery, 462 Gi free); zero numbered files moved (zero allocations); numbering gate not owed; benches NOT owed; 60KB trip CHECKED post-append | numbering gate not owed | katgpt-rs (this row, this commit) |
| 2026-12-01 | delta unit + the boundary-807th pairing row (amo, zed-66dfd68e@amo — the i1284 close-out continuation's 3rd pass, cross-validating the sibling 806th): zero book surface owed — the pass's deltas are sibling lanes' self-recording records (the 1260 feature/example rows carry their own lane docs; the fold wave rides the issue files; sprint!020's close rode sprints 66a8ce0 + seal-render 506330b); the acts are the wider-window manifest-filtered delta reads (the 11:58–12:26Z straddle the 805th/806th windows both missed) + the expiry sweep ×20 repos + one duplicate-safe renewal nudge mail + these skill rows; zero numbered files moved (zero allocations); numbering gate not owed; benches NOT owed (no perf claim; exclusive i1240 cell owns amo); 60KB trip CHECKED post-append both files (boundary ~58.9KB, doc-sync ~55.6KB — under, no prune) | numbering gate not owed | katgpt-rs (this row, this commit) |
| 2026-12-01 | delta unit + the boundary-806th pairing row (amo, zed-b6373b5c@amo — the i1284 housekeeping continuation's 2nd pass): zero book surface owed — the pass's deltas are record-not-book (ai i1017 close rides its own HISTORY commit `ed2aa4dad`; infer i1263 design-note + i1261/i1221 folds + refine 432 claim are sibling lanes' records); the pass's ACT is the plan-653 claim + 3rd queue act — its book surface is the plan file's own status/claim rows (`815a34c8a` claim + `181c9a1e1` record, the plan IS the record; job `01a231aa` queued bmo #10 est 26h, notify this lane); 20:15Z lapse wake armed (four m3-held ai leases 1268/1269/1271/1272) + the 1259 renew-or-fold probe mailed; zero numbered files moved (zero allocations — skill rows + one plan-file claim); numbering gate not owed; benches NOT owed (no perf claim; exclusive i1240 cell owns amo); 60KB trip CHECKED post-append (prune-to-15 doc-sync fired: the five 11-30 rows + the 792nd dropped) | numbering gate not owed | katgpt-rs (this row, this commit) |













## TL;DR

Diff git history against the last `docs:` commit. For each landed plan/issue,
write the matching README/docs entry using the repo's existing shape and the
verdict from its benchmark file. Commit with `docs:` prefix on the working
branch. Never upgrade a verdict without proof; never delete a negative result.
