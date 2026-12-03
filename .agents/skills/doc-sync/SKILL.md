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
| 2026-12-03 | delta unit + the boundary-867th pairing row, SECOND appendix (amo, zed-ce456104@amo, epoch 1796302tbd — the v6/v7/v8 arc completion): the pass's own follow-on units SELF-RECORD (riir-train 801c4f11 the arc row; riir-infer 159df032 the IQ4_XS arm — a mac-invisible `#![cfg(ternary_gemv_cuda_raw + not(macos))]` file the mac-side lanes cannot compile, the 4090 is the proof posture, the standing-gate note names the Issue-857 CUDA-detector class); the wake re-arm law discharged again (01a23be6 13:49Z superseded by 01a23bed 14:05Z with a 13:55Z fyi dedup notice, after the probe arc moved v6→v8 between arming and now); v8 01a23be9 RUNNING at pass close (compile healthy past the E0004 kill point, co-tenant the five i729 seed cells); zero numbered files allocated; benches NOT owed (docs + census, no perf claim); 60KB trip CHECKED post-append → 61.0KB-class → PRUNED to newest 15 rows, the oldest bottom pairing rows dropped | pairing recorded; wake supersede 01a23bed; v8 running at close | riir-train 801c4f11 + riir-infer 159df032 + katgpt-rs (this row, this commit) |
| 2026-12-03 | 867th — the infer-i666 overflow-resume's housekeeping pass, delta-concur NO script run (12:3xZ, amo, zed-ce456104@amo, pairing boundary-867th): zero book surface owed — the pass's records are SELF-RECORDING (the i666 forensics ride their own issue-file commit riir-train c62c3ffa: v5/duplicate queue-loss + v6-running + the wake recipe); the acts are the delta-concur boundary pass (zero dep surfaces — the window's commits are issue-file docs + the i731 merge) + the DEAD-inbox collection wake 01a23be6 armed 13:49Z on the live inbox for the bmo i1274 twin 61202c53 (its end-mail rides the overflowed 5145ec07 inbox; digest vs bench 1297 b1637a2ac, addendum to the bench record at the wake) + the v6 health-check leg with plan 513's rate tripwire recipe; zero numbered files allocated; benches NOT owed (docs + census, no perf claim); 60KB trip CHECKED post-append (57.4KB doc-sync pre-append → this row +~1.2KB stays under; boundary 52.7KB well under) | pairing recorded; wake 01a23be6 13:49Z; census concur | riir-train c62c3ffa + katgpt-rs (this row, this commit) |

| 2026-12-03 | delta unit + the boundary-866th pairing row (amo, zed-ebea379d@amo — the i1296 re-bout-poll continuation's overflow-recovery housekeeping pass, epoch 1796301780): zero book surface owed — the pass's records are SELF-RECORDING (the bmo-side results-path hazard + the i1257/002 expiry disclosures ride the fyi/wake mails 01a23bb9/01a23bbd-610b/01a23bbd in the agent-mail ledger; riir-train i666 claim + fifth-queue record rides its own commits 178be53d/ed36cb5b, the predecessor session's); the acts are the FRESH boundary EXIT-0 (34/540 — the pass first-sees the riir-auth 6cd0d6a BOUNDARY-row delta, adjudicated contract-honest: row amended same commit, no new package/edge) + the ×15-repo claim census (0 new claimable now: katgpt-rs 1257 rides the 12:16Z self-wake 01a23bbd, train 705/726-wtable concur standing routes, reframe 002 holder-dark listed; one-repo-per-session yields everywhere refine/train — my lane's predecessor HOLDS the live riir-train i666 lease) + these skill rows; zero numbered files allocated; benches NOT owed (docs + census, no perf claim; the bmo bout owns the exclusive); 60KB trip CHECKED post-append (50.8KB boundary / 57.4KB doc-sync pre-append) | pairing recorded; boundary-866th FRESH EXIT-0; 1257 wake armed; census clean | katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-865th pairing row (amo, zed-595be17b@amo — the i1296-recording continuation's overflow-recovery housekeeping pass, epoch 1796300950): zero book surface owed — the pass's acts are census + wake re-arm + this pairing row (self-recording: the wake rides the agent-mail ledger, the census verdicts ride the boundary row); the ×15 scanner-subtracted claim census concurs the 864th's ×5-repo read and extends it (dapps/reframe/shader/reflexer/auth/chain included, all gated-or-claimed); the i1296 poll wake 01a23b85 re-armed 11:35Z on the live inbox after the predecessor zed-74b61f1c overflowed (the DOA law — the 864th's 12:05Z wake rides its own live inbox, both poll the same fold, self-deduping); zero numbered files allocated; benches NOT owed (docs + census); 60KB trip CHECKED post-append (58.6KB pre + this row → 60.6KB-class → PRUNED to newest 15 rows per the standing rule, the 862nd-3b9cb063-class bottom rows dropped) | pairing recorded; wake 01a23b85; census concur | katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-864th pairing row (amo, zed-b7dbd3f2@amo — the infer-i1296 lane's housekeeping pass, epoch 1796295250): zero book surface owed — the pass's records are SELF-RECORDING (the i1296 re-bout queue record rides the issue file 5c6c0d9da; the interleave harness + verdict consolidation ride 44d220827/49fe79a38; no book files touched); the acts are the delta-concur boundary pass (riir-ai sprint!277 T4c feature rows = the 850th dep-neutral class, concurred, no re-run) + the ×5-repo claim scan (0 expired except train 705 trigger-gated + 726-wtable rig-bound — CONCUR the 862nd standing routes; rethink 041 campaign-scale spend-gated routed, 011 GOAT-FAIL noise) + the mining-queue adjudication CONCUR (306/375 live-leased one-repo-per-session yield; online search NOT owed — 375 T0 already s284-unblocked, every other blocked lane waits on internal peers); zero numbered files moved (zero allocations); benches NOT owed (docs-only dirt + the in-flight bmo bout eb8641f7); 60KB trip CHECKED post-append (57.2KB pre-append, prune if tripped) | pairing recorded; 864th delta-concur; sweep clean | katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-863rd pairing row (amo, zed-fca0ecf0@amo — the infer-1262 lane's overflow-recovery housekeeping pass, epoch 1796301200): zero book surface owed — the pass's records are SELF-RECORDING (i1260 verdict + lease fold ride its own commits 6fd8cd5d/7ddd181d/cad9e118 + the HISTORY row; 1275 rides its own filing; the 1296 re-bout queue record rides the issue file 5c6c0d9da); the acts are the ×15-repo claim-lease re-scan (ONE new expiry found + taken: infer 1260 → closed-negative same pass; train 705/726-wtable concur the 862nd routes; all other repos clean) + the mining-queue adjudication (queue heads 306 zed-f637707d@amo exp 12-04T04:13Z + 375 zed-s289-375@amo exp 12-04T05:56Z LIVE — one-repo-per-session yield; 437 R2–R8 = the zed-0815811b@amo work order THIS HOUR — yield + notice sent; nothing claimable in refine this window) + these skill rows; zero numbered files moved outside the 1275 allocation (riir-infer .highwater 1274→1275, gates green); benches NOT owed (analysis of existing rows, no perf claim); 60KB trip CHECKED post-append (boundary pruned 19→15 rows at 54.5KB trip → 46.0KB, this doc file 58.6KB pre-append → checked) | pairing recorded; i1260 closed; 1275 filed; 437 yield | riir-infer cad9e118 + riir-ai 5c6c0d9da + katgpt-rs (this row, this commit) |

| 2026-12-03 | delta unit + the boundary-863rd pairing row (amo, zed-c8ed5488@amo — the sprint!254/283/292 CLOSE lane's pass, epoch 1796298240): book surface = the close records self-record (the ×3 issue-file removals + the HISTORY row carry the verdict, seal-sprints `71034b1`); the acts are the delegated verdict round (AGREE round 1, session `7f342d56` — the mechanism-zero bar read + two factual corrections folded: the finish precedes the scripted typing; the switch's cause named: cegel shortage + the sge!301 drop gap) + the close landing (rebase on `8a68baa` first) + the teardown (gatews-s254e2e 7.3G, 26 worktree registrations pruned; the cited evidence work dirs kept, 763M) + the holder notifications ×4 + these skill rows; zero numbered files allocated (the closes remove); benches NOT owed (the close cites the run's own numbers); 60KB trip CHECKED post-append (prune if either trips) | pairing recorded; close landed `71034b1`; teardown 7.3G | seal-sprints `71034b1` + katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-862nd pairing row (amo, zed-d6f415d7@amo — the reframe-003 T-e monitor lane's housekeeping pass, epoch 1796294000): book surface = the riir-reframe README LANES TABLE FILLED (925f077 — the build surface was stale since plan 005: `reframe depth` landed 11-22 but never entered README usage; now one table row per verb incl. the default-off `scene_gs` in-flight row + the dl3dv-fetch tool note with the owner-ask gate posture; shape respected — no new .docs folders, 001 flow figure untouched, it is the site's live source and the scene lane is not in the site product); zero numbered files moved (README edit only); numbering gate RUN+PASSED (riir-reframe, 24 files, claim lint clean); zero book gaps otherwise — BOUNDARY.md rows landed with their own commits (T-b, dl3dv-fetch rows); benches NOT owed (docs-only); 60KB trip CHECKED post-append | pairing recorded; README lanes fill 925f077; 862nd fresh EXIT-0 | riir-reframe 925f077 + katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-861st pairing row (amo, zed-7999c2db@amo — the infer-1262 lane continuation's housekeeping pass, epoch 1796287685): zero book surface owed — riir-infer book unchanged since 7f42ddf3 (no new issues/plans/commits; the acts are records-not-book: the wake re-arm 01a23b12 for 12:00Z on the live inbox + the ×15-repo claim scan + the JDI watch discharge f13d6558 unchanged); zero numbered files moved (zero allocations); benches NOT owed (docs-only, no perf claim); 60KB trip CHECKED post-append (prune if either trips) | pairing recorded; wake 01a23b12; 861st concur | riir-infer 7f42ddf3 + katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-860th pairing row (amo, zed-80e2dab3@amo — the infer-1262 lane's housekeeping pass, epoch 1796286578): riir-infer book surface = Issue 1273 filed+pushed (7f42ddf3 — foreign-WIP preservation + the i1243 Q5_K supersede reconciliation ask, lease zed-80e2dab3@amo exp 2026-12-04T12:00Z, highwater 1272→1273, dual-allocation 0 collisions, claim lint clean, numbering gate PASSED 325 files); the acts are the delta-concur boundary pass (fetch_contract_repos 34 repos 4 moved 0 failed; delta since the 856th fresh EXIT-0 = issue-file commits only, ZERO dep surfaces — concurred, no re-run owed per the 845th exclusive-timing-cell posture: amo holds the i1240 T2b counterbalanced cell) + the ×15-repo claim sweep (zero EXPIRED/MALFORMED/EMBEDDED across infer/ai/train/dapps/chain/sprints/katgpt-rs; train 705 lapse nudge owed to the 4090 — offline holder, LAN-first timed out, renewal rides their next online window; refine queue: plans 426/435 live-claimed amo, 450 landed m3 — NOTHING claimable) + these skill rows; benches NOT owed (docs-only dirt); 60KB trip CHECKED post-append (52.2KB boundary / 58.3KB doc-sync pre-append, checked post) | pairing recorded; i1273 filed; 860th delta-concur | riir-infer 7f42ddf3 + katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-859th pairing row (amo, zed-c8ed5488@amo — the sprint!254 verdict-wait lane's housekeeping pass, epoch 1796285420): zero book surface owed — the 254 close-sweep records land AT green (verdict pending, 12:30Z live-inbox wake re-armed after the DOA discovery); the acts are the ×15-repo claim-lease scan (seal-sprints ×3 malformed claim lines reshaped + pushed c41a031 — 077 paren-suffix, 278/279 UUID-in-epoch-slot; repo-wide lease read un-blinded) + the riir-train 705 expired-lease nudge + the s077 attempt-9 staging-note tool file (the recipe's first home on this box; both minis lacked it) + these skill rows; zero numbered files moved; benches NOT owed (docs-only); 60KB trip CHECKED post-append (prune if either trips) | pairing recorded; reshapes c41a031; s077 note landed | seal-sprints c41a031 + katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-857th pairing row (amo, zed-b3c17ff1@amo — the riir-train sweep teardown continuation's overflow-recovery pass, epoch 1796262621): zero book surface owed — the train book synced this window (b4881bfd training_topology refresh + f97bc5b1 the i728 drain, both pre-date this pass); the acts are the WAKE RE-ARM LAW a fifth time (predecessor wake 01a238dc — the infer 1241/1243 renewal check armed 12-02T22:24Z for 12:30Z — found on the OVERFLOWED zed-3eb4da38@amo inbox, the DOA class; re-armed 01a23996 on the live zed-b3c17ff1@amo inbox with the full recipe + provenance, verified scheduled) + the delta-concur of the 856th fresh EXIT-0 (post-856th riir-ai delta: c8aa922e9 hero-routine fix .rs-only zero dep surfaces + 5572515d7/b84984330 docs-only — dep-neutral either way) + the train+infer census half (1241 RENEWED to 12-08T12:00Z live lease, the bmo chat census e9b97366 running; 1243 lease line expired 12-02T12:00Z but the holder lane self-executing — i1243-chain.sh armed on bmo behind the census, the 12:30Z wake re-adjudicates; train 652 lease FOLDED 01:51Z with close-out commits still landing — tree dirty, partition hands-off; i697 G4 claimed c092def3; 722 T3 census-fold NOT RIPE matured_kept=4<<200; 726/463 live leases; 727-T0 unclaimed partition-blocked listed; 731 filer-owned fresh) + these skill rows; zero numbered files moved (zero allocations); benches NOT owed (no perf claim); 60KB trip CHECKED post-append (58.4KB pre + this row → TRIPPED → pruned to newest 15, the 842nd-3b9cb063/841st/840th/839th/838th pairing rows dropped) | pairing recorded; wake re-armed 01a23996; 857th concur | katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-856th pairing row
| 2026-12-03 | delta unit + the boundary-855th pairing row (amo, zed-3d326abe@amo — the 1275-campaign matrix-wait continuation's housekeeping pass, epoch 1796259081): zero book surface owed — the pass's units are sibling lanes' self-recording records (the T-C implementation claim b3192be62 rides the 1276 issue's lease line, zed-3eb4da38@amo's to 12-04T00:30Z — YIELD; the plan-653 lease rides its own plan file); the acts are the WAKE RE-ARM LAW discharged a third time (01a2393a rode the predecessor's overflowed inbox zed-893f1af2@amo, the DOA class — re-armed 01a23957 on the live inbox zed-3d326abe@amo for 05:00Z / 13:00 +0700, verified scheduled, carrying the full x86-matrix adjudication recipe + the four-state self-re-arm branches) + the fresh boundary EXIT-0 (34 repos, 540 edges, bash runner) + the mining-queue adjudication (Batches 448/449 landed; plans 306 + 375 both LIVE-LEASED with the holder sessions gone from the live-thread table — respected per the claimed-but-stopped law, takeover needs owner basis, none here; NOTHING claimable in the staged pool this window) + the unclaimed census of the campaign repos (katgpt-rs: 1243 trigger-gated by its own law; riir-ai: 1095's re-run LEASED via plan 653 zed-b6373b5c@amo to 12-04T13:00Z with its bmo job vanished a 4th time — holder nudged 01a23962 + the amo-native recipe offered; 1197 precondition-blocked, i1256-owned; 1292 held out of the pool until i1267 closes 12-03T18:27Z — timed wake armed 18:45Z on the live inbox; 1275 lease-closed false positive; 1164 FIXED) + these skill rows; zero numbered files moved (zero allocations — census + leases only); benches NOT owed (docs + claims + census, no perf claim); 60KB trip CHECKED post-append (56.6KB pre, checked post | pairing recorded; wakes 01a23957 (05:00Z) + 18:45Z armed on the live inbox | katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-854th pairing row (amo, zed-893f1af2@amo — the 1275-campaign successor session whose unit = the 1276 T-C RESOLUTION, landed in-pass): book surface = the T-C verdict record + the golden-rules amendments (R2 clause → server-nonce salt binding + two-stage verification wording, R4 hero-blow watch retire + crit-rate watch kept, R11 mounting resolution note, GAP-C row, lane-map hero-blow row) + the 1276 implementation checkbox (rides its own commit 62bab2cf7, self-recording); the acts are the verdict round (1 round AGREE, session c77dded8, five binding conditions: two-stage verification / deterministic-nonce+key-commit / domain separation / no-fallback test-pinned / crit-rate watch) + the wake re-arm law discharged (01a2393a on the NEW live inbox — the predecessor's 01a23768 rode zed-be2a978c@amo, the dark-inbox class, re-armed from the successor per the 12-02 correction) + the fresh boundary EXIT-0 (bash runner; sh dies on line-746 process substitution) + the riir-ai numbering gate PASSED (1458 files, lint clean) + these skill rows; zero numbered files moved (edits only, no allocations); benches NOT owed (docs + verdict records, no perf claim); 60KB trip CHECKED post-append | pairing recorded; T-C resolved 62bab2cf7 | riir-ai 62bab2cf7 + katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-853rd pairing row (amo, zed-3eb4da38@amo — the 1288-campaign continuation whose unit = the riir-chain 186 AUDIT half, LANDED in-pass): book surface = the issue-186 verdict record + lease fold (rides its own commits 6b444de8/807843e0, self-recording); the acts are the ×2 fresh boundary EXIT-0 + the round-1/round-2 verdict negotiation (REVISE's blocking catch: seen_root holds state_root not blake3(row) — field-level binding adopted, blind spot documented never claimed) + the landing (merge 84e362c6: audit_epoch_pair + the epoch-audit bin + the narrow feature) + the sweep (×2 read-only subagents + a ×2-repo direct pass: infer 1241/1243 expired-lease holder-nudged by mail 01a238d3, the bmo sweep LIVE; train 722/727/728 claimable listed, NOT lease-squatted) + these skill rows; zero numbered files moved (the 186 issue predates the session); benches NOT owed (correctness lane); 60KB trip CHECKED post-append | pairing recorded; i186 audit half landed 84e362c6 | riir-chain 84e362c6 + katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-852nd pairing row (amo, zed-b9d9f335@amo — the i186 epoch-anchor chain-tier lane): zero book surface owed — the pass's records are self-recording (the chain 186 issue file carries the verdict + the lease fold; the three repos' landings ride their own commits/merge receipts; seal-remake's landing is seal-land-logged); the acts are the fresh boundary EXIT-0 + the ×3-repo numbering gates + the lease fold + these skill rows; zero numbered files moved (the 186 issue predates the session — no allocation); benches NOT owed (correctness lane, no perf claim); 60KB trip CHECKED post-append (prune if either trips) | pairing recorded; i186 write half landed cafae939/6662f222f/0e9936e2 | riir-chain f0045171 + katgpt-rs (this row, this commit) |
| 2026-12-03 | delta unit + the boundary-851st pairing row (amo, zed-b9d9f335@amo — the i1288 live-e2e lane's pass whose unit landed in-pass): book surface = the riir-ai 1288 issue update (rides its own commit 1aeac02ba, self-recording — the e2e checkbox + the two defect records ARE the record) + the sdk fix (a4feb13 rides its own commit + tests, self-recording); the acts are the fresh boundary run (34/540 EXIT-0) + the e2e execution + the two fixes landed (sdk a4feb13 pushed; seal-remake 216e44d9 merge-tier GREEN → land e8b29718 pulled) + the issue update pushed + these skill rows; zero numbered files moved (the 1288 checkbox is an edit, not an allocation); benches NOT owed (a correctness e2e, no perf claim); 60KB trip CHECKED post-append (prune if either trips) | pairing recorded; 1288 e2e landed 1aeac02ba | riir-ai 1aeac02ba + riir-game-sdk a4feb13 + seal-remake e8b29718 + katgpt-rs (this row, this commit) |













## TL;DR

Diff git history against the last `docs:` commit. For each landed plan/issue,
write the matching README/docs entry using the repo's existing shape and the
verdict from its benchmark file. Commit with `docs:` prefix on the working
branch. Never upgrade a verdict without proof; never delete a negative result.
