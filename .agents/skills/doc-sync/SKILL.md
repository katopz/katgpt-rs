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
| 2026-12-10 | housekeeping lane turned mining lane + the boundary-1011th pairing row (amo, zed-e42e9a05@amo — the i1324-closeout overflow successor's housekeeping pass, epoch 1796910852; the turn CONTINUED into Batch 483 execution — see the boundary pairing row): zero book surface owed by the housekeeping half — the pass's landings are self-recording (seal-sprints sprint!451 claim-line WALL fix e9adf008 [the MALFORMED lease line reshaped, the Issue-1226 blind class]; riir-ai untouched; the B483 landing 13b51a61 carries its own snapshot LANDING row + plan ticks + Research 485 RECORD flip, no .docs surface); zero numbered files allocated in .docs anywhere (the .benchmarks/181 allocation is riir-refine's, highwater bumped in-commit); boundary 1011th FULL ×1 exit 0 (35/557, after the landing's Cargo.toml dev-dep surface — recorded in the boundary pairing row); MINING: Batch 483 EXECUTED + LANDED (the one-batch slot was free post-B482); benches NOT owed by the housekeeping half (the B483 cell is the batch's own pre-registered record); df 245Gi post-teardown (the worktree + /tmp targets removed) | pairing recorded; boundary-1011th FULL exit 0; sprint!451 WALL fixed; zero book surface | riir-refine 13b51a61 + seal-sprints e9adf008 + katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1014th pairing row (amo, zed-39b3a5c9@amo — the B7-idle continuation's second housekeeping pass, epoch 1796913825): zero book surface owed — the pass's acts are the SMALL-POOL provenance closure first-hand (seal-sprints lease census 18 live / 0 expired / 0 malformed / 0 embedded / 0 placeholder + the unclaimed ×7 issue files all standing/gated/routed classes + **sprint#391 (.plans/391 questgram re-corpus) found UNCLAIMED fresh-filer → yield-to-filer ROUTED via send_message to zed-ab479031@m3 per the 1006th precedent, mail 01a2606c**; seal-remake/auth/react/reflexer/shader/reframe pools all gated or live-claimed, itemized in the boundary pairing row; boss-cache stale-high deltas noted: sprints 26→7 files, seal-remake 5→0, reflexer 1→0) and the boundary delta-concur (fetch ×1 = 0 moved / 35 current at 14:43Z, origin tip de85009b4 unchanged, the 1007th FULL covers); zero numbered files allocated in .docs anywhere; boundary 1014th delta-concur NO script run; MINING one-batch law B483 claimed-and-AUTHORING live CONCUR the 1013th — yields; benches NOT owed (read-only records pass, zero perf-relevant code); 60KB trip RESOLVED by preempt-prune (boundary 16→15 standing, the 999th bottom dropped; this file 15→14 standing, the boundary-998th pairing bottom dropped, git log -S recovers) | pairing recorded; boundary-1014th delta-concur; sprint#391 routed fresh-filer (01a2606c); small-pool sweep first-hand; 0 fresh claimable | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1013th pairing row (amo, zed-2c5fe833@amo — the i1324-close-out successor's teardown+sweep housekeeping pass, epoch 1796913575): zero book surface owed — the lane's landings are self-recording (riir-neuron-db e08c29c = its own docs(history) HISTORY.md row; riir-ai dcc559aac = issue-recorded fix commit closing the i932-chain blocking red; the i1324 verdict landing 863caab64 issue-recorded per the 1008th); the pass's acts are the teardown (+5.1G lane-owned: g2cv/g2cv-r/i1319_tgt/i1319-mirror/i1324tgt — the KEPT-until-1324-closes condition fired at f162f83bb), the train lease census first-hand (14 live / 0 expired / 0 malformed / 0 embedded / 0 placeholder), and the fleet delta-concur (boss live subagent fleet sweeping; B483 claimed-and-authoring live — mining yields); zero numbered files allocated in .docs anywhere; boundary 1013th delta-concur NO script run (fetch settled 0 moved / 35 current, the 1007th FULL exit 0 35/557 covers); benches NOT owed (zero perf-relevant code); 60KB trip RESOLVED by preempt-prune (both files over on append → pruned same pass: boundary 15 standing; this file 14 standing — the 15-row lever was empty, the 11-20 precedent) | pairing recorded; boundary-1013th delta-concur; +5.1G teardown; train census concur; preempt-prune executed | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1012th pairing row (amo, zed-e71a26ee@amo — the B7-resume continuation's housekeeping pass, epoch 1796912039): zero book surface owed — the pass's acts are the **SPACE TRIPWIRE heal +26G SAFE-class (93Gi→119Gi at entry <100)**: main-clone zed/target/debug 22G REGROWN since the 1009th's 07:31Z heal (the i1316-gate regrowth class that row disclosed — zed debug rebuilds ~22G in 6.5h, a recurring consumer worth owner awareness), riir-reframe/target/debug 5.2G, riir-refine/target/debug 2.8G (release + cargo-refine symlink verified post, 0.6.0), rustup 1.93.0 stale toolchain; /tmp + lane shapes HANDS-OFF (top-12 /tmp dirs ALL live-lease/running-job/lease or provenance-uncertain material — the sweep_guard class, never a bare rm), the unclaimed-set re-adjudication first-hand ALL gated (ai 1316 now LIVE-claimed 4090-housekeeping-successor exp 12-12T06:00Z — state change from the 996th's owner-worded class; infer 1252/1263/1268 + train 53-pool spot-reads + rethink 069/022 holder-ALIVE no-dead-proof + refine 218 stood-down/222/232/242/243/256 + dapps 130/150/151 + chain 0 + katgpt-rs 1243 — every class trigger/consumer/GPU/driver/owner-gated; train lease sweep first-hand 14 live / 0 expired / 0 malformed / 0 embedded; heavy boxes covered — bmo i1310 est 4h booked, 4090 i678 + s444 queued — the boss's first priority satisfied by existing queues), and the MINING one-batch law verification (B482 m3 live to 12-12T07:00Z, CONCUR the 1010th); boss concurrent lease-sweep + ai/train screening subagents LIVE this hour (zed-2c574358/987f9a46/f0d1ef51) — this pass's scans independent read-only, concurrence disclosed; zero numbered files allocated in .docs anywhere; boundary 1012th delta-concur NO script run (fetch ×1 = 0 moved / 35 current, the 1007th FULL exit 0 35/557 covers); benches NOT owed (disk/records pass, zero perf-relevant code); 60KB trip RESOLVED (mid-pass re-base arbiter: the m3 lane's own 1011th landed first [ab25f9b9e] — this row re-based 1011th→1012th, both rows kept; origin tip 58,725B/15 rows post-1011th re-fired the 60KB trip → the lever-empty class, the 11-20 precedent: the 995th/996th bottom rows dropped [git log -S recovers] → 14 standing under; boundary 17 standing at the 12-05 preempt bar edge) | pairing recorded; boundary-1012th delta-concur; +26G tripwire heal (regrowth class disclosed); 0 fresh claimable; preempt-prune executed | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1011th pairing row (m3, zed-910cc690@m3 — the p076 R2-3 closeout lane's housekeeping pass): zero book surface owed — the lane's landings are self-recording (seal-remake plan 076 R2-3 row amendment `c96823c47` docs merge; seal-sprints i449 update `5f61c05f` — tracker/plan rows only, no .docs/README surface); zero numbered files allocated in .docs anywhere; boundary 1011th delta-concur NO script run (2 moved, all-zero surfaces, the 1007th FULL covers); MINING one-batch law (B482 landed, plan-450 live on amo — slot taken, yields); benches NOT owed (records pass); 60KB trip RESOLVED (this file entered OVER the 12-05 preempt bar 58.8KB > 58.166KB → pruned to 15 standing rows same pass as the append, git log -S recovers) | pairing recorded; boundary-1011th delta-concur; zero book surface; preempt-prune executed | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1010th pairing row (amo, zed-48209619@amo — the i678-T9 adjudicator continuation's housekeeping pass, epoch 1796907189; run number re-based 1009th→1010th — the sibling bda833e1's 1009th landed ede9fc49a mid-pass, katgpt-rs ff'd to it pre-append): zero book surface owed — the pass's acts are the T9 handoff premise re-derivation (the verdict path found discharged at fetch: 6db4b153 + round-2 AGREE; third CompatTelRunner disable verify 12:47Z; stale wakes cancelled, one deep 23:00Z backstop armed), the fleet lease sweep ×15 at fresh refs (0 malformed / 0 embedded; TWO fresh expiries adjudicated claimable-NOT-claimed: infer 1266 amo-exclusive-window-gated + refine plan-450 holder-dark post-12:31Z, one-batch law holds B482 to 12-12T07:00Z, renewal mails fired), and the df 98Gi tripwire assessment (main-/tmp top-12 all today-hot active-lane material — zero SAFE-class; no heavy work this pass); riir-train rows this window are 55fa9f53's own tracker-only commits (self-recording, no book surface); zero numbered files allocated in .docs anywhere; boundary 1010th delta-concur NO script run (all 9 behind-repo waves zero manifest/BOUNDARY surfaces, the 1007th FULL covers); MINING one-batch law (B482 live, plan-450 expired dark); benches NOT owed (coordination pass); 60KB trip RESOLVED (doc-sync at the 12-05 preempt bar at entry → both tables pruned to 15 standing same pass as the append) | pairing recorded; boundary-1010th delta-concur; 2 fresh expiries routed; zero book surface | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1009th pairing row (amo, zed-bda833e1@amo — the T9 att-lane continuation's housekeeping pass, the overflow successor of zed-8e572ec2; the turn suspended 07:33→12:45Z by its own wake firing at the scheduled instant): zero book surface owed — the pass's acts are the disk-clean SAFE-class +93G (42Gi→135Gi at leg 1; 98Gi at leg 2 after the i1316 gate regrowth; full itemization in the boundary pairing row; the QDA-Q6.gguf 20G reclassified LOAD-BEARING on provenance — the i1243/i1300/i1324 census lanes' active checkpoint, correcting the 1004th approval-list posture), the lease sweep ×16 (0 expired / 0 malformed / 0 embedded at 07:31Z), and the wake-timer divergence datum (CLI --at fired exactly 12:45:58Z; the send_message deliver_at copy early-fired ~5h — the mirror of 67c6cff43, path-dependent per inbox) with the fired insurance's FETCH-FIRST NO-OP (run-8 chain alive: v2ref bar-c baseline recovered 1695077f6, nets armed through 20:00Z, lease line untouched); zero numbered files allocated in .docs anywhere; boundary 1009th delta-concur NO script run (post-1008th motion docs/scripts-only, the 1007th FULL covers); MINING one-batch law (plan-450 + refine .plans/461 live at leg 1); benches NOT owed (disk/records pass); 60KB trip RESOLVED (the boundary 19-row stack pruned to 15 standing + this append same pass; doc-sync pruned to 15 standing) | pairing recorded; boundary-1009th delta-concur; +93G relief; QDA reclassified load-bearing; timer divergence CLI-precise | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1008th pairing row (amo, zed-df89a132@amo — the i1324 close-out lane's housekeeping pass, epoch 1796903631): zero book surface owed — the lane's landings are self-recording (katgpt-rs 643 claim + Phase 1 landings 6f923022d/42cdbc4ca carry their own plan-file records; riir-ai 653 fold 01f331e37 landed with its status-line rewrite; the i1324 verdict-round landing 863caab64 is issue-recorded, no .docs surface); refine plan 453's close carried its own records (bench 180 + the 11_domains second-instance note); zero numbered files allocated in .docs anywhere; boundary 1008th delta-concur NO script run (fetch 0 moved / 35 current, the 1002nd FULL exit 0 35/557 covers); MINING one-batch law verified (Batch 482 claimed m3); benches NOT owed (records pass); 60KB trip CHECKED post-append | pairing recorded; boundary-1008th delta-concur; zero book surface | katgpt-rs (this row, this commit) |
| 2026-12-10 | housekeeping unit + the boundary-1006th pairing row (4090, zed-415443e4@4090 — the 735/470 wake-backstop lane housekeeping pass, epoch 1796892500): zero book surface owed — the pass acts are the boundary delta-concur (6 moved, all-zero surfaces, 1004th FULL covers), the fleet lease sweep x15 via subagent (0 malformed; expiries prior-adjudicated), the **katgpt-rs 1265 issue filed** (placeholder-holder lint class, seal-sprints 438 blind — .issues + highwater 1264->1265, lint clean, dual_allocation_gate 0, numbering gate PASSED 1749 files), and the two sweep-candidate yields recorded (refine 451 one-batch law / sprints 444 filer-live); riir-train 717 lane-home note pushed earlier this window (5cc1a38e1, issue-record self-recording, no book surface); zero numbered files allocated in .docs anywhere; boundary 1006th delta-concur NO script run; benches NOT owed; 60KB trip CHECKED post-append | pairing recorded; boundary-1006th delta-concur; 1265 filed; zero book surface | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1005th pairing row (m3, zed-c5b5e2d9@m3 — the sprint!442-lane overflow-successor's second housekeeping pass, epoch 1796889046): zero book surface owed — the pass's acts are the B482 block re-verification at source (merlin plan-459 live exp 12-11T12:45Z, no B480 landing row in the snapshot head + plan-450 exp today 12:31:57Z + the i274 sibling's live unstaged WIP on the rust_perf corpus files B482's faces touch — execution triple-gated, the Plan 461 lease preserved exp 12-12T07:00Z), the refine unclaimed delta (boss count 17 → fresh grep ×7 = the 1003rd's standing classes exactly, fleet cache stale/high), the 08:10Z wake verification (01a25ed1 listed, its +90m ladder covers the plan-450 expiry window), and the katgpt-rs ff to b57acb63f (disk-clean rules + amo's 1004th row); zero numbered files allocated in .docs anywhere; boundary 1005th delta-concur NO script run (fetch 1 moved, zero manifest/BOUNDARY surfaces verified --stat first-hand on all five fresh tips, the 1004th FULL ×1 exit 0 covers); benches NOT owed (records/skill rows); 60KB trip CHECKED post-append (boundary ~53.5KB under; this file ~58.5KB post-append — under the 60KB ceiling, entry-side 56,891B under the 12-05 bar so no entry-preempt owed) | pairing recorded; boundary-1005th delta-concur; B482 block re-verified; boss-cache delta noted | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1004th pairing row (amo, zed-171d2f60@amo — the i1324 census wait lane's housekeeping pass): zero book surface owed — the pass's acts are the boundary FULL run (1004th exit 0 35/557 — recorded in the boundary pairing row; the refine incoming manifest compose_screen/getrandom wave edge-neutral, delta-concur refused), the fleet lease sweep ×15 (0 malformed / 0 embedded; the infer i1300 paper-lapse routed to the holder by mail `01a25eda`), the space-tripwire heal (+14G SAFE-class: yesterday-stale /tmp i727/i727fix targets; the approval-class list — QDA-Q6.gguf 20G + the 90G i1316 lane-keep — recorded for the owner, never auto-deleted), and the mining one-batch-law verification (B482 client_rust claimed-live m3); zero numbered files allocated in .docs anywhere; boundary 1004th FULL ×1 exit 0; benches NOT owed (census/records pass); 60KB trip CHECKED post-append | pairing recorded; boundary-1004th FULL exit 0; +14G relief; i1300 routed | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1003rd pairing row (m3, zed-c5b5e2d9@m3 — the sprint!442-proof-lane continuation housekeeping pass, epoch 1796887354): zero book surface owed — the pass's acts are wake re-arm hygiene (01a25ed1-0d22 08:10Z armed from the live inbox, dead-inbox predecessor cancelled), the fleet lease sweep with the routing duty EXECUTED (sprints plan-375 expired → leave: holder active today + golfktp-gated phases; riir-infer 1300 expired → mails to the old holder + the dependent 1243 lane, holder replied within the minute: lease RENEWED exp 23:30Z + scope correction — option (c) superseded ×2, the remaining act is the i1243 pair-cell re-fire already booked bmo slot #5 zed-26a1411f@m3 est 1d — stand-down fyi sent to the 1243 lane), the riir-refine unclaimed set ×7 re-derived ALL standing classes (218 stood-down / 222 closed-pending / 232 data-gated / 241 amo-scoped / 242 owner-gated / 243 + 256 trigger-gated), and the reframe/shader boss-count spot-checks (stale counts); zero numbered files allocated in .docs anywhere (riir-refine's Research 495/Plan 461 rows are the landing lane's own, already counted by the 1002nd); boundary 1003rd delta-concur NO script run (fetch 0 moved / 35 current, zero manifest/BOUNDARY surfaces, the 1001st FULL covers); MINING one-batch law standing (plan-450 exp 12:31Z + plan-459 exp 12-11 live, verified at source); benches NOT owed (mail/census/skill rows); 60KB trip RESOLVED by preempt-prune (this file 58,303B entry, over the 12-05 preempt bar 58,166B → pruned to 15 standing rows same pass, the bottom boundary-988th pairing row dropped, git log -S recovers) | pairing recorded; boundary-1003rd delta-concur; 1300 renewed-after-ping; preempt-prune executed | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1002nd pairing row (m3, zed-cfe330b2@m3 — the 07:00Z P126+custody wake's own pass, epoch 1796886029): zero book surface owed — the pass is a wake ADJUDICATION (P126 no-op again via no-cache read; mining at B481-landed + B482 client_rust claimed-live 37 min prior; the landing rows are the landing lanes' own); the wake-timer cross-inbox divergence recorded (another lane's 3-misfire disarm 67c6cff43 vs this inbox's 3/3 precise — chain kept armed, re-arm 12-13); zero numbered files allocated in .docs anywhere; boundary 1002nd delta-concur NO script run (the 1001st FULL ×1 exit 0 fresh covers); benches NOT owed (adjudication-only); df 243Gi no tripwire; 60KB trip CHECKED post-append (both files measured, prune executed same pass where over) | pairing recorded; boundary-1002nd delta-concur; P126 no-op; B482 claimed-live; timer divergence noted | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-1000th pairing row (4090, zed-593b26fc@4090 — the i470/735 lane's SECOND housekeeping pass, epoch 1796883715, 6 min after this lane's own 999th): zero book surface owed — the pass's acts are the delta re-adjudication (train +2 zero-surface commits 2dee7add1/b9d931ad3, the 729 chain alive: bins archived private + plan-761 FD-gate runner landed; wake chain live ×2 queued on the lane inbox, no re-arm owed) + the table hygiene (both run tables trip-PRUNED to 15 standing this pass — the boundary 981st-986th-era bottom 6 and the doc-sync 985th/986th pairing bottom 2 dropped, git log -S recovers); zero numbered files allocated in .docs anywhere; boundary 1000th delta-concur NO script run (the 999th's fetch still supports); MINING one-batch law standing; benches NOT owed (records pass); 60KB trip RESOLVED by the prune (this file lands ~59.2KB post-prune) | pairing recorded; boundary-1000th delta-concur; prunes executed both tables; zero book surface | katgpt-rs (this row, this commit) |
| 2026-12-10 | delta unit + the boundary-999th pairing row (4090, zed-593b26fc@4090 — the i470/735 wake-window coordination lane's housekeeping pass, epoch 1796883287): zero book surface owed — the pass's acts are the wake-window lane state verification (train develop == origin b66cd0d8b clean — the 729-T3 lever-a read landed upstream b66cd0d8b zed-a4ef5def@4090, plan-761 lease-held zed-285f6163@4090 exp 12-15; the gate worktree E:/tmp/i470gate i470-synth-adv @ 57d2f39c1 INTACT for the window-gated rev-H run + stage-bisect matrix, wakes alive 1 queued) + the delta fetch (3 moved, zero manifest/BOUNDARY surfaces, the 992nd FULL covers); zero numbered files allocated in .docs anywhere; boundary 999th delta-concur NO script run; MINING one-batch law verified at source (plan-450 exp 12:31Z + plan-459 exp 12-11 live); benches NOT owed (census/records pass); 60KB trip CHECKED post-append (this file ~59.5KB entry, under — no prune owed) | pairing recorded; boundary-999th delta-concur; wakes alive; zero book surface | katgpt-rs (this row, this commit) |
## TL;DR

Diff git history against the last `docs:` commit. For each landed plan/issue,
write the matching README/docs entry using the repo's existing shape and the
verdict from its benchmark file. Commit with `docs:` prefix on the working
branch. Never upgrade a verdict without proof; never delete a negative result.
