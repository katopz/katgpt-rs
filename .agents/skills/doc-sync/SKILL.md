---
name: doc-sync
description: Synchronize each repo's `.docs/` and `README.md` with recently succeeded plans/issues/benchmarks by diffing git history against the last documented entry. Use after landing a GOAT-passing plan, closing a batch of issues, or quarterly as a doc-hygiene gate. Covers every workspace repo and knows each repo's doc layout + where to record what, including each repo's root BOUNDARY.md contract (drift rows vs issue state).
---

# doc-sync — Keep `.docs/` + `README.md` in sync with landed work

This skill brings a repo's documentation up to date with the work that has
**landed in git but not yet been written up**. It is the doc equivalent of a
`cargo doc` rebuild: the code shipped, now make the narrative match.

**Sibling, not a lane:** the seal-* comment gate is [`doc-sync-sge`](../../../seal-game-editor/.agents/skills/doc-sync-sge/SKILL.md)
(seal-game-editor — renamed from the formerly-colliding `doc-sync` name 2026-12-16; the
content is golfktp's, unchanged). Same three-kinds law — `sge`'s merge gate dispatches it
before the reviewers on every seal branch. This file carries NO comment-gate procedure;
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
| `zed` | flat numbered FILES (001–018, 033–043 — the vendored-editor lane records; number gaps are its own) | yes | same | develop |
| `riir-grams` | no `.docs/` — AGENTS.md/BOUNDARY.md-centric | yes | same | develop |
| `seal-sprints` | no `.docs/` — TASKS/DONE/HISTORY tracker, AGENTS.md-centric | yes | same | develop |
| `riir-react` | flat numbered FILES (none yet; proposal/plan/bench numbered dirs) | yes | same | develop |
| `riir-reframe` | flat numbered FILES (001_how_it_works_flow + its SVG figures) | yes | same | develop |
| `engramer-rs` | flat numbered FILES (001_runtime) | yes | .issues/.docs/.plans (no .benchmarks highwater) | main |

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
census-drift pass (riir-dao + seal-std corrected to flat numbered FILES, 4
missing workspace rows added, retirement flags added, the stale riir-train
branch lines corrected to the table's develop row).

| Date | Scope | Verdict | Record (primary fix commits) |
|---|---|---|---|
| 2026-12-19 | boundary-1199th pairing (m3, zed-91248421@m3 — the umbrella-deploy thread's post-handoff continuation): the pass's records self-land — the boundary-1199th delta-concur row IS the record (katgpt-rs, this row, this commit; NULL dep-surface window post-gitsync 39/0-moved; the pass's own edit = riir-dapps DEPLOY.md traps row `f1b1db0` docs-only — the handoff §5 advisory discharged: the bare-/tmp-worktree-dies-at-cargo-metadata trap folded into the §6 traps table); 0 .docs book surface owed (docs-only edit is itself the doc act; 0 numbered allocations → numbering gates n/a); queue sweep ×7 pools item-level 0 fresh claimable (5 expired all route-not-claim from their own files; refine-289 lapse wake armed 08:45Z); trip checked post-append [55,009B pre-append, under the 58,166B bar] | pairing recorded; advisory landed; 0 surface owed | riir-dapps f1b1db0 + katgpt-rs (this row, this commit) |
| 2026-12-19 | boundary-1198th pairing (4090, zed-676f95fe@4090, epoch ~1797695960 [05:19Z] — the post-762-fold housekeeping lane's pass): the pass's records self-land — the boundary-1198th delta-concur + scoped-train row IS the record (katgpt-rs, this row, this commit; scoped contract --repo riir-train EXIT 0, 34 cross-repo dep edges; the ONE dep-surface move = riir-train bcb6997da opt-in DL-QAT stochastic rounding, in-repo, zero new edges); the i747 probe row IS the riir-train record (state UNCHANGED + the Get-Volume-Free=0 tooling quirk recorded — Get-PSDrive the free-space authority; zero session-0 argless; gitsync SYNC DONE 05:18Z); 0 .docs book surface owed (riir-train's last docs commits are the Plan 431/473/Pixel records — nothing in this window's landed set is book-surface; the DL-QAT opt-in rides its own plan record; riir-train tree carries sibling WIP — 13 dirty .rs + untracked scratch, untouched, pathspec commits only); queue sweep ×9 boss pools post-gitsync: 0 fresh claimable [train 53 unclaimed all gated/dormant classes at the status census + 2 expired rig-gated route-not-claim; ai 1343 expired → claude-518@amo r3 in flight; remake 091 + sprints 514 expired route-not-claim per standing adjudications; dapps.wmigra-3 mirror artifact, main repo 174 landed-claimed; mining one-head ×2 live]; benches not owed (records-only pass); trip checked post-append [55,009B pre-append, under the 58,166B bar — no prune owed] | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) + riir-train (the 747 row, its own commit) |
| 2026-12-19 | boundary-1197th pairing (m3, the umbrella-engramer thread's housekeeping continuation): the pass's records self-land — the boundary-1197th delta-concur + scoped-dapps row IS the record (katgpt-rs, this row, this commit; scoped contract --repo riir-dapps EXIT 0, 31 cross-repo dep edges measured — the 40f4bb9c umbrella `#research` card is zero-dep content, the dep surface unmoved); 0 .docs book surface owed (riir-dapps is AGENTS.md-centric and the card self-documents in umbrella.rs module docs; no doc enumerates umbrella sections, nothing invalidated); queue sweep ×7 pools item-level post-gitsync (39 repos, 0 moved): 0 fresh claimable — [ai 1310/1343/1351 routed (golfktp lever bucket / claude-518@amo r3 adjudication in flight / sheriff+census lane, backstop wake armed); chain 190/194 owner-deploy-gated zero agent acts; refine 289 claimed codex-byte289@m3 lease lapsed 08:30Z no dead-proof → route-not-steal, 232 T3 gate PASSIVE (32 ev rows < the 200 matured bar), 241/242 gated; train 55 open files all BLOCKED/trigger-gated GPU-window lanes (4090 queue busy, 512's idle-window read stale 10-05); sprints 442/500/507/520/553 blocked-or-amo-job + GOLF owner; remake 0 unclaimed; mining head plan 559 live one-head zed-b559-lop3@4090 exp 12-20T04:45Z → mining NOT claimable]; df 414Gi no tripwire; benches not owed (records-only pass); trip checked post-append [53,479B pre-append, under the 58,166B bar — no prune owed] | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-19 | Boundary 1196, katgpt-rs | All 35 manifest names covered across 1,694 source files. No public API delta | d9f315214..43459d278 |
| 2026-12-18 | boundary-1195th pairing (amo, zed-467308db@amo, epoch 1797626189): the pass's records self-land — the boundary-1195th delta-concur row IS the record + the engramer-rs CENSUS FILL is this pass's one doc surface [shape-change-contract producer gap: engramer-rs registered workspace-wide [riir-ai BOUNDARY.md leaf row + the 1194th's FULL run] but absent from the census table — row added: flat numbered FILES (001_runtime), BOUNDARY.md, main branch, .issues/.docs/.plans highwaters, no .benchmarks highwater]; 0 other book surface owed (records-only delta-concur pass; the 1348 stale-tree-wall lesson rides the boundary row; no numbered allocations → numbering gates n/a); trip checked post-append [52,365B pre-append, under the 58,166B bar] | pairing recorded; census fill landed; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1193rd pairing (m3, zed-42403e4e@m3, epoch 1797617852 — the escalation-lane overflow-successor's housekeeping pass): the pass's records self-land — the boundary-1193rd delta-concur + 6-scoped-runs row IS the record (katgpt-rs, this row, this commit; trip checked: 57,776B pre-append at 15 rows → over the 60KB bar → prune-to-15 with the append, the bottom 1179th f3279482 row dropped behind its tombstone, 57,872B standing); 0 .docs book surface owed (records + mail-disposition pass — the seal-land escalation disposition IS .issues/518's own record, the escalation mails are agent-mail receipts; 0 numbered allocations → numbering gates n/a; df 406Gi no tripwire; refine behind-2 dirty [sibling WIP .plans/568] reported not pulled; queue sweep 0 fresh claimable item-level, mining head 559 live one-head) | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-18 | delta unit + the boundary-1192nd pairing row (m3, zed-77cf90da@m3, epoch 1797610459 — the orchestrator-wake housekeeping pass [watch-87@amo all-clear mail]): zero book surface owed beyond the pass's own records — lease sweep ×4 pools canonical FIRST-HAND (sprints 15 live / 1 expired [537 boss@amo, routed-to-amo → renew-or-fold mailed, not a steal], riir-ai 4/1 [655 zed-7203ea11@amo, the documented daily-renewal quiet-window park chain → renew-or-fold mailed], remake 1/0, refine 3/0; 0 malformed/embedded/placeholder); mining heads LIVE at source (plan 559 claimed zed-b559-lop3@4090 exp 12-20T04:45Z; plans 565–569 all Closed with folded leases — Research 569–574 records); sprint!470 RESOLVED fleet-side (file closed+removed, HISTORY row 229 the 12-14 closure); the orchestrator's two stale datums adjudicated + disposition mailed 01a27995 (ai-1316 committed+live-leased; no cargo on m3); df 413Gi no tripwire; benches NOT owed (docs/lease-only); trip PREEMPT-PRUNED this table pre-append (21 rows incl. append → the bottom 7 pairing rows dropped [1177th/1176th/1175th/1173rd/1170th/1169th ×2], 15 standing incl. this one; git log -S recovers) | pairing recorded; 470 resolved; 2 stale datums corrected; 0 fresh claimable | katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1190th pairing, m3 | 35 members and 1587 Rust source files under crate src trees. Updated the Plan 644 entry with pack reuse and the separate Research 710 proxy tradeoff. | katgpt-rs 5f2ae593f |
| 2026-12-18 | boundary-1189th pairing (4090, zed-782ee8b1@4090, epoch 1797589053): the pass's records self-land — the boundary-1189th delta-concur + 2-scoped-runs row IS the record (katgpt-rs, this row, this commit; trip checked post-append: prune executed, the bottom 1176th dropped, git log -S recovers); 0 .docs book surface owed (records-only delta-concur pass — dep-surface delta TWO plan-537 moves both scoped EXIT 0 [ai 8101993d2 + seal-remake f91d8f9eb] post-gitsync 10:05:53Z; fresh records adjudicated item-level [refine Issue 292 filing-leased + live worktree flux route-not-steal + plans 563-565 Closed; infer 1341-1344 / train 750-753 live-lane self-records]; mining head 559 live one-head; react-002 routed to the 89b6b34b 14:20Z re-check; B556's records self-land in refine [snapshot LANDED row + Research 566 + plan 558 CLOSED-LANDED]; no numbered allocations in this repo → numbering gates n/a) | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1188th pairing, m3 | 35 workspace members covered, 0 explicit bins, 1,587 crate source files | No code delta since b0d0d3534. Plan 644 records the opt-in boundary and Bench 1347. |
| 2026-12-18 | boundary-1187th pairing (4090, zed-7ec0c9dd@4090, epoch 1797578794): the pass's records self-land — the boundary-1187th delta-concur row IS the record (katgpt-rs, this row, this commit; trip checked post-append: 59,940B pre-append at 14 rows → over the 60KB bar → prune: the bottom 1173rd dropped, 14 rows standing); 0 .docs book surface owed (records-only delta-concur pass — dep-surface delta zero ×52 roots post-gitsync 07:24:26Z, fresh records zero, queue sweep 0 fresh claimable item-level [mining ×2 verified live from source incl. the Status-line-claim grep blind class; react-002 10:06Z wake re-arm + stand-down landed], no numbered allocations → numbering gates n/a); trip checked post-append [58,398B pre-append → over the 58,166B bar → prune: the bottom 9 pairings dropped (1168th–1159th), 17 rows standing incl. the dual-1169 pair] | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1185th pairing (4090, zed-140056f4@4090, epoch 1797577275): the pass's records self-land — the boundary-1185th delta-concur row IS the record (katgpt-rs, this row, this commit; trip checked post-append: 59,392B pre-append at 15 rows → over the 60KB bar → prune-to-15, the bottom 1170th tombstone dropped); 0 .docs book surface owed (records-only delta-concur pass — dep-surface delta zero ×18 roots post-gitsync 06:54:25Z, queue sweep 0 fresh claimable item-level [the four refine closed solo plans corrected to the keep-as-record convention; grams-002 live lease caught by the offset-spelling read], no numbered allocations → numbering gates n/a) | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1187th pairing (amo, zed-5c8f86c8@amo, wake epoch 1797601735): the pass's records self-land — Bench 771 + the plan-494 lease fold ARE the riir-train records (742ef27b1) + the i1334 lapse row IS the riir-infer record (b87db669) + the boundary-1187th delta-concur row IS the record (katgpt-rs, this row, this commit); 0 .docs book surface owed (a NEGATIVE result is load-bearing and recorded in the bench + plan per the anti-pattern rules — never deleted; 0 numbered allocations in this repo → numbering gates n/a); trip checked post-append [53,577B pre-append, under the 58,166B bar — no prune owed] | pairing recorded; 0 surface owed | riir-train 742ef27b1 + riir-infer b87db669 + katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1186th pairing (amo, zed-5c8f86c8@amo, epoch 1797577500): the pass's records self-land — the plan494 claim + harness restoration ARE the records (riir-train 2a9d0ea2e claim + 9a36bf144 reshape + 3fe752227 harness, all pushed) + the boundary-1186th delta-concur + scoped-run row IS the record (katgpt-rs, this row, this commit; prune-to-15 executed: the bottom 2 rows dropped); 0 .docs book surface owed (records + in-repo opt-in feature row + a cell in flight — the cell's bench record lands with the verdict; no numbered allocations in this repo → numbering gates n/a); trip checked post-append |
| 2026-12-18 | boundary-1184th pairing (4090, zed-a2b5cced@4090, epoch 1797576132): the pass's records self-land — the boundary-1184th delta-concur row IS the record (katgpt-rs, this row, this commit; trip checked: 57,621B pre-append at 15 rows → ~59.3KB est, under the 60KB bar, no prune owed); 0 .docs book surface owed (records-only delta-concur pass — dep-surface delta zero post-adjudication [wt725 worktree + pull mtimes only], queue sweep 0 fresh claimable, mining one-head ×2 live, no numbered allocations → numbering gates n/a) | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1183rd pairing (4090, zed-d5f01b7e@4090, epoch 1797575247): the pass's records self-land — the boundary-1183rd delta-concur + scoped-run row IS the record (katgpt-rs, this row, this commit; 1182nd row-collision DISCLOSED + renumbered per the 1176th convention — the concurrent b04823a6 landed its row mid-pass between my gitsync and this append, contents disjoint); 0 .docs book surface owed (records-only delta — the ONE dep-surface move [train-engine Cargo.toml, 725-lane T0 residual 365ef0775] adjudicated by the scoped contract run --repo riir-train EXIT 0; T5 Research 566 + the plan-558 succession are the b04823a6 lane's records [refine 96520cbf, NOT this pass's allocation]; 0 fresh claimable ×15 repos git-log-delta; no numbered allocations by THIS lane → numbering gates n/a); trip checked post-append [54,323B pre-append, under the 58,166B bar — no prune owed] | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1182nd pairing (4090, zed-b04823a6@4090, epoch 1797574887): the pass's records self-land — the B556 succession + T5 Research 566 ARE the record (riir-refine 96520cbf: plan-558 Status line rewritten to claimed zed-b04823a6@4090 exp 12-20T08:30Z with the chain 1f396ea7→a2b5cced→b04823a6, Research 566 authored + highwater 565→566 same commit [renumbered 560→566 at write time — siblings consumed 561–565, 560/562 pre-passed gaps; dual_allocation 0/0/0 + refine numbering gate PASS 1309 files / claim lint clean 543]) + the boundary-1182nd row IS the record (katgpt-rs, this row, this commit; scoped contract --repo riir-refine EXIT 0; trip: 61.5KB OVER the bar at 15 rows → prune-to-bar, the bottom 1170th+1171st rows tombstoned, 57,182B standing); 0 .docs book surface owed (records-only pass — the B556 count web already rode the authoring checkpoints 038033caf, the LANDED book flip rides T6); trip checked post-append | pairing recorded; B556 succession + T5 the record; 0 surface owed | riir-refine 96520cbf + katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1181st pairing (4090, zed-fd8a0d7f@4090, epoch 1797570522): the pass's records self-land — the plan-559 wake re-arm line IS the riir-refine record (6dcbe5f22) + the boundary-1181st delta-concur row IS the record (katgpt-rs, this row, this commit; trip corrected to verified truth at landing — entered 61.7KB at 15 rows, the row text's 16-rows/1176th figures were a misread, the successor executed the declared prune: the bottom 1169th row dropped, 14 standing, 59,275B, tombstone kept per the 8b0c10a47 convention); 0 .docs book surface owed (records-only pass, 0 fresh claimable, no numbered allocations → numbering gates n/a); trip checked post-append | pairing recorded; 0 surface owed | riir-refine 6dcbe5f22 + katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1180th pairing (m3, zed-thinmatmul-cont@m3, epoch 1797568868): the pass's records self-land — the boundary-1180th delta-concur row IS the record (katgpt-rs, this row, this commit); 0 .docs book surface owed (records-only delta-concur pass — dep-surface delta zero × every /Users/kat/git root + both fetch-moved repos' origin views [seal-sprints, riir-infer records-only], queue sweep delta-concur with the 1179th canonical + the two moved repos item-level at origin [live lanes' own records only, 0 fresh claimable], mining one-head law re-verified live from source [plan 559 → zed-b559-lop3@4090 exp 12-20T04:45Z + B556 plan 558 in-flight exp 12-20T03:20Z — mining NOT claimable], no numbered allocations → numbering gates n/a); trip checked post-append [52,617B pre-append, under the 58,166B bar — no prune owed] | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1179th pairing (4090, zed-f3279482@4090, epoch 1797567416): the pass's records self-land — the boundary-1179th delta-concur + scoped-run row IS the record (katgpt-rs, this row, this commit; the ONE dep-surface move [infer bytepatch projection_probe in-repo feature row] adjudicated by the scoped contract run EXIT 0); 0 .docs book surface owed (records-only window — refine Research 563 thinmatmul NEGATIVE + Plan 559/Research 561 staged by their own lanes, infer 1340 + sprints 552 claimed by their own lanes, all upstream records self-recorded; katgpt-rs plan 644 [fused chained head primitive, the Research 710 arc] allocated + updated mid-window by its OWN live lane 753a9db83 + 130ef46a7 — this lane allocated nothing, the gate re-run PASS as a check); queue sweep ×17 item-level post-gitsync: 4 expired rows adjudicated route-not-steal/by-design, 0 fresh claimable; trip checked post-append | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-18 | boundary-1178th pairing (4090, zed-1f396ea7@4090, epoch 1797564000): the pass's records self-land — the B556 mining claim IS the record (riir-refine be15324c8 claim + 67b2ba23f EOL-normalize + 5b581cba1 plan sweep-record, all pushed; plan-first 558; gates deferred behind the exclusive i727 sweep) + the boundary-1178th delta-concur row IS the record (katgpt-rs, this row, this commit; prune-to-15: the 1164th row dropped) + the ai-1316 r12 routing IS agent-mail receipts (fyi to both named holders, no wake); 0 .docs book surface owed (records-only delta-concur pass — dep-surface delta zero ×18 roots post-gitsync 03:19:16Z, queue sweep 0 fresh claimable beyond the pool this lane claimed, no numbered allocations in this repo → numbering gates n/a); trip checked post-append | pairing recorded; B556 claimed; 0 surface owed | riir-refine be15324c8 + 67b2ba23f + 5b581cba1 + katgpt-rs (this row, this commit) |


## TL;DR

Diff git history against the last `docs:` commit. For each landed plan/issue,
write the matching README/docs entry using the repo's existing shape and the
verdict from its benchmark file. Commit with `docs:` prefix on the working
branch. Never upgrade a verdict without proof; never delete a negative result.
