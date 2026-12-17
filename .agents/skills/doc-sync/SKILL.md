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
| 2026-12-17 | boundary-1152nd pairing (amo, zed-fe69bfbc@amo, epoch 1797513200): the pass's records self-land — the wake re-arm correction rides the plan-734 status line (riir-train `34a085875`, pushed; the alias-misdelivery cancel + the live-inbox re-arm ARE the record) and the boundary-1152nd delta-concur row IS the record (katgpt-rs, this row, this commit); the sweep's routing act [the 073 T3 record-debt mail to codex-spacing@m3] is an agent-mail receipt, not a repo record; 0 .docs book surface owed (records-only + queue-sweep pass, no numbered allocations; numbering gate riir-train PASS ×389 claim lint); trip checked post-append | pairing recorded; wake re-homed; 0 surface owed | riir-train 34a085875 + katgpt-rs (this row, this commit) |
| 2026-12-17 | Boundary 1151 on amo | All 35 katgpt-rs packages named in the book, 1694 tracked Rust files under src and crates/*/src, zero explicit binaries. Feature counts passed. No code delta since 3f8142a0b. riir-refine manual_find review recorded in 8da0c342. |
| 2026-12-17 | boundary-1150th pairing (m3, zed-47cb6ea9@m3, epoch 1797500873): the pass's records self-land — the HISTORY B548–551 compact wave row IS the doc surface for the post-547 landings (riir-refine `526335890`, pushed) and the 12-17 delta-sweep staging row rides `.distill/001` (`f75b5530c`, pushed); the 1147th's compact-wave precedent extended to the new batches; numbering gate riir-refine PASS first-hand (1283 files, 0 stale allocators, claim lint clean ×533); 0 book surface otherwise owed (corpus+records pass); trip checked post-append | pairing recorded; wave row + sweep staged | riir-refine 526335890 + f75b5530c + katgpt-rs (this row, this commit) |
| 2026-12-17 | 1149th · amo · katgpt-rs and riir-refine | Maximin covered in 3f8142a0b. Clippy sorting guards documented. | riir-refine 7c1bafab, Research 545. |
| 2026-12-17 | 1148th · katgpt-rs and Zed | 35 root workspace packages covered, 37 documentation checks passed on host | Zed `bab7eebb50` maps 266 packages and 18 explicit binaries. Issue 1278 receipt `a3ff1dff8` moved to the audit index. |
| 2026-12-17 | boundary-1145th pairing (m3, zed-31b1d0e7@m3, epoch 1797470454): the B546 mining landing's records self-land — the count web IS the doc surface (AGENTS §Role rust_perf 693 + README table + .docs/11_domains/rust_perf.md batch rows + health_views perf/total pins + tests_02/04/05/06 + kernel tests.rs witness + pins_manifest 693/515, all in the landing commit b81a462) + the plan-542 staging status/checkboxes + lease fold + the snapshot LANDED row ride the same commit; the claim commit c0d2f097 carries the lease line; 0 .docs book surface otherwise owed (corpus+records pass, no numbered allocations — the staging plan already exists); numbering gate riir-refine PASS (1268 files, 0 stale allocators, claim lint clean ×525); trip checked post-append | pairing recorded; B546 complete | riir-refine c0d2f097 + b81a462 + katgpt-rs (this row, this commit) |
| 2026-12-16 | doc-sync naming round-trip (m3, zed-GLM@m3): the owner DRY call — ONE doc-sync NAME in the fleet. The sge comment-gate skill (golfktp's, authored 2026-08-25) stays IN seal-game-editor but renamed `doc-sync-sge` (restored byte-identical from f64c3e23c + one provenance line; sge/code-reviewer/data-boundaries/git-workflow/AGENTS/regate.py references follow the rename; supersedes the interim deletion 32596281c). THIS skill stays capture-only — the interim two-lane router + the ported comment_gate.md lane were discarded UNCOMMITTED (never landed), one sibling pointer line added instead. The 2026-12-16 trigger amendment (281b22e3d: gated-cell trigger + riir-ai 04_supergoat_candidates Step-4 rule) stands. Global symlink ~/.agents/skills/doc-sync → here unchanged | two skills, two names, zero duplicated procedure | katgpt-rs (this row, this commit) + seal-game-editor 010723a95 (the rename merge) |
| 2026-12-16 | doc-sync trigger amendment (m3, zed-GLM@m3): the vibe_fallback class-gap — a landed gated cell (riir-ai Bench 1318 ALL PASS) on an opt-in tier with an OPEN carrier issue (ai 1330) and in-flight consumer wiring (sprint!528) matched NO standing trigger (no plan closed, no promotion), so the candidate doc was authored author-side (`riir-ai 60daf5651`, `.docs/04_supergoat_candidates/bytepatch_vibe_fallback.md` + index rows) instead of by a housekeeping pass; When-to-use gains the gated-cell trigger + the riir-ai Step-4 rule names `04_supergoat_candidates/` (doc shape + the two index rows + the mermaid convention); trip checked post-append | trigger amended; class closed | katgpt-rs (this row, this commit) + riir-ai 60daf5651 (the doc that prompted it) |
| 2026-12-16 | boundary-1142nd pairing (amo, zed-b9c3fde6@amo, epoch 1797426396): the pass's records self-land — the 720 steal fold + BOOKED row ride the issue file (riir-train abd2813d8 + 190c615f2) and the probe-wall filing IS the new numbered record (katgpt-rs 97054863f: issue 1278 + highwater 1277→1278, the bump rides the allocation commit per issue-1205); numbering gates riir-train PASS ×2 + katgpt-rs PASS (the 1273 write-time collision caught by the gate itself and repaired by same-session renumber to 1278 — the dual-allocation gate's design case); 0 .docs book surface owed (records-only pass, the issue file IS the record); trip checked post-append | pairing recorded; 1278 filed; booking landed | riir-train abd2813d8 + 190c615f2 + katgpt-rs 97054863f (this row, this commit) |
| 2026-12-16 | boundary-1141st pairing (amo, zed-f43d4a23@amo, epoch 1797424300): the pass's records self-land — the i666 claim lines + the T4 pre-registration ARE the records (riir-train 4e70bbc95 + 7c52eed3e + 8882dd483: issue 666 + plan 513 rows; the plan/issue files are the lane's ledger); the plan-513 malformed-claim line introduced by the claim commit was lint-caught and reshaped SAME-MINUTE (7c52eed3e — the prose-off-lease-line law, the blind class); numbering gate riir-train PASS; scoped boundary --repo riir-train exit 0 rides the paired 1141st row; 0 .docs book surface owed (records-only pass, no numbered allocations); trip checked post-append | pairing recorded; claim + pre-registration landed | riir-train 4e70bbc95/7c52eed3e/8882dd483 + katgpt-rs (this row, this commit) |
| 2026-12-16 | boundary-1140th pairing (m3, zed-bab30bdd@m3, epoch 1797401800): wake custody consolidated on continuation — the handoff MIGRATED the four predecessor wakes into the successor inbox (zed-bab30bdd: all six visible via `agent-mail scheduled --as`, predecessor inboxes empty — the DOA class did not fire this time; the four stale copies cancelled by id, exactly two remain: plan-521 primary 01a27d97-7381 → 15:50Z + backstop 01a27d97-2ded → 17:50Z); boundary FULL exit 0 38/569 rides this row; 0 .docs book surface owed (records-only pass, no numbered allocations → numbering gates n/a); trip checked post-append | pairing recorded; wake custody 6→2 | katgpt-rs (this row, this commit) |
| 2026-12-16 | boundary-1139th pairing (amo, zed-7f9ad280@amo, epoch 1797401300): the pass's records self-land — the boundary-1139th delta-concur row IS the record (katgpt-rs, this row, this commit); the pass's routing act [the ai-1336 lapse-custody wake 01a27d76 armed 09:05Z on the own live inbox, stale local-time twin 01a27d75 cross-referenced] is an agent-mail receipt, not a repo record; 0 .docs book surface owed (records-only + queue-sweep pass, no numbered allocations → numbering gates n/a); trip checked post-append | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-16 | boundary-1138th pairing (m3, zed-06dca408@m3, epoch 1797399600): the pass's records self-land — the 527 claim line + the four verdicts ride the issue file and the BATCH.md stale-row repair (census / the paws 503-506 line / the T-lanes row / the parked table / the 375-390 row / riir-ai 1322 / the landed-log 12-16 row) is the tracker surface, both seal-sprints commits; 0 .docs book surface owed (records-only + queue-sweep pass, no numbered allocations → numbering gates n/a); trip checked post-append | pairing recorded; 527 + BATCH.md repaired | seal-sprints (this row, this commit) + katgpt-rs (this row, this commit) |
| 2026-12-16 | boundary-1136th pairing (amo, zed-f4792939@amo, epoch 1797386600): the pass's records self-land — the boundary-1136th delta-concur row IS the record (katgpt-rs, this row, this commit); the pass's routing act [the i725 lapse-custody wake 01a27c96 armed 03:50Z on the own live inbox] is an agent-mail receipt, not a repo record; 0 .docs book surface owed (records-only + queue-sweep pass, no numbered allocations → numbering gates n/a); trip checked post-append | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-16 | boundary-1135th pairing (amo, zed-084f9d6c@amo, epoch 1797386100): the pass's records self-land — the boundary-1135th delta-concur row IS the record (katgpt-rs, this row, this commit); the pass's routing act [the i1316 renew-or-fold mail 01a27c90 to zed-19bc598a@amo] is an agent-mail receipt, not a repo record; 0 .docs book surface owed (records-only + queue-sweep pass, no numbered allocations → numbering gates n/a); trip checked post-append | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-16 | boundary-1134th pairing (amo, zed-3ce5c5fa@amo, epoch 1797385832): the predecessor pass's records self-land — i1243's T5 checklist check-off rides the issue file (riir-infer `44d062c9`, one .issues file 3 checkbox lines; the issue row IS the record); numbering gate riir-infer PASS first-hand (371 files, 0 stale allocators, claim lint clean over 53); boundary FULL exit 0 36/566 rides the paired 1134th row; 0 .docs book surface otherwise owed (records-only pass, no numbered allocations); trip checked post-append | pairing recorded; 0 surface owed; infer numbering PASS | riir-infer 44d062c9 + katgpt-rs (this row, this commit) |
| 2026-12-16 | boundary-1133th pairing (amo, zed-93d0158e@amo, epoch 1797384300): the pass's records self-land — the four record commits ARE the surfaces (riir-train `440fa7ebd` issue-row fixes; riir-chain `51072396` status/readback rows + the .highwater repair; riir-ai `883b5e170` the i1310 readback row); numbering gates train PASS + ai PASS + chain FAIL→REPAIRED (the 350→351 bump rides the same commit, issue-1205 class, found by this pass's gate run); 0 .docs book surface otherwise owed; trip checked post-append | pairing recorded; chain counter repaired | riir-train 440fa7ebd + riir-chain 51072396 + riir-ai 883b5e170 + katgpt-rs (this row, this commit) |
| 2026-12-16 | boundary-1132th pairing (amo, zed-7657c207@amo, epoch 1797383856): the pass's records self-land — i241 pass #13 rides the issue file (riir-refine `f6359442`: 40.3G executed 96→135Gi, the UTC-mtime trap disclosed; the issue row IS the record) + the boundary-1132th delta-concur row (katgpt-rs `6dc499d6b`); 0 .docs book surface otherwise owed (records-only + fleet-sweep pass, no numbered allocations → numbering gates n/a); trip checked post-append | pairing recorded; 0 surface owed | riir-refine f6359442 + katgpt-rs 6dc499d6b (this row, this commit) |
| 2026-12-16 | boundary-1130th pairing (amo, zed-48d34b4b@amo, epoch 1797381000): the pass's records self-land — plan-536 authoring IN-FLIGHT (records dirty, unlanded = the speculative anti-pattern, no book surface by design; the batch self-records at T5 landing via the count web + snapshot row) + katgpt-rs 644 leftover-box fold `3db44bbcd` (closed-plan bookkeeping, status line already honest); 0 .docs book surface otherwise owed; numbering gates n/a (no numbered allocations this pass); trip checked post-append | pairing recorded; 0 surface owed; 644 folded | katgpt-rs 3db44bbcd (this row, this commit) |
| 2026-12-15 | boundary-1129th pairing (amo, zed-e2cf4a8c@amo, epoch 1797366222): the B503-slice-2 records self-land — the corpus count web IS the doc surface (AGENTS §Role kernel 1247→1249 + perf 685→687 + README table + .docs/11_domains/kernel_opt.md + rust_perf.md batch rows, all in the landing commit 2981e09e) + the plan-481 lease fold + research-509 BATCH-COMPLETE status + the snapshot LANDED row (2981e09e/d5be5b28/c9379776); 0 .docs book surface otherwise owed; numbering gates riir-refine PASS; trip checked post-append | pairing recorded; B503 slice 2 complete | riir-refine 2981e09e + d5be5b28 + c9379776 + katgpt-rs (this row, this commit) |
| 2026-12-15 | boundary-1128th pairing (amo, zed-24c2a5ad@amo, epoch 1797351335): the pass's records self-land — the i1326 claim renewal row rides the issue file (riir-ai `7f43fc074`, pushed pre-handoff; the issue file + its live lease = the record); 0 .docs book surface otherwise owed (records-only + queue-sweep pass, zero .docs claims, no numbered allocations → numbering gates n/a); trip checked post-append | pairing recorded; the lease-renewal issue row = the record | riir-ai 7f43fc074 + katgpt-rs (this row, this commit) |
| 2026-12-15 | boundary-1124th pairing (m3, the sprint-475 post-lane housekeeping continuation): ONE surface — seal-sprints plan 109's line-2 status law restored (the 2026-11-30 owner ruling surfaced to the top; the superseded mid-file status paragraph left in place as the arc record); seal-sprints doc baseline CLEAN (HEAD and the last 10 commits are all `docs:` record commits — every recent landing self-recorded); numbering gate seal-sprints PASS (212 files, 0 stale allocators, claim lint clean); trip checked post-append | pairing recorded; 109 status restored | seal-sprints `1fbdf89f` + katgpt-rs (this row, this commit) |
| 2026-12-15 | boundary-1123rd pairing (amo, zed-3fc40dc3@amo, epoch 1797273119): surfaces = the 287 closure (file removed + HISTORY row) + the B526 completion (T4 riders ×6 on 6 host files, T6 NO-GO record, T8 queue-snapshot LANDED row, plan 522 all-done) + the riir-infer 1179 archive pointer row; 0 .docs surface otherwise; trip checked post-append | pairing recorded; 287 closed + B526 completed | riir-refine 115ec2e0 + ec1c258a + riir-infer 52a1aa91 + katgpt-rs (this row) |
| 2026-12-15 | boundary-1123rd pairing + doc-sync (amo, zed-9771aeeb@amo — the sprint-292 idle-sweep fork-successor's mining lane, epoch 1797309600): ONE book surface landed — **Batch 529 / Plan 526 (the mlx-serve PR-1692 delta batch) LANDED in riir-refine** `efba0717` (rebased over `1f425659`, post-rebase lib 4185/4185): rust_perf 680→685 (entries_174 ×5, all suggestion-only NotBenchable-by-domain) + kernel 1245→1246 (entries_gpu_207 ×1, NotBenchable-by-platform) + faces ×3 count-neutral on gpu_148/gpu_126/gpu_97 + J annotations; T0 re-clone at pin 77306c71 all ten quotes EXACT; T1 reads ALL FIRED (E re-promoted per its pre-registered trigger — the source's own test pins the liveness law; F rule confirmed; I's face re-targeted to gpu_97 whose B242 joined-projection rule already owns the consumer axis); fixtures b529_perf 27/27 + b529 12/12 standalone debug AND -O BEFORE entry (the gate caught FOUR fixture-model defects); yield delta disclosed (6 rules vs the gate's pinned 3–4 — both T1 conditionals fired); count web one-landing complete + pins_manifest written (685/508 + 1246); boundary contract FULL run exit 0 (36 repos / 565 edges, zero new cross-repo deps — the batch is refine-internal); lease 526 closed with the fold-in; score-bench OWED to the next maintained-binary lane (corpus moved, disclosed); GOLF mis-delivery re-routed (the i1326 disposition request now at golfktp@m3 `01a27805-7dc7` after the golfktp@amo address resolved onto a live amo inbox, zed-f50f25f4 bounced it — the codex-429/HISTORY 8340eb43 class) | B529 landed + boundary clean + the run-log row | riir-refine efba0717 + fea9902f (the claim) + katgpt-rs (this row, this commit) |
| 2026-12-15 | Boundary 1122 pairing on m3 at cd3e7b396 | All 35 workspace members covered, 1,690 Rust source files, zero explicit binary targets. Feature counts and numbering passed. | No crate changes since book update ae7e5896f. |
| 2026-12-17 | boundary-1147th pairing (m3, zed-0c6056cf@m3, epoch 1797472527): the pass's unit = Batch 547 / Plan 542 T3 LANDED (riir-refine `0dba156c2`, entries_180 the capture-gating law, pre-reg r1 REVISE→r2 AGREE + landing r3 AGREE, session `0b4ab6c1`) — the batch's own count web one-landing IS the record (AGENTS + README + .docs/11_domains/rust_perf.md batch row + census + health_views + tests pins + pins_manifest 694/516 + mining snapshot LANDED row, all in the landing commit); 0 book surface otherwise owed (corpus-only delta, zero feature/README claims); the doc-sync gap found + owed: riir-refine HISTORY.md's newest row is 2026-12-15 while 12-15/16/17 landed B503s2/B526-530/B536/B538/B539/B541/B544-547 — the compact wave row landed riir-refine 1b47c9dea (the landing follow-up commit); trip checked post-append | pairing recorded; the wave row = the record | riir-refine 0dba156c2 + 1b47c9dea + katgpt-rs (this row, this commit) |
| 2026-12-15 | boundary-1119th pairing (amo, zed-05dd6a40@amo, epoch 1797306089): the i1333 landing's records self-land — Bench 1339 IS the record (cells + gates + the delegated-verdict AGREE fold), the issue files carry the status + lease-closed rows; ONE in-source book surface added: the bytepatch lib.rs scope section names the new decode_pack module (f55dfdb2); 0 .docs/ book surface otherwise (riir-infer's flat-file book holds no per-lane ledger); numbering gates riir-infer PASS ×2 (369→370 files, claim lint clean); trip checked post-append | pairing recorded; i1333 record = Bench 1339 + HISTORY row | riir-infer 08f3836c + ac74fd15 + f55dfdb2 + katgpt-rs (this row, this commit) |
| 2026-12-15 | boundary-1118th pairing (amo, zed-13406671@amo, epoch 1797304900): the pass's records self-land — the 1272 close's bench 1004 + HISTORY row + issue removal are the prior lane's own commit `4df6481ba` (develop, pushed); 0 book surface owed this pass (records-only + queue-sweep pass, zero .docs claims); the sweep adjudication + binary-rebuild custody ride the paired boundary-1118th row; trip checked post-append | pairing recorded; 0 surface owed | katgpt-rs (this row, this commit) |
| 2026-12-15 | boundary-1117th pairing (m3, zed-3ac2deff@m3, epoch 1797302900): the pass's unit = the i722 T2-join repair — the 722 issue file's dated repair row IS the record (the fix's shape, the four S15 arms, the intake provenance all in-issue; the join script carries its own module-doc mapping contract); 0 .docs/ book surface otherwise owed (a Python tool fix has no book claim); numbering gates n/a (no numbered allocations this pass); trip checked post-append | pairing recorded; the i722 repair row = the record | riir-train 27ad8d8dc + katgpt-rs (this row, this commit) |
| 2026-12-15 | boundary-1116th pairing (m3, zed-e5b6932f@m3, epoch 1797301400): the sprint!475 layer-2 pass's records self-land — the arm's cells carry their module-doc purpose lines in-source (hero_stalemate_tests.rs), the executed-arm record IS the GOLF row 55 EXECUTION STATE #4 (seal-sprints aa4da6fd, the paired boundary-1116th row's own act), the lease renewal 7 rides the 475 issue file (seal-sprints c7208640); 0 .docs/ book surface otherwise owed (state_tick.rs has no .docs/ claim; the composition-algebra of the fix is the row's own record); numbering gate seal-sprints PASS at the row's commit; trip checked post-append | pairing recorded; the executed-arm record = GOLF row 55 STATE #4 | riir-ai 9b620756e + seal-sprints aa4da6fd + c7208640 + katgpt-rs (this row, this commit) |
| 2026-12-15 | Boundary 1114 pairing on amo. All 35 workspace packages named in the book, 1690 Rust source files and no explicit bin rows. Updated doc_status_auditors.md for d3ebb0f42, scoped commands and incomplete audits. Feature count checks passed. |

## TL;DR

Diff git history against the last `docs:` commit. For each landed plan/issue,
write the matching README/docs entry using the repo's existing shape and the
verdict from its benchmark file. Commit with `docs:` prefix on the working
branch. Never upgrade a verdict without proof; never delete a negative result.
