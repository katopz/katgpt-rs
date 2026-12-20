# `#![cfg]`-gated targets that report a green `0 passed` — measurement record (Issue 713, closed 2026-09-03, file removed 2026-09-03)

Status: **historical record, and the sibling row is CLOSED.** Every katgpt-rs
task of Issue 713 landed. The row that stood open longest (**T3**, arming
sibling repos' load-bearing targets) was taken on 2026-09-06 rather than left
to owners: all 12 load-bearing SILENT-NOW targets across six repos are armed
and RUN — 49 assertions, 49 pass, 0 fail. See §T4e. Recover the full narrative with `git log --all -- '.issues/713_*.md'`
(last revision `651f118a`).

**Fix commits:** `4509b7d8` (instrument + first measurement) · `a2c8aa71`
(over-count by 48 fixed, pinned) · `180be9c5` + `1e4a52a` (T2: 39 katgpt-rs
gates armed) · `b59b20b3` → `83cb1d56` (T2b run, then its perf reds
**retracted** — sweep was in debug) · `6406f710` (T4: `cfg_gated_floor_gate.py`
+ the trigger-list fix) · `52eef429` (T6: `all_ignored_target_audit.py`; found
Issue 715) · `f84f5c7e` (T6 pin: reasonless `#[ignore]` at 0) · `345e301f` (T5:
the 21 "platform" targets were three classes) · `2272b262` (T4c: classifier
token set widened, 17 more targets armed) · `651f118a` (T3 table re-measured).
Same defect fixed one target at a time earlier: riir-train `5821cba9`,
riir-clippy `19beece`.

**Instruments (all still live):** `scripts/cfg_gated_target_audit.py` (report),
`scripts/cfg_gated_floor_gate.py` + `scripts/cfg_gated_floors.txt` (the gate,
a `docs_gate.sh` check), `scripts/all_ignored_target_audit.py` (report).

## The PROFILE dimension — a third kind, added 2026-09-03 (riir-ai `.issues/855` Class 2)

The report modelled two kinds of gate: **feature**-expressible (fixable with a
`required-features` row) and `target_os` / `miri` / `unix` / … (which cargo
cannot express). `debug_assertions` sat in the second list, pooled with the
platform predicates, and that pooling hid the worst case in the set.

**It is not a third bucket, it is a second DIMENSION**, and it is reported as
one — overlapping every existing class, `covered` included, so the partition
assertion is untouched. Two properties make it different from everything else
in `NON_FEATURE_PREDICATES`:

1. **Every other predicate is silent only in a configuration somebody CHOSE.**
   `target_os` needs the wrong platform; `miri` needs miri; a default-off
   feature needs `--no-default-features` typed. `not(debug_assertions)` is
   silent under **`cargo test`** — the default invocation, on the right
   machine, with no flags.
2. **It survives the fix.** Adding a `required-features` row moves a target
   into the `w/ req-f` column, which reads as protected. A profile-gated target
   is still a green zero in dev afterwards. Measured: **11 of the 133** already
   have their row.

### Read the DIRECTION, never the pooled total

Pooling the two halves would repeat the exact error this report already
documents for platform gates one axis over — they differ by the single token
`not(` and are opposite in severity. Measured over all 19 contract repos:

| shape | count | load-bearing | what it means |
|---|---:|---:|---|
| `not(debug_assertions)` | **130** | 26 | RELEASE-only: green zero on plain `cargo test` |
| `debug_assertions` | **3** | **3** | DEBUG-only: green zero under `--release` |

130 of the 133 are riir-ai, overwhelmingly `riir-gpu/tests/bench_*_g1.rs` —
GPU benches deliberately release-gated, which is defensible. What is not
defensible is that they are invisible to every dev-profile gate, which is how
riir-ai `.issues/855` Class 2's 18 release diagnostics sat unnoticed.

**The 3 debug-only ones are the sharper finding: all three are load-bearing,
and all three already carry `required-features`.** They are
`kimi_k3_g4_alloc_free.rs`, `steering_g5_zero_alloc.rs` and
`probe_684_topology_hotpath_alloc.rs` — alloc gates, necessarily debug-only
because the counters are. They vanish **exactly when someone follows
`.docs/10_audits/debug_release_profile_axis.md`'s rule to run gates in release**. The instruction and
the gate are in direct conflict, and nothing said so.

The fix pattern for that conflict is riir-ai `.issues/855` Class 3's: an alloc
budget and a wall-clock budget cannot be asserted in the same test, because no
single profile can observe both. Split them, `#[cfg_attr(…, ignore)]` each into
its own profile, and never stub the absent half to a fabricated zero (Issue
856). Measured there: 3 ms/cycle in debug against 14.35 µs in release, a 209×
profile artefact on a bar the code clears by 70×.

### How it is detected

`NOT_DEBUG_ASSERTIONS` matches the parenthesised form, so
`not(all(debug_assertions, …))` and a bare `debug_assertions` elsewhere in the
same cfg cannot be confused. `selftest()` pins it in **both** directions plus a
`not(target_os = …)` non-claim, because both failure modes are silent: a
matcher that stops seeing the term takes the column to a confident zero, and
one that fires on any file mentioning it makes the column unreadable.

### The PROFILE dimension has a DISGUISE, and it is better than a green zero

Everything above is about a green **zero** — a suspicious-looking number that a
careful reader can catch. The profile dimension also produces a green **non-zero
result that names the very file it did not compile**, which nothing above warns
about. Measured 2026-09-04 (riir-ai Issue 769 T10 P4,
`riir-gpu/tests/bench_777_ane_gpu_in_hybrid.rs`, `#![cfg(all(…,
not(debug_assertions)))]`):

```
cargo clippy -p riir-gpu --features ane_prefill,metal_tensor_gemm \
      --test bench_777_ane_gpu_in_hybrid
  → Finished in 0.3s
  → warning: `riir-gpu` (test "bench_777_ane_gpu_in_hybrid") generated 16 warnings
  →   16 × doc_list_item_overindented, each citing this file's own line numbers
```

**Nothing in that output compiled.** `//!` module doc comments precede the
`#![cfg]` attribute, so clippy lints the doc block whether or not the body is
configured in — and the summary line credits the target by name. Proven by
canary rather than inferred: appending `fn c() -> i32 { "s" }` to the file
**passes** in dev and errors `E0308` under `--release`. That run was written up
as "compile-verified" in a bench record and a commit message on this evidence;
the correction is in riir-ai `.benchmarks/856`.

**So a doc-only finding set is evidence the body was SKIPPED, not that the body
is clean** — `doc_list_item_overindented`, `doc_lazy_continuation`,
`empty_line_after_outer_attr` and friends are exactly the lints that survive an
empty compilation unit. Two rules follow: never accept a lint run as a compile
check for a profile-gated target without a planted-error canary, and read
`Finished in <1s` on a target you just edited as the primary tell (a real
compile of a bench harness is tens of seconds).


## The shape

A test file opening with `#![cfg(feature = "x")]` compiles to an **empty
binary** when `x` is off. Cargo prints `running 0 tests` / `ok. 0 passed` and
**exits 0** — byte-for-byte a real pass. `required-features` changes that to
`error: target … requires the features: x` (exit 101). **The `#![cfg]` protects
the COUNT; `required-features` protects the READER.** Both are needed.

Verified by execution, not inferred: riir-dapps `content_vessel` (a GOAT gate)
and riir-game-sdk `game_anticheat` both printed a green zero; on the fixed side
riir-clippy `t063_tpr_structure` errored without its feature and ran `1 passed`
with it.

## Measured — 19 repos, derived population (corrected figures)

| | count |
|---|---|
| targets scanned | 2,897 |
| carrying a whole-file `#![cfg]` | 1,740 |
| declaring `required-features` | 1,016 |
| **SILENT-NOW** — zeroes on a plain `cargo test` | **382** |
| latent — zeroes only under `--no-default-features` | 320 |
| platform `cfg` (cannot be `required-features`) | 21 |
| `any(...)` of features (cargo is AND-only) | 1 |

The five classes **partition** the 1,740 — and the partition held under a
*wrong* classifier (the first cut read 430 SILENT-NOW), so it proves the classes
are exhaustive, not that each is right. **Read the severity split, never the
pooled total:** default-on-gated targets still run on a plain `cargo test`;
default-off-gated ones report a green zero every time anyone names them.

## The lessons that generalise

1. **The auditor over-counted by 48** by keying declared targets on `name`
   against the filename stem, so a `[[test]]` row with an explicit `path` under a
   different name read as undeclared. "Fixing" those added a SECOND target for
   the same file. Found because the T2b sweep returned `NO-RESULT-LINE` on
   exactly those four. Pinned in `selftest()` with a temp crate.
2. **Run perf gates in `--release`.** T2b's first pass reported four reds and
   nearly filed two as perf regressions after three agreeing quiet re-runs
   (`fast_bpe_goat`: 388 s debug vs 15.6 s release). Ruling out the confounder
   you thought of says nothing about the one you didn't. All 39 pass in release.
   The one real find was Issue 714 (an alloc gate counting a sibling test),
   which reproduces in release — see
   [`alloc_gate_per_thread_counter.md`](alloc_gate_per_thread_counter.md).
3. **Two-sided pins.** `cfg_gated_floors.txt` carries ceilings
   (`max_load_bearing = 0`, `max_silent_now`, `max_reasonless_ignores = 0`) AND
   blindness floors (`min_targets`, `min_gated`, `min_ignore_targets`): a
   ceiling alone cannot fail once the instrument goes blind and reports zero.
   Canaried with a throwaway unarmed `*_goat.rs` (red on both ceilings, green
   on removal) and with the all-zeroes synthetic report (must fail both floors).
4. **The trigger list was the real hazard.** `docs_gate.yml`'s `paths` filter
   carried no `.rs` glob, so the gate could not have fired on the one push it
   exists for. Both hand-duplicated lists widened and asserted identical.
5. **A zero ceiling is only as wide as its classifier's vocabulary.** T4b built
   the load-bearing token matcher independently of the published ad-hoc grep;
   five of six disagreements were the matcher's misses (`g16f`/`g2p`/`g9gov`
   variant suffixes, the plural `drills`, the compound `regate`). Agreement
   licensed the pin. **T4c then showed they agreed on the wrong population:**
   the set did not know `*_correctness` / `*_alloc_check` / `*_determinism` /
   `*_equivalence` / `*_floor` / `*_grad_check`. Every candidate token was
   measured against all 2,157 workspace target names first:

   | token | newly classified | verdict |
   |---|---|---|
   | `alloc` | 36 | added (`*_alloc_check` is G4 here) |
   | `floor` | 15 | added (Report-the-Floor mandate) |
   | `grad` | 9 | added |
   | `determinism` | 6 | added |
   | `correctness` | 5 | added |
   | `equivalence` | 3 | added |
   | `soundness` | 1 | added |
   | `budget` | 5 | **rejected** — admits a sweep and a config |
   | `calibration` | 1 | **rejected** — names a record, not an assertion |
   | `check` | 13 | **rejected** — admits any smoke test |

   17 more katgpt-rs targets appeared, were armed, and ran in release: 45/45.
   Silently *unverified*, not broken. **Re-run this table when a new naming
   dialect appears** — a vocabulary gap is indistinguishable from a clean repo.
6. **T5:** the "21 platform-cfg targets" were 11 `not(wasm32)` (the inverse of a
   hazard), 8 `#![cfg(test)]` on integration targets (a **no-op**, confirmed by
   execution — cargo passes `--test`), and **2** riir-ai `wasm32`-only targets
   that no CI platform compiles. No new instrument needed; a two-row riir-ai
   owner call.
7. **T6, the second silent-zero shape:** a target whose every test is
   `#[ignore]`d prints `ok. 0 passed; N ignored` — and `required-features`
   cannot touch it. 244 such targets across 19 repos, 60 load-bearing by name,
   two of them (`bench_octopus_goat`, `bench_block_diagonal_goat`) not
   feature-gated at all. Deliberately a **report**: `#[ignore]` is the correct
   marker for a slow or hardware-gated test. The one defensible pin is *whether
   the source says why*: 27 reasonless `#[ignore]`s in katgpt-rs were given
   their file's already-documented reason (none invented), pinned at 0. The
   instrument had to be built twice — per-test attribute blocks resolved against
   the default closure, with an unsatisfied `any()` whole-file gate reported as
   its own ambiguous class rather than guessed. Executing `test_120_vpd_arena_goat`
   to confirm its count is what found Issue 715's two-day release break.

## T6 follow-up (2026-09-04) — the count moved and nothing said so

Item 7 above records "60 load-bearing" and `scripts/cfg_gated_floors.txt`
recorded "19 ALL-IGNORED (3 load-bearing)" for katgpt-rs. Re-measured the
next evening: **66 workspace-wide, 5 in katgpt-rs.** Neither number was
pinned, so neither moved.

The two katgpt-rs arrivals are not new `#[ignore]`s. They are
`velocity_field_disagreement_uq_floor.rs` and
`velocity_field_ensemble_uq_floor.rs`, which became load-bearing when T4c
widened `is_load_bearing` to the `floor` dialect — **the instrument working,
with nothing to report that it had.** Same shape as the T4c finding itself,
one axis over: the classifier got wider and the prose describing its output
did not.

### Both `*_uq_floor` rows were checked against their sources, and both are correct

They are 0-assertion, 41-println comparison tables — a "Report the Floor"
(Issue 010) *pre-validation*, not a gate — and neither rests a promotion on
an unasserted verdict:

| target | feature state | recorded verdict | promotion |
|---|---|---|---|
| `velocity_field_ensemble_uq_floor.rs` | `velocity_field_ensemble` **default-on** | `.benchmarks/376_uq_floor.md`: **BEATS FLOOR** on AR(1) | legitimate — Bench 376 states the primitive "currently makes NO UQ claim … this benchmark is a pre-validation, not a claim addition", so the UQ rule is not the gate its promotion rested on |
| `velocity_field_disagreement_uq_floor.rs` | `velocity_field_disagreement` **opt-in** | `.benchmarks/432_vfd_uq_floor.md`: **G2 FAILS** for the epistemic-UQ claim (λ\*=0 on both corpora; the AR(1) `BeatsFloor` is inherited from the ensemble's point forecast) | correct — Plan 432 T3.2 promotion **NOT EXECUTED**, ships as an opt-in non-UQ disagreement score |

The wider conformal-floor suite is genuinely armed — **11
`crates/katgpt-core/tests/conformal_*.rs` files, 50 tests, 108 assertions, and
exactly ONE `#[ignore]`** (in `conformal_karc_no_regression.rs`, i.e. a
`partial` row, not an ALL-IGNORED one). The two print-only tables are the
exception, and the exception is documented in both plans. Same conclusion as `.issues/714` T3
and T4c: **silently unverified, not silently broken.**

The other three katgpt-rs rows are equally justified, read out of their own
`#[ignore = "..."]` strings: two "pure measurement benchmark (no assertions),
slow in debug", and `test_120_vpd_arena_goat` at "1000 Bomber games per test —
minutes, not seconds".

### The pin: MEMBERSHIP, because the count genuinely is not gateable

`cfg_gated_floors.txt` argues that the ALL-IGNORED **count** cannot be gated —
`#[ignore]` is the right marker for a slow or hardware-gated test — and that is
correct. It is also incomplete: **a set is gateable where its cardinality is
not.** `scripts/all_ignored_load_bearing.txt` lists the five paths with each
one's own reason string, and `check_membership` in `cfg_gated_floor_gate.py`
reds on drift in *either* direction (a removal is good news and still needs the
pin updated — `scripts/repo_set.txt` discipline).

Three properties a count ceiling does not have, all canaried before landing
(arrival → exit 1, removal → exit 1, empty allowlist → exit 1, restored → 0):

1. A **sixth** row arriving reds the push that adds it, before its green
   `ok. 0 passed` is cited as promotion evidence.
2. A same-size **swap** fails. That is the AGENTS.md repo-set incident's lesson
   applied one axis over, and it is pinned as its own selftest case.
3. It is **self-protecting against blindness**: if the auditor's `#[test]` or
   `#[ignore]` recogniser regresses, the measured set empties and the gate reds
   on five removals. Every ceiling in this family passes when the instrument
   dies; this one cannot. An empty *allowlist* is refused for the mirror-image
   reason — otherwise a truncated pin file and a broken auditor would cancel.

Not added to `REQUIRED_PINS`: it is not an integer, and the int-pin selftest
drives every pin over a boundary a set does not have.

## T3 — DONE across every contract repo (2026-09-03). Load-bearing zero is now real.

No longer an owner call pending per sibling: the sweep was taken. **97 targets
armed across 6 repos**, every one classified LOAD-BEARING by
`scripts/cfg_gated_target_audit.py` — a name carrying `goat` / `gate` / `g<N>` /
`drill` / `proof` / `correctness` / `alloc_check` / `determinism` /
`equivalence` / `floor` / `grad_check`, i.e. a promotion or a safety claim rests
on its verdict.

| repo | load-bearing before | after | commit |
|---|---|---|---|
| riir-ai | 40 | **0** | `e1fa3858f` |
| riir-clippy | 18 | **0** | `883d536` |
| riir-chain | 16 | **0** | `0da394c9` |
| riir-train | 15 | **0** | `f998d552` |
| riir-game-sdk | 5 | **0** | `aa5d8af` + `e160e34` |
| riir-neuron-db | 3 | **0** | `6839a3b` |
| katgpt-rs | 0 | **0** | `180be9c5` (earlier) |

SILENT-NOW does **not** go to zero and should not: the residual 233 are targets
whose green zero nobody cites as evidence. Arming those is churn. The column
that mattered was always the load-bearing one.

**Verified, not assumed** — the two failure modes here are symmetric, and both
are silent. A row naming the wrong feature *keeps* the green zero; a row naming
a feature that merely compiles the file could still gate nothing.

1. **The row fires.** All 97 error with exit 101 and `requires the features: …`
   when named without them. The one apparent miss was instructive rather than
   real: `riir-chain-engine-bridge` is a **workspace-`exclude`d** crate, so
   `-p <name>` reports "did not match any packages" — the same rc=101, a
   completely different reason. Re-verified via its own manifest path. An
   exit code is not a diagnosis.
2. **The row names features that arm the gate, not features that silence it.**
   One armed target per repo re-run WITH its features in `--release`:

   | repo | target | result |
   |---|---|---|
   | riir-neuron-db | `lifecycle_goat_gates` | 3 passed |
   | riir-clippy | `sec_boundary_gate` | 2 passed |
   | riir-chain | `sufficiency_gates` | 12 passed |
   | riir-train | `schur_correctness` | 5 passed |
   | riir-ai | `rrf_fusion_goat` | 6 passed |

   Non-zero and green in every case — which is the whole point, since a
   *zero* here would mean the row had swapped one silent pass for another.

**Safety, checked before the batch rather than after:** this cannot red an
existing CI. `cargo test --workspace` silently SKIPS a target whose
required-features are off. riir-chain was the sharpest case — 9 of its 16
targets are also named explicitly in `scripts/test_gate.sh` rows carrying pinned
counts, and every one of those rows already passes a feature set that is a
superset of the row now declared, so no pinned count moves.

**One manifest was committed as a blob, not a worktree add.** A concurrent
session had an uncommitted `game_budgets` row in
`riir-game-sdk/crates/riir-e2e/Cargo.toml`. The commit is HEAD + my four rows
(`git hash-object -w` + `git update-index --cacheinfo`); their row stays
uncommitted and the worktree carries both, so nothing of theirs was swept and
nothing of mine reverts when they commit. Their own comment in that file had
explicitly deferred these four to this sweep.

## T4d (2026-09-06) — the fourth narrowness finding, and the first found by widening the POPULATION

T4c widened the vocabulary and found 17 more katgpt-rs targets. T4d changed
nothing about the vocabulary's *method* and everything about what it was
measured against: the classifier had only ever been run over **katgpt-rs**,
because `cfg_gated_floor_gate.py` is katgpt-rs-scoped. Run over all 16 repos
for the first time:

    silent_now_load_bearing = 0   in EVERY repo, over 261 SILENT-NOW targets

A zero that reads as "nobody ships a silent load-bearing gate" and means "the
classifier speaks one repo's dialect". The token set was validated against
**2,157 katgpt-rs-era target names**; the workspace corpus is **3,081**.

Six tokens and one compound were admitted after measuring every candidate
against the full corpus — `parity` (22 matches, all A-vs-B equivalence),
`integrity`, `roundtrip`, `monotonicity`, `reachability`, `exactness`, and the
adjacent-pair compound `spec_match` (39). The rejections carry as much weight
as the admissions and are reasoned in the source: `e2e` (83, the largest class)
names a SCOPE not a property; `cost`/`throughput`/`overhead`/`latency` name
MEASUREMENTS, the reason `calibration` was already rejected; `identity` is a
genuine homonym (4 of 6 are `signer_identity`, a domain noun).

**`spec_match` is why bigram support exists.** Neither half survives alone:
`spec` (49) is a homonym for **speculative** decoding in this very repo
(`spec_reconciliation_bench`, and a `_demo`), and `match` (49) admits
`attn_match_*` and `quest_match_tui`. The compound admits neither. Same
principle as `regate`, promoted from a one-off to a mechanism.

Result: workspace load-bearing SILENT-NOW **0 → 12**, and **two are
katgpt-rs's own** — `bridge_spec_match` and `pencil_spec_match`, both
auto-discovered with no `[[test]]` row, both compiling to an empty binary that
prints `ok. 0 passed` on a plain `cargo test`. The reason they hid is the sharp
part: this repo ships **seven** `*_spec_match` targets and **five were only
ever classified because they also carry `g1`**. The convention was always here;
the classifier saw it by accident.

Both katgpt-rs instances were then RUN at their own feature sets (isolated
`CARGO_TARGET_DIR`): **13 assertions, 13 pass, 0 fail** — the T3 outcome
(*silently unverified*), not riir-train `9da3420f`'s (silence hiding a real
failure). Both are Lean 4 proof-conformance spec-match tests, so what had never
executed was the check that the shipped code matches a formal proof. And
`bridge_spec_match`'s silence has a trap in it: `action_bridge` **is**
default-on in katgpt-core, but the test is gated on the ROOT crate's
same-named feature, which is not in the root's default — the functionality
ships enabled while its test compiles to nothing.

`max_load_bearing` was pinned at the measured **2** in the interim (a third
instance still reds the push that adds it) and returned to 0 in the arming
commit — Issue 728 T2, below.

## T4e (2026-09-06) — all 12 armed AND RUN, and the arming was not free

**Issue 728 is CLOSED.** Every load-bearing SILENT-NOW target in the workspace
is armed, and each was **run at its own feature set rather than merely armed**,
because arming alone converts a green zero into a skipped target and proves
nothing about the assertions inside. **49 assertions, 49 pass, 0 fail.**

| repo | targets | assertions | commit |
|---|---|---|---|
| riir-chain | `mnemonic_spec_match`, `signer_identity_spec_match`, `domain_registry_monotonicity_spec_match` | 9 + 7 + 9 = **25** | `81a00607` |
| katgpt-rs | `bridge_spec_match`, `pencil_spec_match` | 6 + 7 = **13** | this commit |
| riir-viewbridge | `net_ffi_roundtrip` | **10** | `d6f18f5` |
| riir-ai | `gemma4_q4k_gguf_parity`, `test_kimi_k3_gpu_forward_batched_parity`, `..._with_saved_parity` | 1 + 1 + 4 = **6** | `5a6ac2d2e` |
| riir-train | `plan354_t3_laprop_dispatch_parity`, `plan354_t4_laprop_parity` | 2 + 3 = **5** | `55754e7d` |
| riir-dapps | `kat_grant_reachability` (+ all 24 other silent targets) | **3** (25/25 BUILD) | `dd6261e` |

Workspace `silent_now` **261 → 225**, `load_bearing` **12 → 0 in all 16
repos** — and the sweep's `max_load_bearing` is now a **WALL**, not a ratchet.
Canaried by un-arming `bridge_spec_match`: the sweep reds on both the wall and
the `silent_now` ratchet, each naming its own assertion.

Two of the six repos' results are worth reading past the count. riir-ai's two
`#[ignore]`d GPU parity tests were **executed with `-- --ignored`** rather than
recorded as unrun — the ignore reason is *"requires GPU + the ~7 GB Gemma-4
GGUF"* and the M3 has both; Q4_K GEMV vs CPU f32 lands at `‖diff‖/‖y_cpu‖ =
0.0001%` over 230,400 blocks, Kimi-K3 batched forward at v1 `0.00e0` / v2
`4.77e-7`. And riir-dapps had **25 of 30 test targets** silent — the whole
repo's default test surface — so all 25 were armed, then checked with the
Issue 513 instrument: **25/25 BUILD at their own exact feature sets**.

### The finding: "arming cannot red an existing CI" is FALSE

AGENTS.md stated it, and it is a claim about *cargo*, not about gates. An empty
`#![cfg]`-gated binary prints `test result: ok. 0 passed`, so **any gate that
counts green test binaries counts it**. Arming removes the line and the count
falls. Three repos count that way (`grep -c '^test result: ok'` in
`ci_feature_guard.sh`): riir-auth (no gated targets, unaffected), riir-dapps
and riir-viewbridge — both reddened by a *one-row* arming:

| repo / layer | floor | before | after |
|---|---|---|---|
| riir-viewbridge L4 | `>= 13` | 13 | **12** (one row) |
| riir-dapps L2 | `>= 32` | 32 | **31** (one row) → **7** (all 25) |

Both floors' own failure message asks *"a target silently compiled to
nothing?"*, and both were **satisfied by exactly that**: riir-dapps' `>= 32`
was 25 empty binaries plus 7 real ones, and those 7 carry 111 passing tests.
The mechanism was pinned in a throwaway crate before either repo was touched —
one gated test, feature off, `grep -c '^test result: ok'` reads **3** with no
row and **2** with one.

The repair is not a re-pin. A **passed-test floor** beside the binary floor
cannot be satisfied by a target compiling to nothing (+1 binary, +0 passed);
both repos now carry one at every layer. What does *not* move: `--lib`-scoped
floors (riir-ai) and count-pinned rows that name a target **with** its features
(riir-chain `test_gate.sh`'s `mnemonic_spec_match` row, 9 — which is also the
proof that a target can be named by a suite and still print a green zero on a
plain `cargo test`).

## Why this is not `feature_isolation_gate.py` or `ci_feature_guard.sh`

Both mention `required-features` only incidentally; neither asks whether a
`#![cfg]`-gated target declares one. Related family: `.issues/705` (a gate that
passed over zero compiled units) and `.issues/706` (a compile surface in a
workflow nothing started) — **an instrument that cannot fail is not passing.**

## T4f (2026-09-09) — the THREAT dialect: names that say what the file defends AGAINST

Finding file: `.issues/741_load_bearing_vocabulary_misses_the_threat_dialect.md`,
filed 2026-09-09 and removed on resolution — **read it with
`git show d43a0dea:.issues/741_load_bearing_vocabulary_misses_the_threat_dialect.md`**
(the bare number "741" now belongs to the alloc-gates issue
`741_alloc_gates_only_measurable_in_a_profile_nobody_ships.md`, landed
`da498fa6`, by the blast-radius tiebreaker — the dual allocation was caught by
`numbering_gate.py` the same evening).

Every token admitted before this names a **property the file asserts**. An
entire naming convention names the **threat the file defends against** instead,
and the classifier read it 0/31: riir-game-sdk's `prod_l<tier>_<threat>` drill
suite classified as churn while `prod_l4_security_rejections` — same repo,
same directory, same tier, same purpose — classified because the author
happened to write "security". Measured over **2,328 test/bench target names in
27 repos** before anything was admitted. Adopting the ADMIT set moved
`silent_now_load_bearing` **0 → 0 workspace-wide** (Issue 728 T2 had already
armed everything visible) — **the counterfactual is the finding**: run the
widened classifier over riir-game-sdk's 31 names as they stood before `2380fc7`
and **11** light up load-bearing SILENT-NOW, against a `max_load_bearing = 0`
wall that stayed green throughout. Green today for a good reason, green
yesterday for a bad one; the gap reopens with the next `prod_l4_<threat>`
target.

ADMIT — every hit is a thing the file exists to FAIL on:

| token | hits | where | note |
|---|---|---|---|
| `forgery` | 2 | riir-chain `ledger_forgery`, riir-game-sdk `prod_l4_forgery_matrix` | both forgery-rejection |
| `mitm` | 1 | `prod_l4_cpi_mitm` | unambiguous by definition |
| `anticheat` | 1 | `game_anticheat` | unambiguous |
| `chaos` | 4 | riir-dapps ×2, riir-game-sdk ×2 | a chaos suite exists to fail on |
| `crash` | 4 | riir-chain ×2, riir-game-sdk ×2 | all crash-recovery |
| `agreement` | 4 | katgpt-rs, riir-ai, riir-clippy, riir-game-sdk | "two things must agree" — same family as the admitted `equivalence`/`parity` |
| `finiteness` | 2 | riir-chain `wire_finiteness_audit`, `prod_l4_finiteness_channels` | bounds assertions |
| `partition` | 1 | `prod_l3_partition_heal` | network sense; only hit |
| `sigkill` | 1 | `prod_l3_sigkill_drills` | already caught via `drill`; admitted for the bare-noun case |
| `overflow` | 1 | riir-chain `settlement_recipient_overflow` | arithmetic-overflow rejection |
| `fuzz` | 1 | riir-chain `ledger_conservation_fuzz` | already caught via `conservation` |

Bigrams (neither half admissible alone — the `spec_match` mechanism, three
more instances): `crash_replay`, `divergence_injection`, `front_run`.

REJECT — the measured homonyms, and the half worth more than the admissions
(this table is the artefact the next person does not have to re-derive):

| token | hits | why NOT |
|---|---|---|
| `replay` | 10 | includes **perf probes** — `bench_618_graph_replay_probe`, `probe_742_graph_replay`. Not gates. (`crash_replay` as a bigram carries the gated sense.) |
| `divergence` | 9 | usually a **measured quantity**, not a gated one — `k3_pause_logit_divergence_bench`, `bench_337_phase4_g7_persona_divergence`. (The bigram `divergence_injection` is a fault-injection drill.) |
| `injection` | 3 | also a bench **technique** — `triggered_injection_bench` |
| `rejection` | 1 | katgpt-rs `rejection_uniformity` is **rejection sampling** — a different word entirely |
| `watermark` | 2 | two senses: riir-chain `forensic_watermark` (steganographic) vs `prod_l2_watermark_agreement` (stream progress). `agreement` covers the gated one |
| `tamper`, `spoof`, `dos`, `adversar`, `byzantine`, `exploit` | 0 | a zero-hit token cannot be validated against homonyms. **Reserved, not admitted** — add one when its first real target arrives |

Post-adoption verification: `silent_now_load_bearing = 0` in every contract
repo, `scanned`/`gated` unchanged everywhere (no new findings — the 11 are
armed already). And the standing caveat this finding pins to the report's
reader: whether a green zero is *cited as evidence* is decided by
`is_load_bearing`, so "arming those is churn" and "the classifier cannot read
the name" are indistinguishable **from inside the report** — riir-game-sdk's
31 read as churn and 11 were not. A vocabulary widening is a report-changing
event even when every count it prints stays still.

## The SECOND spelling — `#[cfg(feature)] mod` as the whole body (Issue 856, closed 2026-09-19, file removed)

Everything above is about **one** spelling. A file whose entire body is

```rust
#[cfg(feature = "x")]
mod tests { … }
```

produces a byte-identical outcome — empty binary, `ok. 0 passed`, exit 0 — and
`cfg_gated_target_audit` could not see it. Its predicate was one regex,
`INNER_CFG`, whose comment reads *"`#![cfg(...)]` only — `#![allow]`, `#![doc]`
etc. are not gates"*. Read that carefully: it distinguishes `#![cfg]` from
*other inner attributes*. It never decided anything about the
outer-attribute-on-a-module form. **An UNSTATED blind spot, not a scoped
exclusion** — which is the worse of the two, because a stated exclusion is
re-readable and this one was invisible to every later reader, this document
included.

Found 2026-09-19 by the Issue 833 T2 per-target read:
`cargo test --release --test test_122_toast_goat` printed `running 0 tests`,
exit 0, in the middle of a run whose whole subject was reading the printed
value next to the bar. The audit's own summary line for this repo said
**`SILENT-NOW 0`** — the most reassuring cell in the table.

**Fix commits:** `4e2f28f2d` (classifier + the 12 rows + AGENTS.md) ·
`6399faf69` (the x86_64 floor check). Siblings: mmorpg-remake `964e780`,
mmorpg-editor `fbb5a931`.

### Measured, katgpt-rs

| column | before | after |
|---|---|---|
| gated | 615 | **641** (+26) |
| SILENT-NOW | **0** | **12** (7 load-bearing) |
| latent (default-on) | 98 | 105 |
| `any()` | 1 | 5 |
| w/ req-f | 515 | 518 → 530 after the rows |

The twelve armed rows hold **11+6+13+6+10+9+21+19+22+12+20+26 = 175
assertions** that had been reporting `ok. 0 passed` to anyone who invoked the
target by name. Seven of the twelve are `*_goat`/`goat_*`, i.e. the thing this
repo promotes features on.

### The predicate, and the three things it had to get right

**"The gated items are the WHOLE body", never "a `#[cfg] mod` exists".** The
second reads as the obvious widening and is the cries-wolf one — a file with
live `#[test]` fns outside a gated helper module is not zeroed. That negative
is not hypothetical: `tests/test_freeze_thaw.rs` carries four gated modules
**and an ungated `#[test] fn frozen_struct_sizes_reasonable` at line 302**, so
a plain `cargo test --test test_freeze_thaw` runs ONE test. It was inside the
filing session's own list of opt-in targets; the classifier says 14 rather
than 15, and the classifier is right.

Two extensions past "one mod", both reached by MEASUREMENT — 6 of the 27
candidates needed them:

1. **A RUN of gated modules is gated by `any(...)`, never `all(...)`.** The
   binary empties only when EVERY module is gated out. `all()` would have
   produced a wrong `required-features` row, which this repo calls strictly
   worse than a missing one. Four targets land in `any_of` — the class cargo's
   AND-only `required-features` genuinely cannot express — and NOT in the
   fixable list.
2. **A top-level `use` never makes a target non-empty**, because it cannot
   carry a `#[test]`. `tests/bench_dflare_modelless.rs` opens with nine
   individually-gated `use` lines, and a mod-only predicate rejects it for an
   item that can never be the reason a binary has tests.
   ⚠ STATED cost, pinned as an arm: an ungated non-`use`, non-test item (a
   helper `fn`, a `const`) still makes the file read NOT-zeroed. That
   UNDER-reports and never cries wolf, which is the direction this report
   chooses everywhere.

⛔ **The first cut returned `None` for EVERY file and looked exactly like the
defect it was repairing.** The module matcher was anchored `\A` and handed a
non-zero `pos`; `pattern.match(s, pos)` anchors at `pos` already, and a `\A`
in the pattern still means the start of the STRING. It was caught because the
summary line **did not move** — gated still 615 — not because anything failed.
The arm that pins it carries a `//!` preamble, since every real specimen opens
with one and the zero-offset form matched fine.

Every new rule is a canary, verified by perturbation rather than asserted:
`any(`→`all(` reds the run arm; accepting a sibling item reds the
ungated-`#[test]` negative; dropping the `use` skip reds the use-preamble arm;
removing the fall-through reds the headline arm.

### The same predicate was owed to a SECOND instrument

`cfg_row_implication_audit` — the check for a row that EXISTS and is WRONG —
carried its own private `#![cfg]` reader and would have checked **none** of
the twelve new rows. Shipping the repair in one instrument and not the family
is this workspace's most-repeated failure, so it shares `whole_body_cfg_mod`
now (515 → 529 rows with a readable leading cfg), with `any(...)` deliberately
excluded: a disjunction REQUIRES no single feature, so reading one there would
invent a finding demanding features the row must not name.

### Verification is BY THE COMPILER, in both directions

Neither static gate can tell *"names a feature that exists"* from *"names the
feature that gates the module"*. So each of the twelve was run:

- WITH its feature it BUILDS and lists a non-zero test count (the 175 above).
- WITHOUT it cargo **REFUSES by name** — `error: target … requires the
  features` — instead of printing the green zero. That second half is the
  whole purpose of the row and the half no static pass can see.

### The floors moved exactly as predicted, and NEITHER was re-pinned

`cfg_gated_floor_gate` went red on `max_silent_now` and `max_load_bearing`;
the twelve rows took both back to 0 on the **original** pins.
`scripts/cfg_gated_floors.txt` is unchanged.

The binary-COUNTING consequence lands one instrument over and was **checked
rather than assumed**: `scripts/x86_64_execution_matrix.sh`'s integration cell
will report **220** targets instead of 232 (cargo skips a target whose
features are unmet and stops printing its `Running` line), while
`__root_tests_passed` is untouched because every one of the twelve was an
empty binary contributing 0 assertions. `__root_tests_targets` is 139 and
139 < 220 with room, so nothing reds and nothing is re-pinned — which is also
the right answer on principle, since that gate refuses off x86_64 and a floor
edited from a box that cannot run it is a floor nobody measured. The expected
shift is recorded beside the rows in `scripts/x86_64_matrix_floors.txt`.

### Cross-repo: read per repo, repaired where it breached, NAMED where it did not

| repo | gated | SILENT-NOW | standing |
|---|---|---|---|
| mmorpg-editor | 0 → 1 | 0 → **1** | breached its pin — repaired, `fbb5a931` |
| mmorpg-remake | 12 → 13 | 2 → **3** | breached its pin — repaired, `964e780` |
| riir-ai | 619 → 624 | 1 → **4** | absorbed by a pre-existing ratchet of 76 — NAMED, not re-pinned |
| riir-train | 316 → 318 | 1 → 1 | no new finding |
| everyone else | unchanged | unchanged | — |

⚠ The `mmorpg-editor` repair landed on `feature/assigned-shader-preview`,
the branch that repo was checked out on while two sibling sessions worked in
it; switching branches under them would have been the worse disruption.

riir-ai's three, named so the ratchet does not swallow them unread:
`crates/riir-engine/tests/cgsp_rewind_recovery_poc.rs`
(`cgsp_rewind_recovery`), `crates/riir-games/tests/bench_cold_tier.rs`
(`turso_cold`), and `crates/riir-gpu/tests/bench_171_t27_profiling.rs` +
`bench_171_t34_speculative.rs` (both `cubecl_runtime, gpu_decode_fusion` —
worth checking for the `any_of` shape before a row is written). Owner call in
that repo. No ceiling was raised anywhere.

⛔ The filing session's cross-repo figure — 35 target files, 9 across 5
siblings — was a **text census**; the classifier's answer over the same
population is **8 newly-gated targets in 4 siblings, 5 of them SILENT-NOW**.
That is the distinction the filing itself asked for (*"do not read 9 as 9
defects"*), and measuring it confirmed the direction.
