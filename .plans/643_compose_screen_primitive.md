# Plan 643: `compose_screen` — Generic Typed-Interface Composition Kernel (HOIST SPEC, DEFERRED)

**Date:** 2026-12-08
**Research:** [katgpt-rs/.research/705_FormalGen_Typed_Composition_Screen.md](../.research/705_FormalGen_Typed_Composition_Screen.md) (note of record; consumer guide riir-refine 488, consumer plan riir-refine 453)
**Source paper:** [arXiv:2611.41809](https://arxiv.org/abs/2611.41809) — FormalGen (Marom & Buehler); code Apache-2.0 `lamm-mit/FormalGen` @ `84c9d2a`, method-mined (never copied)
**Target (on activation):** `katgpt-rs/crates/katgpt-core/src/compose_screen.rs` (new module) — KEYLESS under an existing umbrella feature, never a new key (the feature-cap law, Plan 635 tier-2 posture)
- **Status:** ACTIVATED 2026-12-10 — trigger (b) adjudicated MET at the 453 close: G2 PASS (mean recovery rank 3.61 ≤ the pre-registered 7.34 bar, preregistered T1.3, never re-pinned; landed across `47946854` → `8db04baf`) + the refine-local leg API-stable across three landings (Phase 2 `47946854`, Phase 3 + bench 180 `8db04baf`, close + the G4-falsifier landing `bf01499b` — the demote touched the fixture-evidence CLAIM surface only, never the interface/feasibility algebra the kernel owns). Phases 1–3 in flight under the claim below; the G4 re-open prereg + the G3 cost pass stay 453-side follow-up lanes (recorded there, not here).

**Claimed:** zed-00d11d98@amo, 1797076806, expires 2026-12-14T12:00:06Z
**Lease closed:** zed-df89a132@amo, epoch 1796903631, was expires 2026-12-12T12:00Z — lapsed unlanded (T1.1–T1.3 were its landed increments; folded by the claiming session for the T2 increment)

- [x] P0 filing committed (this spec + the riir-refine consumer plan 453) — done at activation; Phase 1 landed 2026-12-10 under the prior claim

---

## Goal (on activation)

The generic modelless kernel behind the refine compose screen: typed interface records (canonical label + dimension vector + carrier kind + bounds), the domain-preservation composition law (`f(D_X) ⊆ D_Y`, `g(D_Y) ⊆ D_Z` ⇒ `(g∘f)(D_X) ⊆ D_Z`), exact-rational JOINT feasibility over linear constraints (Fourier-Motzkin elimination — no Z3, no new dep), and chain-guarantee assembly over any proof-carrying registry (ordered fold of per-node guarantees, assembled without search). Consumers on activation: riir-refine Plan 453 (migrated onto the kernel) + the second consumer that triggered the hoist.

**Activation triggers (either):** (a) a second real consumer of the composition kernel exists (the grams act verification seam landing counts; so does a `.proofs/` compose-lane — assembled whole-domain Lean guarantees over the chain/dapps/ai proof registries, where certificate assembly is SOUND at full strength, no evidence-honesty downgrade — owner clarification 2026-12-08); (b) Plan 453 G2 (recovery-rank bar) is green and the refine-local leg has stabilized across ≥ 2 landings. Before either, this file changes NOTHING in katgpt-rs.

## Phase 1 — Records + typed match (spec frozen at filing; implemented only on activation)

### Tasks

- [x] **T1.1** `InterfaceRecord` (zero-alloc-friendly, `Copy`-where-possible, fixed-capacity `[T; N]` per the bounded-domain law): canonical quantity label id, SI-style dimension powers `[i8; 8]`, carrier kind (`#[repr(u8)]`: Scalar/History/Event), optional bounds pair. **LANDED 2026-12-10 (Phase 1 increment, this lane):** `compose_screen::{InterfaceRecord, LabelId, DimensionPowers, CarrierKind, ExactBounds}` — all `Copy`, bounds are inclusive exact integer pairs (`i64`; Phase 2's FM widens to `i128` without loss), `try_new_bounded` refuses inverted bounds at construction (never a silent swap — a flipped bound would invert every downstream feasibility verdict).
- [x] **T1.2** `MorphismRecord<S, T>`: src/dst interface sets + proof-handle slot (monotonic, the GraftSlot shape); `compose` refuses domain mismatch typed (the abstain law — refusal is an answer). **LANDED 2026-12-10:** `MorphismRecord { src, dst, proof }` over the `InterfaceSet` trait (caller-owned slices/arrays, zero-alloc); `ProofSlot` mirrors the graft slot's A2 law verbatim over `(epoch, handle)` pairs — same epoch + same handle = Idempotent, higher epoch = the only lineage move (Advanced), same epoch + different handle = `Fork` refused, lower epoch = `Downgrade` refused, every refusal leaves the mount untouched (test-pinned). `compose` checks the junction TWICE: the type system pins the junction set TYPE (a differently-shaped junction is a compile error, not a runtime refusal), and the value level requires the junction LABEL SETS to agree exactly in BOTH directions — provided-but-unconsumed refuses (Direction 1, load-bearing), and Direction 2 is a documented defense-in-depth belt that refuses a contract-violating multiset instead of silently pairing past its first match. The composed proof slot starts UNMOUNTED by design: the composed guarantee is the caller's (Phase 3's ordered fold) to mint — composition composes interfaces, it never fabricates custody.
- [x] **T1.3** `typed_match(a, b)` — canonical label + dimension-vector equality + carrier equality; returns the typed wire set, never a boolean collapse of the wire detail. **LANDED 2026-12-10:** `TypedWireMatch { label_match, dims_match, carrier_match, bounds }` + `BoundsOverlap { BothUnbounded, Overlap{min,max}, Disjoint }` — exact inclusive integer intersection; `compatible()` is the caller's derived boolean, the full detail is always carried. Symmetry test-pinned over an exhaustive deterministic carrier × bounds grid (no RNG).

## Phase 2 — Joint feasibility (exact rational, no dep)

### Tasks

- [x] **T2.1** Affine constraint extraction over `i128`/rational pairs; fixed-parameter propagation to fixpoint (single-unknown Eq solve — the `connection_screen.py` `fixed_by_owner` loop). **LANDED 2026-12-12 (zed-00d11d98@amo, the T2 increment, this commit):** `compose_screen::{AffineSense, AffineRow, AffineRowError, FixedRational, AffineScratch, PropagateVerdict, MAX_VARS, MAX_ROWS, MAX_ROW_TERMS}` — exact sparse rows (`[(var, i128); 8]` fixed-cap, merged/deduped/zero-dropped at construction, `Copy`), bounds extraction ([`AffineRow::bounds_rows`]: an `InterfaceRecord`'s exact bounds as the two box rows), and the fixpoint loop: pick the single-unknown Eq row, solve `x = rhs/c` into a gcd-reduced canon rational (`den > 0`), substitute EVERYWHERE by positive-denominator scaling (sense-preserving, so the whole chain stays exact over ℚ in integer arithmetic), repeat to fixpoint. Every arithmetic step `checked_*` — overflow refuses typed ([`PropagateVerdict::Overflow`], the row untouched), an emptied row violating its sense refuses [`PropagateVerdict::Contradiction`], the [`MAX_ROWS`] cap refuses at [`AffineScratch::push_row`]. Zero-alloc after the one scratch construction (G4 pinned by the counting-allocator binary `tests/i643_compose_screen_affine_g4.rs`: push/propagate/read/fill-to-cap all measured 0). Gates: feature posture 3071 lib green (8 new T2.1 unit tests — chain pins, rational solve + scaled substitution, canon normalization, eq/ineq contradictions through pinned values, bounds-vs-pin contradiction, typed overflow with the named arm, row-budget refusal) · default 2528 unchanged (the module compiles to nothing — G3) · fmt clean · clippy `-D` clean on every touched file. **Pre-existing latent disclosed (verified at a clean worktree, NOT this change):** `ooo_audit.rs` `concept_block_sim` reads "never used" at the `--features diagnostics --all-targets -D warnings` posture (its two callers are `factorized_action`-gated) — a standing-lane gap, filed for the owner lane, not fixed here.
- [ ] **T2.2** Fourier-Motzkin elimination over the joint linear system with an EXPLICIT BUDGET (const `MAX_VARS`, `MAX_ROWS` — FM can square the constraint set per elimination step, so an unbounded run is doubly-exponential in the worst case and both a correctness and a cost hazard); verdict typed FOUR-WAY: `Feasible{witness}` / `Infeasible{conflict}` / `UndecidableNonlinear{omitted}` / `UndecidableBudget{vars, rows}` — the omitted list and the budget refusal are part of the verdict, never dropped or truncated silently (honest-omission law + the G3 cost bar's precondition).
- [ ] **T2.3** Property tests: composition soundness of the FEASIBILITY leg (the assembled joint-feasibility verdict never claims feasible where the end-to-end constraint set is infeasible — a planted violating chain MUST be caught); `d∘d`-style algebraic pins in the katgpt-dec test tradition (tie pairs: (f∘g)∘h = f∘(g∘h) on guarantees). ⛔ No soundness claim is made for any CONSUMER-side fixture-evidence leg — that stays measured-evidence at the consumer (Plan 453 G4); the kernel proves only the interface + feasibility algebra.

## Phase 3 — Chain assembly

### Tasks

- [ ] **T3.1** `assemble_chain(guarantees)` — ordered fold of per-node domain guarantees with composition-order pinning (Issue-940 determinism law: fixed order, first-index ties); zero-alloc fold into a caller buffer.
- [ ] **T3.2** Golden fixture: a small registry (8 nodes) with per-node guarantees; enumerate all 2-4-node chains, assemble, assert count + verdict stability (the paper's 8-node registry reproduction, our own numbers).

## GOAT gates (on activation)

| Gate | Bar | Falsifier |
|---|---|---|
| G1 correctness | soundness property battery green on the interface + feasibility legs; planted violating chain caught; golden fixture stable ×3 | a planted infeasible chain certified feasible = FAIL (the module is WRONG, demote) |
| G2 value | measured at the CONSUMERS: Plan 453's G2 recovery-rank cell + the second consumer's own cell — no solo micro-bench claim | consumer cell red = the kernel stays opt-in (never promoted) |
| G3 no-regression | zero new deps (Fourier-Motzkin, no Z3); KEYLESS feature membership (no new feature key — the feature-cap law); feature-off compile byte-identical; kernel adds no code to default builds (cfg-gated) | any default-build surface change or a new key = fix before landing |
| G4 alloc | decision path zero-alloc after caller-provided scratch (the G4 discipline), WITH the budget refusal reachable inside the cost bar | allocation on the match/fold path, or the budget cap unreachable in practice = FAIL |

## Non-goals

- No semantics beyond the kernel (signatures, posture resolution, region logic are the consumer's); no Lean output (the guarantees are OUR fixture/property evidence, not Lean files); no serving-path use; no activation before the triggers fire.
