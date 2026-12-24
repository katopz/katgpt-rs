---
name: rust-developer
description: "Rust engineering conventions — style, cryptography, concurrency, hot-loop optimization, latent-vs-raw domain discipline, build hygiene, debugging (print loops vs the one-attach lldb lane, dev-full locals, Zed lldb-dap), and known footguns. Use for any Rust code change: writing/editing `.rs` files, choosing crates (hashing, concurrency, storage), designing types or hot paths, running cargo/clippy, debugging a failing test or native bug, or reviewing Rust for SOLID/DRY/perf. Not project-specific; project AGENTS.md may override."
---

# Rust Developer

Apply these to every Rust change. Project `AGENTS.md` rules win when they
conflict.

## 1. Style & Idioms

- **File size:** keep `.rs` files under **3200 lines**; prefer **< 2048**. Split
  by responsibility when approaching the limit.
- **IDs:** `Uuid::now_v7()` (time-sortable) — not `Uuid::new_v4()`.
- **Decoupling:** put shared structs/impls in a `types.rs` module so they have
  no logic deps.
- **Control flow:** prefer `match` over chained `if`; use early returns.
- **Enums:** add `#[repr(u8)]` on field-less enums to guarantee 1-byte size.
- **Architecture target:** perf/sec first. Use hexagonal/ports-and-adapters
  only for cold APIs (config, I/O, external services); use ECS for game hot
  paths. SOLID, DRY, modular, generic, decoupled, prod-grade.

## 2. Cryptography, Hashing & Storage

- **Hashing:** `blake3` instead of SHA-1 or SHA-256 (faster + simpler API).
- **sha2 on Apple Silicon needs its `asm` feature** (only when a pinned digest
  requires SHA-256; prefer `blake3` above): without it sha2 0.10 runs the
  portable software path — ~3.4× slower, digests identical (measured 3.1 s →
  0.9 s hashing a big folder):
  ```toml
  [target.'cfg(all(target_os = "macos", target_arch = "aarch64"))'.dependencies]
  sha2 = { version = "0.10", features = ["asm"] }
  ```
  Target-table rows ADD features to the base declaration, and on other targets
  the feature is inert — the cfg row is the safe shape. Indirect consumers
  (a dep enabling sha2 itself, e.g. `rsa`) cannot be armed from outside.
- **Passwords:** `argon2` (not bcrypt/PBKDF2/SHA-*).
- **Encrypted token storage:** turso/libsql with encryption.
- **Identity / fingerprinting:** prefer BLAKE3 of canonical bytes over ad-hoc
  hashing.

### Constant-time kernels (optional, when a value must not leak through timing)

Use when writing or reviewing a branchless/constant-time kernel (crypto
compare, secret-keyed lookup, timing-sensitive gate). Procedure transcribed
from sortforge/ttsort's verification discipline (AGENTS.md Known Pitfalls,
@ `394c4b69`, MIT OR Apache-2.0) — distill verdict 517, session
`30bdb869-2631-4f12-94a4-50211aedc2f1` r1 AGREE:

1. **Author branchless masks** with a `black_box`/volatile fold on secret
   values; avoid spellings compilers lower to `cmov` on secret-derived masks
   (`0 - (v >> 63)`, `-(a < b) as i64`, `!!mark`) — Clang does, and a `cmov`
   on a secret path is a leak-shaped artifact. Verify the mask is data-only
   (no branch on it).
2. **Time it both-ways** (dudect-class): fixed-size first/second-order
   Welch t-test over interleaved runs on the two input classes, bar
   `|t| < 4.5`; initialize the input classes branchlessly (`rand() & mask`,
   never `if class { rand() } else { 0 }` — data-dependent setup branches
   manufacture false artifacts).
3. **Audit the disassembly** of the hot path under BOTH compiler postures
   (debug + `-O3`, and `-O2`/lto when shipped): zero conditional jumps or
   `cmov`/`csel` on secret-derived values, zero secret-dependent addresses.

Gate: any cmov/branch on a secret-derived value in the audited window, or
`|t| >= 4.5`, is a finding — fix the mask construction, never lower the bar.

## 3. Concurrency

- **Lock-free maps:** prefer `papaya` over `Arc<RwLock<HashMap>>` for hot
  read-mostly maps.
- **Atomic ordering:** model what you actually need; don't default to `SeqCst`
  everywhere, but don't claim a weaker ordering unless you can justify it.
- **Mutex choice in async code (pdiffley 2026-12-10, Research 511 / Plan 483):**
  default to `std::sync::Mutex` (or `parking_lot`) for shared state in async
  contexts — NOT for the lock cost (std ~3 ns vs tokio ~18 ns; both negligible
  per handler) but because the sync guard is `!Send` + lint-covered, so a lock
  held across an `.await` is a compile/lint error instead of a silent
  concurrency-serializing hazard. `tokio::sync::Mutex` only where the guard
  MUST span an await (request coalescing). Neither is right for long or
  IO-bound sections (a DB connection behind a lock) — use an actor/channel or
  `spawn_blocking`. Procedure — draw the hard line in CI: add
  `[lints.clippy] await_holding_lock = "deny"` to Cargo.toml (the lint is
  warn-by-default in the suspicious group; it covers std + parking_lot sync
  guards only, never async-aware locks), run `cargo clippy`, and scope each
  finding's guard so it drops before the await (block-scoped, never an
  explicit `drop(guard)` — that shape false-positives, clippy #6446). The
  gate fails while any guard-across-await remains; the `!Send` compile error
  at `tokio::spawn`/axum `Handler` sites is the incidental backup net, never
  the guarantee.

## 4. Performance & Optimization

### Data structures
- Use fixed-size arrays `[T; N]` when the domain is bounded.
- Pre-compute lookup tables once; store in config/context — O(1) reads beat
  O(n) scans.
- Cache allocations: `Vec::with_capacity()` once, then `clear()` + reuse
  across calls.
- Pass pre-allocated scratch buffers as `&mut [T]` parameters instead of
  allocating inside hot loops.
- **Path sorts:** `Path`'s `Ord` compares component-by-component — slow when
  sorting many paths. Sort by raw bytes first
  (`path.as_os_str().as_encoded_bytes()`), build the `BTreeSet`/ordered
  container from that nearly-sorted list (~15% on a 1M-event read), and drop
  any sort whose order nobody reads. Byte order ≠ `Path` component order
  (`.`/`..` components, trailing separators) — swap only where the order is
  internal (dedup keys, set identity), never where a consumer reads the
  sorted sequence's path semantics.

### Allocation discipline
- Pre-build lookup tables and cached data in config structs via a builder.
- Reuse scratch buffers across loop iterations.
- Pre-allocate output arrays upfront; write in-place instead of `collect`-ing
  per-iteration.
- Reorder struct fields to eliminate padding (group by alignment:
  `u64` → `u32` → `u8`).

### SIMD / auto-vectorization
- Write chunked loops (4 or 8 elements) to help LLVM vectorize.
- Keep inner loops **branch-free**.

### Caching
- Compute once per position/context, not per-sample-per-position.
- Pre-compute values that don't change across samples.

### Hot-loop rules (non-negotiable)
- Don't allocate inside hot loops.
- Don't linear-scan for hot-path queries — use a map/index.
- Don't recompute unchanged values.

### Ceiling-first hot-loop work (when a loop must reach the hardware)
- Baseline first (time/FLOP per element), then derive BOTH ceilings from
  per-target latency/throughput tables — the math limit (pipes × lanes ×
  ops/cycle) and the load limit (loads/cycle ÷ loads per unit) — and profile
  one run to see which limit binds: latency-bound → independent chains =
  latency × throughput (FMA with too few chains is SLOWER than split
  mul+add despite fewer instructions); load-bound → stop, more ILP buys
  nothing.
- An "at the hardware limit" claim cites the MEASURED sustained ceiling
  (a stripped loop), never the spec sheet.
- Tables don't transfer across silicon — Apple has no public uops.info-class
  table; use community-measured fmla figures or measure them (a
  chains-saturation sweep) and carry the provenance beside the number.

## 5. Latent vs Raw Space Discipline

When designing state that crosses a sync, replay, or persistence boundary,
classify the domain first:

| Domain | Examples | Representation |
|---|---|---|
| **Physical** | position, velocity, HP, wallet balance | **Raw exact values** — deterministic replay, quorum sync, and anti-cheat need bit-identical reconstruction across nodes. |
| **Semantic** | emotion, mood, curiosity, style, habit | **Latent space** — dot-product + sigmoid projections onto learned direction vectors. |
| **Social** | encounters, relationships, factions | **KG triples** derived from proximity in latent/embedding space, not raw coordinate distance. |

### Anti-patterns (do not do)
- Never encode position as an embedding then decode back for sync — lossy
  round-trip breaks quorum.
- Never use latent similarity to validate movement claims — deterministic
  replay needs exact `(x, y)` at exact tick.
- Never send a full embedding over the network when a scalar projection
  suffices — sync the 5 scalars (valence, arousal, desperation, calm, fear),
  not the 64-dim vector.
- Never gate raw sync correctness behind a feature flag — latent features are
  opt-in; raw sync is always-on.

## 6. Build & Tooling Hygiene

- **Locked cargo?** Use an isolated target dir per task and remove it when
  done:
  ```sh
  CARGO_TARGET_DIR=/tmp/<plan-name> cargo check
  rm -rf /tmp/<plan-name>
  ```
  This avoids stomping on sibling agents' build caches and avoids lock
  contention.
- **Pre-completion gate:** `cargo clippy --all-targets -- -D warnings`
  (zero warnings), then `cargo clean` if you want a pristine state.
- **Fast local rebuilds — a separate profile, never shipped:** Cargo turns
  `incremental` OFF for release profiles, so small edits recompile the whole
  crate (~28 s). Keep `[profile.release]` for what you ship; give the dev
  loop:
  ```toml
  [profile.fast-release]
  inherits = "release"
  opt-level = 2
  codegen-units = 256
  lto = false
  incremental = true
  ```
  ~28 s → <5 s rebuilds. Build-time fast, runtime slower (opt 2, no fat LTO)
  — benches, receipts and shipped artifacts stay `--release`.
- **Suppressions must explain themselves and expire:** prefer
  `#[expect(clippy::name, reason = "why")]` over `#[allow]` — `expect`
  warns when the lint stops firing, so stale suppressions surface instead of
  accumulating. Reserve `#[allow]` for generated code / macro output.
- **Porting code INTO Rust** is its own lane — use the `rust-port` skill
  (tests first, characterization tests, keep-or-fix gate); this file audits
  the result.
- **Combo-regression check:** when adding a field to a `#[derive]`-heavy type
  or a constructor, run `cargo test --all-features` (or
  `cargo hack --each-feature` if available) — single-feature checks miss the
  class of bugs where no single feature turns on all field writers.
- **Feature flag discipline:** every new primitive ships behind an opt-in
  feature; promote to default-on only after a GOAT-style gate
  (correctness + perf + no-regression + alloc/quality) passes.

## 7. Known Footguns

- **`sqlx::raw_sql` + `fetch_optional`:** despite the name, `fetch_optional`
  on a `raw_sql` query actually returns `Result<Row>`, **not**
  `Result<Option<Row>>`. Use `fetch_one` semantics or wrap manually.
- **Adding a field to a `Pod`/`#[repr(C)]` struct:** audit **every**
  constructor (`new`, `new_unchecked`, `from_bytes`, any builder) — it's easy
  to forget one and leave the field uninitialized. Single-feature CI won't
  catch it; `--all-features` will.
- **`papaya` HashMaps with multiple maps in one type:** each map has its own
  epoch collector, so a single external guard cannot span both. Pin
  internally per method (cheap) and document it.
- **AI borrow-checker appeasement (audit AI-ported Rust for this class):**
  code can compile clean and pass deterministic replay hashes while being
  architecturally hollow. Before any ownership/borrow/lifetime fix, ask the
  data's role — entity (unique identity → own it), value (interchangeable →
  Copy/clone is fine), temporary (computation result → restructure) — then
  apply the fix that matches. If three fixes at the mechanics layer leave the
  error in the same class (same E-code family, even at a new location), stop
  patching: the ownership DESIGN is wrong — name the design question before
  the next edit. The tells and their fixes:
  - `std::mem::take(&mut self.field)` check-out/check-in — the field is
    EMPTY between the take and the reassign; any nested call that reads it
    sees nothing. Fix: disjoint borrows (`split_at_mut`), split the struct
    into sub-structs, or pass `&mut` through the helpers.
  - `.clone()`/`.to_vec()`/`.collect()` immediately before a loop that
    mutates `self` — the clone exists only to drop a borrow, and it pays
    per tick. Fix: index-based iteration, disjoint sub-structs, or
    restructure the borrows — never clone per-tick to appease rustc.
  - `thread::spawn`/`thread::scope` inside a per-frame/per-item function —
    spawn cost is paid every call. Fix: build the pool (rayon
    `ThreadPool`, worker ring) once and reuse it.
  - Cloning a large buffer (pixel frame, audio block) into an `Arc` per
    send — a full memcpy per frame. Fix: move the buffer, or recycle
    through a bounded pool with the receiver returning buffers. Clone only
    small payloads.
  - Dense id domains (`0..n` unit ids) behind `HashMap`/`HashSet` — a flat
    slot-indexed array answers by index: no hashing, no rehash on growth.

## 8. Debugging — the lldb escape hatch

Print lanes first — unit-test `println!`/`dbg!`, tracing, the app's own debug
pods. Reach for a real debugger only for the residual class: segfault/UB, a
hang, nondeterminism caught in the act, or state unreachable without a
rebuild per question.

**The one-attach law — compile once, ask many questions.** A print lane pays
one recompile per question; an attached debugger pays once and then every
inspection is ~free. Never recompile to change what you look at:

```sh
cargo test --profile dev-full --no-run -p <pkg>   # dev-full = real locals
ls -t target/debug/deps/<pkg>-* | grep -v -e '\.d$' -e '\.rlib$'   # the test binary
rust-lldb --batch \
  -o 'breakpoint set -f <file>.rs -l <line>' \
  -o run -o 'frame variable' -o quit \
  -- target/debug/deps/<pkg>-<hash> <test_name> --exact --test-threads=1
# <test_name> = FULL path (tests::<name>) — a bare name silently runs 0 tests.
# at the stop: frame variable / p <expr> / bt / c — `rust-gdb` is the Linux twin
```

- **Profile coupling (fleet law):** the build-hygiene skill sets
  `[profile.dev] debug = "line-tables-only"` with deps at `debug = false` —
  backtraces keep file/line, LOCALS DO NOT EXIST. Real inspection needs the
  `[profile.dev-full]` escape hatch (`inherits = "dev"`, `debug = true`;
  present in every repo carrying the discipline). Pay the dev-full tax once
  per attach, never per question.
- **Determinism first:** pin a nondeterministic failure before inspecting it —
  `--test-threads=1`, seeded RNG, one repro. The debugger sees one
  interleaving; make it the pinned one.
- **Toolchain:** macOS — rustup shims `rust-lldb`/`rust-gdb` on PATH, Apple
  lldb at `/usr/bin/lldb`; Zed's built-in DAP debugger wants `lldb-dap` on
  PATH (Xcode ships it at
  `/Applications/Xcode.app/Contents/Developer/usr/bin/lldb-dap` — symlink it
  into a PATH dir when absent) and a per-project `.zed/debug.json` is the
  owner's interactive lane. Zed agents get NO debugger tools — the CLI lane
  above IS the agent lane. Linux — `rust-gdb`/`lldb-dap` from the distro
  toolchain.
- **Honest limits:** async stepping and macro-heavy frames still step badly
  (JetBrains Rust debugging survey, 2026-11-10) — prefer repro + prints
  there; the debugger earns its keep on native-core bugs. `-f` takes the
  BASENAME (`-f lib.rs`); an absolute path can stay pending. lldb may warn
  "no plugin for the language rust" — the rustup shim's formatters still
  render the common shapes (Option, slices, POD structs).
- **Never quote a loop number without box state** (bench_preflight
  PROVENANCE / rig status — the house law). Fleet record:
  `.benchmarks/986_rust_lldb_debug_loop.md` — attach-vs-print A/B, dev-full
  tax, break-even.

## 9. Response Format

- Always end a Rust-task response with a **TL;DR**.
- Define technical terms inline on first use (e.g., "Pod (plain-old-data,
  `unsafe` to byte-cast)"); don't assume prior context.
