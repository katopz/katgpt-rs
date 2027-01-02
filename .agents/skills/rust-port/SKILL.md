---
name: rust-port
description: "Port C, C++, Python, Go or JavaScript code to idiomatic Rust with the same observable behavior — tests first, characterization tests when the original has none, keep-or-fix decisions recorded. Use when asked to port, translate, convert, migrate or rewrite code in Rust, or what something would look like in Rust, and when asked to re-upstream, sync or update an existing port. Also covers a WebAssembly SIMD build of a port, the size and speed report, the README chart and share card, and every later sync with the original (re-upstream), which ends with a release to main. Target style after the port comes from the rust-developer skill."
---

# Rust port

The goal is the Rust a Rust developer would have written to solve the same
problem, with the same observable behavior. A line-by-line transliteration
compiles but keeps every problem the original had and adds the borrow checker
on top. Port the behavior, not the structure.

## 1. Understand the original before writing anything

1. Read the code and its tests, and anything that calls it.
2. List the observable behavior: every public function, its inputs, outputs,
   and every way it can fail. Include the quiet parts, where ports go wrong:
   result ordering, tie-breaking, empty input, whitespace/case handling,
   integer limits, and what counts as an error versus a valid edge case.
3. Note what is incidental — things the original does only because of its
   language: manual memory management, out-parameters, NULL returns, global
   state, fixed-size buffers, classes that only group functions, isinstance
   chains. These do not carry over.
4. If the original has a bug or an ambiguity, keep its behavior by default,
   flag it in the porting notes, and let the requester decide. A port is not
   the place to silently fix things.

## 2. Port the tests first

Translate the original tests into Rust tests BEFORE the implementation. Keep
one Rust test per original test, named so it maps back to the original, so a
reader can check coverage. The tests are the definition of "same behavior".

**When the original has no tests** (the common case for legacy C++ loaders):
write characterization tests from the behavior list in step 1, capturing the
expected values by RUNNING the original program and recording what it
actually does — not what it should do. Label the file `characterization` so
nobody mistakes it for a spec.

**Recording, at scale** (larger ports, or when the original's suite exists but
is thin): record per call the return value AND the error class AND every
other effect — arguments it mutated, stdout/stderr, files written. Run the
original's own test suite under the recorder too, so every call it makes
becomes a case. Then port one module at a time behind the original API and
replay EVERY recorded case after each module, not only at the end.

## 3. Design the Rust API, then implement it

Decide the public types and signatures from the behavior list, not from the
original's shape. Then implement against the ported tests.

### From C and C++

| In the original | In Rust |
|---|---|
| `malloc`/`free`, `new`/`delete`, create/destroy pairs | Owned types (`String`, `Vec`, `Box`); `Drop` for anything else |
| `NULL` meaning absent | `Option<T>` |
| Error codes (`-1`, `ERR_*`), `errno` | `Result<T, E>` with one error variant per code, `Display` + `std::error::Error` |
| Out-parameters (`int *err`, `T *out`) | Return values — data in `Ok`, reason in the error variant |
| Flag bitmasks (`FLAG_A \| FLAG_B`) | Options struct with `Default`, or `bitflags`; never a raw `u32` |
| `char *` + length, `strcmp` | `&str`/`String`, `==`, `eq_ignore_ascii_case` |
| Uninitialized buffers / `memcpy` | `Vec::with_capacity` + typed writes; `MaybeUninit` only at FFI edges |
| Opaque handle structs | A newtype wrapping the raw handle + a safe API; `unsafe` only inside |

### From Python

| In the original | In Rust |
|---|---|
| `dict` as a record | A struct with named fields — not `HashMap<String, Value>` |
| Duck typing / `isinstance` chains | Enums + `match`, or traits |
| Exceptions crossing module lines | `Result<T, E>` with a typed error enum; `?` at each boundary |
| `None` sentinels and default args | `Option<T>` + explicit builders |
| Stringly-typed modes (`mode="fast"`) | Enums; `FromStr` only at the parse boundary |
| Runtime reflection / `getattr` | Generics + traits, resolved at compile time |

### From NumPy

| In the original | In Rust |
|---|---|
| `resize`, `reshape`, `r_`, `c_`, fancy indexing | Work out the flat index order first, from a small printed example. `resize` of a `(2, n)` array is all of row 0, then all of row 1, not pairs |
| A view (`x = a.real`) used after `a += ...` | It sees the change. Decide per name whether the original reads the old or the new value |
| `a[start:stop]` with a computed `start` | A negative `start` counts from the end, and often means an empty slice, not a clamp to 0 |
| `default_rng(seed).normal()` | Port the bit stream exactly (SeedSequence, PCG64, ziggurat). Working code: `src/random.rs` in tiny-handwriting-diffusion-rs, `src/rng.rs` in ajian-motion-rs |
| `a @ b` | BLAS adds in its own order, so the last bits cannot match. State a tolerance, and compare the final output (8-bit pixels, the chosen index) exactly |

Go and JavaScript: same table discipline, one mapping pass at port time —
goroutines → tokio tasks or threads by the blocking profile; JS `any`/prototype
chaining → enums and traits. Do not carry a bigger table than you will use.

## 4. The gate: a failing test is a decision, not a blocker

- A ported/characterization test failing against the new implementation
  usually means the port is wrong — fix the port.
- When the test captured a BUG in the original (one of the quiet parts), do
  not quietly delete or weaken the test. Record an explicit keep-or-fix
  decision in the porting notes with the reason: keep the bug (behavior
  parity wins — consumers depend on it) and adjust the test name to say so,
  or fix it (the test changes deliberately, named as a fix).
- Done means: every original test has a Rust counterpart, all of them pass,
  and every keep-or-fix decision is recorded.
- With recorded cases, done also means the cases were PASSED HONESTLY: the
  port computes its answers (no table of recorded outputs), never calls the
  original to answer, the recordings are byte-identical to what was captured,
  and a fresh batch of inputs the port never saw — recorded from the original
  in the gate harness, never from inside the port — matches too. A port that
  memorizes its cases is not a port.

## 5. Audit the port

A freshly ported crate is exactly the code the `rust-developer` skill's
"AI borrow-checker appeasement" block was written for — audit it there
before handing it back: `.clone()` that exists only to end a borrow,
`mem::take` check-out/check-in windows, per-call `thread::spawn`. Run
`cargo refine <paths>` (the dry run), then `cargo refine fix <paths>`, on a clean git
tree, and read the diff: it can add code that clippy never asked for (riir-refine
Issue 320). For a WASM crate add `--verify-args "--target wasm32-unknown-unknown"`.
Then `cargo clippy --all-targets -- -D warnings`, and fix the rest by hand before
claiming done.

## 6. Make it fast: less work first, then SIMD

Only once the sweep against the original is clean, and rerun the sweep after.

- **Skip work that cannot change the answer** before touching arithmetic. Array
  code computes everything because loops are slow in Python; Rust need not. In
  the handwriting port, visiting only pixels in reach of the pen and updating
  only the values that move gave most of the 240 to 670 times; SIMD gave at
  most 2.7 on top.
- **Let the compiler vectorize**: fixed-size arrays, `as_chunks`, `axpy` loops,
  a compare-and-select for a minimum. A float sum (`dot`) does not vectorize as
  written, since that would reorder it: keep 4 or 8 partial sums yourself.
- **No fused multiply-add, and no platform `exp` or `log`** (use `libm`), if
  native and WASM are to give the same bits.

## 7. The WebAssembly build

Make it a separate `cdylib` crate in `wasm/` with its own `[workspace]`, over the
`no_std` library. Target `wasm32-unknown-unknown`, fat LTO, `panic = "abort"`, then
`wasm-opt -O3` with each feature enabled by name.

- **SIMD is off by default**: `-C target-feature=+simd128`. Prove that it took:
  count `v128|f64x2|i8x16` in the `wasm-dis` output. `opt-level = "s"` can leave
  almost none (8 against 1,060), so a "small SIMD" build may be SIMD in name only.
- **`libm::sqrt` is software on WASM**, slow, and blocks vectorizing. Without `std`,
  go through `core::arch::wasm32::f64x2_sqrt`. `sqrt` is exact in IEEE 754, so the
  bits stay. Replace `floor` and `ceil` by casts where the value is not negative.
- **Look inside before shrinking**: list function sizes with `strip = false`. Tables
  that can be computed at start (the ziggurat's 6 KB) need not ship.
- **No home folder in the binary**: `--remap-path-prefix=$HOME=~`, then check with
  `strings`.
- **Check native against WASM byte for byte** on random input, in every build, and
  check that the engine still works after a trap.
- **Report** raw and gzipped bytes for a fast and a small build, and a scalar build
  to compare. Say what else the scalar build loses (the hardware `sqrt`).

**When asked for the smallest build**, make a second crate for it and leave the
library readable. Worked example: `wasm/tiny` in `tiny-handwriting-diffusion-rs`,
22,361 to 5,581 bytes with the same pixels.

- No allocator, no bounds checks, all state in `static`s, input at a fixed address.
- Constants last: after `wasm-opt`, write `f64.const` (9 bytes) as an integer, an
  `f32` or a ratio of integers that gives the same bits (`wasm/tiny/shrink.py`).
- Search, do not guess: build every choice of `inline(never)` or `inline(always)` per
  function, `s` or `z`, and `-C llvm-args=-disable-lsr`. 12 seconds for a small crate.
- Say what it costs in speed and in checks.

**Compare sizes end to end.** Source against WASM alone misleads both ways. Count all
that each side needs to do the same job: for Python in a browser, Pyodide, NumPy and
the standard library as sent; natively, the files it really opens. Run both, compare
their output, then count (`scripts/sizes.mjs` there).

**Stage by file, then read `git status`**: `cargo refine` and `clippy` leave a `target/`
in a nested crate, which the root `.gitignore` may not cover.

Ship a page that runs offline as one file, with the module in base64. Play it in
Chromium and WebKit, at desktop and phone size, and look at the screenshots.

## 8. The report: numbers, figures, card

A published port is not done without these. Compare with the last one (ajian-motion-rs,
tiny-handwriting-diffusion-rs) file by file before calling it finished.

- [ ] README: what it is, credit to the authors, install, use from Rust and from the
  browser, size, speed, how it was checked, what differs, what is **not** ported.
- [ ] `NOTICE.md` for the original and every library whose algorithm was followed, and
  `UPSTREAM` with the commit.
- [ ] `scripts/bench.py` writes `bench/results.json`: both sides on one quiet machine, a
  second run to see the spread, and the machine's load stated. WASM timed in Node is
  "WebAssembly", not "in the browser".
- [ ] `scripts/chart.py` draws everything from that file, in light and dark:
  `bench/chart-*.svg` with every task, and `bench/card-*.png`, 1600 by 900, to post.
  Load the `dataviz` skill first.
- [ ] **Every multiplier comes from the raw medians by script**, in the README table too.
  Typed from rounded values, three of twelve were wrong.
- [ ] Above about 50 times, bars on a linear scale hide the fast side. Use dots on a
  logarithmic scale for the chart. On the card the sliver is the point: keep the bars,
  print the values, and say if a bar was widened to be visible.
- [ ] Put the program's own output on the card.
- [ ] Look at every picture, light **and** dark, and check that it is from the last run.
- [ ] Hand over the path of the card and a draft post that credits the authors. Posting,
  and checking their handles, is the owner's.

Full Chrome can hang after a headless screenshot; Playwright's `chrome-headless-shell`
does not. Install from the public URL as a user would, before saying that it works.

## 9. Re-upstream: sync, release to main, check again

Users install from `main`. **A sync that stops on `develop` is not done.** The
owner had to ask for this on 2027-01-02: ajian-motion-rs had 21 tested commits on
`develop` while `main` stayed at the previous state.

1. **Look first.** `scripts/upstream.sh status` (give a port this script if it has
   none), then `git log origin/main..origin/develop`. Unreleased work is part of this
   sync, also when upstream did not move. Check for another agent's live claim.
2. **Sort what changed** between the pin and upstream's head. Can it change an output
   byte? Port it, tests first (§2 to §5). Is it a web page, prose or a viewer? Move the
   pin only, and say so in the commit. Prove it: the diff over the engine's files is
   empty. Look for new folders too, since a new engine can sit outside the old list.
3. **Run every gate against the new head, on the exact commit to release**: the tests
   with default and with all features, clippy, the sweep for each feature, the WASM
   check. When output or speed changed: bench, chart, card and example page again.
4. **Move together**: `UPSTREAM`, the recorded cases, the version (only when upstream's
   version moved) and the README's release line.
5. **Release**: push to `develop`, then fast-forward `main` to that same commit.
   Never force, never a merge commit. If `main` has commits that `develop` lacks, stop
   and bring them into `develop` first.

   ```sh
   git fetch origin
   git merge-base --is-ancestor origin/main origin/develop   # must succeed
   git push origin origin/develop:refs/heads/main
   ```

   A port with only a `main` branch skips the second push, not the gates.
6. **Prove the release**: `origin/main` and `origin/develop` are the same commit, and
   `cargo install --git <public URL> --root <temp folder>` gives a program that answers.
7. **Check upstream once more.** If it moved while you worked, go back to step 1.
   Stop when `status` says current and both branches are equal. Report both commits.

---

*Provenance: procedure synthesized from morganlinton/BeautifulRust `rust-port`
@ 355776404b0a115df476401f86e3cbe2bc9cd15d (MIT, distill verdict session
3b3dc8eb, 2026-12-11) — transcribed, never pasted; amendments A1–A3 from the
verdict gate. Amendment A4 (§2 "Recording, at scale" + §4 honest-pass
clause): mechanics from erkamyaman/rust-anything @
ecf07b501c206111991a7f0569d55a1c1cce4dd1 (MIT, v5.3.1; distill verdict
2026-12-11) — packaged golden-master/differential testing; the claim is the
mechanics (effects beside returns, suite calls as cases, per-module replay,
subversion refusals, held-out inputs), not the idea. Test-weakening refusal
stays §4's first bullet pair (not restated). Amendment A5 (the NumPy table, §6 to
§8): own experience, tiny-handwriting-diffusion-rs `b77a46d` and `6c3170d`,
2027-01-01. Amendment A6 (§9): owner request,
2027-01-02, after ajian-motion-rs was synced but not released.*
