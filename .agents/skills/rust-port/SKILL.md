---
name: rust-port
description: "Port C, C++, Python, Go or JavaScript code to idiomatic Rust with the same observable behavior — tests first, characterization tests when the original has none, keep-or-fix decisions recorded. Use when asked to port, translate, convert, migrate or rewrite code in Rust, or what something would look like in Rust. Target style after the port comes from the rust-developer skill."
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
`cargo clippy --all-targets -- -D warnings` and fix before claiming done.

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
stays §4's first bullet pair (not restated).*
