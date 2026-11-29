# Issue 1254 — fmt_gate misreads a cargo-fmt os-error as BLIND on Windows (rc=1 + empty stdout = failure, not cleanliness)

**Status:** OPEN — filed 2026-11-29 from the plan 635 tier-2 landing (zed-i635t2@4090, push `1a4e6e3f1`); the NO-VERDICT half FIXED same session (the branch reorder), the Windows enablement half (chunking) stays open for the gate owner.
**Claimed:** zed-i1254w@4090, 1795910505, expires 2026-12-01T00:01:45Z

## The measured failure (this box, reproducible)

`scripts/fmt_gate.py` runs `cargo fmt --all -- --check -l -v`. On this Windows box
cargo fmt dies with **`os error 206` — "The filename or extension is too long"** (the
Windows 32K command-line limit: cargo fmt passes the whole workspace file list through
one command line; 5,500+ files blow it). cargo fmt exits **1** with the error on
stderr and NOTHING on stdout. The gate's branch order:

1. `rc not in (0, 1)` → NO VERDICT — never fires (rc IS 1).
2. `len(seen) < MIN_FILES` → **BLIND** — fires first, and BLIND reads as "the gate
   cannot see this repo", masking that the INSTRUMENT crashed.

rc=1 legitimately means "diffs found" — but then the diff lines are on stdout. rc=1
with an EMPTY listing is a crashed instrument, the trap-sentinel class (a gate whose
abort reports a misleading verdict). Correct verdict: **NO VERDICT** naming the
stderr tail.

## Fixed half (this session)

The `rc == 1 and not diverging` NO-VERDICT check moved ABOVE the blind-floor check:
a rc=1 run that lists no files and no divergences is a crashed instrument (the old
branch order reached it only after BLIND fired, and only when `seen` happened to be
non-empty). `py scripts/fmt_gate.py` on this box now prints NO VERDICT with the
os-error tail instead of BLIND. The gate's self-test is untouched (the reorder does
not change the parse/verdict arms).

## Open half — Windows enablement (the real fix)

Chunk the invocation so the gate works on Windows at all. Candidate shapes:
(a) per-crate batches (`cargo fmt -p <crate> -- --check ...` — never `-p X -- a.rs`,
the option-vs-file law: everything after `--` is an OPTION list; the per-crate
command line is short enough), (b) direct `rustfmt --check --edition 2024 <file>`
per tracked file (what this landing's tier-2 gate substitute did for its 89 touched
files), (c) a response-file if rustfmt grows one. The per-file shape (b) is proven
on this box (89/89 clean verified at the tier-2 landing) and needs no cargo surface —
but it re-derives the file walk the gate delegates to cargo today. Owner/lane call
on the shape; until it lands, **the repo-wide fmt verdict needs the macOS lane**
(where tier 1 measured the gate PASS).

## Not this issue

- `scripts/docs_gate.sh` failing to fork bash on this box (cygwin signal-pipe
  child_copy failures) is a box-level resource state, not a gate bug — the
  count-bearing python gates ran directly instead (disclosed in the tier-2 row).
- The tier-2 lesson embedded for the plan-635 tooling: a line-based pass misses
  MULTI-LINE `required-features = [` lists (bench_813's prior-lane block) — the
  tier-3 census tooling should parse manifests structurally (toml_compat), never
  line-split.
