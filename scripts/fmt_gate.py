#!/usr/bin/env python3
r"""rustfmt-clean, with a pinned drain list — Issue 946 (owner verdict: option 1).

The repo is rustfmt-DEFAULT-styled (`rustfmt.toml` sets only `edition`; the
Issue 946 residual curve measured every wider setting unpacking 2,000+
default-styled files). Verdict, by MEMBERSHIP, both directions (a count is
green on a swap):

- **UNPINNED** — a diverging file no row names: a NEW drift. Run
  `rustfmt <file>` (or `cargo fmt --all` where that does not hit the
  Windows 32K command-line limit) and commit.
- **STALE** — a row whose file is now clean (or gone): delete the row in
  the commit that drained it, so the list can only shrink.

Two floors, because a silent formatter reads exactly like a clean tree: the
run must REPORT formatting at least `MIN_FILES` distinct files (`-v`), and a
non-0/1 exit is NO VERDICT (exit 2), never a pass.

## Population — two passes, both measured (Issue 1254 rewrite)

`cargo fmt --all` is UNUSABLE as the instrument on Windows: it passes the
whole workspace file list through ONE command line, and 2,978 tracked `.rs`
blow the 32K CreateProcess limit (os error 206 — rc=1, empty stdout, a
crashed instrument). Per-crate `cargo fmt -p` is no rescue (katgpt-core
alone is 1,105 files ≈ 77 KB of args inside cargo-fmt's internal rustfmt
invocation), and files after `--` are OPTIONS, so there is no sub-crate
chunking on the cargo surface. The gate therefore drives `rustfmt` DIRECTLY,
chunked under a 16K-char / 128-file per-invocation budget, in two passes:

1. **ROOTS** — the workspace's target `src_path`s from
   `cargo metadata --no-deps`: the exact population `cargo fmt --all`
   walks, so prior cargo-walk verdicts (the macOS tier-1 PASS) stay
   comparable on the same set.
2. **ORPHANS** — tracked `.rs` − vendor/ − `@generated` − everything the
   roots' mod-tree walks already reached. These are the files `cargo fmt`
   NEVER visits (include!-ed neighbors, unreached modules) — under the old
   instrument they could drift forever undetected. The bucket count is
   PRINTED on every verdict: the delta from the cargo-walk population is a
   measured number, not an argument.

Exclusions, both counted and printed (an exclusion nobody can see is a
population change nobody can audit): `vendor/` (tracked_walk), and files
whose header carries the `@generated` marker — generator output the next
gen run would revert (measured: `crates/katgpt-device-verify/src/
vectors_data.rs`; its generator example is NOT excluded — the marker sits
in its emit template, not its header).

Per-chunk crash classes, all NO VERDICT (a partially-crashed instrument
cannot certify a clean tree):

- a stderr line starting `Error` — the measured silent-skip shape is
  `Error writing files: failed to resolve mod '...'`: rc=1, OTHER files
  still listed, the broken input never formatted and never listed;
- rc not in (0, 1);
- rc=1 with an empty listing (the os-206 crash signature);
- a chunk input missing from the walk's `Formatting` output — the coverage
  check, strictly stronger than the rc rules alone.

Guards recorded with the verdict: `rustfmt --version` (invoked via the
rustup proxy at `cwd=ROOT`, so the `rust-toolchain.toml` pin holds), and
the workspace editions — anything other than exactly `{2024}` is NO
VERDICT (rustfmt.toml's edition is the single source; a 2021 crate would
need a per-file `--edition` cargo fmt would have passed).

Runs from `scripts/full_gate.sh` Layer 7, not the docs gate: docs_gate.yml is
deliberately toolchain-free. Timing (measured 2026-11-29, 4090 box, Windows,
16-core i7-13700K, AC, load <8/16, GPU busy with another lane's exclusive
job — the gate is CPU-only): ~11.5 s total for 1,307 roots + the orphan
pass, 2,975 files reported — rustfmt walks mod-trees itself, so the chunked
direct invocation costs about the same as the old single cargo walk.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console_safe  # noqa: E402
import tracked_walk  # noqa: E402

console_safe.apply()

ROOT = Path(__file__).resolve().parent.parent
PINS = ROOT / "scripts" / "fmt_pending_expected.txt"
# Measured 2026-10-17 (cargo walk): 2,770 tracked .rs. The tracked population
# is the floor's referent since the Issue 1254 rewrite (2,978 tracked, minus
# vendor/ and the @generated exclusion, at the rewrite).
MIN_FILES = 2500
# Windows CreateProcess caps one command line at 32K chars (os error 206 —
# the crash this gate was rewritten for, Issue 1254); the rustup proxy
# re-launches the real rustfmt under the same limit. 16K + a per-chunk file
# cap keeps every invocation at a 2x+ margin.
MAX_ARG_CHARS = 16_000
MAX_FILES_PER_CHUNK = 128
GENERATED_HEADER_LINES = 10
EDITIONS_ALLOWED = {"2024"}
_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def load_pins(path: Path) -> tuple[set[str], list[str]]:
    """Rows are `<relpath> # reason`. A reasonless row is refused."""
    pins: set[str] = set()
    errors: list[str] = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        rel, sep, reason = line.partition("#")
        if not sep or not reason.strip():
            errors.append(f"{path.name}:{n}: row has no reason: {line!r}")
            continue
        pins.add(rel.strip())
    return pins, errors


def normalise(root: Path, abs_path: str) -> str:
    # rustfmt prints verbatim spellings: the Windows extended-length prefix
    # (`\\?\E:\...`) and a `#[path]`/`mod` reached through `..`
    # (`benches/../tests/common/x.rs`). One file, one key.
    p = abs_path
    if p.startswith("\\\\?\\"):
        p = p[4:]
    return Path(os.path.relpath(os.path.normpath(p), root)).as_posix()


def parse_fmt_output(root: Path, out: str) -> tuple[set[str], set[str]]:
    r"""(diverging files, files formatted at all) from `--check -l -v` stdout.

    rustfmt -v prints `Formatting <path>` per processed file AND a
    `Using rustfmt config file ... for <file>.rs` line PER INPUT ROOT — that
    line names a `.rs` path for a file it did NOT format, so the diverging
    predicate is path-ANCHORED (a stripped `\\?\`, `/`, or drive-letter
    start), never "ends with .rs".
    """
    diverging: set[str] = set()
    seen: set[str] = set()
    for raw in out.splitlines():
        line = raw.strip()
        if line.startswith("Formatting "):
            seen.add(normalise(root, line[len("Formatting ") :].strip()))
            continue
        if not line.endswith(".rs"):
            continue
        p = line[4:] if line.startswith("\\\\?\\") else line
        if p.startswith("/") or _DRIVE_RE.match(p):
            diverging.add(normalise(root, p))
    return diverging, seen


def chunked(
    files: list[str],
    budget: int = MAX_ARG_CHARS,
    cap: int = MAX_FILES_PER_CHUNK,
) -> list[list[str]]:
    """Chunks within the command-line budget; every file exactly once; a
    single path over budget gets its own chunk (the caller refuses those —
    a 16K-char repo path is not a real file layout)."""
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    for f in files:
        n = len(f) + 1
        if cur and (cur_len + n > budget or len(cur) >= cap):
            chunks.append(cur)
            cur, cur_len = [], 0
        if n > budget:
            chunks.append([f])
            cur, cur_len = [], 0
            continue
        cur.append(f)
        cur_len += n
    if cur:
        chunks.append(cur)
    return chunks


def missing_inputs(root: Path, chunk: list[str], seen: set[str]) -> list[str]:
    """Chunk inputs the walk never reported — the silent-skip class.

    Checked against the RUNNING `seen`, not the chunk's own output: a file
    already reported by an earlier chunk loses nothing if this chunk skips
    it, and any in-chunk skip still fires the stderr `Error` net."""
    return sorted({normalise(root, c) for c in chunk} - seen)


def format_buckets(roots_n: int, orphans_n: int, vendor_n: int, gen_n: int) -> str:
    """The population buckets for the verdict line. Counts are PASSED IN,
    never recomputed: the orphan figure must echo the pass-2 input count —
    recomputing `tracked − gen − seen` AFTER pass 2 always reads 0 (verdict
    round-2 finding; the line sweeps read is the one that was wrong)."""
    return (
        f"{roots_n} roots + {orphans_n} orphans, "
        f"vendor −{vendor_n}, @generated −{gen_n}"
    )


def run_chunk(root: Path, chunk: list[str]) -> tuple[int, set[str], set[str], str | None]:
    """(rc, diverging, seen, first-`Error` stderr line) for one invocation."""
    proc = subprocess.run(
        ["rustfmt", "--check", "-l", "-v", *chunk],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    err_line = next(
        (l for l in proc.stderr.splitlines() if l.startswith("Error")), None
    )
    div, seen = parse_fmt_output(root, proc.stdout)
    return proc.returncode, div, seen, err_line


def rustfmt_version(root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["rustfmt", "--version"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError:
        return None
    return proc.stdout.strip().splitlines()[0] if proc.returncode == 0 else None


def cargo_targets(root: Path) -> tuple[set[str], list[str], list[str]]:
    """(editions, sorted in-root target src_paths, out-of-root src_paths)
    over the workspace members of `cargo metadata --no-deps`."""
    proc = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"cargo metadata exited {proc.returncode}: {proc.stderr.strip()[-500:]}"
        )
    meta = json.loads(proc.stdout)
    members = set(meta["workspace_members"])
    editions: set[str] = set()
    paths: set[str] = set()
    outside: list[str] = []
    root_s = str(root)
    for pkg in meta["packages"]:
        if pkg["id"] not in members:
            continue
        editions.add(pkg["edition"])
        for tgt in pkg["targets"]:
            sp = tgt["src_path"]
            if os.path.commonpath([root_s, sp]) == root_s:
                paths.add(sp)
            else:
                outside.append(sp)
    return editions, sorted(paths), sorted(outside)


def generated_files(files: list[Path]) -> list[Path]:
    """Tracked `.rs` whose HEADER carries the `@generated` marker — generator
    output the next gen run would revert. The generator's own source is not
    excluded: its marker sits in the emit template, not the header
    (measured: vectors_data.rs yes, its gen_vectors.rs example no)."""
    out: list[Path] = []
    for f in files:
        try:
            with open(f, "rb") as fh:
                head = fh.read(2048).decode("utf-8", "replace")
        except OSError:
            continue
        if "@generated" in "\n".join(head.splitlines()[:GENERATED_HEADER_LINES]):
            out.append(f)
    return out


def check_chunks(
    root: Path, label: str, paths: list[str], seen: set[str], diverging: set[str]
) -> str | None:
    """Run one pass's chunks, aggregating into `seen`/`diverging`. Returns a
    NO-VERDICT reason or None; fails fast on the first problem."""
    for i, chunk in enumerate(chunked(paths)):
        rc, div, sn, err = run_chunk(root, chunk)
        seen |= sn
        diverging |= div
        if err is not None:
            return f"{label} chunk {i + 1}: {err.strip()[:300]}"
        if rc not in (0, 1):
            return f"{label} chunk {i + 1}: rustfmt exited {rc}"
        if rc == 1 and not div and not sn:
            return f"{label} chunk {i + 1}: rc=1 with an empty listing (crashed instrument)"
        missing = missing_inputs(root, chunk, seen)
        if missing:
            return (
                f"{label} chunk {i + 1}: input(s) never reported by the walk "
                f"(silent-skip class): {', '.join(missing[:3])}"
            )
    return None


def selftest() -> list[str]:
    fails: list[str] = []
    # Each platform plants its OWN real spellings. The 1254 Windows lane runs
    # this gate on Windows; every other box is posix. Backslash-gluing a
    # posix root is wrong — `\` is a filename character there, so `q +
    # "\\a.rs"` is one weird component (`r\a.rs`), relpath climbs `../`, and
    # the planted keys can never equal {a.rs, b.rs, c.rs}. os.sep carries
    # the difference; the Windows arm stays byte-identical to its original.
    win = os.name == "nt"
    rstr = r"C:\r" if win else "/r"
    sep = "\\" if win else "/"
    q = ("\\\\?\\" + rstr) if win else rstr
    root = Path(rstr)
    a = f"{q}{sep}a.rs"
    c = f"{rstr}/b/../c.rs"  # a verbatim rustfmt spelling on BOTH platforms
    # The `Using rustfmt config file ... for <file>.rs` line names a .rs path
    # for a file it did NOT format — never diverging; `Formatting` lines are
    # `seen` in both spellings; diverging lines parse from the `\\?\`,
    # drive-letter, and posix spellings.
    out = (
        f"Using rustfmt config file {q}{sep}rustfmt.toml for {a}\n"
        f"Formatting {a}\nFormatting {c}\n"
        f"{a}\n{q}{sep}b.rs\n{c}\n"
        "Spent 0.001 secs in the parsing phase\n"
    )
    div, seen = parse_fmt_output(root, out)
    if div != {"a.rs", "b.rs", "c.rs"}:
        fails.append(f"parse diverging: {sorted(div)}")
    if seen != {"a.rs", "c.rs"}:
        fails.append(f"parse seen: {sorted(seen)}")
    if not win:
        # The two Windows-specific branches (the `\\?\` strip and the
        # drive-letter regex) must route to `div` from ANY box — asserted as
        # classification (div membership, never leaking into seen), not by
        # key: a posix relpath of `C:\r\z.rs` is a meaningless climb, but
        # the routing is platform-independent.
        w1 = normalise(root, r"\\?\C:\r\z1.rs")
        w2 = normalise(root, r"C:\r\z2.rs")
        d2, s2 = parse_fmt_output(root, "\\\\?\\C:\\r\\z1.rs\nC:\\r\\z2.rs\n")
        if w1 not in d2 or w2 not in d2:
            fails.append(f"windows-spelling classification: div={sorted(d2)}")
        if s2:
            fails.append(f"windows-spelling classification leaked into seen: {sorted(s2)}")
    # chunker: budget + cap respected, every file exactly once, an oversized
    # single path isolated in its own chunk.
    files = [os.path.join(rstr, f"f{i:03d}.rs") for i in range(300)]
    for c in chunked(files, budget=1_000, cap=10):
        if len(c) > 10 or sum(len(f) + 1 for f in c) > 1_000:
            fails.append(f"chunk over budget: {len(c)} files")
    flat = [f for c in chunked(files, budget=1_000, cap=10) for f in c]
    if flat != files:
        fails.append("chunker dropped or reordered files")
    long_path = os.path.join(rstr, "x" * 2_000 + ".rs")
    c2 = chunked([long_path, files[0]], budget=1_000, cap=10)
    if c2[0] != [long_path]:
        fails.append("oversized path not isolated")
    # coverage arithmetic: a missing input is detected, a present one is not.
    if missing_inputs(root, [os.path.join(rstr, "a.rs")], {"a.rs"}) != []:
        fails.append("coverage: present input flagged missing")
    if missing_inputs(root, [os.path.join(rstr, "a.rs")], set()) != ["a.rs"]:
        fails.append("coverage: missing input not detected")
    if verdict({"a.rs"}, {"a.rs"}) != ([], []):
        fails.append("exact match must be clean")
    if verdict({"a.rs", "n.rs"}, {"a.rs"}) != (["n.rs"], []):
        fails.append("a new drift must be UNPINNED")
    if verdict(set(), {"a.rs"}) != ([], ["a.rs"]):
        fails.append("a drained row must be STALE")
    if verdict({"x.rs"}, {"y.rs"}) != (["x.rs"], ["y.rs"]):
        fails.append("a swap must red both ways (membership, not count)")
    if format_buckets(3, 7, 2, 1) != "3 roots + 7 orphans, vendor −2, @generated −1":
        fails.append("buckets: the verdict line must echo the pass-2 orphan input count verbatim")
    return fails


def verdict(diverging: set[str], pins: set[str]) -> tuple[list[str], list[str]]:
    """(unpinned, stale) — the whole decision, extracted so the arms reach it."""
    return sorted(diverging - pins), sorted(pins - diverging)


def main() -> int:
    fails = selftest()
    if fails:
        for f in fails:
            print(f"✗ fmt gate self-test: {f}")
        return 2

    pins, errors = load_pins(PINS)
    if errors:
        for e in errors:
            print(f"✗ {e}")
        return 1

    version = rustfmt_version(ROOT)
    if version is None:
        print("✗ fmt gate NO VERDICT — rustfmt --version failed (rustup proxy/toolchain)")
        return 2

    try:
        editions, roots, outside = cargo_targets(ROOT)
    except RuntimeError as e:
        print(f"✗ fmt gate NO VERDICT — {e}")
        return 2
    if editions != EDITIONS_ALLOWED:
        print(
            f"✗ fmt gate NO VERDICT — workspace editions {sorted(editions)} != "
            f"{sorted(EDITIONS_ALLOWED)} (rustfmt.toml edition is the single source; "
            "a non-2024 crate needs a per-file --edition)"
        )
        return 2
    if outside:
        print(f"  fmt gate: {len(outside)} target src_path(s) outside ROOT, skipped: "
              + ", ".join(outside[:3]))

    tracked, vendor_n = tracked_walk.tracked_files(ROOT, "*.rs")
    tracked_rel = {normalise(ROOT, str(p)) for p in tracked}
    gen = generated_files(tracked)
    gen_rel = {normalise(ROOT, str(p)) for p in gen}
    if gen:
        print("  fmt gate: @generated header exclusion (never hand-format): "
              + ", ".join(normalise(ROOT, str(p)) for p in gen))
    if any(len(str(ROOT / rel)) + 1 > MAX_ARG_CHARS for rel in tracked_rel):
        print("✗ fmt gate NO VERDICT — a tracked path alone exceeds the chunk budget")
        return 2

    seen: set[str] = set()
    diverging: set[str] = set()

    # PASS 1 — the cargo-parity population (target roots; prior cargo-walk
    # verdicts stay comparable on this set).
    reason = check_chunks(ROOT, "roots", roots, seen, diverging)
    if reason is None:
        # PASS 2 — the ORPHAN bucket: tracked files the cargo walk never
        # reaches. Divergence here is UNPINNED like any other; the COUNT is
        # the measured delta from the cargo-walk population, captured HERE
        # (the pass-2 input count — never recomputed after the pass).
        orphans = sorted(tracked_rel - gen_rel - seen)
        orphans_n = len(orphans)
        print(f"  fmt gate: {len(roots)} target roots walked; {orphans_n} orphan file(s)")
        reason = check_chunks(ROOT, "orphan", [str(ROOT / rel) for rel in orphans], seen, diverging)
    if reason is not None:
        print(f"✗ fmt gate NO VERDICT — {reason}")
        return 2
    if len(seen) < MIN_FILES:
        print(f"✗ fmt gate BLIND — rustfmt reported {len(seen)} file(s) < floor {MIN_FILES}")
        return 2
    # The exclusion is by CLASS, not by reachability: a generated file some
    # future mod tree reaches must not read UNPINNED (none exists today —
    # vectors_data.rs is include!-only).
    diverging -= gen_rel

    unpinned, stale = verdict(diverging, pins)
    for f in unpinned:
        print(f"  ✗ UNPINNED {f} — run `rustfmt --edition 2024 {f}` and commit it")
    for f in stale:
        print(f"  ✗ STALE {f} — now rustfmt-clean (or gone); delete its row in {PINS.name}")
    buckets = format_buckets(len(roots), orphans_n, vendor_n, len(gen))
    if unpinned or stale:
        print(
            f"✗ fmt gate FAILED — {len(unpinned)} unpinned, {len(stale)} stale "
            f"over {len(seen)} files ({buckets}) [{version}]"
        )
        return 1
    print(
        f"✓ fmt gate PASSED — {len(seen)} files checked ({buckets}), "
        f"{len(pins)} pinned on the drain list [{version}]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
