#!/usr/bin/env python3
"""Machine-local ON-DISK -> CONTRACT name mapping for the derived repo walk.

The contract repo names live in tracked artifacts (`repo_set.txt`, the drift
floors and expected-pin files, the AGENTS.md census), and the workspace
`derive_repos` / `derive_population` predicates return directory names read
from the live workspace. When a box's on-disk sibling directory names differ
from the contract names -- an owner-side rename that this repo's tracked
instruments must not hard-code -- this optional, GITIGNORED map translates the
derived names so every instrument and every tracked pin speaks ONE vocabulary.

The map file is `scripts/repo_alias.local.txt` (gitignored): one
`on-disk=contract` row per line, `#` comments allowed. Machine-local by
design -- the on-disk names may be private -- and the CONTENT never enters
tracked files or gate stdout: the only disclosure is a once-per-process
stderr line printing the COUNT, because run logs get pasted into tracked docs.

Absent file -> identity mapping, so CI (single checkout), fresh clones, and
the population_sync_gate synthetic-workspace canaries are untouched by
construction. Malformed rows exit loud: a silently skipped row is a population
change nobody can audit.

Not a contract-repo predicate (population_sync_gate's registry is unchanged):
this is a name codec consumed BY the predicates, not an eleventh population.
It also carries the ONE per-directory membership test every registered walk
calls (`is_contract_repo_dir`, riir-refine Issue 266) — a test, not a walk.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ALIAS_FILE = Path(__file__).resolve().parent / "repo_alias.local.txt"

_loaded: dict[str, str] | None = None


def _load() -> dict[str, str]:
    global _loaded
    if _loaded is None:
        _loaded = {}
        if ALIAS_FILE.is_file():
            for lineno, raw in enumerate(
                ALIAS_FILE.read_text(encoding="utf-8").splitlines(), 1
            ):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    raise SystemExit(
                        f"⛔ {ALIAS_FILE.name}:{lineno}: malformed row, "
                        f"want on-disk=contract: {line!r}"
                    )
                disk, contract = (s.strip() for s in line.split("=", 1))
                if not disk or not contract:
                    raise SystemExit(
                        f"⛔ {ALIAS_FILE.name}:{lineno}: empty side in row: {line!r}"
                    )
                if disk in _loaded:
                    raise SystemExit(
                        f"⛔ {ALIAS_FILE.name}:{lineno}: duplicate on-disk row "
                        f"for {disk!r}"
                    )
                _loaded[disk] = contract
            if _loaded:
                # Count-only disclosure -- never the names; run logs get
                # pasted into tracked docs.
                print(
                    f"[repo-alias] {len(_loaded)} local name mapping(s) active",
                    file=sys.stderr,
                )
    return _loaded


def apply(names) -> list[str]:
    """Translate derived on-disk directory names into contract names (sorted)."""
    m = _load()
    return sorted(m.get(n, n) for n in names)


def disk(contract: str) -> str:
    """The on-disk directory name for a contract name (identity if unmapped)."""
    for d, c in _load().items():
        if c == contract:
            return d
    return contract


def real(repo: Path) -> Path:
    """The on-disk directory for a (possibly contract-named) repo path.

    Issue 842: the derived predicates return CONTRACT names, and every pin,
    floor and snapshot is keyed on that vocabulary — but the DIRECTORY is the
    on-disk spelling, which on an alias box is a different name. `derive_repos`
    hands out `WORKSPACE / <contract-name>` handles that open nothing; every
    file-access seam resolves through this and keeps labeling by the handle's
    own `.name`, so pins, verdicts and stdout stay in the contract vocabulary
    (the alias CONTENT must never reach stdout — run logs get pasted into
    tracked docs).

    Identity for any unmapped name, which is what makes it fixture-safe: a
    selftest's `tmp_ws / "fakerepo"` resolves to itself on every box.
    """
    return repo.parent / disk(repo.name)


def display(name: str) -> str:
    """The contract spelling of one name, for gate OUTPUT lines."""
    return _load().get(name, name)


# riir-refine Issue 266 (the i265 repo-id law, riir-deployer `560ae4f`): a
# repo's identity is its `origin` basename; the dirname is only a fallback.
_ORIGIN_URL = re.compile(r'^\[remote "origin"\][^\[]*?^\s*url\s*=\s*(\S+)', re.M | re.S)


def origin_basename(repo) -> str | None:
    """`origin`'s repo basename read from `<repo>/.git/config` (one file read,
    no git subprocess), `.git` stripped; None when there is no origin."""
    try:
        cfg = (Path(repo) / ".git" / "config").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = _ORIGIN_URL.search(cfg)
    if not m:
        return None
    base = m.group(1).rstrip("/").rsplit("/", 1)[-1].rsplit(":", 1)[-1]
    base = base[:-4] if base.endswith(".git") else base
    return base or None


def is_contract_repo_dir(d) -> bool:
    """The ONE contract-repo membership test (every `derive_repos` /
    `derive_population` walk calls it): a root BOUNDARY.md and a `.git`
    DIRECTORY (a worktree's `.git` is a FILE — it would double-count), and NOT
    an alias of a repo the walk already holds:

    - a SYMLINK (the i131-* mirror links — `is_dir()` follows them);
    - a second full CLONE under another dirname whose `origin` names a
      canonical clone present beside it (a lane's scratch clone, e.g.
      `s121-rate-wt` = seal-render, measured on amo 2026-11-30).

    Canonical clones are a fixed point (origin basename == dirname), so the
    alias skip never touches them; a sole clone with a foreign origin and no
    canonical twin keeps today's dirname behaviour. The riir-ai boundary gate
    carries the same rule in shell (`dup_clone_of_canonical`).
    """
    d = Path(d)
    if d.is_symlink() or not d.is_dir():
        return False
    if not (d / "BOUNDARY.md").is_file() or not (d / ".git").is_dir():
        return False
    ident = origin_basename(d)
    return not (ident and ident != d.name and (d.parent / ident / ".git").is_dir())
