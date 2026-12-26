#!/usr/bin/env python3
"""sweep_guard.py - the enforcement half of the sweep law (sprint!420).

A sweep-class lane (leftover-sweep, disk-clean, any reclaim pass) deletes
worktrees, mirrors, /tmp targets and branches. sprint!420: an unledgered sweep
deleted two LIVE lanes' state (an active gate world with a guard running
inside it, a 215G warm target, an UNMERGED branch on origin) with no record.
The standing law already forbade all of it; the gap was enforcement. This tool
is that enforcement: the delete verbs live INSIDE it, so a candidate can only
be removed after

  1. an assessment record is APPENDED + fsynced to the durable ledger
     (default ~/.local/state/sweep-ledger/<host>.jsonl) BEFORE the first rm;
  2. every refusal check passes:
       FRESH     - any file/dir in the tree has mtime < --min-age (default 24h)
       LIVE      - a process has its cwd or an open file under the path
                   (lsof), or a queued/running rig job names the path
       LEASE     - a LIVE `**Claimed:**` lease in a scanned repo's
                   .issues/.plans carries a number that the path name / branch
                   name carries (s053, i1225, fix/415-..., plan375 ...)
       UNMERGED  - a git worktree/branch tip reachable from no remote ref
                   (branch mode: not an ancestor of origin/<integration>)
       PROTECTED - integration / infrastructure branch names
       UNKNOWN   - a check could not run (no lsof, walk over budget, git
                   error) - an unknown is a refusal, never a pass.

Verbs:
  assess  <path>...                      record + verdict, deletes nothing
  delete  <path>...                      record, then delete only CLEAR paths
  scratch <file>... --reason TEXT [--delete]   recover reviewed untracked scratch
  branch  --repo R --branch B [--remote] [--delete] [--bundle F]
                                         same for a branch; F carries an
                                         unmerged tip whose commit is >= 7d old

Exit: 0 = every candidate CLEAR (and deleted, under delete), 1 = at least one
REFUSED (CLEAR ones still processed), 2 = usage / ledger unwritable (nothing
deleted - no record, no rm).

Unmerged-tip override (the leftover-sweep gray-item procedure): pass
`--bundle <file>` (tree AND branch mode); the tip is accepted only when
`git bundle verify` passes, the bundle carries the tip, AND the evidence is
>= 7 days quiet - tree mtime for paths, tip commit age for branches. Every
other refusal has no override - wait, mail the holder, or fold the lease.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_LEDGER = Path.home() / ".local" / "state" / "sweep-ledger"
DEFAULT_MIN_AGE_H = 24.0
BUNDLE_MIN_AGE_H = 24.0 * 7
WALK_BUDGET_S = 300.0
PROTECTED_BRANCHES = {"develop", "main", "master", "trunk", "HEAD"}
# Lane infrastructure that the "merged" predicate matches by construction
# (katgpt-rs issue 1262: sb-develop is re-ff'd every booking).
INFRA_BRANCHES = {"sb-develop"}
JOB_DIRS = (Path.home() / ".agent-mail" / "jobs" / "running",
            Path.home() / ".agent-mail" / "jobs" / "queue")
# Ticket numbers in a path/branch name: s053, i1225, p607, plan375,
# sprint-420, fix/415-mist, 1225-gate. 3-4 digits; over-matching only refuses.
NUM_TOKEN_RE = re.compile(r"(?<![0-9])(\d{3,4})(?![0-9])")


def _run(cmd: list[str], cwd: str | None = None, timeout: float = 120.0):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)


def _git(repo: str, *args: str, timeout: float = 120.0):
    return _run(["git", "-C", repo, *args], timeout=timeout)


# ---------------------------------------------------------------- checks

def newest_fresh(root: Path, min_age_s: float, budget_s: float, board_numbers: set[int]):
    """('fresh', path, age_s) on the first entry younger than min_age_s,
    ('quiet', newest_age_s) when none, ('unknown', why) over budget."""
    cutoff = time.time() - min_age_s
    deadline = time.monotonic() + budget_s
    newest = 0.0
    stack = [str(root)]
    try:
        st = os.lstat(root)
    except OSError as exc:
        return ("unknown", f"lstat: {exc}")
    newest = st.st_mtime
    if st.st_mtime > cutoff:
        return ("fresh", str(root), time.time() - st.st_mtime)
    # A checkout carries the whole tracked board. Its unrelated tickets are
    # not evidence of lane ownership. Loose scratch copies are different.
    checkout = (root / ".git").exists()
    if root.is_file():
        return ("quiet", time.time() - newest)
    while stack:
        if time.monotonic() > deadline:
            return ("unknown", f"walk over {budget_s:.0f}s budget")
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError as exc:
            return ("unknown", f"scandir: {exc}")
        board = not checkout and os.path.basename(d) in {".plans", ".issues", ".proposals"}
        with it:
            for e in it:
                if board and e.name.endswith(".md"):
                    match = re.match(r"^([0-9]+)_", e.name)
                    if match:
                        board_numbers.add(int(match.group(1)))
                try:
                    m = e.stat(follow_symlinks=False).st_mtime
                except OSError as exc:
                    return ("unknown", f"stat: {exc}")
                if m > cutoff:
                    return ("fresh", e.path, time.time() - m)
                newest = max(newest, m)
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
    return ("quiet", time.time() - newest)


def lsof_holders(paths: list[str]):
    """{path: [(pid, name)]} for every process with a cwd/open file under a
    path; None when lsof cannot run (=> UNKNOWN, a refusal)."""
    if shutil.which("lsof") is None:
        return None
    rc, out, _ = _run(["lsof", "-nP", "-w", "-Fpn"], timeout=180)
    if rc not in (0, 1) or not out:
        return None
    res: dict[str, list] = {p: [] for p in paths}
    pid = "?"
    for line in out.splitlines():
        if line.startswith("p"):
            pid = line[1:]
        elif line.startswith("n"):
            name = line[1:]
            for p in paths:
                if name == p or name.startswith(p + "/"):
                    if len(res[p]) < 5:
                        res[p].append((pid, name))
    return res


def job_refs(path: str, raw: str) -> list[str]:
    hits = []
    for d in JOB_DIRS:
        if not d.is_dir():
            continue
        for f in d.glob("*.json"):
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if path in text or raw in text:
                hits.append(f.name)
    return hits


def live_leases(repos: list[Path], now: datetime):
    """[(repo, file, number, session, expiry)] of LIVE leases; plus blind list."""
    here = Path(__file__).resolve()
    # The repo root is an ancestor (any depth: a copy outside the repo must not crash).
    for cand in [a / "scripts" for a in here.parents] + [Path.home() / "git" / "katgpt-rs" / "scripts"]:
        if (cand / "claim_lease_check.py").is_file():
            sys.path.insert(0, str(cand))
            break
    try:
        import claim_lease_check as clc  # noqa: E402
    except ImportError as exc:
        return [], [f"claim_lease_check unimportable: {exc}"]
    rows_out, blind = [], []
    for repo in repos:
        if not repo.is_dir():
            continue
        rows, b = clc.classify(repo, now)
        blind += [f"{repo.name}: {x}" for x in b]
        for r in rows:
            if r["state"] in ("MALFORMED", "EMBEDDED", "AMBIGUOUS"):
                blind.append(f"{repo.name}/{r['file']}: {r['state']} claim line")
            if r["state"] != "LIVE":
                continue
            m = re.match(r"^\.\w+/(\d+)_", r["file"])
            if m:
                rows_out.append((repo.name, r["file"], int(m.group(1)),
                                 r["session"], r["expiry"].isoformat()))
    return rows_out, blind


def name_numbers(*names: str) -> set[int]:
    out: set[int] = set()
    for n in names:
        out |= {int(x) for x in NUM_TOKEN_RE.findall(n or "")}
    return out


def git_info(path: Path):
    """None if not a git checkout, else dict(top, common, linked, head, branch)."""
    if not (path / ".git").exists():
        return None
    rc, out, _ = _git(str(path), "rev-parse", "--show-toplevel",
                      "--git-common-dir", "HEAD")
    if rc != 0:
        return {"error": "rev-parse failed"}
    top, common, head = out.split("\n")[:3]
    common_p = (path / common).resolve() if not os.path.isabs(common) else Path(common)
    _, br, _ = _git(str(path), "symbolic-ref", "--short", "-q", "HEAD")
    return {"top": top, "common": str(common_p),
            "linked": (path / ".git").is_file(), "head": head,
            "branch": br.strip()}


def tip_on_remote(repo: str, sha: str) -> bool | None:
    rc, out, _ = _git(repo, "for-each-ref", "--contains", sha,
                      "--format=%(refname)", "refs/remotes/")
    if rc != 0:
        return None
    return bool(out.strip())


def bundle_carries(bundle: str, repo: str, sha: str) -> bool:
    rc, _, _ = _git(repo, "bundle", "verify", bundle)
    if rc != 0:
        return False
    rc, out, _ = _git(repo, "bundle", "list-heads", bundle)
    if rc != 0:
        return False
    for line in out.splitlines():
        tip = line.split(" ", 1)[0]
        if tip == sha:
            return True
        if _git(repo, "merge-base", "--is-ancestor", sha, tip)[0] == 0:
            return True
    return False


# ---------------------------------------------------------------- assess

# Classification is advisory. Only the explicit scratch verb can retire
# an individual file. Never read the contents of untracked files.
PRIVATE_PATH = re.compile(
    r"(?i)(?:^|/)(?:\.git|\.aws|\.ssh|\.wrangler|\.env[^/]*|quest-lane|"
    r"[^/]*(?:secret|credential|password|token|private[_-]?key)[^/]*|"
    r"[^/]+\.(?:db|sqlite\d*|key|pem|p12)|wal\.log|lineage\.bin)(?:/|$)")


def scratch_floor(size: int) -> float:
    # Empty scratch placeholders carry no payload. Another lane's staging
    # always requires --min-age-h 48, including any empty marker files.
    return 48.0 if size else DEFAULT_MIN_AGE_H


def file_review(path: Path, xy: str, now: float) -> dict:
    if xy != "??":
        return dict(review="tracked" if xy[0] == " " else "index")
    if PRIVATE_PATH.search(path.as_posix()):
        return dict(review="private-or-runtime")
    try:
        st = path.lstat()
    except OSError:
        return dict(review="unknown")
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        return dict(review="link-or-special")
    age = (now - st.st_mtime) / 3600
    return dict(review="fresh" if age < scratch_floor(st.st_size) else "empty" if not st.st_size else "check-owner",
                hours=round(age, 2), size=st.st_size)


def scratch_identity(path: Path) -> list:
    # An exact literal ?? row excludes staged, ignored, tracked, nested
    # checkout entries and paths outside a worktree. Fail closed on odd bytes.
    rc, out, _ = _git(str(path.parent), "--no-optional-locks", "--literal-pathspecs",
                      "status", "--porcelain=v1", "-z", "--untracked-files=all",
                      "--", path.name)
    if rc or not out.startswith("?? ") or out.count("\0") != 1:
        raise ValueError("expected one untracked file")
    rel = out[3:-1]
    if Path(rel).name != path.name or PRIVATE_PATH.search(rel) or PRIVATE_PATH.search(str(path)):
        raise ValueError("private or ambiguous path")
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError("expected single-link regular file")
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def retire_scratch(rec: dict) -> str:
    # Same-filesystem rename preserves bytes and mode, including on a crash.
    # The unique recovery location is already in the fsynced assessment.
    path, dest = Path(rec["real"]), Path(rec["recovery"])
    try:
        if dest.exists() or dest.is_symlink() or scratch_identity(path) != rec["identity"]:
            return "scratch FAILED: changed since assessment"
        path.rename(dest)
        if dest.lstat().st_ino != rec["identity"][1]:
            return f"scratch FAILED: changed during move, retained at {dest}"
        return f"scratch preserved at {dest}"
    except (OSError, ValueError) as exc:
        return f"scratch FAILED: {exc}"


def assess_path(raw: str, ctx: dict, holders: dict | None) -> dict:
    p = Path(os.path.realpath(raw))
    rec = {"kind": "path", "target": raw, "real": str(p), "refusals": [],
           "notes": []}
    if Path(raw).is_symlink():
        rec["refusals"].append("PROTECTED: symlink")
        rec["verdict"] = "REFUSED"
        return rec
    if not p.exists():
        rec["verdict"] = "ABSENT"
        return rec
    ref = rec["refusals"]
    # Directory removal cannot retire individual files.
    min_age_s = ctx["min_age_s"]
    scratch = ctx.get("scratch")
    if scratch:
        try:
            if Path(raw).absolute() != p:
                raise ValueError("use the physical path without symlink components")
            rec["identity"] = scratch_identity(p)
            min_age_s = max(min_age_s, 3600 * scratch_floor(rec["identity"][2]))
            rec["reason"] = scratch
        except (ValueError, OSError) as exc:
            ref.append(f"PROTECTED: {exc}")
    elif not p.is_dir():
        ref.append("PROTECTED: individual files require scratch review")
    # FRESH
    nums = name_numbers(p.name)
    if scratch:
        rc, prefix, _ = _git(str(p.parent), "rev-parse", "--show-prefix")
        if rc:
            ref.append("UNKNOWN(git): checkout prefix unavailable")
        else:
            nums.update(name_numbers(prefix))
    fr = newest_fresh(p, min_age_s, ctx["budget_s"], nums)
    if fr[0] == "fresh":
        ref.append(f"FRESH: {fr[1]} modified {fr[2] / 3600:.1f}h ago "
                   f"(< {min_age_s / 3600:.0f}h)")
    elif fr[0] == "unknown":
        ref.append(f"UNKNOWN(mtime): {fr[1]}")
    else:
        rec["quiet_h"] = round(fr[1] / 3600, 1)
    # LIVE
    if holders is None:
        ref.append("UNKNOWN(liveness): lsof unavailable")
    elif holders.get(str(p)):
        ref.append("LIVE: process(es) under path: " + ", ".join(
            f"pid {a} {b}" for a, b in holders[str(p)]))
    jobs = job_refs(str(p), raw)
    if jobs:
        ref.append("LIVE: rig job(s) name the path: " + ", ".join(jobs))
    # git state
    gi = git_info(p)
    branch = ""
    if gi is not None:
        if "error" in gi:
            ref.append("UNKNOWN(git): " + gi["error"])
        else:
            branch = gi["branch"]
            rec["git"] = gi
            if branch in PROTECTED_BRANCHES | INFRA_BRANCHES and not gi["linked"]:
                ref.append(f"PROTECTED: a primary clone on {branch}")
            on = tip_on_remote(str(p), gi["head"])
            if on is None:
                ref.append("UNKNOWN(git): for-each-ref failed")
            elif not on:
                b = ctx.get("bundle")
                if b and bundle_carries(b, str(p), gi["head"]) and \
                        rec.get("quiet_h", 0) * 3600 >= BUNDLE_MIN_AGE_H:
                    rec["notes"].append(f"unmerged tip {gi['head'][:12]} carried by bundle {b}")
                else:
                    ref.append(f"UNMERGED: tip {gi['head'][:12]} on no remote ref"
                               " (override: --bundle <verified bundle> + >= 7d quiet)")
            rc, dirty, _ = _git(str(p), "--no-optional-locks", "status",
                                "--porcelain", "--untracked-files=normal")
            if rc:
                ref.append("UNKNOWN(git): status failed")
            elif dirty:
                ref.append("DIRTY: tracked or untracked changes in the worktree")
    # LEASE
    nums.update(name_numbers(branch))
    for repo, f, n, sess, exp in ctx["leases"]:
        if n in nums:
            ref.append(f"LEASE: {repo}/{f} live claim {sess} expires {exp}")
    rec["verdict"] = "REFUSED" if ref else "CLEAR"
    return rec


def absent_origin_ticket(repo: str, branch: str) -> bool:
    rc, mappings, _ = _git(repo, "config", "--get-all", "remote.origin.fetch")
    if rc or mappings.strip() != "+refs/heads/*:refs/remotes/origin/*":
        return False
    # Never remove an alias or a tracking name used as origin's default.
    ref = "refs/remotes/origin/" + branch
    if _git(repo, "symbolic-ref", "-q", ref)[0] != 1:
        return False
    rc, default, _ = _git(repo, "symbolic-ref", "-q", "refs/remotes/origin/HEAD")
    if rc not in (0, 1) or default.strip() == ref:
        return False
    if _git(repo, "check-ref-format", "refs/heads/" + branch)[0]:
        return False
    rc, out, _ = _git(repo, "ls-remote", "--exit-code", "--heads", "origin",
                      "refs/heads/" + branch)
    return rc == 2 and not out


def assess_branch(repo: str, branch: str, remote: bool, ctx: dict) -> dict:
    rec = {"kind": "branch", "target": f"{repo}:{branch}", "remote": remote,
           "refusals": [], "notes": []}
    ref = rec["refusals"]
    if branch in PROTECTED_BRANCHES or branch in INFRA_BRANCHES:
        ref.append(f"PROTECTED: {branch} is an integration/infrastructure branch")
    integ = ctx["integration"]
    if ctx.get("stale"):
        rec["stale"] = True
        remote = True
        if not re.fullmatch(r"(?:fix|feature|chore|sprint[^/]*)/.+", branch) or branch == integ:
            ref.append("PROTECTED: outside the ticket namespace")
        if ctx.get("bundle"):
            ref.append("PROTECTED: stale cleanup never accepts an unmerged override")
        if not absent_origin_ticket(repo, branch):
            ref.append("UNKNOWN: upstream live, nonstandard fetch mapping or lookup failed")
    if _git(repo, "fetch", "-q", "--no-prune", "origin", timeout=300)[0] != 0:
        ref.append("UNKNOWN(git): fetch origin failed - a stale ref lies")
    sha_ref = f"refs/remotes/origin/{branch}" if remote else f"refs/heads/{branch}"
    rc, sha, _ = _git(repo, "rev-parse", "-q", "--verify", sha_ref)
    if rc != 0:
        if rc != 1:
            ref.append("UNKNOWN(git): ref lookup failed")
        rec["verdict"] = "REFUSED" if ref else "ABSENT"
        return rec
    sha = sha.strip()
    rec["tip"] = sha
    rc, ts, _ = _git(repo, "log", "-1", "--format=%ct", sha)
    if rc == 0 and ts.strip():
        age = time.time() - int(ts.strip())
        rec["tip_age_h"] = round(age / 3600, 1)
    rc, _, _ = _git(repo, "merge-base", "--is-ancestor", sha, f"origin/{integ}")
    if rc != 0:
        b = ctx.get("bundle")
        if b and bundle_carries(b, repo, sha) and \
                rec.get("tip_age_h", 0) * 3600 >= BUNDLE_MIN_AGE_H:
            rec["notes"].append(f"unmerged tip {sha[:12]} carried by bundle {b}")
            rec["bundle_clear"] = True
        else:
            ref.append(f"UNMERGED: {sha[:12]} not an ancestor of origin/{integ}"
                       " (override: --bundle <verified bundle> + >= 7d tip age)")
    rc, wl, _ = _git(repo, "worktree", "list", "--porcelain")
    if rc:
        ref.append("UNKNOWN(git): worktree list failed")
    elif f"branch refs/heads/{branch}\n" in wl + "\n":
        ref.append("LIVE: the branch is checked out in a worktree (tear that down first)")
    for r, f, n, sess, exp in ctx["leases"]:
        if n in name_numbers(branch):
            ref.append(f"LEASE: {r}/{f} live claim {sess} expires {exp}")
    rec["verdict"] = "REFUSED" if ref else "CLEAR"
    return rec


# ---------------------------------------------------------------- ledger + act

def ledger_append(ledger_dir: Path, obj: dict) -> Path:
    ledger_dir.mkdir(parents=True, exist_ok=True)
    f = ledger_dir / f"{socket.gethostname().split('.')[0]}.jsonl"
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return f


def delete_path(rec: dict) -> str:
    p = rec["real"]
    if "recovery" in rec:
        return retire_scratch(rec)
    gi = rec.get("git")
    if gi and gi.get("linked"):
        parent = str(Path(gi["common"]).parent)
        rc, _, err = _git(parent, "worktree", "remove", "--force", p, timeout=600)
        if rc == 0:
            return f"git worktree remove (parent {parent})"
        shutil.rmtree(p, ignore_errors=True)
        _git(parent, "worktree", "prune")
        return f"rm -rf + worktree prune (parent {parent}; remove said: {err.strip()[:120]})"
    shutil.rmtree(p, ignore_errors=True)
    return "rm -rf" if not os.path.exists(p) else "rm -rf INCOMPLETE"


def delete_branch(rec: dict, repo: str, branch: str) -> str:
    if rec.get("stale"):
        if not absent_origin_ticket(repo, branch):
            return "tracking prune FAILED: upstream absence no longer confirmed"
        rc, _, err = _git(repo, "update-ref", "--no-deref", "-d",
                          "refs/remotes/origin/" + branch, rec["tip"])
        return "tracking prune ok" if rc == 0 else f"tracking prune FAILED: {err.strip()[:160]}"
    if rec["remote"]:
        rc, _, err = _git(repo, "push", "origin", "--delete", branch, timeout=300)
        return "push --delete ok" if rc == 0 else f"push --delete FAILED: {err.strip()[:160]}"
    # An unmerged tip cleared via the bundle override needs -D; plain -d
    # would refuse the very tip the record just carried.
    flag = "-D" if rec.get("bundle_clear") else "-d"
    rc, _, err = _git(repo, "branch", flag, branch)
    ok = f"branch {flag} ok" + (" (bundle-carried tip)" if rec.get("bundle_clear") else "")
    return ok if rc == 0 else f"branch {flag} FAILED: {err.strip()[:160]}"


# ---------------------------------------------------------------- read-only inventory

def inventory(repo: str, live: set[str], integration: str | None = None) -> dict:
    def git(*args):
        rc, out, _ = _git(repo, "--no-optional-locks", *args)
        if rc:
            raise RuntimeError(f"{args[0]} failed ({rc})")
        return out

    remotes = sorted(git("remote").splitlines(), key=len, reverse=True)
    fields = "%(refname)%09%(objectname)%09%(committerdate:iso-strict)%09%(symref)"
    refs = [line.split("\t") for line in git(
        "for-each-ref", "--format=" + fields, "refs/heads", "refs/remotes").splitlines()]
    names = {row[0] for row in refs}
    bases = [integration] if integration else ["develop", "main", "master"]
    base = next(("refs/remotes/origin/" + b for b in bases
                 if "refs/remotes/origin/" + b in names), None)
    merged = set(git("for-each-ref", "--merged=" + base, "--format=%(refname)",
                     "refs/heads", "refs/remotes").splitlines()) if base else set()
    errors = [] if base else ["missing integration ref"]
    heads = {}
    for remote in sorted(live.intersection(remotes)):
        try:
            rows = git("ls-remote", "--heads", "--", remote).splitlines()
            heads[remote] = {ref.removeprefix("refs/heads/"): oid
                             for oid, ref in (line.split("\t") for line in rows)}
        except (RuntimeError, ValueError):
            errors.append(f"{remote} heads unavailable")

    branches = []
    for ref, oid, date, sym in refs:
        local = ref.startswith("refs/heads/")
        tail = ref.removeprefix("refs/heads/" if local else "refs/remotes/")
        remote = None if local else next((r for r in remotes if tail.startswith(r + "/")),
                                         tail.partition("/")[0])
        name = tail if local else tail[len(remote) + 1:]
        state = "local" if local else "unchecked"
        if sym:
            state = "symbolic"
        elif not local and remote not in remotes:
            state = "unconfigured"
        elif remote in heads:
            actual = heads[remote].pop(name, None)
            state = "stale" if actual is None else "live" if actual == oid else "changed"
        protected = bool(sym or name in PROTECTED_BRANCHES | INFRA_BRANCHES
                         or ref == base or name == integration)
        branches.append(dict(ref=ref, tip=oid, date=date, remote=remote, state=state,
                             protected=protected, merged=ref in merged if base else None))
    # -z preserves whitespace and embedded newlines. Disable renames so each
    # record describes exactly one path, including both halves of a move.
    dirty = []
    now = time.time()
    # Text-mode subprocesses normalize CRLF and replace undecodable bytes.
    try:
        status = subprocess.check_output(
            ["git", "--no-optional-locks", "-C", repo, "status", "--porcelain=v1",
             "-z", "--no-renames", "--untracked-files=all"], timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("status failed") from exc
    top = Path(git("rev-parse", "--show-toplevel").rstrip("\n"))
    for row in os.fsdecode(status).split("\0"):
        if row:
            name = row[3:]
            review = file_review(top / name, row[:2], now)
            if row[:2] == "MM":
                # The index can carry a reversal even when the file on disk
                # already matches HEAD. Never collapse this to clean.
                rc, _, _ = _git(str(top), "--no-optional-locks", "--literal-pathspecs",
                                "diff", "--quiet", "--no-ext-diff", "--no-textconv",
                                "HEAD", "--", name)
                if rc == 0:
                    review["review"] = "index-only-delta"
                elif rc != 1:
                    raise RuntimeError("HEAD comparison failed")
            dirty.append(dict(xy=row[:2], path=name, **review))
    trees = git("worktree", "list", "--porcelain", "-z").split("\0\0")
    return dict(repo=repo, base=base, branches=branches, dirty=dirty, errors=errors,
                worktrees=[t.split("\0") for t in trees if t],
                live_only={r: h for r, h in heads.items() if h})


def survey(args) -> int:
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    repos = args.repo
    errors = []
    if not repos:
        scripts = Path(__file__).resolve().parents[4] / "scripts"
        sys.path.insert(0, str(scripts))
        from fetch_contract_repos import population
        from skill_repo_set_gate import read_snapshot
        expected = set(read_snapshot())
        found = dict(population(scripts.parent.parent))
        if expected != found.keys():
            errors.append(f"population mismatch {sorted(expected.symmetric_difference(found))}")
        repos = [str(p) for p in found.values()]

    def check(repo):
        try:
            return inventory(repo, set(args.live), args.integration)
        except (RuntimeError, ValueError) as exc:
            return dict(repo=repo, errors=[str(exc)])

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(check, repos))
    counts = Counter(b["state"] for row in rows for b in row.get("branches", []))
    changes = Counter(d["xy"] for row in rows for d in row.get("dirty", []))
    incomplete = not rows or bool(errors) or any(row["errors"] for row in rows)
    json.dump(dict(repositories=rows, errors=errors, incomplete=incomplete,
                   totals=dict(repos=len(rows), refs=sum(counts.values()), states=counts,
                               dirty=sum(changes.values()), xy=changes,
                               review=Counter(d["review"] for row in rows for d in row.get("dirty", [])),
                               worktrees=sum(len(r.get("worktrees", [])) for r in rows))),
              sys.stdout, indent=2)
    print()
    return 2 if incomplete else 0


def make_ctx(args) -> dict:
    now = datetime.now(timezone.utc)
    lease_repos = [Path(x) for x in (args.lease_repo or [])]
    if not args.lease_repo:
        scripts = Path(__file__).resolve().parents[4] / "scripts"
        if not (scripts / "repo_alias.py").is_file():
            scripts = Path.home() / "git" / "katgpt-rs" / "scripts"
        if not (scripts / "repo_alias.py").is_file():
            raise SystemExit("Cannot resolve default lease board. Supply --lease-repo.")
        sys.path.insert(0, str(scripts))
        import repo_alias
        lease_repos = [repo_alias.real(Path.home() / "git" / "mmorpg-sprints")]
        if not all((lease_repos[0] / d).is_dir() for d in (".issues", ".plans")):
            raise SystemExit("Default lease board incomplete. Check workspace aliases.")
    if any(not any((r / d).is_dir() for d in (".issues", ".plans")) for r in lease_repos):
        raise SystemExit("Lease board incomplete. Check aliases and --lease-repo.")
    leases, blind = live_leases(lease_repos, now)
    return {"min_age_s": args.min_age_h * 3600, "budget_s": args.walk_budget,
            "leases": leases, "lease_blind": blind,
            "lease_repos": [str(r) for r in lease_repos],
            "bundle": getattr(args, "bundle", None),
            "integration": getattr(args, "integration", "develop")}


def run(args) -> int:
    ctx = make_ctx(args)
    ctx["stale"] = getattr(args, "stale", False)
    if args.verb == "scratch":
        if not args.reason.strip():
            raise SystemExit("scratch requires terminal ownership evidence")
        ctx["scratch"] = args.reason
    session = os.environ.get("AGENT_MAIL_NAME") or args.session or "unknown"
    head = {"ts": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
            "session": session, "verb": args.verb, "cwd": os.getcwd(),
            "lease_repos": ctx["lease_repos"], "live_leases": len(ctx["leases"]),
            "lease_blind": ctx["lease_blind"]}
    recs: list[dict] = []
    if args.verb == "branch":
        for r in args.repo:
            for b in args.branch:
                recs.append(assess_branch(r, b, args.remote, ctx))
    else:
        reals = [os.path.realpath(t) for t in args.paths]
        holders = lsof_holders(reals)
        recs = [assess_path(t, ctx, holders) for t in args.paths]
    # Lease blindness: a malformed claim line could hide the very lease that
    # protects a candidate - a blind lease scan refuses every delete.
    if ctx["lease_blind"]:
        for r in recs:
            if r["verdict"] == "CLEAR":
                r["refusals"].append("UNKNOWN(lease): scan blind - "
                                     + "; ".join(ctx["lease_blind"][:3]))
                r["verdict"] = "REFUSED"
    acting = args.verb == "delete" or (args.verb in ("branch", "scratch") and args.delete)
    if acting and args.verb == "scratch":
        for rec in recs:
            if rec["verdict"] == "CLEAR":
                root = DEFAULT_LEDGER / "recovery"
                root.mkdir(parents=True, exist_ok=True, mode=0o700)
                folder = Path(tempfile.mkdtemp(dir=root))
                rec["recovery"] = str(folder / Path(rec["real"]).name)
    head["acting"] = acting
    head["records"] = recs
    try:
        ledger = ledger_append(Path(args.ledger), {"phase": "assessment", **head})
    except OSError as exc:
        print(f"sweep_guard: ledger unwritable ({exc}) - nothing deleted", file=sys.stderr)
        return 2
    rc = 0
    for r in recs:
        line = f"{r['verdict']:8} {r['target']}"
        if r["verdict"] == "REFUSED":
            rc = 1
            line += "\n" + "\n".join("         - " + x for x in r["refusals"])
        print(line)
        if acting and r["verdict"] == "CLEAR":
            if r["kind"] == "path":
                act = delete_path(r)
            else:
                repo, branch = r["target"].split(":", 1)
                act = delete_branch(r, repo, branch)
            if "FAILED" in act or "INCOMPLETE" in act:
                rc = 1
            print(f"         -> {act}")
            ledger_append(Path(args.ledger), {"phase": "action", "ts":
                          datetime.now(timezone.utc).isoformat(), "session": session,
                          "target": r["target"], "action": act})
    print(f"sweep_guard: ledger {ledger} ({len(recs)} record(s), "
          f"{sum(r['verdict'] == 'CLEAR' for r in recs)} clear)")
    return rc


# ---------------------------------------------------------------- self-test

def self_test() -> int:
    fails: list[str] = []
    base = Path(tempfile.mkdtemp(prefix="sweep_guard_st_"))
    try:
        def sh(*a, cwd=None, env=None):
            p = subprocess.run(list(a), cwd=cwd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env=env)
            if p.returncode != 0:
                raise RuntimeError(f"{a}: {p.stderr}")
            return p.stdout

        origin = base / "origin.git"
        sh("git", "init", "-q", "--bare", "-b", "develop", str(origin))
        clone = base / "clone"
        sh("git", "clone", "-q", str(origin), str(clone))
        for k, v in (("user.email", "t@t"), ("user.name", "t"), ("commit.gpgSign", "false")):
            sh("git", "-C", str(clone), "config", k, v)
        sh("git", "-C", str(clone), "checkout", "-q", "-b", "develop")
        (clone / "a").write_text("a\n", encoding="utf-8")
        sh("git", "-C", str(clone), "add", "a")
        sh("git", "-C", str(clone), "commit", "-q", "-m", "a")
        sh("git", "-C", str(clone), "push", "-q", "origin", "develop")
        sh("git", "-C", str(clone), "remote", "add", "peer", str(origin))
        for ref in ("refs/remotes/peer/wip/foo", "refs/remotes/origin/fix/old",
                    "refs/heads/feat/kept"):
            sh("git", "-C", str(clone), "update-ref", ref, "HEAD")
        odd = clone / "two words"
        odd.write_text("x", encoding="utf-8")
        report = inventory(str(clone), {"origin", "peer"})
        states = {b["ref"]: b["state"] for b in report["branches"]}
        if (report["errors"] or states.get("refs/remotes/peer/wip/foo") != "stale"
                or states.get("refs/heads/feat/kept") != "local"
                or states.get("refs/remotes/origin/develop") != "live"
                or [(d["xy"], d["path"], d["review"]) for d in report["dirty"]]
                != [("??", odd.name, "fresh")]
                or len(report["worktrees"]) != 1):
            fails.append(f"inventory mismatch {report}")
        if not any(x.startswith("DIRTY") for x in assess_path(
                str(clone), dict(min_age_s=86400, budget_s=60, leases=[]), {})["refusals"]):
            fails.append("untracked worktree was not refused")
        ctx = dict(min_age_s=172800, budget_s=60, leases=[], scratch="fixture")
        def assess_file(file):
            return assess_path(str(file.parent.resolve() / file.name), ctx, {})
        if assess_file(odd)["verdict"] != "REFUSED":
            fails.append("fresh scratch accepted")
        test_age = time.time() - 36 * 3600
        os.utime(odd, (test_age, test_age))
        ctx["min_age_s"] = 86400
        if assess_file(odd)["verdict"] != "REFUSED":
            fails.append("nonempty scratch below 48 hours accepted")
        empty = clone / "empty.txt"
        empty.touch()
        os.utime(empty, (test_age, test_age))
        if assess_file(empty)["verdict"] != "CLEAR":
            fails.append("old empty placeholder refused")
        ctx["min_age_s"] = 172800
        if assess_file(empty)["verdict"] != "REFUSED":
            fails.append("explicit age floor violated")
        empty.unlink()
        old_time = time.time() - 200000
        os.utime(odd, (old_time, old_time))
        rec = assess_file(odd)
        dest = base / "recovered"
        rec["recovery"] = str(dest)
        sh("git", "-C", str(clone), "add", "--", odd.name)
        if "FAILED" not in retire_scratch(rec) or assess_file(odd)["verdict"] != "REFUSED":
            fails.append("staged scratch accepted")
        sh("git", "-C", str(clone), "rm", "--cached", "--", odd.name)
        if assess_file(odd)["verdict"] != "CLEAR" or "FAILED" in retire_scratch(rec):
            fails.append("old scratch not recoverable")
        if not dest.exists() or dest.read_bytes() != b"x" or odd.exists():
            fails.append("scratch recovery mismatch")
        if file_review(clone / "quest-lane/lane_secret", "??", time.time())["review"] != "private-or-runtime":
            fails.append("runtime secret not protected")
        link = clone / "link"
        link.symlink_to(dest)
        if assess_file(link)["verdict"] != "REFUSED":
            fails.append("symlink scratch accepted")
        link.unlink()
        odd.write_bytes(b"old")
        os.utime(odd, (old_time, old_time))
        rec = assess_file(odd)
        rec["recovery"] = str(base / "must-not-move")
        odd.write_bytes(b"replacement")
        if "FAILED" not in retire_scratch(rec) or not odd.exists():
            fails.append("changed scratch accepted")
        odd.unlink()
        sh("git", "-C", str(clone), "symbolic-ref", "refs/remotes/origin/fix/alias",
           "refs/remotes/origin/fix/old")
        original = clone / "a"
        original.write_bytes(b"staged\n")
        sh("git", "-C", str(clone), "add", "a")
        original.write_bytes(b"a\n")
        if inventory(str(clone), set())["dirty"] != [
                {"xy": "MM", "path": "a", "review": "index-only-delta"}]:
            fails.append("staged reversal missed")
        sh("git", "-C", str(clone), "add", "a")
        stale_ctx = dict(integration="develop", leases=[], stale=True)
        for name, expected in (("develop", "REFUSED"), ("fix/alias", "REFUSED"), ("fix/old", "CLEAR")):
            result = assess_branch(str(clone), name, False, stale_ctx)
            if result["verdict"] != expected:
                fails.append(f"stale {name}: {result}")
        sh("git", "-C", str(clone), "symbolic-ref", "--delete", "refs/remotes/origin/fix/alias")
        merged = base / "wt-merged"
        sh("git", "-C", str(clone), "worktree", "add", "-q", "--detach", str(merged), "develop")
        unmerged = base / "wt-unmerged"
        sh("git", "-C", str(clone), "worktree", "add", "-q", "-b", "fix/x", str(unmerged), "develop")
        (unmerged / "b").write_text("b\n", encoding="utf-8")
        sh("git", "-C", str(unmerged), "add", "b")
        # Backdate past the bundle-override quiet bar (7d) so the branch arm
        # of the override is exercisable in-test.
        old_date = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - 8 * 86400))
        sh("git", "-C", str(unmerged), "commit", "-q", "-m", "b", env={
            **os.environ, "GIT_AUTHOR_DATE": old_date, "GIT_COMMITTER_DATE": old_date})
        leased = base / "s777-mirror"
        leased.mkdir()
        (leased / "f").write_text("x", encoding="utf-8")
        fresh = base / "scratch-fresh"
        fresh.mkdir()
        (fresh / "f").write_text("x", encoding="utf-8")
        old = base / "scratch-old"
        old.mkdir()
        (old / "f").write_text("x", encoding="utf-8")
        live = base / "scratch-live"
        live.mkdir()
        (live / "f").write_text("x", encoding="utf-8")
        board = base / "board"
        try:
            make_ctx(argparse.Namespace(lease_repo=[str(board)]))
        except SystemExit:
            pass
        else:
            fails.append("missing lease board accepted")
        (board / ".issues").mkdir(parents=True)
        (board / ".issues" / "777_x.md").write_text(
            "# x\n\n**Status:** OPEN\n**Claimed:** lane-a, 1796892746, expires 2999-01-01T00:00:00Z\n",
            encoding="utf-8")
        past = time.time() - 3 * 86400
        nested = base / "scaffold"
        (nested / "draft" / ".plans").mkdir(parents=True)
        (nested / "draft" / ".plans" / "777_copy.md").touch()
        (old / "777_output.log").touch()
        for root in (merged, unmerged, leased, nested, old, live):
            for dp, dns, fns in os.walk(root):
                for n in fns + dns:
                    os.utime(os.path.join(dp, n), (past, past), follow_symlinks=False)
                os.utime(dp, (past, past))
        # Exercise actual CLI dispatch, including --delete and both ledger phases.
        probe = clone.resolve() / "scratch-cli"
        probe.write_bytes(b"recoverable")
        os.utime(probe, (past, past))
        sandbox = base / "private"
        env = dict(os.environ, HOME=str(sandbox))
        cmd = [sys.executable, str(Path(__file__).resolve()), "--lease-repo", str(board),
               "scratch", str(probe), "--reason", "closed fixture"]
        sh(*cmd, env=env)
        if not probe.exists():
            fails.append("dry run moved scratch")
        sh(*cmd, "--delete", env=env)
        backups = list(sandbox.rglob("scratch-cli"))
        if probe.exists() or len(backups) != 1 or backups[0].read_bytes() != b"recoverable":
            fails.append("scratch CLI did not move file into recovery")
        proc = subprocess.Popen(["sleep", "60"], cwd=str(live))
        try:
            ns = argparse.Namespace(verb="assess", paths=[str(x) for x in (
                merged, unmerged, leased, nested, fresh, old, live)], min_age_h=24.0,
                walk_budget=60.0, lease_repo=[str(board)], ledger=str(base / "ledger"),
                session="selftest", bundle=None)
            ctx = make_ctx(ns)
            holders = lsof_holders([os.path.realpath(x) for x in ns.paths])
            got = {Path(t).name: assess_path(t, ctx, holders) for t in ns.paths}
        finally:
            proc.kill()
            proc.wait()

        def expect(name, verdict, cls=None):
            r = got[name]
            if r["verdict"] != verdict:
                fails.append(f"{name}: {r['verdict']} != {verdict} {r['refusals']}")
            elif cls and not any(x.startswith(cls) for x in r["refusals"]):
                fails.append(f"{name}: no {cls} refusal in {r['refusals']}")
        expect("wt-merged", "CLEAR")
        expect("scratch-old", "CLEAR")
        expect("wt-unmerged", "REFUSED", "UNMERGED")
        expect("scaffold", "REFUSED", "LEASE")
        expect("s777-mirror", "REFUSED", "LEASE")
        expect("scratch-fresh", "REFUSED", "FRESH")
        expect("scratch-live", "REFUSED", "LIVE")
        # delete verb: the record precedes the rm, refused paths survive.
        ns.verb = "delete"
        ns.paths = [str(old), str(fresh)]
        rc = run(ns)
        led = (base / "ledger").glob("*.jsonl")
        lines = [json.loads(x) for f in led for x in f.read_text(encoding="utf-8").splitlines()]
        if rc != 1 or old.exists() or not fresh.exists():
            fails.append(f"delete: rc={rc} old_exists={old.exists()} fresh_exists={fresh.exists()}")
        if not lines or lines[0]["phase"] != "assessment" or lines[-1]["phase"] != "action":
            fails.append("delete: ledger order is not assessment-then-action")
        # branch verb: unmerged + protected refuse.
        bns = argparse.Namespace(verb="branch", repo=[str(clone)], branch=["fix/x", "develop"],
                                 remote=False, delete=True, integration="develop",
                                 min_age_h=24.0, walk_budget=60.0, lease_repo=[str(board)],
                                 ledger=str(base / "ledger"), session="selftest", bundle=None)
        sh("git", "-C", str(clone), "worktree", "remove", "--force", str(unmerged))
        rc = run(bns)
        _, out, _ = _git(str(clone), "branch", "--list", "fix/x")
        if rc != 1 or "fix/x" not in out:
            fails.append(f"branch: rc={rc}, unmerged fix/x deleted={'fix/x' not in out}")
        # branch bundle override (issue 1269): the unmerged tip is CLEAR only
        # under a verified bundle carrying it + >= 7d tip age.
        bnd = base / "fixx.bundle"
        sh("git", "-C", str(clone), "bundle", "create", str(bnd), "fix/x")
        bnd_other = base / "develop.bundle"
        sh("git", "-C", str(clone), "bundle", "create", str(bnd_other), "develop")
        def branch_ns(bundle):
            return argparse.Namespace(verb="branch", repo=[str(clone)], branch=["fix/x"],
                                      remote=False, delete=False, integration="develop",
                                      min_age_h=24.0, walk_budget=60.0, lease_repo=[str(board)],
                                      ledger=str(base / "ledger"), session="selftest", bundle=bundle)
        stale_ns = branch_ns(None)
        stale_ns.branch = ["fix/old"]
        stale_ns.delete = stale_ns.stale = True
        if (run(stale_ns) or _git(str(clone), "show-ref", "--verify", "--quiet",
                                  "refs/remotes/origin/fix/old")[0] != 1
                or _git(str(clone), "show-ref", "--verify", "--quiet",
                        "refs/remotes/peer/wip/foo")[0]):
            fails.append("targeted tracking prune failed or removed a peer ref")
        got_ok = assess_branch(str(clone), "fix/x", False, make_ctx(branch_ns(str(bnd))))
        if got_ok["verdict"] != "CLEAR" or not got_ok.get("bundle_clear"):
            fails.append(f"branch+bundle: {got_ok['verdict']} {got_ok['refusals']} notes={got_ok['notes']}")
        got_none = assess_branch(str(clone), "fix/x", False, make_ctx(branch_ns(None)))
        if got_none["verdict"] != "REFUSED" or not any(
                x.startswith("UNMERGED") for x in got_none["refusals"]):
            fails.append(f"branch-nobundle: {got_none['verdict']} {got_none['refusals']}")
        got_wrong = assess_branch(str(clone), "fix/x", False, make_ctx(branch_ns(str(bnd_other))))
        if got_wrong["verdict"] != "REFUSED" or not any(
                x.startswith("UNMERGED") for x in got_wrong["refusals"]):
            fails.append(f"branch-wrongbundle: {got_wrong['verdict']} {got_wrong['refusals']}")
        # delete under the override: -D must actually remove the unmerged tip.
        bns.branch = ["fix/x"]
        bns.bundle = str(bnd)
        rc = run(bns)
        _, out, _ = _git(str(clone), "branch", "--list", "fix/x")
        if rc != 0 or "fix/x" in out:
            fails.append(f"branch+bundle delete: rc={rc}, fix/x still present")
    except Exception as exc:  # noqa: BLE001 - a crashed arm is a failure
        fails.append(f"crash: {exc!r}")
    finally:
        shutil.rmtree(base, ignore_errors=True)
    for f in fails:
        print("FAIL:", f)
    print(f"sweep_guard self-test: {'PASS' if not fails else 'FAIL'} - {len(fails)} failure(s)")
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--min-age-h", type=float, default=DEFAULT_MIN_AGE_H,
                    help="refuse a tree with any entry younger than this (floor 24)")
    ap.add_argument("--walk-budget", type=float, default=WALK_BUDGET_S)
    ap.add_argument("--lease-repo", action="append",
                    help="repo whose .issues/.plans leases protect candidates "
                         "(default workspace sprint board via repo_alias; repeatable)")
    ap.add_argument("--session", help="who is sweeping (default $AGENT_MAIL_NAME)")
    sub = ap.add_subparsers(dest="verb", required=True)
    for v in ("assess", "delete"):
        sp = sub.add_parser(v)
        sp.add_argument("paths", nargs="+")
        sp.add_argument("--bundle", help="verified bundle carrying an unmerged tip")
    sp = sub.add_parser("scratch", help="assess named untracked files or move them to private recovery")
    sp.add_argument("paths", nargs="+")
    sp.add_argument("--reason", required=True, help="closed ticket or release receipt and recoverability")
    sp.add_argument("--delete", action="store_true")
    bp = sub.add_parser("branch")
    bp.add_argument("--repo", action="append", required=True)
    bp.add_argument("--branch", action="append", required=True)
    mode = bp.add_mutually_exclusive_group()
    mode.add_argument("--stale", action="store_true",
                      help="only prune an absent, merged origin tracking ref")
    mode.add_argument("--remote", action="store_true", help="the origin branch, not the local one")
    bp.add_argument("--delete", action="store_true")
    bp.add_argument("--bundle", help="verified bundle carrying an unmerged tip")
    bp.add_argument("--integration", default="develop")
    inv = sub.add_parser("survey", help="read-only JSON inventory, all contract repos by default")
    inv.add_argument("--repo", action="append")
    inv.add_argument("--live", action="append", default=[], metavar="REMOTE",
                     help="compare cached heads with this remote, repeatable")
    inv.add_argument("--integration")
    sub.add_parser("self-test")
    args = ap.parse_args()
    if args.verb == "survey":
        return survey(args)
    if args.verb == "self-test":
        return self_test()
    if not (DEFAULT_MIN_AGE_H <= args.min_age_h < float("inf")):
        print("sweep_guard: --min-age-h below the 24h floor is refused", file=sys.stderr)
        return 2
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
