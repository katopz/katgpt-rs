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

def newest_fresh(root: Path, min_age_s: float, budget_s: float):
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
    while stack:
        if time.monotonic() > deadline:
            return ("unknown", f"walk over {budget_s:.0f}s budget")
        d = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                try:
                    m = e.stat(follow_symlinks=False).st_mtime
                except OSError:
                    continue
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

def assess_path(raw: str, ctx: dict, holders: dict | None) -> dict:
    p = Path(os.path.realpath(raw))
    rec = {"kind": "path", "target": raw, "real": str(p), "refusals": [],
           "notes": []}
    if not p.exists():
        rec["verdict"] = "ABSENT"
        return rec
    ref = rec["refusals"]
    # FRESH
    fr = newest_fresh(p, ctx["min_age_s"], ctx["budget_s"])
    if fr[0] == "fresh":
        ref.append(f"FRESH: {fr[1]} modified {fr[2] / 3600:.1f}h ago "
                   f"(< {ctx['min_age_s'] / 3600:.0f}h)")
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
            rc, dirty, _ = _git(str(p), "status", "--porcelain", "--untracked-files=no")
            if rc == 0 and dirty.strip():
                ref.append("DIRTY: tracked modifications in the worktree")
    # LEASE
    nums = name_numbers(p.name, branch)
    for repo, f, n, sess, exp in ctx["leases"]:
        if n in nums:
            ref.append(f"LEASE: {repo}/{f} live claim {sess} expires {exp}")
    rec["verdict"] = "REFUSED" if ref else "CLEAR"
    return rec


def assess_branch(repo: str, branch: str, remote: bool, ctx: dict) -> dict:
    rec = {"kind": "branch", "target": f"{repo}:{branch}", "remote": remote,
           "refusals": [], "notes": []}
    ref = rec["refusals"]
    if branch in PROTECTED_BRANCHES or branch in INFRA_BRANCHES:
        ref.append(f"PROTECTED: {branch} is an integration/infrastructure branch")
    integ = ctx["integration"]
    if _git(repo, "fetch", "-q", "origin", timeout=300)[0] != 0:
        ref.append("UNKNOWN(git): fetch origin failed - a stale ref lies")
    sha_ref = f"refs/remotes/origin/{branch}" if remote else f"refs/heads/{branch}"
    rc, sha, _ = _git(repo, "rev-parse", "-q", "--verify", sha_ref)
    if rc != 0:
        rec["verdict"] = "ABSENT"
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
    if rc == 0 and f"branch refs/heads/{branch}\n" in wl + "\n":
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
    if rec["remote"]:
        rc, _, err = _git(repo, "push", "origin", "--delete", branch, timeout=300)
        return "push --delete ok" if rc == 0 else f"push --delete FAILED: {err.strip()[:160]}"
    # An unmerged tip cleared via the bundle override needs -D; plain -d
    # would refuse the very tip the record just carried.
    flag = "-D" if rec.get("bundle_clear") else "-d"
    rc, _, err = _git(repo, "branch", flag, branch)
    ok = f"branch {flag} ok" + (" (bundle-carried tip)" if rec.get("bundle_clear") else "")
    return ok if rc == 0 else f"branch {flag} FAILED: {err.strip()[:160]}"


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
    acting = args.verb == "delete" or (args.verb == "branch" and args.delete)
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
        for k, v in (("user.email", "t@t"), ("user.name", "t")):
            sh("git", "-C", str(clone), "config", k, v)
        sh("git", "-C", str(clone), "checkout", "-q", "-b", "develop")
        (clone / "a").write_text("a\n", encoding="utf-8")
        sh("git", "-C", str(clone), "add", "a")
        sh("git", "-C", str(clone), "commit", "-q", "-m", "a")
        sh("git", "-C", str(clone), "push", "-q", "origin", "develop")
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
        for root in (merged, unmerged, leased, old, live):
            for dp, dns, fns in os.walk(root):
                for n in fns + dns:
                    os.utime(os.path.join(dp, n), (past, past), follow_symlinks=False)
                os.utime(dp, (past, past))
        proc = subprocess.Popen(["sleep", "60"], cwd=str(live))
        try:
            ns = argparse.Namespace(verb="assess", paths=[str(x) for x in (
                merged, unmerged, leased, fresh, old, live)], min_age_h=24.0,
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
    bp = sub.add_parser("branch")
    bp.add_argument("--repo", action="append", required=True)
    bp.add_argument("--branch", action="append", required=True)
    bp.add_argument("--remote", action="store_true", help="the origin branch, not the local one")
    bp.add_argument("--delete", action="store_true")
    bp.add_argument("--bundle", help="verified bundle carrying an unmerged tip")
    bp.add_argument("--integration", default="develop")
    sub.add_parser("self-test")
    args = ap.parse_args()
    if args.verb == "self-test":
        return self_test()
    if args.min_age_h < DEFAULT_MIN_AGE_H:
        print("sweep_guard: --min-age-h below the 24h floor is refused", file=sys.stderr)
        return 2
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
