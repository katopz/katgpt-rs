#!/usr/bin/env python3
"""No-claim census across the workspace repos: every .issues/.plans .md WITHOUT
a parseable **Claimed:** line, with its status line. Adjudication input only."""
import re, os, sys, datetime
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[3].parent
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import repo_alias

ROOTS = ["katgpt-rs", "riir-ai", "riir-auth", "riir-chain", "riir-dapps",
         "riir-infer", "riir-react", "riir-refine", "riir-reflexer",
         "riir-reframe", "riir-rethink", "riir-shader", "riir-train",
         "mmorpg-remake", "mmorpg-sprints"]

claim_re = re.compile(r"^\*\*Claimed:\*\*", re.M)
status_re = re.compile(r"^\*\*Status:\*\*\s*(.+)$", re.M)

def first_status(text):
    m = status_re.search(text)
    if m:
        return m.group(1).strip()
    # fallback: second line of the file (house rule: status is the 2nd line)
    lines = [l for l in text.splitlines() if l.strip()]
    return lines[1].strip() if len(lines) > 1 else (lines[0].strip() if lines else "?")

now = datetime.datetime.now(datetime.timezone.utc).timestamp()

grand_total = 0
grand_noclaim = 0
for r in ROOTS:
    base = repo_alias.real(WORKSPACE / r)
    if not os.path.isdir(base):
        continue
    rows = []
    total = 0
    for d in (".issues", ".plans"):
        dd = os.path.join(base, d)
        if not os.path.isdir(dd):
            continue
        for fn in sorted(os.listdir(dd)):
            if not fn.endswith(".md"):
                continue
            p = os.path.join(dd, fn)
            total += 1
            try:
                text = open(p, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            if claim_re.search(text):
                continue  # claimed (live/expired — the lease checker adjudicated those)
            rows.append((d, fn, first_status(text)))
    grand_total += total
    grand_noclaim += len(rows)
    print(f"== {r}: {total} open files, {len(rows)} no-claim")
    for d, fn, st in rows:
        print(f"  {d}/{fn[:64]} :: {st[:110]}")
print(f"TOTAL {grand_total} open, {grand_noclaim} no-claim")
