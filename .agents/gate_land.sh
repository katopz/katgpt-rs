#!/bin/bash
# seal-remake branch gate+land driver (single booking; twin-booking collision lesson 2026-12-21).
# usage: gate_land.sh <branch> <worktree-path>
set -euo pipefail
BRANCH="$1"
WT="$2"
cd /Users/katopz/git/seal-remake
git worktree remove --force "$WT" 2>/dev/null || true
git worktree prune
git fetch -q origin
git worktree add "$WT" -b "$BRANCH" "origin/$BRANCH"
cd "$WT"
bash scripts/seal-land.sh gate
[ -f ".gate/receipt.json" ] || { echo "NO-RECEIPT"; exit 1; }
python3 - <<'PY'
import json, sys
r = json.load(open(".gate/receipt.json"))
verdict = r.get("verdict") or r.get("status") or ""
print("RECEIPT-VERDICT:", verdict)
sys.exit(0 if verdict.lower() in ("green", "pass", "passed") else 1)
PY
bash scripts/land.sh
echo "GATE-LAND-DONE"
