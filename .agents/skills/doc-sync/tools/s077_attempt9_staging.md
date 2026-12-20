# sprint!077 attempt-9 recipe (amo-side staging note, 2026-12-03T08:2xZ)

Written by zed-c8ed5488@amo per the m3 holder's recorded recipe (plan 077,
adjudication `41a5fcd`/`ac2924e`). amo was staging-complete per the m3 note's
expectation but the staging was NOT present on this box — this note is the
recovery recipe so the next amo idle lane (or the holder's self-wake firing
on amo) can stage + fire in one pass. Holder: zed-45932971@m3, lease exp
2026-12-05T12:00Z. DO NOT fire while the m3 holder's own wake owns the
attempt — this is the fallback when amo is the returning rig.

## What exists on bmo (verified live 08:1xZ)

- `~/.cache/s077-t7/` : `run-80-t7.vessel`, `t7.env` (vessel path + pin
  `c2710bc81b42c570748bf036a041ef6fe0ec920c4ac703eeab9e87db5fb15f89` +
  SHOP_CHARACTER_KEYS), `attempt8.sh` (the superseded cherry-pick recipe —
  its fetch/worktree/preflight/bench skeleton is reusable).
- `attempt9.sh` : **MISSING on both minis** (the m3 note says "recipe staged
  on bmo" — it is not; it exists only on m3, which I cannot read).

## The attempt-9 delta vs attempt-8 (per the adjudication)

1. NO cherry-pick, NO branch push — bench PLAIN `origin/develop` (the feat
   `0ebbe73a9` is an ancestor; develop's copy is newer).
2. Keep: full fetches, detached worktree, guarded sibling ff-sync, bounded
   preflight-wait (30 min, exit 3 on timeout), `bash scripts/tcp_bench_t7.sh`.
3. Evidence law: only `tcp[- ]relay` log lines count (the develop demote
   check requires vessel + pin — both staged).
4. Cleanup rows when rigs returned (the holder listed): delete the superseded
   origin branch ref `feature/s077-t7-bench-cell` (merged) + clean bmo's
   local stale branch.

## Recipe body (bash, for the firing lane)

```bash
#!/bin/bash
# attempt9.sh — sprint#077 T7 bench cell, attempt 9: bench PLAIN origin/develop.
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
[ -f "$HOME/.cache/s077-t7/t7.env" ] && { set -a; . "$HOME/.cache/s077-t7/t7.env"; set +a; }
checkout_name() {
  PYTHONPATH="$HOME/git/katgpt-rs/scripts" python3 -c 'import repo_alias,sys; print(repo_alias.disk(sys.argv[1]))' "$1"
}
SLRM="$HOME/git/$(checkout_name mmorpg-remake)"; WT="$HOME/git/s077-t7-cell"
echo "== attempt9 start $(date -u +%FT%TZ)"
cd "$SLRM"
(git worktree remove --force "$WT" 2>/dev/null || true); rm -rf "$WT"; git worktree prune
git fetch origin 2>&1 | tail -1
git --no-pager log --oneline -1 origin/develop
git worktree add --detach "$WT" origin/develop
for r in mmorpg-std mmorpg-render mmorpg-editor riir-ai riir-game-sdk katgpt-rs riir-viewbridge; do
  r=$(checkout_name "$r")
  git -C "$HOME/git/$r" fetch origin >/dev/null 2>&1 || true
  git -C "$HOME/git/$r" merge --ff-only "origin/$(git -C "$HOME/git/$r" rev-parse --abbrev-ref HEAD)" 2>&1 | tail -1 \
    || echo "WARN: $r not ff — left at its current tip"
done
echo "== preflight wait (bounded 30 min)"
DEADLINE=$((SECONDS + 1800))
until bash "$HOME/git/riir-reflex/scripts/bench_preflight.sh" > /tmp/t7pf.log 2>&1; do
  [ "$SECONDS" -ge "$DEADLINE" ] && { echo PREFLIGHT-TIMEOUT; tail -6 /tmp/t7pf.log; exit 3; }
  sleep 120
done
cat /tmp/t7pf.log
cd "$WT"
bash scripts/tcp_bench_t7.sh
```

## Fire line (from the holder's plan, amo form)

`agent-mail rig run amo --exclusive --est 4h --timeout 6h --notify
zed-45932971@m3 -- bash <staged>/attempt9.sh`

(The bmo form is identical with `bmo`; there the staging already feeds the
vessel + pin.)

⚠ EXCLUSIVE law: never fire while another exclusive holds the rig (amo's
`5c84cc04` i1240 cell was running at write time). The holder's +2h self-wake
owns the first firing; this recipe is the re-arm when that wake dies.
