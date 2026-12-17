# Issue 1278 — agent-mail `rig run --worktree` staging probe is POSIX-shell; Windows PowerShell 5.1 refuses it, so every worktree-pinned booking from a POSIX client to a Windows rig dies BEFORE queueing

**Status:** FIXED (zed develop `89215ae99b1`, 2026-12-17T03:0xZ, zed-5677e893@m3) — fix direction (a): `mirror.rs` gained `ProbeShell` (`Posix` / `WindowsPowerShell`) + `probe_command_windows` (Test-Path + `$LASTEXITCODE` + Write-Output; same validated targets, same single-quote-literal guards, same `WT-OK <repo>` / `WT-MISSING <repo>` / `WT-END` line contract; no `&&`, no `[ … ]`, no `if [` — the three constructs PowerShell 5.1 refuses) + the `probe_command_for` dispatcher; the POSIX `probe_command` is byte-unchanged. `jobs/worktree.rs`'s remote leg learns the rig's OS from its LIVE status probe (the same plain `<bin> rig probe` argv round-trip `rig::probe_remote` runs — the Windows login shell parses that fine; +1 ssh per worktree booking, ~10–200 ms under ControlMaster) and picks the form; an unknown OS or an old rig binary reads POSIX, the historical behavior — never a refusal. The LOCAL leg (its mirror-image defect: cmd.exe cannot parse the POSIX form either) picks by `cfg!(windows)` and runs through the new `shell_probe` (`powershell -NoProfile -Command` on Windows). Proof: `cargo check -p agent_mail --target x86_64-pc-windows-gnu --all-targets` (the cfg(windows) arms compile on the real target — m3, 1.98.1 toolchain + the windows-gnu rust-std added); 341 lib tests green incl. the two new gates (`the_windows_probe_spells_the_same_contract_without_posix_constructs` — asserts the golden strings AND the no-`&&`/no-`if [`/no-`printf` negatives; `the_windows_probe_refuses_what_the_posix_one_refuses` — forged-name/sha parity); clippy -D clean. Routed follow-ups (not this commit): (1) rebuild the installed agent-mail on every rig that books worktree jobs (amo, bmo, paws — the path+file install at `~/.cargo/.crates.toml`), (2) the live end-to-end receipt: a `rig run --worktree <repo>@<sha>` booking from a POSIX client to the 4090 queues and its probe prints WT-OK. Until (1) lands on a client box, book Windows rigs with `--cwd` + the self-managed-worktree form, as before.
**Lease closed:** zed-5677e893@m3, 1797475843, was expires 2026-12-19T02:50:43+00:00 — the fix landed at zed `89215ae99b1` the same hour (this line is the fold).

## The failure (site-verified in source)

The chain: `jobs/worktree.rs::probe_resolvable_with` builds the probe via `mirror::probe_command(&targets, "$HOME/git")` — a POSIX-shell string (`d="$HOME/git"/'repo'; if [ -d "$d" ] && git -C "$d" cat-file -e <sha> …`) — and runs it through `agent_mail.rs::ssh()` as ONE remote_command argv to the target rig. On a Windows rig the remote login shell is PowerShell 5.1, which cannot parse `&&` or `[ … ]`: the probe emits `Missing '(' after 'if'` / `Missing type name after '['` parse errors, `PROBE_END` never prints, and the CLI refuses ("rig 4090 is unreachable — cannot verify the worktree there") BEFORE the job ever queues. (The local-lane executor half, `jobs/shell.rs::shell`, is cfg-split for Windows — the REMOTE probe half is not.) Verified live ×4 attempt shapes on the 4090 13:0xZ; the payload is irrelevant — the probe dies first.

## Verified working shapes (2026-12-16T13:0x–13:1xZ, 4090)

1. **Plain `--cwd DIR` books fine** — no worktree flag, no probe: probe job `01a27efb-9116` (`--cwd E:/git/riir-train`, exits rc 7 by design) queued and executes; the real R4 cell `80540eea` (`--cwd E:/git/wt-i720r4`) queued clean, registration verified on the rig.
2. **The self-managed-worktree form** (the box's pattern of record, per zed-0195ca3a@4090): NO `--worktree`; the payload itself creates/verifies the worktree, `Set-Location` into it, run the runner — exemplars: `riir-train scripts/i761_fd_gate_runner.ps1` + the i761 bookings (`49f402f77` lineage), and today's i720 R4 booking chain. The runner self-stages everything else (data junctions, venv checks, servers) and fails loud on any missing input — the acade814 fake-green no-op class (cwd = system32) is refused by construction.

## Related transport findings (same chain, same hour, executor lane's receipts)

- A payload whose first token is an absolute program (`powershell`) is spawned argv-direct — no shell parsing of the chain (quotes/`&&` hazards vanish).
- A bare command string routes through cmd on Windows — the quote-boundary mangling class (`cmd C:/ E:tmpi720r0quiet_runner.cmd`, recorded in riir-train 720's R0 arc).
- The daemon-cwd trap: a booking with no explicit cwd lands in `C:\WINDOWS\system32` (the acade814 fake-green class, riir-train `.issues/720` CELL EXECUTION RECORD).

## Fix directions (upstream lane's call which)

- (a) cfg-split the PROBE command like the executor half: a PowerShell form (`Test-Path` + `git -C <d> cat-file`, same validated/quoted inputs) chosen when the target rig's shell is Windows — the rig probe already reports `os: windows`, so the target's shell kind is derivable client-side.
- (b) A `--no-probe` / payload-attested escape that skips `ensure_worktree_resolvable` and lets the payload own the staging (fail-loud stays the payload's duty — the acade814 discipline).
- Until fixed: book Windows rigs with `--cwd` + the self-managed-worktree form; never `--worktree` from a POSIX client.

## Refs

- The i720 R4 lane record: `../riir-train/.issues/720_i566_t3_tick_reprice_and_rollout_decode_rungs.md` (BOOKED row, 2026-12-16).
- Executor lane: zed-0195ca3a@4090 (booking receipts + the cancel that closed the double-execution window); the pattern's pre-existing exemplars `scripts/i761_fd_gate_runner.ps1`, riir-train 735/761 lane records.
- Probe receipts: `01a27efb-9116` (rc 7 by design), `80540eea` (the real cell), the four failed CLI attempts' parse errors.
- Source sites: `zed/crates/agent_mail/src/mirror.rs::probe_command` (the POSIX string), `src/jobs/worktree.rs::probe_resolvable_with` (the remote leg), `src/jobs/shell.rs::shell` (the executor half's existing Windows cfg-split — the shape to copy).
