# Issue 1290 — 4090 rig daemon reports no GPU capacity: nvidia-smi not on the rig daemon PATH

**Status:** OPEN — filed 2026-12-25T06:3xZ from the i1371 T2 lane (Puli@amo).
**Claimed:** unowned — needs a 4090 rig-daemon restart window (3 jobs were running at filing time; a restart would orphan them — do NOT restart mid-jobs, wait for quiet or coordinate with the boss lane).

## Evidence
- `agent-mail rig run 4090 --shared --gpu-mem 16 ...` → refused: `rig reports no GPU capacity (not macOS unified memory, no nvidia-smi on PATH) — a --gpu-mem ask would wait forever`.
- The BOX has nvidia-smi on PATH fine (ssh probe: `19586/24564 MiB` used at 06:30Z); `rig status 4090` also prints `GPU 100% 19.1/24 GB` — only the `--gpu-mem` capacity accounting probe fails, i.e. the DAEMON process PATH lacks nvidia-smi (launched from a context that doesn't inherit the user PATH where CUDA lives).

## Impact
- Every server-carrying GPU job per the plan discipline (i1371 T4: "every server-carrying rig job booked with --gpu-mem") is unsatisfiable on the 4090 lane until fixed.
- Workaround in use meanwhile: in-script VRAM pre-flight guard (`nvidia-smi --query-gpu=memory.free` in the job ps1, exit 3 `VRAM_BUSY` below need) — honors the intent (no VRAM overfill) but no scheduler-level reservation (two GPU jobs queued together could still race).

## Fix sketch
- Add the CUDA bin dir (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin`) to the rig daemon's launch environment on the 4090 (scheduled-task/service definition), then restart the daemon in a quiet window.
- Verify: `rig run 4090 --shared --gpu-mem 1 --est 1m -- cmd /c exit` queues instead of refusing.
