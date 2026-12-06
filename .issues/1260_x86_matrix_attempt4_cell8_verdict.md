# 1000 — the x86 matrix attempt-4 cell-8 verdict: t698 band pin re-pinned (1 bit), drafter_lora convergence REAL-RED (training diverges)

**Status:** OPEN — filed 2026-12-06 (zed-0c18ae80@amo) from the attempt-4 adjudication (this lane's 3×-alone re-run cell, job `01a249f8-c6cd-7450-b827-6c9b6f1bdf8b`, exit 0 = the runs completed; the VERDICTS split two ways below).
**Claimed:** zed-d46d9b31@amo, 1796567839, expires 2026-12-08T14:37:19+00:00

## Facts (all measured, 3× each, ALONE on the 4090, develop tip aecbfd086^ = 62f7980de, --release)

**1. `t698_t5_kv_mean_gates` — the BAND pin drifted ONE bit on x86_64; the FIXTURE hash did NOT.**
- Fixture hash: `4d0b592740db9358` ×3 — the existing x86_64 pin HOLDS (no Box-Muller drift this time).
- Band: measured `0x3e5fd980` (2.186031e-1) vs pin `0x3e5fd970` (2.186029e-1) — **one ulp (1 bit)**. Argmax flips 0/12 (the behavior gate PASSES; the lossy-surface contract holds).
- This is the pin's second drift on this arch: the 806 T6/T7 session (2026-09-16) measured `0x3e5f_d970` on the 4090 and dual-pinned aarch64/x86_64. The same commit tree at tip now lands `…980` — the numerics moved BETWEEN toolchains/rustc updates (the pin predates the 1.99.0 rust-toolchain pin era), not between runs.
- Deterministic ×3 (identical band each run) — NOT a flake. In-file instruction followed: "re-pin + record the delta (never re-base silently)".

**2. `test_drafter_lora_training_converges` — REAL RED, deterministic ×3, NOT an x86-only flake.**
- `initial=13.0191 final=348361797444239765553629102080.0000` — the finite-difference SGD DIVERGES on this tree (loss ×10^30 after 15 epochs at lr 0.01).
- Not load: ran ALONE ×3, identical value. Not arch-specific numerics: the divergence magnitude (10^30) is an optimization blow-up, not a 1-ulp libm drift.
- The mechanism is visible in `crates/katgpt-forward/src/drafter_lora.rs::train_drafter_lora`: finite-difference gradients with ε=1e-3 over ~288 params, lr 0.01, 15 epochs, NO gradient clipping. Whatever upstream change shifted the loss surface (the forward stack moved substantially since the test last passed: 869 T5 dllm lane, 917 EB-commit wiring, 973 nucleus accept, kv_capture, plan 627 routed experts…) pushed a surface the fixed-rate FD-SGD cannot descend.
- The test's last touch: `7751f7719` (2026-08-18, fmt-only). The trainer's last touch: `a1b56202b` (2026-09-10, mechanical clippy). Neither is the cause — a DEPENDENCY of the forward stack moved under them.

## Dispositions (recorded, this commit)

- **t698**: x86_64 `PINNED_BAND_BITS` re-pinned `0x3e5fd970` → `0x3e5fd980` with this delta note; `scripts/x86_64_matrix_expected.txt` membership row added with reason. Behavior gate (argmax 0/12) untouched — the contract still passes.
- **drafter_lora**: NOT pinned — a training loop diverging to 3.5e29 is a correctness regression on the default-forward surface, exactly what a membership pin must not paper over (the row "nobody had to justify" rule; a pin here would be the backlog wearing a pin). FILED: the owning lane is katgpt-forward's drafter_lora (T8 goat tests; last real edits September). Fix directions: gradient clipping, lr decay, or ε bump — the trainer's own docstring names the FD loop's fragility. Until fixed, the x86 matrix cell 8 stays red with this file's row as the recorded exception.

## Evidence

- Attempt-4 matrix: 4090 exclusive, job `01a23c09-8b11-7491-90b5-960bc5ab506c`, 7/8 cells green over floors, cell 8 red ×2 confirmed-alone ×3.
- This adjudication: job `01a249f8-c6cd-7450-b827-6c9b6f1bdf8b` (ps1 v2; v1 `a6d88f78` died on the runner's cmd.exe argv shape — the /e/ MSYS path lesson, recorded for the fleet: the 4090 runner executes argv under cmd.exe; stage a .ps1).
- Box state (attempt-4 log): avail 19.9→20.2 GiB, commit 22.4/113.3 GiB — endpoints quiet; the runs here were ALONE ×3 deterministic.
