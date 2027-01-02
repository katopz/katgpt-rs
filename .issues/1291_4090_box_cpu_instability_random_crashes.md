# Issue 1291 — the 4090 box crashes at random: 13th-gen Intel CPU on pre-fix microcode
**Status:** OPEN — filed 2026-12-26 (katgpt-rs-d7@amo). T1 needs a person at the box (BIOS flash); nothing here can be fixed over ssh.
**Lease closed:** codex-maint-m3, 1798268363, was expires 2026-12-28T06:59:23Z — guidance review only (0a857107e). T1–T4 remain open.

## What was measured (2026-12-26, Windows event logs, last 60 days)

| evidence | reading |
|---|---|
| CPU / microcode / BIOS | i7-13700K, microcode `0x113`, Gigabyte Z790 GAMING X BIOS F5a (2023-03-31) |
| RAM | 2 x 16 GB at 6000 MT/s, its rated XMP speed |
| `rustc` access violations | 30 crashes on 16 days, 26 different fault addresses |
| `rustc` illegal instruction (`c000001d`) | 2 |
| other programs, `c0000005` | `git` 5, `zed` 8, Defender `MsMpEng` 4, `CL.exe` 4 (4 addresses, 4 modules) |
| kernel bugchecks | 11-29 `0x7E` with `c000001d`; 12-18 `0x1E` with `c0000005` |
| unclean reboots | 9 listed since 11-29, six of them 12-15 to 12-18; latest 12-25 23:10 |

Failures across unrelated programs and the kernel warrant hardware diagnostics. The addresses alone cannot distinguish hardware faults from intermittent software faults.

## Diagnosis and its confidence

- **Likely:** Intel's 13th/14th-gen "Vmin Shift" instability. Intel's mitigations are microcode 0x125, 0x129 and 0x12B, with 0x12F as a supplement, and 0x12B must be loaded by a BIOS update. `0x113` predates all of them.
- **Not excluded:** memory instability at the 6000 MT/s XMP setting; power supply or cabling for the unclean reboots (some may also be deliberate power cycles). T2 separates these.
- Treat the firmware update as mitigation. Persistent failures warrant further diagnosis before replacing hardware.

## What this puts in doubt

- "Transient rustc `0xc0000005`, retry" (riir-train 673, 678) and Bench 806's `-j 6` cap and `C1001` rows are plausibly this.
- zed `.docs/039` Quirk 5 (thin-LTO link crash, called deterministic) and sprint!609 (called a blake3 build-script crash) are plausibly this.
- A CPU that faults can also compute a wrong value without crashing. No wrong result has been observed; treat a surprising single-run CPU-side result from this box as needing a second run or a second box.

## Tasks

- [ ] T1 — At the box, confirm the exact motherboard model and PCB revision. Wait for a window with no running jobs. Follow [Intel’s guidance](https://www.intel.com/content/www/us/en/support/articles/000102331/processors.html) to install the latest matching BIOS with microcode **0x12F or later** and select Intel Default Settings. The [Gigabyte Z790 GAMING X rev. 1.0 page](https://www.gigabyte.com/Motherboard/Z790-GAMING-X-rev-10/support) applies only if that revision matches. Record the installed BIOS, microcode and date before T2.
- [ ] T2 — run a memory test at XMP; if it fails, retest at the JEDEC default speed.
- [ ] T3 — re-read the same event-log counts 14 days after T1. Pass = zero `rustc`/`git`/`CL.exe` access violations at comparable build load (baseline: 30 `rustc` crashes in 60 days, about 7 per 14 days).
- [ ] T4 — if T3 fails, request a replacement CPU from Intel, then retire the workarounds listed above.

Optional until T1: `powercfg` maximum processor state 99 % disables turbo and lowers peak voltage. Not applied: it slows every CPU timing on the box and would silently shift running lanes' numbers.

## T1 pre-staged box identity (2026-12-27T16:27Z, zed-e7e637d5@4090 — software-readable only, gathered live at the box; the flash itself still needs the person, nothing taken here)

- Baseboard: Gigabyte Technology Co., Ltd. `Z790 GAMING X`; SMBIOS `Version` reads `x.x` — Gigabyte does not program the PCB revision into SMBIOS, so the exact revision must be read off the board silkscreen during T1 (it decides whether the rev-1.0 support page applies).
- BIOS: American Megatrends International, LLC. `F5a`, release 2023-03-31 — re-confirmed live, identical to the measured row above; microcode stays `0x113` until the flash.
- Window check at gather time: 2 managed jobs running + 2 queued (one exclusive est ~11 h 40 m) — the no-running-jobs window T1 requires had not opened; realistic drain lands ~2026-12-28T04:00Z class.
- 2027-01-01T22:1xZ re-probe (zed-e64126d0@amo, over ssh, read-only): BIOS **still `F5a`** (SMBIOSBIOSVersion) — the flash has not happened; T1 remains person-at-box work and NOTHING here is lane-actionable over ssh (T2/T3/T4 all gate on T1). No jobs were taken; the next sweep can skip this file until the BIOS row moves.
