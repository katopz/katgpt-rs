# Issue 1298 — Reduce small belief cache key overhead
**Status:** IN PROGRESS. Parity passed. Full-drain bmo job 65bc5e74 queued with --exclusive --isolated after the lending lane allowed concurrent inference.

**Claimed:** codex-84382924d5c3@amo, 1798816414, expires 2027-01-03T15:13:34Z

- [x] Compare bounded stack concatenation plus one-shot BLAKE3 against the existing two-update digest. Keep larger inputs streaming.
- [x] Verify exact key parity, cache tests and Clippy before timing.
- [ ] Repeat Bench 1012 on the opt-in release binary. Require both G8 panel medians and every leave-one-out median below 0.75, G2 green. Keep defaults unchanged on a miss.

Job `8e049c04` passed 10 release cache tests in each configuration and
release Clippy. The parity test covers every split of 0 through 65 floats
including signed zero and NaN payloads. Build with
`--features katgpt-speculative/belief_cache_oneshot`. The benchmark binary
SHA-256 is `eb04aba493d599d3083032aa15b9df3d2f5fb3ed98bdcdb8a8ae6130061d7587`.
Use the same signing identifiers, shuffle seeds and controls as Bench 1012.

Job `60a76765` failed opening preflight at load 22.89. Job `2c075d1a` failed closing preflight at 6.61 against the same 6.0 ceiling. Exclude both runs. The retry preserves the binary, fixed panels, controls and both checks.

Job `6d87f6b7` failed opening preflight at load 10.24 after 120 s settling. Keep the same protocol and require full isolation.
