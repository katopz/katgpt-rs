# Issue 1298 — Reduce small belief cache key overhead
**Status:** OPEN. Bench 1012 failed the unchanged M5 G8 bar.
**Claimed:** codex-84382924d5c3@amo, 1798816414, expires 2027-01-03T15:13:34Z

- [ ] Compare bounded stack concatenation plus one-shot BLAKE3 against the existing two-update digest. Keep larger inputs streaming.
- [ ] Verify exact key parity, cache tests and Clippy before timing.
- [ ] Repeat Bench 1012 on the opt-in release binary. Require both G8 panel medians and every leave-one-out median below 0.75, G2 green. Keep defaults unchanged on a miss.
