# Bench 1008 — Pixel Omni conditional byte corrections
**Verdict** — No promotion. A static correction lowered teacher-forced loss. The retention selector tied all controls that applied corrections.

2026-12-18, [Research 710](../.research/710_Pixel_RGB_Chained_Head_Fusion.md).
This is a small model test on three-byte UTF-8 patches. The channels
represent successive bytes. It tests neither image reconstruction nor
the single-output 10M generator in riir-ai Issue 1332 T3.

## What changed

Mean negative log likelihood in bits per scored symbol, including EOS.
Each split uses eight groups. Final evaluation covers 64 mixed and 64
single-modality answers. The four single-modality rows partition replay.

| Final evaluation | Symbols | Frozen | With all ten rows |
| --- | ---: | ---: | ---: |
| Mixed | 640 | 0.0089591082 | 0.0071930590 |
| Replay | 224 | 0.0152638098 | 0.0135781125 |
| Text | 32 | 0.0433283814 | 0.0433283814 |
| Image | 64 | 0.0077085838 | 0.0061782392 |
| Audio | 64 | 0.0144052696 | 0.0116460144 |
| Video | 64 | 0.0096452902 | 0.0080349495 |

All ten observed keys had positive acquisition and zero positive replay
harm on selection. With K = 64, full, frequency, random, acquisition and
retention all use those same ten rows. This fails the strict improvement
test. Bare greedy generation already matched 128/128 answers (13-byte
budget). The correct symbol remained the unique maximum on all 864 final
teacher-forced rows in both arms. No edited generation run is claimed.

**Exploratory stress test.** Repeat eight times using just one mixed
condition for fit, selection and evaluation, retaining all single-modality
examples for replay. The retained set still equals acquisition alone in
8/8. The penalty at λ = 1 never rejects an edit even though some replay
symbols lose probability. Mean old positive harm in condition order
(8 through 15, zero based), in bits per replay symbol, was
0.000272704, 0.000225055, 0.000396064, 0.000348416, 0.000655662,
0.000608013, 0.000272704 and 0.000225055. The cases share templates
and vocabulary. Distinct generator seeds do not guarantee distinct
prompts, novel labels or independence.

## Replay protocol

- Frozen pixel-omni-rs `9c5a7865`, local `omni-demo/model.pomni`,
  BLAKE3 `acb37c3fdc957caefaa67ba48aa01a01f3f89d65c5e2cd06243d207e0f50fd6f`.
  Both checkpoint readers accepted it. The reference reported 273,859
  parameters. Training seed and training overlap are unknown. The file
  is outside Git. Verify the digest before comparing numbers.
- Use `train::cases(710000 + g, true)` in original order, once per g
  from 0 through 23. Use groups 0–7 for counts, 8–15 for selection and
  16–23 for test. Indices 8–15 within a group are mixed, 0–7 are replay.
  Batch all 16 together with the reference OmniProcessor and labels.
  Reference and riir-infer-bytepatch `783aee76` forward score tensors
  compared equal on all groups before edits.
- Leave the first channel alone. Key the second by byte zero, the third
  by the ordered pair of preceding bytes within that patch. For mixed fit
  rows count observed next bytes per key. Add f32-rounded
  `0.25 * ln(1 + count)` to each corresponding logit using f32 addition.
  Skip padding, keep EOS in the 257-way denominator and leave its bias
  zero. Compute loss by max-shifted log-sum-exp in f64 divided by ln 2.
  Use Research 710's per-split normalization and positive-harm rule.
- Raw bare score stream BLAKE3
  `7e8a793ed788715147ac576dcbcef904217225c1ad4338e6111095fb9d34392d`.
  For each non-padding symbol in group, example, patch, channel order,
  write five little-endian u32 values (group, example, flattened batch
  patch index, channel, target), then 257 little-endian f32 scores.

## Paired scoring time

[64 raw pairs](1008_pixel_omni_rows.csv), M3 Max, release, THREADS=1,
38/64 GB memory free, no heavy contenders reported by rig status.
macOS commit limit unavailable. The preflight canary was absent.

`PROVENANCE: power=AC Power load=3.39 swap=500.19M canary=skipped powermode=2(high) ane=ok`

After cargo refine fix and strict Clippy, time the runtime forward on
each prepared final batch of 16, eight pairs per group, alternating arm
order. The edited arm includes a post-forward pass using a 65,792-byte
u8 direct index plus ten 257-float rows (10,280 bytes). Both arms exclude
preparation, fitting, loss, output destruction and validation. Black-box
the scores, reject zero duration and compare to untimed outputs after
each call. Median batch times were 1.283209 ms bare and 1.283313 ms
edited. Median paired edited/bare ratio 1.00005, edited slower in 33/64.
No timing win established. This measures warm scoring only.

Independent research review (subagent fallback) agreed with no promotion
after checking the score digest, loss table, stress cases and timing pairs.
