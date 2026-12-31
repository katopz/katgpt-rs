# Bench 1011 — Issue 1295: what to remove from a KV row before ShardKV quantizes it

**Status:** DONE 2026-12-31. Removing the per-channel mean wins at equal bits. The larger find is a defect: ShardKV and SpectralQuant (default-on) fitted their key codebooks on isotropic noise, and on real keys they returned more error than the mean would. Both are repaired. `shard_kv` stays opt-in.

**Data:** Qwen2.5-1.5B (head size 128), layers 1, 7, 14, 21, 27, both KV heads: 10 cells. Codecs are fitted on 2,048 tokens of documentation and scored on 1,024 tokens each of other prose, Rust code, and Chinese/Japanese text. One constant row, the same for every token, holds 38% to 99.8% of a key's energy before RoPE and 3% to 46% of a value's.

**Run:**

```bash
W=<dir with the model and the four texts>
uv run --with torch --with transformers --with numpy scripts/kv_capture/qwen_kv_capture.py \
  --model $W --out .raw/shard_gauge/qwen25_1p5b.bin --calib $W/calib.txt \
  --held-out prose=$W/prose.txt code=$W/code.txt cjk=$W/cjk.txt
cargo bench --bench bench_1011_shard_gauge_ladder --features shard_kv,hybrid_oct_pq
cargo test --release -p katgpt-kv --features shard_kv --test shard_gauge   # planted carrier, no download
```

The capture is not committed (80 MB); the bench pins its BLAKE3 and says so when it is missing.

## Row and output error

`row` is squared error over the variance around the mean, so 1.0 is what returning the mean scores. `out` is the relative squared error of the attention output after `W_O`, from the model's own queries. Both are geometric means over the 10 cells; lower is better. Arms in a table spend the same bits per row.

| Keys | 4 bits row | 4 bits out | 3 bits row | 3 bits out | 2 bits row | 2 bits out |
|---|---|---|---|---|---|---|
| ShardKV before the repair | 1.7690 | 0.4906 | 1.9919 | 0.5497 | 2.5939 | 0.6848 |
| ShardKV, codebooks from the spectrum | 0.0278 | 0.0130 | 0.0966 | 0.0483 | 0.2856 | 0.1295 |
| codebooks from real rows | 0.0104 | 0.0073 | 0.0281 | 0.0163 | 0.0874 | 0.0479 |
| **+ mean removed** | **0.0081** | **0.0042** | **0.0235** | **0.0102** | **0.0750** | **0.0339** |
| + mean, variance^-0.25 | 0.0082 | 0.0045 | 0.0240 | 0.0115 | 0.0776 | 0.0368 |
| + mean, full variance norm | 0.0112 | 0.0063 | 0.0352 | 0.0195 | 0.1158 | 0.0671 |

| Values, 2 bits | row | out | | Values, 1 bit | row | out |
|---|---|---|---|---|---|---|
| ShardKV (k-means on noise) | 0.1191 | 0.0366 | | 8-channel k-means on noise | 0.3991 | 0.1757 |
| codebook from real rows | 0.1128 | 0.0343 | | E8 | 0.3767 | 0.1695 |
| + mean | 0.1059 | 0.0328 | | + mean, k-means on noise | 0.3534 | 0.1579 |
| + mean, codebook from real rows | 0.1026 | 0.0316 | | + mean, codebook from real rows | 0.3366 | 0.1487 |
| + mean, variance^-0.25 | 0.1011 | 0.0315 | | + mean, E8 | 0.3324 | 0.1517 |
| + mean, full variance norm | 0.1062 | 0.0322 | | + mean, E8, `W_O` weight | 0.3332 | 0.1483 |
| + mean, `W_O` weight | 0.1061 | 0.0319 | | | | |

| Other codecs at equal bits | keys, 3 bits: row | out | values, 2 bits: row | out |
|---|---|---|---|---|
| ShardKV + mean | 0.0235 | 0.0102 | 0.1059 | 0.0328 |
| TurboQuant | 0.2038 | 0.0467 | 0.1395 | 0.0479 |
| HybridOctPQ (default-on) | 0.6874 | 0.2964 | 0.1604 | 0.0720 |
| SpectralQuant (default-on), before / after the repair | 1.3855 / 0.1212 | 0.5136 / 0.0470 | 0.2042 / 0.2158 | 0.1017 / 0.1163 |

ShardKV + mean has the lowest output error in every cell except one key cell, where TurboQuant wins.

## Inside the model

Every key and value of all 28 layers goes through the real codec before attention reads it (`scripts/kv_capture/deployed_retention.py`; the first 4 positions stay raw). Retention is the share of next tokens the model gets right that it still gets right compressed.

| Key/value bits | Arm | Retention: prose, code, CJK | KL: prose, code, CJK (nats) | Perplexity, CJK (base 19.43) |
|---|---|---|---|---|
| 4 / 2 | spectrum codebooks | 0.926, 0.949, 0.909 | 0.115, 0.108, 0.137 | 21.24 |
| 4 / 2 | real-row codebooks | 0.922, 0.960, 0.933 | 0.091, 0.074, 0.094 | 21.19 |
| 4 / 2 | + mean | 0.950, 0.967, 0.942 | 0.089, 0.063, 0.076 | 20.55 |
| 2 / 2 | spectrum codebooks | 0.802, 0.830, 0.737 | 0.542, 0.537, 0.809 | 41.30 |
| 2 / 2 | real-row codebooks | 0.906, 0.921, 0.889 | 0.179, 0.169, 0.217 | 23.43 |
| 2 / 2 | + mean | 0.914, 0.930, 0.893 | 0.160, 0.148, 0.191 | 22.85 |
| 3 / 1 | real-row codebooks | 0.777, 0.806, 0.686 | 0.669, 0.660, 1.093 | 54.38 |
| 3 / 1 | + mean | 0.746, 0.827, 0.719 | 0.684, 0.596, 1.030 | 49.87 |

## Verdict

- **Mean: keep.** At equal bits it cuts key output error by 29% to 43% and value output error by 8% to 11% against the same codec without it. KL is lower in 8 of 9 model cells; prose at 3/1 bits is the exception. Planted-carrier control: neutral when there is no carrier (key 0.998, value 1.002 over 8 fixtures), so the veto does not fire. Cost: one `f16` mean and one scale per channel per layer.
- **Partial variance norm: no.** It loses to the plain mean on keys at every budget. On values it gains 4%, about what a codebook fitted on real rows gives without it. Full variance norm is worse than doing nothing on keys at 2 and 3 bits.
- **`W_O` weight: not worth its input.** 2% to 3% on output error, and it needs the model's weights at calibration.
- **E8: only without calibration rows.** It beats k-means fitted on noise by 4% at 1 bit and loses to k-means on real rows by 2%. Store and load cost the same, because the search is the same 256-point scan.
- **The source's 2-bit fixed codebook is not a rung.** Its `vq4d_256` is k-means on Gaussian noise, which is what ShardKV already does.
- **Restoring the mean later is not worth building.** Adding it back costs about 13 ns of a 324 ns value load, and that is all a deferred restore could save.
- **No promotion.** The best arm, 4-bit keys with 2-bit values, still loses 3% to 6% of the model's right answers; 1-bit values lose 17% to 28%. `ShardKVCache::from_samples` is the constructor to use when calibration rows exist.

## The repair

`from_calibration` in both codecs drew isotropic rows, rotated them, and fitted codebooks. Every coordinate got the same range, while a real key keeps most of its energy in a few coordinates, and those clipped. Bench 045 could not see it: its rows were isotropic too. `spectral::spectral_unit_rows` now draws from the calibrated spectrum and then normalizes. SpectralQuant layers with no calibration get a random rotation and keep isotropic rows.

What got worse: a calibration that does not describe the data is now punished. `bench_spectralquant` calibrates on structured rows and stores unrelated noise, and its key cosine went from 0.9757 to 0.9491. On rows close to noise the spectrum is mostly sampling error, so Bench 045's key proof slips from 0.9954 to 0.9934 (all its tests still pass). SpectralQuant's 2-bit value output error rose 14%. Cached rows have a real spectrum, so the trade is worth it.

## Latency

Nanoseconds per row, best of 5 round-robin passes, on a shared box (M5 Ultra, load 14 to 20 of 30, two other jobs), so read the pairs and not the absolute numbers.

| | store | load |
|---|---|---|
| keys: ShardKV, + mean | 2268, 2491 | 1070, 1078 |
| values, 4-channel: ShardKV, + mean | 8105, 8062 | 311, 324 |
| values, 8-channel: k-means, + mean and E8 | 5181, 5179 | 294, 307 |

## Limits

One model and one head size. Calibration text is English documentation. Retention is teacher-forced over about 1,000 positions per text, so single points of difference are noise. Nothing here tested exact recall of a needle, which the source reports failing below 2-bit keys.
