//! Pre-quantization gauges for [`ShardKVCache`] (Issue 1295, Bench 1011).
//!
//! A gauge is a fixed, invertible, per-channel map applied to a row before the
//! codec normalizes it, and undone after decoding: `y = (x − μ) · s`. It costs
//! one `f16` mean and one `f32` scale per channel per layer, never per token.
//!
//! - `μ` is the carrier: the part of a pre-RoPE key (or of a value) that every
//!   token shares. It must go BEFORE the per-token norm, otherwise the norm
//!   stores the carrier's size and the codes spend their range on it.
//! - `s = σ^-p · w`: `p` flattens the channel variances (0 = off, 0.25 =
//!   partial, 1 = full), `w` weighs a value channel by how loud it is
//!   downstream (`‖W_O[:, c]‖₂`).
//!
//! Everything fitted here is fitted on the RESIDUAL: eigenbasis, bit
//! allocation and codebooks. Reusing a basis calibrated with the carrier in it
//! would spend the top eigenvector on a constant.

use super::kv_cache::{ShardKVCache, kmeans_fit};
use super::rope::RopeFreqs;
use super::types::{ShardCalibration, ShardConfig, VqCodebook};
use katgpt_core::simd::{simd_scale_inplace, simd_sum_sq};
use katgpt_spectral::spectral::{LloydMaxQuantizer, calibrate_eigenbasis, waterfill_bits};
use katgpt_spectral::spectral_rotation::SpectralRotation;
use katgpt_spectral::types::LloydMaxCodebook;

/// What one lane's gauge removes.
#[derive(Debug, Clone, Copy, Default)]
pub struct LaneConfig {
    /// Subtract the per-channel mean.
    pub center: bool,
    /// `p` in `σ^-p` (0 disables it).
    pub var_power: f32,
}

/// Where the value codebook comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueCodebook {
    /// K-means on synthetic isotropic data: what `from_calibration` fits.
    Isotropic,
    /// K-means on the calibration rows after gauge, norm and Hadamard.
    Calibrated,
    /// The fixed 256-point E8 codebook ([`e8_256`]); needs groups of 8.
    E8,
}

/// Gauge and codebook choices for [`ShardKVCache::from_samples`].
#[derive(Debug, Clone, Copy)]
pub struct GaugeConfig {
    /// Key lane.
    pub key: LaneConfig,
    /// Value lane.
    pub value: LaneConfig,
    /// Exact bits per key row, water-filled over every dimension.
    pub key_bits: usize,
    /// Value codebook source.
    pub value_codebook: ValueCodebook,
}

/// One layer's calibration rows, flat `[n × kv_dim]`.
#[derive(Debug, Clone, Copy)]
pub struct LayerSamples<'a> {
    /// Keys BEFORE RoPE, in the adjacent-pair layout [`RopeFreqs`] uses.
    pub keys: &'a [f32],
    /// Values.
    pub values: &'a [f32],
    /// Optional per-channel value weight, `‖W_O[:, c]‖₂`.
    pub value_weight: Option<&'a [f32]>,
}

/// A fitted per-channel map `y = (x − mean) · scale`.
#[derive(Debug, Clone)]
pub struct LaneGauge {
    mean: Vec<f32>,
    scale: Vec<f32>,
    inv_scale: Vec<f32>,
}

impl LaneGauge {
    /// Fit on flat rows. Channel statistics are sequential `f64` folds.
    fn fit(rows: &[f32], dim: usize, cfg: LaneConfig, weight: Option<&[f32]>) -> Self {
        let n = (rows.len() / dim) as f64;
        let mut mean = vec![0.0f64; dim];
        let mut sq = vec![0.0f64; dim];
        for row in rows.chunks_exact(dim) {
            for (c, &x) in row.iter().enumerate() {
                mean[c] += x as f64;
                sq[c] += (x as f64) * (x as f64);
            }
        }
        for (m, s) in mean.iter_mut().zip(sq.iter_mut()) {
            *m /= n;
            *s = (*s / n - *m * *m).max(0.0).sqrt();
        }
        // A channel that never varies must not get an unbounded gain.
        let floor = (sq.iter().sum::<f64>() / dim as f64 * 1e-3).max(1e-12);
        let scale: Vec<f32> = (0..dim)
            .map(|c| {
                let gain = sq[c].max(floor).powf(-(cfg.var_power as f64));
                (gain * weight.map_or(1.0, |w| w[c] as f64).max(1e-6)) as f32
            })
            .collect();
        let mean = mean
            .iter()
            .map(|&m| match cfg.center {
                true => half::f16::from_f64(m).to_f32(),
                false => 0.0,
            })
            .collect();
        let inv_scale = scale.iter().map(|s| 1.0 / s).collect();
        Self {
            mean,
            scale,
            inv_scale,
        }
    }

    #[inline]
    pub(super) fn remove(&self, x: &mut [f32]) {
        for ((x, &m), &s) in x.iter_mut().zip(&self.mean).zip(&self.scale) {
            *x = (*x - m) * s;
        }
    }

    #[inline]
    pub(super) fn restore(&self, x: &mut [f32]) {
        for ((x, &m), &s) in x.iter_mut().zip(&self.mean).zip(&self.inv_scale) {
            *x = *x * s + m;
        }
    }

    /// The gauged rows, each scaled to unit norm: what the codec's basis and
    /// codebooks see.
    fn residual_directions(&self, rows: &[f32], dim: usize) -> Vec<Vec<f32>> {
        rows.chunks_exact(dim)
            .map(|row| {
                let mut x = row.to_vec();
                self.remove(&mut x);
                let norm = simd_sum_sq(&x, dim).sqrt().max(1e-8);
                simd_scale_inplace(&mut x, 1.0 / norm);
                x
            })
            .collect()
    }
}

/// Both lanes of one layer.
#[derive(Debug, Clone)]
pub struct ShardGauge {
    /// Key lane, applied after undoing RoPE.
    pub key: LaneGauge,
    /// Value lane.
    pub value: LaneGauge,
}

/// Radii of [`e8_256`]'s two shells for unit-variance Gaussian blocks.
const E8_INNER_RADIUS: f32 = 1.1418;
const E8_OUTER_RADIUS: f32 = 2.4154;

/// 256 points for 8-channel blocks: the 240 shortest E8 vectors on one radius
/// and the 16 signed axes on a smaller one. Data-free, flat `[256 × 8]`,
/// scaled for coordinates of standard deviation `sigma`.
pub fn e8_256(sigma: f32) -> Vec<f32> {
    let mut points = Vec::with_capacity(256 * 8);
    let (inner, outer) = (E8_INNER_RADIUS * sigma, E8_OUTER_RADIUS * sigma);
    for axis in 0..8 {
        for sign in [-inner, inner] {
            let mut p = [0.0f32; 8];
            p[axis] = sign;
            points.extend_from_slice(&p);
        }
    }
    let pair = outer * std::f32::consts::FRAC_1_SQRT_2;
    for i in 0..8 {
        for j in i + 1..8 {
            for signs in 0..4u32 {
                let mut p = [0.0f32; 8];
                p[i] = if signs & 1 == 0 { pair } else { -pair };
                p[j] = if signs & 2 == 0 { pair } else { -pair };
                points.extend_from_slice(&p);
            }
        }
    }
    let half = outer / 8f32.sqrt();
    for signs in (0..256u32).filter(|s| s.count_ones() % 2 == 0) {
        for bit in 0..8 {
            points.push(if signs >> bit & 1 == 0 { half } else { -half });
        }
    }
    points
}

impl ShardKVCache {
    /// Build a cache whose basis, bit widths and codebooks are fitted on real
    /// calibration rows, behind the gauges `gauge` asks for.
    ///
    /// Two things differ from [`ShardKVCache::from_calibration`] even with both
    /// gauges off: key codebooks are fitted on projected calibration rows
    /// instead of isotropic noise, and the water-fill covers every dimension,
    /// so a key row costs exactly `gauge.key_bits`.
    ///
    /// # Panics
    ///
    /// Panics if a sample set is empty or not a multiple of `kv_dim`, or if
    /// [`ValueCodebook::E8`] is asked for with groups other than 256 × 8.
    pub fn from_samples(
        config: &ShardConfig,
        gauge: &GaugeConfig,
        rope_theta: f32,
        samples: &[LayerSamples<'_>],
    ) -> Self {
        let dim = config.kv_dim;
        let (gs, cs) = (config.v_vq_group_size, config.v_vq_codebook_size);
        assert!(
            gauge.value_codebook != ValueCodebook::E8 || (gs, cs) == (8, 256),
            "the E8 codebook is 256 points of 8 channels"
        );
        let mut gauges = Vec::with_capacity(samples.len());
        let mut key_dirs = Vec::with_capacity(samples.len());
        let mut calibrations = Vec::with_capacity(samples.len());
        for s in samples {
            for rows in [s.keys, s.values] {
                assert!(
                    !rows.is_empty() && rows.len().is_multiple_of(dim),
                    "bad sample shape"
                );
            }
            let key = LaneGauge::fit(s.keys, dim, gauge.key, None);
            let value = LaneGauge::fit(s.values, dim, gauge.value, s.value_weight);
            let dirs = key.residual_directions(s.keys, dim);
            let c = calibrate_eigenbasis(&dirs, dim);
            calibrations.push(ShardCalibration {
                k_eigenvectors: c.eigenvectors,
                k_eigenvalues: c.eigenvalues,
                head_dim: dim,
                k_d_eff: c.d_eff,
            });
            key_dirs.push(dirs);
            gauges.push(ShardGauge { key, value });
        }

        let mut cache = Self::from_calibration(config, &calibrations).with_rope_theta(rope_theta);
        for (li, layer) in cache.layers.iter_mut().enumerate() {
            let seed = config.seed.wrapping_add(li as u64 * 51);
            let spectrum: Vec<f64> = layer
                .calibration
                .k_eigenvalues
                .iter()
                .map(|&x| x.max(0.0) as f64)
                .collect();
            let bits = waterfill_bits(
                &spectrum,
                gauge.key_bits,
                config.min_tail_bits,
                Some(config.max_bits),
            );
            let rotation = SpectralRotation::new(layer.calibration.k_eigenvectors.clone(), dim);
            let projected: Vec<Vec<f32>> = key_dirs[li]
                .iter()
                .map(|x| {
                    let mut out = vec![0.0f32; dim];
                    rotation.rotate(x, &mut out);
                    out
                })
                .collect();
            layer.k_per_dim_codebooks = Some(
                bits.iter()
                    .enumerate()
                    .map(|(c, &b)| {
                        let column: Vec<f32> = projected.iter().map(|p| p[c]).collect();
                        let mut q = LloydMaxQuantizer::new(b, 60, seed.wrapping_add(c as u64));
                        q.fit(&column);
                        // An emptied bin is re-seeded from the data, out of order;
                        // the store path binary-searches, so sort.
                        let mut centroids = q.centroids().to_vec();
                        centroids.sort_by(f32::total_cmp);
                        LloydMaxCodebook {
                            centroids,
                            n_bits: b,
                        }
                    })
                    .collect(),
            );
            layer.k_semantic_codebook = None;
            layer.k_bits_per_dim = Some(bits);
            layer.d_eff = dim;

            match gauge.value_codebook {
                ValueCodebook::Isotropic => {}
                ValueCodebook::E8 => {
                    layer.v_vq_codebook = VqCodebook {
                        centroids: e8_256(1.0 / (dim as f32).sqrt()),
                        codebook_size: cs,
                        group_size: gs,
                    };
                }
                ValueCodebook::Calibrated => {
                    let mut data = Vec::with_capacity(samples[li].values.len());
                    for mut x in gauges[li]
                        .value
                        .residual_directions(samples[li].values, dim)
                    {
                        super::kv_cache::hadamard_transform_inplace(&mut x);
                        data.extend_from_slice(&x);
                    }
                    layer.v_vq_codebook.centroids =
                        kmeans_fit(&data, data.len() / gs, gs, cs, 30, seed.wrapping_add(3));
                }
            }
        }
        cache.gauges = gauges;
        cache
    }

    /// Set the RoPE base the key path unwinds with (default 10 000). A cache
    /// built for the wrong base mixes positions instead of removing them.
    pub fn with_rope_theta(mut self, rope_theta: f32) -> Self {
        self.rope_freqs = RopeFreqs::new_with_theta(self.head_dim, rope_theta);
        self
    }

    /// Bits one prefill key row and one prefill value row occupy, norms
    /// included.
    pub fn row_bits(&self, layer: usize) -> (usize, usize) {
        let l = &self.layers[layer];
        let semantic: usize = match &l.k_bits_per_dim {
            Some(bits) => bits.iter().take(l.d_eff).map(|&b| b as usize).sum(),
            None => l.d_eff * l.k_b_high as usize,
        };
        let tail = (self.kv_dim - l.d_eff) * l.k_b_low.max(1) as usize;
        // One index byte per group, as stored.
        let value = self.kv_dim / l.v_vq_codebook.group_size * 8;
        (semantic + tail + 32, value + 32)
    }
}
