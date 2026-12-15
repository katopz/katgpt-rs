//! Research 712. Report-only excitation, with the centered control from the
//! same covariance spectrum. No threshold or consumer decision lives here.

use crate::linalg::symmetric_eig::{SymmetricEigScratch, symmetric_eig};

/// Dimensionless measurements in [0, 1].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Excitation {
    /// Spread relative to the energy of the original rows.
    pub raw: f64,
    /// Spread relative to the energy after removing the feature means.
    pub centered: f64,
}

/// Reusable storage for any number of samples with at most `d` features.
pub struct ExcitationScratch {
    means: Vec<f64>,
    cov: Vec<f64>,
    values: Vec<f64>,
    vectors: Vec<f64>,
    eig: SymmetricEigScratch,
}

impl ExcitationScratch {
    /// Reserve all O(d²) buffers before measuring.
    pub fn with_capacity(d: usize) -> Self {
        let mut eig = SymmetricEigScratch::new();
        eig.ensure_capacity(d);
        Self {
            means: vec![0.; d],
            cov: vec![0.; d * d],
            values: vec![0.; d],
            vectors: vec![0.; d * d],
            eig,
        }
    }
}

/// Measure row-major samples with feature count `d`. For m=min(d,N−1), return
/// logdet(I + γΣ/e) / (m log(1 + γd/m)), using population covariance (1/N)
/// and mean squared entry energy e floored at ε. A singleton has no modes.
/// All folds are ascending, sequential f64. Cost O(Nd² + d³).
///
/// # Panics
/// Requires complete, finite, nonempty rows fitting the scratch, and positive
/// finite γ and ε.
pub fn excitation_census(
    rows: &[f32],
    d: usize,
    gamma: f64,
    epsilon: f64,
    scratch: &mut ExcitationScratch,
) -> Excitation {
    assert!(d > 0 && d <= scratch.means.len());
    assert!(!rows.is_empty() && rows.len().is_multiple_of(d));
    assert!(gamma.is_finite() && gamma > 0.0);
    assert!(epsilon.is_finite() && epsilon > 0.0);
    let n = rows.len() / d;
    let m = d.min(n - 1);
    let means = &mut scratch.means[..d];
    means.fill(0.);
    let mut total = 0.;
    for row in rows.chunks_exact(d) {
        for (mean, &x) in means.iter_mut().zip(row) {
            assert!(x.is_finite());
            let x = f64::from(x);
            *mean += x;
            total += x * x;
        }
    }
    for mean in means.iter_mut() {
        *mean /= n as f64;
    }

    // Form the centered product directly. Subtracting two raw moments
    // would lose precisely the tiny spread this readout measures.
    let cov = &mut scratch.cov[..d * d];
    cov.fill(0.);
    for row in rows.chunks_exact(d) {
        for (i, line) in cov.chunks_exact_mut(d).enumerate() {
            let a = f64::from(row[i]) - means[i];
            for j in i..d {
                line[j] += a * (f64::from(row[j]) - means[j]);
            }
        }
    }
    let mut spread = 0.;
    for i in 0..d {
        for j in i..d {
            let v = cov[i * d + j] / n as f64;
            cov[i * d + j] = v;
            cov[j * d + i] = v;
        }
        spread += cov[i * d + i];
    }
    if spread == 0. {
        return Excitation {
            raw: 0.,
            centered: 0.,
        };
    }

    let values = &mut scratch.values[..d];
    symmetric_eig(
        values,
        &mut scratch.vectors[..d * d],
        cov,
        &mut scratch.eig,
        d,
        30,
    );
    let log_gain = |x: f64| {
        if x > 1. && gamma > f64::MAX / x {
            gamma.ln() + x.ln()
        } else {
            (gamma * x).ln_1p()
        }
    };
    let normalizer = m as f64 * log_gain(d as f64 / m as f64);
    let score = |energy: f64| {
        let mut sum = 0.;
        for &lambda in values.iter() {
            sum += log_gain(lambda.max(0.) / energy.max(epsilon));
        }
        (sum / normalizer).clamp(0., 1.)
    };
    Excitation {
        raw: score(total / rows.len() as f64),
        centered: score(spread / d as f64),
    }
}
