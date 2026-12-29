//! Ordinary least squares over paired `(x, y)` samples, with typed refusal.
//!
//! One home for the slope / intercept / R² arithmetic that tests, benches and
//! riir-train instruments used to hand-roll. Log-log fits pass logged inputs;
//! acceptance windows on the result stay with the caller.
//!
//! f64 throughout: the fit is the output, and f32 would eat the R² digits.
//! Every fold is sequential and ascending (the Issue 940 determinism law).
//! Unweighted only. A weighted fit (`slt`) is a different estimator.

/// A fitted line `y = intercept + slope * x`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OlsFit {
    pub slope: f64,
    pub intercept: f64,
    /// Coefficient of determination; exactly `0.0` when `y` is constant
    /// (there is no variance to explain).
    pub r2: f64,
}

/// Fit `y = intercept + slope * x` by mean-centered ordinary least squares.
///
/// `None` when the fit is undefined: fewer than two points, a length mismatch,
/// a non-finite input, no spread in `x`, or arithmetic that leaves the finite
/// range. There is no epsilon: "no spread" means every `x` is equal, so the
/// verdict does not depend on the scale of the data.
pub fn ols_slope_r2(x: &[f64], y: &[f64]) -> Option<OlsFit> {
    if x.len() < 2 || x.len() != y.len() {
        return None;
    }
    if !x.iter().chain(y).all(|v| v.is_finite()) {
        return None;
    }
    // Compared directly, not through the sums below: the mean of n equal
    // values can round, which leaves a tiny non-zero spread.
    let is_constant = |v: &[f64]| v.iter().all(|&e| e == v[0]);
    if is_constant(x) {
        return None;
    }

    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&xi, &yi) in x.iter().zip(y) {
        sxx += (xi - mean_x) * (xi - mean_x);
        sxy += (xi - mean_x) * (yi - mean_y);
    }
    // Both ends are reachable from finite input: underflow to zero, and
    // overflow to infinity, which would otherwise read as a finite slope of 0.
    if !sxx.is_finite() || sxx <= 0.0 {
        return None;
    }
    let slope = sxy / sxx;
    let intercept = mean_y - slope * mean_x;

    let r2 = if is_constant(y) {
        0.0
    } else {
        let mut ss_res = 0.0;
        let mut ss_tot = 0.0;
        for (&xi, &yi) in x.iter().zip(y) {
            let residual = yi - (slope * xi + intercept);
            ss_res += residual * residual;
            ss_tot += (yi - mean_y) * (yi - mean_y);
        }
        1.0 - ss_res / ss_tot
    };

    let fit = OlsFit {
        slope,
        intercept,
        r2,
    };
    [slope, intercept, r2]
        .iter()
        .all(|v| v.is_finite())
        .then_some(fit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_line_is_recovered() {
        // Dyadic values: every intermediate is exact.
        let fit = ols_slope_r2(&[0.0, 1.0, 2.0, 3.0], &[1.0, 3.0, 5.0, 7.0]).unwrap();
        assert_eq!(
            fit,
            OlsFit {
                slope: 2.0,
                intercept: 1.0,
                r2: 1.0
            }
        );
    }

    #[test]
    fn noisy_line_matches_the_hand_computed_fit() {
        // mean = (3, 4), Sxx = 10, Sxy = 6, SSres = 2.4, SStot = 6.
        let fit = ols_slope_r2(&[1.0, 2.0, 3.0, 4.0, 5.0], &[2.0, 4.0, 5.0, 4.0, 5.0]).unwrap();
        assert!((fit.slope - 0.6).abs() < 1e-14);
        assert!((fit.intercept - 2.2).abs() < 1e-14);
        assert!((fit.r2 - 0.6).abs() < 1e-14);
    }

    #[test]
    fn two_points_are_enough() {
        let fit = ols_slope_r2(&[1.0, 3.0], &[5.0, 1.0]).unwrap();
        assert_eq!((fit.slope, fit.intercept, fit.r2), (-2.0, 7.0, 1.0));
    }

    #[test]
    fn constant_y_reads_zero_r2() {
        // 0.1 * 3 rounds, so the mean is not 0.1 and the sums alone would
        // report a spread that is not there.
        for c in [4.0, 0.1] {
            let fit = ols_slope_r2(&[1.0, 2.0, 3.0], &[c; 3]).unwrap();
            assert!(fit.slope.abs() < 1e-15);
            assert_eq!(fit.r2, 0.0);
        }
    }

    #[test]
    fn constant_x_is_refused_even_when_its_mean_rounds() {
        assert_eq!(ols_slope_r2(&[2.0; 3], &[1.0, 2.0, 3.0]), None);
        assert_eq!(ols_slope_r2(&[0.1; 3], &[1.0, 2.0, 3.0]), None);
    }

    #[test]
    fn small_x_spread_is_not_refused() {
        // Sxx = 2e-20: an absolute cutoff would reject a well-defined fit.
        let fit = ols_slope_r2(&[-1e-10, 0.0, 1e-10], &[-1.0, 0.0, 1.0]).unwrap();
        assert!((fit.slope / 1e10 - 1.0).abs() < 1e-14);
    }

    #[test]
    fn unusable_inputs_are_refused() {
        assert_eq!(ols_slope_r2(&[], &[]), None);
        assert_eq!(ols_slope_r2(&[1.0], &[1.0]), None);
        assert_eq!(ols_slope_r2(&[1.0, 2.0], &[1.0]), None);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(ols_slope_r2(&[1.0, bad], &[1.0, 2.0]), None);
            assert_eq!(ols_slope_r2(&[1.0, 2.0], &[bad, 2.0]), None);
        }
        // Finite inputs whose sums overflow, and whose spread underflows.
        assert_eq!(ols_slope_r2(&[-1e200, 1e200], &[0.0, 1.0]), None);
        assert_eq!(ols_slope_r2(&[0.0, 1e-200], &[0.0, 1.0]), None);
    }
}
