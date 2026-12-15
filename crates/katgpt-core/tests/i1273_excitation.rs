//! Research 712 closed-form falsifier and allocation gate.
#[path = "common/mod.rs"]
mod common;

use katgpt_core::data_probe::{ExcitationScratch, excitation_census};
use std::hint::black_box;

counting_allocator!();

// 2d rows even at reduced rank. Every active direction has variance 1/d.
fn basis(d: usize, rank: usize, mean: f32) -> Vec<f32> {
    let mut rows = vec![mean; 2 * d * d];
    for i in 0..rank {
        rows[2 * i * d + i] += 1.;
        rows[(2 * i + 1) * d + i] -= 1.;
    }
    rows
}

fn near(measured: f64, expected: f64) {
    assert!(
        (measured - expected).abs() <= 1e-10 * expected.abs(),
        "{measured} != {expected}"
    );
}

#[test]
fn analytic_excitation() {
    let mut s = ExcitationScratch::with_capacity(64);
    let mut read = |x: &[f32], d| excitation_census(x, d, 1., 1e-12, &mut s);
    assert_eq!(read(&basis(4, 0, 2.), 4).raw, 0.);
    assert_eq!(read(&[0.], 1).centered, 0.);
    for d in [4, 16, 64] {
        near(read(&basis(d, d, 0.), d).raw, 1.);
        near(
            read(&basis(d, d / 4, 0.), d).raw,
            5f64.ln() / (4. * 2f64.ln()),
        );
    }
    near(
        read(&basis(64, 2, 0.), 64).raw,
        2. * 33f64.ln() / (64. * 2f64.ln()),
    );
    let mean = read(&basis(4, 4, 16.), 4);
    near(mean.raw, (1f64 / 1025.).ln_1p() / 2f64.ln());
    near(mean.centered, 1.);
    assert!(mean.raw < 0.002);
    // N=2, d=4. Only one mode is attainable.
    near(read(&[1., 0., 0., 0., -1., 0., 0., 0.], 4).raw, 1.);
    // Unequal eigenvalues at full rank, same energy bound of one.
    let mut x = basis(2, 2, 0.);
    x[0] *= 3.;
    x[2] *= 3.;
    let base = read(&x, 2).raw;
    assert!(base > 0. && base < 1.);
    // Hadamard rotation/reflection with uniform scale sqrt(2).
    for row in x.as_chunks_mut::<2>().0 {
        (row[0], row[1]) = (row[0] + row[1], row[0] - row[1]);
    }
    near(read(&x, 2).raw, base);
    near(
        excitation_census(&basis(4, 4, 0.), 4, 1., 0.5, &mut s).raw,
        1.5f64.ln() / 2f64.ln(),
    );
}

#[test]
fn shared_direction_deficit() {
    let mut s = ExcitationScratch::with_capacity(4);
    let eps = 1e-12;
    let q = 0.5_f64;
    let mut previous = 0.;
    for shift in [0., 0.25, 1., 2., 4.] {
        let k = excitation_census(&basis(4, 4, shift), 4, 1., eps, &mut s).raw;
        let penalty = ((q + eps) / (k + eps)).ln().max(0.).powi(2);
        if shift < 1. {
            assert!(k >= q && penalty == 0.);
        } else {
            assert!(k < q && penalty > previous);
        }
        previous = penalty;
    }
}

#[test]
fn allocation_free_after_capacity() {
    let mut s = ExcitationScratch::with_capacity(64);
    let rows = basis(64, 64, 0.);
    assert_counter_is_live();
    let (report, allocs) =
        alloc_delta(|| excitation_census(black_box(&rows), 64, 1., 1e-12, &mut s));
    near(report.raw, 1.);
    assert_eq!(allocs, 0);
}
