//! Does a forecaster of a room's hourly head count beat the conformal-naive floor?
//! (riir-ai plan 667 G5, where the bars were registered before the first run.)
//!
//! SYNTHETIC. An arm earns the reported row if it beats the floor on a daily cycle and does not
//! lose on a flat count or when the daily peak halves. Neither arm does, so the floor is the row:
//! the same-hour pool loses both, KARC loses the halving (Winkler x1.065, coverage 0.83 vs 0.91).
//! The two verdict tests pin that reading; one going red means a forecaster changed.

use katgpt_core::conformal::{
    ConformalIntervalCalibrator, DecayUnit, FloorAdapter, KarcChannelForecaster, PointForecaster,
    PredictiveInterval, PredictiveOutput, ResidualMode, UqMetrics, UqPrimitiveUnderTest,
    run_floor_comparison,
};
use katgpt_core::{ChebyshevBasis, KarcForecaster};
use katgpt_extract::forecast::ForecastHarness;

const SEEDS: u64 = 50;
const DAY: usize = 24;
const WARMUP: usize = 14 * DAY;
const WINDOWS: usize = 28 * DAY;
const ALPHA: f32 = 0.2;
/// Mean stay, minutes.
const STAY: f64 = 120.0;

struct Rng(u64);

impl Rng {
    /// SplitMix64, in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn poisson(&mut self, rate: f64) -> u32 {
        let (floor, mut k, mut p) = ((-rate).exp(), 0, self.unit());
        while p > floor {
            k += 1;
            p *= self.unit();
        }
        k
    }
}

#[derive(Clone, Copy, Debug)]
enum Trace {
    Diurnal,
    Edge,
    /// The daily peak falls from 180 to 90 at the first scored day.
    Shift,
}

impl Trace {
    const ALL: [Self; 3] = [Self::Diurnal, Self::Edge, Self::Shift];

    /// The population the arrivals aim at, and its slope a minute.
    fn target(self, minute: usize) -> (f64, f64) {
        let half = match self {
            Self::Edge => return (90.0, 0.0),
            Self::Shift if minute >= WARMUP * 60 => 30.0,
            Self::Diurnal | Self::Shift => 75.0,
        };
        let w = core::f64::consts::TAU / 1440.0;
        let x = minute as f64 * w;
        (30.0 + half - half * x.cos(), half * w * x.sin())
    }

    /// The seated total at each window close.
    fn seated(self, seed: u64) -> Vec<f32> {
        let mut r = Rng(seed);
        let mut n = self.target(0).0 as u32;
        let mut out = Vec::with_capacity(WINDOWS);
        for minute in 0..WINDOWS * 60 {
            let (target, slope) = self.target(minute);
            n -= (0..n).filter(|_| r.unit() < 1.0 / STAY).count() as u32;
            n += r.poisson((slope + target / STAY).max(0.0));
            if minute % 60 == 59 {
                out.push(n as f32);
            }
        }
        out
    }
}

/// KARC on delays 0, 1 and 23 windows, refitted once a day on what it has already seen.
struct Karc {
    cal: ConformalIntervalCalibrator<KarcChannelForecaster<ChebyshevBasis<4>, 1, 4, 3>>,
    seen: Vec<f32>,
}

impl Karc {
    /// Two full shards, mapped onto the basis domain `[-1, 1]`.
    const HALF: f32 = 100.0;

    fn new() -> Self {
        let karc = KarcForecaster::with_capacity(ChebyshevBasis::new(), WINDOWS);
        Self {
            cal: ConformalIntervalCalibrator::new(
                KarcChannelForecaster::new(karc, 0),
                1,
                1,
                1,
                256,
                0.0,
                DecayUnit::Step,
                ResidualMode::HStep,
                false,
            ),
            seen: Vec::with_capacity(WINDOWS),
        }
    }

    fn delays(&self) -> Option<[f32; 3]> {
        let t = self.seen.len().checked_sub(DAY)?;
        let last = self.seen.len() - 1;
        Some([self.seen[last], self.seen[last - 1], self.seen[t]])
    }

    fn point(&mut self) -> Option<f32> {
        let d = self.delays()?;
        if !self.cal.forecaster.karc.is_fitted() {
            return None;
        }
        let mut y = 0.0;
        self.cal.forecaster.forecast_into(&d, 1, &mut y);
        Some(y)
    }
}

impl UqPrimitiveUnderTest for Karc {
    fn name(&self) -> &str {
        "KARC delays 0/1/23 + conformal"
    }

    fn predict_next(&mut self) -> PredictiveOutput {
        let Some(point) = self.point() else {
            return PredictiveOutput::empty();
        };
        let mut iv = PredictiveInterval::new(0.0, 0.0, 0.0, ALPHA);
        self.cal
            .interval_from_point_into(point, 0, 1, ALPHA, &mut iv);
        let seats = |v: f32| (v + 1.0) * Self::HALF;
        PredictiveOutput::from_interval(PredictiveInterval::new(
            seats(iv.lower),
            seats(iv.point),
            seats(iv.upper),
            ALPHA,
        ))
    }

    fn observe(&mut self, y: f32) {
        let y = y / Self::HALF - 1.0;
        if let Some(point) = self.point() {
            self.cal.update_residual(y, point, 0, 1);
        }
        if let Some(d) = self.delays() {
            self.cal.forecaster.karc.accumulate_pair(&d, &[y]);
        }
        self.cal.step();
        self.seen.push(y);
        if self.seen.len().is_multiple_of(DAY) && self.seen.len() > 2 * DAY {
            self.cal.forecaster.karc.fit_ridge(1e-2).expect("ridge fit");
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Row {
    arm: UqMetrics,
    floor: UqMetrics,
    scored: usize,
}

impl Row {
    fn crps(&self) -> f32 {
        self.arm.mean_crps_interval / self.floor.mean_crps_interval
    }
    fn winkler(&self) -> f32 {
        self.arm.mean_winkler / self.floor.mean_winkler
    }
    /// The harness's own reading: 5% on CRPS and Winkler, 2 points of coverage.
    fn loses(&self) -> bool {
        self.crps() > 1.05
            || self.winkler() > 1.05
            || self.arm.coverage < self.floor.coverage - 0.02
    }
    fn beats(&self) -> bool {
        !self.loses() && (self.crps() < 0.95 || self.winkler() < 0.95)
    }
}

fn row<P: UqPrimitiveUnderTest>(trace: Trace, make: impl Fn() -> P) -> Row {
    let mut sum = [UqMetrics::default(); 2];
    let mut scored = 0;
    for seed in 1..=SEEDS {
        let y = trace.seated(seed);
        let r = run_floor_comparison(&mut make(), &y, ALPHA, WARMUP, "room");
        assert_eq!(r.n_unscorable, 0);
        scored += r.n_scored;
        for (s, m) in sum.iter_mut().zip([r.primitive, r.floor]) {
            s.mean_crps_interval += m.mean_crps_interval / SEEDS as f32;
            s.coverage += m.coverage / SEEDS as f32;
            s.mean_winkler += m.mean_winkler / SEEDS as f32;
        }
    }
    let out = Row {
        arm: sum[0],
        floor: sum[1],
        scored,
    };
    println!(
        "{trace:?} {}: CRPS {:.3} vs {:.3} (x{:.3})  Winkler {:.2} vs {:.2} (x{:.3})  coverage \
         {:.3} vs {:.3}  n {}  beats {} loses {}",
        make().name(),
        out.arm.mean_crps_interval,
        out.floor.mean_crps_interval,
        out.crps(),
        out.arm.mean_winkler,
        out.floor.mean_winkler,
        out.winkler(),
        out.arm.coverage,
        out.floor.coverage,
        out.scored,
        out.beats(),
        out.loses(),
    );
    out
}

fn earns<P: UqPrimitiveUnderTest>(make: impl Fn() -> P) -> bool {
    let [diurnal, edge, shift] = Trace::ALL.map(|t| row(t, &make));
    diurnal.beats() && !edge.loses() && !shift.loses()
}

#[test]
fn the_floor_ties_itself() {
    for t in Trace::ALL {
        let r = row(t, || FloorAdapter::new(ALPHA));
        assert!(!r.beats() && !r.loses(), "{t:?} {r:?}");
        assert_eq!(r.scored, SEEDS as usize * (WINDOWS - WARMUP));
    }
}

#[test]
fn the_same_hour_pool_does_not_earn_the_row() {
    assert!(!earns(|| ForecastHarness::new(DAY, 1, ALPHA)));
}

#[test]
fn karc_does_not_earn_the_row() {
    assert!(!earns(Karc::new));
}
