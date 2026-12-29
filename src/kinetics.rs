//! Dissociation kinetics: how long a ligand stays bound in a buried pocket
//! before escaping past the bottleneck.
//!
//! Two protocols on the same engine:
//!
//! - **residence time** (mean first-passage out of the pocket) under plain
//!   Brownian dynamics. Finite-horizon simulation estimates a restricted mean,
//!   not the unrestricted residence time when an escape is censored.
//! - **tauRAMD** (Nunes-Alves's signature method): add a constant-magnitude
//!   random-acceleration force, periodically reoriented, that drives the ligand
//!   out far faster than equilibrium. The accelerated egress times are not the
//!   real residence times, but they *rank* them, which is what makes tauRAMD a
//!   practical predictor of relative `k_off` across a ligand series.
//!
//! This is the coarse-grained setting of her T4-lysozyme escape and
//! NiFe-hydrogenase inhibitor-dissociation studies (a ligand leaving a buried
//! pocket through a bottleneck, by multiple 3D pathways).

use crate::integrator::em_step;
use crate::memory::MemoryBudget;
use crate::potential::{log_add_exp, pocket_force};
use crate::rng::{brownian_displacement, random_unit};
use crate::vec3::Vec3;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rayon::prelude::*;

/// One observed lattice-time first passage or right censoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EscapeObservation {
    pub steps: usize,
    pub escaped: bool,
}

/// One trajectory's escape time: Brownian dynamics from the pocket centre until
/// `r >= r_b`, in time units. `accel > 0` adds a random-acceleration force of
/// that magnitude, reoriented every `reorient_steps` (the tauRAMD protocol);
/// `accel == 0` is plain BD. A trajectory that does not escape within
/// `max_steps` is censored at `max_steps * dt`.
#[allow(clippy::too_many_arguments)]
fn escape_observation_one<R: rand::Rng + ?Sized>(
    barrier: f64,
    r_b: f64,
    d0: f64,
    dt: f64,
    max_steps: usize,
    accel: f64,
    reorient_steps: usize,
    rng: &mut R,
) -> Result<EscapeObservation, &'static str> {
    let mut r = Vec3::ZERO;
    let rb2 = r_b * r_b;
    let mut dir = if accel > 0.0 {
        random_unit(rng)
    } else {
        Vec3::ZERO
    };
    for step in 0..max_steps {
        if accel > 0.0 && reorient_steps > 0 && step % reorient_steps == 0 {
            dir = random_unit(rng);
        }
        let mut force = pocket_force(r, barrier, r_b);
        if accel > 0.0 {
            force += dir.scale(accel);
        }
        let noise = brownian_displacement(d0, dt, rng);
        r = em_step(r, force, d0, dt, noise);
        if !r.x.is_finite() || !r.y.is_finite() || !r.z.is_finite() {
            return Err("nonfinite trajectory state");
        }
        if r.norm2() >= rb2 {
            return Ok(EscapeObservation {
                steps: step + 1,
                escaped: true,
            });
        }
    }
    Ok(EscapeObservation {
        steps: max_steps,
        escaped: false,
    })
}

/// Finite-horizon sample with the event mark retained even for an escape
/// exactly on the final step. Times are sampled-grid crossings, not
/// Brownian-bridge-corrected continuous first-passage times. All trajectories
/// use reduced units (kT=1), and initial position is the pocket centre.
/// Returns a recoverable error on invalid input, excess sample storage, or a
/// nonfinite trajectory. Zero diffusion describes an immobile tracer.
#[allow(clippy::too_many_arguments)]
pub fn escape_observations(
    barrier: f64,
    r_b: f64,
    d0: f64,
    dt: f64,
    max_steps: usize,
    replicas: usize,
    seed: u64,
) -> Result<Vec<EscapeObservation>, String> {
    if !barrier.is_finite()
        || barrier < 0.0
        || !r_b.is_finite()
        || r_b <= 0.0
        || !(r_b * r_b).is_finite()
        || r_b * r_b == 0.0
        || !d0.is_finite()
        || d0 < 0.0
        || !dt.is_finite()
        || dt <= 0.0
        || !(2.0 * d0 * dt).is_finite()
        || !(d0 * dt).is_finite()
        || max_steps == 0
        || replicas == 0
        || !(max_steps as f64 * dt).is_finite()
    {
        return Err("invalid residence-time parameters".into());
    }
    let bytes = replicas
        .checked_mul(std::mem::size_of::<EscapeObservation>())
        .ok_or("escape sample size overflow")?;
    MemoryBudget::from_env_or(256 * 1024 * 1024, "escape sample")
        .ensure_fits(bytes)
        .map_err(|e| e.to_string())?;
    let mut sample = Vec::new();
    sample
        .try_reserve_exact(replicas)
        .map_err(|e| e.to_string())?;
    sample.resize(
        replicas,
        EscapeObservation {
            steps: 0,
            escaped: false,
        },
    );
    sample
        .par_iter_mut()
        .enumerate()
        .try_for_each(|(rep, obs)| {
            let mut rng =
                StdRng::seed_from_u64(seed ^ (rep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            *obs = escape_observation_one(barrier, r_b, d0, dt, max_steps, 0.0, 0, &mut rng)?;
            Ok::<(), &'static str>(())
        })
        .map_err(str::to_owned)?;
    Ok(sample)
}

/// Summary of an administratively censored ensemble at a common horizon.
/// The time mean is E[min(T, horizon)] estimated on the simulation grid;
/// it is not an estimate of the unobserved tail.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidenceSummary {
    pub escaped: usize,
    pub censored: usize,
    pub horizon: f64,
    pub restricted_mean: f64,
}

pub fn summarize_residence(
    sample: &[EscapeObservation],
    max_steps: usize,
    dt: f64,
) -> Result<ResidenceSummary, &'static str> {
    if sample.is_empty()
        || max_steps == 0
        || !dt.is_finite()
        || dt <= 0.0
        || !(max_steps as f64 * dt).is_finite()
        || sample
            .iter()
            .any(|o| o.steps == 0 || o.steps > max_steps || (!o.escaped && o.steps != max_steps))
    {
        return Err("invalid common-horizon observation sample");
    }
    let escaped = sample.iter().filter(|o| o.escaped).count();
    let sum_steps: u128 = sample.iter().map(|o| o.steps as u128).sum();
    Ok(ResidenceSummary {
        escaped,
        censored: sample.len() - escaped,
        horizon: max_steps as f64 * dt,
        restricted_mean: (sum_steps as f64 / sample.len() as f64) * dt,
    })
}

/// Log of the continuous-time radial mean first-passage time at the pocket
/// centre for the cubic potential U/kT = barrier*(3x^2-2x^3), x=r/r_b.
/// Solves the radial backward Kolmogorov equation with regularity at zero
/// and an absorbing boundary at r_b. In reduced units:
/// T(0) = (r_b^2/D) ∫_0^1 exp(U(x))/x² ∫_0^x y² exp(-U(y)) dy dx.
/// The nested trapezoidal rule is accumulated in log space in O(n) time,
/// O(1) memory. It is a quadrature approximation, not a rigorous error bound.
/// At zero barrier the exact result is T(0)=r_b²/(6D).
pub fn log_radial_mfpt(barrier: f64, r_b: f64, d0: f64, n: usize) -> Result<f64, &'static str> {
    if !barrier.is_finite()
        || barrier < 0.0
        || !r_b.is_finite()
        || r_b <= 0.0
        || !d0.is_finite()
        || d0 <= 0.0
        || n < 2
    {
        return Err("invalid radial MFPT parameters");
    }
    let scale = 2.0 * r_b.ln() - d0.ln();
    if barrier == 0.0 {
        return Ok(scale - 6.0_f64.ln());
    }
    let log_half_h = -(2.0 * n as f64).ln();
    let mut inner = f64::NEG_INFINITY;
    let mut outer = f64::NEG_INFINITY;
    let mut prev_inner_term = f64::NEG_INFINITY;
    let mut prev_outer_term = f64::NEG_INFINITY;
    for i in 1..=n {
        let x = i as f64 / n as f64;
        let u = barrier * x.powi(2) * (3.0 - 2.0 * x);
        let inner_term = 2.0 * x.ln() - u;
        inner = log_add_exp(inner, log_add_exp(prev_inner_term, inner_term) + log_half_h);
        let outer_term = u - 2.0 * x.ln() + inner;
        outer = log_add_exp(outer, log_add_exp(prev_outer_term, outer_term) + log_half_h);
        prev_inner_term = inner_term;
        prev_outer_term = outer_term;
    }
    let value = scale + outer;
    if value.is_finite() {
        Ok(value)
    } else {
        Err("radial MFPT overflow")
    }
}

/// Legacy capped first-passage times, one per replica. Censored times equal
/// the horizon; use [`escape_observations`] for an event-marked sample.
///
/// [`mean_residence_time`] averages these capped times. They cannot distinguish
/// an event on the last step from censoring, so use the marked sample for
/// survival or competing-event analyses.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn escape_times(
    barrier: f64,
    r_b: f64,
    d0: f64,
    dt: f64,
    max_steps: usize,
    replicas: usize,
    seed: u64,
) -> Vec<f64> {
    (0..replicas)
        .into_par_iter()
        .map(|rep| {
            let mut rng =
                StdRng::seed_from_u64(seed ^ (rep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            escape_observation_one(barrier, r_b, d0, dt, max_steps, 0.0, 0, &mut rng)
                .expect("finite trajectory")
                .steps as f64
                * dt
        })
        .collect()
}

/// Legacy name: restricted mean of capped first-passage times. Only when
/// censoring is negligible is it an approximation to the full residence mean.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn mean_residence_time(
    barrier: f64,
    r_b: f64,
    d0: f64,
    dt: f64,
    max_steps: usize,
    replicas: usize,
    seed: u64,
) -> f64 {
    let times = escape_times(barrier, r_b, d0, dt, max_steps, replicas, seed);
    times.iter().sum::<f64>() / times.len() as f64
}

/// Restricted mean tauRAMD egress time under a reoriented
/// random-acceleration force of magnitude `accel`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn tauramd_egress_time(
    barrier: f64,
    r_b: f64,
    d0: f64,
    dt: f64,
    accel: f64,
    reorient_steps: usize,
    max_steps: usize,
    replicas: usize,
    seed: u64,
) -> f64 {
    (0..replicas)
        .into_par_iter()
        .map(|rep| {
            let mut rng =
                StdRng::seed_from_u64(seed ^ (rep as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            escape_observation_one(
                barrier,
                r_b,
                d0,
                dt,
                max_steps,
                accel,
                reorient_steps,
                &mut rng,
            )
            .expect("finite trajectory")
            .steps as f64
                * dt
        })
        .sum::<f64>()
        / replicas as f64
}

/// Record one escape trajectory: positions sampled every `stride` steps from the
/// pocket centre until the ligand crosses the bottleneck (or `max_steps`). Used
/// to visualise the multiple egress pathways out of a buried pocket.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn escape_path(
    barrier: f64,
    r_b: f64,
    d0: f64,
    dt: f64,
    accel: f64,
    reorient_steps: usize,
    max_steps: usize,
    stride: usize,
    seed: u64,
) -> Vec<Vec3> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut r = Vec3::ZERO;
    let rb2 = r_b * r_b;
    let mut path = vec![r];
    let mut dir = if accel > 0.0 {
        random_unit(&mut rng)
    } else {
        Vec3::ZERO
    };
    for step in 0..max_steps {
        if accel > 0.0 && reorient_steps > 0 && step % reorient_steps == 0 {
            dir = random_unit(&mut rng);
        }
        let mut force = pocket_force(r, barrier, r_b);
        if accel > 0.0 {
            force += dir.scale(accel);
        }
        let noise = brownian_displacement(d0, dt, &mut rng);
        r = em_step(r, force, d0, dt, noise);
        if stride > 0 && step % stride == 0 {
            path.push(r);
        }
        if r.norm2() >= rb2 {
            path.push(r);
            break;
        }
    }
    path
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_escape_sample_reproduces_its_own_mean() {
        // `mean_residence_time` is the average of `escape_times`, so the two
        // must agree exactly on the same seed. This pins the refactor that
        // exposed the sample.
        let (barrier, r_b, d0, dt, max_steps, replicas, seed) =
            (4.0, 1.0, 1.0, 1e-3, 200_000, 256, 7);
        let times = escape_times(barrier, r_b, d0, dt, max_steps, replicas, seed);
        let mean = mean_residence_time(barrier, r_b, d0, dt, max_steps, replicas, seed);
        assert_eq!(times.len(), replicas);
        let from_sample = times.iter().sum::<f64>() / times.len() as f64;
        assert!(
            (from_sample - mean).abs() < 1e-12,
            "{from_sample} against {mean}"
        );
        assert!(times.iter().all(|t| *t > 0.0));
    }

    use super::*;

    #[test]
    fn escape_path_starts_at_centre_and_reaches_the_bottleneck() {
        let path = escape_path(2.0, 2.0, 1.0, 0.001, 6.0, 100, 200_000, 50, 5);
        assert_eq!(
            path[0],
            Vec3::ZERO,
            "trajectory starts at the pocket centre"
        );
        let last = *path.last().unwrap();
        assert!(
            last.norm2() >= 2.0 * 2.0 - 1e-6,
            "an accelerated trajectory should reach the bottleneck, got r^2={}",
            last.norm2()
        );
    }

    #[test]
    fn residence_time_increases_with_barrier() {
        let (r_b, d0, dt, max_steps, reps, seed) = (2.0, 1.0, 0.001, 80_000usize, 500usize, 1u64);
        let t_low = mean_residence_time(1.0, r_b, d0, dt, max_steps, reps, seed);
        let t_high = mean_residence_time(4.0, r_b, d0, dt, max_steps, reps, seed);
        assert!(
            t_high > 2.0 * t_low,
            "a higher barrier must mean a longer residence: t(1.0)={t_low:.3}, t(4.0)={t_high:.3}"
        );
    }

    #[test]
    fn tauramd_ranks_residence_and_accelerates_escape() {
        let (r_b, d0, dt, max_steps, reps, seed) = (2.0, 1.0, 0.001, 50_000usize, 800usize, 7u64);
        let (accel, reorient) = (4.0, 100usize);

        // tauRAMD egress time preserves the residence-time ordering across barriers.
        let g_low = tauramd_egress_time(0.5, r_b, d0, dt, accel, reorient, max_steps, reps, seed);
        let g_high = tauramd_egress_time(2.0, r_b, d0, dt, accel, reorient, max_steps, reps, seed);
        assert!(
            g_high > g_low,
            "tauRAMD egress must rank residence times: g(0.5)={g_low:.4}, g(2.0)={g_high:.4}"
        );

        // ...and the acceleration makes escape much faster than plain BD.
        let plain_high = mean_residence_time(2.0, r_b, d0, dt, max_steps, reps, seed);
        assert!(
            g_high < plain_high,
            "tauRAMD should accelerate escape vs plain BD: {g_high:.4} vs {plain_high:.4}"
        );
    }
}
