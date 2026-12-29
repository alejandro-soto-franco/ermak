//! Weeks-Chandler-Andersen (WCA) excluded-volume interaction: the purely
//! repulsive part of a Lennard-Jones potential, shifted to zero at the minimum
//! `r_c = 2^(1/6) sigma`. Models the hard core of crowders and the tracer.

use crate::vec3::Vec3;

/// WCA cutoff radius for a given `sigma`.
#[must_use]
pub fn wca_cutoff(sigma: f64) -> f64 {
    sigma * 2f64.powf(1.0 / 6.0)
}

/// WCA pair energy as a function of centre-to-centre distance `r`.
#[must_use]
pub fn wca_energy(r: f64, sigma: f64, eps: f64) -> f64 {
    if r >= wca_cutoff(sigma) || r <= 0.0 {
        return 0.0;
    }
    let sr6 = (sigma / r).powi(6);
    4.0 * eps * (sr6 * sr6 - sr6) + eps
}

/// Force on particle `i` due to `j`, where `rij = r_i - r_j`. Points along
/// `rij` (repulsive) inside the cutoff, zero outside.
#[must_use]
pub fn wca_pair_force(rij: Vec3, sigma: f64, eps: f64) -> Vec3 {
    let r2 = rij.norm2();
    let rc = wca_cutoff(sigma);
    if r2 >= rc * rc || r2 <= 0.0 {
        return Vec3::ZERO;
    }
    let sr6 = (sigma * sigma / r2).powi(3); // (sigma/r)^6
    // |F| = -dU/dr = 24 eps [2 (sigma/r)^12 - (sigma/r)^6] / r, directed along rij/r.
    // The 1/r from the magnitude and the 1/r from the unit vector combine to 1/r2.
    let coeff = 24.0 * eps * (2.0 * sr6 * sr6 - sr6) / r2;
    rij.scale(coeff)
}

// ---------------------------------------------------------------------------
// Buried-pocket potential with a bottleneck
// ---------------------------------------------------------------------------
//
// A radially-symmetric metastable well centred at the site: a ligand sits near
// `r = 0` (bound) and must diffuse out past `r_b`, crossing a barrier of height
// `barrier`, to dissociate. The cubic profile `U(r) = barrier (3 u^2 - 2 u^3)`
// (`u = r / r_b`) has its minimum at the origin and its maximum exactly at the
// bottleneck `r = r_b`, so the barrier height is a single clean knob and the
// mean escape time follows the Kramers/Arrhenius `exp(barrier / kB T)` law.
// This is the coarse-grained analogue of a ligand escaping a buried protein
// pocket through a bottleneck (the residence-time setting of Nunes-Alves's
// T4-lysozyme escape and NiFe-hydrogenase inhibitor-dissociation studies).

/// Pocket energy at radius `r` (well bottom at `r = 0`, barrier top at `r_b`).
#[must_use]
pub fn pocket_energy(r: f64, barrier: f64, r_b: f64) -> f64 {
    let u = r / r_b;
    barrier * (3.0 * u * u - 2.0 * u * u * u)
}

/// Force on a ligand at `rv` from the pocket: radial, restoring (inward) inside
/// the bottleneck, zero at the centre and exactly at `r_b`.
#[must_use]
pub fn pocket_force(rv: Vec3, barrier: f64, r_b: f64) -> Vec3 {
    let r2 = rv.norm2();
    if r2 <= 0.0 {
        return Vec3::ZERO;
    }
    let r = r2.sqrt();
    let u = r / r_b;
    // dU/dr = barrier * 6 u (1 - u) / r_b; force is -dU/dr along rv/r.
    let dudr = barrier * 6.0 * u * (1.0 - u) / r_b;
    rv.scale(-dudr / r)
}

/// Binding free energy of the pocket, the thermodynamic partner of the kinetic
/// barrier. The bottleneck barrier sets the off-rate (kinetics); the depth of the
/// bound well sets the affinity (thermodynamics). Give the well a depth
/// `well_depth` below the bulk reference, with the same cubic profile rising back
/// to bulk at the mouth `r_b`,
///
/// ```text
///   U_well(r) = well_depth * ((3 u^2 - 2 u^3) - 1),   u = r / r_b,
/// ```
/// so `U_well(0) = -well_depth` (bound) and `U_well(r_b) = 0` (bulk). The binding
/// free energy is then the configurational Boltzmann integral over the bound
/// basin against a standard-state volume `v0`,
///
/// ```text
///   dG = -kT ln( (1 / v0) integral_0^{r_b} exp(-U_well(r)/kT) 4 pi r^2 dr ).
/// ```
/// For `well_depth = 0` this is `-kT ln(V_b / v0)` with `V_b = 4/3 pi r_b^3`; for
/// a deep well it tends to `-well_depth + const`, so `well_depth` controls the
/// affinity. `kt` is `k_B T` in the energy units of `well_depth`; `n` is the
/// radial quadrature resolution.
#[must_use]
pub fn binding_free_energy(r_b: f64, well_depth: f64, kt: f64, v0: f64, n: usize) -> f64 {
    // Work in the dimensionless radius and in log space. This avoids
    // overflow of the Boltzmann factor and of r_b^3 separately.
    if !r_b.is_finite()
        || r_b <= 0.0
        || !well_depth.is_finite()
        || !kt.is_finite()
        || kt <= 0.0
        || !v0.is_finite()
        || v0 <= 0.0
    {
        return f64::NAN;
    }
    let beta = well_depth / kt;
    if !beta.is_finite() {
        return f64::NAN;
    }
    let n = n.max(2);
    let mut sum = f64::NEG_INFINITY;
    // r=0 has zero radial measure. At r=r_b the trapezoidal weight is 1/2.
    for i in 1..=n {
        let x = i as f64 / n as f64;
        let one_minus_profile = (1.0 - x).powi(2) * (1.0 + 2.0 * x);
        let edge_weight = if i == n { -std::f64::consts::LN_2 } else { 0.0 };
        let log_term = 2.0 * x.ln() + beta * one_minus_profile + edge_weight;
        sum = log_add_exp(sum, log_term);
    }
    let log_partition =
        (4.0 * std::f64::consts::PI).ln() + 3.0 * r_b.ln() - v0.ln() - (n as f64).ln() + sum;
    -kt * log_partition
}

/// Stable log(exp(a) + exp(b)), including zero-weight terms (-infinity).
pub(crate) fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let hi = a.max(b);
    hi + (a.min(b) - hi).exp().ln_1p()
}

// ---------------------------------------------------------------------------
// Screened-Coulomb (Yukawa / Debye-Huckel) interaction
// ---------------------------------------------------------------------------

/// Screened-Coulomb pair energy. `k_e = 1/(4 pi eps)`, `kappa = 1 / lambda_D`
/// (inverse Debye length). Zero beyond `cutoff`.
#[must_use]
pub fn yukawa_energy(r: f64, qi: f64, qj: f64, k_e: f64, kappa: f64, cutoff: f64) -> f64 {
    if r >= cutoff || r <= 0.0 {
        return 0.0;
    }
    k_e * qi * qj * (-kappa * r).exp() / r
}

/// Screened-Coulomb force on `i` from `j`, `rij = r_i - r_j`. Points along `rij`
/// for like charges (repulsive). Zero beyond `cutoff`.
#[must_use]
pub fn yukawa_pair_force(rij: Vec3, qi: f64, qj: f64, k_e: f64, kappa: f64, cutoff: f64) -> Vec3 {
    let r2 = rij.norm2();
    if r2 >= cutoff * cutoff || r2 <= 0.0 {
        return Vec3::ZERO;
    }
    let r = r2.sqrt();
    // |F| = -dU/dr = k_e qi qj exp(-kappa r) (kappa r + 1) / r^2, along rij/r.
    let mag = k_e * qi * qj * (-kappa * r).exp() * (kappa * r + 1.0) / r2;
    rij.scale(mag / r)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIGMA: f64 = 1.0;
    const EPS: f64 = 1.0;

    #[test]
    fn zero_beyond_cutoff() {
        let r = wca_cutoff(SIGMA) + 0.1;
        assert_eq!(wca_energy(r, SIGMA, EPS), 0.0);
        assert_eq!(
            wca_pair_force(Vec3::new(r, 0.0, 0.0), SIGMA, EPS),
            Vec3::ZERO
        );
    }

    #[test]
    fn force_matches_negative_gradient() {
        // Inside the cutoff, F = -dU/dr along the separation. Central difference.
        let r = 1.0; // < cutoff (~1.1225)
        let h = 1e-6;
        let dudr = (wca_energy(r + h, SIGMA, EPS) - wca_energy(r - h, SIGMA, EPS)) / (2.0 * h);
        let f = wca_pair_force(Vec3::new(r, 0.0, 0.0), SIGMA, EPS);
        assert!(
            (f.x - (-dudr)).abs() < 1e-4,
            "F_x should equal -dU/dr: F_x={}, -dU/dr={}",
            f.x,
            -dudr
        );
    }

    #[test]
    fn repulsive_when_overlapping() {
        // i sits at +x relative to j and they overlap: force pushes i further +x.
        let f = wca_pair_force(Vec3::new(0.8, 0.0, 0.0), SIGMA, EPS);
        assert!(
            f.x > 0.0,
            "overlap force should be repulsive (+x), got {}",
            f.x
        );
    }

    #[test]
    fn pocket_minimum_at_centre_barrier_at_rb() {
        let (barrier, r_b) = (5.0, 2.0);
        assert!((pocket_energy(0.0, barrier, r_b) - 0.0).abs() < 1e-12);
        assert!((pocket_energy(r_b, barrier, r_b) - barrier).abs() < 1e-12);
        // Strictly increasing from centre to bottleneck.
        assert!(pocket_energy(1.0, barrier, r_b) > pocket_energy(0.5, barrier, r_b));
    }

    #[test]
    fn binding_free_energy_deepens_with_well_and_matches_empty_limit() {
        use std::f64::consts::PI;
        let (r_b, kt, v0, n) = (2.0, 1.0, 1.0, 4000);
        // empty well (depth 0): dG = -kT ln(V_b / v0), V_b = 4/3 pi r_b^3
        let vb = 4.0 / 3.0 * PI * r_b * r_b * r_b;
        let g0 = binding_free_energy(r_b, 0.0, kt, v0, n);
        assert!(
            (g0 - (-kt * (vb / v0).ln())).abs() < 1e-3,
            "empty-well dG should be -kT ln(V_b/v0): {g0}"
        );
        // deeper well -> stronger (more negative) binding, monotonically
        let depths = [0.0, 1.0, 2.0, 4.0, 8.0];
        let gs: Vec<f64> = depths
            .iter()
            .map(|&e| binding_free_energy(r_b, e, kt, v0, n))
            .collect();
        for w in gs.windows(2) {
            assert!(w[1] < w[0], "dG must decrease with well depth: {:?}", gs);
        }
        // deep-well limit: dG ~ -well_depth + const
        let deep = binding_free_energy(r_b, 12.0, kt, v0, n);
        assert!(
            deep < -10.0,
            "deep well should give strong binding, got {deep}"
        );
    }

    #[test]
    fn pocket_force_matches_negative_gradient_and_is_restoring() {
        let (barrier, r_b) = (5.0, 2.0);
        let r = 1.0; // inside the bottleneck
        let h = 1e-6;
        let dudr =
            (pocket_energy(r + h, barrier, r_b) - pocket_energy(r - h, barrier, r_b)) / (2.0 * h);
        let f = pocket_force(Vec3::new(r, 0.0, 0.0), barrier, r_b);
        assert!(
            (f.x - (-dudr)).abs() < 1e-4,
            "F_x should equal -dU/dr: {} vs {}",
            f.x,
            -dudr
        );
        assert!(
            f.x < 0.0,
            "pocket force should be inward (restoring), got {}",
            f.x
        );
    }

    #[test]
    fn pocket_force_zero_at_centre_and_bottleneck() {
        let (barrier, r_b) = (5.0, 2.0);
        assert_eq!(pocket_force(Vec3::ZERO, barrier, r_b), Vec3::ZERO);
        let at_rb = pocket_force(Vec3::new(r_b, 0.0, 0.0), barrier, r_b);
        assert!(
            at_rb.x.abs() < 1e-9,
            "force at bottleneck top should vanish, got {}",
            at_rb.x
        );
    }

    #[test]
    fn yukawa_force_matches_negative_gradient() {
        let (qi, qj, k_e, kappa, cutoff) = (1.0, 1.0, 2.0, 0.5, 20.0);
        let r = 1.7;
        let h = 1e-6;
        let dudr = (yukawa_energy(r + h, qi, qj, k_e, kappa, cutoff)
            - yukawa_energy(r - h, qi, qj, k_e, kappa, cutoff))
            / (2.0 * h);
        let f = yukawa_pair_force(Vec3::new(r, 0.0, 0.0), qi, qj, k_e, kappa, cutoff);
        assert!(
            (f.x - (-dudr)).abs() < 1e-5,
            "F_x={} vs -dU/dr={}",
            f.x,
            -dudr
        );
    }

    #[test]
    fn yukawa_like_charges_repel_unlike_attract() {
        let v = Vec3::new(2.0, 0.0, 0.0);
        let rep = yukawa_pair_force(v, 1.0, 1.0, 1.0, 0.3, 20.0);
        let att = yukawa_pair_force(v, 1.0, -1.0, 1.0, 0.3, 20.0);
        assert!(rep.x > 0.0, "like charges repel (+x)");
        assert!(att.x < 0.0, "unlike charges attract (-x)");
    }

    #[test]
    fn yukawa_screening_shortens_range() {
        // Stronger screening (larger kappa) gives a weaker force at fixed r.
        let v = Vec3::new(3.0, 0.0, 0.0);
        let weak = yukawa_pair_force(v, 1.0, 1.0, 1.0, 0.1, 50.0).x;
        let strong = yukawa_pair_force(v, 1.0, 1.0, 1.0, 1.0, 50.0).x;
        assert!(
            strong < weak,
            "more screening -> weaker force: {strong} vs {weak}"
        );
    }
}
