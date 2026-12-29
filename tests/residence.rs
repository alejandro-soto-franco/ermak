use ermak::{
    kinetics::{
        EscapeObservation, escape_observations, escape_times, log_radial_mfpt, summarize_residence,
    },
    potential::binding_free_energy,
};

#[test]
fn final_step_event_and_censoring_are_distinct() {
    let stationary = escape_observations(3., 1., 0., 0.5, 1, 128, 7).unwrap();
    assert!(stationary.iter().all(|o| !o.escaped && o.steps == 1));
    let fast = escape_observations(0., 1e-9, 1., 0.5, 1, 128, 7).unwrap();
    assert!(fast.iter().all(|o| o.escaped && o.steps == 1));
    let a = summarize_residence(&stationary, 1, 0.5).unwrap();
    let b = summarize_residence(&fast, 1, 0.5).unwrap();
    assert_eq!(a.restricted_mean, b.restricted_mean);
    assert_eq!((a.escaped, a.censored), (0, 128));
    assert_eq!((b.escaped, b.censored), (128, 0));
}
#[test]
fn marked_sample_reproduces_legacy_capped_times() {
    let sample = escape_observations(2., 1., 1., 0.01, 100, 512, 119).unwrap();
    let legacy = escape_times(2., 1., 1., 0.01, 100, 512, 119);
    assert!(
        sample
            .iter()
            .zip(&legacy)
            .all(|(o, t)| o.steps as f64 * 0.01 == *t)
    );
    let summary = summarize_residence(&sample, 100, 0.01).unwrap();
    assert_eq!(summary.escaped + summary.censored, 512);
    assert!(summary.censored > 0 && summary.escaped > 0);
    let average = legacy.iter().sum::<f64>() / legacy.len() as f64;
    assert!((average - summary.restricted_mean).abs() < 1e-12);
}
#[test]
fn invalid_samples_and_parameters_are_rejected() {
    assert!(escape_observations(0., 1., 1., 0., 10, 10, 0).is_err());
    assert!(escape_observations(0., 1., -1., 1., 10, 10, 0).is_err());
    assert!(escape_observations(0., 1., 1., 1., 10, 0, 0).is_err());
    assert!(escape_observations(0., 1., 1., 1., 10, usize::MAX, 0).is_err());
    assert!(
        summarize_residence(
            &[EscapeObservation {
                steps: 2,
                escaped: false
            }],
            3,
            0.1
        )
        .is_err()
    );
}
#[test]
fn free_radial_mfpt_and_monotone_barrier() {
    assert!((log_radial_mfpt(0., 2., 0.5, 100).unwrap().exp() - 4. / 3.).abs() < 1e-14);
    let mut last = f64::NEG_INFINITY;
    for b in [0., 1., 4., 12., 100., 1000.] {
        let v = log_radial_mfpt(b, 2., 0.5, 8000).unwrap();
        assert!(v.is_finite() && v > last);
        last = v;
    }
    // Endpoint Laplace asymptotics: inner Gaussian moment B^-3/2,
    // outer boundary Gaussian B^-1/2, giving pi/(72 B^2) exp(B).
    let b = 1000.0_f64;
    let asymptotic = b - 2.0 * b.ln() + (std::f64::consts::PI / 9.0).ln();
    assert!(
        (last - asymptotic).abs() < 0.15,
        "log T {last}, asymptotic {asymptotic}"
    );
}
#[test]
fn deep_binding_energy_is_finite_and_scales_with_volume() {
    let g = binding_free_energy(1., 1000., 1., 1., 10000);
    assert!(g.is_finite() && g > -1000. && g < -980.);
    let scaled = binding_free_energy(2., 1000., 1., 1., 10000);
    assert!((scaled - g + 8f64.ln()).abs() < 1e-11);
    let huge = binding_free_energy(1e110, 0., 1., 1., 1000);
    assert!(huge.is_finite());
}
