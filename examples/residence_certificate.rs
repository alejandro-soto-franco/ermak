//! Manufactured, dimensionless finite-horizon observations.
use ermak::kinetics::{escape_observations, log_radial_mfpt, summarize_residence};
use ermak::potential::binding_free_energy;
fn main() {
    let dt = 1.0 / 64.0;
    for seed in 0..4u64 {
        for (scenario, (barrier, r_b, d0, max_steps)) in [
            (0., 0.4, 1., 1usize),
            (0., 0.4, 1., 64),
            (4., 1., 1., 64),
            (4., 1., 0., 64),
        ]
        .into_iter()
        .enumerate()
        {
            let sample = escape_observations(barrier, r_b, d0, dt, max_steps, 128, seed).unwrap();
            let summary = summarize_residence(&sample, max_steps, dt).unwrap();
            for (i, o) in sample.iter().enumerate() {
                println!(
                    "{seed},{scenario},{i},{max_steps},{},{},{},{},{:016x}",
                    o.steps,
                    usize::from(o.escaped),
                    summary.escaped,
                    summary.censored,
                    summary.restricted_mean.to_bits()
                );
            }
        }
    }
    // The quadrature outputs go to stderr to keep the integer sample CSV portable.
    for b in [0., 1., 4., 12., 50., 1000.] {
        let mfpt = log_radial_mfpt(b, 2., 0.5, 10000).unwrap();
        let g = binding_free_energy(1., b, 1., 1., 10000);
        eprintln!("quad,{b},{mfpt:.17e},{g:.17e}");
    }
}
