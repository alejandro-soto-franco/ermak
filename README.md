# ermak

[![Paper · PDF](https://img.shields.io/badge/Paper-PDF-ad493a?style=flat-square)](https://raw.githubusercontent.com/alejandro-soto-franco/ermak/main/docs/ermak-preprint.pdf) ![Rust · Brownian dynamics](https://img.shields.io/badge/Rust-Brownian%20dynamics-26675f?style=flat-square)

How long does a ligand take to find a binding site, and how long does it stay there? Ermak simulates both times with the Ermak–McCammon propagator. The model treats particles as spheres in an implicit solvent. The Python package exposes the same Rust integrator.

[Python package](#python-package) · [Validation](#validation) · [Binding thermodynamics](#binding-thermodynamics)

<img src="docs/readme/example.png" alt="In free diffusion the mean square displacement in three dimensions is three times the single-axis value." width="610">

Analytical reference for the diffusion tests. The solid line sums all three coordinates. The dashed line shows one coordinate. Both use the same reference length $\ell$. [Figure source](docs/readme/example.tex)

## Python package

```
pip install ermak
```

The engine ships as an abi3 wheel (no CUDA toolchain required; the GPU path is
opt-in). The module exposes the crowding, kinetics, and thermodynamics entry
points:

```python
import ermak

# configurational binding free energy from the pocket well (kT set via `kt`)
dG = ermak.binding_free_energy(r_b=1.0, well_depth=8.0, kt=0.593)
```

Available: `crowded_diffusion_deff` (and `crowded_diffusion_deff_gpu`),
`free_diffusion_deff`, `mean_residence_time`, `tauramd_egress_time`,
`escape_path`, `binding_free_energy`, `volume_fraction`, `cubic_lattice`,
`Forest`, `gpu_available`, `r2_score`.

## Tracer diffusion under crowding

A Brownian tracer diffusing among fixed crowder spheres (excluded volume via a
Weeks-Chandler-Andersen potential) in a periodic box. As the crowder volume
fraction grows, the effective diffusion coefficient falls towards zero, the
qualitative result of Dey et al. 2022 on crowder-slowed small-molecule
diffusion, with a percolation-like arrest as the obstacle matrix closes the
channels.

<img src="docs/readme/crowding.png" width="610" alt="The diffusion ratio decreases from 1 to 0.00263 across six volume fractions.">

Six simulated volume fractions from the crowding sweep. The reference value is the run without crowders. [Figure source](docs/readme/crowding.tex)

```
cargo run --release --example crowding_sweep > crowding.csv
python scripts/plot_crowding.py crowding.csv
```

## Validation

The tests compare the simulations with these reference values and trends.

| Limit | Check | Module |
| --- | --- | --- |
| Free diffusion | `MSD = 6 D_0 t`; estimated `D_eff` equals `D_0` | `diffusion` |
| Fluctuation-dissipation | random step variance is `2 D dt` per axis | `rng` |
| Force consistency | WCA `force == -grad energy` (central difference) | `potential` |
| Crowding | `D_eff` decreases monotonically with volume fraction | `crowding` |
| Residence time | grows with the bottleneck barrier (Kramers/Arrhenius) | `kinetics` |
| tauRAMD | accelerated egress times rank the true residence times | `kinetics` |
| Binding free energy | a deeper well lowers `dG`; the empty well matches the ideal baseline | `potential` |

```
cargo test
```

## Dissociation kinetics and tauRAMD

A ligand sits in a buried pocket and must cross a bottleneck barrier to escape,
the coarse-grained setting of ligand unbinding from buried sites such as
T4 lysozyme and inhibitor dissociation through enzyme bottlenecks. Raising the
barrier is a proxy for a slower-dissociating ligand series. Plain Brownian
dynamics gives the true residence time (`1/k_off`), which climbs with the
barrier as Kramers predicts; **tauRAMD** (Kokh et al. 2018) adds a reoriented
random-acceleration force that drives escape fast, and its egress times *rank*
the true residence times, the property that makes it a practical predictor of
relative `k_off`.

<img src="docs/readme/residence.png" width="610" alt="Residence times rise from 0.84 to 3.53. Accelerated egress times rise from 0.70 to 2.05.">

The accelerated simulation preserves the rank order of all five barriers. The absolute times differ. [Time against time](docs/escape_tauramd.png) · [Figure source](docs/readme/residence.tex)

```
cargo run --release --example ligand_escape > escape.csv
python scripts/plot_escape.py escape.csv
```

On a real congeneric series the same parameter-free model holds up: it ranks the
residence times of 94 HSP90 inhibitors about as well as atomistic tauRAMD, in
seconds against hours.

<img src="docs/hsp90_compare.png" alt="Ranking 94 HSP90 inhibitors against atomistic tauRAMD" width="610">

The recorded escape trajectories also expose the egress routes: a ligand leaves a
buried pocket through several distinct channels, not a single tunnel.

<img src="docs/pathways.png" alt="Egress pathways from a buried pocket" width="610">

A random-forest layer learns `k_off` directly from system descriptors, a step
towards screening a series without running every trajectory.

<img src="docs/koff_parity.png" alt="Random-forest k_off prediction against held-out truth" width="610">

## Binding thermodynamics

The same pocket also sets the *depth* of binding. Given a well of depth `epsilon`
over the bottleneck radius `r_b`, `binding_free_energy` evaluates the
configurational Boltzmann integral

```
dG = -kT ln( (1/V0) integral exp(-U_well(r)/kT) 4 pi r^2 dr )
```

so a deeper or wider well binds more tightly (more negative `dG`), and a
vanishing well returns the ideal reference. This is the thermodynamic companion
to the `1/k_off` kinetics above: from one pocket, both how fast a ligand leaves
and how tightly it binds.

<img src="docs/binding_free_energy.png" alt="Binding free energy from the pocket well" width="610">

```
cargo run --release --example binding_free_energy > binding.csv
python scripts/plot_binding.py binding.csv
```

Set the well depth from a two-term surface model (hydrophobic burial minus polar
desolvation) and read it through this integral, and ermak predicts the held-out
binding free energies of a benzene-derivative series to about 0.26 kcal/mol, well
ahead of a size-only baseline.

<img src="docs/thermo.png" alt="Held-out binding free energies, surface model vs size only" width="610">

## Coarse-grained pocket model

In the barrier-and-bottleneck
limit the atomistic potential of mean force collapses onto exactly the two
numbers ermak keeps, the barrier height and the bottleneck radius; microscopic
shape and roughness fall into a prefactor. The coarse pocket therefore reproduces the
atomistic rate to within a few percent.

<img src="docs/reduction.png" alt="The pocket reduction: coarse rate vs the atomistic limit" width="610">

## Design

- `integrator` : the Ermak-McCammon step as a pure, reproducible function
  (`r' = r + (D / kB T) F dt + R`); the caller supplies the random kick.
- `potential`  : `Wca` excluded volume and a buried-pocket barrier
  (`force == -grad energy`, tested), plus the binding free energy from the
  pocket well (the configurational integral above).
- `rng`        : Gaussian Brownian displacements, `R ~ N(0, 2 D dt)` per axis.
- `diffusion`  : free-tracer `D_eff` from the ensemble MSD (the `D_0` baseline).
- `crowding`   : tracer among fixed crowders, periodic minimum image, `D_eff(phi)`.
- `kinetics`   : pocket residence time (`1/k_off`) and the tauRAMD egress protocol.

Replicas are independent and independently seeded. Ensembles are
therefore embarrassingly parallel (`rayon`) and reproducible for a fixed seed.

Reduced Lennard-Jones units throughout (`kB T = 1`, `sigma = 1`, bare `D_0 = 1`).

## GPU backend (feature `gpu`)

Each CUDA thread advances one walker. Tests compare the effective diffusion coefficient with the CPU estimate in free space and among crowders. Both comparisons use a statistical tolerance.

<img src="docs/gpu_parity.png" alt="GPU reproduces the CPU reference within tolerance" width="610">

Three limits control GPU memory use.

- in-process cap: a request over the cap returns an error and allocates nothing
  (`ERMAK_MAX_BYTES`); the ensemble streams in bounded batches, and
  peak footprint is set by the batch size, not the walker count;
- device cap: a GPU batch is sized to a fraction of *free* VRAM (queried
  from `nvidia-smi`) and never claims the whole device;
- OS backstop: `scripts/run-bounded.sh` runs any build or simulation in a
  systemd memory scope (`MemoryMax`/`MemorySwapMax`) that SIGKILLs a runaway
  process before it can exhaust system memory.

```
# build and validate the GPU backend under a 12 GiB hard cap
scripts/run-bounded.sh cargo test --features gpu -- --ignored gpu_
```

## Roadmap

1. **CPU engine + validation** (done): crowded-environment diffusion,
   analytical-limit tests.
2. **GPU backend + memory guardrails** (done): a feature-gated CUDA-driver-API
   propagator (one walker per thread) that reproduces the CPU reference, plus
   the in-process / device / OS memory guardrails above.
3. **Dissociation kinetics + thermodynamics** (done): residence time (Kramers
   limit), a tauRAMD egress protocol that ranks relative `k_off`, a random-forest
   `k_off` predictor from system descriptors, and the binding free energy from
   the pocket well. The association rate (Smoluchowski limit) is the remaining
   piece.

In phases one and two the crowders are fixed (a quenched obstacle matrix) and use
free-draining, isotropic diffusion; mobile crowders and hydrodynamic
interactions (Rotne-Prager-Yamakawa) are the planned extensions.

## License

Licensed under the Apache License, Version 2.0. See `LICENSE-APACHE`.

### Finite-horizon kinetics and deterministic reference (0.4)

A trajectory stopped at the simulation horizon has not necessarily escaped.
The older `mean_residence_time` API returns the mean of capped grid crossing
times; it should not be interpreted as unrestricted (1/k_off) when censoring
is substantial. The event-marked interface retains the distinction even when
an escape occurs exactly on the final step.

```python
import ermak
observations = ermak.escape_observations(
    barrier=4.0, r_b=1.0, d0=1.0, dt=0.01,
    max_steps=100, replicas=512, seed=7,
)  # (observed step count, escaped)
estimate = ermak.residence_summary(4.0, 1.0, 1.0, 0.01, 100, 512, 7)
# restricted_mean, horizon, escaped, censored
log_mean = ermak.log_radial_mfpt(4.0, 1.0, 1.0)
```

The last function computes the continuous radial backward-Kolmogorov
mean first-passage time in the same cubic pocket (absorbing mouth and
regular centre), in reduced units. Its log-domain nested quadrature
takes linear work and constant auxiliary memory. At zero barrier it
recovers exactly (r_b^2/(6D)). It is a numerical quadrature, not a
certified error estimate or a Brownian-bridge correction to a discrete
trajectory. The binding-free-energy integral also now uses log-domain
quadrature to avoid overflow for deep wells.

The release certificate compares independent quadrature in the
integral regime through barriers up to 1000, explicitly marks right
censoring, and verifies the finite-grid restricted mean independently.
The toy potential is not a calibrated molecular binding prediction.
