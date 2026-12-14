# Comparing Γ-point TDDFT absorption spectra of periodic silicon

GradSCF and PySCF each performed independent SCF, TDDFT, and velocity-gauge oscillator-strength calculations. The same unit-area Gaussian broadening was applied to both sets of raw oscillator strengths, without rescaling by peak height or electron count.

## Definitions and scope

- Silicon in the diamond structure with a two-atom primitive cell, a conventional lattice constant of 5.43 Å, and Γ-point sampling.
- PBE / GTH-SZV / GTH-PBE with a 41³ FFT grid and Ewald precision=1e-10.
- Full TDDFT for all 16 singlet excitations in the current basis, with an SCF energy threshold of 1e-11 Ha and a response threshold of 1e-8.
- The velocity operator p - i[r,V_NL] includes the GTH nonlocal correction. The implementation differentiates the nonlocal projector with respect to a uniform reciprocal-space shift at fixed AO Fourier coefficients. PySCF's analytic matrix provides an independent check.
- f = 2/(3 omega) * sum_xyz |v_transition|², with omega in Hartree. Normalize the restricted X/Y amplitudes to unit symplectic norm before including the sqrt(2) spin factor.
- Gaussian FWHM=0.30 eV. The spectrum S(E) gives oscillator strength per primitive cell per eV. Its integral equals the total oscillator strength.
- The spectrum refers to the periodic primitive cell at Γ. The comparison excludes bulk k-point integration, the macroscopic absorption coefficient, the dielectric function, and convergence tests for basis size or k-point sampling.

## Verified results

- The maximum excitation energy error was 6.96009386e-11 eV.
- The maximum error in summed oscillator strength per degenerate group was 1.57260871e-10.
- The maximum absolute spectral difference was 1.19656676e-08 eV^-1.
- The ratio max|S_GradSCF-S_PySCF| / max(S_PySCF) was 2.09657179e-10.
- Total oscillator strengths were 22.880200218538 for GradSCF and 22.880200218694 for PySCF. Numerical integration of each discrete spectrum reproduced its corresponding total.
- The total energy difference was 4.12381240e-12 Ha.

Individual eigenvectors can rotate freely within a degenerate subspace. The comparison therefore uses oscillator strengths summed over levels grouped with a tolerance of 1e-5 eV. All raw per-state data are retained.

| Group energy / eV | Degeneracy | GradSCF total f | PySCF total f |
|---:|---:|---:|---:|
| 2.60306181 | 3 | 1.647672193e-25 | 9.071371597e-21 |
| 2.84851721 | 3 | 18.22555949 | 18.22555949 |
| 3.58360332 | 2 | 7.739328133e-27 | 9.056485497e-21 |
| 4.35802604 | 3 | 4.617197701 | 4.617197701 |
| 4.84972526 | 1 | 2.967983703e-26 | 1.713122619e-23 |
| 16.62644543 | 3 | 0.03744302428 | 0.03744302428 |
| 18.11576447 | 1 | 7.171855309e-29 | 1.667328766e-27 |

The lowest Γ-point group at 2.6031 eV is dark. Bright groups occur at 2.8485, 4.3580, and 16.6264 eV. The inset enlarges the weak high-energy peak and preserves the physical units of the vertical axis.

## Validation and reproduction

- Remote operator and normalization tests recorded 2 passed in 7.03 s. The operator check included a nonzero nonlocal pseudopotential correction and verified Hermiticity.
- Local tests recorded 1 passed and 1 skipped. Local PySCF 2.9 lacks the new periodic oscillator-strength API. The reference used remote PySCF 2.13.
- The full comparison passed in 216.22 s on the remote c20 CPU with affinity 0–3, OMP/MKL/OPENBLAS thread counts set to 1, and float64/complex128 precision. See metadata.json for software versions and exact source hashes.
- The remote test source hashes matched the current workspace, and the PNG passed visual inspection. No full-suite or GPU regressions were run.

```sh
PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python tests/comparisons/compare_periodic_absorption.py --output artifacts/absorption-20260913
python tests/comparisons/plot_periodic_absorption.py artifacts/absorption-20260913
```

The new interfaces are td.oscillator_strength(gauge="velocity"), td.transition_velocity_dipole(), and pbc.optics.broaden_spectrum(...). The oscillator-strength interface currently accepts only restricted Γ-point references. It explicitly rejects invalid, stale, or unconverged responses.
GradSCF returns the physical complex transition velocity. The corresponding PySCF function follows an imaginary-part convention. The comparison uses oscillator strengths and degenerate-group totals, which are independent of the overall eigenvector phase.

## Files

- absorption_comparison.png/pdf/svg shows broadened spectra, grouped oscillator-strength sticks, and errors, with an inset for the weak high-energy peak.
- spectrum.csv / spectrum.npz contain the full spectral grid and arrays.
- transitions.csv contains energies and oscillator strengths for all 16 states. Interpret degenerate states using the groups in summary.json.
- optics-tests.log and comparison.log contain the actual run logs.

See the [PySCF periodic velocity-gauge implementation](https://pyscf.org/_modules/pyscf/pbc/tdscf/rhf.html). PySCF also limits the interpretation of periodic oscillator strengths. The results here do not represent a macroscopic absorption coefficient.

The remote calculation used isolated sources in /tmp/gradscf-absorption-20260913. The production code made no PySCF calls. No commit or push occurred.
