# Band structure comparison for silicon and diamond

GradSCF and PySCF each completed an independent self-consistent calculation and then evaluated the band path non-self-consistently with their respective converged densities. Both plots use the PySCF valence band maximum along the sampled path as the energy zero. The errors come directly from the original energies in Hartree.

## Computational settings

- Both systems use two-atom primitive cells in the diamond structure. The conventional lattice constants are 5.430 Å for Si and 3.567 Å for C.
- Both implementations use the same PBE functional, GTH-SZV basis, and GTH-PBE pseudopotential.
- The self-consistent k-point mesh is 2×2×2, the FFT grid is 41³, and the Ewald precision is 1e-10.
- SCF uses an energy threshold of 1e-11 Ha, a GradSCF density threshold of 1e-9, an orbital gradient threshold of 1e-7, and a maximum of 150 iterations.
- The Γ–X–W–K–Γ–L path has 12 intervals per segment and 61 points in total. The comparison covers all 8 spatial bands at every point.
- In conventional Cartesian reciprocal-space coordinates in units of 2π/a, the path uses Γ=(0,0,0), X=(0,1,0), W=(0.5,1,0), K=(0.75,0.75,0), and L=(0.5,0.5,0.5).
- Runs used the remote c20 CPU with affinity 0–3, OMP/MKL/OPENBLAS thread counts set to 1, and float64/complex128 precision. See metadata.json for complete software versions and source hashes.

## Numerical results

| System | GradSCF path gap / eV | PySCF path gap / eV | Maximum band difference / eV | RMS band difference / eV | Total energy difference / Ha |
|---|---:|---:|---:|---:|---:|
| silicon | 2.0625090804 | 2.0625090803 | 8.4493e-11 | 1.6698e-11 | 4.4054e-13 |
| diamond | 6.1503262056 | 6.1503262056 | 1.4311e-10 | 2.8018e-11 | 2.5580e-13 |

Both systems passed the predefined thresholds for the maximum band difference (<1e-3 eV) and total energy difference (<1e-6 Ha) by a wide margin.
**These gaps reflect a minimal basis, a coarse SCF k-point mesh, and finite path sampling. Basis and k-mesh convergence remain untested. These values should not be used as converged predictions of material band gaps.**

## Plots and data

- band_comparison.png overlays the bands and magnifies the errors for each band.
- band_comparison.pdf / band_comparison.svg provide vector versions.
- silicon/bands.csv and diamond/bands.csv contain raw energies and differences for each point and band.
- In each directory, bands.npz contains the complete arrays and summary.json lists system-specific metrics and timings by stage.
- band-tests.log records 2 passed remote band-interface tests. comparison.log contains the calculation log.

Straight lines connect the actual sampled points without fitting or smoothing. The error panels use neV (1e-9 eV). A visual check of the PNG confirmed that labels do not obscure the curves.

## Execution and limitations

The new mf.get_bands(kpts, chunk_size=4) interface supports pure LDA/GGA. It holds the SCF density fixed and avoids rerunning SCF along the path. Exchange evaluation along arbitrary paths for HF and hybrid functionals remains unimplemented.
Remote interface regressions recorded 2 passed. Local basic regressions recorded 2 passed and 1 skipped because jax_xc was unavailable. Neither the full test suite nor GPU validation was run.

```sh
PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python tests/comparisons/compare_periodic_bands.py --output artifacts/bands-20260913
python tests/comparisons/plot_periodic_bands.py artifacts/bands-20260913
```

Both programs evaluated the path with chunk_size=4. The timings include JAX compilation and each program's construction of the potential in chunks. These measurements do not establish a general performance ranking.

| System | GradSCF SCF / s | PySCF SCF / s | GradSCF path / s | PySCF path / s |
|---|---:|---:|---:|---:|
| silicon | 15.86 | 100.74 | 18.27 | 286.02 |
| diamond | 5.41 | 124.94 | 14.68 | 313.96 |

The remote calculations ran in the isolated directory /tmp/gradscf-bands-20260913, leaving the remote production sources unchanged. No commit or push occurred.

See the [PySCF band structure documentation](https://pyscf.org/user/pbc/scf.html#band-structure-calculations).
