# BODIPY · evGW–BSE transition dipole derivatives

The [example](../../../examples/bse/bodipy_ht.py) projects the Cartesian Jacobian of the first bright singlet transition dipole onto the ground-state vibrations of neutral BODIPY (C₉H₇BF₂N₂). From the repository root, run the following with NumPy and JAX.

```sh
JAX_PLATFORMS=cpu python examples/bse/bodipy_ht.py
```

The default run reads the archived evGW–BSE Jacobian and performs the contraction in float64. For each mode, the strength is the squared norm of the three Cartesian dipole changes under that mode's zero-point displacement. The sum over 57 modes is 0.03515225 (e a₀)². Mode 44 at 1410.64 cm⁻¹ contributes 0.00905141 (e a₀)², or 25.75%. The figure shows unit-area Lorentzians with a half width at half maximum of 15 cm⁻¹. The percentage uses unbroadened weights. These are linear Herzberg–Teller contributions, excluding Franck–Condon factors and thermal populations.

## Recompute on a GPU

The [current source build](../../../INSTALL.md#nvidia-gpu-installation-on-linux) with the matching CUDA plugin and JAX-XC is required for the electronic calculation. The evGW pole solver postdates the 1.0.0 release. Run in a fresh process.

```sh
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false python examples/bse/bodipy_ht.py --recompute
```

The driver rebuilds the integrals and grid, reconverges the B3LYP reference and the saved evGW branch, solves the full singlet BSE, and differentiates the S₀ → S₁ dipole. Both paths use the same saved geometry and ground-state modes. The driver uses implementation-level interfaces for the staged adjoints.

| Setting | Value |
| --- | --- |
| Ground state | B3LYP, spherical def2-SVP, grid level 3, def2-universal-jkfit |
| evGW | Analytic poles, η = 0.001 Ha, all 49 occupied and 182 virtual orbitals |
| BSE | Davidson, six singlets, 8,918 transitions, tolerance 10⁻⁸ Ha |
| Archived S₁ | 2.887681 eV, oscillator strength 0.433307 |
| Checks | Maximum QP residual 9.08 × 10⁻¹² Ha, maximum relative GW adjoint residual 1.61 × 10⁻¹² |

The archive comes from the calculations used in the NCTCC 2026 poster. The original staged calculation used JAX 0.10.0 in double precision on a 32 GB V100. It used the integrated evGW solution (branch B) of the development code merged in [PR #80](https://github.com/STOKES-DOT/GradSCF/pull/80). Other stationary solutions exist. The derivatives are local to branch B. Four local renormalization factors Z exceed one (maximum 2.2355), so interpreting them as spectral probabilities would be misleading. Mode signs and the electronic phase can flip without changing the reported strengths.

## Data

`response.npz` contains the following arrays, loadable with `numpy.load(..., allow_pickle=False)`.

| Keys | Meaning |
| --- | --- |
| `elements`, `coords_bohr` | 21 atom symbols and equilibrium Cartesian positions in bohr |
| `cm`, `dR` | Wavenumbers in cm⁻¹ and 57 zero-point displacements in bohr, indexed by mode, atom and Cartesian axis |
| `jacobian` | Dipole derivative in atomic units, indexed by dipole component, atom and displacement axis |
| `mu`, `omega`, `f` | Transition dipole in e a₀, excitation energy in Ha and dimensionless oscillator strength |
| `occupied`, `initial_qp` | Doubly occupied spatial orbitals for the starting density and the full evGW energy seed in Ha |
