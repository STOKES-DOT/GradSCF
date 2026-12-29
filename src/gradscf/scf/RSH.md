# Fixed original omegaB97X-D molecular SCF

The molecular RKS/UKS full-ERI path recognizes the existing `wb97xd`,
`wb97x-d`, and `wb97x_d` preset aliases. Its fixed parameters are omega =
0.2 Bohr^-1, short-range HF fraction 0.222036, and long-range fraction 1.
This is the original functional with Chai-Head-Gordon dispersion, not D3/D4.

The shared energy/Fock algebra uses the ordinary Coulomb J and

    K_effective = 0.222036 K_full + 0.777964 K_long_range(omega=0.2).

The LibXC-compatible local channel is `hyb_gga_xc_wb97x_d`. That channel alone
contains neither exact exchange nor CHG dispersion and is not the complete
method. `parse_xc` remains a local/global-XC parser; complete-method dispatch is
owned by the internal `scf.rsh` helper and molecular SCF assembly.

For this local channel only, both SCF spin paths omit quadrature points whose
total density is at or below `config.density_floor` (default 1e-12 electrons
per Bohr^3). Inactive inputs are replaced by a regular dummy point before
evaluating the local XC expression, then their energy and potential are
masked consistently. The active local expression is unchanged. This is an
explicit numerical integration cutoff, with a nonsmooth boundary at the
threshold; it is not an assertion that the untruncated generated expression
has finite high-order derivatives at every density. Smaller cutoffs require
new derivative checks. Merely having finite energy/potential is insufficient.

On the fixed-density STO-3G/level-0 reference grids used here, the default
cutoff removes 45 water and 63 OH points, whose summed XC contributions are
9.61e-16 and 3.12e-15 Hartree, respectively. Refining to 1e-13 changes the
converged total energies by -4.26e-14 and 0 Hartree (floating-point resolution),
but the original expanded jax_xc expression retained 2 water and 3 OH points
with nonfinite local Hessians. Response validation uses the default 1e-12
threshold; energy insensitivity does not validate smaller-cutoff derivatives.

The private `dft.libxc_jax.wb97_local` kernel evaluates the same B97 expansion
as a Horner polynomial in the bounded variable `u = gamma*s^2/(1+gamma*s^2)`.
Its exchange and same/opposite-spin correlation follow Eqs. 6--7 and 11--26
of [Chai and Head-Gordon, JCP 128, 084106](https://doi.org/10.1063/1.2834918),
with the original omegaB97X-D factory coefficients. It preserves the PW92
parameter rounding (`fz20 = 1.709921`) and the LibXC short-range attenuation
branch/series. Exactly at `a = 1.35`, AD uses the selected series branch's
right derivative; it does not reproduce the upstream nested-clamp artifact
that gave zero there. The finite series is not forced to be infinitely smooth
across this existing approximation boundary. This algebraic factorization avoids the high density-reciprocal
powers in the generated expression; it neither raises the integration cutoff
nor replaces nonfinite derivatives. Before factorization, the default-cutoff
water reference grid still had 36 nonfinite third-derivative points at total
densities 1.22e-12 to 1.75e-10; OH had 40 at 1.16e-12 to 3.87e-10. Thus finite
Hessians alone were insufficient for the explicit orbital Newton trajectory,
whose derivatives also involve third local derivatives.

At total density about 1e-11, LibXC 7's expanded double-precision kernel also
loses accuracy in some small entries despite a finite result. The tail test
therefore checks a small Hessian element against the original expanded
expression evaluated with 80-digit mpmath arithmetic, while retaining the
full-kernel LibXC comparison at its numerical scale. The reproducible script
`tests/comparisons/wb97xd_tail_high_precision.py` records the jax_xc 0.0.9
source SHA256, the corrected three B97 coefficient vectors, and PW92 rounding.
Ordinary-density LibXC energy/potential/kernel checks retain their strict
elementwise tolerances.

## Operator storage and response

The molecular RKS and UKS adapters support full four-center ERIs, native
direct J/K and an explicit auxiliary fit. For range-separated RI-K, the
two independent auxiliary metrics correspond to the kernels

\[
v_0(r)=1/r,\qquad v_\omega(r)=\operatorname{erf}(\omega r)/r .
\]

Each table uses its own two-center metric and three-center vertices.
With short- and long-range exact exchange fractions `sr` and `lr`, the
Hartree term uses only the ordinary Coulomb fit. The exchange is

\[
K_{\mathrm{eff}}=s_r K_0+(l_r-s_r)K_\omega .
\]

This includes pure long-range exchange (`sr=0`) and screened short-range
exchange (`lr=0`). A negative long-range correction is intentional.
The low-level kernels accept `df_factors` and `df_factors_lr` as separate
real packed or dense tables. The `eri_lr` field belongs to the four-center
representation. On a prepared RI input `df_omega` identifies the range
in inverse bohr. The static response metadata stores `(omega, lr, sr)`.
Use a fresh auxiliary plan after changing the range.

```python
from gradscf import dft, gto, tdscf

mol = gto.M(atom="O 0 0 0; H 0 -.757 .587; H 0 .757 .587",
            unit="Angstrom", basis="sto-3g", cart=False)
mf = dft.RKS(mol, xc="cam-b3lyp", init_guess="hcore", grids_level=0,
             execution_device="cpu", integral_storage="packed")
mf.density_fit("weigend").run()
td = tdscf.TDDFT(mf, nstates=2, davidson_initial_guess_count=10,
                 response_kernel_options={"two_electron_mode": "df"})
result = td.kernel()
```

For a spin-polarized collinear reference, use `dft.UKS`. Both TDA and
full TDDFT use `auto` or `df` with a matching paired reference. The RI
response retains both exchange terms for each spin. The restricted packed
action can cache one occupied half transformation per exchange table
under the combined working-memory budget. The cache is local to the
response. `integral_cache="none"` forces recomputation. Ordered dense
factors keep their two orientations.

The GKS ground-state kernel also supports the paired fit. Generalized
spinor TD response, restricted triplets, RSH in open-shell ROKS, RI-J
with direct K in response, host-resident TD factors and independent
response fit overrides are outside this interface. The separate
[RIS and RISp drivers](../tdscf/README.md) fit the combined exchange
interaction before whitening. Fixed host tables
support hybrid RKS and UKS ground-state SCF.

The full four-center route needs `eri` and `eri_lr`. The direct route
uses the native provider. With either integral representation, a recipe
requiring dispersion also needs the geometry-only contribution. For
ωB97X-D the CHG implementation supports H/C/N/O/F. It shifts the total
energy and contributes no density kernel or vertical energy shift.

For a strict CUDA direct reference, a build with
`GradSCFLibintXJKRSHCUDA` can evaluate full J and the mixed exchange
in a [single quartet traversal](../integrals/_native/README.md#cuda-direct-jk).
The Coulomb term retains its full-range mask. For CAM-B3LYP the exchange
is `0.19 K(full) + 0.46 K(erf)` at a fixed range of 0.33 bohr⁻¹.
Use the [SCF progress interface](../io/README.md) for long restricted
calculations that need periodic density warm starts.

The numerical factor arrays are dynamic JAX inputs. The integral
implementation differentiates the metric and vertices at a fixed
range and resolved spectral cutoff. The general single-exchange neural
SCF adapter, orbital-optimization adapter and general reference export
have separate support boundaries. The dedicated TD and GW entry points
validate their own reference contracts. Explicit response derivatives
at fixed orbitals do not establish relaxed nuclear gradients.

See [native RI details](../integrals/_native/README.md) and the focused
tests in `tests/integrals/test_ri_range.py`, `tests/test_scf_rsh_ri.py`,
`tests/test_scf_rsh_ri_inputs.py` and `tests/test_*restricted_rsh_ri_response.py`.

Focused checks include `tests/test_wb97xd_local.py`,
`tests/test_wb97xd_stable_local.py`, `tests/test_wb97xd_scf.py`,
`tests/test_wb97xd_geometry.py`, and
`tests/test_wb97xd_tddft.py`, plus
`tests/integrals/test_native_long_range_eri.py`. The SCF reference compares
PySCF's electronic `wb97xd` result plus a separately evaluated original CHG
formula; bare PySCF `xc='wb97xd'` does not add that dispersion correction.
