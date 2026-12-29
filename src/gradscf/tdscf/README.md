# Molecular TDDFT-ris and TDDFT-risp

Use these models for real, closed-shell singlet excitations. The SCF
calculation can use a different integral representation. The TD driver builds
its own minimal auxiliary basis and keeps all orbital gaps and Coulomb
transitions. Both models omit the explicit semilocal response kernel.

| Public module | Coulomb J | Exchange K | Hydrogen |
|---|---|---|---|
| `tdscf.ris` | s | s | s |
| `tdscf.risp` | s and three p functions | s | s |

Both expose `TDA` and `TDDFT`. The example uses Hartree for `td.e`, eV for
`td.e_ev` and dimensionless length-gauge oscillator strengths.

```python
import jax
jax.config.update("jax_enable_x64", True)
from gradscf import dft, gto, tdscf

mol = gto.M(atom="O 0 0 0; H 0 .757 .587; H 0 -.757 .587",
            unit="Angstrom", basis="def2-svp", cart=False)
mf = dft.RKS(mol, xc="pbe0", grids_level=3, init_guess="hcore",
             jk_backend="direct", direct_scf_tol=0.).run()

for driver in (tdscf.ris.TDA, tdscf.risp.TDDFT):
    td = driver(mf, nstates=3, davidson_tol=1e-9)
    td.kernel()
    if not td.converged:
        raise RuntimeError("Unconverged excitation spectrum")
    print(td.e_ev, td.oscillator_strength())
```

## Fit and execution controls

- `theta=0.2` sets the primitive exponent to theta divided by the squared
  atomic radius in bohr. The orbital basis remains unchanged.
- `exclude_hydrogen=False` includes H auxiliaries in both fits. Setting it
  to true removes only the auxiliary shells on H. At least one center must remain.
- `k_cutoff_ev=None` or zero retains all orbitals. A positive cutoff selects
  occupied i with ε(LUMO) − ε(i) ≤ cutoff and virtual a with
  ε(a) − ε(HOMO) ≤ cutoff. K acts only within the Cartesian product
  of those sets. The cutoff must cover the gap. This static choice follows
  [PySCF-forge](https://github.com/pyscf/pyscf-forge/blob/5eb2e8c61efe224cef3585d9e4a22da7077baab8/pyscf/tdscf/ris.py#L1276-L1298).
- `storage="auto"` uses the packed fit if the estimated preparation peak
  fits within half the available workspace. Otherwise it selects the native
  stream. Force either policy with `"packed"` or `"stream"`.
- `aux_chunk_size=256` limits the target auxiliary panel size. The streamed
  integrator rounds to complete shells, with at least one shell per panel.
  Smaller tiles trade more visits to the integrals for lower peak storage.
- For strict CUDA place `execution_device="gpu", strict_gpu=True` on the
  parent RKS and use supported native integrals. Only the numerical program
  is cached. The coordinates, orbitals and response factors stay live.
- For a range-separated hybrid, the exchange metric and three-center
  integrals use the same weighted interaction before whitening. The
  Coulomb fit uses the bare interaction. A pure functional skips K.

### Native streaming

```python
td = tdscf.risp.TDDFT(mf, nstates=3, storage="stream",
                     tda_gradient_mode="implicit_eigenvector")
td.kernel()
if td.converged:
    print(td.e_ev, td.oscillator_strength())
```

The Davidson solver still searches the complete occupied–virtual space.
For a raw three-center matrix $T_P$ and metric $M$, each auxiliary block
retains its original row indices. The J action first accumulates a vector of
auxiliary charges. A second pass contracts the globally solved charges back
to transitions. For K the code forms a strip of $T_P C_o$, applies the full
metric solve along $P$, and contracts a second raw panel against the strip.
An A-only action can contract both occupied legs before the metric solve.
The B action keeps the open AO leg. Every strip contributes to the result.

For $q$ auxiliaries, $n$ AOs, $b$ rows per panel and $k$ occupied columns
per strip, the main integral work arrays scale as
$O(q^2 + b n^2 + q n k)$. The complete metric, reference arrays, trial-vector
batches and Davidson space must still fit. A streamed solve can be slower
than a resident fit. The planner estimates working arrays, not measured
peak allocator use. Save the parent reference and regenerate live panels
when restarting. Only packed factors can be written to the array cache.

The native JAX scans checkpoint their panel computations. The metric,
shell centers and MO coefficients remain on the derivative path. Both
storage policies use the same global interaction and range separation.

## Derivatives and migration

For isolated-state amplitude or oscillator-strength derivatives set
`tda_gradient_mode="implicit_eigenvector"` for either driver. The default
is energy-only. For a degenerate group use the invariant subspace and
projector interfaces in [NAC](../tools/NAC.md). The full response-mode
connection is distinct from a many-electron wavefunction coupling.

For geometry derivatives use an untruncated exchange space. Supply
`tdscf.ris.TDA(mf)` or `tdscf.risp.TDDFT(mf)` to `nac.prepare` or
`dynamic.molecular`. For local full-response energy derivatives pass
`response_kernel_options=td.response_kernel_options` to
`gradscf_tools.tddft_response.TDDFTGeometry`. This adapter uses a stable,
converged real RHF/RKS reference, full or unscreened direct parent J/K,
and the original KS orbital response. CAM-B3LYP is the supported RSH
geometry case. Nuclear gradients move both the orbital and auxiliary
centers. Basis exponents, coefficients, theta and omega are fixed. Keep
the metric rank and the selected spectral window stable.

The lower-level `response_kernel_options` also accepts `ris_storage` and
`two_electron_mode="ris"` (s/s) and `"risp"` (sp/s). A standalone array
reference must already provide the response factors. For a common fit,
reuse the same physical factor. RSH and exchange-window requests require
the matching preparation metadata. Earlier `"ris"` inputs that relied on
a retained XC kernel should use `"df"` with explicit response factors.
For training, a frozen KS reference with fixed exchange does not acquire
an explicit semilocal neural kernel derivative under RIS. Differentiate
the parent SCF when that dependence is required.

## References

- [Zhou, Della Sala and Parker (2023)](https://doi.org/10.1021/acs.jpclett.2c03698) introduced the molecular minimal fits.
- [Zhou et al. (2026)](https://doi.org/10.1021/acs.jctc.6c00629) describe GPU evaluation and exchange truncation.
- [Pu et al. (2026)](https://doi.org/10.1021/acs.jctc.5c01960) discuss gradients and couplings.
- [GPU4PySCF](https://github.com/pyscf/gpu4pyscf/blob/b104d7d3520331da00bfe66427b4d21a8ddb6f75/gpu4pyscf/tdscf/ris.py#L1385-L1405) gives the singlet A+B and A−B convention.
