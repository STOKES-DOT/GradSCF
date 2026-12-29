# Public API

Import domain namespaces, then construct calculation objects:

```python
from gradscf import gto, scf, fci
from gradscf.model.neural_xc import training

mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='6-31g*')
mf = scf.RHF(mol).run()
e_fci = fci.FCI(mf, solver='dense').run().e_tot

data = [training.Sample(mf, energy=e_fci)]
# functional is an externally defined dft.Functional or a built-in model.
trainer = training.Trainer(functional, params=params)
trainer.mode = 'implicit'
trainer.loss = {'energy': {'mse': 1., 'mae': 1.}}
trainer.run(data, steps=100)
```

For a complete external-network example see
[the four-layer density-matrix MLP](examples/training/density_matrix_mlp.py).
`fixed_density`, `explicit`, and `implicit` retain their numerical definitions.

Molecular `gto.M` defaults to real spherical AOs (`cart=False`). Set
`cart=True` to use the Cartesian basis convention, including when supplying
Cartesian AO tensors or using legacy local HFX grid features. Local AO
screening on a basis with d or higher shells currently requires `cart=True`.
The molecular spherical XC grid supports s, p, d, f and g shells.

## Calculation records

Use [gradscf.io](src/gradscf/io/README.md) to capture SCF progress, post-HF
energy components, excitation diagnostics and derivatives. The
[LiH example](examples/io/post_hf.py) shows MP3 spin contributions and the
separate CCSD(T) correction. Install the `io` extra for HDF5 archives.
The [continuation example](examples/io/continuation.py) starts and resumes
CCSD and evGW0 in separate Python processes. A `progress_file` stores
unfinished numerical state for `resume`. A converged `restart` snapshot
supplies a new initial guess.

## Ownership and naming

The root exports domain namespaces. The previous 144 flat symbol exports
have been removed. Use the owning module instead of adding a second name for
the same implementation. The [migration table](API_MIGRATION.csv) lists every
removed root export and the additional facade relocations.

| Task | Public entry |
|---|---|
| Molecule | `gto.M(...)` |
| Ground state | `scf.RHF(mol)` / `scf.UHF(mol)` for HF; `dft.RKS(mol)` / `dft.UKS(mol)` for DFT |
| AO density | `mf.make_rdm1()` |
| Reusable AO/grid reference | `mf.to_reference()` |
| External XC architecture | `dft.Functional(inputs, apply, init_fn=...)` |
| Training data and optimization | `training.Sample(mf, ...)`, `training.Trainer(functional)` |
| Prediction | `trainer.predict(mf)` |
| Periodic spatial symmetry | `pbc.symmetry.space_group(cell)`, `pbc.symmetry.Operation.from_cell(cell, W, t)` |
| Excited states | `tdscf.TDA(mf)`, `tdscf.TDDFT(mf)` |
| Minimal auxiliary singlets | [`tdscf.ris` and `tdscf.risp`](src/gradscf/tdscf/README.md) with `TDA` or `TDDFT` |
| Nonadiabatic dynamics | `dynamic.trajectory(...)`, `dynamic.fssh(...)`, `dynamic.wavepacket(...)` |
| CI / CC / FCI | `ci.CIS(mf)`, `cc.CCSD(mf)`, `fci.FCI(mf)` |
| Moller–Plesset correlation | `mp.MP2(mf)`, `mp.MP3(mf)`, `mp.MP(mf, order=6)`; see [reference restrictions](src/gradscf/mp/README.md) |
| Configured workflow | `workflows.ExperimentPipeline(config)` |

Meaningful mathematical array APIs remain in their domains, including
Hamiltonians/RDMs, GW self energies, OFDFT functionals and shared solvers.
Their names are not shortened merely because they are long. Implementation
choices such as `with_jax` and chained construction steps do not belong in
ordinary calculation entry names.

Four forwarding files (`dft.rks`, `dft.uks`, `dft.roks`, `dft.gks`) are removed;
import their classes through `dft` and advanced array kernels through `scf`.
The six workflow `_from_spec` / `_from_molecule_spec` forwarding functions are
removed. Their base functions already accept the same keyword inputs. Two
preset implementations use `water_experiment_config` and
`benzene_experiment_config`, without separate `strict_jax` aliases.
`tools.api` remains an explicit legacy workflow module: its helpers have
particular return and file-writing contracts, so they are not renamed to
ordinary molecule constructors.

`scf.RHF` fixes full exact exchange and zero semilocal XC while reusing the
RKS solver, integral backends, reference conversion and differentiation rules.
Its defaults match the existing `dft.RKS(mol, xc="hf")` object (including
`max_cycle=80`), not the separate low-level `RHFConfig` defaults. The generic
RKS HF configuration remains valid; examples use `scf.RHF` to identify the
physical reference explicitly. Use RKS for configurable XC.

## Molecular execution and storage

The high-level SCF objects expose an immutable `mf.execution_plan` snapshot.
Placement is per calculation. Changing it invalidates a previously solved
reference. Use an FP64 JAX installation and build the
[CUDA extensions](src/gradscf/integrals/_native/README.md#cuda-direct-jk)
for the GPU cases.

### Automatic selection for large molecules

The molecular RHF, UHF, ROHF, GHF, RKS, UKS, ROKS and GKS drivers choose
the default J/K representation from the number of contracted spatial AOs.
At 5,000 AOs or fewer the default remains `full`. Above 5,000 AOs it becomes
`direct`, avoiding storage of the four-index electron repulsion integrals.
Read `mf.jk_backend` to inspect the selection. The count uses the requested
Cartesian or real spherical basis before spin doubling.

Explicit J/K choices, including `.density_fit()`, take precedence. Device
placement, screening tolerances, XC, basis and orbital windows are unchanged.
With `direct_scf_tol=0` all quartets remain eligible. On large molecules
the automatic XC grid stays blockwise. Explicit grid blocks and memory
checks still apply. The [CUDA direct implementation](src/gradscf/integrals/_native/README.md#cuda-direct-jk)
also optimizes explicit direct calculations on large bases.

### Placement examples

```python
from gradscf import gto, scf, dft, mp

mol = gto.M(atom="O 0 0 0; H 0 -.757 .587; H 0 .757 .587", basis="def2-svp")
cpu = scf.RHF(mol, execution_device="cpu").direct_scf().run()
gpu = dft.RKS(mol, xc="b3lyp", execution_device="gpu", strict_gpu=True,
              jk_backend="direct", grids_level=1, max_gpu_memory=24000).run()
mixed = scf.RHF(mol, execution_device="hybrid", max_memory=64000,
                max_gpu_memory=24000, integral_storage="auto")
mixed.density_fit("def2-universal-jkfit").run()
post = mp.MP2(mixed, with_t2=False).run()
```

| Controls | Molecular integral evaluation | SCF computation |
|---|---|---|
| `execution_device="cpu"` | CPU | CPU. Set `JAX_PLATFORMS=cpu` before importing JAX for a CPU-only process. |
| `execution_device="gpu", strict_gpu=True` | JAX device one-electron moments, native CUDA direct Coulomb or explicit RI | GPU. Unsupported SCF integral routes raise. |
| `execution_device="hybrid"` | CPU libcint including direct shell contraction. Fixed explicit RI is generated and whitened on CPU. | GPU, including the XC grid and matrix contractions. Live RI geometry AD uses CPU integral products and a device-side differentiable metric solve. |
| Existing `"auto"` or `"gpu"` without strict mode | Preserve automatic routing and permitted CPU bridges | Follow the existing device preference. |

Strict routing covers molecular SCF integral evaluation, including s–g
Cartesian and real spherical functions. Choose direct J/K or specify an
auxiliary basis. Fixed positive range-separation parameters are supported
for direct J/K on a [range-aware CUDA build](src/gradscf/integrals/_native/README.md#cuda-direct-jk).
Direct RSH and explicit RI-J/direct-K are available where supported by
the SCF solver. Paired RI-K requires the separate range-aware two- and
three-center capability in the rebuilt native library. Older builds
report a missing capability in strict mode. Full ERI, the atomic UHF guess,
local HFX features and external functional callbacks are outside this contract.
The direct GPU path supports density and geometry response through second
order. Recent CUDA plugins also support [contracted direct basis
response](#contracted-direct-basis-response) to first order. The
[projected alternative](#fixed-exponent-coefficient-response) supports
coefficient HVPs at fixed exponents. Older strict CUDA kernels reject
unsupported basis transposes and signal nonzero dynamic basis tangents
with nonfinite values. Strict RI requires squared
Cholesky pivots above the configured threshold. A failed rank check raises
in eager evaluation or yields NaNs under JIT.

The scope is numerical integral placement. Python orchestration, basis and
grid templates, scalar checks and some downstream method-specific
preparation can still use the host. A strict SCF source does not certify an
arbitrary post-HF method as GPU-only. Native AO-to-MO requests inherit the
direct provider policy. Strict independent GW fitting requires an eligible
device fit. The host-whitened streamed GW option is unavailable in strict
mode.

Both memory controls use decimal MB. `max_memory` budgets host work.
`max_gpu_memory` budgets known device working arrays and defaults to
`max_memory` on explicit GPU or hybrid runs. The planner reserves space for
runtime work. Neither number limits driver, compilation or allocator RSS.
In explicit auxiliary RI, `integral_storage` controls the whitened factors.

- `"device"` keeps the full three-index array on the compute device.
- `"packed"` retains triangular AO pairs and expands bounded auxiliary
  tiles during contractions.
- `"host"` streams fixed packed factors from CPU memory for hybrid RHF/RKS,
  UHF/UKS and ROHF/ROKS. GHF/GKS require device-resident factors. RI-MP2 from
  RHF or UHF projects occupied–virtual factors in tiles. The complete Qov
  output (both spin channels for UHF) must fit on the compute device.
  General reference export, higher-order MP and moving-basis derivatives
  remain unsupported with host factors.
- `"auto"` checks the remaining workspace after SCF history, grid and
  direct-exchange reservations. Explicit GPU and hybrid plans prefer
  packed storage for RI-J when it fits and costs no more workspace than
  dense storage. RI-K favors dense factors for repeated contractions.
  If the estimated dense peak leaves less than one additional full
  factor table free for layout conversions or compiler work, the planner
  prefers packed factors when feasible. Host residency is considered only
  for eligible fixed hybrid inputs. Explicit storage choices are respected
  or rejected before construction when the estimate exceeds the budget.

CUDA metric whitening partitions large right-hand sides by AO-pair
columns. The device solve uses the transposed equation to avoid a full
table layout conversion. Exchange from a general density is also tiled
on CUDA, including the fallback for inconsistent orbital hints. Packed
Coulomb contractions operate on triangular pairs. The exchange step
expands only the current auxiliary panel. Resident J/K targets 256 MiB
per panel and host streaming targets 64 MiB, both capped at 64 rows.
These are workspace estimates. Device allocator, compiler and driver
memory can raise measured process peaks above the estimate.

Recent plugins expose `GradSCFRIExchangeCUDA` for the symmetric occupied
exchange contraction. Eligible FP64 panels use triangular AO tiles.
Small panels, general transition densities and older builds retain their
existing JAX paths. The same density response applies when using orbital
hints.

For repeated calculations with ample GPU memory, compare the explicit
`"device"` and `"packed"` options on the actual workflow. Their first
execution and steady-state timings can favor different layouts.

Hybrid fixed RI fits primitive integrals in auxiliary-shell panels to the
available host workspace. The complete metric and one packed factor table
must fit. A larger budget permits a single panel. Geometry AD keeps its
differentiable metric solve and full workspace check.

See [cross-device method and angular-momentum tests](tests/EXECUTION_MATRIX.md)
for the supported comparisons, independent references and run commands.

## Contracted direct basis response

The CUDA extension exporting `GradSCFLibintXJKBasisCUDA` supports JVPs and VJPs
of J and K with respect to the raw primitive exponents and contraction
coefficients. Use the existing plan and pass live operands inside the function.

```python
from dataclasses import replace
import jax
import jax.numpy as jnp
from gradscf import integrals

jax.config.update("jax_enable_x64", True)
top, p = integrals.prepare_basis("H 0 0 0; H 0 0 .74", "3-21g", cart=False)
plan = integrals.make_plan(top)
density = jnp.eye(top.nao, dtype=jnp.float64)

def interaction(exponents, coefficients):
    live = replace(p, exponents=exponents, coefficients=coefficients)
    j, k = plan.get_jk(live, density, integral_device="gpu")
    return .5 * jnp.vdot(density, j - .5*k)

energy, (da, dc) = jax.jit(jax.value_and_grad(interaction, (0, 1)))(
    p.exponents, p.coefficients)
```

This illustrates the integral response at fixed density. SCF response also
requires differentiating the one-electron terms and the SCF solution.
The supported Coulomb and fixed positive omega products use the same
quartet selection as the primal. At a screening boundary the selection
can change discontinuously. Mixed geometry/basis products remain CPU
operations. The contracted kernel does not provide pure basis Hessians.

## Fixed-exponent coefficient response

`IntegralPlan.projected_direct` evaluates J/K in a primitive basis and uses
JAX to project both the density and the output matrices. The transformation
contains the normalization of the raw contraction coefficients. Bind the
provider inside the differentiated function to keep this dependence live.

```python
from dataclasses import replace
import jax
import jax.numpy as jnp
from gradscf import integrals

jax.config.update("jax_enable_x64", True)
top, p = integrals.prepare_basis("H 0 0 0; H 0 0 .74", "3-21g", cart=False)
plan = integrals.make_plan(top)
density = jnp.eye(top.nao, dtype=jnp.float64)

def energy(coefficients):
    inputs = replace(p, coefficients=coefficients)
    direct = plan.projected_direct(inputs, integral_device="gpu")
    j, k = direct.get_jk(density, screening_threshold=0.)
    return .5 * jnp.vdot(density, j - .5*k)

value, d_coeff = jax.jit(jax.value_and_grad(energy))(p.coefficients)
```

The example holds the density fixed. Use `integral_device="cpu"` on a
CPU-only installation. GPU calls require the native CUDA direct extension.
The projected path stores primitive AO matrices and a contraction map.
Screening applies to primitive shells, so use zero cutoff for exact
comparisons with contracted J/K. Ordinary SCF and `plan.get_jk` retain
the contracted implementation.

## Standalone Coulomb potentials

`plan.evaluate("rinv", p, origin=origin, zeta=None, integral_device="gpu")`
evaluates a point potential at a three-vector origin in Bohr. A finite
positive static `zeta` in Bohr⁻² selects a Gaussian source. The CUDA
path covers s–g in Cartesian and real spherical representations, including
coordinate and origin derivatives. The single-origin default `"auto"`
follows the execution backend for supported shells. The Cartesian grid
helper `integrals.rinv_matrices` keeps its CPU default for existing local
HFX consumers. Pass `integral_device="gpu"` explicitly for tiled device
evaluation. Strict local HFX remains separate.

## Scalar ECP matrices

Use `plan.evaluate("ecp", p, ecps=potentials, integral_device="gpu")`
for the explicit JAX CUDA path. Supply an `AtomicECP` from
`gradscf.integrals.basis.ecp` or `None` per nucleus. The plan must already
carry effective nuclear charges and the caller must use the matching
electron count. Add the potential once to the one-electron Hamiltonian.

The CUDA evaluator supports Cartesian and real spherical orbital s–g
shells, local Gaussian radial powers 2, 4 and 6, and scalar projector
channels 0 through 4 with radial powers 0 through 6. Potential parameters
are static. AO centers, nuclear coordinates, orbital exponents and
contractions remain differentiable. Unresolved radial quadrature returns
nonfinite values. Check finiteness before use. `"cpu"` and `"auto"` keep
the libcint value path through f, using a host callback from CUDA. The
standalone matrix option does not automatically change SCF or NNAO inputs.

## Explicit molecular density fitting

```python
from gradscf import scf

mf = scf.RHF(mol, execution_device="gpu").density_fit("def2-universal-jkfit").run()
```

With the [optional CUDA build](src/gradscf/integrals/_native/README.md#cuda-auxiliary-ri),
explicit auxiliary fits in RHF/RKS, UHF/UKS, ROHF/ROKS and GHF/GKS can generate
two- and three-center Coulomb integrals on the GPU. Use
`.density_fit("def2-universal-jkfit", only_dfj=True)` for fitted J and
direct exact exchange. The metric rank decision and factorization stay
on the CPU for ordinary eager SCF without strict GPU mode. Set `execution_device="cpu"` to run
on the CPU.

For coordinate AD, `ri.evaluate_geometry(p, aux)` returns the raw metric
and packed 3c values. `ri.geometry_factors(p, aux)` propagates both
through a differentiable Cholesky solve. These are methods of
`integrals.make_auxiliary_plan(orbital, auxiliary)`. The SCF input
builders use the latter when coordinates are traced with analytic
geometry enabled. This requires full auxiliary rank and fixed primitive
parameters. The stateful SCF `.run()` and `.nuc_grad_method()` APIs
retain their existing restrictions. See the [RI derivative
contract](src/gradscf/integrals/_native/README.md#ri-coordinate-products).

For a selected pair of real MO spaces with live shell centers and
coefficients, use the projected integral interface.

```python
qov = ri.geometry_mo_factors(p, aux, c_occ, c_vir)
```

This returns whitened `(naux, nocc, nvir)` factors. Both orbital and
auxiliary centers must follow the geometry supplied by the caller.
Rebuild the [native extension](src/gradscf/integrals/_native/README.md#ri-coordinate-products)
for the new derivative kernels. The full-rank condition also applies here.

## Named MO blocks

```python
from gradscf import ao2mo

mo = ao2mo.MOIntegralProvider({"o": c_occ, "v": c_vir}, df_factors=factors)
qov, ovov = mo.request_many("Qov", "ovov")
```

Use metric-whitened AO factors for `df_factors`. A single `mo.request("Qov")`
returns one array. Use `request_many` to reuse work in a JAX trace.
Each provider belongs to one orbital frame. See the
[AO2MO guide](src/gradscf/ao2mo/README.md#named-integral-requests)
for supported representations and cache lifetimes.

## Restricted open-shell SCF

ROHF and high-spin ROKS use a common set of real spatial orbitals and
follow the [molecular J/K defaults](#automatic-selection-for-large-molecules).
Set `jk_backend="direct"` or call
`.direct_scf()` before running to use shell-direct J/K without storing
a full or packed AO ERI tensor. Calling `.density_fit(auxbasis)` selects
RI-JK. With `only_dfj=True`, the direct provider supplies the exact exchange
part of the chosen functional.

```python
from gradscf import dft, gto, scf

mol = gto.M(atom="Li 0 0 0; H 0 0 3", unit="Bohr", charge=1, spin=1, basis="sto-3g")
hf = scf.ROHF(mol, jk_backend="direct", direct_scf_workers=4).run()
ks = dft.ROKS(mol, xc="b3lyp", direct_scf_tol=1e-12).direct_scf().run()

plans = (
    dict(execution_device="cpu"),
    dict(execution_device="gpu", strict_gpu=True),
    dict(execution_device="hybrid"),
)
for plan in plans:  # The last two plans require a CUDA-capable installation.
    fitted = scf.ROHF(mol, integral_storage="packed", **plan).density_fit("weigend").run()
    split = dft.ROKS(mol, xc="b3lyp", **plan).density_fit("weigend", only_dfj=True).run()
```

The direct build uses the current spin densities in each iteration.
ROHF and global hybrids batch both spin blocks. Semilocal ROKS requests
only Coulomb for the total density. The screening threshold defaults to
zero. The low-level `run_rohf_from_integrals` and `run_roks_from_integrals`
interfaces accept real, whitened `df_factors` in dense or triangular pair
layout with `jk_backend="df"`. Supply `direct_basis` for RI-J/direct-K.
Post-SCF consumers that require a single integral representation reject
RI-J/direct-K. Restricted open-shell range-separated exchange and the
closed-shell excited-state response interface remain unsupported.

### How the molecular SCF paths compare

All eight facades share device, memory, fitting and convergence controls.
They prepare new numerical inputs for every fresh solve. For built-in
functionals the JIT program can be reused at the same shapes, topology and
static settings. Changes to integrals, geometry-dependent grid data, orbital
coefficients and initial densities flow through dynamic inputs.

| Family | Density and exchange | SCF update |
| --- | --- | --- |
| RHF / RKS | One spatial density, occupied-orbital exchange where eligible | Restricted Fock and one orbital frame |
| UHF / UKS | J from the spin sum, K for each spin | Two independent orbital frames |
| ROHF / ROKS | Same spin contractions as UHF / UKS, common coefficients and separate occupations | One Roothaan effective Fock with closed, open and virtual subspaces |
| GHF / GKS | Spin trace for J, all four complex spinor blocks for K | A Hermitian spinor problem of dimension twice the spatial AO count |

For RI exchange, GHF and global-hybrid GKS can project occupied spinors
when twice the electron count fits within the spatial AO dimension.
The SCF checks that the occupied spinors reproduce the trial density
before taking this path. Complex off-diagonal spin blocks are retained.
Damped or independent densities use the density contraction. Both routes
differentiate the physical density and RI factors.

HF omits grid XC. When the memory plan permits, real open-shell KS methods
reuse grid AOs within a solve. Restricted open-shell occupations can be
noncontiguous. The RI exchange contraction uses the density when an occupied
prefix would omit a nonzero occupation.

## Solved references

`mf.to_reference()` reuses the converged RHF/UHF or RKS/UKS solution and integral inputs,
completing missing grid/response data on demand. It does not rerun SCF.
`training.Sample(mf, ...)` and `trainer.predict(mf)` use this same conversion.
The shared eager adapter is `scf.as_reference`; post-HF MO Hamiltonians and
GW/BSE provenance retain their separate scientific contracts.

Unsolved, unconverged or stale SCF sources are rejected. After changing the
molecule, SCF settings or solved `mo_coeff` / `mo_occ` / `mo_energy`, rerun
`kernel()` before requesting a reference. Value fingerprints detect in-place
orbital edits as well as replacement arrays. A UKS device-only change reuses
the solved reference without rebuilding integrals or SCF.

`Sample` captures a prepared state at construction; later changes to the SCF
object do not refresh existing samples automatically. Rebuild the sample when
you want to train on a new state. RKS `make_rdm1()` returns a total AO density;
UKS returns alpha/beta AO densities. Reference containers retain their existing
spin-stacked representation. Conversion is eager; array kernels remain the
entry points inside `jax.jit` / `jax.grad`.

Periodic HF/KS facades also provide `to_reference()` for the shared Trainer.
Gamma/k-point, restricted/unrestricted and finite-temperature snapshots support
an external `dft.Functional` with energy or spin-summed grid-density labels.
`energy=` means internal energy per cell in Hartree (`mf.e_tot`), including at
finite temperature. The same three modes and default convergence gate apply;
unsupported molecular loss types are rejected. See the
[periodic training contract](src/gradscf/model/neural_xc/training/README.md#periodic-references)
and [example](examples/training/periodic_xc.py).

Periodic spatial operations provide `matrix`, `coefficients`, `density` and
`operator` maps at fractional reciprocal k points. Discovery optionally uses
spglib; explicit operations do not. These maps preserve the native Cartesian
basis metric and Bloch gauge. `KRHF/KRKS/KUHF/KUKS(..., symmetry=True)` enables
irreducible target J/K, built-in XC projection and iteration diagonalization;
`time_reversal=True` additionally permits antiunitary operations. Full source-k
sums and the full implicit residual are retained. Operations must preserve the
finite discretization as well as the physical crystal.
See [the symmetry contract](src/gradscf/pbc/README.md#spatial-symmetry-and-aobloch-maps).

External periodic `dft.Functional` models may supply `q_energy_fn` to define a
real per-cell energy for `D + Z_q + Z_q†`. `dfpt.DFPT(mf, q=q)` then derives the
finite-q kernel by AD and retains model/reference derivatives. A diagonal-k
energy alone is insufficient. See [the finite-q contract](src/gradscf/dfpt/FINITE_Q.md#external-energy-functionals).

## Molecular Davidson controls

`tdscf.TDA` and `tdscf.TDDFT` pass `davidson_initial_guess_count`
through to both restricted and unrestricted solvers. For TDA,
`davidson_max_trial_vectors` additionally controls expansion width.
The configured memory budget and subspace size bound the working space.

Unrestricted TDA keeps low-gap spin transitions in separate initial
columns when space permits and uses the remaining columns to sample
other directions. A small residual verifies an eigenpair. To check
the ordering of nearby roots, compare wider searches or diagonalize
the same response operator directly on a tractable system.

### Range-separated RI exchange

Use `dft.RKS(mol, xc="cam-b3lyp", integral_storage="packed").density_fit("weigend")`
and run the SCF calculation before calling `tdscf.TDA` or `tdscf.TDDFT`.
The same interface supports UKS. The full Coulomb and long-range
exchange fits have separate auxiliary metrics. The range is static.
The [RSH guide](src/gradscf/scf/RSH.md) covers execution modes, coefficient
conventions, derivative support and the GKS ground-state interface.

### Minimal auxiliary response

Use `tdscf.ris.TDA(mf)` or `tdscf.risp.TDDFT(mf)` on a converged closed-shell
reference. Both namespaces provide TDA and full TDDFT. They omit the
explicit semilocal response kernel and build separate minimal Coulomb
and exchange fits. The parent SCF retains its original functional.
With `storage="stream"`, the drivers recompute bounded native three-center
panels and retain the global metric. This keeps the full transition space.
The [RIS guide](src/gradscf/tdscf/README.md) covers derivatives and the
migration of the earlier `two_electron_mode="ris"` setting.

### Restricted molecular RI response

A real, closed-shell singlet with packed RI factors uses the following
path automatically. For example, with a converged density-fitted `mf`,

```python
from gradscf import tdscf

td = tdscf.TDDFT(
    mf,
    nstates=3,
    davidson_tol=1e-7,
    davidson_max_subspace=80,
    response_kernel_options={"two_electron_mode": "df", "grid_block_size": 4096},
)
result = td.kernel()
```

The two TDHF rows share one traversal of each triangular RI table.
With `integral_cache="auto"`, the restricted planner retains occupied
half-transforms when both their construction and the requested Ritz
space fit. Use `integral_cache="none"` to recompute them per action.
The action projects onto occupied orbitals, contracts the trial
vectors in AO columns and transforms the outputs back to virtual
orbitals. The largest auxiliary intermediates are tiled. Separate
Coulomb and exchange tables remain independent. Ordered dense factors
retain both orientations.

The default eigenvalue path can reuse basis actions for a fixed
linear RI operator with a standard local functional. It verifies
candidate roots against the actual operator and retains the final
differentiable metric evaluation. Custom response callbacks use fresh
actions. At tight tolerances the default independence threshold for
preconditioned corrections accounts for the orbital-gap scale. The
requested physical residual tolerance still determines convergence.

## Nonadiabatic couplings

Use [nac](src/gradscf/tools/NAC.md) on a converged molecular reference.
State 0 is the reference, and excited states start at 1.

~~~python
from gradscf import ci
from gradscf.tools import nac

pair = nac.coupling(ci.CIS(mf), states=(1, 2))  # converged RHF mf
assert pair.valid
print(pair.vector, pair.weighted)  # bohr^-1 and Ha/bohr
~~~

CIS returns lab-frame wavefunction couplings, TDA uses a singles model and
full TDHF, TDDFT and static BSE give response-mode connections. For an
isolated group use `nac.subspace` or `nac.projector_jvp`. See the
[molecular example](examples/nac/molecular.py) for Cartesian and directional calls.

## Multistate surface hopping and quantum propagation

[gradscf.dynamic](src/gradscf/dynamic/README.md) accepts a real multistate
LVC model, including one constructed from the Cartesian derivatives of
a complete NAC cluster. Use atomic units and enable JAX float64.

~~~python
import jax
from gradscf import dynamic

jax.config.update("jax_enable_x64", True)
model = dynamic.LVC.cone(.12525991306)
packet = dynamic.Gaussian((-.36, .06), (16., 0.), (.075, .075))
settings = dict(mass=1836.15267343, dt=.25, steps=256)
hops = dynamic.fssh(model, packet, key=jax.random.key(31), ntraj=4096,
                    method="local", **settings)
assert hops.valid.all()
reference = dynamic.wavepacket(model, packet, grid_size=160, half_width=2.5, **settings)
~~~

The lower and upper surfaces use indices 0 and 1 within the pair. Choose
`method="adiabatic"` or `method="local"` for the two electronic propagators.
FSSH is forward-only. The quantum reference supports smooth parameter AD.
See the [H₃⁺ comparison](examples/dynamic/h3_hopping.py).

Pass `devices=jax.local_devices(backend="gpu")` to `dynamic.fssh` to distribute
a fixed total `ntraj` across the GPUs on one host. For molecular trajectories,
start with `trajectory_batch_size=None` so each GPU evaluates one geometry
at a time. See [multi-device ensembles](src/gradscf/dynamic/README.md#multi-device-ensembles)
for random streams, memory use and a paired comparison.

For [on-the-fly dynamics](examples/dynamic/h3_on_the_fly.py), supply a converged
reference. The state labels follow NAC numbering, but initial_state and
path.active index this list from zero. The following example starts on S₂
and recomputes energies and derivatives at each nuclear step.

~~~python
from gradscf import ci

live = dynamic.molecular(ci.CIS(mf), states=(0, 1, 2))
path = dynamic.trajectory(live, position, momentum, mass=masses, key=jax.random.key(31),
                          dt=.25, steps=40, method="local", initial_state=2)
assert path.valid.all()
~~~

By default, `dynamic.molecular` reuses numerical guesses between steps and
computes forces and coupling directions on demand. For a cold comparison
pass `warm_start=False, response="full"`. Direct J/K is preserved by default.
For small unscreened GPU HF trajectories, `integral_cache="auto"` permits
one full CUDA ERI tile per geometry. See [execution limits](src/gradscf/dynamic/README.md#small-gpu-systems).
To isolate the effect of static RI
screening reuse in GW/BSE, keep warm starts enabled and compare
`reuse_screening=True` with `False`. Calling `live.evaluate(q)` directly
always returns every gradient. See the [continuation and response
rules](src/gradscf/dynamic/README.md#electronic-reuse-and-response).

The module also includes `dynamic.tracking`, `dynamic.ThermalWigner` and
`dynamic.ehrenfest` for differentiable mean-field dynamics on fixed-basis models.
Full TDDFT and BSE connections have the response-mode interpretation documented
in [NAC](src/gradscf/tools/NAC.md).

## Local full TDDFT energy derivatives

For a converged, real, closed-shell RHF or RKS calculation, use the bounded
dense response helper for nuclear gradients and second derivatives. It
requires an unscreened direct J/K response (`direct_scf_tol=0.`), FP64,
and a stable reference. The current geometry adapter accepts HF, LDA and
GGA including global hybrids. Rebuild it after changing the reference.

```python
import numpy as np
from gradscf_tools.tddft_response import TDDFTGeometry

td = TDDFTGeometry(mf)
weights = np.eye(3)  # Three isolated singlet roots in energy order
values, gradients = td.derivatives(weights)   # E0 followed by three gaps
s1_gradient = gradients[0] + gradients[1]
hessians = td.total_hessians(weights)         # (3, 3*natoms, 3*natoms)
s1_hv = td.total_hessian_vector([1.], direction)  # direction has shape (natoms, 3)
```

`derivatives(weights, batch_size=4)` shares direct J/K and one-electron
integral blocks across groups of output gradients. Set `batch_size=1` to minimize memory.
For an existing JAX pullback, `jax.vmap(pull)(cotangents)` uses the same
fusion when the basis, density and screening reference are shared.
[Optional CUDA direct J/K](src/gradscf/integrals/_native/README.md#cuda-direct-jk)
supports screened values and first and second geometry products in Cartesian
and real spherical AOs through g. The dense orbital factor in this particular
geometry helper still requires a zero screening threshold.

For an isolated molecule with a co-moving basis and grid, pass
`use_translation=True` to `total_hessians` to reconstruct the final atom's
rows and columns by translational invariance. The default evaluates every
upper triangular element independently.

Energies use Hartree and distances use bohr. Each row of the weight matrix
defines a fixed linear combination of excitation gaps. Total-energy products
apply the same weights to the corresponding excited-state total energies.
For a single downstream loss, `values, pull = td.linearize(weights)` allows
`pull(cotangent)[0]` to contract all outputs in one reverse pass.

An unresolved cluster must receive equal weights within each row. For an
isolated S1/S2 cluster, use `[[0.5, 0.5]]` for the centroid. An omitted
column has zero weight, so a truncated cluster is rejected. The lower-level
`gradscf.tddft.RPAEnergyResponse` also accepts a complete stable RPA spectrum
and a differentiable TDHF row action. Its local expansion is valid through
second order at the supplied reference only. The usual matrix-free energy
solver retains its existing interface and derivative semantics.

## Migration scope

This is an intentional import-path break. Repository examples, workflows and
tests have been migrated, without compatibility forwarding files or a second
training implementation. See [MIGRATION.md](MIGRATION.md) for earlier module
ownership changes, and [training](src/gradscf/model/neural_xc/training/README.md) for loss,
convergence and derivative contracts.

## Validation of this cleanup

On 2026-09-28, Apple M4 Pro, CPU/float64, Python 3.12.2 and JAX 0.8.1:
**155 tests passed, 2 deselected in 59.02 s**. The two PBE smoke tests need
`jax_xc`, which is unavailable in this environment. Existing workflow/JAX
warnings were reported. This is a focused API/SCF/training/GW-BSE regression,
not a complete test-suite or GPU run.

```bash
PYTHONPATH=src:tests:tests/bse JAX_PLATFORMS=cpu python -m pytest -q --import-mode=importlib \
  tests/test_scf_public_reference.py tests/test_scf_reference_reuse.py \
  tests/test_pyscf_style_ground_state_api.py tests/test_pyscf_style_excited_state_api.py \
  tests/test_pyscf_style_namespace.py tests/test_simplified_api.py \
  tests/test_workflows_public_api_usage.py tests/test_workflows_config.py tests/test_workflow_core.py \
  tests/test_reference_boundaries.py tests/test_external_neural_xc.py tests/test_training_facade.py \
  tests/test_functional_module_boundaries.py tests/test_scf_implicit_and_xc_energy.py \
  tests/test_scf_autodiff.py tests/test_molecular_training_api.py tests/bse/test_api.py \
  --deselect=tests/test_pyscf_style_ground_state_api.py::test_real_rks_kernel_smoke_sto3g_h2 \
  --deselect=tests/test_pyscf_style_ground_state_api.py::test_real_rks_kernel_smoke_sto3g_water
```

The three H2/6-31G* FCI-supervised 100-step runs were repeated through the
short API. All 101 loss/energy/MSE/MAE rows per mode match the recorded
`517b943` baseline exactly; see
[the equivalence record](examples/training/h2_fci_results/public_api_equivalence.json).
This verifies the refactor, not quantitative accuracy of the small network.
The final energy errors remain about 0.29–0.33 Ha.


## RHF entry validation (2026-09-30)

CPU float64: 62 focused SCF/API tests passed, including the new RHF checks.
Two PBE tests were deselected because `jax_xc` is unavailable. RHF and
RKS-with-HF agree for full, DF and direct integral backends; cached training
references and CI/CC/FCI/GW-BSE consumers are covered. The four-layer MLP
example also ran with unchanged output after the constructor migration.
The full repository suite and GPU backends were not run.
