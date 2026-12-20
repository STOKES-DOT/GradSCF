# Molecular GW controls

See the [GW API guide](api.md) for runnable examples, method selection and diagnostics.

For a common-orbital high-spin reference, see [RO-GW and X-BSE](../bse/XBSE.md).
`rogw` supports a spin-scalar starting point and a spin-resolved
semicanonical control, with separate charged and neutral operators.

```python
from gradscf import gto, scf, gw, bse

mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g')).run()
mygw = gw.GW(mf, method='evgw0', nw=100,
            max_cycle=80, conv_tol=1e-9).run()
print(mygw.mo_energy)             # Ha
print(mygw.result.qp_weight)      # local frequency derivative, dimensionless
response = bse.BSE(mygw, nroots=1, tda=False).run()
```

The restricted facade supports `qsgw`, `scgw`, `g0w0`, `evgw` and `evgw0`. The latter two
reuse the existing eigenvalue fixed-point loop. `evgw0` fixes the original
mean-field spectrum in W while updating G; `evgw` updates both. Orbitals and
mean-field exchange subtraction stay fixed. W0 is built once per evGW0 call
and reused across its outer iterations. `max_cycle`,
`conv_tol` and `damp` configure only the outer eigenvalue loop. Functional
molecular drivers accept `differentiation=SCFDifferentiationConfig()` for
[outer implicit JVP/VJP](OUTER_RESPONSE.md). The inner QP and outer
fixed-point derivatives have different residuals.

`UGW` accepts `g0w0`, `evgw` and `evgw0` on a real collinear reference.
It prepares the two orbital frames once per solve. Both spins contribute
to each dielectric matrix. In evGW0 the static and imaginary-axis
screening projections are shared across outer steps. Real-axis residue
frequencies still move with G.

### Adaptive eigenvalue iteration

For a difficult spectrum, set `ev_solver="adaptive"` on `gw.GW` or
`gw.UGW` with `method="evgw"` or `method="evgw0"`. Choose RI or four-center
integrals as below. Both paths use one coupled correction and record
predictor steps, CD evaluations and possible competing peaks in
`result.ev_iterations`. The default remains `"standard"`. Positive slopes
and small residuals can occur on several branches. Compare the spectra
and downstream properties when assessing speed. See the
[algorithm and response](OUTER_RESPONSE.md#adaptive-evgw-prediction-and-correction).

### Outer iteration records

Inside `with io.record(...)`, the molecular `GW` and `UGW` facades keep one
scalar per metric per outer cycle in `iteration_history`. The archive exposes
the same columns through `io.load(path).history`. Adaptive evGW records
one endpoint row with `predictor_steps` and `cd_steps`. Its numerical
trajectory has no checkpoint contract.

| Method | `residual_norm` (Ha) | Other columns |
| --- | --- | --- |
| evGW and evGW0 | Maximum absolute Dyson residual across requested orbitals and spins, using the full result when checked | None |
| qsGW | Maximum absolute entry of the effective MO Fock matrix minus the diagonal spectrum | `energy_change` (largest undamped orbital energy change in Ha) and `density_change` (largest absolute AO density matrix change) |
| scGW | Maximum unmixed Fock, self-energy and frequency-scaled moment residual | `chemical_potential` (Ha) and signed `particle_number_error` (electrons) |

Restricted qsGW implicit response checks the outer fixed point and the
orbital separation independently. A failure reports the iteration count,
the last undamped Fock, energy and density residuals, and the minimum
adjacent gap of the final candidate. After an exhausted iteration budget
that candidate can include a damped update. A small Fock residual alone
does not establish convergence. A large one alone does not imply degeneracy.
A nonfinite candidate spectrum leaves the spacing test indeterminate and
still blocks the response. The forward-only driver keeps its original
occupation-gap criterion.

G0W0 has no outer history. A run without recording or continuation clears
prior values. The eager
records reuse convergence checks without saving intermediate matrices or
introducing callbacks into compiled response calculations.

### Continue an interrupted outer iteration

```python
from gradscf import gw

def calculation():
    return gw.GW(mf, method="evgw0", nw=40, max_cycle=80, conv_tol=1e-9)

calculation().run(progress_file="evgw0.h5", checkpoint_interval=2)
# In a later process with the same prepared mean-field reference
continued = calculation().run(resume="evgw0.h5")
```

The eager `run` and `kernel` interfaces accept `progress_file` for evGW and
evGW0 on GW/UGW and for restricted qsGW and scGW. Each progress file stores
the next outer iterate and cumulative scalar history. Writes occur every
five nonconverged steps by default and at an exhausted cycle budget.
A converged calculation leaves the last progress file in place. Use a
separate path for its final result. To continue writing, pass
`progress_file` together with `resume`. Reading alone leaves the file unchanged.

`max_cycle` counts from the original start and must exceed the saved step.
The molecular frame, orbital arrays, integral source, orbital windows and
numerical controls must match. Fixed input preparation, including W0, is
rebuilt. Previously completed outer self-energy cycles are skipped. evGW
stores the spectrum and qsGW also stores the MO coefficients. scGW stores
the mixed Fock, frequency-dependent self-energy, moment and chemical
potential. Its progress file and restoration require host storage of order
`nw * nmo**2`. File access is unavailable inside JAX transformations.

For a complete, ordered G0W0 target space on CPU, the UGW facade can
factor one retarded RPA matrix in the combined spin transition space.
The imaginary-axis quadrature and QP solver settings stay fixed.
Selection requires real factors, positive broadening, default screening,
at least eight MOs and sixteen auxiliaries. With T spin-conserving
transitions and N orbitals, the planner requires T ≤ 768, TN² ≤ 4,000,000
and enough memory for both projected frames. A failed spectral check
uses the direct dielectric action. The functional `g0w0_cd_unrestricted`
accepts `resolvent_expansion=True` for this bounded CPU route. For direct
CD the two spin channels can also reuse one real dRPA basis as a
preconditioner for their complex shifted systems. The external probes,
G poles, ordered couplings, local derivatives and root masks remain
spin-specific. A perturbation of the beta screening spectrum can therefore
move an alpha QP. See [the shifted solver](QP_SOLVERS.md#shared-frequency-solves).

## Three independent windows

- `run(orbs=...)`: which QP levels to correct; others keep their MF values.
- `g_orbitals=...`: intermediate orbitals in the correlation Green's function.
- `screening_occupied=...` and `screening_virtual=...`: transitions in W.

Indices are zero-based original MO indices, not renumbered active-space
indices. `None` means all allowed indices; an empty tuple removes the
corresponding correlation sum. The selected direct CD route transforms the
response and exchange windows before screening, while bare exchange uses
the complete reference occupied space. Changing the optical window later
in BSE does not alter W.

For example, excluding the first doubly occupied core orbital from G and W
uses `g_orbitals=range(1,nmo)` and `screening_occupied=range(1,nocc)`.
Explicit windows avoid element-dependent implicit frozen-core rules.

The restricted low-level `g0w0_cd_restricted` takes the same windows plus an
independent `screening_energy` spectrum. Its default is the existing G pole
spectrum, preserving older calls. `evgw_cd_restricted(update_w=False)` exposes
the fixed-W variant without another iteration implementation. These additions
currently target the real closed-shell molecular route; unrestricted/periodic
window controls and new self-consistency methods are not implied.

Restricted array preparation groups the ordered MO panels in one
[provider request](../ao2mo/README.md#named-integral-requests).
It extends the internal G window with reference occupied orbitals
for exchange, then restores the requested order and size. Screening
draws from the same transformed panel when its indices are covered.
With a packed source, BSE export reuses the dense AO factors produced
for that export. The GW owner keeps the original packed data.

## Packed molecular RI

For restricted CD GW with an independent auxiliary basis, retain lower
triangular AO pairs using `gw.GW(mf, method="g0w0").density_fit("weigend", packed=True)`.
The existing array calls `g0w0_cd_restricted` and `evgw_cd_restricted` also
accept real metric-whitened `df_factors` of shape `(naux, nao*(nao+1)//2)`
in NumPy lower-triangle order, with a full-weight diagonal. The AO→MO
transformation expands one auxiliary block at a time. The packed factors
remain resident through preparation and the native independent fit produces
the complete packed tensor. Both the dense and packed array paths retain
the same Coulomb metric and CD equations.

## Streamed native RI

`gw.GW(mf, method="g0w0").density_fit("weigend", streamed=True)` builds the
selected molecular RI vertices from raw native auxiliary-shell blocks. The
AO→MO projection precedes whitening with the complete auxiliary Coulomb
metric. The restricted G0W0, evGW and evGW0 facade paths can use this
fixed-geometry preparation. The prepared vertices and CD solver keep the
usual array response rules. BSE export requires selecting the dense or
packed independent RI representation so the full AO/MO factors are
available.

With the [CUDA RI kernels](../integrals/_native/README.md#cuda-auxiliary-ri)
and sufficient workspace, the independent fit builds its metric and
three-center values on the orbital device. The streamed path binds
the basis once for the metric and all 3c blocks. When the union of the
screening occupied and target orbitals has at most 32 columns and at
most half the AO count, the CUDA projection kernel contracts those
columns as each integral is generated. Both windows reuse this result.
Wider windows and CPU preparation project packed tiles. The streamed
path sends only selected MO panels to the host for whitening. The host also handles the metric rank decision. Dense
and packed fits whiten on device. If the GPU cannot hold the preparation
workspace, the planner checks the CPU budget and the size of the final
device arrays before proceeding.

## Fixed-grid imaginary-time screening prototype

Restricted G0W0, evGW and evGW0 accept an optional `iw_time_grid` in
the `GW` facade and array drivers. Construct it with
`gradscf.gw.imaginary_time.fit_imaginary_time_grid`. Supply the existing
positive frequencies from `scaled_legendre_grid(nw)` and a positive gap
interval covering the intended screening spectra. The host fit is frozen
for differentiation, with the RI vertices and orbital energies live in
the numerical response. The kernel validates values and gap derivatives
on the actual spectrum. The static zero-frequency term and retarded CD
part evaluate their screening weights directly from the orbital gaps.

This prototype uses dense molecular Coulomb RI, a packed bank of
imaginary-time auxiliary responses and the existing direct dielectric
solve. It reduces the number of dense Gram products when the selected
time grid is shorter than the frequency grid. Complete occupied-virtual
vertices remain available for the exact retarded CD residues.

## Matched molecular integral paths

```python
from gradscf import gw, bse

driver = gw.GW(mf, retarded_config=gw.RetardedBatch(size=16))
qp = driver.conventional().run()
optical = bse.BSE(qp, nroots=6, tda=False, solver="davidson").run()
```

To compare RI and four-center inputs throughout the chain, use the
corresponding SCF calculation for each branch. On the RI branch replace
`.conventional()` with `.density_fit("def2-universal-jkfit")`.
For true four-center integrals `.conventional()` is explicit. Omitting an
auxiliary basis alone can still produce an AO-pair factorization.

Four-center CD uses a real screened product on the imaginary axis. For
`RetardedBatch`, the real-axis equation (I − DV)Y = DR is solved in complex
transition space, reusing LU factors at equal frequencies in a bounded
tile. Frequency derivatives remain independent. The same setting can
batch imaginary frequencies within the memory plan. Use the unbatched
path for a scalar reference. For the additional four-center BSE data and
memory requirements see [the BSE guide](../bse/README.md).

## Independent retarded screening

Pass `retarded_config=LinearSolverConfig(method="gmres")` to molecular
restricted RI-G0W0, evGW, evGW0 or qsGW to apply the real-axis dielectric
through its complete occupied-virtual vertices. This avoids forming an
auxiliary-square complex matrix for each residue. The solve uses the
existing finite-broadening kernel and checks the true linear residual.
Imaginary-axis screening keeps its direct solver when `screening_config`
is omitted, including when G0W0 or evGW uses an `iw_time_grid`. An explicit
`screening_config` continues to configure both axes if `retarded_config`
is omitted.

```python
from gradscf import gw
from gradscf.solvers import LinearSolverConfig

real_axis = LinearSolverConfig(method="gmres", rtol=1e-10, atol=1e-13)
driver = gw.GW(mf, method="g0w0", retarded_config=real_axis).density_fit("weigend", streamed=True)
driver.run(orbs=(homo, lumo))
```

Use `gw.RetardedConfig(rtol=1e-10, atol=1e-13)` in place of the linear
configuration for complex Jacobi preconditioning. The solver computes
the dielectric diagonal in tiles from the RI vertices at the current
frequency. Its real transpose uses conjugate scaling. Small or nonfinite
diagonal entries receive unit scaling. Both solves check the original
residual. Set `jacobi=False` for an unpreconditioned comparison.

For on-shell evaluations with matching ordered QP and G windows, the
restricted projected CD path can share a single retarded zero-frequency
action across all diagonal poles. The memory planner first checks that
the block fits. The imaginary-axis static subtraction is separate and
retains its original convention. Derivatives with respect to independent
external frequencies still use the original probes. There is no grouping
by numerical proximity. Only quantities independent of the changed
spectrum can be reused. An evGW₀ calculation can retain the original
screening frame and its derivatives while updating G.

The restarted Krylov solver uses the shared implicit response rules. Its
runtime depends on the pole frequency, the gap, the number of right-hand
sides and the hardware. Explicit GMRES settings take priority over the
automatic real-axis solver choice.

### Bounded retarded panels

Pass `retarded_config=gw.RetardedBatch(size=8)` to restricted
`g0w0_cd_restricted`, `evgw_cd_restricted` or `qsgw_cd_restricted`.
The same control is available to the restricted GW facade. The requested
width limits concurrent dense retarded solves. Within a dense tile, equal
frequencies share one LU factorization. Large real RI calculations can
instead share a static preconditioner across independent complex solves.
The [shared solvers](QP_SOLVERS.md#shared-frequency-solves) plan the vector
width separately and repair at most one frequency at a time. The planner
uses dimensions and working memory rather than observed device timings.

On the imaginary axis a real direct sweep with at least twice as many RHS
as auxiliary functions can solve for the correlation matrix once per
frequency and apply it to orbital panels. This uses the same physical
dielectric for all RHS, including both spins in UGW.

The solver orders active transfers without rounding or interpolation. A shared
numerical solve sits inside `custom_linear_solve`. Its live operator keeps
the derivative of every transfer, including at equal values with different
tangents. Empty tiles are skipped. Static subtraction and the separate
finite-eta zero-frequency action remain in the same CD convention.

The tiling tradeoff is workload dependent. Increasing the width exposes
parallel work while increasing the number of live auxiliary matrices.
Check the selected branch, the solver residuals and the peak allocation
before increasing the width. See [QP solvers](QP_SOLVERS.md) for structured
zero-width seeds and [evGW continuation](OUTER_RESPONSE.md) for direct RI
tracking without a transition-space eigendecomposition.

## Joint optical values and geometry derivatives

For an isolated molecular transition start with a converged reference.
`MolecularGW` uses four-center blocks by default for G₀W₀, evGW₀ and
evGW on real restricted and unrestricted frames, and for restricted
qsGW and scGW. The fixed-orbital methods reuse compatible
transition blocks in BSE. qsGW uses its final rotated coefficients.
Small CPU direct problems can cache a packed AO matrix up to 1 MiB
within the workspace budget. Larger direct cases retain the native
source. Neither route diagonalizes the AO-pair matrix for these methods.

With `auxbasis="weigend"` the auxiliary and orbital centers follow the
nuclei. Primitive parameters are fixed and the auxiliary metric must be
full rank. The moving SCF J/K calculation remains full or direct.
Both UHF/UKS spin frames support G₀W₀, evGW₀ and evGW with coupled
charge response. Choose `singlet=None` for spin-conserving UGW-BSE.
Use `MolecularROGW` for a highest-weight ROHF/ROKS reference and
`bse.xbse` for the experimental spin-adapted model. Without RI the
geometry adapters bypass the AO-pair square root. For spin G₀W₀,
the charge screening space contains both spin transition lists.
Empty or full spin channels contribute no transitions. Their self-energy
still samples the shared W with the correct particle or hole labels.
See [open-shell examples](api.md#open-shell-calculations).
The array-level [BSE dipole response](../bse/README.md) accepts
a differentiable function of the original inputs.

```python
import jax
from gradscf import bse
from gradscf_tools.gw_response import MolecularGW

model = MolecularGW(mf)
cfg = bse.BSEConfig(tda=False, solver="davidson", nroots=1)
joint = jax.jit(lambda r: model.transition_dipole_response(r, config=cfg))
qp, excited, mu, dmu = joint(model.coordinates)
```

The single linearization returns the forward GW and BSE diagnostics along
with the selected dipole and its Cartesian derivatives. Check
`qp.converged`, `excited.response_valid[0]` and the finiteness of `dmu`.
For zero-point displacements in bohr, the HT amplitude for each mode is
`einsum("cai,kai->kc", dmu, displacements)`. The sign follows the local
exciton phase. Align phases and check the QP branch before comparing
finite differences. `batch_size=1` reuses the same forward pass with
serial cotangents to reduce peak working memory. The [QP search](QP_SOLVERS.md)
and [outer response](OUTER_RESPONSE.md) settings are independent.

## Molecular Matsubara scGW

The standard midpoint grid uses the transpose relation between the bubble
at `tau` and `beta - tau`. The molecular scGW driver reuses the screening
solve for positive and negative bosonic frequencies, including for the
reference response used in the analytic tails. It retains the complete
frequency grid and occupations for the Dyson iteration and its implicit
response. The independent-node `gw_matsubara_step` interface also accepts
custom frequency arrays.

For the bounded electronic scGW route, build a sparse-IR grid with
`build_sparse_ir_grid`, then pass `scgw_grid=grid` to the `GW` facade
or `grid=grid` to the array driver. See [SCGW.md](SCGW.md) for installation,
bandwidth refinement and memory controls.

## Quasiparticle diagnostics and provenance

`GWResult` records QP energies, self-energy, residuals, computed/converged masks,
W energies, original-MO correlation windows and the producing method.
`qp_weight = 1/(1-d Re Sigma/d omega)` is evaluated at returned energies with
G/W fixed. Unrequested levels and singular slopes have NaN weights. A finite
weight alone cannot certify convergence. Negative weights remain visible.
For molecular G₀W₀, `qp_graphical` records the default grid candidates,
their estimated weights and the slot that passed CD correction. The final
`qp_weight` comes from the CD slope. Newton users can specify
`qp_policy="largest_weight"` to rank converged CD roots by that slope.
`qp_candidates` exposes the per-trial diagnostics alongside the selected
`qp_weight`, `qp_on_shell`, `qp_linearized`, `qp_candidate_count` and
`qp_branch_valid`. See [branch selection and tracking](QP_SOLVERS.md#selecting-a-molecular-quasiparticle-branch)
for coverage limits, derivative checks and usage.

The native BSE adapter inherits the actual W spectrum and windows. G0W0/evGW0
therefore give W0; converged evGW supplies its updated W. Missing legacy
metadata retains the prior explicit-reference rules. Cached GW/BSE properties
are invalidated by source/settings changes; failed GW reruns clear their result.

The QP implicit VJP and fixed-input G0W0/BSE derivatives retain their existing
contracts. See [BSE properties](../bse/README.md), [scGW](SCGW.md), and
[executed MolGW comparisons](../bse/VALIDATION.md). COHSEX, spin-flip BSE,
periodic BSE and distributed execution remain
outside this increment.

## Periodic self-consistent finite models

`gw.pbc.build_periodic_model(mf)` constructs one fixed orthonormal source-k
Hamiltonian for `g0w0_model`, `evgw_cd_kpoints`, `qsgw_cd_kpoints` and
`scgw_matsubara_kpoints`. Complete complex OV/VO response, source weights and
Hartree/exchange conventions are shared. The new source drivers are eager
forward only and currently require `fc=False`; this is not an outer AD or
bulk-material convergence claim. A bare Ewald correction without a matched
screened Gamma-cell treatment must be assessed separately.

In the Matsubara driver, positive-frequency count and time integration are
independent controls. ``time_oversampling`` sets ``Nt=2*nw*factor``;
``time_quadrature='uniform'`` retains midpoint integration, while ``'gauss'``
uses positive Gauss-Legendre weights for the forward time integrals. Inverse
Matsubara sums keep their original 1/beta normalization. Matrix-pole Green
reference subtraction and the first two bosonic moments reduce finite-window
errors; they do not remove the need for frequency/time convergence checks.

Periodic scGW returns full frequency-dependent matrices and no QP energies.
`pbc.spectrum` provides an explicit causal Hermitian matrix realization with
PSD residues, fixed self-energy moment and held-out Matsubara frequencies,
followed by a separate continued Dyson solve. Its real-axis result remains
conditional on numerical-rank and frequency-grid stability. Static QP operator
interpolation and independently sampled Brillouin-zone DOS are labelled as
interpolations, rather than direct GW at every drawing point.
Static interpolation requires complete computed and converged QP masks; a
crossing between fixed occupied/empty diagonal-QP branches is rejected rather
than hidden by energy sorting. The GaAs comparison also checks the continued
electron count from all auxiliary-Hamiltonian poles with the original beta
and chemical potential. A finite-window DOS integral counts spectral states
and is recorded separately from the occupied electron count.

`continue_self_energy` uses the shared `solvers.poles.interpolate_causal`
Hermitian least-squares realization. It determines poles without a prescribed
grid or nonlinear optimizer and checks errors against the original matrices.
Different source-k pole sets use their exact union with zero residues at
unused poles. Numerical rank truncation and the unconstrained completion are
reported; the latter is fixed to zero and does not imply a unique spectrum.
The eager construction has no implicit differentiation rule.
An optional `frequency_cutoff` in Ha selects a range established by a separate
Matsubara convergence study. The input remains complete, excluded-frequency
errors are reported, and this option does not certify forward convergence.

For a nonmagnetic spinless source, pass `model=model` to
`continue_self_energy`. The existing k-point utility pairs k and -k, and
the source MO coefficients determine the antiunitary sewing matrices through
`C_k U_k = C_-k.conj()`. The original full-frequency state must satisfy
`Sigma_k(z) = U_k Sigma_-k(z).T U_k.conj().T`, together with the corresponding
Fock and first-moment relations. The check uses the same complex frequency;
complex-conjugating Sigma would also conjugate its frequency argument.
After this validation, paired residues on the common real pole set are
replaced by their convex time-reversal average. This preserves PSD and M1,
retains physical complex residues at non-TRIM k points, and recomputes all
train/holdout/moment certificates. It rejects a genuinely symmetry-breaking
source rather than imposing this assumption on it. The electron count must
still be checked separately. Without `model`, the generic unconstrained
matrix realization remains available. Neither choice proves real-axis
stability or identifies principal peaks.

The GaAs example records uncertified selected roots as NaN together with
their original candidates and masks. A retarded spectral map or DOS can
remain defined when a unique quasiparticle assignment fails. Each gap is
reported only when its own query sample has complete certified roots;
otherwise its JSON value and change are null.

The executed same-orbital BerkeleyGW comparison, including its finite-body
head adapter, frequency convergence, multiple roots and remaining full-curve
differences, is documented in [the periodic review](pbc/BERKELEYGW_REVIEW.md).

## Algorithm references

Window separation and fixed-W iteration were checked against MolGW 3.4 source
revision `b831818d7a845c36f295d036dc8ceef59daf9991`:
[m_selfenergy_evaluation.f90](https://github.com/molgw/molgw/blob/b831818d7a845c36f295d036dc8ceef59daf9991/src/m_selfenergy_evaluation.f90),
[m_selfenergy_tools.f90](https://github.com/molgw/molgw/blob/b831818d7a845c36f295d036dc8ceef59daf9991/src/m_selfenergy_tools.f90).
GradSCF retains its JAX contour-deformation implementation and shared solvers.
The executable comparison uses MolGW's independent analytic spectral route;
its graphical QP weights require a separate frequency-grid convergence check.


## QP forward solvers

`gw.GW(mf).run()` and `gw.UGW(mf).run()` use graphical selection for
nonlinear molecular G₀W₀. It requires positive `eta`. The solver ranks
finite-width crossings and applies safeguarded Newton corrections in CD.
Choose `qp_solver="newton"` for a local multi-start search, or `"secular"`
for a zero-width dominant pole followed by CD correction. Check
`qp_computed_mask`, `converged_mask` and `qp_branch_valid` together.
See [QP solvers](QP_SOLVERS.md) for controls and limitations.

Restricted evGW, evGW0 and qsGW accept `continuation_steps=N` to follow
the correlation self-energy from zero to full strength. Zero disables
continuation. With positive N, `continuation_method="arclength"` selects
the augmented state and coupling corrector. Inspect `result.continuation_trace`
for its stopped diagnostics. The endpoint retains the [original implicit response](OUTER_RESPONSE.md).

## Contour-boundary treatment

Molecular diagonal G0W0/evGW/evGW0 self-energies now subtract Wc(0) from the
imaginary-axis quadrature and residue, then add the analytic static term.
This is essential when evGW evaluates omega exactly at a G pole: a strict
residue mask alone drops its half-residue contribution. Explicit per-spin
occupation signs also cover empty/full molecular spin channels. The formula
and independent single-pole/parameter-response checks are described in the
[expanded MolGW validation](../bse/VALIDATION.md).

The imaginary Green denominator uses eta->0; `eta` still broadens real-frequency
W. At finite eta this differs from the previous Green-broadened quadrature,
and is not a proof of exact boundary continuity or arbitrary higher AD.
Periodic Gamma drivers use the same subtraction with a matching zero-frequency
body cache and, when requested, a matching q0 head/wing cache. Molecular matrix
qsGW uses the corresponding static subtraction, with an independent analytic
two-orbital pole test; this does not establish full qsGW parity with MolGW.

The paired periodic k-mesh drivers use the same zero-frequency body and
head/wing caches as Gamma. General complex OV/VO covariances need the full
two-sided imaginary-axis response; the legacy even-W drivers reject an
unpaired finite model explicitly. `pbc.g0w0_bands` retains both Lehmann
branches and uses the complete requested matrix window at every query point.
Its 3D `fc=True` path replaces the correlation Gamma node with nonzero
Gauss-cell samples and shifted source/internal orbitals. The quadrature order
must be converged; low-dimensional or gapless screened cell integration is
not supplied by this path.

Exact HF references are supported by the full query at their source k points
with `fc=False`. Their reference potential is reconstructed as `F-h-J`,
including its actual SCF exchange boundary. Off-mesh HF and HF Gamma-cell
queries require further band/exchange support. Pure LDA/GGA queries retain
their arbitrary-k and gapped 3D cell paths. Numerical evidence and the
remaining differentiation boundaries are recorded in
[the 2026-10-18 repair validation](../../../reproducibility/ad_showcase/gw_repairs_20261018/README.md).


For one contracted intermediate state, let delta = omega - epsilon_m,
s = -1 (occupied) or +1 (virtual), and W0 = Wc(0). The regularized expression is

```
Sigma_m = -1/pi * integral_0^infinity
              delta/(delta**2 + nu**2) * [Wc(i*nu) - W0] dnu
          + s/2 * W0
          + (sign(delta)+s)/2 * [Wc(abs(delta)) - W0].
```

At zero real-axis broadening, Wc(i*nu)-W0 is O(nu^2). The subtracted
imaginary-axis integral and its first frequency derivative are regular at
delta=0. The residue coefficient is s/2 on that boundary. At finite eta,
the existing real-frequency response convention does not give exactly the
same Wc(0) as the imaginary-axis evaluation, so this identity is exact in
the eta->0 limit. Quadrature convergence remains necessary, including the
subtracted large-frequency tail.

## Molecular evGW resolvent acceleration

The restricted molecular evGW/evGW0 loop uses a direct-RPA transition-space resolvent.
For occupied-virtual factors V and positive gaps Delta, define

```
T = V sqrt(Delta)
M = diag(Delta**2) + 4 T.T T
G = T.T B_mn
Wc(z)[mn] = -4 G_mn.T (M - z**2 I)^-1 G_mn
```

The MO-pair contractions above are the diagonal of the pair-space quadratic
form. On the imaginary axis use z=i*nu and real gaps. To retain the existing
real-axis response, 1/(omega-Delta+2i*eta)+1/(-omega-Delta), construct a second
model with Delta replaced by Delta-i*eta and evaluate it at z=omega+i*eta.
Using the real matrix at z=omega+i*eta alone would change the finite-eta
response, particularly near a screening pole. The reference pole helpers use
that simpler convention only for checks; production preserves the CD response.

The shared `solvers.linear.factor_shifted` / `solve_shifted` implementation
reuses the real symmetric imaginary-axis factorization and a complex symmetric
real-axis factorization for many shifts. A defective or poorly conditioned
complex eigenbasis falls back to a dense solve. Spectral factors are stopped
primal data, while `custom_linear_solve` differentiates

```
(M-shift*I) dx = db - (dM-dshift*I) x.
```

Thus physical matrix, coupling, frequency and eta derivatives are retained;
no division by an eigenvalue gap is needed at degeneracy. Singular shifted
systems remain outside this derivative contract; no denominator clipping is
introduced. This combines the speed of a spectral solve with a basis-invariant
matrix-equation derivative, rather than treating spectral speed and correct
AD as mutually exclusive choices.

Residue evaluation requests only the external/intermediate MO pairs it needs,
including nonconsecutive G windows. evGW0 reuses both the factorization and the
imaginary-axis/static W values within one invocation. There is no global cache.
G0W0 still defaults to CD. Molecular evGW/evGW0 and restricted qsGW offer
opt-in [outer implicit response](OUTER_RESPONSE.md); eager forward remains default.

A serial C3H6/STO-3G/Weigend-RI comparison with 64 quadrature points tested
reused factorization against a per-frequency dense reference. Both sides of
the benchmark now retain the same finite-eta CD response. First-call results,
repeat samples, settings and timing boundaries are recorded in
[the benchmark report](../../../reproducibility/gw_bse/cycloalkane_scaling/resolvent_reuse.md).


## Fixed-phonon matrix scGW

`scgw_matsubara_restricted(..., phonons=PhononModel(...))` adds an external
harmonic Fan/Debye-Waller model inside each electronic iteration. The model
uses the fixed initial orthonormal MO frame; its frequencies and vertices
remain differentiable external parameters. The shared implicit root includes
the dynamic self-energy, total tail moment, static DW potential and particle
number. See [ep_coupling](ep_coupling/README.md) for conventions and boundaries.

With a phonon model, `total_energy` is None; `electronic_energy` is explicitly
only the electronic contribution, excluding nuclear repulsion and EP/phonon
energies. Fixed phonons do not imply a self-consistent phonon Dyson equation.
Complex periodic Fan kernels now include the Matsubara reference correction
and high-frequency moment; they are numerical maps, not a periodic scGW driver.
Direct fixed-reference retarded Fan, on-shell linewidths and matrix spectral
functions are also available; these do not analytically continue scGW output. An executable native H2 demonstration is in
[fixed_phonon_scgw.py](../../../examples/gw/fixed_phonon_scgw.py).
