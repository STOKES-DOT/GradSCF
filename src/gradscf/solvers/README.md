# Shared numerical solvers

`gradscf.solvers` owns numerical forward algorithms, implicit derivatives and
their convergence checks. Electronic-structure modules construct Hamiltonian
actions, residuals, orbital maps and physical selection criteria. They do not
maintain copies of these solvers. Clients import the shared modules directly;
historical solver forwarding modules have been removed.

## Ownership

| Implementation | Shared owner | Clients |
| --- | --- | --- |
| Symmetric/Hermitian Davidson | `eigen/davidson.py` | TDA, CIS/CI, stability, periodic TDA |
| Unified rank-one / subspace Sylvester response | `eigen/response.py` | TDA, CI, isolated states and degenerate-subspace invariants |
| Shared Ritz solve and diagnostics | `eigen/primal.py` | All real Hermitian response targets |
| Real RPA Davidson and metric energy derivatives | `eigen/rpa.py` | Full TDHF/TDDFT, periodic Gamma response |
| Bounded complex dense RPA and metric energy derivatives | `eigen/rpa.py` | Small non-Gamma periodic response |
| Regularized full-spectrum and inverse-square-root derivatives | `eigen/spectral.py` | SCF orbital diagonalization and overlap response |
| Checked GMRES/direct solves and transpose response | `linear/` | Eigenvector response, SCF/GW implicit derivatives |
| Checked repeated shifted solves | `linear/shifted.py` | Molecular RPA resolvents and full signed periodic GW screening |
| Complex-to-real linear adapter | `linear/complex.py` | Exciton–vibration retarded response |
| Scalar-bordered Schur solve | `linear/schur.py` | scGW charge-constrained response |
| Fixed-point/root implicit differentiation | `nonlinear/` | SCF and scGW |
| DIIS and callback-based orbital minimization | `nonlinear/` | SCF families |
| Shared bounded SCF iteration and occupation-weighted residual | `scf/` | Molecular RHF/RKS, UHF/UKS, GHF/GKS and neural R/U SCF |
| Moment-anchored causal matrix realization | `poles.py` | Periodic scGW spectral continuation |

`tddft/eigensolvers.py`, `tddft/eigenvector_differentiation.py`, `scf/implicit.py`,
`scf/diis.py`, `scf/_orbital_solver.py`, and `ci/response.py` have been removed.
Architecture tests prevent their return and reject imports of those paths.
The shared layer has no dependency on CI, TDDFT, SCF, GW or PBC modules.

## Shared SCF execution

`SCFState`, `SCFConfig`, `SCFResult` and `solve_scf` are available directly
from `gradscf.solvers`. The six molecular methods retain their public facades;
their physical Fock builders feed the same bounded `lax.scan`. The adapters in
`gradscf.scf.iteration` translate restricted, separate-spin and auxiliary J/K
conventions without implementing another loop. DIIS remains owned by
`solvers.nonlinear.diis`, including real/imaginary packing for complex errors.

The solver receives callbacks for energy/raw Fock, diagonalization, density,
DIIS error, orbital residual and an optional level shift. Arrays and auxiliary
PyTrees are dynamic inputs, not numerical cache entries. After convergence the
scan freezes without repeating the Fock calculation. A direct/incremental J/K
candidate is rebuilt and certified with a fresh Fock before acceptance.
Scalar histories are always available; dense density/orbital histories require
`store_iterates=True`. Best-state selection is streamed rather than retaining
all matrix iterates. Nonfinite energy or state arrays cannot pass convergence;
failed histories never silently substitute the initial seed.

The common stationary residual is the occupation-weighted MO commutator,

\[
g=\frac{1}{\sqrt 2}\left\|(n_q-n_p)(C^\dagger F C)_{pq}\right\|_F.
\]

It sums over spin blocks, retains unequal fractional occupations and gives
`2*norm(F_vo)` for restricted integer occupations and the joint `norm(F_vo)`
for separate-spin or single-occupation spinor states. Energy, density RMS and
orbital-gradient thresholds must all pass, with finite metrics. Zero energy
tolerance retains fixed-cycle execution. An optional `energy_change` callback
must compute the actual energy difference; no quadratic or grid-local form is
assumed for an external functional.

The scan supports explicit JVP/VJP and higher derivatives. Existing implicit
SCF training attaches `implicit_fixed_point_solution` to the physical density
fixed point; DIIS history is not part of that adjoint equation. Fixed-density
training continues to bypass the SCF solve. This does not add neural spinor GKS
support to the physical functional API.

`orbital_orthogonalizer(S, eps)` supplies a Cholesky orbital frame when
`S > eps*I`; otherwise it keeps the existing clipped symmetric factor.
The separate `eigen.spectral.inverse_sqrt` matrix-function contract is unchanged.
Callers requiring the original symmetric orbital frame, including existing
neural SCF adapters, retain it. Individual MO phases and degenerate-space gauges
are not invariants; compare physical densities, projectors and observables.

Molecular facades also accept optional `init_guess="atom"`, a bounded
superposition of libcint/GradSCF isolated-UHF atomic densities. The default
remains hcore. This unspherical guess currently supports fixed named STO-3G,
3-21G, 6-31G*, cc-pVDZ, def2-SVP and def2-TZVP all-electron bases for H--Ar.
Raw/trainable/ECP bases are explicitly rejected for this option; their existing
hcore or explicit-density paths are unchanged. Atomic constants are cached as
read-only host arrays by actual basis data and native-library fingerprint,
without caching a molecular geometry, model parameters or a converged state.

Import migration:

| Removed path | Canonical import |
| --- | --- |
| `gradscf.tddft.eigensolvers` | `gradscf.solvers.solve_hermitian` or `solve_rpa` (legacy complex RPA remains in `eigen.rpa`) |
| `gradscf.tddft.eigenvector_differentiation` | `solve_hermitian` with `EigenResponseConfig(target="eigenpairs")` |
| `gradscf.scf.implicit` | `gradscf.solvers.nonlinear` and `gradscf.solvers.linear` |
| `gradscf.scf.diis` | `gradscf.solvers.nonlinear.diis` |
| `gradscf.scf._orbital_solver` | `gradscf.solvers.nonlinear.minimize` |
| `gradscf.ci.response` | `gradscf.solvers.diagnostics` |
| `solve_spectral_projector` | `solve_hermitian` with a subspace response and optional `probes` |

`ImplicitFixedPointConfig` and `implicit_fixed_point_solution` are no longer
re-exported from `gradscf.scf`; import them from `gradscf.solvers.nonlinear`.
Use `EigenGradientMode` from `gradscf.solvers.eigen.response` for solver mode
annotations. TD-SCF tolerances and positive-frequency defaults remain in
`gradscf.tddft.defaults`, which defines method configuration, not solver aliases.

Physical construction remains in method modules: TD response matrices and
amplitude conventions, CI spaces, orbital parameterizations, scGW equations,
and the beta-dependent charge-resolution threshold. Calls to JAX's elementary
matrix operations inside physical expressions are not separate solver engines.

## Public matrix-free API

```python
import jax
import jax.numpy as jnp
from gradscf.solvers import (
    LinearOperator, EigenSolverConfig, LinearSolverConfig,
    solve_hermitian, solve_linear,
)

jax.config.update("jax_enable_x64", True)

def energy(matrix):
    op = LinearOperator(
        matrix.shape, matrix.dtype,
        matvec=lambda v: matrix @ v,
        matmat=lambda x: matrix @ x,
        diagonal=jnp.diag(matrix),
    )
    return solve_hermitian(op, config=EigenSolverConfig(nroots=1)).values[0]

a = jnp.array([[1.0, 0.1], [0.1, 2.0]])
gradient = jax.jit(jax.grad(energy))(a)
response = solve_linear(a, jnp.ones(2), config=LinearSolverConfig(rtol=1e-10))
```

Vectors have shape `(n,)`; block vectors have shape `(n, nvec)`. `matmat` is
optional: its default applies `matvec` over columns with `vmap`. A supplied
`transpose_matvec` must implement the algebraic transpose; otherwise `.T`
constructs the transpose through JAX. It is not a conjugate-transpose alias.
Construct `LinearOperator` inside a transformed function, or close over it;
the callable container itself is not a dynamic JIT argument. Captured numerical
parameters remain differentiable. With `method="direct"`, `solve_linear` accepts
RHS shape `(n,nrhs)` and solves all columns together with a shared bounded dense
matrix and checked implicit transpose response.

### Shared block solves and continuation

The default `method="gmres"` solves each RHS independently. Select
`method="block_gmres"` to share a matrix-free trial space. One step applies
the operator to a panel of directions. Each solution minimizes its own
residual over **all** available directions. A second orthogonalization pass
and rank checks handle dependent or zero columns. `restart` counts block
steps and `maxiter` counts cycles. Each RHS must pass the original unscaled
residual check. Failed columns receive NaNs and `result.converged` reports
whether all passed. JVPs and VJPs use implicit solves with the live operator.

```python
import jax.numpy as jnp
from gradscf.solvers import LinearSolverConfig, solve_linear

config = LinearSolverConfig(method="block_gmres", restart=8, recycle_size=4)
a = jnp.diag(jnp.arange(1., 9.))
b = jnp.stack((jnp.ones(8), jnp.arange(8.)), axis=1)
first = solve_linear(a, b, config=config)
second = solve_linear(a + 0.01 * jnp.eye(8), b, config=config,
                      recycle=first.recycle)
```

In `solve_linear`, positive `recycle_size` retains bounded, stopped solution
and Krylov directions. Transport the columns before reuse if the coordinates
of the unknown change. The new solve refreshes their operator images and
minimizes the initial residual in that span. A failed solve disables its
outgoing seed. Exact diagonal shortcuts have no search space to export.
For dimension \(n\), panel width \(p\) and restart length \(m\), the main
common-operator histories scale as \(O(npm)\). A wider panel increases
orthogonalization cost. Use `max_memory` to limit the numerical workspace.

`solve_complex(A,b,config=...)` accepts complex square matrices/operators and
vector or block RHS. It represents the problem by a real operator of size
`2*n`, and delegates forward/backward to the same checked `solve_linear`.
GMRES keeps this representation matrix-free; the direct `max_dense` bound
applies to `2*n`. The true residual norm, NaN/status failure policy, JVP/VJP
and higher response are retained. This does not change the real input contract
of `solve_linear`. No separate complex numerical algorithm is implemented.

`solvers.linear.factor_shifted(M, symmetric=True)` prepares a local numerical
cache for repeated `(M-shift*I) x = b` solves. The default requires algebraic
transpose symmetry, including complex symmetric matrices; it does not assert
Hermiticity. Use `symmetric=False` for a general real or complex matrix. The
general real path promotes its spectral cache and output to complex dtype.
Rebuild the cache whenever the physical matrix changes.

`solve_shifted(cache, b, shift, rtol=1e-11, atol=1e-13)` accepts vector or block
RHS and returns the solution array. Eigenvectors are stopped primal data;
JVP/VJP differentiate the original matrix equation, including repeated
eigenvalues. Its explicit transpose solve uses the algebraic transpose, never
the adjoint. A defective or poorly conditioned eigenbasis falls back to the
original dense equation. Both primal and transpose solutions must pass the
shared true-residual check against `cache.matrix`; failed checks return NaNs.
The fallback and residual certificate do not regularize a singular shift.
Molecular real/complex symmetric RPA matrices retain the default contract;
periodic full signed screening explicitly requests the general path. Choosing
the matrix and shift, including the finite-frequency broadening convention,
remains the caller's physical responsibility.

`solvers.poles.interpolate_causal(z, values, moment=M1, tolerance=...,`
`rank_tolerance=1e-12)` constructs a PSD matrix pole measure from upper-half-plane
samples. It first checks the original moment-anchored Gram without causal
projection, then whitens the moment support and scales frequency columns.
A Hermitian least-squares completion minimizes `||H X-T||_F`; its unconstrained
block is set to zero. Numerical ranks, discarded modes, compatibility residuals
and original-sample errors remain in `PoleFit.diagnostics`. Rank truncation
makes this a controlled approximation; the original sample and constraint
errors must pass the requested tolerance, with relative first-moment error
at most `1e-9`. A failed certificate raises rather than returning a usable fit.
The zero moment and zero dynamic function produce an empty, usable bath.

`evaluate_poles` evaluates this measure, and `auxiliary_spectrum` gives the
complete Dyson poles and physical spectral weights, including satellites.
The completion is a deterministic choice among finite-data continuations;
it does not establish a unique real-axis spectrum. Clients retain independent
holdout, particle-number and forward-frequency convergence checks. This eager
reduction has no differentiation contract or iterative fitting backend.

The new `solve_hermitian` and `solve_linear` APIs accept real floating-point
data. Dense symmetric inputs are checked rather than silently repaired;
matrix-free callers assert symmetry. Existing low-level complex forward paths
remain available for periodic calculations, without widening the real API's
derivative contract. Dense materialization has a configurable size limit.
Davidson's legacy default subspace can reach the full dimension; specify
`max_subspace` to bound basis storage for larger problems.

Results are JAX-compatible named tuples, containing the solution/eigenpairs,
true residual norms, convergence flags and integer status (`0` success,
`1` not converged/invalid; Hermitian `2` means unresolved response prerequisites).
State diagnostics are per root; subspace validity is scalar. Raw diagnostics
include guard roots and are never AD targets. Iteration counts
are not reported because the inherited kernels do not expose reliable counts.
Linear `maxiter` counts GMRES restart cycles, not individual Krylov steps.

## Derivative contracts

- Linear systems use `custom_linear_solve`: both operator and RHS derivatives
  are retained, including transpose solves and higher derivatives. Zero and
  tiny RHS are handled by scaling inside the opaque numerical solve. Forward
  and transposed solves are independently checked using the true residual.
- `solve_hermitian` has one explicit `EigenResponseConfig`: `eigenvalues`
  differentiates isolated energies while returning stopped diagnostic vectors; `eigenpairs` also
  supplies isolated vector response; `subspace` returns the projector action
  on optional probes and the selected energy sum, including internal degeneracy.
  All targets share one forward solve and one implicit invariant-space response
  core (rank one for an individual state). Its first tangent is the projected
  Sylvester equation; the nonlinear local residual preserves nested response.
  Isolated energies and invariant cluster observables have small-matrix
  second/third/fourth-order tests, including exact internal degeneracy. This
  does not extend the derivative contract of RPA, non-Hermitian EOM, or every
  downstream electronic-structure method.
  Forward values/vectors and first energy derivatives do not invoke a response
  solve. A frame derivative or second energy derivative activates the implicit
  root and its configured linear-solver capacity/convergence checks.
- Subspace requests expose `projection` and `eigenvalue_sum`; their `values` and
  `vectors` are None. Stopped `raw_*` fields include guard diagnostics. Individual
  state requests check all internal and boundary gaps; subspace requests check
  only the external boundary. Unresolved prerequisites produce NaN derivatives.
  See [the derivation and boundary policy](DEGENERACY.md),
  [migration plan](UNIFIED_EIGEN.md), and
  [example](../../../examples/solvers/degenerate_subspace.py).
- Legacy `EigenSolverConfig` AD fields (also used by RPA) remain honored when
  the explicit `response` argument is omitted. Mixing nondefault legacy controls
  with an explicit response raises an error. No independent projector or
  isolated-vector AD entry point/forwarding module remains.
- Failed eigenpairs remain inspectable; their first derivatives are NaN. Failed
  linear or adjoint solves return NaNs. Residual predicates stay inside opaque
  linear solves so that the tangent map can still be transposed correctly.
- Legacy RPA energy response uses the indefinite metric. The real structured
  Davidson and complex dense paths retain eigenvalue-only response with stopped
  X/Y. RPA roots must be isolated, real-frequency and of positive metric norm.
- `solve_stable_rpa(A,B,config=EigenSolverConfig(method="dense",...))` adds a
  bounded real symmetric reference path with isolated X/Y response. It requires
  positive-definite A-B and A+B and uses the Cholesky-Hermitian reduction, not
  symmetrization of the doubled RPA matrix. Both the reduced and reconstructed
  physical residuals must pass. `RPAResult` reports values, column X/Y with
  `X.T@X-Y.T@Y=I`, residuals, convergence, stability and response validity, plus
  `min eig(A-B), min eig(A+B)`. Invalid stability returns NaN physical outputs.
  Internal/boundary degeneracy invalidates derivatives of the whole requested
  root set; a smaller isolated prefix can be requested. The default config uses
  vector response; explicitly supplied configs honor their gradient_mode.
  `eigenvalue_only` stops both X/Y, including their reconstruction dependence.
- `solve_rpa(A,B,config=EigenSolverConfig(method="davidson",...))` accepts real
  symmetric matrices or `LinearOperator` actions and diagonal estimates. It
  uses a paired Davidson basis, a projected H/J pencil, and a metric-constrained
  checked GMRES adjoint for isolated X/Y response. No full physical matrix is
  formed. Stability margins are lowest Ritz estimates with explicit residuals;
  `stability_certified=False` distinguishes them from dense full-spectrum checks.
  `response_valid` checks primal/gap eligibility; adjoint convergence is checked
  when AD is requested and failure produces NaN. Dense dispatch reuses
  `solve_stable_rpa` and enforces its dimension cap. See the
  [metric derivation and limitations](../bse/MATRIX_FREE_BSE.md).
- By default real RPA vector derivatives batch up to eight independent GMRES solves.
  Each root keeps its frequency shift, diagonal preconditioner, Krylov basis,
  retries and true-residual check. Direct solves remain sequential. The batch
  shrinks to target 64 MiB of estimated Krylov workspace, with at least one
  root per batch. An operator can further restrict the width with
  `LinearOperator.max_response_batch`. Restricted Casida and NAC projector
  responses use the TDHF action's planned vector batch size for this limit.
  The Krylov estimate excludes physical operator scratch, outer cotangent
  batches and compiler or allocator memory. It does not cap VRAM.
  For a complete cluster with metric \(J\), frame \(U\) and
  \(Q=I-UU^T J\), the augmented response operator is
  \(Q^T(H-\omega_i J)Q+(JU)(JU)^T\). The symmetric real pencil \(H\)
  makes the augmented operator self-transpose. Reusing this action in reverse
  mode retains the negative-frequency modes. The signed Davidson operator
  \(JH\) itself need not be symmetric.
- For a shared response space, pass `LinearSolverConfig(method="block_gmres")`
  via `solve_rpa(response_config=...)`, `EigenResponseConfig(linear_config=...)`
  or `nac.projector_jvp(linear=...)`. Every shift uses the same trial panel
  and its Hamiltonian image. Each shift retains its own metric term, gauge
  and image QR, requiring \(O(np^2m)\) history for a tile of \(p\) roots.
  The RPA width limit also applies here. A split tile still projects against
  the entire cluster. Isolated roots use rank-one gauges. The Hermitian
  subspace chart diagonalizes only the small projected Hamiltonian inside
  the numerical solve. Its implicit derivative uses the full chart residual.
- `EigenSolverConfig(recycle_size=r)` exports at most \(r\) recent Davidson
  columns, their images and an active mask in `result.search`. The default
  is zero. For RPA, the images use the symmetric \(H\) on stacked \([X;Y]\)
  columns. At fixed geometry, iterative response uses a small projected
  inverse built from those images. It requires no fresh product on the
  saved columns. Convergence and gap tests still use the physical operator.
  Extra projections can cost more than they save for cheap operators.
- Across geometries, pass transported amplitudes as `initial_vectors` and
  transported **vectors only** as `initial_search` to `solve_hermitian` or
  `solve_rpa`. With both arguments the solver builds a guarded starting
  block and refreshes every image. For molecular geometry scans and surface
  hopping, [the moving-surface interface](../dynamic/README.md#electronic-reuse-and-response)
  performs orbital transport and invalidation. Keep separate seeds per
  trajectory. Reset them when the model or excitation window changes.
- For up to eight available positive-frequency Ritz vectors \(R\), the
  GMRES preconditioner uses their metric projector. With \(V=JR\),
  \(Q_R=I-RV^T\), it applies
  \(Q_R |D|^{-1} Q_R^T + R\,\mathrm{diag}(w)\,R^T\)
  using a floored shifted diagonal \(D\). The target gauge directions have
  unit weight. Separated external roots use their signed reciprocal gaps.
  The small-gap safeguard affects only preconditioning. In particular, no
  gap inside a joint target cluster is inverted. The physical equation
  still projects out only the target, so coupling to recycled external
  roots remains in the response. Larger frames retain diagonal scaling.
  The NAC projector can supply already solved lower modes without another
  eigensolve. This recycling is local to the current geometry.
- Each GMRES attempt checks the physical residual after restoring the
  right-hand-side scale. The accepted candidate carries its residual norm
  and image norm into the final tolerance check. A batch with only zero
  right-hand sides skips Krylov iteration and still checks the action at
  zero for invalid input. These numerical decisions stay inside the
  implicit solve, including in transpose mode.
- The real RPA Davidson search used by full TDHF/TDDFT and `solve_rpa`
  mixes a reproducible Gaussian component into each low-gap cold guess
  before orthogonalization. Its RMS norm scales with the square root of
  the relative residual tolerance, bounded between `1e-3` and `0.1`.
  A complete starting basis needs no perturbation. This allows a
  disconnected symmetry sector to enter even when the diagonal guesses
  alone span exact higher modes. The reference operator is unchanged.
  The search refines up to two extra positive Ritz pairs, limited by the
  initial block and space for a correction block after restart. These
  directions do not enlarge the returned arrays or enter the loss.
  The separate response guard in `solve_rpa` still tests the boundary gap.
  The distinction between trial and requested roots follows
  [PySCF's real response solver](https://github.com/pyscf/pyscf/blob/v2.13.0/pyscf/tdscf/_lr_eig.py#L535-L697).
  A small residual verifies an eigenpair, but cannot establish global
  ordering in an unvisited subspace. For sensitive spectra, compare the
  lowest roots with a wider run or a bounded dense reference and include
  complete multiplets when differentiating intensities.
- When an RPA action declares fixed linear X/Y symmetry, Davidson can reuse
  the images of the search directions. At a restart, let \(V,W\) be the old
  paired basis and \(X,Y\) the reorthogonalized retained vectors. Project
  \(X\pm Y\) onto \(V\pm W\) and apply those same coordinates to the
  cached image sums and differences. A rank loss or failed reconstruction
  triggers a fresh product. The stopping test uses a fresh physical residual
  and the final metric evaluation remains differentiable.
- Always check `response_valid` and convergence before nested differentiation.
  Differentiating a structurally constant invalid tangent can yield zero at
  higher order; a finite higher derivative alone is not a validity certificate.
  This preserves the existing invalid first-response policy without inventing
  derivatives for cut clusters or nonconverged eigenstates.
- `regularized_eigh` preserves the existing SCF gap-broadening policy near
  degeneracy. `inverse_sqrt` differentiates the matrix function through a
  Sylvester equation at repeated positive eigenvalues. Existing SCF second,
  third and mixed derivative contracts are retained.
- `attach_root` and `implicit_fixed_point_solution` attach the residual-based
  derivative to a supplied converged solution. The callback minimizer retains
  its actual unrolled trajectory; domain-level policy chooses between implicit
  and unrolled modes. Regularization changes the response problem and remains
  explicit rather than a silent numerical fallback.
- `stationary_value(function, solution, parameters)` evaluates a variational
  scalar objective with its envelope derivative. The caller supplies a
  stationary coordinate chart: if `dE/dz=0`, then `dE/dp=partial E/partial p`.
  The state is still differentiable inside that partial derivative, so higher
  response includes `E_pz dz/dp`. Constraints depending on p must be in the
  callback; raw constrained AO orbitals/densities are not stationary coordinates.
  Checked implicit orbital SCF applies this rule only to the final total energy,
  keeping overlap transport/Pulay terms in the callback. It avoids a spurious
  first-energy adjoint driven by numerical stationarity noise near a zero mode.
  Optimizer callbacks, density/orbital response, explicit trajectories and
  unchecked implicit behavior are unchanged. Higher or nonvariational state
  observables still require successful, physically defined response solves.

TD-SCF signatures, thresholds, positive-root selection and tuple layouts are
preserved. Unified Hermitian guesses also explore disconnected invariant sectors
that purely diagonal legacy guesses could miss. CI and TDA-BSE keep unfiltered
lowest-root selection; TDA explicitly requests the spectral lower bound. Invalid symmetric/RPA
eigenvalue derivatives now follow the shared NaN policy. The generic public
Hermitian API does not filter negative eigenvalues: stability analysis and CI
must retain those roots.

## Validation and further work

Tests cover nonsymmetric linear systems and transpose derivatives; zero/tiny
RHS; JIT/vmap; isolated-root energies and vector response; unconverged states;
real/complex structured RPA energy derivatives; SCF higher-order response;
and preservation of CI, TD-SCF, DIIS and physical stability calculations.
Run with CPU and float64:

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 \
python -m pytest -q tests/solvers tests/ci tests/test_tddft_eigensolvers.py \
  tests/test_scf_higher_order.py tests/test_scf_implicit_and_xc_energy.py
```

Real isolated non-Hermitian pair response and the invariant-cluster mode
below use shared implicit solves. Variable-metric subspace response remains
outside these contracts. Hermitian higher response assumes a fixed real
Euclidean metric, fixed selected rank and a resolved external spectral gap.
The present RPA implementation is not a generic non-Hermitian EOM solver.
GPU behavior has not been validated in this migration.

## Symmetric tensor-sum inverse

`solve_tensor_sum(factors, rhs)` solves the sum of symmetric matrix actions on
the corresponding tensor axes. Factor k must have shape
`(rhs.shape[k], rhs.shape[k])`. It returns the solution, true residual norm,
convergence and minimum absolute Cartesian eigenvalue sum. No full Kronecker
matrix is built. The small-factor spectral bases are numerical factorizations;
`custom_linear_solve` differentiates the live operator and RHS, including when
individual factors have repeated eigenvalues.

The full tensor-sum spectrum must be resolved above `denominator_tol`. This
generic solver does not infer physical symmetry sectors or apply a pseudoinverse.
Invalid factors or failed primal/tangent/adjoint residual checks produce invalid
solutions. Storage is proportional to the full RHS tensor and factor matrices;
callers remain responsible for their tensor allocation budget. CC's opt-in
semicanonical triples path supplies such a budget. See
[`cc/SEMICANONICAL.md`](../cc/SEMICANONICAL.md).

## Generic non-Hermitian dense and Davidson solvers

`solve_nonhermitian(A, config=NonHermitianSolverConfig(...))` accepts a real
square matrix or `LinearOperator` without symmetrization. `method="dense"`
(default) has `max_dense=256`; `method="davidson"` bounds the search space with
`max_space=40`, `maxiter=100`, `guard_roots=1`, `seed=0`. Supply an operator's
approximate diagonal for preconditioning, or omit it for residual expansion.
Default diagonal guesses receive independent small full-support perturbations;
`initial_vectors` preserves explicit guesses and adds seeded exploration.
If preconditioned corrections are all dependent, raw residuals expand the basis.
The transposed action uses `operator.T`, which can be derived by JAX.

Both methods return left/right vectors with `L.T @ R = I`, true residuals,
conditioning, spectral gaps and first-order energy response. Iteration/restart
counts, guard residuals, and `spectrum_complete` expose what was computed.
Davidson rejects convergence if guard roots fail, uses O(n*m+m²) storage and
never silently materializes a physical dense matrix or falls back to dense.
Its projected roots/gaps are **estimates**, not a global spectral ordering or
isolation certificate when `spectrum_complete=False`. `response_valid` is then
conditional on the selected branch being isolated outside the sampled space.
This matches the explicit partial-spectrum boundary used by iterative RPA.

Isolated real eigenvalue JVP/VJP uses `d omega = L.T (dA) R`. Numerical vectors
and raw spectra have stopped AD. Complex selected roots have NaN real outputs;
negative real roots remain selectable. Failed requested/guard residuals,
observed unresolved gaps or excessive conditioning invalidate derivatives for
the complete requested set. The default rule provides only first-order energy
response. Opt-in isolated-pair and invariant-subspace responses use shared
implicit solves. The caller owns CC amplitude response and sector interpretation;
see [EOM-CCSD](../cc/eom/README.md).

Real clusters unresolved at matrix-scaled roundoff are represented by real
left/right SVD null-space bases. Their full cluster overlap is solved before
truncating requested roots, so a conjugate numerical representation cannot lose
rank merely by taking real parts. This repair occurs in the projected matrix for
Davidson and the bounded physical matrix for dense solving. It preserves the
original eigenvalues and all physical residual/conditioning checks; it is not
Hermitianization, a pseudoinverse, or a new degenerate-root AD policy.


## Independent scalar roots

`solvers.nonlinear.solve_scalar_roots(function, x0, config=ScalarRootConfig(...))`
uses safeguarded Newton iterations. Newton obtains
slopes by JVP and backtracks when a trial increases the residual. Each
component must depend only on its own trial value. Coupled systems use the
general nonlinear interfaces. The result includes per-lane convergence and
iteration counts and batch evaluation counters. `scan=True` permits explicit
trajectory AD. The molecular GW layer owns spectral seeding, branch selection
and implicit derivatives. See [QP usage and validation](../gw/QP_SOLVERS.md).

## Real non-Hermitian invariant clusters

`solve_nonhermitian(A, response=EigenResponseConfig(target="subspace"),
probes=q)` returns a `NonHermitianSubspaceResult`. Its differentiated outputs
are `projection=P@q` and `eigenvalue_sum`; `probes=None` requests only the trace.
The probe can be a vector or a column matrix. The oblique projector P need not
be symmetric. `values`, `right_vectors` and `left_vectors` are None; numerical
eigenpairs remain available in the entirely stopped `raw_result` for proper-
subspace requests. The existing
result layout and isolated-root defaults are unchanged when response is omitted.
Mixing explicit response with `vector_response`/`response_config` raises.

A proper selected cluster must be complete, real and semisimple, with a resolved
external boundary. Internal degeneracy is allowed. The numerical left/right
spans, overlap conditioning and QR-rebased block residuals must pass before
response is valid. Davidson's boundary uses converged local Ritz/guard roots;
it is not a global spectral certificate. Complex, rank-deficient, defective or
cut clusters retain inspectable numerical diagnostics and invalid derivatives.
The full space instead gives P=I and trace(A), using bounded true operator
actions without an eigenvector chart, including finite Jordan examples. Its
raw spectral arrays are empty, `spectrum_complete=False`, and iteration/subspace
counts are zero because no numerical eigensolve is performed.

The shared coupled implicit roots retain first and second response. Direct
capacity in `response.linear_config.max_dense` is n*k+k*k for each coupled
root, rather than n per requested state;
GMRES avoids that dense Jacobian. Required frames, arbitrary probe batches,
known operator scratch and both root phases share the caller's original MB
budget. This is declared-array planning, not an RSS/VRAM cap. See the
[derivation](DEGENERACY.md#non-hermitian-invariant-subspaces) and
[executed example](../../../examples/solvers/nonhermitian_subspace.py).
