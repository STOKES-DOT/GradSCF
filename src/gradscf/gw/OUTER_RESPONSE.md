# Molecular GW outer implicit response

`evgw_cd_restricted`, `evgw_cd_unrestricted`, and `qsgw_cd_restricted`
accept `differentiation=SCFDifferentiationConfig(mode="implicit")`.
The default remains the existing eager forward iteration. The opt-in path
compiles the numerical iteration, stops its trajectory, and attaches
`solvers.nonlinear.attach_root`; its JVP and transpose VJP use the shared
checked GMRES solver. `diff_mode` alone does not enable outer response.

For evGW, the differentiated variable is the full alpha/beta QP spectrum
(or the restricted spectrum), while the original mean-field spectrum,
coefficients, densities, and integrals are external parameters. The equations
are

```
R_p(E; theta) = E_p - e_mf,p(theta) - delta_v_p(theta)
               - Re Sigma_p(E_p; G(E, theta), W(E, theta)) = 0.
```

Unrequested orbitals instead obey `R_p = E_p - e_mf,p`; this preserves their
mean-field input response without singular zero rows. `update_w=False` gives
evGW0 for both references. W0 is fixed across the outer iteration but retains
its parameter response, including dependence on the initial spectrum. Both
paths reuse the static and imaginary-axis projections within a solve.
The real-axis residue frequencies follow the current G poles.
An empty or full spin sector contributes no charge transitions.
Its one-particle levels still respond to the other sector through W.
Occupation gaps are checked separately within each mixed spin sector.

For restricted qsGW, the differentiated variable is the upper triangle of
a real symmetric effective Fock matrix in the fixed initial MO frame C0.
The residual is `F - F_qsGW[F; theta]`. Each map diagonalizes F and rebuilds
the occupied density, Hartree/exchange potential, G, W, and the mode-A static
correlation potential. The root therefore includes the orbital rotations
and induced density response. This avoids a redundant eigenvector-gauge
root. C0 must satisfy `C0.T @ S @ C0 = I`; it defines the metric and retained
subspace, and the code retains its dependence in transformed integrals and
returned AO coefficients. C0 need not be Euclidean-orthogonal. Pure rotations
of a complete initial frame leave physical energies and AO densities invariant.

For molecular qsGW, `qsgw_cd_restricted(..., diis_space=6, damping=.45)` and
`GW(mf, method="qsgw", diis_space=6, damp=.45)` mix the entire effective
Hamiltonian in the fixed `C0` frame. Let `G(F)` denote the mode-A Fock update.
Each step evaluates `G` once and stores the damped trial
`F + (1 - damping) * (G(F) - F)` and its undamped error `G(F) - F`. The
shared DIIS solver minimizes the Frobenius norm of the combined errors.
Packing the upper triangle with a factor of `sqrt(2)` on off-diagonal
errors preserves this metric. Eager checkpoints retain the packed Fock
matrix and both DIIS rings. A history of one gives plain matrix damping.
The default `diis_space=0` retains the original eigenvalue damping.

Convergence still requires small undamped Fock, eigenvalue and AO density
changes in the evaluated state. Implicit derivatives use the original root
`F - G(F) = 0` and are independent of the numerical history at a given
isolated solution. Different starting points or mixing parameters may find
different solutions. See `tests/gw/test_qsgw_diis.py` for JVP, VJP, finite
difference and continuation checks.

The current qsGW response still differentiates the diagonalization inside
the static map and the returned orbital coefficients. It requires **all**
orbital eigenvalues to be isolated by more than
`1e-8 * (1 + max(abs(energy)))` Ha. Degenerate occupied or virtual manifolds
are explicitly rejected even when a density observable could admit a
spectral-block derivative. No arbitrary eigenvectors or regularized energy
denominators are differentiated at degeneracy. Initial energies only seed
the converged root. Real molecular inputs are required.

Forward nonconvergence raises, including compiled execution through a JAX
callback. Only unregularized converged-state response is accepted. Linear
solves check their actual primal/transpose residuals and return NaN response
when unresolved (including tested singular outer systems). As with other
local implicit methods, validity assumes a locally isolated solution and
unchanged occupation/residue branches. The convergence test certifies the
chosen finite contour grid, not basis/grid completeness. Periodic evGW outer
response and unrestricted qsGW are not added by these molecular paths.

Occupation labels stay fixed. Every updated spectrum must have a finite
positive gap between the lowest virtual and highest occupied level; ordering
and degeneracies inside a sector do not change that test. The evGW residual
also requires a finite positive local fixed-G/W slope on computed levels.
This slope is a validity check, not the full evGW response: the attached
outer Jacobian includes the changes of G and W. The numerical forward
closures and captured parameters are stopped before attaching that Jacobian,
so reverse mode does not traverse their dynamic iteration loops.

`tests/gw/test_gw_outer_response.py` compares CPU float64 compiled JVP/VJP
against central differences of independently reconverged eager solutions.
It covers initial-spectrum and individual DF-factor perturbations, separate
spin perturbations, W0 dependence, selected orbital windows, qsGW energy and
AO-density response, non-Euclidean initial frames and frame rotations,
nonconvergence, degeneracy rejection, and a singular outer response oracle.

The tests also compose unrestricted G0W0, evGW and evGW0 with spin-conserving
BSE and differentiate an excitation-energy/oscillator-strength objective.
The independent check reconverges the eager GW calculation at both finite-
difference points; it does not reuse the converged central screening matrix.

[The H2 example](../../../examples/gw/implicit_response.py) compares implicit
and reconverged finite-difference HOMO derivatives for all three restricted
outer methods. It uses native GradSCF HF once, then varies the AO factor scale
at fixed starting HF arrays; the derivative is not a nuclear or HF response.

End-to-end unrestricted G0W0/evGW/evGW0-to-BSE tests also differentiate a
lowest excitation plus oscillator strength through the QP spectrum, its actual
screening spectrum, both spin MO frames, and the electron-hole kernel. These
use genuine unequal occupations `(2, 1)` and a single AO-factor perturbation.

## Preconditioning the implicit CD response

Set `response_preconditioner=True` on the restricted drivers
`evgw_cd_restricted` (evGW or evGW0) and `qsgw_cd_restricted` with an
implicit `SCFDifferentiationConfig`. The same switch is available in
`gradscf_tools.gw_response.MolecularGW`. It defaults to false. Measure
the cost including setup, which may outweigh the savings for small or
well-conditioned systems.

The energy block retains the rapidly varying real-axis residues. With
`R(E) = E - base - Re Sigma(E)`, let `K` contain the derivatives of the
retarded part of the residue for the selected rows. Each pair uses two
ordered vertices and a complex symmetric dielectric `D = I - Pi`.
For `y_l = solve(D, l)` and `y_r = solve(D, r)` the bilinear derivative
is `y_l.T @ dPi @ y_r`. The transpose is algebraic. The calculation
uses the frequency shift from both external and internal levels and
the screening gap shifts from all transitions. For evGW0 the latter
are absent from the state Jacobian. The full parameter derivative
still includes the response of the reference screening.

For selected indices `T` the inverse maps a vector `v` to
`v + scatter_T(solve(I - K[:, T], K) @ v)`. Unselected rows are the
identity, and their columns can still affect the selected levels.
The energy panel uses O(len(T) * nmo) storage. A nonfinite approximate
inverse disables this energy correction. Convergence is always checked
against the original equations.

For qsGW the diagonal part of a Fock trial in the final orbital frame
uses this energy correction. Its occupied-virtual part also induces
`dD_ia = 2 dF_ia / (E_i - E_a)`, with the transpose block filled by
symmetry. One `J[dD] - K_exchange[dD]/2` update is added in the reference
frame. This requires one additional MO RI buffer. The linear solver
uses the transpose of the entire preconditioner in the actual packed
coordinates, including the map between frames.

The preconditioner is a stopped numerical aid. Both the JVP and the VJP
retain the complete CD residual, including the imaginary-axis quadrature
and static subtraction. An unconverged primal or adjoint remains invalid.
The approximation makes no assumption that a labeled branch remains
differentiable at a pole crossing or at an orbital degeneracy.

## Coupled evGW branch seeds

`gw.evgw_branch_seed` is an optional FP64 numerical initializer for
restricted, real, all-orbital evGW. Supply the same canonical arrays, real
symmetric RI factors of shape `(naux, nao, nao)`, frequency count and positive
broadening as the production solve. For example, `inputs` below contains
`mo_energy`, `mo_coeff`, `nocc`, `df_factors`, `fock_matrix`, `hcore_matrix`,
`density_matrix`, and optionally `v_mf_matrix`.

```python
from gradscf import gw, scf

controls = dict(nw=100, eta=1e-3)
seed = gw.evgw_branch_seed(**inputs, **controls, initial_guess=qs_result.mo_energy)
result = gw.evgw_cd_restricted(
    **inputs, **controls, initial_guess=seed, update_w=True, tol=1e-9,
    max_iter=100, damping=.3, diis_space=8, response_preconditioner=True,
    differentiation=scf.SCFDifferentiationConfig(tolerance=1e-9, max_iter=100, restart=40),
)
```

The host solver starts at the supplied estimate or the mean-field levels.
Each coupled trial updates both G and W. The direct-RPA spectral representation
reuses the CD quadrature, static subtraction, half-pole rule and asymmetric
broadening. If the coupled residual or fixed-G/W slope check fails, local
scans target offending levels. Each scan holds G and W fixed, refines
upward crossings by [Brent's method](https://maths-people.anu.edu.au/~brent/pub/pub005.html)
and ranks acceptable roots by local Z. The repair scan separates the
two sides of each moving contour boundary, checks the half-pole itself
and reuses sampled endpoint values. A sign change across the boundary
alone cannot justify an interval solve.
All levels are then solved together again. Defaults allow four repair
sweeps with 1301 points over ±0.115 Ha. Neither a local scan nor successful
residual checks prove a unique or globally dominant solution.

At a neighboring geometry use `previous=result.mo_energy` in place of
`initial_guess` after matching the orbital labels. Continuation disables
branch reselection and rejects shifts above `max_shift` (default 0.05 Ha).
A small shift alone cannot certify branch continuity. Inspect the orbital
overlaps, QP weights and finite-difference step dependence near crossings.

### Full-space direct RI continuation

The default `backend="spectral"` uses CPU pole expansions, with a default
cap of 256 occupied-virtual pairs. For larger systems choose
`backend="direct"`. This path uses the full RI projection and native CD
residual on the selected JAX device, with no transition-space eigenbasis.
The dense correction block has one row per orbital. The memory planner
also budgets the RI vertices, projected imaginary panel and retarded work.

```python
tracked = gw.evgw_branch_seed(
    **next_inputs, **controls, previous=result.mo_energy, backend="direct",
    retarded_config=gw.RetardedBatch(size=4), max_shift=0.05,
)
```

The direct iteration corrects the coupled residual with the retarded
energy-block inverse used in the implicit response. Every new spectrum
gets fresh screening. Continuation rejects a step outside the allowed
shift. Without `previous`, failed lanes can undergo the same bounded
local scan as in the spectral search, reusing the projected imaginary
panel while recomputing the moving retarded terms. The scalar bracket
control is on the host. The two numerical searches can find different
positive-weight solutions starting from the same approximate spectrum.

Generate seeds outside JIT and AD. Both backends check `max_memory` in
decimal MB and raise on unresolved roots. Always recheck the native evGW
driver's convergence, masks and weights. Its solution carries the implicit
response. A numerical seed provides no gradient.


## External parameter continuation

A geometry or model parameter changes the reference Hamiltonian. The
[host tracker](api.md#tracking-an-evgw-branch-across-geometries-or-parameters)
follows a line segment $p(t)=p_0+t(p_1-p_0)$, using the original
molecular evGW₀ or evGW driver at each point. The state stored at
an accepted point determines the next trial. Warm-started adaptive
solves build the local inverse from the requested spectrum and omit the
cold predictor, branch scans and promotion logic from their JAX trace.

For each spin, form $M=C_0^T S_{01} C_1$ with the AO cross overlap.
Maximize the sum of squared absolute overlaps over one-to-one assignments
within the occupied and virtual sectors separately. The assignment
$\pi(j)$ indexes the earlier frame for each trial orbital $j$. Check for
competing assignments and changes to the requested windows. For a rotated
multiplet, take the smallest singular value of the complete matched block.
Joining the near-degenerate partitions from both frames also covers a
split or merge. A scalar seed in a mixed block is permitted only when the
spread in the diagonal QP corrections is within the gap tolerance and the
weights are compatible. A general matrix cannot be transported from its
diagonal alone. Well resolved signed permutations retain the individual
corrections.

For an isolated orbital the trial energy starts at

$$
E^{\rm seed}_{1j}=\epsilon^{\rm MF}_{1j}+
  E^{\rm QP}_{0,\pi(j)}-\epsilon^{\rm MF}_{0,\pi(j)} .
$$

An optional `initial_tangent` reuses the starting response
$\dot E_0 = -F_E^{-1} F_p (p_1-p_0)$ of the full QP spectrum. For a
trial at fraction $t$ from the start, the predicted energy is
$E^{\rm QP}_{0,\pi(j)}+t\dot E_{0,\pi(j)}$. The tracker rescales the
same tangent on retries until the first step is accepted. It uses
ordinary transport for mixed blocks, a prediction farther than
`max_shift` from the ordinary seed, or an inverted occupation gap.
Frozen orbitals follow the new mean field. All later steps, including
the reverse solve, use ordinary transport. This keeps the return check
independent of the predictor and avoids using a stale tangent.

The test bounds the maximum change in $E^{\rm QP}-\epsilon^{\rm MF}$
and the largest of $Z_1/Z_0$ and $Z_0/Z_1$ on all computed levels.
Unrequested rows remain at the current mean-field values. The ordinary
QP residual, convergence mask and positive partial slope are required.
The optional return check transports the candidate corrections back to
the last accepted frame, solves that frame again, and requires a maximum
QP energy difference of at most eight times the requested residual
tolerance. The checker reuses the reference inputs for the return solve.
An unsuccessful step is bisected. Neither its energy vector nor its
permutation can replace the accepted state.

The checks are local. A reversible step does not prove branch uniqueness,
and an inverse slope can exceed unity at finite broadening. A small step
can still change the solution. Report sensitivity to step size and the
window choices. At a fold or an unresolved orbital assignment the path
can fail explicitly. Use the final numerical energy only as a stopped
seed for a fresh differentiable endpoint evaluation. The implicit
Jacobian still includes the response of the active Green and screening
levels, including the reference W₀ response. Canonical orbital
differentiation in the geometry adapter still requires isolated
eigenpairs. The tracker provides no derivative for an arbitrary basis
inside an exactly degenerate subspace.

## Optional continuation in correlation strength

Use `continuation_steps=N` on restricted evGW, evGW0 or qsGW array
drivers, `gw.GW` or `MolecularGW`. The default zero keeps the ordinary
iteration. For example, the following calculation requires a converged
restricted mean field with an RI source.

```python
calculation = gw.GW(mf, method="evgw", continuation_steps=4,
                    max_cycle=100, conv_tol=1e-8).density_fit().run()
```

For a selected evGW level the intermediate equation is
`E - epsilon_mf - delta_v - lambda * Re Sigma_c(E) = 0`. Excluded levels
remain tied to the original mean-field values. In evGW0 the screening
energies remain fixed. The first predictor uses the correlation self-energy
at the exchange-only spectrum. A pole-Jacobian preconditioner accelerates
corrections. Validate the full residual and the partial slope at fixed G/W,
`1 - lambda + lambda / Z`, at each accepted point.

For qsGW the start is a self-consistent HF matrix in the fixed MO frame.
The first predictor freezes that density and adds the scaled mode-A
correlation matrix. Corrections recompute the orbitals, density and
screening. Acceptance checks Fock, energy and density errors.

With the default `continuation_method="coupling"`, subsequent predictions
extrapolate the two last accepted states. The maximum step is 1/N. Excessive correction or nonconvergence halves the step
with bounded retries. The iteration cap applies to each corrector. A
failed path raises an error. A supplied evGW initial guess or a partially
resumed outer iteration is incompatible with continuation.

The trajectory is numerical. At lambda=1 the code rechecks the original
unscaled model and attaches its usual implicit derivative when requested.
These local tests neither establish global uniqueness nor continue around
folds. Compare endpoints at two step sizes before interpreting a sensitive
spectrum or finite difference. Report any branch differences separately.

### Pseudo-arclength with bordered Newton–GMRES

```python
from gradscf import gw

obj = gw.GW(mf, method="evgw", continuation_steps=8,
            continuation_method="arclength", max_cycle=50, conv_tol=1e-9)
obj.density_fit().run()
trace = obj.result.continuation_trace
print(trace.coupling[trace.accepted])
print(trace.min_qp_slope[trace.accepted])
```

For restricted evGW, evGW0 and qsGW, a positive
`continuation_steps=N` with `continuation_method="arclength"` sets an
initial and maximum **path length** of 1/N. The number of accepted
points is adaptive. Zero continuation steps keeps the original solver
and is incompatible with an explicit arclength request.

Let $y=(x,\lambda)$, with $x$ the QP energies or the upper triangle of
the effective Fock matrix in the initial orthonormal MO frame. Energies
are in Hartree. Use the Euclidean metric for the spectrum and the
Frobenius metric for the packed matrix (weight two on off-diagonals).
The coupling has unit weight. Normalize the initial predictor and
subsequent accepted secants in this metric $M$. For tangent $t$ and
length $h$, take $p=y+h t$ and solve

$$
\begin{pmatrix}
 F_x & F_\lambda \\
 (M t)_x^T & (M t)_\lambda
\end{pmatrix}
\delta y =
-\begin{pmatrix}
 F(x,\lambda) \\
 t^T M (y-p)
\end{pmatrix}.
$$

The parameter can decrease along a return leg. On the final crossing
the last equation pins the coupling to one. The implementation applies
the augmented Jacobian by JVP and uses the shared GMRES solver with a
pole-based preconditioner. The residual test uses the full unscaled
linear system. The corrector shortens residual-increasing Newton steps,
bounds the total correction to half the predictor length and retries
rejected points at a shorter step. For very small steps the local
tolerance tightens with the squared length to resolve curvature. The
attempt limit is 8N+24. A failed path raises an error. There is no
automatic switch to an unrelated solution.

The continuation corrector has its own safeguards. Damping and DIIS
are used when forming the qsGW exchange anchor. They do not control
the bordered step. Each evGW trial with a converged numerical residual
must also pass the positive fixed-G/W slope check. For qsGW the
linearization requires isolated orbital levels. Full-strength endpoint
checks and the original implicit response still apply. The path is
stopped under AD. A regular augmented system at a simple fold does
not certify a regular fixed-parameter derivative there.

Inspect `result.continuation_trace` for the attempted couplings, accepted
mask, residuals, arclengths, correction norms, Newton counts, final
linear residuals and predictor coupling components. The mask
`corrector_converged` precedes physical selection. In evGW the smallest
partial slope and its zero-based orbital index are recorded on converged
trials. The sentinel for an unavailable index is −1. Unused scalar slots
are padded with NaN. Always compare step sizes, matched orbitals and
physical observables before treating two paths as the same branch.

For the regularity of the augmented Jacobian at a simple fold and the
relation to GMRES, see [Dickson, Kelley, Ipsen and Kevrekidis,
SIAM J. Numer. Anal. 45, 263–276 (2007)](https://ipsen.math.ncsu.edu/ps/sinum65438.pdf).


### Coupling and broadening

Optionally add `continuation_eta=0.02` (Ha) to an arclength calculation
with, for example, `eta=0.001`. The numerical path prescribes

```math
\eta(\lambda)=\eta_{target}+(1-\lambda)(\eta_{start}-\eta_{target}).
```

This constraint closes the two-parameter problem. The JVP in the bordered
operator includes the induced width change. The slope check holds the
current width, G and W fixed. At full coupling the original target width
is used for the residual and for implicit response. A smoother intermediate
model can change the branch. Compare several paths and retain failed
attempts. No supplied starting width guarantees a physical endpoint.

For four-center evGW and evGW0, represent the transition interaction by
V and the diagonal propagator by D. For P = (I − DV)⁻¹D, the differential
is (I − DV)⁻¹ dD (I − VD)⁻¹. The pole preconditioner uses the transpose
of the checked transition solve with ordered left and right vertices.
The full residual JVP and VJP still include the smooth terms. The
four-center route accepts packed ERIs, a full ERI or a native direct basis.


## Adaptive evGW prediction and correction

For real molecular references, `ev_solver="adaptive"` prepares the bare
transition matrix and the ordered couplings to requested orbital pairs.
Let the transition gaps be d, the transition interaction V and the pair
vertices C. Diagonalize the real dRPA matrix
`diag(d²) + 4 sqrt(d) V sqrt(d)` to obtain modes Ω and form squared
couplings from `U.T @ (2 sqrt(d) C)` divided by `2 Ω`. The predictor reuses
these for evGW0 and refreshes them for evGW.

For UHF and UKS the predictor joins α and β charge transitions, in that
order. Scale each spin OV vertex by $1/\sqrt{2}$ before applying the
restricted dRPA expression. The four-center U driver already folds the
same multiplicity into its transition matrix and pair vertices. Each
external level contracts only its own spin's G poles. The numerical
solver packs the two energy vectors into one state, checks occupied
and virtual labels independently, and restores the original spin and
orbital indices in the response. Only the restricted outer predictor
accepts a rank sequence.

With a rank tuple each predictor starts independently from the same
mean-field spectrum. A supplied initial guess conflicts with that check.
Skip a pair of CD corrections when the predicted spectra differ in max
norm by more than max(2η, 8 tol). Otherwise both physical solves must
converge and their corrected spectra must agree within 8 tol in Ha.
Reuse the higher-rank correction for the next comparison if needed.
The final full rank, when explicitly included, needs only its own
converged physical solve. Exhausting the sequence without agreement
raises an error before a usable response can be returned. The error
can report predictor drift or endpoint disagreement even when the
individual residuals are small. Never mix levels from distinct solutions.
The accepted endpoint gets one implicit response. The iteration counters
sum all attempted ranks, and the reported initial residual belongs to
the last correction. Each attempt has the existing per-rank limits.

For a cold start, the molecular predictor uses the same adjacent-gap
partition as the periodic matrix selector. Group only complete requested
clusters from one spin and one occupation sector. The reference gap
threshold is 1e−6 Ha and the range of the static diagonal
$\varepsilon+\Delta v$ within the group must also be at most 1e−6 Ha.
A resolved static splitting, a partial selection or a warm start keeps
the individual equations. These cutoffs are numerical heuristics for
seed generation and do not identify a molecular symmetry group.

For a group of size d the predictor contracts the normalized trace.
It averages the diagonal self-energies and their derivatives. In the
local peak scan it averages their squared vertices, evaluating each
group once. Members share a numerical trial, while each Green line
and spin contributes separately to screening. In the single-width
model the individual pole equations resume once their maximum residual
is below 0.05η. The final CD solve and its implicit response always use
the original individual equations. The result can therefore have
genuine splittings. The diagnostic [matrix Dyson solve](QP_SOLVERS.md#frequency-clusters-in-the-projected-dyson-equation)
retains off-diagonal self-energies when supplied with explicit signed poles.

Start with up to eight on-shell evaluations at the requested η. Form a
trial with 70% of the raw residual and use the unmixed residual for DIIS.
Reset the history on runaway extrapolation and keep the best tested
spectrum with a positive gap. The ordering follows the on-shell updates
in [MOLGW's EVSC path](https://github.com/molgw/molgw/blob/7d5174ec37eeac8f23811ecd16472c6efde175d1/src/m_selfenergy_evaluation.f90#L579-L606).
Its [screening loop](https://github.com/molgw/molgw/blob/7d5174ec37eeac8f23811ecd16472c6efde175d1/src/m_selfenergy_evaluation.f90#L161-L224)
distinguishes fixed and updated W. The bounded history and safeguards
are local choices. This stage uses the predictor budget.
An explicit warm start bypasses it.

The predictor uses real terms of the form `r y / (y² + width²)`, with
y the external energy minus the intermediate G level and signed mode
energy. The original CD model uses a predictor width of 2η to estimate
the resonant denominator. For `broadening="spectral"` the predictor uses
η, consistent with the single-width pole sum below.

The coupled predictor includes the changes in both the external
frequency and the G poles. Its approximate Jacobian omits changes of W.
The ordinary predictor inspects levels with nonpositive local slopes or
large residuals after eight updates. Large full-window evGW₀ predictors
use the fixed-screening sweep described below. The search uses 129 points in
tiles of 32 and polishes at most twelve upward crossings per level.
A near-zero residual with invalid slope triggers an earlier search.
These finite searches offer no guarantee of a unique or globally
dominant branch. They never remove levels from propagation or screening.

For a full MO window above the streamed-pair threshold, the fixed-W₀
predictor checks the first residual after damped initialization. A group
is suspect if its slope is nonpositive or its absolute residual exceeds
both 1e−5 Ha and 10% of the maximum. The sweep activates only if one
spin channel has more than 16 suspect groups. This choice remains fixed
during the search to avoid unnecessary changes of branch.

The sweep checks after four ordinary updates. It ranks complete groups
by the sum of squared residuals and targets 80% of the total with up to
16 groups, including ties at the cutoff. It also searches all groups
with a slope at or below 1e−10. These choices control computational
effort. They never freeze an orbital or change the CD tolerance.

A G pole at $E_m+\Omega_s$ can resonate with a higher virtual level.
A pole at $E_m-\Omega_s$ can resonate with a deeper occupied level.
The sweep therefore processes virtual levels in ascending energy and
occupied levels in descending energy. A repaired level immediately
shifts its satellites for subsequent searches in that spin channel.
The next coupled evaluation still tests every level. For predictor width
$w$, the local half-window is twice the group's mean absolute residual,
bounded below by $8w$ and capped at 0.07 Ha. The Newton displacement
is limited to $\min(w,0.05\,\mathrm{Ha})$. These restrictions apply
to the predictor. The weak-peak review still uses a common spectrum.

A converged cold predictor reviews weak levels (estimated Z ≤ 0.5)
over ±0.45 Ha. The local scan brackets positive-slope crossings and
bisects when a Newton step would leave its bracket. A peak separated
by more than the predictor width and carrying at least a quarter of the
incumbent weight can set `ev_iterations.competing`. Warm starts, strong
peaks and exhausted predictors can bypass the scan.

The solver considers one joint retry for the four largest relative
weight gains above 5%, retaining ties at the cutoff. Each complete
group occupies one slot and uses its mean slope. The solver excludes
candidates with formal Z > 1 from this automatic step. The predictor
has up to 16 remaining sweeps for the retry, within its original cap.
If convergence or a proposed weight improvement is lost, the solver
restores the entire original prediction and Jacobian. These heuristic
thresholds apply only to numerical initialization. The physical
equation is checked on every requested level. Finite-width inverse
slopes can exceed one and do not define probabilities.

#### Isolated multiplet review

A simultaneous retry can move several Green poles at once. Even when
the equations converge, the strongest peak of one multiplet may move
or the entire trial may fail on a different orbital. After that retry,
the solver may revisit the weakest affected complete multiplet with
estimated $Z\leq 0.5$. A single block of two to nine orbitals is eligible.
Larger groups keep the joint trace prediction. The extra trial uses up
to 16 sweeps within the same overall predictor cap. A warm start skips
both searches.

For this last comparison let $A$ be the static predictor block, $D$
the real diagonal matrix of bath energies and $V$ the signed couplings
to its $d$ target orbitals. The predictor uses the static trace mean times
the identity for $A$. Define

$$
H=\begin{pmatrix} A&V^\top\\V&D \end{pmatrix},\qquad
G_{\mathcal D}(z)=
[zI-A-V^\top(zI-D)^{-1}V]^{-1}.
$$

A spectrally isolated group of poles $I$ carries the central projector
weight $\operatorname{Tr}(P_{\mathcal D}P_I)$. For a complete partition
the weights sum to $d$. A dense arrowhead is unnecessary. At the mean
cluster energy $c$, use the normalized smooth score

$$
m_h(c)=-\frac{h}{d}\operatorname{Im}\operatorname{Tr}G_{\mathcal D}(c+ih)
=\frac{1}{d}\sum_\lambda \operatorname{Tr}(P_{\mathcal D}P_\lambda)
  \frac{h^2}{(c-\lambda)^2+h^2}.
$$

The score lies in $[0,1]$ and is invariant to a common orthogonal
rotation of the central block and its vertices. Squaring the couplings
before constructing the small matrix would lose off-diagonal terms.
The predictor streams at most nine signed columns, then solves one
small complex system. It uses $h=2\eta$ in spectral mode and $4\eta$
for the original CD predictor. These windows are numerical choices.
Overlapping windows cannot be summed as independent pole probabilities.

Evaluate each converged predictor with its own current G and W. The
extra branch must improve the score by more than a relative $10^{-6}$
and increase the candidate's local weight. Reject the whole move if
any other group slope increases by a factor greater than 1.05. A
rejected move restores the previous spectrum and Jacobian. A gain is
local to the chosen window, and nearby satellites can reverse the ranking
at a larger width. The final physical CD equation remains unchanged.

The predictor supplies a starting spectrum and inverse approximation H.
Physical corrections use one CD residual per trial with the selected
width convention and all requested G/W feedback.
Use the requested damping for large corrections and release it for a
decreasing residual with a proposed step smaller than η. The step cap
is 0.05 Ha. If the residual retains at least 80% of its previous maximum,
or at the first nonconverged warm-start step, refresh up to four columns
whose residual exceeds 10% of the largest requested residual.

When a cold evGW₀ prediction exhausts its budget without converging, the solver
keeps the lowest maximum model residual seen on an ordinary sweep,
preferring spectra with all positive partial slopes. The Jacobian follows
the saved spectrum. A competing pole or multiplet trial remains subject to
the separate acceptance and rollback rules above. In evGW the screening
poles move with the levels. The predictor retains its final branch because
a smaller historical model residual can produce a larger physical error.

If the cold CD predictor reaches its cap and the first physical residual
is at least η, start with a per-level step limit of min(η, 0.05 Ha).
Reject a nonfinite or gap-closing trial, or one that increases both the
maximum and Euclidean residual norms. A rejection shrinks the limit and
leaves the retained energy and residual unchanged. It consumes a CD
evaluation without updating the secant history. Reuse any exact column
refresh at the unchanged state. A reduction of the maximum residual by
more than half permits doubling the step limit, up to 0.05 Ha.

For the exact CD Jacobian $J$, coordinate columns $E$ of the selected
levels and approximate inverse $H$, the small block update is

$$
H' = H - (HJE-E)(E^\mathsf{T}HJE)^{-1}E^\mathsf{T}H.
$$

This is the inverse of the approximate Jacobian with those columns
replaced by exact JVPs, when both inverses exist. In particular
$H'JE=E$. The small solve accounts for coupling through the other
levels. No physical orbital is dropped. Keep H if the update is
nonfinite or fails the block residual check. Column actions are additional
work outside the CD trial count.

For all-orbital real RI panels with the usual CD quadrature, the numerical
refresh evaluates the active columns together. For a symmetric vertex b
and complex symmetric dielectric D, set y = D⁻¹b. With fixed vertices,

```math
d(b^\mathsf{T}D^{-1}b)=y^\mathsf{T}(d\Pi)y.
```

One retarded solve supplies all directions for that transfer. The frequency
changes with both Green levels. For evGW the gap changes in both spin
channels enter the charge response. For evGW₀ only transfers touching a
moving level contribute. The smooth imaginary-axis terms and the static
subtraction still enter each active column. Other layouts retain their
existing directional derivatives. This shortcut is confined to the
stopped numerical trajectory. The implicit parameter response retains
the full CD residual, including reference screening and moving vertices.

For a displacement s and residual change y the inverse secant update is
`H ← H + (s − Hy) yᵀ/(yᵀy)`. Skip numerically unresolved changes. Frozen
rows remain tied to the reference. A final CD evaluation checks the
actual residual and each requested partial QP slope. The stopped inverse
can precondition the implicit response. Both the forward and transposed
linear equations retain their full physical Jacobian.

### Full-orbital RI sweeps

For large, real, all-orbital RI calculations with the standard CD grid,
the adaptive cold solver forms the physical on-shell residual and a local
step matrix together. The panel holds at most one screened right-hand side
per transfer. With a fixed set of screening poles, each pairwise self-energy
term depends on the difference of two G levels. Its derivative with respect
to those levels therefore has two opposite entries. One frequency slope
per transfer suffices to assemble the orbital matrix. A transfer from an
orbital to itself has zero frequency displacement. The imaginary-axis
quadrature and static subtraction are included.

This matrix is the complete energy Jacobian for evGW₀. For evGW the
screening is recomputed at **every** trial, but the local matrix holds that
trial's W fixed. The two spin channels use their joint charge response.
After two consecutive rejections at the same state the moving-W solver
replaces up to four columns with full coupled JVPs, including the motion
of both screening spectra. The final endpoint checks and the implicit
derivative always use the original physical residual.

The solver compares the on-shell fixed-point step with regularized
Newton proposals using one SVD of the small energy matrix. It tests a
single trial against the physical residual, rejects invalid gaps and
requires a decrease in the squared norm or an endpoint below tolerance.
The initial component limit is min(η, 0.05 Ha). Poor agreement with the
predicted reduction shrinks the limit. A rejected trial leaves the
accepted spectrum unchanged. The maximum residual over all orbitals
still controls convergence. The numerical trial model does not regularize
the final derivative or change the prescribed self-energy width.

This layout requires a full ordered MO window, ordinary quadrature and
the real RI panel solver. It uses the predictor's large-pair threshold.
Explicit seeds, reduced orbital windows, spectral broadening, other
frequency layouts and four-center calculations keep their existing
correction paths. The solver does not infer a converged endpoint from
the number of iterations.

The [MOLGW EVSC update](https://github.com/molgw/molgw/blob/7d5174ec37eeac8f23811ecd16472c6efde175d1/src/m_selfenergy_evaluation.f90#L163-L224)
reuses the fixed W₀ pole frame in GnW0 and updates W in GnWn.
Its [RI contraction](https://github.com/molgw/molgw/blob/7d5174ec37eeac8f23811ecd16472c6efde175d1/src/m_gw_selfenergy_analytic.f90#L69-L135)
projects the target orbitals in blocks. GradSCF uses those scheduling
principles with its own CD equation and local solver. To check the MOLGW
analytic pole convention separately, use the spectral broadening option.

### Single-width molecular contour

With `broadening="spectral"`, use one width η in the time-ordered pole
denominator. For each intermediate level, let s be −1 for occupied
and +1 for virtual, x = ω − εₘ and z = x + i s η. Suppress pair labels
and use the correlation part of the screened interaction.

$$
\Sigma_s(x)=\frac{s}{2}W^c(z) -
\frac{z}{\pi}\int_0^\infty
\frac{W^c(i\nu)-W^c(z)}{\nu^2+z^2}\,d\nu.
$$

For a term $W^c(z)=2\Omega A/(z^2-\Omega^2)$ the numerator cancels
the Green denominator. Integrating the remaining Lorentzian gives
$A/(z-s\Omega)$, including at x = 0. Since W is even, evaluate W at
$s x+i\eta$ on the upper half-plane with real transition gaps.
When a Legendre frequency lies within 0.1η/nw of η, rescale all nodes
and weights by 1+1/nw to avoid a removable 0/0. Check grid convergence
for the requested accuracy. The original CD convention treats the
imaginary integral with static subtraction and places 2iη in the
resonant polarizability denominator. Changing η alone does not convert
one convention into the other.

For up to 512 transitions and enough transfers, the memory planner can
use a shared shifted solve for the single-width model. The real dRPA
basis preconditions the solve. The live matrix includes all requested
transitions and the implicit derivative follows the full operator.
Projected rank requests bypass this extra diagonalization. Larger
systems retain bounded RI or four-center panels.

### Reusing the discrete contour in checked tracking steps

For a warm spectral trial, the same on-shell calculation is needed
several times during one step. Let the real charge dRPA operator have
eigenvalues $\lambda_l$ and let $C_{l,pm}$ be the projected vertices
including the transition-gap factors, before pole normalization.
With the actual quadrature nodes and weights define

$$
q_l=\sum_j\frac{w_j/\pi}{\nu_j^2+\lambda_l},\qquad
\Sigma_{pm}=\sum_l C_{l,pm}^2
  \frac{s_m/2+zq_l}{z^2-\lambda_l}.
$$

This follows by cancelling $\nu_j^2+z^2$ in each divided difference
of the single-width subtraction above. It preserves the finite grid,
even when $q_l$ differs from $1/(2\sqrt{\lambda_l})$. One charge
frame serves both spins. The evGW₀ frame is fixed during each solve.
evGW recomputes it as the screening energies change.

During inverse updates the solver linearizes this equation once and
applies it to the selected directions in sequence. In a fixed eigenbasis,
the derivative of the integrated resolvent at fixed grid is

$$
(dQ)_{lk}=-(dM)_{lk}\sum_j
\frac{w_j/\pi}{(\nu_j^2+\lambda_l)(\nu_j^2+\lambda_k)}.
$$

This includes off-diagonal perturbations within a degenerate block.
The shifted contraction uses the existing implicit linear solve. This
first-order rule is local to the stopped numerical trajectory. The
original CD driver verifies the final residual and slopes and supplies
the live implicit response for downstream quantities.

Only trials and their independent return checks can use this optimization.
The starting solve and unchecked paths keep their original algorithm.
The fast path requires direct quadrature, a full, unstreamed transition
representation, at most 512 transitions and at least as many target–G
pairs as transitions. The workspace check reserves the usual solver
budget and limits the additional estimate to 128 MiB. When the whole
complex contraction does not fit, try 2, 4 or 8 equal panels of orbital
pairs. The real spectral frame stays resident. Checkpointing each panel
bounds the complex intermediates for Jacobian actions. If no panel fits,
or if the representation is projected or streamed, the ordinary
correction path remains active. Reordering
floating-point sums can affect the convergence basin of a trial near a
pole. Both forward and return tests still run and failed intervals are
subdivided.

### Predictor memory

For t transitions, p targets, g G poles and n levels the fully projected
predictor uses O(t² + t p g + n²) storage. For RI, if the estimated live
target intermediates exceed 128 MiB, first form the common map
`(U.T * (2 sqrt(d))) @ B_ov.T` and apply it to one target's ordered
vertices at a time. In a multi-sweep evGW₀ prediction, retain the signed
projected rows when the remaining predictor budget fits t × p × g real
values. The signs are required for the multiplet score. Squaring and
division by pole energies remain per-row operations. The fixed cache
is released before CD correction. Without room for it, stream the rows
again on demand. With q auxiliary functions, streaming including the input
vertices scales as O(t² + t q + q p g + t g + n²). The predictor releases
its scratch before the CD correction. The full dRPA diagonalization
costs O(t³). With [projected dRPA](QP_SOLVERS.md#projected-drpa-prediction),
the solver instead builds a shared r-mode map, updates it with W in evGW,
and reuses it for fixed W in evGW₀. The state, inverse update and physical
response still include the requested Green and screening windows. A projected
predictor can select another self-consistent branch. See [the API](api.md) for
solver limits, warm starts and the distinction between adaptive
single-shot and self-consistent calculations.

### Finite-width CD-WAC

The retarded molecular kernel uses excitation gaps Δ and a positive η.
Writing z = ω + iη and d = Δ − iη gives

$$
\frac{1}{\omega-\Delta+2i\eta}-\frac{1}{\omega+\Delta}
=\frac{2d}{z^2-d^2}.
$$

The residue fit is built in the variable z². Even imaginary reference
nodes in this expression retain the shifted gap d. Reusing the ordinary
undamped imaginary integral samples as if they came from this family
would change the finite-width self-energy. The imaginary integral,
static subtraction and zero-transfer half-residue are retained. The
diagonal molecular path evaluates the latter's frequency slope directly.

The projected pair contractions use a common dielectric per node.
Thiele reciprocal differences choose pivots per pair and evaluate the
continued fraction with rescaled convergents. Refinement selects extra
frequency bins using the current transfer distribution. It is a
heuristic for sampling and cannot certify interpolation between nodes.
For unpaired periodic responses both signs must be sampled independently.

In verified mode only the numerical predictor uses the fit. The implicit
equation, including the motion of W in evGW, is the direct CD residual.
For the optional fitted equation JAX follows changes of sampled
interaction values, evaluation frequencies and movable nodes. These
local derivatives assume the selected root, pivot order, active
residue set and selected refinement bins are unchanged. A branch jump
or a change of discrete fit rank can make an individual derivative
ill-defined.

The CD-WAC construction follows [Panadés-Barrueta and Golze
(2023)](https://doi.org/10.1021/acs.jctc.3c00555), especially Eqs. 28–31.
The three derivative channels are discussed in [Gao et al., supplementary
sections 5–6](https://arxiv.org/pdf/2611.19547#page=23). The width
mapping, pivot priority, bin selection and acceptance tests here are
specific to GradSCF.

### Shared spectral preconditioning for direct CD

For real RI factors let $B$ collect the auxiliary vertices, with one column
per occupied–virtual transition. Write the positive gaps as $d$ and
their spin multiplicities as $s$. With $z=w+2i\eta$, the shifted
lossless polarizability uses $s[(z-d)^{-1}-(z+d)^{-1}]$. Its resonant
part agrees with CD exactly. The difference in the antiresonant part
of the physical polarizability is

$$
\Pi_{\mathrm{CD}}(w)-\Pi_0(z)
= -B\,\mathrm{diag}\left(\frac{2i\eta s}{(w+d)(z+d)}\right)B^T.
$$

Set $T=B\,\mathrm{diag}(\sqrt{2sd})$ and diagonalize the real symmetric
matrix $\mathrm{diag}(d^2)+T^T T=U\,\mathrm{diag}(\Omega^2)U^T$.
The rectangular projection $P=U^T T^T$ is shared across all shifts.
Woodbury elimination gives the preconditioner

$$
M(w)=I+P^T\,\mathrm{diag}[(z^2-\Omega^2)^{-1}]P.
$$

Starting from $x=M(w)b$, apply $x\leftarrow x+M(w)[b-A(w)x]$ with
$A(w)=I-\Pi_{\mathrm{CD}}(w)$. Test every RHS against the original
operator with the existing absolute and relative tolerances. Recompute
any failed frequency by direct factorization. The custom linear solve
differentiates the original operator, including the gap, width and
vertex response. It treats the real eigenbasis as numerical data.
The procedure shares an inverse approximation across different right
sides and does not require a common Krylov vector.

The real spectrum needs quadratic setup storage in the transition count.
Only an eligible RI panel that fits the memory plan uses this path. Small
or memory-limited panels retain static preconditioning. When the full
spectrum is available, the graphical anchor or fixed-W₀ predictor can
reuse the same projection. The stored projection grows as the number
of transitions times the auxiliary dimension.

For adaptive moving-W corrections, compare the trial gaps with the gaps
at the most recent accepted factorization. Small changes up to 0.1η reuse
the frame. For an almost rigid shift c of at most η, also allow a
0.1η maximum deviation around c and evaluate the preconditioner at w−c.
Rejecting a step restores the previous frame. These thresholds affect
the numerical solver alone. The operator and all physical residuals use
the current spectrum.

### Local rational fits and transfer checks

The optional [AAA algorithm](https://doi.org/10.1137/16M1106122)
chooses support by sample residual and uses a small Loewner singular
vector for the barycentric weights. A scaled null-residual check prevents
extra supports after numerical rank termination. Its JVP projects away
the unobservable singular-vector phase. These derivatives require a
locally stable rank, support sequence and separated minimum singular value.
Piecewise fits share imaginary samples and blend adjacent approximations
with a quintic smoothstep along the positive real transfer line. This
blend makes no holomorphic continuation claim away from the line.

For the shifted molecular family let $D=d-i\eta$. The optional leading
moment of a projected pair is
$M_2=L^T B\,\mathrm{diag}(2sD) B^T R$.
With $u=(z^2+i a^2)^{-1}$, fit $W^c/u$ including the limit $M_2$
at $u=0$. Subtracting the fitted value at zero and adding $M_2$ enforces
the leading tail even for an inexact fit.

The optional posterior guard compares the retained fit with a lower-order
continued fraction built from alternating samples, including a frequency
slope comparison when requested. For equal real vertices the retarded
imaginary part must be nonpositive up to rounding. This is a necessary
passivity test, not a global causality proof. Numerical invalidity, an
out-of-window query or failed estimates select only the affected transfers
for direct CD. The selector is discrete. Two fits can miss the same pole,
so only final direct CD verification certifies the original equation.

### Analytic pole response

For real orbitals, `frequency="poles"` uses the on-shell convention of
[MOLGW EVSC](https://github.com/molgw/molgw/blob/7d5174ec37eeac8f23811ecd16472c6efde175d1/src/m_gw_selfenergy_analytic.f90#L85-L136).
Let $A$ be the real symmetric squared-frequency dRPA operator,
$R=\sqrt{A}$, and $C_{pm}$ the transition-space vertex including the
gap and multiplicity factors. Define $c_{pm}=(2R)^{-1/2} C_{pm}$.
For $s_m=-1$ on occupied and $+1$ on virtual states the correlation part is

$$
\Sigma_p(\omega) = \sum_m c_{pm}^T
[(\omega-E_m+i s_m\eta)I-s_mR]^{-1}c_{pm}.
$$

The iteration evaluates $\omega=E_p$. The partial slope used for the
spectral weight varies only $\omega$. The implicit Dyson residual varies
the outer energy, each internal Green pole and the full screening operator.
In evGW₀ the latter depends on the reference spectrum and vertices.

The numerical eigenvectors define fixed coordinates. In that basis the
square root is diagonal in the primal. Its differential solves
$R\,dR+dR\,R=dA$ by division by $\Omega_i+\Omega_j$. Off-diagonal
terms survive even at coincident positive frequencies. The same rule
applies to $\sqrt{2R}$. Shifted solves use the full operator in their
JVP and transpose. No derivative of a chosen dRPA eigenvector is needed.
This construction assumes positive transition gaps, real symmetric
integrals and a locally isolated QP solution. A zero slope, an unstable
reference or a switch between distinct QP roots requires separate analysis.

For large complete windows the numerical solver starts from damped DIIS
and uses a local trial Jacobian. Write $d_j$ for a spin-preserving gap and
$U_{j s}$ for a normalized eigenmode of the squared-frequency operator.
At isolated poles the Hellmann–Feynman derivative is

$$
\frac{\partial\Omega_s}{\partial d_j}
=\frac{U_{j s}^2}{2}\left(\frac{\Omega_s}{d_j}
                           +\frac{d_j}{\Omega_s}\right).
$$

This gives all pole shifts from a single eigendecomposition. The trial
matrix includes the explicit denominators, the internal Green energies,
the pole shifts and the derivative of the residue normalization. It
neglects rotations of the modes and changes of the unnormalized couplings.
These estimates only propose a numerical step. For evGW₀ the poles are
fixed and only the Green energies and external probes move. Nonpositive
slopes or a proposed move exceeding twice the width trigger the existing
spin-group crossing search. The full on-shell equation certifies the
final spectrum, with positive local weights required on all requested
levels. The implicit derivative uses the exact matrix equations above.
