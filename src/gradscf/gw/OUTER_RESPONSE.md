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
After eight updates, the solver probes only levels with nonpositive local
slope or with large remaining residuals. The search uses 129 points in
tiles of 32 and polishes at most twelve upward crossings per level.
A near-zero residual with invalid slope triggers an earlier search.
These finite searches offer no guarantee of a unique or globally
dominant branch. They never remove levels from propagation or screening.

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

For the exact CD Jacobian $J$, coordinate columns $E$ of the selected
levels and approximate inverse $H$, the small block update is

$$
H' = H - (HJE-E)(E^\mathsf{T}HJE)^{-1}E^\mathsf{T}H.
$$

This is the inverse of the approximate Jacobian with those columns
replaced by exact JVPs, when both inverses exist. In particular
$H'JE=E$. The small solve accounts for coupling through the other
levels. No physical orbital is dropped. Keep H if the update is
nonfinite or fails the block residual check. JVPs run one direction
at a time and are additional work outside the CD trial count.

For a displacement s and residual change y the inverse secant update is
`H ← H + (s − Hy) yᵀ/(yᵀy)`. Skip numerically unresolved changes. Frozen
rows remain tied to the reference. A final CD evaluation checks the
actual residual and each requested partial QP slope. The stopped inverse
can precondition the implicit response. Both the forward and transposed
linear equations retain their full physical Jacobian.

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
vertices at a time. Only a flagged target needs its weights again during
a local repair. With q auxiliary functions, storage including the input
vertices scales as O(t² + t q + q p g + t g + n²). The predictor releases
its scratch before the CD correction. The full dRPA diagonalization
costs O(t³). With [projected dRPA](QP_SOLVERS.md#projected-drpa-prediction),
the solver instead builds a shared r-mode map, updates it with W in evGW,
and reuses it for fixed W in evGW₀. The state, inverse update and physical
response still include the requested Green and screening windows. A projected
predictor can select another self-consistent branch. See [the API](api.md) for
solver limits, warm starts and the distinction between adaptive
single-shot and self-consistent calculations.
