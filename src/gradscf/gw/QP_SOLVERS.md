# Molecular GW quasiparticle solvers

```python
from gradscf import gw

qp = gw.GW(mf).run()
assert qp.converged
grid = qp.result.qp_graphical
print(grid.energies, grid.weights, grid.selected_index)
print(qp.mo_energy, qp.result.qp_residual, qp.result.qp_weight)
```

| `qp_solver` | Candidate generation | Acceptance |
| --- | --- | --- |
| `graphical` (default) | Positive-slope crossings on a finite-width grid | Correct the highest-ranked isolated candidate in CD and retry failed targets in weight order |
| `newton` | Six starts, optional targeted scan, AD slopes and backtracking | Rank positive-slope CD roots by `qp_policy` |
| `secular` | One dominant isolated pole per orbital in the real zero-width RPA expansion | Correct in the finite-width CD model and require the root to remain inside the anchor's isolation radius |

`GW`, `UGW` and the molecular CD array drivers support these choices for a
nonlinear single-shot calculation. Omit the former `qp_solver="secant"`
argument for graphical selection. To retain a local search or use zero
broadening, choose `qp_solver="newton"`. Periodic scalar equations use
safeguarded Newton. All molecular paths share the same
physical implicit response. Run `examples/gw/qp_solvers.py` for a small
comparison. Test equal root energies only after establishing branch identity.

### Graphical search

`gw.GW(mf).run()` requires positive `eta` for graphical search and uses
the same real dRPA eigensystem and G poles as the secular solver.
For each orbital let
$b$ be the static QP baseline, $d_m$ the signed bath energies and $r_m$
the nonnegative squared couplings. The search equation is

$$
F(x)=x-b-\sum_m r_m\frac{x-d_m}{(x-d_m)^2+\eta^2}=0.
$$

Use 40,001 samples over the reference energy ±1 Ha by default. A rising
crossing has interpolated energy $x_i-F_i Z_i$ and weight
$Z_i=\Delta x/(F_{i+1}-F_i)$. Following MOLGW 3.4
(`m_selfenergy_tools.f90`, `find_fixed_point`), keep the four largest
weights at or above $10^{-5}$. GradSCF also handles exact grid hits once
and rejects unresolved competing weights. Supply a fixed `QPScan` to
change the half-width in Ha, point count and retention limit. A finite
grid can miss narrow peaks or peaks outside the window. The ranking is
always by grid weight. `qp_policy` and adaptive scans belong to Newton.

Each term has extrema at the tile endpoints or at $d_m\pm\eta$.
Bound the sum with these extrema and skip a tile only when the bounds
exclude zero with a floating-point margin. The solver compacts surviving
tile indices. For CUDA runs with a memory plan, available workspace
allows up to four orbitals and four frequency tiles per orbital to run
in parallel. Each tile covers at most 64 grid intervals.
A partial batch is padded and its extra entries are ignored. The CPU
path visits one orbital and one tile at a time. For long pole lists,
bound groups of 16 tiles first. Both bounds and grid samples stream the
entire pole list in chunks of up to 49,152 entries across parallel tiles.
Only a certified exclusion can discard an interval. Near a tie, addition
order can affect the final floating-point comparison. By default the
graphical predictor uses the complete real dRPA spectrum.

Inspect `result.qp_graphical` in original MO order. `count` counts
eligible crossings before truncation. `intervals_scanned` counts
fine-grid intervals. `valid` checks the grid ranking only. Safeguarded
Newton refines the candidate on the CD equation. Acceptance requires a
positive slope, convergence and a displacement within both the window
and half the distance to the nearest other eligible crossing, including
discarded crossings. Only failed targets
try the next isolated candidate. Missing or ambiguous winners fail.
`selected_index` records the accepted grid slot or −1.
`qp_candidates` records one corrected CD trial per target.

Each active Newton update evaluates the complex self-energy and the
real frequency slope together. The converged values supply `sigma_qp`
and `qp_weight` without another dielectric solve. Their JVPs include
the motion of the root, so losses that depend on these observables and
higher derivatives still see the full CD response.

The interpolated grid and its weights are stopped diagnostics.
Implicit derivatives use the accepted CD equation at the requested
width. Compare against MOLGW separately at the grid and CD stages.
A change of branch can invalidate a finite-difference derivative.

### Projected dRPA prediction

`drpa_rank=r` is an experimental, static upper bound on the number of
**predictor** poles per internal Green level. It applies to real molecular
RI graphical G₀W₀ (R/U) and adaptive evGW₀/evGW (R). The default
`None` or a bound at least as large as the transition count uses the full
spectrum. An increasing tuple requests a [rank check](#checked-rank-sequences).
The driver records the single rank or sequence in `result.drpa_rank` and
returns `None` there for the default full calculation.

Let the real charge vertex $T$ have $q$ auxiliary rows and $t$ transition
columns. Scale each spin block by $\sqrt{2s\Delta}$ with $s=2$ for R and
$s=1$ per U spin. For $D=\mathrm{diag}(\Delta^2)$ and orthonormal $Q$
with $r<t$ columns the search uses

$$
A=D+T^\mathsf{T}T,\quad
H=Q^\mathsf{T}DQ+(TQ)^\mathsf{T}(TQ),\quad
HU=U\Omega^2,\quad
L=(2\Omega)^{-1/2}U^\mathsf{T}(TQ)^\mathsf{T}.
$$

The only dense eigensolve for this predictor is $r\times r$. It uses
the same positive-residue contractions $|(Lb)_{j}|^2$ and pole signs as
the full search. The basis depends on the requested rank.

| Rank range | Subspace | Property in exact arithmetic |
|---|---|---|
| $r<q$ | Two applications of $S=(T/\Delta)^\mathsf{T}(T/\Delta)$ to a fixed Gaussian sketch (seed 0), with intermediate QR, final row scaling by $1/\Delta$ and thin QR | Static response is approximate |
| $q\le r<2q$ | Include the lowest $r-q$ bare gap directions. On the remaining rows use a thin QR of $D^{-1}T^\mathsf{T}$ | Static response is preserved |
| $2q\le r<3q$ | Keep $r-2q$ low gaps and use both $D^{-1}T^\mathsf{T}$ and $T^\mathsf{T}$ on the remaining rows | Static response and the leading high-frequency moment are preserved |
| $3q\le r<t$ | Write $r=mq+k$. Keep $k$ low gaps, both endpoint blocks and $m-2$ shifted inverse blocks | Also interpolates the transfer and its first derivative at the chosen imaginary frequencies |

The first exact identity follows from
$A^{-1}T^\mathsf{T}=D^{-1}T^\mathsf{T}(I+TD^{-1}T^\mathsf{T})^{-1}$.
A basis containing $T^\mathsf{T}$ also preserves $TT^\mathsf{T}$.
Each new block replaces some explicit low-gap columns. The subspaces
need not be nested across multiples of $q$. A rank cut can also split a
degenerate group. Do not infer monotone convergence from the rank.

For the extra rational Krylov blocks, let $x=\Delta^2$ run over the
remaining gaps, with endpoints $a,b$. The next shift $\sigma$ in Ha²
maximizes the scalar interpolation error proxy

$$
\frac{x-a}{x+a}\frac{b-x}{b+x}
\prod_j \left(\frac{x-\sigma_j}{x+\sigma_j}\right)^2 .
$$

The empty product favors gaps near the geometric mean. Each update
requires one vector over the remaining transitions. Instead of subtracting
nearly collinear inverse blocks, scale the rows of $T^\mathsf{T}$ by
$(x-a)(b-x)\sigma/[xb(x+\sigma)]$ times the product of the unsquared
ratios above. With distinct interior shifts this spans the same space as
adding $(D+\sigma I)^{-1}T^\mathsf{T}$ to the existing columns.
For $Y=(A+\sigma I)^{-1}T^\mathsf{T}$, the range identity above applies
with $D+\sigma I$. The Galerkin solution reproduces $TY$ and the derivative
$-Y^\mathsf{T}Y$ in exact arithmetic. This argument concerns the imaginary
axis only. The shift rule is a GradSCF heuristic inspired by
[Druskin and Simoncini's adaptive rational Krylov work](https://www.dm.unibo.it/~simoncin/ratkr_revrev1.pdf).
The score cannot certify real-axis branch identity.

The projection uses $O(qt+tr+qr+r^2)$ storage and
$O(qtr+tr^2+r^3)$ work, excluding the separate scan, CD and derivative
stages. These bounds depend on how $q$ and $r$ grow with $t$. A small
rank may still cost more than a full solve for small molecules.

**Branch check.** Even at matching static and high-frequency moments,
narrow real-axis peaks can move. Grid counts, weights, isolation radii
and indices describe the chosen predictor. A successful CD correction
certifies a local solution, not its equivalence to a full-spectrum root.
In all-orbital evGW a change on one level can feed back into the others.
Compare energies, weights, residuals and coverage across ranks and
against the full spectrum where feasible. Keep the full method for
branch-sensitive work without such checks. There is no implicit dense
retry on a projected run. Implicit JVPs and VJPs follow the accepted
full CD equation and omit derivatives of the candidate selection.

The basis construction is specific to GradSCF. [CP2K's exact RPA
route](https://github.com/cp2k/cp2k/blob/ff5ed1c2570c257e02178e97d5e263b3f91f4675/src/rpa_gw.F#L6874-L6910)
provides a full-spectrum comparison. [MOLGW's low-rank response](https://github.com/molgw/molgw/blob/7d5174ec37eeac8f23811ecd16472c6efde175d1/src/m_spectral_function.f90#L1003-L1044)
filters response eigenvalues. Here the rank limit affects numerical
prediction only. The small-rank range finder follows the subspace
iteration principle of [Halko, Martinsson and Tropp](https://arxiv.org/abs/0909.4061).

### Checked rank sequences

Pass two or more strictly increasing positive integers as a static
`drpa_rank` tuple. The last entry cannot exceed $t$. Including $t$
authorizes an exact final spectrum, so allow memory for that stage even
if an earlier check can exit. With a smaller ceiling no dense transition
operator is constructed. Every stage uses the same occupied, virtual and
Green windows. A single integer retains the single-prediction behavior.

G₀W₀ scans all requested rows at the first two ranks. The two leading
crossings (one winner per rank) must be valid. Both grid weights must
exceed 0.5, their difference must be at most 0.05, and each lead over
its runner-up must exceed both 5% of its own weight and four times the
weight change. A single retained slot with multiple crossings cannot
establish a lead. Both isolation radii must be at least $2\eta$ and
the energy change must be at most $\eta$ and a quarter of either radius.
These empirical checks can reject a good satellite or accept two
correlated errors. The higher-rank winner proceeds to the full CD solve.
A failed correction cannot silently switch to an unchecked runner-up.

Subsequent shared ranks rebuild one charge spectrum for the unresolved
rows of either spin. Only those rows repeat the grid scan. If a checked
winner fails CD and the sequence ends in $t$, rescan the failed rows
with the complete charge spectrum before restarting CD from slot zero.
This can require another factorization if other rows needed the full
spectrum earlier. With a reduced ceiling the affected rows fail their convergence
masks. Never use a raw energy from such a row. For coupled evGW the
[whole spectrum is checked together](OUTER_RESPONSE.md#adaptive-evgw-prediction-and-correction).
The rank decisions are outside AD. `drpa_used` records the last rank tried
per target, including failures, with −1 for unrequested rows.

### Target-specific graphical refinement

A sequence of three or more ranks can insert local projections between
the first two shared scans and the remaining stages. Eligibility depends
on dimensions, the number of unresolved targets and whether a transition
cluster would be split. The normal two-rank and single-rank paths are
unchanged. The extra check is useful for a few unresolved rows in large
RI spaces. Its cubic work estimate does not guarantee a speedup.

For one external orbital $p$, let $B_p$ contain all ordered Green vertices
and $C_p=T^\mathsf{T}B_p$. Retain a set of explicit transition coordinates
and form a thin QR on the complementary rows of

$$
[A^{-1}C_p,\ (A+\sigma I)^{-1}C_p,\ C_p].
$$

The shifted actions use $D+\sigma I$ and the shared Cholesky factor of
$I+T(D+\sigma I)^{-1}T^\mathsf{T}$. Each block has $g$ columns, one per
Green pole. Both endpoint moments and the transfer and first derivative
at $\sigma$ are preserved along the selected directions in exact arithmetic.
The construction uses [tangential interpolation](https://docs.pymor.org/v2025-2-x/tutorial_interpolation.html).
The scheduling and acceptance rules below are experimental GradSCF choices.

The first local dimension is $r_1+3g$ for low-gap rows. Its shift is the
first omitted squared gap. If required, the next pass retains up to $g$
more explicit coordinates and uses four times the new squared gap.
Both stages fit under the second shared rank including any extra real-axis
directions. The planner requires $q>3g+6\min(g,12)$ and $q\le r_2$.
It compares each pass's sum of cubed dimensions with $r_3^3$.
A failed local check leaves the previous shared grid intact.

* For transfers below the retained edge, compare the top two candidates
  across grids. Require a winner drift at most $\eta/4$ and one eighth
  of either isolation radius. Limit weight drift to 0.01 and 8% of the
  smaller weight, and check that both leads exceed four times the drift
  and 10% of the smaller winner. The runner-up must also stay within
  $\eta$ and 10% in weight. Only the winner can proceed.
* For interior resonances, select explicit transitions near the transfers
  of the first two candidates. For each of the first three peaks append
  real and imaginary directions from the strongest 12 eligible Green
  vertices at most. Each probe solves
  $(A-(\omega-\epsilon_m+i\eta)^2 I)y=T^\mathsf{T}b_{pm}$
  in its positive-transfer convention. The graphical broadening is
  distinct from the asymmetric CD prescription. The auxiliary residual
  is checked after COCG. A failed probe invalidates this local attempt.
  Require agreement of all three ordered peaks on two local grids to
  within $0.1\eta$, one eighth of either radius and 5% in weight,
  with distinct weights and a margin against the fourth candidate.
  A projected-only run may retry these three checked slots in order.

No local check proves global spectral completeness. The full CD equation
continues to determine acceptance, slopes and implicit derivatives.
The local bases and candidate rankings have no tangent.

### Shared frequency solves

For eligible graphical CD batches, define $d=\Delta-i\eta$ and
$z=\omega+i\eta$. The real zero-width dRPA vectors $U$ are a numerical
basis for preconditioning only. The physical operator uses both shifts,

$$
M_\eta=\mathrm{diag}(d^2)+T^\mathsf{T}T,\qquad
(M_\eta-z^2 I)X=B.
$$

For RI, concatenate spin transition columns $T_s=B_{s,ov}\sqrt{2s d_s}$
with multiplicity 2 in a restricted frame and 1 per unrestricted spin.
For four-center restricted calculations the interaction part is
$4\sqrt d V_{ov,ov}\sqrt d$. Both ordered vertices and the complete
complex matrix enter the linearization. The transpose of the complex
solve follows the JAX bilinear convention.

Apply the inverse diagonal of $U^\mathsf{T}M_\eta U-z^2 I$ in the real
frame. Check each column against the original operator, with absolute
tolerance 1e−14 and relative tolerance 1e−12. After at most ten corrections
only failing columns receive a checked direct solve. A failed repair
produces a nonfinite result. The transpose uses the same checks.
Retarded panels share this matrix across changing frequencies. The planner
compares transition and auxiliary product counts and checks the workspace
for setup, search, panels and a direct repair. Cache both projected vertices
only if they fit the budget and their combined size is at most 128 MiB.
Otherwise project active columns on demand. A panel has at most 256 RHS.

For large real molecular RI problems the CD correction can instead act on
the auxiliary space. Write $B$ for the concatenated real charge vertices,
$\Delta$ for their gaps and $s$ for the per-transition spin multiplicity.
For each transfer $\omega_j$ solve

$$
D_j = s\left[(\omega_j-\Delta+2i\eta)^{-1}
                -(\omega_j+\Delta)^{-1}\right],\quad
X_j-B\,\mathrm{diag}(D_j)B^\mathsf{T}X_j=b_j .
$$

Return $X_j-b_j$. Pack real and imaginary columns together for the two
real matrix products. The conjugate orthogonal conjugate gradient (COCG)
iterations use independent complex symmetric bilinear recurrences at each
frequency and share the inverse static imaginary-axis dielectric as a
preconditioner. This is independent of the finite-width retarded
zero-frequency action. Check the original equation using
$\|r_j\|_2\le 10^{-14}+10^{-12}\|b_j\|_2$ after at most 192 steps.
A failing frequency receives a checked direct solve with all its ordered
columns. Failure of that solve returns nonfinite values. JVP and transpose
rules differentiate the physical operator, including the frequency, width
and both spin channels. The numerical preconditioner is detached.

For evGW₀, keep the reference screening frame fixed while G changes.
Rebuild it when W changes in evGW or qsGW. For unrestricted graphical
search, both spins can share one charge eigensystem but retain their own
Green function, root selection and derivatives. The auxiliary correction
avoids a complex transition-square matrix and global projected vertices.
A projected graphical predictor can further reduce the real charge spectrum.

**Implementation references.** [CP2K's RI frequency loop](https://github.com/cp2k/cp2k/blob/ff5ed1c2570c257e02178e97d5e263b3f91f4675/src/rpa_gw.F#L809-L855)
shares a Cholesky-based screened matrix across spin contractions.
[CP2K's evGW₀ loop](https://github.com/cp2k/cp2k/blob/ff5ed1c2570c257e02178e97d5e263b3f91f4675/src/bandstructure/gw_ri_rs_non_periodic.F#L94-L177)
reuses the time-domain W. [MOLGW's spectral contraction](https://github.com/molgw/molgw/blob/7d5174ec37eeac8f23811ecd16472c6efde175d1/src/m_gw_selfenergy_analytic.f90#L74-L136)
projects panels at fixed internal G state.
[MOLGW's CD grid](https://github.com/molgw/molgw/blob/7d5174ec37eeac8f23811ecd16472c6efde175d1/src/m_gw_selfenergy_grid.f90#L406-L528)
also supports low-rank interpolation. GradSCF adopts the reuse and blocking
ideas and evaluates the original CD transfers without interpolating W.

At 64 or more transitions an exact zero-coupling test can split the real
dRPA matrix into two sectors, each padded to at most $\lceil2t/3\rceil$
rows. The graphical scan can also drop exactly zero projected couplings
when the remaining poles fit the smaller panel. A nonzero coupling,
however small, cannot be removed by the structural test. Connected
systems retain the full problem. Dense fallback and full eigenvectors
remain in the workspace estimate. These reductions leave the original
operator live in JVPs and VJPs, including off-block perturbations.

### Device-side secular solve

The JAX path builds the real symmetric RPA matrix from the active W
transitions and uses the actual occupied and virtual G energies for the
bath. The two spin factors contribute to a shared charge response in UGW.
The restricted resolvent path reuses its real eigenbasis. Conventional
four-center inputs use their OV Coulomb block. Complex or asymmetric
vertices cannot define the real positive-residue model. Complex inputs
raise an error and inconsistent real pairs invalidate their anchor.

For each requested level, bounded Newton steps inside interlacing pole
intervals identify a dominant zero-width spectral weight. See the
[derivation](#why-a-scalar-search-works-at-zero-width) below. The solver
stores a single finite-width trial, uses safeguarded Newton correction and
checks both the actual CD residual and the positive partial frequency
slope. A displacement reaching the nearest zero-width bath energy is
rejected. This local test cannot certify the entire path in broadening.
Neither `qp_policy` choice changes the single-anchor ranking. Explicit
`qp_initial` and `qp_scan` conflict with this selection and raise an error.
No fallback to a different root occurs on failure.

Inspect `result.qp_computed_mask`, `converged_mask` and `qp_branch_valid`
before using the energies. `result.qp_anchor` holds stopped zero-width
diagnostics in MO order. `weight_gap` is a lower estimate of the lead over
the strongest competitor including all unresolved mass. The lead must
exceed 1e-8. `pole_gap` and the arrowhead `residual` are in Ha. The latter
must be at most 1e-10 Ha. Use `qp_weight` for the final local CD weight.
The finite-width weights need not satisfy the real arrowhead sum rule.
Differentiation acts on the accepted physical root. Ties, unresolved
anchors and rejected corrections cannot supply physical derivatives.

The calculation requires float64, a dense RPA eigensystem and linear
scratch in the number of bath poles for one external orbital. The memory
planner checks this overhead before the eigensolve. Large transition
spaces may favor direct dielectric actions with `qp_solver="newton"`.

### Throughput and finite-width tracking

On CUDA, eligible transition baths with at least 128 entries process up
to 128 intervals in parallel, subject to the remaining workspace and a
128 MiB limit on extra interval scratch. Prefix reductions identify the
first certified stopping point. Speculative results beyond this prefix
cannot influence the winner. The CPU path retains scalar interval visits.

For a difficult molecular spectrum, `qp_solver=gw.SecularPath(steps=8)`
reuses the static and imaginary screening at intermediate widths
`eta * (k / steps)**2`. This requires the direct CD path with static
subtraction. The starting pole and its diagnostics remain the same as
for `"secular"`. Each stage checks root convergence, positive slope and
the local displacement. The first radius is the original pole gap.
Later radii are the smaller of 0.05 Ha and the Euclidean norm of the
original gap and preceding width. This is a numerical trust region,
not a certified complex pole separation. Failure at any stage invalidates
that orbital. The endpoint keeps the specified finite width and the live
implicit derivative. Compare 8 and 16 steps near competing poles. Never
interpret step-count agreement as a global spectral-weight guarantee.

### Adaptive width retries

`gw.SecularPath(steps=8, adaptive=True)` first tries one correction at
the final width. It compacts the indices of failed lanes with valid
anchors and advances only those external targets along the width path.
The full G and W windows and all shared projections are retained.
`result.qp_anchor.retried` marks the selected lanes. An unresolved
zero-width anchor cannot be repaired by this strategy. In implicit AD
the original CD residual is linearized at the final accepted roots.

## Implicit JVP, branch continuation and root precision

The implicit rule is a custom JVP. Reverse mode uses its transpose.
For external physical parameters theta, it holds the converged frequency
fixed in the partial residual differential and evaluates

```
f(omega, theta) = omega - epsilon_mf(theta) - delta_v(theta)
                 - Re Sigma(omega, theta),
domega = -partial_theta(f) dtheta / partial_omega(f).
```

The numerical seed has zero implicit tangent. The returned root remains live
when this rule is differentiated again, retaining mixed and higher response.
No root-iteration trajectory is differentiated in implicit mode. Failed or
uncertified branches and nonfinite, singular or negative frequency slopes are
rejected, including under JIT. The numerical scalar solver remains shared.

### Selecting a molecular quasiparticle branch

A single Dyson equation can have several converged roots. The default
[graphical search](#graphical-search) ranks crossings before the CD
correction. Use Newton for a local search or continuation. Its branch
policy (`qp_policy`) chooses among distinct, positive-slope CD solutions,
with `nearest_on_shell` as the default. Both the solver and branch
policy are static under JIT.

```python
from gradscf import gw

local = dict(qp_solver="newton", qp_policy="largest_weight")
weighted = gw.GW(mf, **local).run()
searched = gw.GW(mf, **local, qp_scan=gw.QPScan()).run()
adaptive = gw.GW(mf, **local, qp_scan=gw.QPScan(adaptive=True, points=None)).run()
c = searched.result.qp_candidates
```

The same options apply to `UGW`, the molecular CD array drivers and the
CD branch of RO-G₀W₀. They are excluded from linearized, evaluation-only and
outer self-consistent calculations. The lower-level
`solve_quasiparticle_roots` and `solve_qp_batch` spell them `policy` and
`root_scan`. The existing `scan=True` flag on the former still refers to
differentiating a finite iteration trajectory. Explicit AD replays only the
selected trajectory in each lane to keep singular discarded trials out of
the pullback. For a winning grid interval it also takes one guarded Newton
step to resolve the tangent when a grid endpoint is already a root.

1. With Newton, refine the initial guess, mean-field energy, on-shell and linearized
   estimates, and the two mean-field energies displaced by the step cap.
   Require finite energies and slopes, convergence, a positive slope above
   the numerical floor and a small Dyson residual. Deduplicate energies at
   the larger of the step and residual tolerances.
2. With `qp_scan=None` (default) or `points=None`, stop searching here. With `gw.QPScan()`,
   revisit orbitals with zero or multiple distinct roots or a single root
   whose weight is below 0.5. Probe 65 equally spaced energies within
   ±0.12 Ha of the on-shell estimate or continuation target. Refine up to
   eight upward crossings per orbital, prioritizing shallower grid slopes.
   The two interval endpoints initialize the same local solver. A candidate
   must stay inside that interval at acceptance and pass the residual,
   slope and convergence checks. A pole crossing alone is insufficient.
3. `nearest_on_shell` minimizes the distance to the on-shell estimate.
   `largest_weight` maximizes the local inverse slope
   `Z = 1 / (1 - d Re Sigma / d omega)` at fixed G and W. A supplied
   continuation target takes priority over either policy. Distance ties
   within the step tolerance and weight ties within
   `1e-6 * max(1, abs(Z_best))` invalidate selection. Exceeding the
   bracket budget also invalidates weight-based selection.

**Adaptive search.** Set `adaptive=True` with `largest_weight` to try the
initial seed first. Skip the other five only when the primary root passes
the usual acceptance checks, the on-shell estimate is finite, and both
the reference and final inverse slopes lie in
`(max(0.5, weight_threshold) + 1e-6, 1]`. The root must also lie within
one step cap (0.05 Ha for molecular CD) of the linearized estimate.
Every other orbital gets all six trials. An explicit continuation target
always retains the six trials. The optional frequency grid follows this
stage. Use `QPScan(adaptive=True, points=None)` for seed search alone or
`QPScan(adaptive=True)` to include the usual targeted grid.

This is a heuristic. A large local weight can hide a competing pole or
a tie, particularly at finite broadening. Compare against the six-start
search and check branch continuity before interpreting derivatives.
Skipped trials retain their diagnostic slots with NaN energies, residuals
and weights and `valid=False`. Vectorized backends may still evaluate
those lanes when another orbital needs a fallback.

If the reference energy coincides with a self-energy pole, the on-shell
estimate can be nonfinite. Nearest-on-shell selection and explicit
trajectory AD reject this case. With implicit differentiation, weight
ranking can still use regular roots from the other seeds. An optional
scan then centers on the reference unless a continuation target is given.

For Newton, `qp_candidates` records stopped diagnostics in orbital order, with
a leading spin axis for unrestricted calculations. The last axis of
`energies`, `residuals` (both in Ha), `weights` and `valid` runs over the six
seeds and optional scan slots. Mask by `valid` to retain one representative
per accepted root. `selected_index` is a trial index, or −1 on rejection
and on unrequested orbitals. Check `ambiguous`, `scanned`, `truncated`,
`qp_candidate_count` and `qp_branch_valid` before using a result. Invalid
implicit responses raise. A successful local search can miss narrow or
distant peaks. At finite broadening even a local Z above one is possible.
Weights are neither clipped nor interpreted as exact spectral probabilities.

The restricted array driver accepts `qp_initial`, a real full-MO spectrum,
and `qp_tol`, the absolute step and residual tolerance in Ha (default
`1e-6`). With `qp_initial` and no explicit solver, the driver uses Newton
continuation. Explicit `"graphical"` and `"secular"` reject `qp_initial`.
Supply the converged central root as the target at both displacements.
This leaves the physical G and W inputs unchanged. The following example
assumes corresponding orbitals and a displacement bound of 0.001 Ha.

```python
center = gw.g0w0_cd_restricted(**inputs)
neighbor = gw.g0w0_cd_restricted(**displaced, qp_initial=center.mo_energy)
matched = neighbor.qp_candidates.tracks(center.qp_candidates, max_shift=1e-3)
```

`tracks` requires mutual unique nearest matches within that bound. Restrict
the check to the requested orbital mask. A branch can switch between
independently converged points. Match orbitals separately if their order
or character changes. A JVP or VJP differentiates the local equation on
one isolated branch and does not differentiate the ranking decision.

The [MOLGW graphical selector](https://github.com/molgw/molgw/blob/7d5174ec37eeac8f23811ecd16472c6efde175d1/src/m_selfenergy_tools.f90#L286-L326)
uses grid-based weights. GradSCF evaluates the CD residual and its derivative
at refined roots. [GW100, sec. 4.1.1](https://doi.org/10.1021/acs.jctc.5b00453)
discusses multiple solutions. [Véril et al.](https://doi.org/10.1021/acs.jctc.8b00745)
explain the exchange of spectral weight and discontinuities between branches.
See [issue #74](https://github.com/STOKES-DOT/GradSCF/issues/74) for a molecular
example. The separate host-side `gw.branches.pole_seeds` routine uses a
zero-broadening Hermitian pole model.

The residue `Z=1/(1-Sigma_omega)` is more sensitive to root precision than the
energy itself. On a smooth branch,

```
dZ/dtheta = Z^2 * (Sigma_omega,theta + Sigma_omega,omega * domega/dtheta).
```

Both partials include the supplied physical input dependence. In evGW the
full outer response is a coupled spectrum Jacobian; a local fixed-G/W Z is
not a replacement for that inverse Jacobian.

The [2026-10-16 response record](../../../reproducibility/ad_showcase/GW_BSE_response_gates/README.md)
contains the failed independent-seed water comparisons, continued branches,
source boundaries and focused tests. The complete small H2 geometry chain
and root controls passed 27 tests in 246.69 s after adding explicit precision.
This is not a whole-suite or large-system validation. Water residue checks
use `qp_tol=1e-11` without relaxing the observable-error gate.

## Optional shared DIIS for the outer spectrum

The restricted/unrestricted `evgw_cd_*` array drivers accept `diis_space=0`
and `initial_guess=None`. Their defaults retain the original numerical
iteration and MF starting spectrum. Positive `diis_space` uses the shared
`solve_nonlinear` implementation; it does not introduce a GW-local DIIS or
change the physical residual

```
F_p(E, theta) = E_p - epsilon_mf,p(theta) - delta_v,p(theta)
               - Re Sigma_p(E_p; G[E,theta], W[E,theta]).
```

For evGW0, W is W0 throughout this iteration but still depends on theta.
Both spin channels are packed into the same residual in the unrestricted
driver. The existing iteration limit, damping and true residual tolerance
apply. The change in the sum of QP levels is an additional scalar convergence
monitor; it is not a total-energy functional. Shared implicit response gives
`dE = -(partial_E F)^-1 partial_theta F dtheta`, with checked linear solves.
The iteration trajectory is not differentiated.

`initial_guess` supplies a full real spectrum (two spin rows for unrestricted
inputs). Only requested entries initialize the iteration; all other entries
stay at their original MF values. It does not replace the MF base or W0 input.
Its implicit tangent is zero. Local continuation is useful because DIIS may
converge to distinct roots at nearby geometries; convergence alone does not
establish branch identity or globally largest spectral weight.

These controls belong to the array drivers and the molecular response helper;
the eager `GW` facade has not acquired these options. The 2026-10-16 remote
outer-response group passed 35 tests in 413.23 s, including R/U DIIS response,
selected/frozen orbitals, numerical-seed tangents and previous outer-method
regressions. The archived UGW tests cover energies and screening outputs.

## Frequency clusters in the projected Dyson equation

The periodic GW and molecular pole paths share `_subspace.solve_subspace_qp`.
For molecular inputs, `gw.subspace_qp` builds the full correlation matrix
in one selected block using signed real couplings C. With m running over
the full Green spectrum, mode index l and occupation sign s, each entry
is the sum of

```math
\frac{C_{lmp}C_{lmq}}{2\Omega_l(\omega-\varepsilon_m-s_m\Omega_l+i s_m\eta)}.
```

The selector solves `f_b(w)=w-lambda_b(H(w))=0`, with
`H(w)=H_static+(Sigma_c(w)+Sigma_c(w)^dagger)/2`. Its local inverse slope is
`Z_b=1/(1-lambda_b'(w))`. A root stopping tolerance in Ha controls this
scalar solve. Numerical resolution of the Hermitian spectrum also depends
on the eigensolve residual and the local frequency derivative.

At a candidate frequency, the selector measures

```math
\eta_H=\|HV-V\Lambda\|_F
  +32n\epsilon\max(1,\|H\|_F).
```

The floating-point term is a conservative matrix-precision scale; it is not
a fit-error estimate or a material convergence claim. This follows the
usual separation of eigenvalue error and eigenvector gap sensitivity in
the [LAPACK symmetric/Hermitian eigenproblem discussion](https://www.netlib.org/lapack/lug/node89.html).
The measured Ritz residual uses lambda, not the nonlinear target w.

With `D=V^dagger H'(w)V`, the local crossing guard additionally uses

```math
u_b=2|Z_b|(|f_b|+\eta_H),\qquad
v_{bj}=\sqrt{(D_{bb}-D_{jj})^2+4|D_{bj}|^2},
```

and includes j in the candidate cluster when
`|lambda_j-lambda_b| <= 2*eta_H+v_bj*u_b`. The self-pair speed is zero.
The factor two protects the Newton estimate against finite-residual
quadratic crossing examples. This remains a local first-order guard,
not a rigorous interval bound for an arbitrary nonlinear function. A
global statement would also require derivative/curvature bounds over
the relevant interval. Invalid or nonpositive Z never passes the selector;
a finite negative Z remains available as a diagnostic value.

For a numerically unresolved cluster P, scalar frequency response requires
`P H' P` to be proportional to P. The non-scalar part is checked against
`slope_floor*max(1,||P H' P||_F)`: an unrelated state's large derivative
cannot relax the cluster's test. A genuine crossing with a splitting
frequency derivative remains uncertified. A resolved avoided crossing
instead uses each simple eigenvalue's finite positive slope.

This changes neither scalar root residual/step tolerances, seeds, positive-
slope requirements nor the nearest-target rule. It also does not change
the reference-KS rule requiring complete requested degenerate subspaces.
The frequency certificate is not a generic orbital/geometry implicit VJP.

## Dominant roots of the real pole expansion

Given explicit real RPA poles and symmetric vertices, use the following
host-only initializer outside JIT and AD. The geometry adapter offers the
same operation through `model.pole_seeds(solver="secular")`.

```python
from gradscf import gw

candidates = gw.dominant_pole_seeds(base_energy, mo_energy, nocc, poles, couplings)
if not candidates.valid.all():
    raise ArithmeticError("The leading pole could not be isolated")
result = gw.g0w0_cd_restricted(**inputs, qp_initial=candidates.seeds,
                                qp_tol=1e-9, eta=1e-3)
```

Here `base_energy` includes the exchange and mean-field subtraction. Supply
all orbitals in the same order to the initializer and the CD solve. Check
`result.converged_mask`, `qp_weight`, `qp_residual` and branch continuity.
An explicit `qp_initial` prioritizes proximity to the supplied target.
It does not maximize the finite-width weight over every possible root.

### Why a scalar search works at zero width

For a fixed orbital, the Hermitian arrowhead model of
[Monino and Loos](https://doi.org/10.1063/5.0089317) has a central energy
$a$, bath energies $d_j$ and real couplings $v_j$. Merge repeated bath
energies by summing $r_j=v_j^2$ and set aside zero-weight states. On each
open interval cut out by the remaining poles,

$$
F(x)=x-a-\sum_j\frac{r_j}{x-d_j},\qquad
F'(x)=1+\sum_j\frac{r_j}{(x-d_j)^2}>0,\qquad
Z(x_*)=1/F'(x_*).
$$

The signs at the ends and monotonicity give one simple root per interval,
including the exterior intervals. The weights sum to one by orthogonality
of the eigenvectors. See [Jakovčević Stor, Slapničar and Barlow](https://doi.org/10.1016/j.laa.2013.10.007)
for interlacing and the conditioning of arrowhead eigenproblems.

The implementation orders candidate intervals using two elementary bounds.
For $R=\sum_j r_j$, Cauchy–Schwarz at a root bounds
$(x_*-a)^2$ by $R(1/Z-1)$. On an interior interval $I=(d_i,d_{i+1})$,
minimizing the two adjacent terms of $F'$ gives a second bound.

$$
Z(x_*)\leq \min\left(
 \frac{R}{R+\mathrm{dist}(a,I)^2},
 \frac{1}{1+(r_i^{1/3}+r_{i+1}^{1/3})^3/(d_{i+1}-d_i)^2}
\right).
$$

Only the first bound applies to the exterior intervals. The JAX solver
tightens it when an interval lies wholly above or below the static base.
Above the base, only lower poles contribute positive terms to the secular
sum. Dropping negative terms before Cauchy–Schwarz allows replacing R by
the mass to the left. Below the base use the mass to the right. In an
interior interval the first trial solves the two neighboring poles with
all other terms frozen at the midpoint. Safeguarded Newton steps then use
the complete equation. The bounds order the work. Termination uses the
remaining total spectral mass as well as the
strongest resolved competitor. A group of nearby roots could collectively
outweigh a single root. Unresolved mass remains in the comparison. The
winner must be separated from the original bath and pass the residual
check in the unreduced arrowhead. Floating-point error margins are
conservative diagnostics, not directed-rounding interval arithmetic.

With $M$ bath levels, working storage after the expansion is $O(M)$ per
orbital. Ordering costs $O(M\log M)$ and each function evaluation costs
$O(M)$. The worst case can still require every interval. The initializer
does not remove the cost of constructing the RPA expansion. Request the
original `gw.branches.pole_seeds` for the complete dense diagnostic groups.

### Why finite broadening needs a separate test

The real part of a broadened pole need not give a monotone equation.
For example, $F(x)=x-5\eta^2x/(x^2+\eta^2)$ has roots $0,\pm2\eta$.
Both outer roots have $Z=5/8$. This counterexample illustrates the loss
of the zero-width dominance test. It is a scalar model, not the detailed
CD formula. The actual CD solver retains the asymmetric broadening,
static subtraction and contour boundary rules. A successful local solve
does not establish global uniqueness. Only the accepted physical CD root
enters implicit differentiation.

## Choosing a method by mathematical structure

Decide what the calculation must return before choosing the numerical
solver. A small Dyson residual identifies a root. Spectral rank, branch
continuity and the cost of finding the root are separate questions.

| Problem | Useful structure and algorithms | Limitation for CD-GW |
| --- | --- | --- |
| A single isolated zero, with a reliable bracket | [Brent (1971)](https://maths-people.anu.edu.au/~brent/pub/pub005.html) combines interpolation and bisection. [Alefeld, Potra and Shi, Algorithm 748](https://na.math.kit.edu/alefeld/download/1995_Algorithm_748_Enclosing_Zeros_of_Continuous_Functions.pdf) also controls the enclosing interval. | Split at contour-mask changes. A sign change across a discontinuity is insufficient. A wide interval can contain several crossings. |
| A zero-width arrowhead | [Accurate arrowhead eigendecomposition](https://arxiv.org/abs/1302.7203) gives interlacing. [LAPACK DLAED4](https://www.netlib.org/lapack/explore-html/d7/dcd/group__laed4_ga8ecf391435afba887781b874d4acbf53.html) provides a related rational-interpolation strategy for diagonal plus rank one. | The two matrix structures have different secular equations. GradSCF uses the arrowhead equation and conservative weight ordering. |
| Many nearby shifts or spectral queries | [SuperDC](https://arxiv.org/abs/2108.04209) exploits numerical off-diagonal rank and fast Cauchy products. A [moment-based GW formulation](https://arxiv.org/abs/2301.09107) approximates the excitation spectrum with a smaller effective Hamiltonian. | Check numerical rank, close poles and moment convergence. Neither method is a drop-in exact replacement for an arbitrary finite-width CD model. |
| An expensive function on a real interval | [AAA](https://doi.org/10.1137/16M1106122) constructs a rational approximation from samples. [CD-WAC](https://doi.org/10.1021/acs.jctc.3c00555) targets the repeated evaluation of W in GW. | A surrogate can suggest candidates. Check the original residual, slope and missing candidates independently, particularly near a pole. |
| Matrix-valued nonlinear eigenproblems | [Güttel and Tisseur](https://doi.org/10.1017/S0962492917000034) review the general theory. [NLEIGS](https://doi.org/10.1137/130935045) uses rational interpolation. [Beyn](https://arxiv.org/abs/1003.1580) targets all eigenvalues inside a contour. | A holomorphic continuation is needed for contour integration. A piecewise real residual containing sign masks and real parts cannot be used directly. |
| Coupled roots and geometry changes | [Pseudo-arclength continuation](https://arxiv.org/abs/math/0603716) augments the system to pass simple folds. [Véril et al.](https://arxiv.org/abs/1807.07480) discuss branch changes in GW observables. | A regular augmented system does not guarantee differentiability with respect to the original geometric parameter. Restricted RI evGW and qsGW support [bordered arclength continuation](OUTER_RESPONSE.md#pseudo-arclength-with-bordered-newtongmres). A change in the sign of a partial QP slope is checked independently in evGW. |

Changing which propagators are updated can change the number and character
of solutions. [Schambeck, Golze and Wilhelm](https://arxiv.org/abs/2405.20473)
analyze that effect for the GW100 benchmark. Compare numerical root methods
at fixed G, W, broadening, quadrature and orbital labels before comparing
the underlying physical models. For orbital self-consistency see
[Bruneval and Gatti](https://doi.org/10.1007/128_2013_460), and for RI
representations see [Ren et al.](https://arxiv.org/abs/1201.0655).

Only the documented solver options are implemented. The other algorithms
above are research alternatives. A useful benchmark counts screening
builds and independent right-hand sides as well as scalar evaluations,
separates search from refinement, and reports changes to the selected
branch and downstream observables.
