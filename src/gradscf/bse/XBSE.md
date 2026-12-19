# Experimental RO-GW and spin-adapted X-BSE

For the four-center CD path use `gw.rogw(mf, conventional=True)` and
pass the result directly to `bse.xbse`. The common-orbital result supplies
`mo_eri` and `screened_eri`. Its two dense fourth-order MO tensors must
fit the memory budget. No AO-pair spectral factorization is required.
`MolecularROGW` defaults to this representation for CD without an
auxiliary basis. The separate spectral reference (`frequency="poles"`)
uses the original factor representation.

This is a candidate static molecular TDA model for a highest-weight determinant
with common spatial orbitals. It assumes real collinear orbitals, integer
occupations, spin-independent interactions and no spin-orbit coupling or
magnetic field. Energies are in Hartree. The scalar QP increment and the
selective pair interaction are model choices. Their relation to a conserving
GW functional derivative remains open.

## Run a calculation

```python
from gradscf import bse, gto, gw, scf

mol = gto.M(atom="C 0 0 0; H 1 0 .4; H -1 0 .4",
            unit="Angstrom", basis="sto-3g", spin=2)
mf = scf.ROHF(mol, init_guess="hcore", conv_tol=1e-10,
              conv_tol_density=1e-9, conv_tol_grad=1e-8).run()
charged = gw.rogw(mf, starting_point="scalar", frequency="poles")
neutral = bse.xbse(charged, kernel="selective")
print(neutral.reference_root, neutral.reference_weight)
for spin2, sector in sorted(neutral.sectors.items()):
    print(spin2 / 2, sector.e, sector.roots.converged)
```

Here the keys 0, 2 and 4 mean singlet, triplet and quintet. Each block
contains one representative of each multiplet. The reference block includes
the zero root. A negative energy places the state below the selected reference.
For a triplet source, `-neutral.sectors[0].e[0]` is the reference triplet
minus the lowest singlet. Check `reference_root` before equating that number
to a gap between the lowest states of each spin.

Use a common origin for vertical spectra. For example, request at least
six roots per sector for five excited singlets and five triplets.

```python
from_s0 = neutral.relative_energies(spin2=0)
singlets = from_s0[0][1:6]  # S1 through S5 relative to S0
triplets = from_s0[2][:5]   # T1 through T5 relative to S0
from_t1 = neutral.relative_energies(spin2=2)
within_triplet = from_t1[2][1:6]
```

The energy origin is an explicit state. The method retains signed differences
and the origin itself. Check spin ordering and convergence before interpreting
a chosen origin as the ground state.

Use `bse.xbse(charged, kernel="screened")` for an all-screened control
without repeating GW. Use `solver="davidson", nroots=3` to request at most
three lowest roots per sector, including the reference. Increase this number
if the reference is outside the resolved space. The default dense solver
returns all roots for small systems. The standard `bse.BSE` implementation
and its optical property interfaces are unchanged.

## Single-particle construction

[RO-GW](../gw/ro.py) orders the shared MO frame by closed (C), singly
occupied (O) and virtual (V) columns. It takes the two physical spin Focks
from a converged ROHF or high-spin ROKS state. RHF and RKS serve as
closed-shell controls. All projectors below act in the orthonormal MO frame.

- `starting_point="scalar"` diagonalizes the C, O and V blocks of
  $F^0=(F^\alpha+F^\beta)/2$ once and shares the poles between spins.
- `starting_point="semicanonical"` diagonalizes the occupied and virtual
  blocks of each spin Fock separately.

Both paths use occupations $(n_C+n_O,n_C)$. Screening uses the sum of
the two spin channels at those occupations. The static diagonal in the
Dyson equation is $\langle p\sigma|h+J[D^0]-K[D^\sigma]|p\sigma\rangle$.
Using this diagonal retains the static exchange splitting for the scalar
start and replaces the reference XC potential for ROKS. A fitted SCF
can supply its RI factors. For direct SCF supply a GW `auxbasis`. A
separate auxiliary fit changes the GW interaction and its static baseline.

For spin-scalar CD G0W0, `gw.rogw(mf, nvir=32)` computes QP energies
for C, O and the 32 lowest scalar virtual poles. G and W retain every
orbital. The response uses this smaller common frame. The embedding
`charged.response_basis` maps it to the full MO frame. Check the
excitation spectrum as the window grows. A cut through a virtual cluster
is rejected. The default `nvir=None` keeps the complete space.

| Option | Meaning and limits |
| --- | --- |
| `method="g0w0", frequency="cd"` | Default unrestricted contour deformation with graphical selection. Check `charged.gw.qp_graphical`, `qp_weight` and `qp_residual` for competing peaks. |
| `method="g0w0", frequency="poles"` | Small FP64 reference. All direct RPA modes, zero broadening, isolated QP with largest spectral weight. Dense pole dimension $1+n_{MO}\sum_\sigma n_{occ,\sigma}n_{vir,\sigma}\le 1024$. |
| `method="evgw0"` or `"evgw"` | CD eigenvalue iterations, frozen or updated screening spectrum respectively. The static diagonal remains fixed. |
| `method="hf"` | Unscreened control without correlation self-energy. The physical HF limit requires ROHF and a consistent interaction in both steps. |

The [spectral implementation](../gw/_ro_poles.py) evaluates the RPA
square root in the transition basis, avoiding an arbitrary choice of
eigenvectors within a degenerate RPA subspace. It selects the QP from an
enlarged Hermitian matrix and attaches the implicit diagonal Dyson root
derivative. A weight below 0.5 can be the largest weight. A tie, a dark
pole collision or a failed Dyson residual check invalidates that branch.

To inspect competing poles on small references, request the leading
spectral groups in the same solve.

```python
qp = gw.rogw(mf, frequency="poles", starting_point="scalar", nbranches=3)
print(qp.branches.energies, qp.branches.weights)
print(qp.branches.margin, qp.branches.valid)
print(qp.branches.runner_up_ratio, qp.branches.pole_gap)
print(qp.gw.qp_residual)
```

The final index orders groups by decreasing central spectral weight.
Contributions within a degenerate group are summed before ranking.
The energy is a weight-averaged centroid in Hartree. The margin is the
dimensionless weight difference between the two leading groups. Report
the weights as well as the margin. An isolated winner can have a small
weight, and an almost tied runner-up can cause a branch change. The
diagnostic arrays are stopped during AD. The selected QP root still
uses implicit differentiation. Omitting `nbranches` sets
`qp.branches` to `None`. For CD use the [molecular solver controls](../gw/QP_SOLVERS.md).

Use `runner_up_ratio` ($Z_2/Z_1$) to measure competition and `pole_gap`
to measure the distance in Ha to the closest bath energy
$\varepsilon_m \pm \Omega_\nu$, including modes with zero coupling. The
distance between two Dyson roots is a separate observable. A small
residual certifies the equation at the selected energy. It cannot establish
the physical identity of a peak across geometries. Inspect coexisting
branches before differentiating through a crossing.

The [MOLGW graphical solver](https://github.com/molgw/molgw/blob/7d5174ec37eeac8f23811ecd16472c6efde175d1/src/m_selfenergy_tools.f90#L398-L431)
ranks interpolated crossings by weight in a finite grid.
[CP2K's local search](https://github.com/cp2k/cp2k/blob/1a41bd5b41a2259de3f9c73af10daee66915280d/src/rpa_gw.F#L4895-L4990)
selects the largest weight near a Newton solution and can flag competing
solutions. [PySCF CD](https://github.com/pyscf/pyscf/blob/fabc6273e444a34118989f0cc9697ac7381e51d0/pyscf/gw/gw_cd.py#L133-L168)
uses a local secant iteration. These choices depend on the self-energy
representation. Keep the frequency model fixed when comparing policies.

For one electron the spin tensor contains only doublets. For the
two-electron triplet reference, the two open orbitals supply three
independent singlet OO combinations. Neither reference has a closed
orbital. Therefore the selective and all-screened kernels are identical,
and these cases test the propagator, self-screening and truncation.
Testing the CV correction requires a closed and a virtual orbital.

## Charged poles and neutral response

`charged.qp_hamiltonian` holds the two charged operators. The proposed
neutral scalar is `charged.response_f0`,

$$
F^0_{\rm resp}=F^0_{\rm RO}+\tfrac12\sum_\sigma
 U_\sigma\operatorname{diag}(E^{QP}_\sigma-\varepsilon^0_\sigma)U_\sigma^T .
$$

Here $U_\sigma$ maps pole orbitals into the common MO frame. Replacing this
formula by the average charged operator would drop interblock elements in
the scalar start. The H4 control below changes the triplet reference weight
from 0.997035 to 0.978293 when those terms are dropped.

For whitened factors $B$ let $V=B^T B$, $W=B^T\epsilon^{-1}(0)B$.
Let $P$ select CV and VC orbital pairs and $Q=I-P$. The selective model uses

$$
\mathcal U=V-Q(V-W)Q,\qquad
F^z_{\rm resp}=-\tfrac12 K_W[P_O],\qquad
h_{\rm eff}=F^0_{\rm resp}-J_{\mathcal U}[D^0]+\tfrac12K_{\mathcal U}[D^0].
$$

The all-screened control uses $\mathcal U=W$. Both retain the same
open-orbital exchange because neither pair in $(pu|uq)$ is CV for $u$ in O.
The spin-flip kernel is $-\mathscr P\mathcal U$ with
$(\mathscr P\mathcal U)_{pq,rs}=\mathcal U_{pr,qs}$. The opposite-spin
kernel is $\mathcal U$ and the parallel-spin kernel is their sum.
The six kernel constraints of Qin et al. were derived for a doublet.
Using this model for higher spin is an extension.

```python
model = bse.build_xbse_model(charged.response_f0, charged.factors, charged.screened,
                             ncore=charged.ncore, nopen=charged.nopen)
op, basis = bse.build_xbse_operator(model, spin2=2, ms2=0)
print(model.h_eff, model.fz, basis.labels)
```

`model.interaction(p, q, r, s)` exposes individual chemists' integrals.
`model.reference_energy` is the effective determinant's electronic expectation.
It excludes nuclear repulsion. The shift from rediagonalization is returned
separately as `neutral.reference_shift`.

## Exact one-electron neutral control

For $N=1$ the doublet reference and OV excitations span the supplied
one-electron space. Every two-body term annihilates it. With $P=P_O$,
the following scalar input gives $h_{\rm eff}=h_{\rm core}$ identically.

$$
F^0_{1e}=h_{\rm core}+J_W[P]-\tfrac12 K_W[P],\qquad
F^z_{1e}=-\tfrac12 K_W[P].
$$

The implementation uses $h_{\rm core}$ directly in the action and its
occupied diagonal for the determinant energy. The constraint leaves the
charged addition and removal spectra untouched. Adding a second electron
introduces genuine interactions. For background on self-interaction in
one-electron GW see [Nelson et al.](https://arxiv.org/abs/cond-mat/0701592).

```python
# For an N=1 RO-GW source in the O/V frame
raw = bse.xbse(charged)
control = bse.xbse(charged, one_electron="exact")
d_from_d0 = control.relative_energies(1)[1]

# The same control can be assembled without solving a charged QP equation.
model = bse.one_electron_model(hcore_mo, factors, inverse_dielectric)
```

The default retains the scalar QP model for error analysis.
The control is exact in the supplied orthonormal frame. For a truncated
frame the projected $h$ and its moving subspace determine the spectrum.
This boundary condition provides no correction for an embedded
one-electron fragment in a larger system.

## Spin projection and a reduced kernel update

The [spin basis](_spin_tensor.py) uses the rank-0 and rank-1 one-body
tensors on the reference multiplet. Highest-weight Clebsch–Gordan
combinations and spin lowering generate the other projections. Diagonal OO
contrasts remove the redundant lowering of the reference. The same-spin
block retains the actual reference as a basis vector. The spin-free
Hamiltonian and spin-complete projection together enforce multiplet
degeneracy. The initial RO determinant need not diagonalize this Hamiltonian.

For a fixed choice of poles, the selective correction simplifies further
**within this particular truncated space**. Relative to the fully screened
Hamiltonian, the normal-ordered scalar, one-body and spin splitting changes
vanish. Every remaining term has a CV pair. Orient it as a de-excitation
$E_{ia}$ on the ket or use its adjoint on the bra. The ket must have both a
core hole and a virtual electron. Spin summation selects CV(0), returning
the reference multiplet. Two simultaneous CV de-excitations annihilate
every ket in this truncation. The other endpoint is a charge transition
from the reference. Hence only the $S_t=S$ block changes before recentering.

Let $T$ collect RI transition densities, with a factor $\sqrt{2}$ for CV(0),
one for CO or OV and zero for the other columns in the implemented phase
convention. Define $D=T^T(I-\epsilon^{-1})T$ and let $P_0$ select the CV(0)
columns. The [operator](_tensor_action.py) applies

$$
\Delta A=P_0 D + D P_0 - P_0 D P_0,
\qquad \operatorname{rank}(\Delta A)\le 2n_C n_V.
$$

The subtraction counts CV(0)–CV(0) once. The other spin sectors can
still acquire a common shift through the reference eigenvalue. This
explains why the lowest singlet–triplet gap may barely distinguish the
kernels even if same-spin excitation energies change appreciably.
Tests compare this reduction with independent Slater–Condon projections
of the full selective Hamiltonian.

The base screened action groups determinants by the strings left after
deleting one or two electrons. A determinant contains at most one virtual
electron. If it remains in the spectator string, all deleted indices
belong to C or O. Otherwise one member of each deleted pair still belongs
to C or O. With $m=n_C+n_O$, this bounds the two RI projections by
$(n_{MO}m)^2$ entries each. Amplitude panels use at most $n_{MO}m$ or
$m^2$ rows per two-hole string, times the simultaneous vector count.
Davidson avoids the full interaction and dense response matrices.
`max_memory` checks selected arrays in decimal MB. It does not cap the
compiler, Python host maps or AD tape.

## Reference selection and differentiation

The reference index maximizes squared overlap with the reference CSF in
the same-spin sector. Davidson starts with that CSF explicitly, low-gap
configurations and a reproducible random complement. A small residual
alone only certifies an eigenpair. Check the root ordering against a
larger search space near a crossing. In a partial solve the missing total weight bounds
the weight of any unseen root. An unresolved maximum fails in eager mode
and yields invalid shifted energies under tracing. Inspect
`sector.roots.response_valid` and `sector.roots.converged`. The ordinary
eigenvectors are diagnostic. Isolated energies carry the shared implicit
spectral response. Treat crossings, degenerate orbital blocks, changes of
RI rank and branch changes separately.

For JAX transformations start with
`gw.ro_gw_from_integrals(spin_fock, hcore, factors, ncore=..., nopen=...)`
and pass its result to `bse.xbse`. Occupations, spin labels and all
shapes are static. The molecular facade snapshots a converged reference.
The tests differentiate the common-MO inputs through the QP solve,
screening, neutral eigenvalues and reference recentering. A molecular
geometry gradient also needs the response of the orbitals and integrals.

## Numerical checks

[Reproduce the H4 example](../../../examples/bse/ro_gw_xbse.py) with CPU
float64, four normalized s Gaussians of exponent 0.5 bohr⁻² and the coordinates
in the example. The independent NumPy/SciPy prototype supplied with the
proposal uses the same maximum-weight pole prescription. The H4 space has
8 singlet, 7 triplet and 1 quintet representatives, giving 34 states over
all projections. The FCI comparison checks the spin of both lowest roots.

| H4 method | $E(T)-E(S)$ in eV | $E(T')-E(T)$ in eV |
| --- | ---: | ---: |
| FCI | 0.570207 | |
| ROHF tensor CIS | 0.675896 | 9.372632 |
| Semicanonical, fully screened | 0.607118 | 9.503426 |
| Semicanonical, selective | 0.607120 | 9.507183 |
| Scalar, fully screened | 0.581564 | 8.708317 |
| Scalar, selective | 0.581582 | 8.708614 |

As an additional sensitivity check, the CH2 example above has a competing
alpha QP pair at orbital index 2. The two spectral roots are approximately
−0.598830 and −0.537857 Ha with weights 0.520 and 0.455. The largest-weight
route predicts a first excited triplet at 10.920965 eV relative to the
reference. A historical CD run with 48 points, 0.001 Ha broadening and the
former secant solver gave 10.098528 eV. Both calculations used the scalar
start and selective kernel.
A small Dyson residual alone cannot distinguish the physical branches.

### HF comparison with XTDDFT

The [XTDDFT reference implementation](https://github.com/Quantum-Chemistry-Group-BNU/XTDDFT/tree/820d22f28a36706803b9bd75b183e4c1f19a9a30)
uses separate solvers for the three spin channels. The H4 regression
uses the geometry and basis above, PySCF 2.9.0 ROHF, CPU FP64, dense
`XTDA(method=0)`, `XSF_TDA_down(method=2, SA=3)` and
`SF_TDA_up(method=2)`. Compare the raw eigenvalues in Hartree before
applying the X-BSE reference shift. The eight singlets and one quintet
agree directly.

For the same-spin comparison remove the reference row and column.
[XTDA's large-spin matrix plus ΔA](https://github.com/Quantum-Chemistry-Group-BNU/XTDDFT/blob/820d22f28a36706803b9bd75b183e4c1f19a9a30/XTDDFT/xtda.py#L634-L702)
and the finite-spin projection differ in the CO and OV couplings to
CV(1) in this HF test. The latter carry an additional
$\sqrt{(S+1)/S}$. The regression removes that factor only in a comparison
matrix. The physical X-BSE solver keeps the finite-spin coefficients
and the reference. This comparison tests spin algebra in the HF limit.
Screened kernels and general XC functionals require independent tests.

## Fragment separation

The [two-fragment example](../../../examples/bse/xbse_fragments.py) duplicates
the post-GW H3 doublet in disjoint orbital and auxiliary spaces. The total
reference has parallel spins. Both the effective one-body operator and the
determinant energy were checked for additivity to $10^{-12}$ Ha. FCI of
the **same effective Hamiltonian** gives $|E(AB)-2E(A)|<10^{-14}$ Ha.
The lowest reference-connected tensor roots give the following defects.

| Propagator | Selective | Fully screened |
| --- | ---: | ---: |
| Scalar | +29.390 meV | +29.359 meV |
| Semicanonical | +30.709 meV | +30.675 meV |

Thus the reference shift in this truncated construction is not size
consistent in this test. Even at exact separation the projected space
lacks products of independent local excitations mixed into the monomer
reference. This is a test of the neutral truncation after GW. It does
not measure a binding energy or a size error of the charged solver.

The model does not establish a general improvement over conventional BSE,
a positive pair interaction or the full dynamical Ward identity.
In particular $V=[[1,0.9],[0.9,1]]$ with $W=V/2$ on a CV and a
non-CV pair yields $\det(\mathcal U)=-0.31$. No Cholesky factor of the
mixed tensor is assumed. This version excludes the antiresonant block,
dynamical kernels and optical matrix elements.

## References

- [Li and Liu (2010)](https://doi.org/10.1063/1.3461163) describe spin-adapted
  open-shell response. [Zhao and Li](https://arxiv.org/abs/2511.16906)
  develop the spin-flip-down XSF-TDA construction.

- [Jin, Su and Yang (2019)](https://doi.org/10.1021/acs.jpclett.8b03337)
  motivate subspace diagonalization for single-particle propagation.
  [Li and Yang (2022)](https://arxiv.org/abs/2207.06520) discuss the
  correlated extension. The two RO starting points here are separate choices.
- [Tsuchimochi and Scuseria (2010)](https://arxiv.org/abs/1008.1607)
  describe the constrained open-shell HF construction.
- [Monino and Loos (2021)](https://arxiv.org/abs/2101.08680)
  discuss conventional spin-conserving and spin-flip BSE kernels.
- [Wang et al. (2025)](https://doi.org/10.1021/acs.jctc.5c00714)
  derive the zero-excitation-energy condition for spin flips.
- [Qin et al. (2026)](https://doi.org/10.1021/acs.jctc.6c01470) and the
  [supplementary spin blocks](https://arxiv.org/pdf/2607.19933#page=41)
  supply the kernel identities and spin-tensor conventions.
