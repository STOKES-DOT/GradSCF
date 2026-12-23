# Nonadiabatic couplings and response-mode derivatives

Use `gradscf.tools.nac` with a converged molecular reference at a single geometry.
The [runnable example](../../../examples/nac/molecular.py) evaluates CIS, TDHF and
full static BSE on the same molecule. Enable JAX float64 before creating arrays.

## Choose the observable

| Input | Physical interpretation | Available pairs |
| --- | --- | --- |
| RHF singlet CIS, spin-conserving UCIS | Derivative of the normalized CIS wavefunction in the laboratory frame | 0–I and I–J |
| KS TDA | Singles pseudo-wavefunction | 0–I and I–J |
| Static TDA-BSE | Electron–hole singles model over the supplied reference | I–J, also 0–I for restricted singlets |
| Full TDHF, TDDFT, static BSE | Positive-frequency mode connection with the indefinite RPA metric | I–J |

A full RPA mode represents a linear response. Its connection does not establish
a many-electron overlap or a quadratic-response TDDFT coupling. The electrical
transition dipole and the overlap of transition densities are different observables.
The laboratory convention retains rigid translation and rotation contributions.
No electron translation or rotation factors are applied.

## Molecular use

~~~python
from gradscf import ci, tdscf
from gradscf.tools import nac

# mf is a converged RHF object. No previous CIS solve is necessary.
problem = nac.prepare(ci.CIS(mf))
one = nac.coupling(problem, states=(1, 2))
assert one.valid
print(one.energy_gap, one.vector, one.weighted)

all_pairs = nac.couplings(problem, states=(0, 1, 2), batch_size=1)
velocity_coupling = nac.directional(problem, states=(1, 2), direction=velocity)
td_modes = nac.coupling(tdscf.TDDFT(mf), states=(1, 2))
~~~

State 0 is the reference. Positive labels count from 1 in order of increasing
excitation energy. `vector` has shape (atoms, 3) in bohr⁻¹, with the derivative
on the second state. `energy_gap` is the signed difference $E_J-E_I$ in Ha.
`weighted` is the product of the two, in Ha/bohr. With a velocity in bohr per
atomic time the directional result is in inverse atomic time. For normal modes,
pass the actual Cartesian displacement, including any desired mass or zero-point
scaling. Multiple states give two leading state axes in the supplied order.
Use `couplings(..., direction=v)` for the whole set in one JVP.

The solver defaults to Davidson. Pass `solver=EigenSolverConfig(...)` to
override solver controls. State labels determine the root count, with a
guard beyond the requested window when available. The module resolves its
own local eigenframe and uses unit metric norm, including for restricted TD.
The phase can differ from previously stored amplitudes. Align phases and
track states before comparing geometries. Rebuild the problem after moving
the reference. The TD adapter uses an implicit local SCF response with the
converged coefficients as its anchor.

The molecular TD adapter accepts real RHF/RKS and UHF/UKS with full or
unscreened direct J/K, HF, LDA, GGA and global hybrids supported by the
underlying moving model. Use zero direct screening tolerance. Frozen CIS
spaces, custom TD kernels, meta-GGA, range separation and RI-SCF need
separate moving models. A custom operator may instead supply a `Problem`.

## GW and screened interactions

~~~python
from gradscf import bse
from gradscf_tools.gw_response import MolecularGW

gw_model = MolecularGW(mf, method="evgw", frequency="poles", eta=0.001,
                       auxbasis="def2-universal-jkfit", max_cycle=80)
problem = gw_model.nac_problem(config=bse.BSEConfig(tda=False))
pair = nac.coupling(problem, states=(1, 2))
~~~

The same entry supports molecular G₀W₀, evGW₀, evGW and restricted qsGW
with the frequency backends supported by `MolecularGW`. Use CD for qsGW.
With evGW₀, reference screening remains geometry dependent. For evGW one
can supply `initial_guess` in Ha to follow a previously identified branch.
The optical space and the screening window are independent. Differentiation
includes orbital rotation, changes to QP energies and static screening.
Canonical orbital isolation, stationary SCF, valid QP roots, a smooth
branch and stable screening are prerequisites. Check branch continuity
under displacements before interpreting a derivative.

A BSE facade over a converged full-window G₀W₀ or evGW₀/evGW source can
also go directly to `nac.coupling(bs, states=(1, 2))`. Use explicit GW
density fitting or restricted conventional integrals and the original
screening window. Unrestricted BSE needs RI and spin-conserving channels.
The adapter checks the rebuilt spectrum against the source at 10⁻⁶ Ha.
Saved arrays alone cannot supply the moving reference. Use the explicit
model for qsGW. Matsubara scGW lacks the required static QP reference.

## Differentiated quantity

For real, normalized columns $z_i$, let $H z_i=\omega_i J z_i$ with
$J=I$ in TDA or $J=\mathrm{diag}(I,-I)$ in RPA. The upper triangle of
the projected operator gives all requested pairs. With the reference
columns and energies held fixed in the coordinate partial derivative,

$$
h_{ij}=\partial_R [z_i^T H(R) z_j]
       +(\omega_j-\omega_i)z_i^T J\Gamma_R z_j,\qquad
d_{ij}=h_{ij}/(\omega_j-\omega_i).
$$

Here $\Gamma_R$ differentiates transport of the moving orbital basis. Define
$M=C_L^T S(R_L,R_R) C_R$ with the bra held fixed. For a real singles
amplitude $X$, differentiate $M_{oo} X M_{vv}^T$ at coincident geometries.
The off-diagonal occupied–virtual overlap gives the reference contribution
$d_{0I}=\sqrt{2}\sum_{ia} X^I_{ia}\partial_R M_{ia}$ for restricted singlets.
Unrestricted channels sum with unit spin weights. Apply the same transport
to X and Y for RPA, with the minus sign on Y from J. This is a local
first derivative. A finite displacement needs the full overlap for CIS.

The VJP differentiates operator actions, including upstream implicit
responses, with one evaluation of the electronic problem per linearization.
A directional JVP avoids building the Cartesian derivatives. Use
`batch_size` to limit concurrent pullbacks. There is no full excitation
matrix derivative or per-pair Ritz-vector solve. Molecular adapters are
first order. Only use `Problem(..., first_order=False)` for custom
isolated-root models whose upstream primitives support mixed AD. This
retains the dependence of the reference eigenvectors on model parameters.

## Near a degeneracy

Check `valid` before using an output. A gap below the absolute threshold
(default 10⁻⁸ Ha) plus the two Ritz residual norms invalidates individual
labels. Undefined pair entries return NaN. No level shift is added.

~~~python
block = nac.subspace(problem, states=(1, 2))
assert block.valid
print(block.projected_derivative, block.external_gap)
response = nac.projector_jvp(problem, states=(1, 2), probes=probes, direction=v)
~~~

Choose a complete cluster separated from the other roots. The projected
derivative is a small matrix per coordinate. Its diagonal gives excitation
gradients for isolated roots. In a degenerate cluster it transforms with
the frame, and its eigenvalues along a displacement give first-order
splittings. The second call returns $P B$ and $(\partial_v P)B$ for fixed
probe columns $B$ in the modeled transition space, $P=UU^TJ$. A
metric-constrained solve retains the entire complement including negative
RPA partners. Neither observable assigns a unique derivative to an individual
member of a degenerate group.

## An actual crossing in H₃⁺

The [equilateral H₃⁺ example](../../../examples/nac/h3_intersection.py)
follows the lowest pair of excited singlets at a side length of 1.8 bohr.
This is the equilateral intersection described by
[Barragán et al. (2006)](https://doi.org/10.1063/1.2193516).
Run it from the repository root with the native CPU integrals built.

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu python examples/nac/h3_intersection.py --basis def2-svp
~~~

For repeated geometries, use the SCF scan option of the TD adapter. It
reconverges the reference at each input before taking the one-sided
derivative. Restrict the scan to one stable SCF branch with unchanged
occupations, basis and atom ordering.

~~~python
from dataclasses import replace
import jax
from gradscf_tools.tddft_response import nac_problem

model = nac_problem(mf, tda=True, forward="scf")
pair_at = jax.jit(lambda r: nac.coupling(replace(model, coordinates=r), states=(1, 2)))
pair = pair_at(model.coordinates + displacement_bohr)
~~~

For the two orthonormal distortions, let $G_k$ be the corresponding
two-by-two projected derivatives from the same Ritz frame. Put
$B_{1k}=(G_k)_{11}-(G_k)_{22}$ and $B_{2k}=2(G_k)_{12}$.
The linearized energy gap is $\|Bq\|_2$. Two nonzero singular values
establish a cone and are independent of the basis within the pair.
Here both values agree by symmetry. On approach along the first axis,
the magnitude of the transverse coupling scales as $1/(2|q_1|)$.
Its product with the gap tends to half the gap slope along this path.
At zero displacement use the full projected matrices or projector
response. Sorted individual energies have a cusp there.

The [finite-difference test](../../../tests/nac/test_intersection.py) uses
independently reconverged PySCF states, a central difference of the
transported two-state projector and a polar alignment of the split
eigenframes. It also checks the sign acquired by each state after a closed
loop. Pointwise signs from independent diagonalizations are arbitrary.

## Further reading

- [Fatehi et al., CIS derivative couplings and translation factors](https://doi.org/10.1063/1.3665031)
- [Ou et al., RPA pseudo-wavefunctions](https://doi.org/10.1021/jp5057682)
- [First-order derivative couplings from adiabatic TDDFT response theory](https://pubmed.ncbi.nlm.nih.gov/25681894/)
- [Villani et al., TDA TDDFT and BSE coupling vectors in WEST](https://arxiv.org/abs/2612.03238)
