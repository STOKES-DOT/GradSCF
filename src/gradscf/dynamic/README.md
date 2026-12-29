# Multistate nonadiabatic dynamics

Use atomic units (bohr, Hartree, electron masses and atomic time).
The FSSH driver accepts either a real fixed-basis Hamiltonian or a molecular
model that recalculates the electronic structure as the nuclei move.
The molecular adapter follows NAC numbering, with label 0 for the reference.
The trajectory uses zero-based **indices into the selected list**. In the
two-state H₃⁺ LVC example indices 0 and 1 correspond to S₁ and S₂.

| Package | Role |
| --- | --- |
| `dynamic.electronic` | Total energies, forces, couplings and moving orbital bases |
| `dynamic.tracking` | Signed overlaps, assignments and polar transport |
| `dynamic.sampling` | Thermal harmonic Wigner sampling and incoherent mixtures |
| `dynamic.mean_field` | Differentiable Ehrenfest trajectories in a fixed basis |
| `dynamic.models` | Linear vibronic coupling (LVC) potentials and Wigner initial conditions |
| `dynamic.hopping` | Shared nuclear integration, fewest switches, momentum rescaling and trajectory statistics |
| `dynamic.hopping.adiabatic` | Electronic propagation with velocity-projected derivative couplings |
| `dynamic.hopping.local` | Electronic propagation with signed overlaps and local diabatization |
| `dynamic.quantum` | Multimode quantum wavepacket reference using split-operator FFT |

## Quick start

~~~python
import jax
jax.config.update("jax_enable_x64", True)
from gradscf import dynamic

model = dynamic.LVC.cone(.12525991306)
packet = dynamic.Gaussian((-.36, .06), (16., 0.), (.075, .075))
settings = dict(mass=1836.15267343, dt=.25, steps=256, initial_state=1)
key = jax.random.key(31)
out = dynamic.fssh(model, packet, method="local", ntraj=4096, key=key, **settings)
assert out.valid.all()
print(out.populations[-1], out.electronic_populations[-1])
path = dynamic.trajectory(model, packet.position, packet.momentum,
                          method="adiabatic", key=key, **settings)
ref = dynamic.wavepacket(model, packet, grid_size=160, half_width=2.5, **settings)
print(ref.populations[-1], ref.norm[-1])
~~~

Use the same ensemble size and key for paired comparisons. Each coordinate in
a packet has probability standard deviation $\sigma_k$ and momentum deviation
$1/(2\sigma_k)$. The ensemble samples this product Gaussian in phase space.
The quantum initial state multiplies the corresponding nuclear wavefunction
by the adiabatic eigenvector at each grid point, aligned to the packet center.
Keep negligible initial amplitude across its phase cut. The sampled nuclear
Gaussian approximates the initial quantum preparation and does not include
the spatial variation of the electronic state in its Wigner transform.

A single path starts at the specified point and momentum. All history arrays
start at time zero. The time series in an ensemble contain active-surface
fractions, mean electronic populations, mean total energy, RMS and maximum
absolute energy change relative to each trajectory's initial energy,
maximum norm error, per-step accepted and frustrated hop counts, and a
cumulative validity flag. The energy uses the active surface. The two
population estimators can differ, particularly after frustrated hops.
Ensembles store reduced quantities as they advance.

## Multi-device ensembles

Use the same model, packet and random key for a paired single-device and
multi-device run. This example uses the LVC setup above. For on-the-fly
dynamics replace the model with a `dynamic.molecular` instance and supply a
packet in flattened Cartesian coordinates.

~~~python
gpus = jax.local_devices(backend="gpu")

def propagate(key, devices):
    return dynamic.fssh(model, packet, key=key, ntraj=4096, method="local",
                        devices=devices, **settings)

single = jax.jit(lambda k: propagate(k, None))
distributed = jax.jit(lambda k: propagate(k, gpus))
reference = jax.block_until_ready(single(key))
result = jax.block_until_ready(distributed(key))
assert result.valid.all()
print(result.energy.sharding, result.hops.sum())
~~~

- `devices=None` preserves single-device execution. A sequence selects
  distinct devices on one host and one platform. `ntraj` is the global count.
  Each device receives complete trajectories, including their SCF, GW and
  Davidson guesses. Individual electronic solves stay on one device.
- Starting coordinates, labels and random draws use the original global
  indexing. The first few devices take one extra trajectory for an uneven
  split. There are no padded SCF evaluations. Collective sums, maxima and
  validity checks combine the time series after propagation. The result is
  replicated. Floating-point reductions can differ in the last few bits.
- `trajectory_batch_size` independently bounds the number of trajectories
  carried in each local block. With the default `None`, molecular evaluations
  run sequentially within each device and fixed-basis models use vectorization.
  Explicit blocks of width greater than one also vectorize molecular
  evaluations. Some native integrals still run serially over different
  geometries, so this can be slower. Width one minimizes live electronic
  storage. Initial samples and random draws still use the global count.
- For timings, compile each configuration once, synchronize each repetition
  and compare at fixed total trajectory count. Check event counts, active
  populations, energy drift and validity before interpreting speedups.

## On-the-fly molecular trajectories

Start with a converged real mean-field object. This example starts on S₂
in the list (S₀, S₁, S₂). Supply Cartesian momenta with the same shape as
the coordinates and masses per atom or per coordinate.

~~~python
from gradscf import ci, dynamic

live = dynamic.molecular(ci.CIS(mf), states=(0, 1, 2))
point = live.evaluate(live.coordinates.ravel())
assert point.valid
force_on_S2 = -point.gradient[2, 2].reshape(live.coordinates.shape)
path = dynamic.trajectory(live, live.coordinates, momentum, mass=masses,
                          initial_state=2, method="local", key=key,
                          dt=.25, steps=40)
assert path.valid.all()
~~~

Each endpoint uses one stationary reference and a shared linearization of
the projected excitation operator. The diagonal derivatives include the
SCF reference gradient. Off-diagonal entries are the gap-weighted derivative
couplings in that same electronic frame. The driver carries the previous
endpoint forward. The [H₃⁺ example](../../../examples/dynamic/h3_on_the_fly.py)
starts slightly off the exact crossing. A single path does not estimate
the probability of switching.

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu python -m examples.dynamic.h3_on_the_fly --method local
PYTHONPATH=src JAX_PLATFORMS=cpu python -m examples.dynamic.h3_on_the_fly --full --method adiabatic
~~~

- CIS and UCIS use singles wavefunctions. TD TDA uses a singles model.
  Full TDHF, TDDFT and BSE use response modes with the indefinite X/Y
  metric and require excited labels only. For example, use
  `dynamic.molecular(tdscf.TDDFT(mf), states=(1, 2, 3))`.
  The [NAC restrictions](../tools/NAC.md) on spin, reference and XC apply.
- For static BSE use a moving GW model with explicit frequency and branch
  settings. The potential surface is modeled as $E_\mathrm{SCF}+\Omega_I$.
  A small QP residual cannot establish continuity of a GW branch.
  Check this separately and ensure that required canonical orbitals are isolated.

~~~python
from gradscf import bse
from gradscf_tools.gw_response import MolecularGW

source = MolecularGW(mf, method="evgw", frequency="poles", forward="scf",
                     auxbasis="def2-universal-jkfit", max_cycle=80)
live = dynamic.molecular(source, states=(1, 2), config=bse.BSEConfig(tda=False))
~~~

For two points, use `live.overlap(q0, old, q1, new)` with flat Cartesian
arrays and the corresponding Surface objects. CIS uses finite-geometry
Slater overlaps. The X/Y overlap models the real mode connection through
first order. `dynamic.tracking.track(S, clusters=((0, 1),))` matches old
rows to new columns, aligns phases and transports the declared block as a
whole. Propagation keeps physical energy order. The local method uses the
orthogonal polar factor of the signed overlap, retaining swaps and reflections.
The adiabatic molecular method aligns corresponding columns and interpolates
endpoint generators in that gauge, including the velocity contraction.
Both require a minimum singular value of 0.5 by default. The adiabatic
method also checks the same-label overlaps.

A path reports total surface energies, active index, amplitudes, probabilities
by target, total proposal probability, proposed target (−1 for none),
accepted and frustrated flags, and minimum overlap. Discard samples starting
at the first false validity flag. Molecular trajectories stop evaluating
new electronic geometries there. At a degeneracy use the complete projected
cluster in a local model instead of assigning an individual force.

### Electronic reuse and response

`dynamic.molecular(..., warm_start=True, response="active")` is the default.
Each trajectory owns its previous numerical guesses. The solver recomputes
the integrals, SCF stationary point and excitation spectrum at the new
geometry. Gradients refer to that point alone. No differentiation passes
through the guess or the random hop decision.

- The SCF solver reorthonormalizes the previous orbitals in the new AO metric.
- Standard evGW₀ and evGW (CD or poles) add the previous QP corrections to
  the new mean-field levels after matching orbitals by absolute MO overlap.
  Each row and column must have one match of at least 0.9. An ambiguous match,
  a change of occupation or orbital window, or an invalid predicted gap
  restores the mean-field guess. Explicit QP seeds, continuation, adaptive
  solvers and WAC retain their own initialization. G₀W₀ and qsGW keep
  their original QP root selection and effective Hamiltonian initialization.
- Davidson transports the previous amplitudes into the new occupied and
  virtual spaces. Full RPA transports both X and Y. Only spare initial
  columns are replaced. The independent search directions, boundary root,
  stability tests and convergence tolerances remain in force. Dense solvers
  ignore this optimization. Check difficult crossings against a cold solve.

Set `EigenSolverConfig(recycle_size=4)` to carry up to four extra Davidson
search columns along a trajectory. Both FSSH propagators and geometry scans
use the same MO overlap to transport these columns and the Ritz amplitudes.
The solver applies the new operator to the transported vectors. A failed
previous frame, nonfinite columns or a loss of more than half a column's
norm after projection triggers fresh guesses for the affected directions.
The default `recycle_size=0` keeps only the Ritz warm start.

For an optimization or scan, pass the returned seed between accepted points
of one model. Coordinates are flattened in bohr. `evaluate_step` returns the
same energy gradients and gap-weighted couplings as `evaluate`. A seed holds
numerical guesses only. It carries no old operator products or response tape.

~~~python
from gradscf import ci, dynamic
from gradscf.solvers import EigenSolverConfig

model = dynamic.molecular(ci.CIS(mf), states=(0, 1),
                          solver=EigenSolverConfig(recycle_size=4))
q = model.coordinates.ravel()
surface, seed = model.evaluate_step(q)
if surface.valid:
    next_surface, seed = model.evaluate_step(q.at[-1].add(0.001), seed)
~~~

For a window of K states, `response="full"` differentiates K(K+1)/2 entries
at every endpoint. `response="active"` uses one force pullback for the
Verlet kick. A proposed hop needs one additional coupling vector. After a
successful hop the new force seeds the next kick. All use the same electronic
linearization. Local propagation uses signed overlaps. Adiabatic propagation
also contracts the derivative matrix with the incoming and outgoing drift
velocities by JVP. The next step carries the outgoing contraction, so the
linearization can be released. A failed derivative invalidates the step.

Use `warm_start=False` to disable continuation independently of the response
setting. Pass `--baseline` to the H₃⁺ example for a cold, full comparison.
Check the validity mask, energies, populations and hop records with the same
random key. Eigenvector signs can differ. Standalone `live.evaluate(q)` always
returns the complete gradient tensor and honors `batch_size`.

### Small GPU systems

For a fixed primitive basis and a moving geometry, the strict GPU path
computes the ordered cross-geometry overlap directly from the two sets
of shell centers. Its derivative moves the ket in the local connection.
The numerical orbital guess and Davidson solve can stop when converged.
Explicit differentiation through iterations retains the bounded scan.
For up to eight real HF orbital rotations, the moving GPU reference uses
a direct solve of the current orbital Jacobian when the memory budget
permits. Both tangent and transpose solutions must pass the original
linear residual check. Larger problems keep the iterative response.

~~~python
from gradscf import ci, dynamic, scf

mf = scf.RHF(mol, execution_device="gpu", strict_gpu=True,
             jk_backend="direct", direct_scf_tol=0., init_guess="hcore").run()
live = dynamic.molecular(ci.CIS(mf), states=(0, 1, 2), integral_cache="auto")
~~~

The default `integral_cache="none"` retains direct J/K. With `"auto"`,
eligible moving RHF/UHF references reuse a full, unscreened FP64 AO ERI
tile across SCF, orbital response and excitation calculations at **one**
geometry. The CUDA slab kernel recomputes it at each new geometry and
provides its coordinate derivatives. No integral values cross time steps.
The tile is limited to 128 KiB, with a separate workspace check. It requires
a strict GPU reference, `forward="scf"`, zero screening and a supported
Cartesian s–g shell layout (including equivalent spherical s/p bases).
Unsupported layouts, larger windows, CPU and hybrid execution retain
the original integral route. A moving GW model keeps its own post-SCF
auxiliary basis and screening policy.

### Screening in a moving RI basis

For direct RI-BSE the trajectory can retain one numerical inverse of the
static dielectric at a reference geometry. For a new geometry R and RHS B,
the predictor M supplies an initial solution and corrections

$$
X_0=MB,\qquad X_{j+1}=X_j+M(B-\epsilon_R X_j).
$$

Every action uses the new gaps and RI vertices. After at most four corrections,
an unresolved block falls back to a fresh Cholesky solve. The original
residual tolerance still applies. Implicit differentiation uses the current
operator for primal and transpose solves, so the response contains
$\epsilon_R^{-1}(dB-d\epsilon_R X)$. The predictor carries no gradient.
The next step receives a refreshed inverse when any nucleus has moved more
than 0.025 bohr from the last refresh. This distance controls cost only.

`reuse_screening=None` selects narrow direct windows when the auxiliary
dimension is at least 192 on CPU or 384 on GPU and at least 32 times the
total number of occupied pair and required occupied–virtual columns. The inverse is limited to
32 MiB and 1/32 of the molecular memory budget per trajectory. Use
`reuse_screening=False` to disable it, or `True` to request reuse within the
budget on a moving direct RI reference. Static refinement needs the occupied
and, for full BSE, occupied–virtual panels to fit their block limits. The
retarded auxiliary CD solver can also use the inverse as a preconditioner for
G₀W₀, evGW₀ and evGW. Shifted and spectral solvers keep their own numerical
frames. The code never carries a physical W between geometries. Four-center
and matrix-free GMRES screening retain their existing storage policies.

## From a molecular crossing to the model

Use the complete isolated pair returned by
[the NAC module](../tools/NAC.md). With fixed orthonormal Cartesian directions
$e_k$ and the projected derivatives $G_\alpha$ in a single Ritz frame, use

$$
H(q) = H_* + \sum_k q_k\sum_\alpha e_{k\alpha}G_\alpha
       + \tfrac12 q^T C q\,I.
$$

`LVC.from_subspace(block, directions, offset=H0, curvature=C)` projects
the native state-first Cartesian block. The default zero offset is suited
to an exact degeneracy with the common energy subtracted. For split levels
supply their Hamiltonian in the same basis. Add any common ground-state
gradient to the two diagonals when using derivatives of excitation energies.
The optional curvature is common to both surfaces. Choose coordinates with
a diagonal kinetic energy and supply a matching scalar or vector mass.

The [H₃⁺ example](../../../examples/dynamic/h3_hopping.py) fits both gradient
matrices to the degenerate singlet RHF/CIS pair, using def2-SVP at side
1.8 bohr. The two symmetry-breaking directions have zero common first
derivative by symmetry. The example omits common curvature and extrapolates
the local cone during a short passage. It tests algorithms on a common model.
It cannot establish a molecular lifetime or the accuracy of global H₃⁺ surfaces.

~~~sh
PYTHONPATH=src JAX_PLATFORMS=cpu python -m examples.dynamic.h3_hopping --ntraj 16384 --output artifacts/h3
~~~

## Propagation conventions

The nuclear velocity Verlet step stays on the original surface until its
endpoint. A VJP of the model gives the Hellmann–Feynman forces. For a fixed
basis model both methods use a straight nuclear segment.

* **Adiabatic.** Use a directional JVP for $\dot H$ and compute
  $\tau_{01}=u_0^T\dot H u_1/(E_1-E_0)$ in the midpoint basis. Exponentiate
  $\operatorname{diag}(E)-i\tau$ with signed phase alignment at every
  substep. Resolve rapid rotations by decreasing the electronic step.
* **Local.** Take $T=U_\mathrm{old}^T U_\mathrm{new}$ and linearly interpolate
  from the old energy matrix to $T E_\mathrm{new} T^T$ in the old frame.
  Apply the exponential midpoint rule and return using $T^T$. Complete frames
  span the same fixed space, so their signed overlap is orthogonal.
  This preserves swaps and avoids dividing by the gap inside the step.
  See [Granucci, Persico and Toniolo (2001)](https://doi.org/10.1063/1.1376633).

## Multistate probabilities and momentum

For $c'=Uc$, define the transition weights and the antisymmetric current

$$
B_{ji}=\mathrm{Re}[(c'_j)^* U_{ji} c_i],\qquad
F_{i\to j}=B_{ji}-B_{ij}.
$$

Unitarity gives $\sum_j F_{i\to j}=|c_i|^2-|c'_i|^2$. Propose target $j$
with probability $\max(0,F_{i\to j})/|c_i|^2$ from active state $i$.
For two states this reduces to the positive fractional population loss.
The active column and row both enter for three or more states, so gains
from an uncoupled block cannot induce a hop. A step is invalid if the
active population vanishes or the outgoing probabilities sum above one
beyond roundoff. Reduce the nuclear step in this case. This implements a
finite-step current partition for the [fewest-switches principle](https://doi.org/10.1063/1.459170).
See [Barrett, Leifer and Tumulka, Eq. 10](https://arxiv.org/abs/quant-ph/0506066)
for the discrete current and its probability bound. The partition is a
model choice and can differ from other finite-step hopping schemes.

One hop is attempted at most per nuclear step. Reversals within that
interval can cancel. Check nuclear time-step convergence even when using
several electronic substeps. Accepted switches conserve energy at the
endpoint by a minimum-change momentum shift along $u_i^T\nabla H u_j$,
parallel to the derivative coupling for resolved levels. If kinetic energy
along this direction is insufficient or the direction is undefined, retain
the original surface and momentum. The default retains coherent amplitudes. A numeric
`decoherence=.1` selects the energy correction with $C=0.1$ Ha. After
the decision it damps each inactive amplitude by
$\exp[-\Delta t |E_j-E_a| T/(T+C)]$ at the new kinetic energy $T$ and
returns the lost population to the active component with its phase intact.
See [Granucci and Persico (2007)](https://doi.org/10.1063/1.2715585).

An unresolved endpoint invalidates either method. The default gap threshold
is $10^{-10}$ Ha. The adiabatic scheme also checks electronic midpoints and
phase overlaps. Stop using a trajectory when its validity flag becomes false.
An invalid member invalidates ensemble means rather than reducing the sample.

## Thermal sampling and continuous dynamics

Use `dynamic.ThermalWigner(position, frequencies, mass, temperature, modes=...)`
in place of a Gaussian for FSSH. Frequencies are positive angular frequencies
in atomic units and temperature is in kelvin. Supply orthonormal mass-weighted
mode rows after excluding translations, rotations and unstable modes.
The mass-weighted position and momentum variances are
$\coth[\omega/(2k_BT)]/(2\omega)$ and $\omega\coth[\omega/(2k_BT)]/2$.
Pass normalized probabilities as the ensemble initial_state to sample an
incoherent mixture. The pure-state trajectory API takes an integer.

`dynamic.ehrenfest` evolves a single mean-field trajectory on a fixed
diabatic model. The symmetric kinetic/potential split uses the exact
electronic evolution at the half-step geometry. If $c'=U(q)c$, the
momentum impulse is $\mathrm{Im}[(c')^\dagger(\partial_q U)c]$, computed
by a JAX VJP. This retains the force from the rotating electronic state
through the potential step. Amplitudes are diabatic and populations
adiabatic. At a degeneracy provide initial diabatic amplitudes and check
the resolution mask before reading individual populations.
See [geometric integrators for Ehrenfest dynamics](https://arxiv.org/abs/2107.00607).

~~~python
path = dynamic.ehrenfest(model, packet.position, packet.momentum, **settings)
~~~

## Quantum reference and automatic differentiation

The wavepacket solver uses periodic cell-centered grids and a symmetric
potential–kinetic–potential step. Grid sizes and half widths can be scalar
or tuples with one entry per nuclear mode. The dense product grid has a
default limit of 2,097,152 points before allocation. Budget electronic
matrix storage and the differentiation tape separately. Monitor the norm, total energy, and
probabilities at the edges of both position and momentum grids. Converge
the box, spatial resolution and time step independently. The initial
adiabatic distribution and projections require resolved eigenvectors at
the center and grid nodes. The grid avoids placing a node at the origin.

Continuous model parameters and wavepacket observables support JAX AD on
smooth branches. The NAC-to-LVC fit uses a first-order molecular derivative.
No higher molecular response is implied. Sampled hopping trajectories and FSSH are
forward-only. The API rejects pathwise differentiation of discrete switches.
See [tests](../../../tests/dynamic/) for the dense quantum oracle,
phase invariance, frustrated hops and a finite-difference gradient check.
