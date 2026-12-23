# Two-state nonadiabatic dynamics

The real two-state Hamiltonian lives in a fixed orthonormal electronic basis.
Use atomic units throughout (bohr, Hartree, electron masses, atomic time).
Within this pair, labels 0 and 1 mean the lower and upper surfaces. For the
H₃⁺ example these correspond to S₁ and S₂. Neither label denotes S₀.

| Package | Role |
| --- | --- |
| `dynamic.models` | Linear vibronic coupling (LVC) potentials and Wigner initial conditions |
| `dynamic.hopping` | Shared nuclear integration, fewest switches, momentum rescaling and trajectory statistics |
| `dynamic.hopping.adiabatic` | Electronic propagation with velocity-projected derivative couplings |
| `dynamic.hopping.local` | Electronic propagation with signed overlaps and local diabatization |
| `dynamic.quantum` | Two-dimensional quantum wavepacket reference using split-operator FFT |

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
endpoint. A VJP of the model gives the Hellmann–Feynman forces. Along the
straight segment, the two electronic methods use different propagators.

* **Adiabatic.** Use a directional JVP for $\dot H$ and compute
  $\tau_{01}=u_0^T\dot H u_1/(E_1-E_0)$ in the midpoint basis. Exponentiate
  $\operatorname{diag}(E)-i\tau$ with signed phase alignment at every
  substep. Resolve rapid rotations by decreasing the electronic step.
* **Local.** Take $T=U_\mathrm{old}^T U_\mathrm{new}$ and linearly interpolate
  from the old energy matrix to $T E_\mathrm{new} T^T$ in the old frame.
  Apply the exponential midpoint rule and return using $T^T$. Both frames
  span the same two-dimensional space, so the signed overlap is orthogonal.
  This preserves swaps and avoids dividing by the gap inside the step.
  See [Granucci, Persico and Toniolo (2001)](https://doi.org/10.1063/1.1376633).

Both paths apply the [fewest-switches principle](https://doi.org/10.1063/1.459170)
to the net two-state flux. For population $p_a=|c_a|^2$ on the active
surface, the probability of proposing the other state is
$\max(0,p_a^\mathrm{old}-p_a^\mathrm{new})/p_a^\mathrm{old}$
when the denominator is positive, and zero otherwise.
One hop is attempted at most per nuclear step. Reversals within that
interval can cancel. Check nuclear time-step convergence even when using
several electronic substeps. Accepted switches conserve energy at the
endpoint by a minimum-change momentum shift along $u_0^T\nabla H u_1$,
parallel to the derivative coupling for resolved levels. If kinetic energy
along this direction is insufficient or the direction is undefined, retain
the original surface and momentum. No collapse or decoherence is applied.

An unresolved endpoint invalidates either method. The default gap threshold
is $10^{-10}$ Ha. The adiabatic scheme also checks electronic midpoints and
phase overlaps. Stop using a trajectory when its validity flag becomes false.
An invalid member invalidates ensemble means rather than reducing the sample.

## Quantum reference and automatic differentiation

The wavepacket solver uses periodic cell-centered grids and a symmetric
potential–kinetic–potential step. Monitor the norm, total energy, and
probabilities at the edges of both position and momentum grids. Converge
the box, spatial resolution and time step independently. The initial
adiabatic distribution and projections require resolved eigenvectors at
the center and grid nodes. The grid avoids placing a node at the origin.

Continuous model parameters and wavepacket observables support JAX AD on
smooth branches. The NAC-to-LVC fit uses a first-order molecular derivative.
No higher molecular response is implied. Trajectories and FSSH are
forward-only. The API rejects pathwise differentiation of discrete switches.
See [tests](../../../tests/dynamic/) for the dense quantum oracle,
phase invariance, frustrated hops and a finite-difference gradient check.
