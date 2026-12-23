"""Two-state fewest switches (Tully, JCP 93, 1061), in atomic units."""
from math import isfinite
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ..models._arrays import real_array
from . import adiabatic, local
from ._electronic import Frame, eigenframe


class Trajectory(NamedTuple):
    """One history including time zero. Coefficients use local energy order."""
    time: Array
    position: Array
    momentum: Array
    active: Array
    amplitudes: Array
    energy: Array
    probability: Array
    hopped: Array
    frustrated: Array
    valid: Array


class Ensemble(NamedTuple):
    """Ensemble means and diagnostics. Event counts are per nuclear step."""
    time: Array
    populations: Array
    electronic_populations: Array
    energy: Array
    rms_energy_error: Array
    max_energy_error: Array
    norm_error: Array
    hops: Array
    frustrated: Array
    valid: Array


class _State(NamedTuple):
    q: Array
    p: Array
    active: Array
    c: Array
    frame: Frame
    forces: Array
    energy: Array
    valid: Array


def hop_probability(old, new):
    """Outgoing fraction of active population over a short two-state interval."""
    return jnp.maximum(old-new, 0.) / jnp.where(old > 0., old, 1.)


def rescale(momentum, mass, direction, delta):
    """Minimum momentum change parallel to the coupling, or a frustrated hop."""
    # At zero projected velocity use a deterministic sign for downhill hops.
    pivot = direction[jnp.argmax(abs(direction))]
    n = direction/jnp.where(pivot != 0., pivot, 1.)
    a = jnp.dot(n, n/mass)
    b = jnp.dot(n, momentum/mass)
    disc = b*b - 2.*a*delta
    tol = 16.*jnp.finfo(n.dtype).eps*(b*b + abs(2.*a*delta))
    possible = (pivot != 0.) & (disc >= -tol)
    # Rationalize the smaller root to avoid cancellation for small gaps.
    denom = b + jnp.where(b < 0., -1., 1.)*jnp.sqrt(jnp.maximum(0., disc))
    shift = -2.*delta / jnp.where(denom != 0., denom, 1.)
    return jnp.where(possible, momentum + shift*n, momentum), possible


def _surfaces(model, q):
    h, pull = jax.vjp(model.hamiltonian, q)
    frame = eigenframe(h)
    # Hellmann-Feynman forces, reused on the next nuclear step.
    forces = -jax.vmap(lambda u: pull(jnp.outer(u, u))[0])(frame.vectors.T)
    return frame, forces


def _state(q, p, a, c, frame, forces, mass, gap_tol, valid):
    energy = frame.energies[a] + .5*jnp.dot(p, p/mass)
    ok = (valid & frame.resolved(gap_tol) & jnp.isfinite(energy)
          & jnp.all(jnp.isfinite(c)) & jnp.all(jnp.isfinite(forces)))
    return _State(q, p, a, c, frame, forces, energy, ok)


def _step(model, mass, dt, propagate, substeps, gap_tol, state, draw):
    # Velocity Verlet on the original surface, switching at the endpoint.
    a = state.active
    half = state.p + .5*dt*state.forces[a]
    q = state.q + dt*half/mass
    frame, forces = _surfaces(model, q)
    p = half + .5*dt*forces[a]
    c, ok = propagate(model, state.q, q, state.frame, frame, state.c, dt, substeps, gap_tol)
    probability = hop_probability(abs(state.c[a])**2, abs(c[a])**2)
    attempt = (draw < probability) & state.valid & ok & frame.resolved(gap_tol)

    def adjust(_):
        # The gap-weighted coupling is parallel to d_01 wherever resolved.
        u = frame.vectors
        direction = jax.grad(lambda r: u[:, 0] @ model.hamiltonian(r) @ u[:, 1])(q)
        return rescale(p, mass, direction, frame.energies[1-a]-frame.energies[a])

    p, switched = jax.lax.cond(attempt, adjust, lambda _: (p, jnp.asarray(False)), None)
    a = jnp.where(switched, 1-a, a)
    new = _state(q, p, a, c, frame, forces, mass, gap_tol, state.valid & ok)
    return new, (probability, switched, attempt & ~switched)


@jax.custom_jvp
def _sampled(result):
    return result


@_sampled.defjvp
def _no_pathwise_gradient(primals, tangents):
    raise NotImplementedError("FSSH has discrete switches. Use wavepacket for differentiable dynamics.")


def _run(model, q, p, *, key, mass, dt, steps, initial_state, method, electronic_substeps,
         gap_tol, ensemble):
    if method not in ("adiabatic", "local"):
        raise ValueError("method must be 'adiabatic' or 'local'")
    if not isinstance(initial_state, Integral) or isinstance(initial_state, bool) or initial_state not in (0, 1):
        raise ValueError("initial_state must be 0 or 1")
    for name, number, minimum in (("steps", steps, 0), ("electronic_substeps", electronic_substeps, 1)):
        if not isinstance(number, Integral) or isinstance(number, bool) or number < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not all(isfinite(x) and x > 0 for x in (dt, gap_tol)):
        raise ValueError("dt and gap_tol must be finite and positive")
    mass = real_array(mass, "mass")
    if mass.shape not in ((), (q.shape[-1],)):
        raise ValueError("Use a scalar mass or one mass per coordinate")
    if not isinstance(mass, jax.core.Tracer) and np.any(np.asarray(mass) <= 0):
        raise ValueError("mass must be positive")
    propagate = adiabatic.propagate if method == "adiabatic" else local.propagate

    def start(position, momentum):
        frame, forces = _surfaces(model, position)
        a = jnp.asarray(initial_state, jnp.int32)
        c = jax.nn.one_hot(a, 2, dtype=jnp.complex128)
        return _state(position, momentum, a, c, frame, forces, mass, gap_tol, jnp.all((mass > 0) & jnp.isfinite(mass)))

    initial = jax.vmap(start)(q, p)

    def observe(state, events):
        probability, switched, frustrated = events
        if not ensemble:
            return (state.q[0], state.p[0], state.active[0], state.c[0], state.energy[0],
                    probability[0], switched[0], frustrated[0], state.valid[0])
        error = state.energy - initial.energy
        pops = abs(state.c)**2
        counts = jnp.mean(jax.nn.one_hot(state.active, 2, dtype=q.dtype), axis=0)
        valid = jnp.all(state.valid)
        # An unresolved trajectory invalidates the whole ensemble estimate.
        means = (counts, jnp.mean(pops, axis=0), jnp.mean(state.energy),
                 jnp.sqrt(jnp.mean(error**2)), jnp.max(abs(error)),
                 jnp.max(abs(jnp.sum(pops, axis=1)-1.)))
        return (*[jnp.where(valid, x, jnp.nan) for x in means],
                jnp.sum(switched), jnp.sum(frustrated), valid)

    def advance(state, i):
        draws = jax.random.uniform(jax.random.fold_in(key, i), (q.shape[0],), dtype=q.dtype)
        state, events = jax.vmap(lambda s, r: _step(
            model, mass, dt, propagate, electronic_substeps, gap_tol, s, r))(state, draws)
        return state, observe(state, events)

    zeros = jnp.zeros(q.shape[0], dtype=bool)
    first = observe(initial, (jnp.zeros_like(initial.energy), zeros, zeros))
    _, series = jax.lax.scan(advance, initial, jnp.arange(steps))
    history = jax.tree.map(lambda x, xs: jnp.concatenate((x[None], xs)), first, series)
    result = Ensemble if ensemble else Trajectory
    return _sampled(result(dt*jnp.arange(steps+1), *history))


def trajectory(model, position, momentum, *, key, mass, dt, steps, initial_state=1,
               method="adiabatic", electronic_substeps=1, gap_tol=1.e-10):
    """Propagate a single pure adiabatic state, in atomic units.

    Validity is cumulative. Discard output from the first unresolved step.
    Local diabatization permits a crossing inside a nuclear step, but both
    methods require isolated roots at the endpoints. No decoherence model.
    """
    q, p = real_array(position, "position"), real_array(momentum, "momentum")
    if q.ndim != 1 or not q.size or q.shape != p.shape:
        raise ValueError("position and momentum must be matching nonempty vectors")
    return _run(model, q[None], p[None], key=key, mass=mass, dt=dt, steps=steps,
                initial_state=initial_state, method=method, electronic_substeps=electronic_substeps,
                gap_tol=gap_tol, ensemble=False)


def fssh(model, packet, *, key, ntraj, mass, dt, steps, initial_state=1,
         method="adiabatic", electronic_substeps=1, gap_tol=1.e-10):
    """Sample a Gaussian Wigner ensemble and accumulate time series on device.

    A common key and ntraj select matching initial conditions for both methods.
    The two-state net population flux gives one hop opportunity per nuclear
    step. Electronic substeps refine the unitary only. Check dt convergence.
    """
    sample_key, hop_key = jax.random.split(key)
    q, p = packet.sample(sample_key, ntraj)
    return _run(model, q, p, key=hop_key, mass=mass, dt=dt, steps=steps,
                initial_state=initial_state, method=method, electronic_substeps=electronic_substeps,
                gap_tol=gap_tol, ensemble=True)
