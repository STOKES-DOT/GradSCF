"""Multistate fewest switches (Tully, JCP 93, 1061), in atomic units."""
from functools import partial
from math import isfinite
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from ..models._arrays import real_array
from ..electronic import MolecularModel, Surface
from ..electronic.molecular import _Point
from ..tracking import polar_overlap
from ..sampling import sample_states
from .decoherence import energy_decoherence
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
    surface_energies: Array
    probabilities: Array
    target: Array
    minimum_overlap: Array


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
    frame: Frame | Surface
    force: Array
    seed: object
    outgoing: Array | None
    energy: Array
    valid: Array


def hop_probability(old, new):
    """Outgoing fraction of active population over a short two-state interval."""
    return jnp.maximum(old-new, 0.) / jnp.where(old > 0., old, 1.)


def hop_probabilities(active, c, new, propagator):
    """Positive outgoing discrete currents, without clipping overfull steps.

    For new = U c, B[j,i] = Re(conj(new[j]) U[j,i] c[i]). Unitarity gives
    sum_j (B[j,i]-B[i,j]) = |c[i]|²-|new[i]|². A single-root net loss
    alone cannot partition a multistate transition. See README for scope.
    """
    population = abs(c[active])**2
    outgoing = (new.conj()*propagator[:, active]*c[active]).real
    incoming = (new[active].conj()*propagator[active, :]*c).real
    flux = jnp.maximum(outgoing-incoming, 0.).at[active].set(0.)
    return flux/jnp.where(population > 0., population, 1.)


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


def _surfaces(model, q, previous=None):
    if isinstance(model, MolecularModel):
        return model._point(q, previous)
    if hasattr(model, "evaluate"):
        frame = model.evaluate(q)
        overlap = None if previous is None else model.overlap(previous.q, previous.frame, q, frame)
        return _Point(frame, None, overlap, lambda i, j: frame.gradient[i, j],
                      lambda v: frame.gradient @ v)
    h, pull = jax.vjp(model.hamiltonian, q)
    frame = eigenframe(h)
    def pair(i, j):
        return pull(jnp.outer(frame.vectors[:, i], frame.vectors[:, j]))[0]
    return _Point(frame, None, None, pair, None)


def _state(q, p, a, c, point, force, mass, dt, method, gap_tol, valid, more):
    frame = point.frame
    energy = frame.energies[a] + .5*jnp.dot(p, p/mass)
    outgoing = None
    if isinstance(frame, Surface):
        valid &= frame.valid
        if method == "adiabatic" and frame.gradient is None:
            # The next Verlet drift is fixed after the hop and second kick.
            # Project now so that no electronic tape crosses the step boundary.
            next_q = q + dt*(p + .5*dt*force)/mass
            outgoing = jax.lax.cond(
                more & valid, lambda: point.along((next_q-q)/dt),
                lambda: jnp.full((c.size, c.size), jnp.nan, q.dtype))
    ok = (valid & jnp.all(jnp.diff(frame.energies) > gap_tol) & jnp.isfinite(energy)
          & jnp.all(jnp.isfinite(c)) & jnp.all(jnp.isfinite(force)))
    return _State(q, p, a, c, frame, force, point.seed, outgoing, energy, ok)


def _transition(model, state, q, point, dt, method, substeps, gap_tol, min_overlap):
    left, frame, c = state.frame, point.frame, state.c
    n = c.size
    # A two-state net loss fixes the only target. Larger spaces need the
    # signed propagator to resolve simultaneous incoming and outgoing flow.
    initial = c if n == 2 else jnp.eye(n, dtype=c.dtype)
    minimum = jnp.asarray(1., q.dtype)
    if isinstance(frame, Surface):
        overlap = point.overlap
        link = polar_overlap(overlap, min_overlap=min_overlap)
        minimum = link.minimum
        if method == "local":
            u, ok = local.transport(left, frame, link.rotation, initial, dt, substeps)
        else:
            velocity = (q-state.q)/dt
            projected = None if state.outgoing is None else (state.outgoing, point.along(velocity))
            u, ok = adiabatic.interpolate(left, frame, overlap, velocity, initial, dt, substeps,
                                          gap_tol, min_overlap, projected=projected)
        ok &= link.valid & frame.valid
    else:
        propagate = adiabatic.propagate if method == "adiabatic" else local.propagate
        u, ok = propagate(model, state.q, q, left, frame, initial, dt, substeps, gap_tol)
    a = state.active
    if n == 2:
        new = u
        loss = hop_probability(abs(c[a])**2, abs(new[a])**2)
        probabilities = jnp.zeros(2, q.dtype).at[1-a].set(loss)
    else:
        new = u @ c
        probabilities = hop_probabilities(a, c, new, u)
    norm = jnp.vdot(new, new).real
    ok &= ((abs(c[a]) > 0) & (abs(norm-1.) < 1.e-8)
           & (probabilities.sum() <= 1.+64*jnp.finfo(q.dtype).eps))
    return new, probabilities, minimum, ok


def _finish_step(point, half, mass, dt, active, target, attempt, more=True):
    """One shared pullback site, executed once, twice or three times.

    First finish Verlet on the old surface. Only a proposed hop needs its
    coupling direction. Only an accepted hop needs the new surface force.
    """
    def needed(data):
        stage, _, _, switched, valid = data
        return valid & ((stage == 0) | ((stage == 1) & attempt) | ((stage == 2) & switched & more))

    def respond(data):
        stage, p, force, switched, valid = data
        i = jnp.where(stage == 2, target, active)
        j = jnp.where(stage == 0, active, target)
        g = point.pair(i, j)

        def adjust():
            energies = point.frame.energies
            return rescale(p, mass, g, energies[target]-energies[active])

        p, switched = jax.lax.cond(stage == 1, adjust, lambda: (
            jnp.where(stage == 0, half-.5*dt*g, p), switched))
        force = jnp.where(stage == 1, force, -g)
        return stage+1, p, force, switched, valid & jnp.all(jnp.isfinite(g))

    initial = (0, half, jnp.zeros_like(half), False, True)
    _, p, force, switched, valid = jax.lax.while_loop(needed, respond, initial)
    return p, force, switched & valid, valid


def _step(model, mass, dt, method, substeps, gap_tol, min_overlap, decoherence, state, draw, more):
    # The propagator uses the drift velocity, independent of the second kick.
    a = state.active
    half = state.p + .5*dt*state.force
    q = state.q + dt*half/mass
    point = _surfaces(model, q, state)
    frame = point.frame
    c, probs, minimum, ok = _transition(
        model, state, q, point, dt, method, substeps, gap_tol, min_overlap)
    ok &= state.valid & jnp.all(jnp.diff(frame.energies) > gap_tol)
    passed = draw < jnp.cumsum(probs)
    attempt = ok & jnp.any(passed)
    target = jnp.argmax(passed).astype(a.dtype)

    p, force, switched, finite = _finish_step(point, half, mass, dt, a, target, attempt, more)
    ok &= finite
    attempt &= finite
    probs = jnp.where(finite, probs, jnp.nan)
    a = jnp.where(switched, target, a)
    if decoherence is not None:
        c = energy_decoherence(c, frame.energies, a, .5*jnp.dot(p, p/mass), dt,
                               constant=decoherence)
    new = _state(q, p, a, c, point, force, mass, dt, method, gap_tol, ok, more)
    return new, (probs, switched, attempt & ~switched, jnp.where(attempt, target, -1), minimum)


@jax.custom_jvp
def _sampled(result):
    return result


@_sampled.defjvp
def _no_pathwise_gradient(primals, tangents):
    raise NotImplementedError("FSSH has discrete switches. Use wavepacket for differentiable dynamics.")


def _run(model, q, p, *, key, mass, dt, steps, initial_state, method, electronic_substeps,
         gap_tol, min_overlap, decoherence, ensemble):
    if method not in ("adiabatic", "local"):
        raise ValueError("method must be 'adiabatic' or 'local'")
    if decoherence is not None and (isinstance(decoherence, bool) or not isfinite(decoherence)
                                    or decoherence < 0):
        raise ValueError("decoherence must be None or a nonnegative energy in Ha")
    if isinstance(initial_state, Integral) and not isinstance(initial_state, bool) and initial_state >= 0:
        labels = jnp.full(q.shape[:-1], initial_state, dtype=jnp.int32)
        required = int(initial_state)+1
        mixed = False
    elif ensemble and not isinstance(initial_state, Integral):
        state_key, key = jax.random.split(key)
        labels = sample_states(state_key, initial_state, q.shape[0])
        required = len(initial_state)
        mixed = True
    else:
        raise ValueError("initial_state must be a nonnegative integer or ensemble weights")
    for name, number, minimum in (("steps", steps, 0), ("electronic_substeps", electronic_substeps, 1)):
        if not isinstance(number, Integral) or isinstance(number, bool) or number < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not all(isfinite(x) and x > 0 for x in (dt, gap_tol)):
        raise ValueError("dt and gap_tol must be finite and positive")
    if not isfinite(min_overlap) or not 0 < min_overlap <= 1:
        raise ValueError("min_overlap must be in (0,1]")
    mass = real_array(mass, "mass")
    if hasattr(model, "coordinates") and mass.shape == (model.coordinates.shape[0],):
        mass = jnp.repeat(mass, 3)
    if mass.shape not in ((), (q.shape[-1],)):
        raise ValueError("Use a scalar mass or one mass per coordinate")
    if not isinstance(mass, jax.core.Tracer) and np.any(np.asarray(mass) <= 0):
        raise ValueError("mass must be positive")

    def start(position, momentum, label):
        point = _surfaces(model, position)
        n = point.frame.energies.size
        if required > n or (mixed and required != n):
            raise ValueError("initial_state does not match the electronic window")
        a = jnp.maximum(label, 0)
        c = jax.nn.one_hot(a, n, dtype=jnp.complex128)
        valid = (label >= 0) & jnp.all((mass > 0) & jnp.isfinite(mass))
        return _state(position, momentum, a, c, point, -point.pair(a, a),
                      mass, dt, method, gap_tol, valid, steps > 0)

    # Avoid vmapping an entire molecular SCF or GW calculation.
    def batch(fn, *args):
        if not ensemble:
            return fn(*args)
        if hasattr(model, "evaluate"):
            return jax.lax.map(lambda xs: fn(*xs), args)
        return jax.vmap(fn)(*args)

    initial = batch(start, q, p, labels)
    n = initial.c.shape[-1]

    def observe(state, events):
        probabilities, switched, frustrated, target, minimum = events
        if not ensemble:
            return (state.q, state.p, state.active, state.c, state.energy,
                    probabilities.sum(), switched, frustrated, state.valid,
                    state.frame.energies, probabilities, target, minimum)
        error = state.energy - initial.energy
        pops = abs(state.c)**2
        counts = jnp.mean(jax.nn.one_hot(state.active, n, dtype=q.dtype), axis=0)
        valid = jnp.all(state.valid)
        # An unresolved trajectory invalidates the whole ensemble estimate.
        means = (counts, jnp.mean(pops, axis=0), jnp.mean(state.energy),
                 jnp.sqrt(jnp.mean(error**2)), jnp.max(abs(error)),
                 jnp.max(abs(jnp.sum(pops, axis=1)-1.)))
        return (*[jnp.where(valid, x, jnp.nan) for x in means],
                jnp.sum(switched), jnp.sum(frustrated), valid)

    propagate = partial(_step, model, mass, dt, method, electronic_substeps,
                        gap_tol, min_overlap, decoherence)

    def one(s, draw, more):
        if not isinstance(s.frame, Surface):
            return propagate(s, draw, more)
        # Never submit a geometry from a failed step to the next SCF solve.
        def stopped(x, _, _more):
            events = (jnp.full_like(x.c.real, jnp.nan), False, False,
                      jnp.full_like(x.active, -1), jnp.full_like(x.energy, jnp.nan))
            return x, events
        return jax.lax.cond(s.valid, propagate, stopped, s, draw, more)

    def advance(state, i):
        draws = jax.random.uniform(jax.random.fold_in(key, i), initial.active.shape, dtype=q.dtype)
        state, events = batch(partial(one, more=i+1 < steps), state, draws)
        return state, observe(state, events)

    zeros = jnp.zeros_like(initial.active, dtype=bool)
    first = observe(initial, (jnp.zeros_like(initial.c.real), zeros, zeros,
                              jnp.full_like(initial.active, -1), jnp.ones_like(initial.energy)))
    _, series = jax.lax.scan(advance, initial, jnp.arange(steps))
    history = jax.tree.map(lambda x, xs: jnp.concatenate((x[None], xs)), first, series)
    result = Ensemble if ensemble else Trajectory
    return _sampled(result(dt*jnp.arange(steps+1), *history))


def trajectory(model, position, momentum, *, key, mass, dt, steps, initial_state=1,
               method="adiabatic", electronic_substeps=1, gap_tol=1.e-10, min_overlap=.5, decoherence=None):
    """Propagate a single pure adiabatic state, in atomic units.

    Validity is cumulative. Discard output from the first unresolved step.
    Local diabatization permits a crossing inside a nuclear step, but both
    methods require isolated endpoints. A nonnegative decoherence energy in
    Ha enables the post-hop correction. Molecular inputs can be (N,3).
    """
    q, p = real_array(position, "position"), real_array(momentum, "momentum")
    shape = q.shape
    molecular = hasattr(model, "coordinates") and shape == model.coordinates.shape
    if (q.ndim != 1 and not molecular) or not q.size or shape != p.shape:
        raise ValueError("Expected matching position and momentum vectors or molecular coordinates")
    path = _run(model, q.ravel(), p.ravel(), key=key, mass=mass, dt=dt, steps=steps,
                initial_state=initial_state, method=method, electronic_substeps=electronic_substeps,
                gap_tol=gap_tol, min_overlap=min_overlap, decoherence=decoherence, ensemble=False)
    return path._replace(position=path.position.reshape((-1,)+shape),
                         momentum=path.momentum.reshape((-1,)+shape))


def fssh(model, packet, *, key, ntraj, mass, dt, steps, initial_state=1,
         method="adiabatic", electronic_substeps=1, gap_tol=1.e-10, min_overlap=.5, decoherence=None):
    """Sample a nuclear packet and accumulate time series on device.

    An integer initial_state selects one energy index. A vector of normalized
    weights samples an incoherent electronic mixture.

    A common key and ntraj select matching initial conditions for both methods.
    The inter-state probability currents give one hop opportunity per nuclear
    step. Electronic substeps refine the unitary only. Check dt convergence.
    """
    sample_key, hop_key = jax.random.split(key)
    q, p = packet.sample(sample_key, ntraj)
    return _run(model, q, p, key=hop_key, mass=mass, dt=dt, steps=steps,
                initial_state=initial_state, method=method, electronic_substeps=electronic_substeps,
                gap_tol=gap_tol, min_overlap=min_overlap, decoherence=decoherence, ensemble=True)
