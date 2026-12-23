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
        # A batched while loop runs until the last live lane finishes. In
        # dormant lanes repeat a known diagonal, never a speculative pair.
        live = needed(data)
        i = jnp.where((stage == 2) & live, target, active)
        j = jnp.where((stage == 1) & live, target, i)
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
         gap_tol, min_overlap, decoherence, ensemble, trajectory_batch_size=None, devices=None):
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

    def history(qs, ps, states, offset):
        molecular = hasattr(model, "evaluate")
        parallel = ensemble and (not molecular or
                                 (trajectory_batch_size is not None and len(qs) > 1))
        if not ensemble:
            initial = start(qs, ps, states)
        elif parallel:
            initial = jax.vmap(start)(qs, ps, states)
        else:
            initial = jax.lax.map(lambda xs: start(*xs), (qs, ps, states))
        n = initial.c.shape[-1]

        def observe(state, events):
            probabilities, switched, frustrated, target, minimum = events
            if not ensemble:
                return (state.q, state.p, state.active, state.c, state.energy,
                        probabilities.sum(), switched, frustrated, state.valid,
                        state.frame.energies, probabilities, target, minimum)
            # Partial sums can be combined without bias from a short final block.
            error = state.energy - initial.energy
            pops = abs(state.c)**2
            counts = jnp.sum(jax.nn.one_hot(state.active, n, dtype=q.dtype), axis=0)
            sums = (counts, pops.sum(axis=0), state.energy.sum(), jnp.sum(error**2),
                    jnp.sum(switched), jnp.sum(frustrated))
            maxima = (jnp.max(abs(error)), jnp.max(abs(pops.sum(axis=1)-1.)))
            return sums, maxima, jnp.all(state.valid)

        def advance(state, i):
            # Keep the original global random stream, including mixed-state labels.
            draws = jax.random.uniform(jax.random.fold_in(key, i), labels.shape, dtype=q.dtype)
            if ensemble and len(qs) < len(q):
                draws = jax.lax.dynamic_slice_in_dim(draws, offset, len(qs))
            step = partial(one, more=i+1 < steps)
            if not ensemble:
                result = step(state, draws)
            elif not molecular:
                result = jax.vmap(step)(state, draws)
            else:
                def serial():
                    return jax.lax.map(lambda xs: step(*xs), (state, draws))
                if parallel:
                    # vmap turns a mapped cond into select, which would run an
                    # SCF on invalid lanes. Use scalar guards after a failure.
                    fast = jax.vmap(partial(propagate, more=i+1 < steps))
                    result = jax.lax.cond(jnp.all(state.valid), lambda: fast(state, draws), serial)
                else:
                    result = serial()
            state, events = result
            return state, observe(state, events)

        zeros = jnp.zeros_like(initial.active, dtype=bool)
        first = observe(initial, (jnp.zeros_like(initial.c.real), zeros, zeros,
                                  jnp.full_like(initial.active, -1), jnp.ones_like(initial.energy)))
        _, series = jax.lax.scan(advance, initial, jnp.arange(steps))
        return jax.tree.map(lambda x, xs: jnp.concatenate((x[None], xs)), first, series)

    time = dt*jnp.arange(steps+1)
    if not ensemble:
        return _sampled(Trajectory(time, *history(q, p, labels, 0)))
    def local(qs, ps, states, offset):
        if trajectory_batch_size is None or trajectory_batch_size >= len(qs):
            return history(qs, ps, states, offset)
        return _blocked(history, qs, ps, states, trajectory_batch_size, offset)

    totals = (local(q, p, labels, 0) if devices is None else
              _distributed(local, q, p, labels, devices))
    (counts, pops, energy, square, hops, failed), (maximum, norm), valid = totals
    means = (counts/len(q), pops/len(q), energy/len(q), jnp.sqrt(square/len(q)), maximum, norm)
    # An unresolved trajectory invalidates the whole ensemble estimate.
    masked = [jnp.where(valid[:, None] if x.ndim == 2 else valid, x, jnp.nan) for x in means]
    return _sampled(Ensemble(time, *masked, hops, failed, valid))


def _combine(left, right):
    sums, maxima, valid = left
    add, peak, ok = right
    return jax.tree.map(jnp.add, sums, add), jax.tree.map(jnp.maximum, maxima, peak), valid & ok


def _distributed(local, q, p, labels, devices):
    """Partition entire paths on one host. Reduce only the final time series."""
    from jax.sharding import Mesh, PartitionSpec as P

    devices = devices[:len(q)]
    name = "trajectories"
    mesh = Mesh(np.asarray(devices), (name,))
    per_device, tail = divmod(len(q), len(devices))
    split = per_device*len(devices)
    inputs = (q, p, labels)
    leftover = tuple(x[split:] for x in inputs)

    def run(qs, ps, states):
        rank = jax.lax.axis_index(name)
        totals = local(qs, ps, states, rank*per_device)
        if tail:
            # A single real extra trajectory on each of the first tail devices.
            # No padding, dummy SCF solves or collective inside a conditional.
            def extra(value):
                xs = (jax.lax.dynamic_slice_in_dim(x, rank, 1) for x in leftover)
                return _combine(value, local(*xs, split+rank))
            totals = jax.lax.cond(rank < tail, extra, lambda x: x, totals)

        sums, maxima, valid = totals
        return (jax.lax.psum(sums, name), jax.lax.pmax(maxima, name),
                jax.lax.pmin(valid.astype(jnp.int32), name).astype(bool))

    mapped = jax.shard_map(run, mesh=mesh, in_specs=(P(name),)*3, out_specs=P(),
                           check_vma=False)
    return mapped(*(x[:split] for x in inputs))


def _blocked(history, q, p, labels, width, start):
    """Only one block's electronic states and two reduced time series stay live."""
    blocks, remainder = divmod(len(q), width)

    def run(i):
        offset = i*width
        args = (jax.lax.dynamic_slice_in_dim(x, offset, width) for x in (q, p, labels))
        return history(*args, start+offset)

    def accumulate(i, totals):
        return _combine(totals, run(i))

    if remainder:
        # No padding or dummy SCF evaluations.
        offset = blocks*width
        initial = history(q[offset:], p[offset:], labels[offset:], start+offset)
    else:
        sums, maxima, valid = jax.eval_shape(run, 0)
        initial = (jax.tree.map(jnp.zeros_like, sums), jax.tree.map(jnp.zeros_like, maxima),
                   jnp.ones_like(valid))
    return jax.lax.fori_loop(0, blocks, accumulate, initial)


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
         method="adiabatic", electronic_substeps=1, gap_tol=1.e-10, min_overlap=.5,
         decoherence=None, trajectory_batch_size=None, devices=None):
    """Sample a nuclear packet and accumulate time series on device.

    An integer initial_state selects one energy index. A vector of normalized
    weights samples an incoherent electronic mixture.

    A common key and ntraj select matching initial conditions for both methods.
    The inter-state probability currents give one hop opportunity per nuclear
    step. Electronic substeps refine the unitary only. Check dt convergence.

    Set trajectory_batch_size to limit the number of simultaneous trajectories
    and opt into vectorized molecular propagation. The default processes
    molecular queries sequentially and vectorizes fixed-basis models.
    Pass devices=jax.local_devices(backend="gpu") to distribute whole
    trajectories over local GPUs. The batch limit then applies per device.
    """
    if devices is not None:
        devices = tuple(devices)
        if (not devices or not all(isinstance(d, jax.Device) and
                d.process_index == jax.process_index() for d in devices)
                or len(set(devices)) != len(devices)
                or len({d.platform for d in devices}) != 1):
            raise ValueError("devices must be distinct local JAX devices on one platform")
    if trajectory_batch_size is not None and (
            not isinstance(trajectory_batch_size, Integral) or isinstance(trajectory_batch_size, bool)
            or trajectory_batch_size < 1):
        raise ValueError("trajectory_batch_size must be a positive integer")
    sample_key, hop_key = jax.random.split(key)
    q, p = packet.sample(sample_key, ntraj)
    return _run(model, q, p, key=hop_key, mass=mass, dt=dt, steps=steps,
                initial_state=initial_state, method=method, electronic_substeps=electronic_substeps,
                gap_tol=gap_tol, min_overlap=min_overlap, decoherence=decoherence, ensemble=True,
                trajectory_batch_size=trajectory_batch_size, devices=devices)
