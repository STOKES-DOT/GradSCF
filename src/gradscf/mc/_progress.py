"""Host-only continuation at accepted CASSCF orbital-step boundaries."""
import jax
import jax.numpy as jnp
import numpy as np

from ..io import progress
from ..io.scf import fingerprint as scf_fingerprint
from .casci import CASCIState, _RitzGuard
from .orbitals import _MacroState, _rotation_pairs


def _save(path, identity, step, state, history):
    ci = state.ci
    # A one-dimensional spin sector has no second root and an infinite gap.
    arrays = dict(mo_coeff=state.coefficients, ci_coeff=ci.ci_coeff, active_energy=ci.active_energy,
                  response_valid=ci.response_valid, gradient=state.gradient,
                  rdm1=state.density[0], rdm2=state.density[1])
    if ci.ci_coeff.size > 1:
        arrays["gap"] = ci.gap
    if state.guard is not None:
        arrays.update(guard=state.guard.vector, guard_valid=state.guard.valid)
    arrays.update({"history_" + k: np.asarray(v)[:step] for k, v in history.items()})
    progress.write_progress(path, method="CASSCF", identity=identity, step=step, arrays=arrays)


def _restore(path, identity, s, c, space, options):
    saved = progress.read_progress(path, method="CASSCF", identity=identity)
    step, limit = saved.step, options["max_cycle"]
    if not 0 < step < limit:
        raise ValueError("CASSCF max_cycle must exceed the saved macrostep")
    ncas, size = space.norb, space.size
    nrot = len(_rotation_pairs(c.shape[1], options["core"], options["active"]))

    def read(name, shape=(), dtype=c.dtype):
        a = saved.arrays.get(name)
        if a is None or a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"Invalid CASSCF progress array {name}")
        return a

    history = {}
    for name in ("energy", "energy_change", "gradient", "ci_residual", "accepted"):
        column = read("history_" + name, (step,), bool if name == "accepted" else c.dtype)
        history[name] = np.pad(column, (0, limit - step))
    if (not np.all(history["accepted"][:step]) or np.any(history["gradient"] < 0)
            or np.any(history["ci_residual"] < 0)
            or np.any(history["ci_residual"] > options["config"].atol)):
        raise ValueError("Expected an accepted CASSCF trajectory")
    mo = read("mo_coeff", c.shape)
    coeff = read("ci_coeff", (size,))
    gradient = read("gradient", (nrot,))
    if (not np.isclose(np.linalg.norm(coeff), 1., atol=1e-8, rtol=0)
            or not np.allclose(mo.T @ np.asarray(s) @ mo, np.eye(c.shape[1]), atol=1e-8, rtol=0)
            or np.max(np.abs(gradient), initial=0.) != history["gradient"][step - 1]):
        raise ValueError("Invalid CASSCF orbital frame, CI state or gradient")
    # Check the particle-number contractions without another CI or RDM solve.
    d1, d2 = read("rdm1", (ncas,) * 2), read("rdm2", (ncas,) * 4)
    electrons = sum(space.graph.nelec)
    if (not np.isclose(np.trace(d1), electrons, atol=1e-8, rtol=0)
            or not np.allclose(np.einsum("pqrr->pq", d2), (electrons - 1) * d1, atol=1e-8, rtol=0)):
        raise ValueError("Inconsistent CASSCF reduced density matrices")
    guard = None
    if options["config"].method == "davidson" and size > 1:
        guard = _RitzGuard(read("guard", (size,)), read("guard_valid", (), bool))
        if guard.valid and (abs(np.dot(guard.vector, coeff)) > 1e-8
                            or abs(np.linalg.norm(guard.vector) - 1.) > 1e-8):
            raise ValueError("Invalid CASSCF Davidson guard vector")
    gap = read("gap") if size > 1 else np.asarray(np.inf, c.dtype)
    ci = CASCIState(read("active_energy"), history["energy"][step - 1], coeff,
                    history["ci_residual"][step - 1], True, gap, None, read("response_valid", (), bool))
    state = _MacroState(mo, ci, guard, (d1, d2), gradient, history["energy_change"][step - 1], step, True)
    return jax.device_put((state, history), c.device), step


def continue_macrosteps(model, space, solve, args, options, resume, destination, interval):
    """Do all file access between compiled chunks. Finalize the physical solution once."""
    s, h, c, enuc, ao, _ = args
    mf = model.mf
    settings = {k: v for k, v in options.items() if k not in ("max_cycle", "record_history")}
    identity = progress.fingerprint(
        "casscf-v1", scf_fingerprint(mf, mf._spec()), mf.mo_occ, model.nelecas, int(model.spin2),
        space.size, settings, s, h, c, enuc, tuple(ao), jax.tree.leaves(ao),
        c.device.platform, jax.config.jax_default_matmul_precision,
    )
    carry, step = None, 0
    if resume is not None:
        carry, step = _restore(resume, identity, s, c, space, options)
    limit = options["max_cycle"]
    while True:
        stop = limit if destination is None else min(limit, (step // interval + 1) * interval)
        carry, done = solve(*args, **options, _carry=carry, _stop=stop)
        current, history = carry
        count, accepted, done = jax.device_get((current.cycles, current.accepted, done))
        count = int(count)
        if destination is not None and accepted and count > step:
            _save(destination, identity, count, current, history)
        if done or not accepted or count >= limit or count < stop:
            return solve(*args, **options, _carry=carry)
        step = count
