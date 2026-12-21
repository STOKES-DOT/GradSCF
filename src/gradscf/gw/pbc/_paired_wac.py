"""Verified CD-WAC seeds for paired periodic OV/VO transition blocks.

The folded response admits a rational fit in (w+i*eta)^2 only after the
legacy drivers certify pairing. Unpaired signed q responses, including
the full two-sided source Hamiltonian, cannot use this reduction. The
opposite-wing convention contains conjugations, so keep it exact.
"""
from functools import partial

import jax
import jax.numpy as jnp

from .. import _wac
from ..self_energy import _static_residue_weights


def resolve(frequency, wac, eta):
    config = _wac.resolve(frequency, wac)
    _wac.check(config, eta)
    if config is not None and (config.moment or config.guarded):
        raise ValueError("WAC moment and per-transfer guards require diagonal molecular GW")
    if config is not None and not config.verify:
        raise ValueError("Periodic CD-WAC requires verify=True and an exact CD endpoint")
    return config


@partial(jax.jit, static_argnames=("config", "solver", "zero_q"))
def predict(config, blocks, body, energy, occupied, base, orbs, freqs, weights, eta,
            *, solver=None, zero_q=0, q0=None):
    """Share node solves over target k points or spins, retaining all q and m.

    Each body block has layout (static+imag, target, m, selected orbital).
    The internal energies are ordered (target, q, m) by inverse momentum.
    """
    from .ksigma import _transition_axis, _transition_head

    nk = len(blocks)
    nt, _, n = energy.shape
    sign = jnp.where(jnp.arange(n) < occupied[:, None], -1., 1.)
    indices = zero_q*n + orbs
    levels = energy[:, zero_q, orbs]
    internal = energy.reshape(nt, nk*n)
    maximum = jnp.ptp(energy)

    def sample(z):
        values = []
        for block in blocks:
            # _transition_weights evaluates at the unshifted w. The fit
            # variable z already includes the retarded shift.
            part, *_ = _transition_axis(block["gram"], block["differences"],
                block["projected"], None, z-1j*eta, nk, solver, None, eta=eta)
            values.append(part)
        return jnp.concatenate(values, axis=2).transpose(1, 3, 2, 0)

    grid = _wac.nodes(config, maximum, eta)
    values = sample(grid)
    upper = _wac._upper(config, maximum)
    if config.refine:
        offsets = abs(levels[:, :, None]-internal[:, None, :])
        grid, values = _wac._refine(config, grid, values, sample, upper, eta, offsets)
    model = _wac._fit(config, grid, values)
    z = jnp.asarray([1j*eta])
    zero, slope = jax.jvp(lambda f: sample(f)[..., 0], (z,), (jnp.ones_like(z),))

    axis = jnp.concatenate(body, axis=2).transpose(1, 3, 0, 2)
    slots = jnp.arange(orbs.size)
    if q0 is not None:
        data, head, wings = q0
        # Static and imaginary corrections occur only at q=0, m=p.
        axis = axis.at[:, slots, :, indices].add((head[:, None, None]+wings).transpose(2, 1, 0))

    def target(k):
        correction = None
        if q0 is not None:
            block = blocks[zero_q]
            diagonal = block["projected"][:, k][:, orbs, slots].T

            def correction(omega):
                signed = _static_residue_weights(omega, levels[k], 0., sign[k, orbs])

                def at(args):
                    weight, shift, pair = args
                    def active():
                        return weight*_transition_head(abs(shift), block["gram"],
                            block["differences"], pair, data, nk, eta, solver)
                    return jax.lax.cond(weight != 0, active, lambda: jnp.zeros((), jnp.complex128))

                return jax.lax.map(at, (signed, omega-levels[k], diagonal))

        frame = _wac.Screen(jax.tree.map(lambda v: v[k], model), zero[k], slope[k], upper)
        shared = dict(mo_energy=internal[k], occupation_sign=jnp.tile(sign[k], nk),
                      eta=eta, ef=0., freqs=freqs, wts=weights)
        stacked = dict(wmn_static=axis[k, :, 0], wmn_p=axis[k, :, 1:])
        start = levels[k]+.01*sign[k, orbs]
        return _wac.propose(start, base[k, orbs], shared, stacked, frame,
                            config.steps, .05, correction=correction)

    return jax.lax.map(target, jnp.arange(nt))


def gamma(config, transition, pairs, body, energy, nocc, base, orbs, freqs, weights, eta,
          q0=None):
    """Pack one Γ block. Both unrestricted targets use the same charge frame."""
    if config is None:
        return (None,)*len(pairs)
    if transition is None:
        raise ValueError("Periodic CD-WAC requires transition-space Gamma screening")
    ids = jnp.asarray(orbs)
    projected = jnp.stack([jnp.take(b, ids, axis=-1) for b in pairs], axis=1)
    values = jnp.stack([jnp.take(w, ids, axis=-1) for w in body], axis=1)
    if q0 is not None:
        data, head, wings = q0
        q0 = data, head, wings[:, None, ids]
    return tuple(predict(config, (dict(transition, projected=projected),), (values,),
                         jnp.stack(energy)[:, None], jnp.asarray(nocc), jnp.stack(base),
                         ids, freqs, weights, eta, q0=q0))
