"""Exact Gamma-point projection against the full auxiliary dielectric."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw.pbc import krgw
from gradscf.gw.self_energy import sigma_cd


@pytest.mark.parametrize("unrestricted", [False, True])
def test_gamma_projection_retains_dynamic_static_and_residue_response(monkeypatch, unrestricted):
    # Two occupied-virtual transitions in each channel. Complex phases on
    # real orbitals preserve the required OV/VO covariance. Reuse the same
    # orbitals across spin channels to make the U Gram singular.
    rng = np.random.default_rng(819)
    raw = jnp.asarray(rng.normal(size=(9, 3, 3)) * .07)
    base = raw + raw.transpose(0, 2, 1)
    phase = jnp.exp(1j * jnp.array([.2, -.5, .8]))
    freq = jnp.array([.19, .65, 2.5])
    weights = jnp.array([.15, .25, .65])
    q_abs = jnp.array([.001, 0., 0.])

    def probe(scale):
        energy = jnp.array([-.65, .7, .8]) + scale * jnp.array([-.03, .06, -.07])
        b = (1 + .13*scale) * base * phase[None, None, :] * phase.conj()[None, :, None]
        ov = b[:, :1, 1:]
        if unrestricted:
            channels = ((energy, ov, 1.), (energy+.08, ov.conj(), 1.))
            targets, q0 = (b, b.conj()), None
        else:
            channels, targets = ((energy, ov, 2.),), (b,)
            q0 = ((1 + .04*scale) * jnp.array([[2.e-4 + 1.e-4j, -1.e-4j]]), q_abs, 130.)
        transition, pairs, w, head, wing = krgw._gamma_screening(
            channels, targets, freq, q0)
        p = 0
        data = dict(mo_energy=energy, channels=channels if transition is None else (),
                    ef=.025, eta=1.e-3, freqs=freq, wts=weights, p_index=p,
                    wmn_p=w[0][1:, :, p], wmn_static=w[0][0, :, p],
                    b_pm=pairs[0][:, :, p], b_mp=pairs[0][:, :, p],
                    occupation_sign=jnp.array([-1., 1., 1.]), conjugate=True)
        if q0 is not None:
            data.update(q0=dict(qij=q0[0], q_abs=q_abs, volume=q0[2], p_index=p),
                        del_w=head[1:]+wing[1:, p], del_w_static=head[0]+wing[0, p])
        if transition is not None:
            data["transition"] = transition
        # The own-G pole is active at this external frequency.
        sigma = sigma_cd(-.85+.02*scale, data)
        return jnp.stack((sigma.real, sigma.imag, sum(x[0].real.sum() for x in w)))

    def derivatives(t):
        value, tangent = jax.jvp(probe, (t,), (jnp.ones_like(t),))
        _, pull = jax.vjp(probe, t)
        return value, tangent, pull(jnp.array([.3, -.4, .2]))[0]

    assert krgw._use_transition_axis(9, 4 if unrestricted else 2)
    reduced = jax.jit(derivatives)(.12)
    with monkeypatch.context() as patch:
        patch.setattr(krgw, "_use_transition_axis", lambda *_: False)
        dense = jax.jit(lambda t: derivatives(t))(.12)
    for actual, expected in zip(reduced, dense):
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, atol=2.e-11, rtol=1.e-9)
