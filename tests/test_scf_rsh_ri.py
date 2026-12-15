"""Separate Coulomb/LR RI tables for molecular range-separated exchange."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.integrals.molecular.host_ri import HostRIFactors
from gradscf.scf import gks, rks, uks
from gradscf.scf.rsh import response_rsh_coefficients, validate_rsh_inputs


_SPEC = "RSH(0.3, 0.8, -0.2)"


def _problem():
    rng = np.random.default_rng(781)
    b, l = (rng.normal(size=(q, 3, 3)) for q in (5, 3))
    return tuple(jnp.asarray(.08*(x+x.swapaxes(1, 2))) for x in (b, l))


def _pack(b):
    i, j = np.tril_indices(3)
    return b[:, i, j]


def _eri(b):
    return jnp.einsum("Qpq,Qrs->pqrs", b, b)


@pytest.mark.parametrize("spin", ["rks", "uks", "gks"])
@pytest.mark.parametrize("packed", [False, True])
def test_dual_ri_rsh_scf_matches_full(spin, packed):
    full, lr = _problem()
    factors = tuple(map(_pack, (full, lr))) if packed else (full, lr)
    options = dict(hcore=jnp.diag(jnp.array([-1., -.4, .8])), overlap=jnp.eye(3),
                   ao=jnp.ones((1, 3)), ao_deriv1=jnp.zeros((4, 1, 3)),
                   grid_weights=jnp.ones(1), nuclear_repulsion=.1)
    if spin == "rks":
        run, config = rks.run_rks_from_integrals_traceable, rks.RKSConfig
        options.update(nelectron=2)
    elif spin == "uks":
        run, config = uks.run_uks_from_integrals, uks.UKSConfig
        options.update(nalpha=2, nbeta=1)
    else:
        run, config = gks.run_gks_from_integrals, gks.GKSConfig
        options.update(nelectron=2)
    cfg = dict(xc_spec=_SPEC, max_cycle=60, conv_tol=1e-11, conv_tol_grad=1e-8)
    expected = run(**options, eri=_eri(full), eri_lr=_eri(lr), config=config(**cfg))
    result = run(**options, eri=None, df_factors=factors[0], df_factors_lr=factors[1],
                 config=config(**cfg, jk_backend="df"))
    assert result.converged and expected.converged
    np.testing.assert_allclose(result.total_energy, expected.total_energy, atol=2e-10, rtol=0)


@pytest.mark.parametrize("spin", ["rks", "uks", "gks"])
def test_dual_ri_rsh_joint_response(spin):
    full, lr = _problem()
    a, b = jnp.eye(3), jnp.diag(jnp.array([.2, .3, .1]))

    def loss(t, ri):
        d = a + t[0]*b
        f, l = t[1]*full, t[2]*lr
        if spin == "rks":
            builder = rks._make_jk_builder(None if ri else _eri(f),
                rks.RKSConfig(xc_spec=_SPEC, jk_backend="df" if ri else "full"),
                **(dict(df_factors=_pack(f), df_factors_lr=_pack(l)) if ri else dict(eri_lr=_eri(l))))
            j, k = builder(d)
        elif spin == "uks":
            _, j, ka, kb = uks._spin_jk_matrices(
                None, d, b, df_factors=_pack(f), df_factors_lr=_pack(l),
                rsh_coefficients=(.3, .8, .6)) if ri else uks._spin_jk_matrices(_eri(f), d, b)
            k = ka + .4*kb
            if not ri:
                k = .6*k + .2*jnp.einsum("prqs,rs->pq", _eri(l), d+.4*b)
        else:
            dm = jnp.block([[d, 1j*b], [-1j*b, .5*d]])
            j, k = gks.generalized_jk(None if ri else _eri(f), dm,
                range_separated_coefficients=(.3, .8, .6),
                **(dict(df_factors=_pack(f), df_factors_lr=_pack(l)) if ri else dict(eri_lr=_eri(l))))
        return jnp.sum(jnp.abs(j)**2 + .71*jnp.abs(k)**2)

    point = jnp.array([.25, 1., .8])
    direction = jnp.array([.5, -.1, .3])
    def response(ri):
        fn = lambda t: loss(t, ri)
        return jax.value_and_grad(fn)(point), jax.jvp(fn, (point,), (direction,))[1]
    for actual, expected in zip(jax.tree.leaves(response(True)), jax.tree.leaves(response(False))):
        np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)


def test_rsh_ri_requires_both_tables_and_unambiguous_metadata():
    full, lr = _problem()
    opts = dict(jk_backend="df", df_factors=full)
    with pytest.raises(ValueError, match="df_factors_lr"):
        validate_rsh_inputs(_SPEC, None, None, None, **opts)
    for bad in (lr[:, :2, :2], lr[:0], lr.astype(complex)):
        with pytest.raises(ValueError, match="df_factors_lr"):
            validate_rsh_inputs(_SPEC, None, None, None, **opts, df_factors_lr=bad)
    with pytest.raises(ValueError, match="eri_lr"):
        validate_rsh_inputs(_SPEC, None, _eri(lr), None, **opts, df_factors_lr=lr)
    with pytest.raises(ValueError, match="df_factors_lr"):
        validate_rsh_inputs("hf", None, None, None, **opts, df_factors_lr=lr)
    coeff = validate_rsh_inputs(_SPEC, None, None, None, **opts,
                                df_factors_lr=_pack(lr)).to_range_separated_hybrid_coefficients()
    source = SimpleNamespace(range_separated_coefficients=coeff, df_factors=full, df_factors_lr=_pack(lr))
    assert response_rsh_coefficients(source, xc_spec=_SPEC) == coeff


@pytest.mark.parametrize("spin", ["rks", "uks"])
def test_fixed_host_rsh_packed_factors_stream_without_array_export(spin):
    tables = tuple(_pack(f) for f in _problem())
    host = tuple(HostRIFactors(np.asarray(f), 3) for f in tables)
    density = jnp.diag(jnp.array([1., .4, .1]))

    def jk(f, l):
        if spin == "rks":
            cfg = rks.RKSConfig(xc_spec="lc-wpbe", jk_backend="df")
            return rks._make_jk_builder(None, cfg, df_factors=f, df_factors_lr=l)(density)
        return uks._spin_jk_matrices(None, density, .5*density, df_factors=f, df_factors_lr=l,
                                     rsh_coefficients=(.4, 1., 0.))[1:]

    actual, expected = jax.jit(jk)(*host), jk(*tables)
    np.testing.assert_allclose(actual, expected, atol=2.e-13, rtol=0.)


def test_rsh_ri_closed_shell_energy_derivatives_follow_both_metrics():
    def energy(t):
        return rks.run_rks_from_integrals_traceable(
            overlap=jnp.eye(1), hcore=-jnp.eye(1), eri=None, nelectron=2,
            nuclear_repulsion=.3, ao=jnp.ones((1, 1)), ao_deriv1=jnp.zeros((4, 1, 1)),
            grid_weights=jnp.ones(1), df_factors=t[:1, None], df_factors_lr=t[1:, None],
            config=rks.RKSConfig(xc_spec=_SPEC, jk_backend="df", max_cycle=4),
        ).total_energy

    x = jnp.array([.7, .3])
    value, grad = jax.jit(jax.value_and_grad(energy))(x)
    weights = jnp.array([1.4, -.2])
    np.testing.assert_allclose(value, -1.7 + weights @ (x*x), atol=1e-12, rtol=0)
    np.testing.assert_allclose(grad, 2*weights*x, atol=1e-12, rtol=0)


def test_unsupported_dual_ri_paths_cannot_drop_long_range_exchange():
    from gradscf.scf.autodiff import _df_factors_from_molecule

    f, l = _problem()
    with pytest.raises(NotImplementedError, match="single exchange"):
        _df_factors_from_molecule(SimpleNamespace(df_factors=f, df_factors_lr=l))
    with pytest.raises(ValueError, match="df_factors_lr"):
        validate_rsh_inputs(_SPEC, None, None, None, jk_backend="direct",
                            df_factors=f, df_factors_lr=l)
    with pytest.raises(NotImplementedError, match="device factors"):
        gks.generalized_jk(None, jnp.eye(6), df_factors=HostRIFactors(np.asarray(_pack(f)), 3),
                           df_factors_lr=l, range_separated_coefficients=(.3, .8, .6))
    with pytest.raises(ValueError, match="df_omega"):
        response_rsh_coefficients(SimpleNamespace(df_factors=f, df_factors_lr=l,
            range_separated_coefficients=(.3, .8, .6), df_omega=.1))
