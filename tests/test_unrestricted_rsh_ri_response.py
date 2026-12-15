"""Compare two-metric RI response against independently reconstructed four-center ERIs."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.scf.rsh import rsh_preset
from gradscf.tddft import unrestricted as u


def _tables():
    rng = np.random.default_rng(524)
    return tuple(jnp.asarray(.08*(f + f.swapaxes(1, 2))) for f in
                 (rng.normal(size=(q, 4, 4)) for q in (5, 3)))


def _representation(f, l, layout):
    if layout == "four":
        def eri(b):
            return jnp.einsum("Qpq,Qrs->pqrs", b, b)
        return dict(rep_tensor=eri(f), eri_lr=eri(l))
    if layout == "packed":
        i, j = np.tril_indices(4)
        f, l = f[:, i, j], l[:, i, j]
    return dict(df_factors=f, df_factors_lr=l)


@pytest.mark.parametrize("layout,mode", [("dense", "auto"), ("packed", "df")])
@pytest.mark.parametrize("spec,nbeta", [("lc-wpbe", 1), ("hse06", 0)])
def test_unrestricted_dual_ri_tda_and_tdhf_joint_response(layout, mode, spec, nbeta):
    rng = np.random.default_rng(176)
    coeff = jnp.asarray([np.linalg.qr(rng.normal(size=(4, 4)))[0] for _ in range(2)])
    f, l = _tables()
    coeffs = rsh_preset(spec).to_range_separated_hybrid_coefficients()
    # Isolate the J/K contribution with a zero local XC action.
    xc = SimpleNamespace(range_separated_coefficients=coeffs, xc_spec=spec,
                         ao_kernel_action=lambda mol, density: jnp.zeros_like(density))
    dim = 4 + nbeta*(4-nbeta)
    rows = jnp.asarray(rng.normal(size=(2, 2*dim)))

    def actions(t, rep):
        data = _representation(f*t[0], l*t[1], rep)
        ref = SimpleNamespace(mo_coeff=coeff, nocc_alpha=2, nocc_beta=nbeta,
            mo_occ=jnp.stack([jnp.arange(4) < n for n in (2, nbeta)]),
            mo_energy=jnp.array([[-.8, -.5, .4, .7], [-.9, .1, .3, .75]]),
            range_separated_coefficients=coeffs, **data)
        options = dict(two_electron_mode="auto" if rep == "four" else mode)
        tda = u.build_unrestricted_tda_operator(ref, xc, response_kernel_options=options)[0]
        tdhf = u.build_unrestricted_tdhf_operator(ref, xc, response_kernel_options=options)[0]
        x = t[2]*rows
        return jnp.concatenate((tda(x[:, :dim]), tdhf(x)), axis=1)

    def bundle(point, rep):
        direction = jnp.array([-.3, .4, .2])
        fn = lambda t: actions(t, rep)
        values, jvp = jax.jvp(fn, (point,), (direction,))
        vjp = jax.grad(lambda t: jnp.sum(jnp.sin(fn(t))))(point)
        return values, jvp, vjp

    evaluate = jax.jit(bundle, static_argnums=(1,))
    point = jnp.array([.9, .75, 1.1])
    for actual, expected in zip(evaluate(point, layout), evaluate(point, "four")):
        np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=3e-12)


@pytest.mark.parametrize("layout", ["dense", "packed"])
def test_unrestricted_ao_response_uses_lr_exchange_only(layout):
    f, l = _tables()
    ref = SimpleNamespace(range_separated_coefficients=(.3, .7, .2), **_representation(f, l, layout))
    da, db = jnp.asarray(np.random.default_rng(327).normal(size=(2, 3, 4, 4)))
    action = u._unrestricted_ao_response_action(ref, .2, include_exchange=True, dtype=jnp.float64)
    full = _representation(f, l, "four")
    j = jnp.einsum("pqrs,nrs->npq", full["rep_tensor"], da+db)
    weighted = .2*full["rep_tensor"] + .5*full["eri_lr"]
    expected = [j - jnp.einsum("prqs,nrs->npq", weighted, d) for d in (da, db)]
    np.testing.assert_allclose(jax.jit(action)(da, db), expected, atol=2e-13, rtol=2e-13)


@pytest.mark.parametrize("layout", ["dense", "packed"])
def test_rsh_response_accounts_for_both_spin_projections_before_allocation(layout, monkeypatch):
    f, l = _tables()
    ref = SimpleNamespace(mo_coeff=jnp.stack([jnp.eye(4)]*2),
                          range_separated_coefficients=(.3, .7, .2), **_representation(f, l, layout))
    gaps = (jnp.ones((2, 2)), jnp.ones((1, 3)))
    base = u._response_memory_inputs(ref, None, spin_channels=2)
    monkeypatch.setattr(u, "plan_response_memory", lambda *args, **kwargs: kwargs)
    plan = u._unrestricted_memory_plan(ref, None, *gaps, u.ResponseKernelOptions())
    # Dense projections contain OO, OV, VO, VV per spin. Packed projections
    # have at least one expanded tile and both spin-dependent OO/VV panels.
    width = 8 if layout == "dense" else 2
    assert plan["resident_bytes"] >= base["resident_bytes"] + 2*width*4**2*8
    assert plan["grid_vector_bytes"] > base["grid_vector_bytes"]
