"""The qsGW response preconditioner never changes the physical Fock equation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.gw import qsgw
from gradscf.scf.autodiff import SCFDifferentiationConfig


def _inputs():
    e = jnp.array([-.78, .26, .48])
    theta = .23
    c, s = jnp.cos(theta), jnp.sin(theta)
    rotation = jnp.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    b = jnp.asarray(np.random.default_rng(226).normal(size=(4, 3, 3))) * .035
    return dict(mo_energy=e, mo_coeff=rotation, nocc=1, hcore_matrix=jnp.diag(e),
                df_factors=b+b.swapaxes(-1, -2), nw=8, eta=.006, diis_space=5,
                tol=1e-11, tol_density=1e-11, damping=.35, max_iter=60)


def test_preconditioner_matches_packed_static_map_and_its_transpose():
    inputs = _inputs()
    energy, rotation, b = (inputs[k] for k in ("mo_energy", "mo_coeff", "df_factors"))
    rows, cols = jnp.triu_indices(3)

    def unpack(v):
        tmp = jnp.zeros((3, 3)).at[rows, cols].set(v, unique_indices=True)
        return tmp.at[cols, rows].set(v, unique_indices=True)

    def hf_map(v):
        _, vectors = jnp.linalg.eigh(unpack(v))
        d = 2*vectors[:, :1] @ vectors[:, :1].T
        j, k = qsgw.build_jk_from_df(b, d)
        return (j-.5*k)[rows, cols]

    # A nonsymmetric energy inverse makes an erroneous transpose observable.
    inverse = jnp.array([[.95, .04, -.03], [-.01, 1., .04], [.2, -.1, .5]])
    apply = qsgw._fock_preconditioner(energy, rotation, b, lambda x: inverse@x,
                                       1, rows, cols, unpack)
    anchor = (rotation @ jnp.diag(energy) @ rotation.T)[rows, cols]
    trial = jnp.array([.32, -.8, .45, .82, .5, -.14])
    shifts = jnp.diag(rotation.T @ unpack(trial) @ rotation)
    expected = trial + jax.jvp(hf_map, (anchor,), (trial,))[1]
    expected += ((rotation * (inverse@shifts-shifts)) @ rotation.T)[rows, cols]
    np.testing.assert_allclose(apply(trial), expected, atol=2e-13, rtol=0.)
    cotangent = trial[::-1]
    transpose = jax.linear_transpose(apply, trial)(cotangent)[0]
    np.testing.assert_allclose(cotangent@apply(trial), transpose@trial, atol=1e-13, rtol=0.)


def test_qsgw_preconditioned_gradient_matches_plain_and_finite_differences():
    inputs = _inputs()
    config = SCFDifferentiationConfig(tolerance=1e-11, max_iter=40, restart=6)

    def properties(t, enabled):
        controls = dict(inputs, hcore_matrix=inputs["hcore_matrix"] + t*jnp.array(
            [[.1, .12, -.08], [.12, .05, .05], [-.08, .05, -.06]]),
            df_factors=inputs["df_factors"]*(1+.06*t))
        q = qsgw.qsgw_cd_restricted(**controls, differentiation=config,
                                   response_preconditioner=enabled)
        occ = q.mo_coeff[:, 0]
        return jnp.concatenate((q.mo_energy, 2*occ[0]*occ[1:]))

    a = lambda t: properties(t, True)
    b = lambda t: properties(t, False)
    p, jvp = jax.jit(lambda t: jax.jvp(a, (t,), (jnp.ones_like(t),)))(0.)
    weights = jnp.array([.3, .7, -.4, .6, -.2])
    value, vjp = jax.jit(jax.value_and_grad(lambda t: weights@a(t)))(0.)
    original, ref = jax.jit(jax.value_and_grad(lambda t: weights@b(t)))(0.)
    np.testing.assert_allclose(p@weights, value, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(value, original, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(vjp, ref, atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(vjp, jvp@weights, atol=1e-10, rtol=1e-9)
    step = 1.e-4
    forward = jax.jit(b)
    fd = (forward(step) - forward(-step))/(2*step)
    np.testing.assert_allclose(jvp, fd, atol=2.e-8, rtol=2.e-6)


def test_preconditioner_controls_and_memory():
    kw = _inputs()
    with pytest.raises(ValueError, match="implicit"):
        qsgw.qsgw_cd_restricted(**kw, response_preconditioner=True)
    cfg = SCFDifferentiationConfig(tolerance=1e-10)
    with pytest.raises(TypeError, match="bool"):
        qsgw.qsgw_cd_restricted(**kw, differentiation=cfg, response_preconditioner=1)
    with pytest.raises(ValueError, match="memory|budget"):
        qsgw.qsgw_cd_restricted(**kw, differentiation=cfg,
                               response_preconditioner=True, max_memory=1e-5)
