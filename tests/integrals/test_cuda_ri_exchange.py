"""Occupied RI exchange, including non-tile-aligned panel edges and AD."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.integrals.molecular import jk


def _projected(x):
    return jnp.einsum("Qpi,Qri->pr", x, x, precision=jax.lax.Precision.HIGHEST)


@pytest.mark.parametrize("q,n,occ", [(29, 133, 25), (15, 161, 32), (64, 288, 60)])
def test_gram_matrix_and_response(q, n, occ):
    rng = np.random.default_rng(671)
    x = jnp.asarray(rng.normal(scale=.03, size=(q, n, occ)))
    direction = jnp.cos(x)*.01
    weights = jnp.asarray(rng.normal(size=(n, n)))

    def observe(fn):
        def score(a):
            k = fn(a)
            return jnp.vdot(weights, jnp.sin(k)), k
        return jax.jit(lambda v, u: jax.jvp(jax.value_and_grad(score, has_aux=True), (v,), (u,)))

    executable = observe(jk._occupied_exchange).lower(x, direction)
    if x.device.platform == "gpu":
        text = executable.as_text().lower()
        assert "gradscf_ri_exchange_cuda_v1" in text and "callback" not in text
    result = executable.compile()(x, direction)
    oracle = observe(_projected)(x, direction)
    for got, ref in zip(jax.tree.leaves(result), jax.tree.leaves(oracle), strict=True):
        assert got.device == x.device
        np.testing.assert_allclose(got, ref, atol=2e-10, rtol=3e-11)


def test_packed_occupied_jk_vmap_and_density_boundary():
    from gradscf.integrals.molecular.density_fitting import unpack_factors
    from gradscf.scf.rks import _df_jk_with_orbital_hint

    n, q, no = 129, 37, 25
    rng = np.random.default_rng(907)
    p = jnp.array(rng.normal(scale=.02, size=(q,n*(n+1)//2)))
    c = jnp.asarray(np.linalg.qr(rng.normal(size=(n,n)))[0])
    occ = jnp.zeros(n).at[:no].set(2.)
    d = (c*occ) @ c.T
    full = unpack_factors(p, n)
    fn = lambda dm: _df_jk_with_orbital_hint(p, dm, c, occ, no)
    ref = lambda dm: jk.build_jk_from_df(full, dm)
    densities = jnp.stack([d, d*.9])
    for action in (lambda f: jax.jit(jax.vmap(f))(densities),
                   lambda f: jax.jvp(f, (d,), (jnp.cos(d),))):
        for a,b in zip(jax.tree.leaves(action(fn)), jax.tree.leaves(action(ref)), strict=True):
            np.testing.assert_allclose(a, b, atol=2.e-10, rtol=1.e-10)
