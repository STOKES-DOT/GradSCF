"""Symmetric three-center inputs. Validate the public single and joint paths."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.ao2mo import transform_eri_block, transform_eri_blocks


def test_packed_blocks_coefficient_and_factor_hvp():
    rng = np.random.default_rng(423)
    n = 6
    c, d = (jnp.asarray(rng.normal(size=(n, r))) for r in (2, 3))
    p = jnp.asarray(rng.normal(size=(73, n*(n+1)//2)))
    rows, cols = np.tril_indices(n)
    args = c, d, p
    tangent = jax.tree.map(lambda x: x*.014, args)

    def objective(args, packed):
        c, d, f = args
        if not packed:
            # Independent explicit reconstruction, including diagonal weights.
            a = jnp.zeros((len(f), n, n)).at[:, rows, cols].set(f)
            f = a.at[:, cols, rows].set(f)
        block = transform_eri_block((c, d, c, d), df_factors=f, max_memory=4.)
        reqs = ((0, 0, 0, 1), (0, 1, 0, 1), (0, 0, 0, 1))
        x, y, z = transform_eri_blocks((c, d), reqs, df_factors=f, max_memory=4.)
        return jnp.sin(block).sum() + jnp.cos(x).sum() + jnp.cos(y).sum() + z.sum()

    def response(packed):
        fn = jax.value_and_grad(lambda a: objective(a, packed))
        return jax.jit(lambda a, t: jax.jvp(fn, (a,), (t,)))(args, tangent)
    ref, actual = response(False), response(True)
    for a, b in zip(jax.tree.leaves(ref), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-9)
    with pytest.raises(ValueError, match="budget|workspace"):
        transform_eri_block((c,d,c,d), df_factors=p, max_memory=.001)
