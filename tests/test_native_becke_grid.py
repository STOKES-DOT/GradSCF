"""Exercise compiled Becke partitioning at the molecular grid boundary."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.data.molecule import parse_molecule_spec
from gradscf.integrals._native import register_becke_grid
from gradscf.integrals.grids import (
    _build_molecular_grid_from_spec_numpy,
    build_molecular_grid_from_spec,
)
from gradscf.integrals.grids._native_becke import becke_weights


def _native_platform():
    device = jax.devices()[0]
    platform = device.platform
    if platform == "gpu":
        platform = "rocm" if "rocm" in device.client.platform_version.lower() else "cuda"
    if platform not in register_becke_grid():
        pytest.skip(f"Native Becke grid target unavailable for {platform}")
    return platform


def test_compiled_molecular_grid_uses_native_becke_partition():
    platform = _native_platform()
    spec = parse_molecule_spec("O 0 0 0; H 0 -1.4 1.1; H 0 1.4 1.1; He 2.3 .2 -.5", unit="Bohr")
    centers = jnp.asarray(spec.coords_bohr, dtype=jnp.float64)
    expected = _build_molecular_grid_from_spec_numpy(spec, level=0)

    @jax.jit
    def build(coords):
        return build_molecular_grid_from_spec(replace(spec, coords_bohr=coords), level=0)

    lowered = build.lower(centers)
    assert f"gradscf_becke_grid_{platform}_v1" in str(lowered.compiler_ir())
    coords, weights = lowered.compile()(centers)
    np.testing.assert_allclose(coords, expected[0], atol=2e-13, rtol=0.)
    np.testing.assert_allclose(weights, expected[1], atol=2e-13, rtol=2e-13)


def test_native_becke_weights_cover_all_owners_and_differentiate_moving_points():
    _native_platform()
    centers = jnp.array([[0., 0., 0.], [1.3, -.4, .6], [-.7, .9, 1.]], dtype=jnp.float64)
    sample = jnp.array([[0., 0., 0.], [.3, -.5, .9], [1., .8, -.3]], dtype=centers.dtype)
    points = jnp.repeat(sample, len(centers), axis=0)
    owners = jnp.tile(jnp.arange(len(centers), dtype=jnp.int32), len(sample))
    volume = jnp.ones(len(owners), dtype=centers.dtype)
    differences = centers[:, None] - centers[None, :]
    pair_inv = jax.lax.rsqrt(jnp.sum(differences**2, axis=-1) + jnp.eye(len(centers)))
    adjust = jnp.array([[0., .2, -.1], [-.2, 0., .15], [.1, -.15, 0.]], dtype=centers.dtype)
    direction = jnp.array([.12, -.08, .15], dtype=centers.dtype)

    @jax.jit
    def weights(offset):
        return becke_weights(points + offset * direction, centers, pair_inv, adjust, volume, owners)

    w, dw = jax.jvp(weights, (0.,), (1.,))
    np.testing.assert_allclose(w.reshape(len(sample), -1).sum(axis=1), 1., atol=3e-15, rtol=0.)
    np.testing.assert_allclose(dw.reshape(len(sample), -1).sum(axis=1), 0., atol=3e-14, rtol=0.)
    step = 1e-5
    np.testing.assert_allclose(dw, (weights(step) - weights(-step)) / (2 * step),
                               atol=3e-9, rtol=3e-8)


def test_molecular_grid_accepts_integer_valued_float_nuclear_charges():
    spec = parse_molecule_spec("O 0 0 0; H 0 0 1", unit="Bohr")
    expected = build_molecular_grid_from_spec(spec, level=0)
    actual = build_molecular_grid_from_spec(
        replace(spec, charges=jnp.asarray(spec.charges, dtype=jnp.float64)), level=0,
    )
    for got, want in zip(actual, expected):
        np.testing.assert_array_equal(got, want)
