"""Molecular shell-grid forward and response parity with independent oracles."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.data.molecule import parse_molecule_spec
from gradscf.integrals.basis import (
    basis_from_molecule_spec, cartesian_to_spherical, prepare_basis,
)
from gradscf.integrals.grids.ao import _evaluate_cartesian_ao_kernel
from gradscf.integrals.grids.blocks import AOGrid


_POINTS = [[0., 0., 0.], [0., .2, -.3], [.4, 0., .6],
           [.2, -.1, .5], [.8, .4, 0.]]


@pytest.mark.parametrize("cart", [False, True])
def test_contracted_shell_grid_matches_pyscf_through_g(cart):
    pyscf_gto = pytest.importorskip("pyscf.gto")
    spec = parse_molecule_spec("C 0 0 0", unit="Bohr", spin=2)
    basis = basis_from_molecule_spec(spec, basis="def2-qzvp")
    topology, _ = prepare_basis(spec, "def2-qzvp", cart=cart)
    assert 4 in topology.angular_momenta
    transform = None if cart else cartesian_to_spherical(topology)
    mol = pyscf_gto.M(atom="C 0 0 0", unit="Bohr", basis="def2-qzvp",
                      spin=2, cart=cart, verbose=0)
    points = jnp.asarray(_POINTS)
    options = dict(block_size=3, ao_transform=transform)
    raw = AOGrid.from_basis(basis, points, jnp.ones(len(points)), **options)
    shell = AOGrid.from_basis(basis, points, jnp.ones(len(points)),
                             shell_projection=True, **options)

    def components(grid):
        def collect(ao, gradient, laplacian, coords, weights):
            return jnp.concatenate((gradient.transpose(1, 0, 2),
                                    laplacian[:, None, :]), axis=1)
        return grid.map(collect, deriv=2)

    got = jax.jit(components)(shell)
    baseline = jax.jit(components)(raw)
    # The padded final block must preserve grid order and component order.
    np.testing.assert_allclose(got, baseline, atol=2e-11, rtol=2e-11)
    mode = "cart" if cart else "sph"
    reference = mol.eval_gto(f"GTOval_{mode}_deriv2", np.asarray(points))
    np.testing.assert_allclose(got[:, :4], reference[:4].transpose(1, 0, 2),
                               atol=2e-10, rtol=2e-10)
    np.testing.assert_allclose(got[:, 4], reference[[4, 7, 9]].sum(axis=0),
                               atol=2e-10, rtol=2e-10)


def test_explicit_cartesian_h_shell_uses_general_grid_evaluator():
    from gradscf.integrals.grids.ao import evaluate_cartesian_ao_with_derivatives

    spec = parse_molecule_spec("H 0 0 0", unit="Bohr", spin=1)
    basis = basis_from_molecule_spec(spec, basis={"H": [[5, [0.8, 1.0]]]}, max_l=5)
    points = jnp.asarray(_POINTS)
    expected = _evaluate_cartesian_ao_kernel(
        points, jnp.asarray(basis.ao_centers),
        jnp.asarray(basis.ao_exponents_padded), jnp.asarray(basis.ao_coefficients_padded),
        jnp.asarray(basis.ao_nprims), jnp.asarray(basis.ao_angulars), deriv=2,
    )
    _, dense = evaluate_cartesian_ao_with_derivatives(basis, points, deriv=2, spherical=False)
    grid = AOGrid.from_basis(basis, points, jnp.ones(len(points)), shell_projection=True)
    _, first, laplacian, _, _ = grid.block(0, len(points), deriv=2)
    blocked = jnp.concatenate((first, laplacian[None]), axis=0)

    assert expected.shape == (5, len(points), 21)
    assert np.isfinite(np.asarray(expected)).all()
    np.testing.assert_allclose(dense, expected, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(blocked, expected, atol=1e-14, rtol=1e-14)


def _shell_fixture(*, dtype):
    spec = parse_molecule_spec("He 0 0 0", unit="Bohr")
    # A segmented d contraction and an s shell with two contractions sharing
    # exponents. The latter exercises per-contraction order.
    raw_basis = {"He": [[0, [.9, .7, .25], [.41, .27, -.79]],
                        [2, [.33, 1.]]]}
    basis = basis_from_molecule_spec(spec, basis=raw_basis)
    topology, _ = prepare_basis(spec, raw_basis, cart=False)
    transform = cartesian_to_spherical(topology).astype(dtype)
    args = tuple(jnp.asarray(value, dtype=dtype) for value in
                 (_POINTS, basis.shell_centers, basis.shell_exponents_padded,
                  basis.shell_coefficients_padded))
    ao_to_shell = np.empty(basis.nao, dtype=np.int32)
    for index, shell in enumerate(basis.shells):
        ao_to_shell[np.asarray(shell.ao_indices)] = index

    def cart_reference(points, centers, exponents, coefficients, *, deriv):
        return _evaluate_cartesian_ao_kernel(
            points, centers[ao_to_shell], exponents[ao_to_shell],
            coefficients[ao_to_shell], jnp.asarray(basis.ao_nprims_tuple),
            jnp.asarray(basis.ao_angulars), deriv=deriv) @ transform

    return basis, args, cart_reference, transform


def test_shell_grid_joint_jvp_vjp_hvp_for_geometry_and_parameters():
    from gradscf.integrals.grids._native_ao import _shell_layout, evaluate_shell_ao

    basis, primals, reference, _ = _shell_fixture(dtype=jnp.float64)
    layout = _shell_layout(basis, spherical=True)
    rng = np.random.default_rng(421)
    tangents = tuple(jnp.asarray(rng.uniform(-.2, .2, x.shape)) for x in primals)

    def kernel(*args):
        return evaluate_shell_ao(*args, layout, deriv=2)

    native = jax.jit(kernel)
    ref = jax.jit(lambda *args: reference(*args, deriv=2))
    value, tangent = jax.jvp(native, primals, tangents)
    expected, expected_tangent = jax.jvp(ref, primals, tangents)
    np.testing.assert_allclose(value, expected, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(tangent, expected_tangent, rtol=3e-10, atol=3e-10)

    step = 3.e-5
    plus = tuple(x + step * dx for x, dx in zip(primals, tangents))
    minus = tuple(x - step * dx for x, dx in zip(primals, tangents))
    fd = (native(*plus) - native(*minus)) / (2 * step)
    np.testing.assert_allclose(tangent, fd, rtol=4e-7, atol=4e-8)

    # A non-uniform pullback distinguishes AO and spatial derivative channels.
    cotangent = jnp.asarray(rng.uniform(-.5, .5, value.shape))
    _, pullback = jax.vjp(native, *primals)
    _, reference_pullback = jax.vjp(ref, *primals)
    for candidate, oracle in zip(pullback(cotangent), reference_pullback(cotangent)):
        np.testing.assert_allclose(candidate, oracle, rtol=3e-10, atol=3e-10)

    def hessian_action(fn):
        def loss(*args):
            return jnp.vdot(cotangent, jnp.sin(fn(*args)))
        grad = jax.grad(loss, argnums=tuple(range(len(primals))))
        return jax.jvp(grad, primals, tangents)[1]

    for candidate, oracle in zip(hessian_action(native), hessian_action(ref)):
        np.testing.assert_allclose(candidate, oracle, rtol=3e-9, atol=3e-9)


def test_float32_cartesian_reference_keeps_shell_grid_gradients():
    from gradscf.integrals.grids._native_ao import _shell_layout, evaluate_shell_ao

    basis, primals, reference, _ = _shell_fixture(dtype=jnp.float32)
    layout = _shell_layout(basis, spherical=True)

    def native(*args):
        return evaluate_shell_ao(*args, layout, deriv=1)

    tangents = tuple(jnp.full_like(x, .08) for x in primals)
    candidate = jax.jvp(jax.jit(native), primals, tangents)
    oracle = jax.jvp(lambda *args: reference(*args, deriv=1), primals, tangents)
    assert candidate[0].dtype == candidate[1].dtype == jnp.float32
    for value, expected in zip(candidate, oracle):
        np.testing.assert_allclose(value, expected, rtol=5e-6, atol=2e-6)


def test_shell_grid_dispatches_to_ffi_for_registered_platform():
    from gradscf.integrals._native import register_ao_grid
    from gradscf.integrals.grids._native_ao import _shell_layout, evaluate_shell_ao

    device = jax.devices()[0]
    target_platform = device.platform
    if target_platform == "gpu":
        target_platform = "rocm" if "rocm" in device.client.platform_version.lower() else "cuda"
    if target_platform not in register_ao_grid():
        pytest.skip(f"Native AO grid target is unavailable for {target_platform}")
    basis, inputs, _, _ = _shell_fixture(dtype=jnp.float64)
    layout = _shell_layout(basis, spherical=True)
    lowered = evaluate_shell_ao.lower(*inputs, layout, deriv=0)
    assert f"gradscf_ao_grid_{target_platform}_v1" in str(lowered.compiler_ir())


def test_restricted_gga_grid_response_uses_shell_values_and_spatial_gradients(monkeypatch):
    from gradscf.scf import rks

    basis, inputs, _, transform = _shell_fixture(dtype=jnp.float64)
    points = inputs[0]
    raw = AOGrid.from_basis(basis, points, jnp.linspace(.1, .2, len(points)),
                             block_size=3, ao_transform=transform, shell_projection=True)
    assert raw.shell_layout is not None
    baseline = replace(raw, shell_layout=None)
    density = jnp.eye(raw.nao) * .33 + .04
    cfg = rks.RKSConfig(xc_spec="pbe")

    def local_xc(*, rho, grad, weights, **kwargs):
        energy_density = .13 * rho**2 + .03 * jnp.sum(grad**2, axis=-1)
        return jnp.dot(weights, energy_density), .26 * rho, .06 * grad, jnp.zeros_like(rho)

    monkeypatch.setattr(rks, "_xc_energy_and_potential_on_grid", local_xc)

    def consume(grid, step):
        shifted = replace(grid, coords=grid.coords + step * jnp.array([.2, -.3, .1]),
                          coefficients=grid.coefficients * (1. + step * .2))
        return rks._restricted_xc_energy_and_matrix(
            density=density * (1. - step * .3), ao=None, ao_deriv1=None,
            weights=shifted.weights, cfg=cfg, xc_kind="GGA", grid_ao=shifted)

    evaluate = jax.jit(consume)
    actual = jax.jvp(lambda step: evaluate(raw, step), (.03,), (1.,))
    expected = jax.jvp(lambda step: evaluate(baseline, step), (.03,), (1.,))
    for candidate, oracle in zip(jax.tree_util.tree_leaves(actual),
                                 jax.tree_util.tree_leaves(expected)):
        np.testing.assert_allclose(candidate, oracle, rtol=5e-10, atol=5e-10)


def test_checkpointed_grid_second_response_preserves_ffi_jvp():
    """Nested AD of a streamed response must retain the native shell rule."""
    basis, inputs, _, transform = _shell_fixture(dtype=jnp.float64)
    coords = inputs[0]
    grid = AOGrid.from_basis(basis, coords, jnp.linspace(.1, .2, len(coords)),
                             block_size=3, ao_transform=transform, shell_projection=True)

    def response(provider):
        def energy(t):
            moving = replace(provider, coords=provider.coords + t*jnp.array([.2, -.1, .3]))

            def local(total, ao, deriv, lap, points, weights):
                rho = jnp.sum(ao**2 + .1*deriv[1]**2, axis=-1)
                return total + jnp.dot(weights, jnp.sin(rho))

            return moving.reduce(local, jnp.asarray(0.), deriv=1)

        first = lambda x: jax.jvp(energy, (x,), (1.,))[1]
        return tuple(jax.jvp(fn, (.01,), (1.,))[1] for fn in (first, jax.grad(energy)))

    actual = jax.jit(response)(grid)
    expected = jax.jit(response)(replace(grid, shell_layout=None))
    np.testing.assert_allclose(actual, expected, rtol=1.e-9, atol=1.e-10)
    np.testing.assert_allclose(actual[0], actual[1], rtol=1.e-9, atol=1.e-10)
