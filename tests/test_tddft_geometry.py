"""Nuclear response at a fixed TDHF anchor against displaced SCF solutions."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, scf
from gradscf_tools.tddft_response import TDDFTGeometry


def _hf(distance):
    mol = gto.M(atom=f"H 0 0 0; H 0 0 {distance}", unit="Bohr", basis="3-21g")
    mf = scf.RHF(mol, jk_backend="direct", direct_scf_tol=0., init_guess="hcore",
                 conv_tol=1.e-13, conv_tol_grad=1.e-10, conv_tol_density=1.e-11)
    mf.kernel()
    assert mf.converged
    return mf


def test_tdhf_relaxed_multistate_gradient_and_hessian():
    distance = 1.4
    model = TDDFTGeometry(_hf(distance))
    v = jnp.array([[0., 0., 0.], [0., 0., 1.]])
    values, grads = model.derivatives(np.eye(2))
    serial = model.derivatives(np.eye(2), batch_size=1)
    np.testing.assert_allclose(grads, serial[1], atol=2.e-10, rtol=0.)
    with pytest.raises(ValueError, match="batch_size"):
        model.derivatives(np.eye(2), batch_size=0)
    weights = np.array([.7, -.2])
    product = model.total_hessian_vector(weights, v)
    matrices = model.total_hessians(np.eye(2))
    assert matrices.shape == (2, 6, 6)
    reduced = model.total_hessians(np.eye(2), use_translation=True)
    np.testing.assert_allclose(matrices, reduced, rtol=0., atol=3.e-10)
    np.testing.assert_allclose(jnp.einsum("s,sij,j->i", weights, matrices, v.ravel()),
                               product.ravel(), rtol=0., atol=3.e-10)
    np.testing.assert_allclose(matrices.reshape(2, 6, 2, 3).sum(2), 0., atol=3.e-10)
    # A weighted loss needs only one transpose. Check it against the two
    # separate gaps plus the ground-state contribution.
    values2, pull = model.linearize(np.eye(2))
    cot = jnp.asarray([weights.sum(), *weights])
    np.testing.assert_allclose(values2, values, rtol=0., atol=2.e-13)
    np.testing.assert_allclose(pull(cot)[0], jnp.einsum("i,ijk->jk", cot, grads),
                               rtol=0., atol=2.e-10)

    def at(r):
        mf = _hf(r)
        return np.r_[mf.e_tot, TDDFTGeometry(mf).spectrum.values[:2]]

    h = .0004
    plus, minus = at(distance+h), at(distance-h)
    np.testing.assert_allclose(grads[:, 1, 2], (plus-minus)/(2*h), atol=2.e-7, rtol=0.)
    np.testing.assert_allclose(product[1, 2], cot @ ((plus-values)+(minus-values)) / h**2,
                               atol=3.e-6, rtol=0.)
    np.testing.assert_allclose(product.sum(axis=0), 0., atol=2.e-10)
    with pytest.raises(ValueError, match="direction"):
        model.total_hessian_vector(weights, v[0])


def test_bad_orbital_factor_fails_physical_residual_check():
    mf = _hf(1.4)
    with pytest.raises(ValueError, match="max_dense"):
        TDDFTGeometry(mf, max_dense=2)
    model = TDDFTGeometry(mf)
    # Probe only the potential slot, so a rejected solve returns its nonfinite
    # cotangent before it can reach a native geometry kernel.
    def density(t, factor):
        state, _ = model.model.solve_with_inputs(model.coordinates,
            potential=t * jnp.diag(jnp.arange(4.)), orbital_cholesky=factor)
        return state.density_matrix[0, 0, 0]

    derivative = jax.jit(jax.grad(density))
    assert np.isfinite(derivative(0., model._factor))
    assert not np.isfinite(derivative(0., 2 * model._factor))



def test_streamed_b3lyp_second_order_implicit_response_lowers():
    """A second differentiation through the SCF scan used to expose raw AO FFI."""
    from gradscf import dft
    from gradscf.dft.xc import MissingJAXXCError, load_jax_xc

    try:
        load_jax_xc()
    except MissingJAXXCError:
        pytest.skip("B3LYP requires jax_xc")

    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="3-21g")
    mf = dft.RKS(mol, xc="b3lyp", jk_backend="direct", direct_scf_tol=0.,
                 grids_level=0, grid_block_size=256, init_guess="hcore", conv_tol=1.e-12)
    mf.kernel()
    model = TDDFTGeometry(mf)
    direction = jnp.array([[0., 0., -.5], [0., 0., .5]])
    args = (model.coordinates, model.model.coefficients, model._factor,
            model._targets([[1.]]), direction)
    model._product.lower(*args)
    model._mixed_product.lower(*args, direction)
