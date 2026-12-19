"""Moving four-center and independent auxiliary-basis GW/BSE, CPU FP64."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, gto, gw, scf
from gradscf_tools import gw_response as response


@pytest.fixture(scope="module")
def reference():
    mol = gto.M(atom="H 0 0 -.7; H 0 0 .7", basis="sto-3g", unit="Bohr")
    return scf.RHF(mol, conv_tol=1.e-12, conv_tol_grad=1.e-10).run()


@pytest.mark.parametrize("method", ["g0w0", "evgw0", "evgw", "qsgw"])
def test_conventional_geometry_avoids_pair_root_and_full_mo_transform(reference, method, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected factorization or repeated full MO transform")
    monkeypatch.setattr(response, "geometry_factors", forbidden)
    monkeypatch.setattr(response, "_mo_factors", forbidden)
    model = response.MolecularGW(reference, method=method, nw=24, eta=.001)
    config = bse.BSEConfig(nroots=1, tda=False, solver="dense")
    def values(r):
        q, x, op, space = model.optical(r, config=config)
        return q.converged, x.converged, x.excitation_energies, bse.oscillator_strengths(x, op, space)
    ok, converged, omega, f = jax.jit(values)(model.coordinates)
    assert ok and converged.all() and jnp.isfinite(omega).all() and jnp.isfinite(f).all()


@pytest.mark.parametrize("method", ["g0w0", "evgw0", "evgw"])
def test_post_scf_ri_geometry_moves_both_bases_and_shares_vertices(reference, method, monkeypatch):
    aux = "def2-universal-jkfit"
    independent = gw.GW(reference, method=method, nw=24, eta=.001, max_cycle=100,
                        conv_tol=1.e-10, damp=.3).density_fit(aux).run()
    assert independent.converged
    model = response.MolecularGW(reference, method=method, auxbasis=aux, nw=24, eta=.001)
    def forbidden(*a, **kw):
        raise AssertionError("The selected RI frame already contains every MO pair")
    monkeypatch.setattr(response, "_mo_factors", forbidden)
    config = bse.BSEConfig(nroots=1, tda=False, solver="dense")
    def values(r):
        q, x, op, space = model.optical(r, config=config)
        strength = bse.oscillator_strengths(x, op, space)
        return jnp.concatenate([q.mo_energy, x.excitation_energies, strength])

    position = model.coordinates
    evaluate = jax.jit(values)
    vector = jnp.array([[0., 0., -.5], [0., 0., .5]])
    primal = evaluate(position)
    np.testing.assert_allclose(primal[:2], independent.mo_energy, atol=2.e-8, rtol=0.)
    assert jnp.isfinite(primal).all()
    if method == "g0w0":
        tangent = jax.jit(lambda r: jax.jvp(values, (r,), (vector,))[1])(position)
        step = 1.e-4
        fd = (evaluate(position+step*vector)-evaluate(position-step*vector))/(2*step)
        np.testing.assert_allclose(tangent, fd, rtol=2.e-5, atol=2.e-7)
        w = jnp.array([.1, .2, -.5, 1.])
        reverse = jax.jit(jax.grad(lambda r: w @ values(r)))(position)
        np.testing.assert_allclose(w @ tangent, jnp.vdot(reverse, vector), atol=2.e-9, rtol=2.e-7)
        np.testing.assert_allclose(reverse.sum(0), 0., atol=1.e-9)


def test_pair_buffer_is_bounded_and_only_applies_to_small_cpu_sources():
    from types import SimpleNamespace
    from gradscf_tools._gw_geometry import geometry_source
    direct = SimpleNamespace(nao=7, integral_device="auto",
                             response_eri_pair_matrix=lambda: "packed")
    def select(available=128 << 20):
        return geometry_source({"direct_basis": direct}, cache_small=True, available=available)
    assert select() == {"eri_pair_matrix": "packed"}
    assert select(1024) == {"direct_basis": direct}
    direct.integral_device = "gpu"
    assert select() == {"direct_basis": direct}
    direct.nao, direct.integral_device = 80, "cpu"
    assert select() == {"direct_basis": direct}
