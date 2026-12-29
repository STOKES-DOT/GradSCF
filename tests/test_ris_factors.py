"""Native response-only RIS factors, physical AO-pair products and geometry AD."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.data.molecule import parse_molecule_spec
from gradscf.integrals.basis.auxiliary import _minimal_ris_auxbasis
from gradscf.tddft.response_options import ResponseKernelOptions
from gradscf.tdscf._ris_factors import build_ris_factors


ATOM = "O 0 0 0; H 0 .7 .65; H 0 -.7 .65"
CAM = (.33, .65, .19)


def _build(spec, *, j="sp", k="s", exclude=False, rsh=None, cart=False, device="cpu",
           exchange=True, basis="sto-3g", max_memory=64.):
    options = ResponseKernelOptions(two_electron_mode="risp", ris_j_fit=j, ris_k_fit=k,
                                    ris_exclude_hydrogen=exclude, max_memory=max_memory)
    return build_ris_factors(spec, basis, cart=cart, options=options, integral_device=device,
                             include_exchange=exchange, rsh=rsh)


def test_ris_and_risp_layout_reuse_and_hydrogen_options():
    spec = parse_molecule_spec(ATOM)
    j, k = _build(spec, j="s")
    assert j is k and j.shape == (3, 28)
    sp, k = _build(spec)
    assert sp.shape == (6, 28) and k.shape == (3, 28)
    np.testing.assert_allclose(k, j, atol=1.e-12, rtol=0.)
    sp, k = _build(spec, exclude=True)
    assert sp.shape == (4, 28) and k.shape == (1, 28)
    assert _build(spec, exchange=False)[1] is None
    assert _build(parse_molecule_spec("H 0 0 0; H 0 0 1."))[0].shape == (2, 3)
    with pytest.raises(ValueError, match="hydrogen"):
        _build(parse_molecule_spec("H 0 0 0; H 0 0 1."), exclude=True)
    with pytest.raises(ValueError, match="memory"):
        _build(spec, max_memory=1.e-5)
    with pytest.raises(ValueError, match="theta"):
        _minimal_ris_auxbasis(spec.symbols, theta=np.nan, fitting_basis="sp")


@pytest.mark.parametrize("cart,rsh,same", [
    (False, CAM, False), (True, (.11, 0., .25), True), (False, (.4, 1., 0.), True)])
def test_j_and_mixed_k_match_independent_pyscf_metric_solves(cart, rsh, same):
    pytest.importorskip("pyscf")
    from pyscf import df, gto

    # Rebuild the reference shells independently of the GradSCF keys and units.
    params = dict(atom=ATOM, cart=cart, verbose=0)
    mol = gto.M(basis="6-31g(d)", **params)
    def table(p, omega):
        exp = lambda radius: .2 / (radius * 1.8897259885789)**2
        basis = {"O": [[l, [exp(.4652), 1.]] for l in range(1 + int(p))],
                 "H": [[0, [exp(.5292), 1.]]]}
        aux = gto.M(basis=basis, **params)
        with mol.with_range_coulomb(omega), aux.with_range_coulomb(omega):
            return aux.intor("int2c2e"), df.incore.aux_e2(mol, aux, aosym="s2ij").T

    def fitted(metric, raw):
        return raw.T @ np.linalg.solve(metric, raw)

    omega, lr, sr = rsh
    v, bd = table(False, 0.)
    w, bl = table(False, omega)
    ref = fitted(sr*v + (lr-sr)*w, sr*bd + (lr-sr)*bl)
    j, k = _build(parse_molecule_spec(ATOM), j="s" if same else "sp", basis="6-31g(d)",
                  rsh=rsh, cart=cart)
    np.testing.assert_allclose(j.T @ j, fitted(*table(not same, 0.)), atol=3.e-10, rtol=2.e-10)
    np.testing.assert_allclose(k.T @ k, ref, atol=3.e-10, rtol=2.e-10)
    if sr and lr:
        assert np.max(abs(ref - (sr*fitted(v, bd) + (lr-sr)*fitted(w, bl)))) > 1.e-5


@pytest.mark.parametrize("rsh", [None, CAM])
def test_tied_ao_and_auxiliary_geometry_jvp_vjp_hvp(rsh):
    spec = parse_molecule_spec(ATOM)
    xyz = jnp.asarray(spec.coords_bohr)
    direction = jnp.sin(jnp.arange(9.)).reshape(xyz.shape)

    def objective(q):
        j, k = _build(replace(spec, coords_bohr=q), rsh=rsh, device="auto")
        return jnp.sum((j.T @ j)**2) + .4*jnp.sum((k.T @ k)**2)

    grad = jax.jit(jax.grad(objective))
    g, hv = jax.jvp(grad, (xyz,), (direction,))
    _, tangent = jax.jvp(jax.jit(objective), (xyz,), (direction,))
    h = 1.e-4
    plus, minus = xyz+h*direction, xyz-h*direction
    np.testing.assert_allclose(jnp.sum(g, axis=0), 0., atol=1.e-10)
    np.testing.assert_allclose(tangent, jnp.sum(g*direction), atol=1.e-10)
    np.testing.assert_allclose(tangent, (objective(plus)-objective(minus))/(2*h),
                               atol=5.e-8, rtol=2.e-7)
    np.testing.assert_allclose(hv, (grad(plus)-grad(minus))/(2*h), atol=2.e-7, rtol=2.e-6)


def test_strict_route_and_shared_raw_coulomb_table(monkeypatch):
    from gradscf.integrals.molecular.density_fitting import AuxiliaryPlan
    from gradscf.tdscf._ris_factors import _fit

    original = AuxiliaryPlan.evaluate_geometry
    calls = []

    def observe(plan, *args):
        calls.append((plan.integral_device, plan.omega))
        return original(plan, *args)

    monkeypatch.setattr(AuxiliaryPlan, "evaluate_geometry", observe)
    # Count operator traces, including when an earlier test compiled this fit.
    _fit.clear_cache()
    spec = parse_molecule_spec(ATOM)
    _build(spec, j="s", rsh=CAM)
    assert calls == [("cpu", 0.), ("cpu", CAM[0])]
    calls.clear()
    _build(spec, exchange=False)
    assert calls == [("cpu", 0.)]
    with pytest.raises(ValueError, match="integral_device"):
        _build(spec, device="unsupported")
    with pytest.raises(ValueError, match="range-separated"):
        _build(spec, exchange=False, rsh=CAM)


def test_strict_cuda_tied_geometry_matches_cpu():
    from gradscf.integrals.backends.native.density_fitting import cuda_ri_range_available

    if not cuda_ri_range_available() or jax.default_backend() != "gpu":
        pytest.skip("Requires the range-aware CUDA RI extension and a visible GPU")
    spec = parse_molecule_spec(ATOM)

    def run(device):
        def observable(q):
            j, k = _build(replace(spec, coords_bohr=q), rsh=CAM, device=device.platform)
            return jnp.sum((j.T @ j)**2) + .4*jnp.sum((k.T @ k)**2)
        with jax.default_device(device):
            return jax.jit(jax.value_and_grad(observable))(jax.device_put(spec.coords_bohr, device))

    expected = run(jax.devices("cpu")[0])
    actual = run(jax.devices("gpu")[0])
    for x, y in zip(actual, expected):
        np.testing.assert_allclose(x, y, rtol=1.e-8, atol=2.e-9)
