"""Device ECP angular projection, Gaussian moments and geometry response in FP64."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf.integrals.backends.native.ecp import device_ecp
from gradscf.integrals.basis.ecp import AtomicECP


def _problem(cart, high=True):
    basis = {'Li': [[0, [1.2, .3], [.3, .7]], [1, [.27, 1.]]], 'H': [[2, [.8, 1.]]]}
    if high:
        basis['Li'].append([3, [.56, 1.]])
        basis['H'].append([4, [.6, 1.]])
    atom = "Li .2 -.3 0; H .4 .01 1.3"
    top, p = integrals.prepare_basis(atom, basis, unit="Bohr", cart=cart)
    return integrals.make_plan(replace(top, nuclear_charges=(1, 1))), p, atom, basis


def _potential(plan, p, ecps):
    if jax.devices()[0].platform == "gpu":
        return plan.evaluate("ecp", p, ecps=ecps, integral_device="gpu")
    return device_ecp(plan, p, ecps)


def _resident(fn, arg):
    target = jax.devices()[0]
    arg = jax.device_put(arg, target)
    program = jax.jit(fn).lower(arg)
    text = program.as_text().lower()
    assert "callback" not in text and "gradscf_ecp_cpu" not in text
    result = program.compile()(arg)
    assert all(x.device == target for x in jax.tree.leaves(result))
    return result


@pytest.mark.parametrize("cart", [True, False])
@pytest.mark.parametrize("terms", [
    ((-1, 2, .7, 1.2), (-1, 4, .4, -.6), (-1, 6, 1.3, .8)),
    tuple((l, n, .7, .2) for l in range(5) for n in range(7)),
], ids=["local", "projectors"])
def test_spdfg_ecp_matches_pyscf(cart, terms):
    gto = pytest.importorskip("pyscf.gto")
    plan, p, atom, basis = _problem(cart)
    ecp = AtomicECP(2, terms)
    mol = gto.M(atom=atom, unit="Bohr", basis=basis, ecp={"Li": ecp.as_raw()},
                cart=cart, verbose=0)
    ref = mol.intor("ECPscalar")
    result = _resident(lambda q: _potential(plan, q, (ecp, None)), p)
    np.testing.assert_allclose(result, ref, atol=2.e-9, rtol=1.e-10)
    np.testing.assert_allclose(result, result.T, atol=2.e-12, rtol=0.)


@pytest.mark.parametrize("symbol", ["C", "F", "Cl", "Br", "I", "Xe"])
def test_qvszp_nonlocal_matches_libcint(symbol):
    from gradscf.model.nnao import prepare_grimme_basis

    with jax.default_device(jax.devices("cpu")[0]):
        b = prepare_grimme_basis(f"{symbol} .1 .2 .3; H .2 .3 1.4", cart=False)
        plan = integrals.make_plan(b.topology)
        p = b.bind(b.reference_outputs())
        ref = plan.evaluate('ecp', p, ecps=b.ecps)
    result = _resident(lambda q: _potential(plan, q, b.ecps), p)
    np.testing.assert_allclose(result, ref, atol=2.e-9, rtol=1.e-10)


def test_device_ecp_independent_centers_and_primitive_response():
    plan, p, _, _ = _problem(False, high=False)
    ecps = (AtomicECP(2, ((-1, 2, .7, .6), (0, 2, 1., .7), (1, 2, .2, -1.2))), None)
    u = jax.tree.map(lambda y: .038*jnp.cos(2.+jnp.arange(y.size)).reshape(y.shape), p)

    def loss(q):
        return jnp.sum(jnp.sin(_potential(plan, q, ecps)))

    (value, grad), (slope, hvp) = _resident(
        lambda x: jax.jvp(jax.value_and_grad(loss), (x[0],), (x[1],)), (p, u))

    def dot(gradient):
        return sum(np.vdot(x, y) for x, y in zip(jax.tree.leaves(gradient), jax.tree.leaves(u)))

    with jax.default_device(jax.devices("cpu")[0]):
        p0, u0 = jax.device_put((p, u), jax.devices("cpu")[0])
        def ref(t):
            q = jax.tree.map(lambda x, y: x+t*y, p0, u0)
            return float(jnp.sum(jnp.sin(plan.evaluate('ecp', q, ecps=ecps))))
        h = 2.e-3
        m, v, a = ref(-h), ref(0.), ref(h)
    np.testing.assert_allclose(value, v, atol=2.e-9)
    np.testing.assert_allclose(slope, dot(grad), atol=2.e-10, rtol=0.)
    np.testing.assert_allclose(slope, (a-m)/(2*h), atol=2.e-7, rtol=0.)
    np.testing.assert_allclose(dot(hvp), (a+m-2*v)/h**2, atol=2.e-6, rtol=0.)


def test_device_ecp_limits():
    plan, p, _, _ = _problem(True, high=False)
    ecps = (AtomicECP(2, ((-1, 1, 1., .5),)), None)
    with pytest.raises(NotImplementedError, match="radial powers"):
        device_ecp(plan, p, ecps)
    with pytest.raises(ValueError, match="integral_device"):
        plan.evaluate('ecp', p, ecps=ecps, integral_device="bogus")
    with jax.default_device(jax.devices("cpu")[0]):
        with pytest.raises(NotImplementedError, match="cuda|CUDA"):
            jax.jit(lambda q: plan.evaluate("ecp", q, ecps=(None, None),
                                             integral_device="gpu")).lower(
                jax.device_put(p, jax.devices("cpu")[0]))



def test_identical_ecp_sites_and_unresolved_radial_peak():
    top, p = integrals.prepare_basis("H 0 0 0; H 0 0 1.1", [[0, [.29, .6], [.47, .2]]], unit="Bohr")
    plan = integrals.make_plan(top)
    ecp = AtomicECP(0, ((0, 2, .4, 1.),))
    with jax.default_device(jax.devices("cpu")[0]):
        ref = plan.evaluate("ecp", jax.device_put(p, jax.devices("cpu")[0]), ecps=(ecp, ecp))
    result = _resident(lambda x: _potential(plan, x, (ecp, ecp)), p)
    np.testing.assert_allclose(result, ref, atol=2.e-9, rtol=1.e-10)
    # Each displaced radial Gaussian is narrower than the fine grid can resolve.
    sharp = replace(p, exponents=(p.exponents[0], 1.e8*p.exponents[1]))
    failed = _resident(lambda x: _potential(plan, x, (ecp, None)), sharp)
    assert np.isnan(np.asarray(failed)).all()


@pytest.mark.parametrize("distance", [4., 5., 6.])
def test_suppressed_tight_off_center_primitives(distance):
    # The tight carbon shells lie between fine radial nodes, but their
    # overlap with the displaced Li projector is negligible.
    top, p = integrals.prepare_basis(f"Li 0 0 0; C 0 0 {distance}",
        {"Li": [[0, [.8, 1.]]], "C": "def2-tzvp"}, unit="Bohr", cart=False)
    plan = integrals.make_plan(replace(top, nuclear_charges=(1, 6)))
    ecps = (AtomicECP(2, ((0, 2, 2.4, 1.),)), None)
    with jax.default_device(jax.devices("cpu")[0]):
        ref = plan.evaluate("ecp", jax.device_put(p, jax.devices("cpu")[0]), ecps=ecps)
    actual = _resident(lambda x: _potential(plan, x, ecps), p)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, ref, atol=2.e-9, rtol=1.e-10)


def test_cpu_ecp_keeps_its_explicit_route_under_gpu_jit():
    plan, p, _, _ = _problem(False, high=False)
    potential = (AtomicECP(2, ((0, 2, .4, .7),)), None)
    cpu, target = jax.devices("cpu")[0], jax.devices()[0]
    with jax.default_device(cpu):
        expected = plan.evaluate("ecp", jax.device_put(p, cpu), ecps=potential)
    with jax.default_device(target):
        arg = jax.device_put(p, target)
        for mode in ("auto", "cpu"):
            program = jax.jit(lambda x: plan.evaluate(
                "ecp", x, ecps=potential, integral_device=mode)).lower(arg)
            assert ("callback" in program.as_text().lower()) == (target.platform == "gpu")
            result = program.compile()(arg)
            assert result.device == target
            np.testing.assert_allclose(result, expected, atol=1e-12, rtol=1e-12)
