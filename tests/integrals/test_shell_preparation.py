"""Keep shell templates local, aliases immutable, and repeated atoms independent."""
from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import integrals
from gradscf.data.molecule import parse_molecule_spec
from gradscf.integrals.basis import cartesian, library


@pytest.mark.parametrize("module", [cartesian, library])
def test_named_shell_data_loaded_once_per_element_and_binding(monkeypatch, module):
    spec = parse_molecule_spec("H 0 0 0; H 0 0 1; O 0 .3 .4")
    reader = module.load_basis_from_snapshot
    calls = []
    def observe(name, symbol):
        calls.append((name, symbol))
        return reader(name, symbol)
    monkeypatch.setattr(module, "load_basis_from_snapshot", observe)
    if module is library:
        _, params = library.prepare_basis(spec, "def2-svp")
        xyz = params.centers
    else:
        xyz = cartesian.basis_from_molecule_spec(spec, basis="def2-svp").shell_centers
    assert calls == [("def2-svp", "H"), ("def2-svp", "O")]
    assert len(np.unique(xyz, axis=0)) == 3


def test_repeated_shell_parameters_remain_independent_under_ad():
    top, p = integrals.prepare_basis("H 0 0 0; H .3 .1 .7", "sto-3g")
    plan = integrals.make_plan(top)
    from gradscf.integrals.backends.native.one_electron import one_electron

    def loss(coeff):
        q = replace(p, coefficients=coeff)
        return one_electron(plan, q, include_dipole=False)[2][0, 0]
    g = jax.jit(jax.grad(loss))(p.coefficients)
    assert float(jnp.linalg.norm(g[0])) > 1.e-6
    np.testing.assert_array_equal(g[1], 0.)


@pytest.mark.parametrize("separate, active", [(False, 3), (True, 3), (True, None)])
def test_grouped_normalization_matches_individual_shell_values_and_hvp(separate, active):
    from gradscf.integrals.basis.normalization import normalized_shell_coefficients
    top, p = integrals.prepare_basis("H 0 0 0; Li .3 .2 1.1",
        {"H": [[0, [1.4, .6, .1], [.52, .1, -.3]], [1, [.92, .6]]],
         "Li": [[0, [1.3, .2, .3], [.4, -.6, .7]], [4, [.74, .5]]]}, cart=False)
    plan = integrals.make_plan(top)

    count = len(top.primitive_counts) if active is None else active

    def packed(a, c):
        q = replace(p, exponents=a, coefficients=c)
        return plan.coefficient_data(q, active_shells=active, separate_exponents=separate)[2:]

    def reference(a, c):
        normalized = tuple(normalized_shell_coefficients(l, x, y)
                           for l, x, y in zip(top.angular_momenta, a, c))
        fixed = tuple(jnp.zeros_like(z) for z in normalized[:count]) + normalized[count:]
        alpha = tuple(jnp.ones_like(z) for z in a[:count]) + a[count:] if separate else a
        env = plan._pack(replace(p, exponents=alpha, coefficients=c), fixed)[2]
        cs = jnp.concatenate([z.T.ravel() for z in normalized[:count]])
        return (env, cs, jnp.concatenate(a[:count])) if separate else (env, cs)

    ab = p.exponents, p.coefficients
    direction = jax.tree.map(lambda x: .05*jnp.cos(1+jnp.arange(x.size).reshape(x.shape)), ab)
    def run(fn):
        def loss(*values):
            data = fn(*values)
            return sum(jnp.sin(x).sum() for x in data), data
        return jax.jit(lambda vals: jax.jvp(jax.value_and_grad(loss, (0,1), has_aux=True),
                                           vals, direction))(ab)
    for actual, expected in zip(jax.tree.leaves(run(packed)), jax.tree.leaves(run(reference))):
        np.testing.assert_allclose(actual, expected, atol=1.e-11, rtol=1.e-10)


def test_split_keeps_input_precision_and_constant_placeholders():
    top, p = integrals.prepare_basis("H 0 0 0; H 0 0 .7", "sto-3g")
    params = jax.tree.map(lambda a: a.astype(jnp.float32), p)
    plan = integrals.make_plan(top)
    _, _, env, coeff, alpha = plan.coefficient_data(params, separate_exponents=True)
    assert env.dtype == jnp.float64
    assert coeff.dtype == alpha.dtype == jnp.float32
    for shell in plan.bas:
        _, _, n, k, _, i, j, _ = shell
        np.testing.assert_array_equal(env[i:i+n], 1.)
        np.testing.assert_array_equal(env[j:j+n*k], 0.)


def test_shared_direct_inputs_match_both_bindings_and_independent_tangents():
    from gradscf.integrals.backends.native.packing import direct_and_one_electron

    top, p = integrals.prepare_basis("H 0 0 0; H .3 .1 .7; O -.2 0 .1", "def2-svp")
    plan = integrals.make_plan(top)
    separate = lambda q: (plan._direct_inputs(q), plan.pack(q)[2])
    combined = lambda q: direct_and_one_electron(plan, q)
    u = jax.tree.map(jnp.zeros_like, p)
    u = replace(u, coefficients=(jnp.ones_like(p.coefficients[0]), *u.coefficients[1:]),
                centers=jnp.ones_like(u.centers))
    for fn in (lambda f: f(p), lambda f: jax.jvp(f, (p,), (u,))):
        expected = jax.tree.leaves(fn(separate))
        actual = jax.tree.leaves(fn(combined))
        for a, b in zip(expected, actual, strict=True):
            np.testing.assert_allclose(a, b, atol=1.e-12, rtol=1.e-12)
