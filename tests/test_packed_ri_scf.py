"""FP64 RI J/K with packed resident factors, including tiled transposes."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf.integrals.molecular import density_fitting, jk
from gradscf.scf.rks import _df_jk_with_orbital_hint
from gradscf.scf.uks import _spin_jk_matrices


def _problem():
    rng = np.random.default_rng(123)
    n, q = 5, 131  # three balanced auxiliary tiles with a nondivisible tail
    p = jnp.asarray(rng.normal(scale=.03, size=(q, n*(n+1)//2)))
    c = jnp.asarray(np.linalg.qr(rng.normal(size=(n, n)))[0])
    occ = jnp.asarray([[1., 1., 0., 0., 0.], [1., 0., 0., 0., 0.]])
    dm = (c * occ[:, None, :]) @ c.T
    return p, c, occ, dm


def _check(got, ref):
    assert jax.tree.structure(got) == jax.tree.structure(ref)
    for x, y in zip(jax.tree.leaves(got), jax.tree.leaves(ref)):
        assert x.dtype == y.dtype
        np.testing.assert_allclose(x, y, rtol=3.e-11, atol=1.e-12)


def test_packed_df_real_orbital_and_complex_transition_tiling(monkeypatch):
    p, c, occ, dm = _problem()
    full = density_fitting.unpack_factors(p, len(c))
    transition = dm[0] + 1j*c
    def eval_jk(b):
        return (jk.build_jk_from_df(b, transition, symmetrize=False),
                jk.build_jk_from_df_orbitals(b, dm[0], c, occ[0], nocc=2),
                jk.build_j_from_df(b, transition))
    expected = eval_jk(full)
    sizes = []
    original = density_fitting.unpack_factors
    def track(panel, n):
        sizes.append(len(panel))
        return original(panel, n)
    monkeypatch.setattr(density_fitting, 'unpack_factors', track)
    _check(jax.jit(eval_jk)(p), expected)
    assert sizes and max(sizes) <= 64
    with pytest.raises(ValueError, match="Packed DF"):
        jk.build_jk_from_df(p[:, :-1], dm[0])


@pytest.mark.parametrize("unrestricted", [False, True])
def test_packed_df_density_and_factor_response(unrestricted):
    p, c, occ, dm = _problem()
    def action(b, d):
        if unrestricted:
            return _spin_jk_matrices(None, *d, df_factors=b, mo_coeff_a=c, mo_coeff_b=c,
                                     mo_occ_a=occ[0], mo_occ_b=occ[1], nocc_a=2, nocc_b=1)
        return _df_jk_with_orbital_hint(b, d[0], c, occ[0], 2)

    def check(f):
        def loss(b, d):
            return sum(jnp.vdot(c, m) for m in f(b, d))
        def evaluate(b, d):
            return f(b, d), jax.grad(loss, (0, 1))(b, d)
        return jax.jit(lambda b, d: jax.jvp(evaluate, (b, d), (jnp.sin(b), jnp.cos(d))))(p, dm)
    ref = lambda b, d: action(density_fitting.unpack_factors(b, len(c)), d)
    _check(check(action), check(ref))
    # Inconsistent hints must leave the density-defined exchange untouched.
    _check(action(p, dm*.9), ref(p, dm*.9))


def test_packed_df_planner_bounds_projected_and_unpacked_tiles():
    n = 1200
    estimate = jk.packed_df_workspace_bytes(n, 4000)
    assert estimate >= (n*n*2 + n*(n+1)//2)*8
    assert estimate < 64*n*n*8
    assert estimate == jk.packed_df_workspace_bytes(n, 8000)
    assert jk.packed_df_workspace_bytes(n, 4000, with_k=False) < 64*n*n*8


def test_host_tiles_keep_density_response_and_release_numerical_cache():
    import gc
    from weakref import ref
    from gradscf.integrals.molecular.host_ri import HostRIFactors

    p, c, occ, dm = _problem()
    table = np.asarray(p).copy()
    host = HostRIFactors(table, len(c))
    table.fill(0.)
    assert not host.packed.flags.writeable and not jax.tree.leaves(host)
    with pytest.raises(TypeError, match="tiled reads"):
        jnp.asarray(host)
    with pytest.raises(NotImplementedError, match="fixed factors"):
        jax.jit(lambda factors: HostRIFactors(factors, len(c)))(p)

    @jax.jit
    def response(b, d):
        def objective(d):
            j, k = _df_jk_with_orbital_hint(b, d, c, occ[0], 2)
            return jnp.sum(j*j + k*k)
        return jax.jvp(jax.value_and_grad(objective), (d,), (jnp.cos(d),))

    _check(response(host, dm[0]), response(p, dm[0]))
    _check(jk.build_j_from_df(host, dm[0]), jk.build_j_from_df(p, dm[0]))
    other = HostRIFactors(np.asarray(p)*.3, len(c))
    _check(response(other, dm[0]), response(.3*p, dm[0]))
    pending = ref(host)
    del host
    gc.collect()
    assert pending() is None, "Compiled executables must not hold a fixed host RI table"


@pytest.mark.parametrize("unrestricted", [False, True])
def test_packed_and_host_scf_match_dense_factors(unrestricted):
    from gradscf.integrals.molecular.host_ri import HostRIFactors
    from gradscf.scf import rks, uks

    p, coeff, _, _ = _problem()
    n = len(coeff)
    p = .1*p
    cfg = uks.UKSConfig if unrestricted else rks.RKSConfig
    inputs = dict(overlap=jnp.eye(n), hcore=jnp.diag(jnp.arange(n, dtype=p.dtype)),
                  eri=None, nuclear_repulsion=0., ao=jnp.zeros((0, n)), ao_deriv1=jnp.zeros((4, 0, n)),
                  grid_weights=jnp.zeros(0), config=cfg(xc_spec='hf', jk_backend='df'))
    if unrestricted:
        inputs.update(eri=jnp.zeros((0,)*4), nalpha=2, nbeta=1)
        run = uks.run_uks_from_integrals
    else:
        inputs.update(nelectron=4)
        run = rks.run_rks_from_integrals
    ref = run(**inputs, df_factors=density_fitting.unpack_factors(p, n))
    assert ref.converged
    for factors in (p, HostRIFactors(np.asarray(p), n)):
        result = run(**inputs, df_factors=factors)
        assert result.converged
        np.testing.assert_allclose(result.total_energy, ref.total_energy, rtol=0., atol=1.e-11)


def test_packed_rhf_stability_matches_dense_mo_curvature():
    from gradscf.scf.stability import _df_rhf_orbital_curvature
    p, c, _, _ = _problem()
    def compute(b):
        gradient, apply = _df_rhf_orbital_curvature(jnp.eye(len(c)), b, c, 2)
        return gradient, jax.vmap(apply)(jnp.eye(6))
    _check(jax.jit(compute)(p), compute(density_fitting.unpack_factors(p, len(c))))


@pytest.mark.parametrize("exchange", ["same", "distinct", "none"])
def test_packed_tddft_response_both_mo_orientations(exchange):
    from gradscf.tddft.lowrank_response import build_restricted_lowrank_mo_response_action
    p, c, _, _ = _problem()
    x = jnp.arange(12., dtype=c.dtype).reshape(2, 2, 3)
    def run(factors):
        k = factors if exchange == "same" else factors[::2] if exchange == "distinct" else None
        action = build_restricted_lowrank_mo_response_action(
            factors, k, c[:, :2], c[:, 2:], .2, include_exchange=k is not None, dtype=c.dtype)
        return tuple(action(x, bottom_density=i, bottom_projection=j)
                     for i in (False, True) for j in (False, True))
    _check(jax.jit(run)(p), run(density_fitting.unpack_factors(p, len(c))))


def test_packed_tddft_ao_transition_exchange_and_coulomb():
    from gradscf.tddft.response import _jk_from_df_factors, _j_from_df_factors
    p, c, _, d = _problem()
    transition = d + c  # nonsymmetric
    for build in (_jk_from_df_factors, _j_from_df_factors):
        _check(jax.jit(build)(p, transition),
               build(density_fitting.unpack_factors(p, len(c)), transition))


def test_host_ri_implicit_rhf_density_response_vs_reconverged_fd():
    from gradscf.integrals.molecular.host_ri import HostRIFactors
    from gradscf.scf.core import _restricted_density_from_fock
    from gradscf.solvers.nonlinear import ImplicitFixedPointConfig, implicit_fixed_point_solution

    p = np.random.default_rng(791).normal(scale=.009, size=(131, 3))
    host = HostRIFactors(p, 2)
    full = density_fitting.unpack_factors(p, 2)
    h = jnp.array([[-.8, .19], [.19, .55]])

    def step(d, params):
        core, b = params
        j, k = jk.build_jk_from_df(b, d)
        return _restricted_density_from_fock(core + j - .5*k, jnp.eye(2), 1)

    def solve(t, b, *, attach=False):
        params = h.at[1, 1].add(t), b
        dm = jax.lax.fori_loop(0, 12, lambda i, d: step(d, params), jnp.diag(jnp.array([2., 0.])))
        valid = jnp.linalg.norm(step(dm, params) - dm) < 1.e-11
        if attach:
            dm = implicit_fixed_point_solution(
                params, solution=dm, fixed_point=step, converged=valid, require_converged=True,
                config=ImplicitFixedPointConfig(tolerance=1.e-10, max_iter=20, restart=4))
        return jnp.where(valid, dm[1, 0], jnp.nan)

    observable = lambda t: solve(t, host, attach=True)
    (value, slope), (_, curvature) = jax.jit(
        lambda t: jax.jvp(jax.value_and_grad(observable), (t,), (1.,)))(0.)
    delta = 2.e-4
    minus, zero, plus = [solve(t, full) for t in (-delta, 0., delta)]
    assert np.isfinite([value, slope, curvature, minus, zero, plus]).all()
    np.testing.assert_allclose(value, zero, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(slope, (plus-minus)/(2*delta), atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(curvature, (plus+minus-2*zero)/delta**2, atol=1.e-7, rtol=0.)


def test_dense_exchange_tiled_fallback_matches_values_and_response(monkeypatch):
    # Force the CUDA branch on CPU so its transposes also run in CPU-only CI.
    p, c, _, dm = _problem()
    b = density_fitting.unpack_factors(p[:17], len(c))
    d = dm[0] + .13*c
    monkeypatch.setattr(jk, "_DF_TILE_BYTES", 5*d.nbytes)
    monkeypatch.setattr(jax.lax, "platform_dependent",
                        lambda *xs, cuda, default: cuda(*xs))

    def reference(factors, density):
        return jnp.einsum("Qpr,rs,Qqs->pq", factors, density, factors)

    def evaluate(apply):
        def loss(factors, density):
            k = apply(factors, density)
            return jnp.sin(k).sum(), k

        return jax.jit(lambda x, y: jax.jvp(
            jax.value_and_grad(loss, (0, 1), has_aux=True),
            (x, y), (jnp.cos(x), jnp.sin(y))))(b, d)

    _check(evaluate(jk._density_exchange), evaluate(reference))
    _check(jk._density_exchange(b, d+1j*c), reference(b, d+1j*c))


def test_packed_exchange_budget_distinguishes_host_and_resident():
    from gradscf.scf import ExecutionPlan
    from gradscf.scf.inputs.grid import scf_operator_workspace_bytes

    n, q = 576, 2712
    stream = jk.packed_df_workspace_bytes(n, q, host=True)
    resident = jk.packed_df_workspace_bytes(n, q)
    assert stream < resident
    assert jk._packed_df_layout(n, q, 8, True, host=True)[0] == 10
    assert jk._packed_df_layout(n, q, 8, True)[0] == 40
    costs = ExecutionPlan("hybrid").ri_costs(n, q)
    assert costs["packed"] == q*n*(n+1)//2*8 + resident
    assert costs["host"] == stream
    # Check the grid planner without allocating the giant packed table.
    from types import SimpleNamespace
    factors = SimpleNamespace(shape=(q, n*(n+1)//2), dtype=np.float64)
    assert scf_operator_workspace_bytes(df_factors=factors, with_k=True) == resident
