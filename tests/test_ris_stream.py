"""Full-metric RIS with bounded three-center panels."""
from dataclasses import replace
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import dft, gto, tdscf
from gradscf.data.molecule import parse_molecule_spec
from gradscf.integrals.molecular.density_fitting import AuxiliaryPlan
from gradscf.tddft._ris_stream import StreamedFit
from gradscf.tddft.lowrank_response import build_restricted_lowrank_mo_response_action
from gradscf.tddft.response_options import ResponseKernelOptions
from gradscf.tdscf._ris_factors import build_ris_factors

ATOM = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'
CAM = (.33, .65, .19)


def _fit(spec, mode, store, rsh, chunk=2, exchange=True, **kwargs):
    options = ResponseKernelOptions(two_electron_mode=mode, ris_storage=store,
                                    ris_aux_chunk_size=chunk, **kwargs)
    return build_ris_factors(spec, 'sto-3g', cart=False, options=options,
                             integral_device="auto", include_exchange=exchange, rsh=rsh)


@pytest.mark.parametrize("mode,rsh,exchange,window", [
    ("ris", None, True, None), ("risp", CAM, True, (3, 1)),
    ("risp", None, False, None), ("ris", (.4, 1., 0.), True, None)])
def test_streamed_actions_and_live_derivatives(mode, rsh, exchange, window):
    spec = parse_molecule_spec(ATOM)
    rng = np.random.default_rng(59)
    c = jnp.asarray(np.linalg.qr(rng.normal(size=(7,7)))[0])
    q = jnp.asarray(spec.coords_bohr)
    x, y = jnp.asarray(rng.normal(size=(2, 2, 5, 2)))
    inputs = (q,c,x,y)
    direction = tuple(jnp.asarray(rng.normal(size=v.shape)) for v in inputs)

    def run(storage):
        def products(q, c, x, y):
            j, k = _fit(replace(spec,coords_bohr=q), mode, storage, rsh, exchange=exchange)
            act = build_restricted_lowrank_mo_response_action(
                j, k, c[:,:5], c[:,5:], 1. if rsh else .25,
                dtype=q.dtype, include_exchange=exchange, exchange_window=window)
            a = act(x, bottom_density=False, bottom_projection=False)
            b = act(y, bottom_density=True, bottom_projection=False)
            h1,h2 = act.pair(x,y)
            return jnp.stack((a,b,h1,h2))

        def loss(*args):
            return jnp.sin(products(*args)).sum()

        def check(inputs, direction):
            value, jvp = jax.jvp(products, inputs, direction)
            grad = jax.grad(loss, argnums=(0,1,2,3))(*inputs)
            return value, jvp, grad
        return jax.jit(check)(inputs, direction)

    ref, actual = run("packed"), run("stream")
    assert jnp.linalg.norm(actual[2][0]) > 1.e-6
    np.testing.assert_allclose(actual[0][0]+actual[0][1], actual[0][2], atol=1.e-10)
    for a,b in zip(jax.tree.leaves(actual),jax.tree.leaves(ref)):
        np.testing.assert_allclose(a,b,rtol=2.e-8,atol=2.e-9)


def test_budget_switches_before_any_complete_vertex_allocation(monkeypatch):
    spec = parse_molecule_spec("H 0 0 0; H 0 0 1.; H 0 2 0; H 0 2 1.")
    def forbidden(*args, **kwargs):
        raise AssertionError("Attempted to materialize the full vertex table")

    monkeypatch.setattr(AuxiliaryPlan, "evaluate_geometry", forbidden)
    monkeypatch.setattr(AuxiliaryPlan, "geometry_factors", forbidden)
    # More auxiliary functions than the largest shell block. Constrain
    # preparation so the complete mixed packed fit cannot be admitted.
    small = ResponseKernelOptions(two_electron_mode="risp", ris_aux_chunk_size=1,
                                  max_memory=.008)
    def build(options):
        return build_ris_factors(spec, "6-31g", cart=False, options=options,
                                 integral_device="auto", include_exchange=True, rsh=CAM)
    j, k = build(small)
    assert isinstance(j, StreamedFit) and isinstance(k, StreamedFit)
    assert j.rows == k.rows == 1
    with pytest.raises(ValueError, match="memory"):
        build(replace(small, ris_storage="packed"))
    with pytest.raises(ValueError, match="memory"):
        build(replace(small, max_memory=1.e-6))


def test_streamed_rpa_reserves_room_for_guard_and_expansion(monkeypatch):
    """Plan a large full-window calculation without allocating any AO arrays."""
    from types import SimpleNamespace
    from gradscf import _memory
    from gradscf.tddft.response_options import _response_memory_inputs, plan_response_memory

    monkeypatch.setattr(_memory, "available_memory_bytes", lambda device=None: 64_000_000_000)
    n, dim, roots = 6706, 1285 * 5421, 21
    model = StreamedFit(None, None, "gpu", (), 3, 24, 8_000_000_000, None, None, None)
    shape = lambda *s: jax.ShapeDtypeStruct(s, np.float64)
    source = SimpleNamespace(mo_coeff=shape(n, n), dipole_integrals=shape(3, n, n),
                             h1e=shape(n, n), overlap_matrix=shape(n, n), rdm1=shape(n, n),
                             response_df_factors_j=model)
    kw = _response_memory_inputs(source, None, minimal=True, ri_batch=(1285, 64))
    plan = plan_response_memory(n, dim, roots, np.float64, 64000., rpa=True, **kw)
    assert plan.max_subspace >= 2 * roots
    assert plan.batch_size >= 1
    with pytest.raises(ValueError, match="memory"):
        plan_response_memory(n, dim, roots, np.float64, 40000., rpa=True, **kw)


@pytest.fixture(scope="module")
def parent():
    from gradscf.dft.xc import load_jax_xc, MissingJAXXCError
    try:
        load_jax_xc()
    except MissingJAXXCError:
        pytest.skip("CAM-B3LYP requires jax_xc")
    mol = gto.M(atom=ATOM, basis="sto-3g")
    return dft.RKS(mol, xc="cam-b3lyp", grids_level=0, init_guess="hcore",
                   jk_backend="direct", direct_scf_tol=0., direct_scf_workers=1,
                   conv_tol=1.e-12, conv_tol_grad=1.e-9, conv_tol_density=1.e-9).run()


@pytest.mark.parametrize("driver", [tdscf.ris.TDA, tdscf.risp.TDDFT])
def test_native_driver_intensity_pullback_and_no_full_table(parent, driver, monkeypatch):
    def prepared(storage):
        td = driver(parent, storage=storage, aux_chunk_size=2, nstates=2, davidson_tol=1.e-10)
        td.kernel()
        assert td.converged
        return td._solver.molecule, td.e, td.oscillator_strength()

    _, energies, f = prepared("packed")
    def reject(*a, **kwargs):
        raise AssertionError("Unexpected full three-center table")

    monkeypatch.setattr(AuxiliaryPlan, "evaluate_geometry", reject)
    streamed, other, strengths = prepared("stream")
    assert isinstance(streamed.response_df_factors_j, StreamedFit)
    np.testing.assert_allclose(energies, other, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(f, strengths, atol=1.e-9, rtol=0.)

    def observe(t):
        # S1 can have exactly zero charge projection onto s auxiliaries by
        # symmetry. Perturb exchange, which couples this transition as well.
        field = streamed.response_df_factors_k
        live = replace(streamed, response_df_factors_k=replace(field, whitener=field.whitener*t))
        td = driver(live, storage="stream", nstates=2, davidson_tol=1.e-10,
                    tda_gradient_mode="implicit_eigenvector", eigenvector_adjoint_tol=1.e-10)
        td.kernel()
        return td.e[0] + .25*td.oscillator_strength()[0]

    t,h = jnp.array(1.), 2.e-5
    value,deriv = jax.jit(jax.value_and_grad(observe))(t)
    assert jnp.isfinite(value) and abs(float(deriv)) > 1.e-5
    np.testing.assert_allclose(deriv,(observe(t+h)-observe(t-h))/(2*h),rtol=2.e-6,atol=2.e-8)


def test_hessian_vector_uses_native_panels_and_global_metric():
    spec = parse_molecule_spec(ATOM)
    xyz = jnp.asarray(spec.coords_bohr)
    c = jnp.eye(7)
    x = jnp.sin(jnp.arange(10.)).reshape(1,5,2)
    dq = jnp.cos(xyz)

    def loss(r, storage):
        j, k = _fit(replace(spec, coords_bohr=r), "risp", storage, CAM, chunk=1)
        op = build_restricted_lowrank_mo_response_action(
            j, k, c[:,:5], c[:,5:], 1., dtype=r.dtype, include_exchange=True)
        hx, hy = op.pair(x, .3*x)
        return jnp.vdot(hx,x)+.3*jnp.vdot(hy,x)

    def derivatives(storage):
        f = jax.grad(lambda r: loss(r, storage))
        return lambda r, v: jax.jvp(f, (r,), (v,))

    spec_jaxpr = str(jax.make_jaxpr(derivatives("stream"))(xyz, dq))
    assert "pure_callback" not in spec_jaxpr and "io_callback" not in spec_jaxpr
    # Water has six J auxiliaries and 28 packed orbital pairs. A complete
    # table should be absent from both primal and differentiated programs.
    assert "f64[6,28]" not in spec_jaxpr and "f64[6,7,7]" not in spec_jaxpr
    packed = jax.jit(derivatives("packed"))(xyz, dq)
    streamed = jax.jit(derivatives("stream"))(xyz, dq)
    assert jnp.linalg.norm(streamed[1]) > 1.e-5
    np.testing.assert_allclose(streamed, packed, rtol=1.e-7, atol=1.e-9)
