"""Effective-Hamiltonian DIIS must preserve the physical qsGW root and its AD."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.scf.autodiff import SCFDifferentiationConfig


def _inputs():
    e = jnp.array([-.7, .6])
    return dict(mo_energy=e, mo_coeff=jnp.eye(2), nocc=1, hcore_matrix=jnp.diag(e),
                df_factors=jnp.array([[[.16, .08], [.08, .12]], [[.07, -.04], [-.04, .11]]]),
                nw=12, tol=1e-11, tol_density=1e-11, damping=.45, max_iter=60)


def test_qsgw_diis_reuses_one_static_map_per_step_and_converges_faster(monkeypatch):
    from gradscf.gw import qsgw
    kernel = qsgw._static_self_energy
    calls = []

    def counted(**kwargs):
        calls.append(1)
        return kernel(**kwargs)

    monkeypatch.setattr(qsgw, "_static_self_energy", counted)
    steps = []
    for size in (0, 6):
        calls.clear()
        history = []
        solution = gw.qsgw_cd_restricted(**_inputs(), diis_space=size,
                                        _on_iteration=lambda **row: history.append(row))
        assert len(history) == len(calls)
        assert max(history[-1].values()) < 1e-11
        steps.append(len(history))
        density = 2 * jnp.outer(solution.mo_coeff[:, 0], solution.mo_coeff[:, 0])
        if size == 0:
            reference = solution.mo_energy, density
        else:
            np.testing.assert_allclose(solution.mo_energy, reference[0], atol=2e-11, rtol=0.)
            np.testing.assert_allclose(density, reference[1], atol=2e-11, rtol=0.)
    assert steps[1] < steps[0]


def test_qsgw_diis_response_matches_reconverged_plain_map():
    kw = _inputs()
    config = SCFDifferentiationConfig(tolerance=1e-10, max_iter=50)

    def run(t, use_diis):
        h = kw['hcore_matrix'] + t * jnp.array([[.1, .2], [.2, -.03]])
        result = gw.qsgw_cd_restricted(**{**kw, 'hcore_matrix': h},
                                       diis_space=6 if use_diis else 0,
                                       differentiation=config if use_diis else None)
        c = result.mo_coeff[:, 0]
        return jnp.array([result.mo_energy[0], 2 * c[0] * c[1]])

    delta = 1e-4
    fd = (run(delta, False) - run(-delta, False)) / (2 * delta)
    fun = lambda t: run(t, True)
    value, tangent = jax.jit(lambda t: jax.jvp(fun, (t,), (jnp.ones_like(t),)))(0.)
    weights = jnp.array([.3, -.7])
    grad = jax.jit(jax.grad(lambda t: weights @ fun(t)))(0.)
    np.testing.assert_allclose(value, run(0., False), atol=2e-11, rtol=0.)
    np.testing.assert_allclose(tangent, fd, atol=2e-8, rtol=2e-5)
    np.testing.assert_allclose(grad, weights @ fd, atol=2e-8, rtol=2e-5)


def test_qsgw_diis_checks_undamped_residual_and_history_limit():
    for size in (-1, True, 1.5):
        with pytest.raises(ValueError, match='diis_space'):
            gw.qsgw_cd_restricted(**_inputs(), diis_space=size)
    kw = dict(_inputs(), max_iter=1, damping=.99999999, tol=1e-6, tol_density=1e-6)
    with pytest.raises(ArithmeticError, match="qsGW did not converge.*fock_residual"):
        gw.qsgw_cd_restricted(**kw, diis_space=6)


def test_qsgw_diis_facade_resumes_full_history(tmp_path):
    pytest.importorskip("h5py")
    from gradscf import gto, io, scf
    mf = scf.RHF(gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g"), conv_tol=1e-12).run()

    def solver(steps, history=3):
        return gw.GW(mf, method="qsgw", nw=12, conv_tol=1e-10, damp=.45,
                     max_cycle=steps, diis_space=history)

    path = tmp_path / "qsgw.h5"
    with pytest.raises(ArithmeticError, match="qsGW did not converge"):
        solver(4).run(progress_file=path)
    with pytest.raises(ValueError, match="identity"):
        solver(60, history=5).run(resume=path)
    with io.record(None, save="none", verbose=0):
        full = solver(60).run()
        resumed = solver(60).run(resume=path)
    np.testing.assert_array_equal(full.mo_energy, resumed.mo_energy)
    np.testing.assert_array_equal(full.mo_coeff, resumed.mo_coeff)
    for key in ("residual_norm", "energy_change", "density_change"):
        np.testing.assert_array_equal(full.iteration_history[key], resumed.iteration_history[key])
