"""Finite-width evGW checked against an independent spin-summed pole sum."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw
from gradscf.gw.freq import scaled_legendre_grid
from test_gw_outer_response import _inputs, _open_shell_inputs, _AD


def _poles(inputs, spectrum, update, eta):
    b = np.asarray(inputs["df_factors"])
    coeff = np.asarray(inputs["mo_coeff"]).reshape(-1, b.shape[-1], b.shape[-1])
    e = np.atleast_2d(spectrum)
    screen = e if update else np.atleast_2d(inputs["mo_energy"])
    occ = np.atleast_1d(inputs["nocc"])
    vertices = [c.T @ b @ c for c in coeff]
    ov = np.concatenate([v[:, :o, o:].reshape(len(b), -1) for v, o in zip(vertices, occ)], axis=1)
    gap = np.concatenate([(w[o:]-w[:o, None]).ravel() for w, o in zip(screen, occ)])
    t = ov*np.sqrt(4*gap/len(occ))
    vals, u = np.linalg.eigh(np.diag(gap**2)+t.T@t)
    freq = np.sqrt(vals)
    sigma, weights = [], []
    for row, v, o in zip(e, vertices, occ):
        sign = np.where(np.arange(len(row)) < o, -1., 1.)
        z = row[:, None]-row[None, :]+1j*eta*sign
        denom = z[None]-freq[:, None, None]*sign
        r = np.einsum("lQ,Qpm->lpm", u.T@t.T, v)**2/(2*freq[:, None, None])
        sigma.append((r/denom).sum((0, 2)))
        weights.append(1/(1+(r/denom**2).sum((0, 2)).real))
    return np.reshape(sigma, spectrum.shape), np.reshape(weights, spectrum.shape)


@pytest.mark.parametrize("spin", [False, True])
@pytest.mark.parametrize("update", [False, True])
def test_molecular_pole_width_on_shell(spin, update):
    d = _open_shell_inputs() if spin else _inputs()
    solve = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted
    d["nw"] = 48
    # Put an imaginary quadrature node exactly on the regulator.
    eta = float(scaled_legendre_grid(d["nw"])[0][2])
    controls = dict(eta=eta, update_w=update, ev_solver="adaptive",
                    broadening="spectral", retarded_config=gw.RetardedBatch(3))
    result = solve(**d, **controls)
    sigma, weight = _poles(d, np.asarray(result.mo_energy), update, eta)
    assert result.converged and result.qp_computed_mask.all()
    np.testing.assert_allclose(result.sigma_qp, sigma, atol=1e-11, rtol=0)
    np.testing.assert_allclose(result.qp_weight, weight, atol=2e-10, rtol=0)
    b = d.pop("df_factors")
    four = solve(**d, eri=jnp.einsum("Pij,Pkl->ijkl", b, b), **controls)
    np.testing.assert_allclose(four.mo_energy, result.mo_energy, atol=2e-11, rtol=0)
    np.testing.assert_allclose(four.sigma_qp, sigma, atol=1e-11, rtol=0)


@pytest.mark.parametrize("spin", [False, True])
def test_molecular_pole_width_response(spin):
    d = _open_shell_inputs() if spin else _inputs()
    b = d.pop("df_factors")
    solve = gw.evgw_cd_unrestricted if spin else gw.evgw_cd_restricted

    def loss(t):
        result = solve(**d, df_factors=b*(1+t), broadening="spectral", eta=.012,
                       ev_solver="adaptive", differentiation=_AD, update_w=spin)
        return jnp.sum(result.mo_energy**2)

    h = 2.e-5
    fd = (loss(h)-loss(-h))/(2*h)
    tangent = jax.jit(lambda x: jax.jvp(loss, (x,), (1.,))[1])(0.)
    reverse = jax.jit(jax.grad(loss))(0.)
    np.testing.assert_allclose(reverse, tangent, atol=2e-9, rtol=0)
    np.testing.assert_allclose(tangent, fd, atol=2e-8, rtol=0)


def test_invalid_width_convention():
    for opts in (dict(broadening="other"), dict(broadening="spectral", eta=0.)):
        with pytest.raises(ValueError, match="broadening"):
            gw.evgw_cd_restricted(**_inputs(), **opts)


def test_spectral_projection_and_ri_panel_share_the_same_response(monkeypatch):
    from gradscf.gw import _memory, _shifted_cd

    def value(t):
        d = _inputs()
        d["df_factors"] = d["df_factors"]*(1.+t)
        r = gw.evgw_cd_restricted(**d, eta=.004, broadening="spectral",
                                   update_w=False, differentiation=_AD)
        return r.mo_energy[1] + .03*r.qp_weight[0]

    def check():
        # The inner residual is itself jitted and must see the new layout.
        jax.clear_caches()
        return jax.jit(jax.value_and_grad(value))(0.)

    expected = check()
    monkeypatch.setattr(_shifted_cd, "_shift_layout", lambda *a, **kw: None)
    direct = check()
    monkeypatch.setattr(_memory, "_ri_layout", lambda *a, **kw: (2, 4096))
    panel = check()
    np.testing.assert_allclose(direct, expected, atol=1.e-10, rtol=0)
    np.testing.assert_allclose(panel, expected, atol=1.e-10, rtol=0)


def test_restricted_facade_spectral_width_is_part_of_state():
    from gradscf import gto, scf

    mf = scf.RHF(gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g")).run()
    calc = gw.GW(mf, method="evgw0", ev_solver="adaptive", broadening="spectral",
                 nw=24, conv_tol=1.e-9, max_cycle=60).conventional().run()
    assert calc.converged
    calc.broadening = "cd"
    with pytest.raises(RuntimeError, match="changed"):
        calc.state_signature()
    with pytest.raises(ValueError, match="broadening"):
        gw.GW(mf, broadening="spectral").run()
