"""CD-WAC dispatch and eager provenance, independent of the QP solver."""
from dataclasses import replace

import jax.numpy as jnp
import pytest

from gradscf import gto, gw, scf
from gradscf_tools.gw_response import MolecularGW


@pytest.fixture(scope="module", params=[(gw.GW, scf.RHF), (gw.UGW, scf.UHF)])
def owner(request):
    factory, mean_field = request.param
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g")
    mf = mean_field(mol).run()
    return factory, mf


def test_dispatch_and_stale_wac_inputs(owner, monkeypatch):
    factory, mf = owner
    module = gw.rgw if factory is gw.GW else gw.ugw
    seen = []

    def capture(**kw):
        seen.append(kw)
        return gw.GWResult(mo_energy=mf.mo_energy, mo_coeff=mf.mo_coeff, converged=True,
                           screening_energy=mf.mo_energy)

    monkeypatch.setattr(module, "_run_g0w0_numerics" if factory is gw.GW
                        else "g0w0_cd_unrestricted", capture)
    monkeypatch.setattr(module, "evgw_cd_restricted" if factory is gw.GW
                        else "evgw_cd_unrestricted", capture)
    factory(mf).run()
    assert "wac" not in seen[-1]
    model = factory(mf, frequency="cd-wac").run()
    assert seen[-1]["wac"] == gw.WAC() and not seen[-1]["resolvent_expansion"]
    model.state_signature()
    model.wac = replace(model.wac, steps=2)
    with pytest.raises(RuntimeError, match="changed"):
        model.state_signature()
    for method in ("evgw0", "evgw"):
        factory(mf, method=method, wac=model.wac).run()
        assert seen[-1]["wac"] == model.wac and seen[-1]["update_w"] == (method == "evgw")
    with pytest.raises(ValueError, match="conflicts"):
        factory(mf, frequency="cd", wac=gw.WAC())
    if factory is gw.GW:
        monkeypatch.setattr(gw.qsgw, "qsgw_cd_restricted", capture)
        factory(mf, method="qsgw", wac=model.wac).run()
        assert seen[-1]["wac"] == model.wac
        with pytest.raises(ValueError, match="Matsubara"):
            factory(mf, method="scgw", frequency="cd-wac")


def test_geometry_forwards_after_preparation(owner):
    _, mf = owner
    config = gw.WAC(n_real=6)
    model = MolecularGW(mf, wac=config, nw=8, auxbasis="weigend")
    common, valid, _ = model._prepare(model.coordinates)
    assert valid and common["wac"] == config and "_preparation" in common


@pytest.mark.parametrize("method", ["g0w0", "evgw0", "evgw"])
def test_open_shell_forwards_only_to_cd(monkeypatch, method):
    f = jnp.diag(jnp.array([-.9, -.4, .6, 1.]))
    args = jnp.stack([f, f]), f, jnp.eye(4)[None]*.12
    seen = []

    def capture(**kw):
        seen.append(kw)
        e = jnp.stack(kw["mo_energy"])
        full = jnp.ones_like(e, dtype=bool)
        return gw.GWResult(e, jnp.stack(kw["mo_coeff"]), converged=True, screening_energy=e,
                           qp_computed_mask=full, converged_mask=full)

    monkeypatch.setattr(gw.ro, "g0w0_cd_unrestricted" if method == "g0w0"
                        else "evgw_cd_unrestricted", capture)
    options = dict(ncore=1, nopen=1, method=method, wac=gw.WAC(n_real=4))
    if method == "g0w0":
        options["nvir"] = 1
    result = gw.ro_gw_from_integrals(*args, **options)
    assert result.frequency == "cd-wac" and seen[0]["wac"] == options["wac"]
    if method == "g0w0":
        assert seen[0]["orbs"] == (0, 1, 2)
    with pytest.raises(ValueError, match="poles"):
        gw.ro_gw_from_integrals(*args, frequency="poles", **options)
    with pytest.raises(ValueError, match="HF"):
        gw.ro_gw_from_integrals(*args, ncore=1, nopen=1, method="hf", wac=gw.WAC())
