"""Public molecular evGW pole routing and downstream state checks."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, gto, gw, io, scf
from gradscf_tools.gw_response import MolecularGW


@pytest.fixture(scope="module", params=[False, True], ids=["restricted", "unrestricted"])
def owner(request):
    spin = int(request.param)
    mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", charge=spin, spin=spin)
    mf = (scf.UHF if spin else scf.RHF)(mol, init_guess="hcore", conv_tol=1.e-12).run()
    return (gw.UGW if spin else gw.GW), mf


@pytest.mark.parametrize("method,solver", [
    ("evgw", "standard"), ("evgw0", "standard"), ("evgw", "adaptive"),
])
def test_poles_facade_and_state(owner, method, solver):
    factory, mf = owner
    calc = factory(mf, method=method, frequency="poles", ev_solver=solver,
                   max_cycle=60, conv_tol=1.e-9)
    with io.record(None, save="none", verbose=0):
        calc.density_fit("weigend").run()
    assert calc.converged and calc.result.frequency == "poles"
    assert calc.diis_space == (8 if solver == "standard" else 0)
    assert calc.get_bse_inputs()["qp_computed_mask"].all()
    assert calc.iteration_history["pole_iterations"][-1] == calc.result.pole_iterations
    expected = calc.mo_energy if method == "evgw" else mf.mo_energy
    np.testing.assert_allclose(calc.result.screening_energy, expected, atol=1.e-10, rtol=0.)
    calc.diis_space = 2
    with pytest.raises(RuntimeError, match="changed"):
        calc.state_signature()


def test_pole_controls(owner):
    factory, mf = owner
    adaptive = factory(mf, method="evgw", frequency="poles", ev_solver="adaptive")
    assert adaptive.diis_space == 0
    with pytest.raises(ValueError, match="on_cd_step"):
        adaptive.run(on_cd_step=lambda **kw: None)
    with pytest.raises(ValueError, match="poles"):
        factory(mf, method="evgw", frequency="poles", wac=gw.WAC())
    with pytest.raises(ValueError, match="poles"):
        factory(mf, frequency="poles")
    with pytest.raises(ValueError, match="checkpoint"):
        factory(mf, method="evgw", frequency="poles").run(progress_file="unused.h5")
    with pytest.raises(ValueError, match="diis_space"):
        factory(mf, method="evgw", diis_space=4).run()


def test_pole_geometry_response(owner):
    factory, mf = owner
    model = MolecularGW(mf, method="evgw", frequency="poles", eta=.001, auxbasis="weigend")
    with pytest.raises(ValueError, match="tracking"):
        model.track(model.coordinates, model.coordinates)
    config = bse.BSEConfig(nroots=1, tda=False, solver="dense", conv_tol=1.e-10,
                           singlet=None if factory is gw.UGW else True)

    def observable(r):
        result, optical, dipole, space = model.optical(r, config=config)
        assert result.frequency == "poles"
        f = bse.oscillator_strengths(optical, dipole, space)
        return jnp.where(result.converged & optical.response_valid[0],
                         optical.excitation_energies[0]+.1*f[0], jnp.nan)

    r = model.coordinates
    dr = jnp.array([[0., 0., -.5], [0., 0., .5]])
    delta = 1.e-4
    energy = jax.jit(observable)
    fd = (energy(r+dr*delta)-energy(r-dr*delta))/(2*delta)
    grad = jax.jit(jax.grad(observable))(r)
    assert jnp.isfinite(fd) and jnp.isfinite(grad).all()
    np.testing.assert_allclose(jnp.sum(grad*dr), fd, atol=2.e-6, rtol=2.e-5)
    np.testing.assert_allclose(grad.sum(axis=0), 0., atol=1.e-8, rtol=0.)
