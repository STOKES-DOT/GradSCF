"""One unscreened, fixed-primitive ERI tile, rebuilt for each nuclear point."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, scf
from gradscf.integrals import _native
from gradscf_tools.molecular_response import MolecularEnergy


def reference(spin):
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 3.5", basis="sto-3g", unit="Bohr",
                charge=1-spin, spin=spin)
    mf = (scf.UHF if spin else scf.RHF)(mol, init_guess="hcore", conv_tol=1.e-12,
                                        conv_tol_grad=1.e-10, conv_tol_density=1.e-11).run()
    return MolecularEnergy(mf, forward="scf", jk_backend="direct")


def test_optional_tile_guards(monkeypatch):
    model = reference(0)
    assert model._with_integral_cache("auto") is model
    with pytest.raises(ValueError, match="integral_cache"):
        model._with_integral_cache("always")
    model.integral_device = "gpu"
    monkeypatch.setattr(_native, "register_integrals", lambda: SimpleNamespace())
    assert model._with_integral_cache("auto") is model
    monkeypatch.setattr(_native, "register_integrals", lambda: SimpleNamespace(GradSCFLibintXSlabCUDA=True))
    assert model._with_integral_cache("none") is model
    cached = model._with_integral_cache("auto")
    assert cached._cache_tile and cached.scf_config.jk_backend == "full"
    assert not model._cache_tile and model.scf_config.jk_backend == "direct"
    model.direct_scf_tol = 1.e-12
    assert model._with_integral_cache("auto") is model
    model.direct_scf_tol = 0.
    model.max_memory = .02
    assert model._with_integral_cache("auto") is model
    model.plan = SimpleNamespace(topology=SimpleNamespace(nao=12))
    assert model._with_integral_cache("auto") is model


@pytest.mark.parametrize("spin", [0, 1])
def test_live_shell_tile_matches_direct_moving_response(monkeypatch, spin):
    ref = reference(spin)
    # Exercise the same numerical graph using the CPU slab lowering.
    ref.integral_device = "gpu"
    with monkeypatch.context() as ctx:
        ctx.setattr(_native, "register_integrals", lambda: SimpleNamespace(GradSCFLibintXSlabCUDA=True))
        tile = ref._with_integral_cache("auto")
    assert tile._cache_tile
    ref.integral_device = tile.integral_device = "cpu"
    dr = jnp.zeros_like(ref.coordinates).at[2, 0].set(1.)

    def run(model):
        def loss(t):
            state = model.solve(model.coordinates + t*dr)
            return state.total_energy + .1*state.density_matrix[0, 0, 0]
        return jax.jit(jax.value_and_grad(loss))

    direct, cached = run(ref), run(tile)
    for t in (0., .001):
        observed, expected = cached(t), direct(t)
        assert np.isfinite(observed).all()
        np.testing.assert_allclose(observed, expected, atol=2.e-9, rtol=0.)
    derivative = (cached(1.e-4)[0] - cached(-1.e-4)[0]) / 2.e-4
    np.testing.assert_allclose(derivative, cached(0.)[1], atol=2.e-7, rtol=0.)
