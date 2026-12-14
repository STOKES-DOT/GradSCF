"""Bounded fixed-geometry hybrid RI, including reduced-rank whitening."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gto, scf
from gradscf.integrals.backends.native import density_fitting as native
from gradscf.integrals.molecular.density_fitting import AuxiliaryPlan, unpack_factors
from gradscf.integrals.molecular.host_ri import HostRIFactors, host_ri_rows
from gradscf.scf.inputs.assembly import build_rks_integral_inputs
from gradscf.scf.rks import RKSConfig
from test_ri_geometry import _case


@pytest.mark.parametrize("cart", [False, True])
@pytest.mark.parametrize("dependent", [False, True])
def test_streamed_spdfg_matches_complete_metric(monkeypatch, cart, dependent):
    plan, p, a = _case(cart, high=True)
    plan = replace(plan, integral_device="cpu")
    n, q = plan.orbital.nao, plan.auxiliary.nao
    pairs = n*(n+1)//2
    widest = max(plan._auxiliary_shell_widths())
    budget = 8*(2*q*q + q*pairs + 2*widest*pairs)
    assert host_ri_rows(n, plan.auxiliary, budget) == widest
    with pytest.raises(ValueError, match="host max_memory"):
        host_ri_rows(n, plan.auxiliary, budget-1)

    original = native.evaluate
    shapes = []

    def evaluate(*args, **kwargs):
        if dependent and kwargs["layout"] == 2:
            return jnp.eye(q).at[-1, -1].set(0.)
        if kwargs["layout"] == 3:
            shapes.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(native, "evaluate", evaluate)
    with jax.default_device(jax.devices("cpu")[0]):
        args = jax.device_put((p, a), jax.devices("cpu")[0])
        expected = plan._fixed_factors(*args, 1.e-12)
    shapes.clear()
    got = plan.host_factors(p, a, max_rows=widest)
    assert len(shapes) > 1 and sum(b for b, _ in shapes) == q
    assert all(rows <= widest and cols == pairs for rows, cols in shapes)
    assert got.flags.c_contiguous and got.shape == (q-int(dependent), pairs)
    np.testing.assert_allclose(got, expected, atol=2.e-12, rtol=2.e-12)


def test_hybrid_preflight_and_storage(monkeypatch):
    mol = gto.M(atom="H 0 0 0; H 0 0 .7", basis="cc-pvqz", cart=False)
    original = AuxiliaryPlan.host_factors
    transfers = []

    def capture(self, *args, **kwargs):
        assert kwargs["max_rows"] == 8
        raw = original(self, *args, **kwargs)
        transfers.append(raw)
        return raw

    monkeypatch.setattr(AuxiliaryPlan, "host_factors", capture)

    def build(layout, mb):
        policy = scf.ExecutionPlan("hybrid", max_memory=mb, max_gpu_memory=100.,
                                   integral_storage=layout)
        config = RKSConfig(jk_backend="df", auxbasis="weigend", xc_spec="hf",
                           max_memory=policy.compute_memory, execution_plan=policy)
        return build_rks_integral_inputs(atom=mol.to_spec(), basis=mol.basis,
                                          config=config, cart=False).df_factors

    with pytest.raises(ValueError, match="host max_memory"):
        build("host", .01)
    assert not transfers
    # The old three-table bound is 0.978 MB. The new usable budget is 0.576 MB.
    host = build("host", .72)
    assert isinstance(host, HostRIFactors) and not host.packed.flags.writeable
    assert np.shares_memory(host.packed, transfers[0])
    packed = build("packed", .72)
    dense = build("device", .72)
    assert packed.device == dense.device == jax.devices()[0]
    np.testing.assert_allclose(packed, host.packed, atol=2.e-12)
    np.testing.assert_allclose(dense, unpack_factors(packed, 60), atol=2.e-12)
