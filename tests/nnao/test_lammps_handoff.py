"""Exercise the optional LAMMPS handoff without loading a neural checkpoint."""
from importlib import util
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture
def bridge():
    pytest.importorskip("ase")
    pytest.importorskip("flax.nnx")
    source = (Path(__file__).parents[2] / "src/gradscf/model/nnao/vendor/mace-jax"
              / "mace_jax/calculators/lammps_mliap_mace.py")
    spec = util.spec_from_file_location("lammps_handoff", source)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_gpu_buffer_reaches_consumer_after_synchronization(bridge, monkeypatch):
    events = []
    forces = SimpleNamespace(__cuda_array_interface__={"strides": None}, shape=(2, 3), itemsize=8)

    def ready():
        events.append("ready")
        return forces

    vector = SimpleNamespace(astype=lambda dtype: SimpleNamespace(block_until_ready=ready))
    monkeypatch.setattr(bridge, "jnp", SimpleNamespace(asarray=lambda x: x, float64=jnp.float64))
    data = SimpleNamespace(eatoms=np.zeros(2), update_pair_forces_gpu=events.append)
    calculator = SimpleNamespace(device=SimpleNamespace(platform="gpu"))
    bridge.LAMMPS_MLIAP_MACE._update_lammps_data(
        calculator, data, np.array([1., 2.]), vector, 2, None)
    assert events == ["ready", forces] and data.energy == 3.


def test_unsupported_gpu_buffer_has_explicit_host_transfer(bridge, caplog, monkeypatch):
    monkeypatch.setattr(bridge, "jax", SimpleNamespace(config=SimpleNamespace(x64_enabled=False)))
    received = []
    data = SimpleNamespace(eatoms=np.zeros(2), update_pair_forces_gpu=received.append)
    calculator = SimpleNamespace(device=SimpleNamespace(platform="gpu"))
    forces = np.arange(6, dtype=np.float32).reshape(2, 3)
    bridge.LAMMPS_MLIAP_MACE._update_lammps_data(
        calculator, data, np.array([1., 2.]), jnp.asarray(forces), 2, None)
    assert "host transfer" in caplog.text
    assert len(received) == 1 and received[0].dtype == np.float64
    np.testing.assert_array_equal(received[0], forces)
