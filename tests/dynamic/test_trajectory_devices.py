"""Whole-trajectory sharding on three logical CPU devices in a fresh JAX process."""
import os
import re
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import dynamic


def _compare(reference, result, devices):
    assert result.energy.sharding.device_set == set(devices)
    for name, a, b in zip(reference._fields, reference, result, strict=True):
        if name in ("time", "hops", "frustrated", "valid"):
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, atol=2.e-12, rtol=0., equal_nan=True)


def _check_ensembles():
    devices = tuple(jax.local_devices())
    assert len(devices) == 3
    key = jax.random.key(51)
    model = dynamic.LVC.cone(.12526)
    packet = dynamic.Gaussian([-.36, .06], [16., 0.], [.075, .075])

    def run(k, selected=None, width=None, count=17, steps=160):
        return dynamic.fssh(model, packet, ntraj=count, key=k, method="local", mass=1836.,
                            dt=.4, steps=steps, initial_state=[.2, .8],
                            trajectory_batch_size=width, devices=selected)

    # 5 trajectories per device plus 2 extra. Local blocks split 5 into 2+2+1.
    reference = run(key)
    assert reference.valid.all() and reference.hops.sum() > 0
    _compare(reference, run(key, devices), devices)
    _compare(reference, jax.jit(lambda k: run(k, devices, 2))(key), devices)
    # A non-default device and an ordered subset with fewer paths than devices.
    for count, selected in ((1, devices[-1:]), (2, devices[::-1])):
        _compare(run(key, count=count, steps=0), run(key, selected, count=count, steps=0),
                 selected[:count])
    for bad in ((), (devices[0],)*2, ("cpu",)):
        with pytest.raises(ValueError, match="devices"):
            run(key, bad)


def _check_failure():
    class Packet:
        def sample(self, key, count):
            return 10.*jnp.arange(count)[:, None], jnp.ones((count, 1))

    class Window:
        def evaluate(self, q):
            # Only the final trajectory in the uneven tail fails, on step two.
            g = jnp.array([[[0.], [1.]], [[1.], [0.]]])
            return dynamic.Surface(jnp.array([.1, 1.1]), g, jnp.eye(2), jnp.eye(2), q[0] < 40.15)

        def overlap(self, *args):
            # A near swap proposes uphill hops above the available kinetic energy.
            c, s = .01, np.sqrt(1.-.01**2)
            return jnp.array([[c, -s], [s, c]])

    def run(devices=None):
        return dynamic.fssh(Window(), Packet(), ntraj=5, key=jax.random.key(51), method="local",
                            initial_state=0, mass=1., dt=.1, steps=3, devices=devices)

    devices = tuple(jax.local_devices())
    reference = run()
    np.testing.assert_array_equal(reference.valid, [True, True, False, False])
    assert reference.frustrated.sum() > 0 and np.isnan(reference.energy[2:]).all()
    _compare(reference, run(devices), devices)


def test_local_trajectory_devices():
    # Backend device count is fixed at JAX initialization, often before collection.
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1",
               JAX_NUM_CPU_DEVICES="3", PYTHONPATH=os.pathsep.join(sys.path))
    flags = re.sub(r"--xla_force_host_platform_device_count(?:=|\s+)\d+", "", env.get("XLA_FLAGS", ""))
    env["XLA_FLAGS"] = flags + " --xla_force_host_platform_device_count=3"
    subprocess.run([sys.executable, "-B", __file__], env=env, check=True, timeout=120)


if __name__ == "__main__":
    _check_ensembles()
    _check_failure()
