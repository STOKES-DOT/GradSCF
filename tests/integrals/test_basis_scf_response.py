"""Reconverged two-electron LiH model with a static scalar ECP, FP64 in bohr."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from gradscf import integrals
from gradscf.integrals.basis.ecp import AtomicECP
from gradscf.integrals.backends.native.ecp import device_ecp
from gradscf.integrals.backends.native.jk import NativeDirectBasis
from gradscf.integrals.backends.native.one_electron import one_electron
from gradscf.scf.rks import RKSConfig, run_rks_from_integrals_traceable


def test_joint_ecp_and_direct_basis_response():
    cpu, target = jax.devices("cpu")[0], jax.devices()[0]
    with jax.default_device(cpu):
        top, p = integrals.prepare_basis("Li 0 0 0; H 0 0 3", {
            "Li": [[0, [1.05, .3], [.42, .7]], [0, [.13, 1.]]],
            "H": [[0, [1.22, .5], [.33, .81]], [0, [.1, 1.]]]}, unit="Bohr", cart=False)
        plan = integrals.make_plan(replace(top, nuclear_charges=(1, 1)))
        potential = AtomicECP(2, ((-1, 2, .8, .4), (0, 2, .3, .7)))
        ecps = (potential, None)
    config = RKSConfig(jk_backend="direct", xc_spec="hf", max_cycle=64, direct_scf_tol=0.,
                       conv_tol=1.e-12, conv_tol_density=1.e-10, conv_tol_grad=1.e-8)

    def run(p, theta, oracle=False):
        p = replace(p, exponents=(p.exponents[0].at[0].add(theta[0]), *p.exponents[1:]),
                    coefficients=(p.coefficients[0].at[0, 0].add(theta[1]), *p.coefficients[1:]))
        if oracle:
            s, t, v, _ = plan.evaluate_scf_one_electron(p, include_dipole=False)
            ecp = plan.evaluate("ecp", p, ecps=ecps)
        else:
            s, t, v, _ = one_electron(plan, p, include_dipole=False)
            ecp = (plan.evaluate("ecp", p, ecps=ecps, integral_device="gpu")
                   if target.platform == "gpu" else device_ecp(plan, p, ecps))
        provider = NativeDirectBasis(plan, p, integral_device="cpu" if oracle else target.platform)
        result = run_rks_from_integrals_traceable(
            overlap=s, hcore=t+v+ecp, eri=None, nelectron=2, nuclear_repulsion=1./3.,
            ao=jnp.zeros((0, 4)), ao_deriv1=jnp.zeros((4, 0, 4)), grid_weights=jnp.zeros(0),
            direct_basis=provider, config=config)
        return result.total_energy, result.converged

    with jax.default_device(cpu):
        def ref(dt):
            e, ok = run(p, jnp.asarray(dt), True)
            assert ok
            return float(e)
        e = ref(np.zeros(2))
        h = 1.e-4
        g = np.array([(ref(h*u)-ref(-h*u))/(2*h) for u in np.eye(2)])
    with jax.default_device(target):
        args = jax.device_put((p, np.zeros(2)), target)
        program = jax.jit(jax.value_and_grad(run, argnums=1, has_aux=True)).lower(*args)
        if target.platform == "gpu":
            text = program.as_text().lower()
            assert "gradscf_libintx_jk_basis_cuda_v1" in text
            assert "callback" not in text and "gradscf_ecp_cpu" not in text
        (energy, converged), grad = program.compile()(*args)
        assert converged and grad.device == target
        np.testing.assert_allclose(energy, e, atol=2.e-9, rtol=0.)
        np.testing.assert_allclose(grad, g, atol=2.e-7, rtol=0.)
