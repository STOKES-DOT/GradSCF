"""CPU FP64 checks for common-orbital RI-JK and RI-J/direct-K."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import dft, gto, integrals, scf
from gradscf.integrals.molecular.density_fitting import unpack_factors
from gradscf.integrals.molecular.host_ri import HostRIFactors


def _model(nalpha=2):
    h = jnp.array([[-2., .04, 0.], [.04, -.8, .05], [0., .05, .7]])
    packed = jnp.array([[.21, .04, .09, .03, .07, .18],
                        [.11, -.02, .13, .01, .02, .15]])
    return dict(overlap=jnp.eye(3), hcore=h, nalpha=nalpha, nbeta=3-nalpha,
                nuclear_repulsion=0.), packed


@pytest.mark.parametrize("nalpha", [1, 2])
@pytest.mark.parametrize("layout", ["dense", "packed", "host"])
def test_rohf_ri_matches_the_same_four_center_tensor(nalpha, layout):
    inputs, pairs = _model(nalpha)
    factors = unpack_factors(pairs, 3)
    eri = jnp.einsum("Qpq,Qrs->pqrs", factors, factors)
    full = scf.run_rohf_from_integrals(**inputs, eri=eri)
    table = factors if layout == "dense" else pairs
    if layout == "host":
        table = HostRIFactors(np.asarray(pairs), 3)
    fitted = scf.run_rohf_from_integrals(
        **inputs, df_factors=table, config=scf.ROHFConfig(jk_backend="df"))
    assert full.converged and fitted.converged
    for key in ("total_energy", "density_matrix_alpha", "density_matrix_beta",
                "fock_matrix_alpha", "fock_matrix_beta", "fock_matrix"):
        np.testing.assert_allclose(getattr(fitted, key), getattr(full, key), atol=2e-10, rtol=0)


def test_rohf_packed_factor_derivatives_match_reconverged_differences():
    inputs, pairs = _model()

    def energy(b):
        return scf.run_rohf_from_integrals(
            **inputs, df_factors=b, config=scf.ROHFConfig(jk_backend="df")).total_energy

    direction = jnp.cos(pairs)
    tangent = jax.jvp(energy, (pairs,), (direction,))[1]
    reverse = jnp.vdot(jax.grad(energy)(pairs), direction)
    step = 1e-5
    fd = (energy(pairs + step*direction) - energy(pairs - step*direction)) / (2*step)
    np.testing.assert_allclose([tangent, reverse], fd, atol=3e-8, rtol=0)


@pytest.mark.parametrize("shape", [(2, 5), (2, 3, 2), (0, 6)])
def test_rohf_rejects_incompatible_factor_shapes(shape):
    inputs, _ = _model()
    with pytest.raises(ValueError, match="df_factors"):
        scf.run_rohf_from_integrals(
            **inputs, df_factors=jnp.zeros(shape), config=scf.ROHFConfig(jk_backend="df"))


@pytest.mark.parametrize("xc", ["hf", "pbe", "b3lyp"])
def test_ri_closed_shell_limit_matches_restricted_scf(xc):
    if xc != "hf":
        pytest.importorskip("jax_xc")
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="Bohr", basis="sto-3g", cart=False)
    opts = dict(execution_device="cpu", integral_storage="packed")
    restricted, common = scf.RHF, scf.ROHF
    if xc != "hf":
        restricted, common = dft.RKS, dft.ROKS
        opts.update(xc=xc, grids_level=0)
    ref = restricted(mol, **opts).density_fit("weigend").run()
    ro = common(mol, **opts).density_fit("weigend").run()
    assert ref.converged and ro.converged
    assert ro._scf_inputs.df_factors.ndim == 2
    np.testing.assert_allclose(ro.e_tot, ref.e_tot, atol=1e-9, rtol=0)
    np.testing.assert_allclose(ro.make_rdm1().sum(axis=0), ref.make_rdm1(), atol=1e-8, rtol=0)


def test_open_shell_ri_j_retains_exact_spin_exchange():
    atom = "H 0 0 0; H 0 0 1.4; H 1 .1 3.5"
    mol = gto.M(atom=atom, unit="Bohr", basis="sto-3g", spin=1, cart=False)
    mf = scf.ROHF(mol, execution_device="cpu", integral_storage="packed")
    assert mf.density_fit("weigend", only_dfj=True) is mf
    mf.run()
    assert mf.converged
    inputs = mf._scf_inputs
    assert inputs.direct_basis is not None and inputs.eri.size == 0
    dm = mf.make_rdm1()
    b = unpack_factors(inputs.df_factors, 3)
    j = jnp.einsum("Qpq,Qrs,rs->pq", b, b, dm.sum(axis=0))
    top, params = integrals.prepare_basis(atom, "sto-3g", unit="Bohr", cart=False)
    eri = integrals.make_plan(top).evaluate("eri", params)
    k = jnp.einsum("prqs,trs->tpq", eri, dm)
    actual = jnp.stack((mf.scf_result.fock_matrix_alpha, mf.scf_result.fock_matrix_beta))
    np.testing.assert_allclose(actual, inputs.hcore + j - k, atol=2e-9, rtol=0)
    assert mf.direct_scf() is mf and not mf._config().only_dfj


@pytest.mark.parametrize("cls", [scf.RHF, scf.ROHF])
def test_ri_j_only_cannot_be_exported_as_full_ri(cls):
    from gradscf import fci, mc
    from gradscf.scf.reference import reference_from_source, unrestricted_reference_from_source

    mol = gto.M(atom="H 0 0 0; H 0 0 .76", basis="sto-3g")
    mf = cls(mol, execution_device="cpu").density_fit("weigend", only_dfj=True).run()
    export = reference_from_source if cls is scf.RHF else unrestricted_reference_from_source
    for solve in (lambda: export(mf), lambda: fci.FCI(mf).run(),
                  lambda: mc.CASCI(mf, 2, (1, 1), spin2=0).run()):
        with pytest.raises(NotImplementedError, match="RI-J/direct-K"):
            solve()
    assert mf.direct_scf().run().converged


def test_rohf_packed_ri_reaches_open_shell_active_space():
    from gradscf import fci, mc

    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 3.5", basis="sto-3g", spin=1, unit="Bohr")
    mf = scf.ROHF(mol, execution_device="cpu", integral_storage="packed").density_fit("weigend").run()
    full = fci.FCI(mf, solver="dense").run()
    active = mc.CASCI(mf, 3, (2, 1), spin2=1, solver="dense").run()
    assert mf.converged and full.converged and active.converged
    np.testing.assert_allclose(active.e_tot, full.e_tot, rtol=0., atol=1.e-9)
