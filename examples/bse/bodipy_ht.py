"""BODIPY S0 → S1 Herzberg–Teller strengths from evGW and full singlet BSE.

Run without options to project the archived Cartesian dipole Jacobian.
--recompute repeats the electronic calculation on a CUDA GPU with the matching
GradSCF plugin and jax-xc. Both paths use the same ground-state vibrations.
The saved QP seed selects branch B of this all-orbital B3LYP/def2-SVP example.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

DATA = Path(__file__).resolve().parents[2] / "reproducibility/gw_bse/bodipy_ht/response.npz"
NOCC, NMO = 49, 231
ETA, MEMORY_MB = 1.e-3, 22_000.


def response(*, recompute=False):
    """Return wavenumbers (cm⁻¹), zero-point shifts (bohr) and dμ/dR (a.u.)."""
    jax.config.update("jax_enable_x64", True)
    with np.load(DATA, allow_pickle=False) as data:
        jac = _recompute(data) if recompute else jnp.asarray(data["jacobian"])
        if not (jnp.isfinite(jac).all() and jnp.max(abs(jac.sum(axis=1))) < 1.e-7):
            raise ArithmeticError("Transition dipole derivative failed the translation check")
        return jnp.asarray(data["cm"]), jnp.asarray(data["dR"]), jac


def _reference(spec, occupied):
    """Rebuild the moving RI integrals and grid, then attach the SCF response."""
    from gradscf.integrals.molecular.density_fitting import unpack_factors
    from gradscf.integrals.molecular.jk import build_j_from_df, build_jk_from_df
    from gradscf.scf.autodiff import SCFDifferentiationConfig, attach_scf_backward
    from gradscf.scf.core import _orthogonalizer, _restricted_density_from_fock
    from gradscf.scf.execution import ExecutionPlan
    from gradscf.scf.inputs import build_rks_integral_inputs
    from gradscf.scf.rks import RKSConfig, _restricted_xc_energy_and_matrix, run_rks_from_integrals_traceable

    plan = ExecutionPlan(mode="gpu", strict_gpu=True, integral_storage="device",
                         max_memory=60_000., max_gpu_memory=MEMORY_MB)
    cfg = RKSConfig(jk_backend="df", auxbasis="def2-universal-jkfit", xc_spec="b3lyp",
                    df_tol=1.e-12, conv_tol=1.e-11, conv_tol_grad=1.e-8, conv_tol_density=1.e-9,
                    max_cycle=150, damping=.05, grid_block_size=4096, execution_plan=plan,
                    max_memory=MEMORY_MB)
    ad = SCFDifferentiationConfig(tolerance=1.e-9, max_iter=100, restart=40)

    @jax.jit
    def assemble(r):
        a = build_rks_integral_inputs(atom=replace(spec, coords_bohr=r), basis="def2-svp",
            config=cfg, grids_level=3, cart=False, include_dipole_integrals=True,
            libcint_geometry_grad_policy="analytic")
        keys = ("overlap", "hcore", "df_factors", "ao", "ao_deriv1", "grid_ao",
                "grid_weights", "nuclear_repulsion")
        return {k: getattr(a, k) for k in keys}, a.dipole_integrals

    @jax.jit
    def ground(a, guess):
        return run_rks_from_integrals_traceable(**a, eri=None, nelectron=2*NOCC,
                                               config=cfg, init_density=guess)

    inputs, position = assemble(spec.coords_bohr)
    initial = (2*occupied) @ occupied.T
    if not abs(jnp.sum(initial*inputs["overlap"])-2*NOCC) < 1.e-5:
        raise ArithmeticError("Initial orbitals do not match the geometry and basis")
    state = ground(inputs, initial)
    density = state.density_matrix
    alpha = float(state.exact_exchange_fraction)
    if not (state.converged and abs(alpha-.2) < 1.e-10):
        raise ArithmeticError("B3LYP reference failed")

    def fock(d, a):
        d = .5*(d+d.T)
        j, k = build_jk_from_df(a["df_factors"], d)
        _, v = _restricted_xc_energy_and_matrix(density=d, ao=a["ao"], ao_deriv1=a["ao_deriv1"],
            grid_ao=a["grid_ao"], weights=a["grid_weights"], cfg=cfg, xc_kind="GGA")
        f = a["hcore"] + j - .5*alpha*k + v
        return .5*(f+f.T)

    def update(d, a):
        return _restricted_density_from_fock(fock(d, a), _orthogonalizer(a["overlap"], 1.e-10), NOCC)

    if not jnp.max(abs(jax.jit(update)(density, inputs)-density)) < 1.e-6:
        raise ArithmeticError("SCF fixed-point residual too large")

    def canonical(a, d):
        d = attach_scf_backward(a, solution=d, fixed_point=update, converged=True, config=ad)
        f = fock(d, a)
        x = _orthogonalizer(a["overlap"], 1.e-10)
        energies, vectors = jnp.linalg.eigh(x.T @ f @ x)
        b = a["df_factors"]
        if b.ndim == 2:
            b = unpack_factors(b, NMO)
        h = a["hcore"]
        return energies, x @ vectors, b, f, h, d, f-h-build_j_from_df(b, d)

    def source(r):
        a, pos = assemble(r)
        return canonical(a, density), pos

    frame = jax.jit(canonical)(inputs, density)
    if not jnp.min(jnp.diff(frame[0])) > 1.e-9:
        raise ArithmeticError("Canonical orbitals are not isolated")
    return frame, position, source


def _quasiparticles(frame, seed):
    from gradscf import gw

    e, c, b, f, h, d, v = frame
    result = gw.evgw_cd_restricted(mo_energy=e, mo_coeff=c, nocc=NOCC, df_factors=b,
        fock_matrix=f, hcore_matrix=h, density_matrix=d, v_mf_matrix=v, initial_guess=seed,
        frequency="poles", ev_solver="adaptive", eta=ETA, update_w=True, damping=.3,
        max_iter=32, tol=1.e-11, max_memory=MEMORY_MB)
    valid = (result.converged & result.converged_mask.all() & result.qp_computed_mask.all()
             & result.qp_branch_valid.all() & (result.qp_weight > 0).all()
             & (jnp.max(abs(result.qp_residual)) < 1.e-11)
             & (jnp.max(abs(result.mo_energy-seed)) < 1.e-6))
    return (result.mo_energy, result.screening_energy, result.mo_coeff), valid


def _optical(qp, b, position):
    from gradscf import bse

    levels, screen, c = qp
    space = bse.make_bse_space(NMO, NOCC)
    config = bse.BSEConfig(tda=False, solver="davidson", nroots=6, conv_tol=1.e-8,
        max_cycle=150, max_space=80, block_size=182, gradient_mode="implicit_eigenvector",
        adjoint_tol=1.e-8, adjoint_max_cycle=150, max_aux=2000, max_factor_elements=80_000_000)
    result = bse.run_bse(levels, screen, c.T @ b @ c, space, config=config)
    dipole = c.T @ position @ c
    mu = bse.transition_dipoles(result, dipole, space)
    f = bse.oscillator_strengths(result, dipole, space)
    omega = result.excitation_energies
    valid = (result.converged.all() & result.stable.all() & result.response_valid[0]
             & (omega > 0).all() & (omega[1]-omega[0] > 1.e-4)
             & (jnp.linalg.norm(mu[0]) > 1.e-5)
             & jnp.allclose(f, (2./3.)*omega*(mu**2).sum(1), atol=1.e-10, rtol=1.e-7))
    return mu[0], valid


def _dyson_map(frame, levels, *, local=False):
    from gradscf.gw._ev_poles import make_map
    from gradscf.gw.integrals import prepare_restricted

    e, c, b, f, h, d, v = frame
    ids = tuple(range(NMO))
    prep = prepare_restricted(b, c, e, nocc=NOCC, orbs=ids, g_orbitals=ids,
        screening_occupied=ids[:NOCC], screening_virtual=ids[NOCC:], nw=None,
        fock=f, hcore=h, density=d, v_mf=v, max_memory=MEMORY_MB)
    evaluate = make_map(prep, e, NOCC, ids, ids, ids[:NOCC], ids[NOCC:], True, ETA)
    if local:
        return evaluate(levels, local=True)[2]
    return e + prep["delta_v"] + evaluate(levels)[0].real


def _adjoint(pullback, matrix, rhs):
    from jax.scipy.sparse.linalg import gmres

    # The pole-motion model preconditions the exact implicit moving-W equation.
    apply = lambda y: y - pullback(y)[1]
    inverse = jnp.linalg.inv(matrix.T)
    y, _ = gmres(apply, rhs, x0=inverse @ rhs, M=lambda v: inverse @ v,
                 tol=2.e-11, atol=1.e-15, restart=30, maxiter=3, solve_method="incremental")
    error = jnp.linalg.norm(apply(y)-rhs)/jnp.maximum(jnp.linalg.norm(rhs), 1.e-14)
    return y, error


def _recompute(data):
    if jax.default_backend() != "gpu":
        raise RuntimeError("--recompute requires CUDA and a matching GradSCF GPU build")
    from gradscf.data.molecule import parse_molecule_spec

    spec = parse_molecule_spec(zip(data["elements"], data["coords_bohr"]), unit="Bohr")
    frame, position, source = _reference(spec, jnp.asarray(data["occupied"]))
    qp, ok = jax.jit(_quasiparticles)(frame, jnp.asarray(data["initial_qp"]))
    if not ok:
        raise ArithmeticError("Unconverged evGW or changed QP branch")

    # Reuse each linearization for x, y and z, releasing it before the next stage.
    pull = jax.jit(lambda pb, bar: pb(bar))
    mu, optical_pb, ok = jax.jit(lambda *x: jax.vjp(_optical, *x, has_aux=True))(qp, frame[2], position)
    if not ok:
        raise ArithmeticError("Invalid BSE response or unresolved first singlet")
    phase = jnp.sign(mu[jnp.argmax(abs(mu))])
    rhs = []
    for axis in jnp.eye(3):
        (de, dw, dc), db, dp = jax.block_until_ready(pull(optical_pb, phase*axis))
        rhs.append((de+dw, dc, db, dp))  # evGW feeds the same spectrum into G and W.
    levels = qp[0]
    del optical_pb, qp, position

    matrix = jax.jit(lambda f, x: _dyson_map(f, x, local=True))(frame, levels)
    image, gw_pb = jax.jit(lambda f, x: jax.vjp(_dyson_map, f, x))(frame, levels)
    if not jnp.max(abs(levels-image)) < 1.e-11:
        raise ArithmeticError("Invalid physical Dyson residual")
    adjoint = jax.jit(_adjoint)
    bars = []
    for bar, dc, db, dp in rhs:
        y, error = adjoint(gw_pb, matrix, bar)
        if not error < 1.e-9:
            raise ArithmeticError("Unresolved GW adjoint")
        (de, du, dv, *rest), _ = pull(gw_pb, y)
        bars.append(jax.block_until_ready(((de, du+dc, dv+db, *rest), dp)))
    del gw_pb, rhs, frame, bar, dc, db, de, du, dv, rest, matrix

    _, source_pb = jax.vjp(jax.jit(source), spec.coords_bohr)
    return jnp.stack([jax.block_until_ready(pull(source_pb, pair)[0]) for pair in bars])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="Recompute dμ/dR on GPU")
    cm, dr, jacobian = response(recompute=parser.parse_args().recompute)
    amplitudes = jnp.einsum("cai,kai->kc", jacobian, dr)
    strengths = jnp.sum(amplitudes**2, axis=1)
    k = int(jnp.argmax(strengths))
    print(f"Mode {k+1} at {cm[k]:.2f} cm^-1 accounts for {100*strengths[k]/strengths.sum():.2f}%")
