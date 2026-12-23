"""CIS wavefunction and RPA response-mode derivatives, H3+ / STO-3G."""
import jax
import jax.numpy as jnp

from gradscf import bse, ci, gto, scf, tdscf
from gradscf.tools import nac


def main():
    jax.config.update("jax_enable_x64", True)
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 2.75", charge=1,
                basis="sto-3g", unit="Bohr")
    mf = scf.RHF(mol, conv_tol=1e-12, conv_tol_grad=1e-10).run()
    cis = nac.prepare(ci.CIS(mf))
    pairs = nac.couplings(cis, states=(0, 1, 2))
    assert pairs.valid.all()
    print("CIS 0 -> 1, bohr^-1\n", pairs.vectors[0, 1])
    print("CIS 1 -> 2, bohr^-1\n", pairs.vectors[1, 2])

    # The phase of each state belongs to the local solver frame.
    # Use one JVP when only a projection on a displacement is needed.
    direction = jnp.zeros_like(cis.coordinates).at[2, 0].set(1.)
    td = nac.prepare(tdscf.TDDFT(mf))
    value = nac.directional(td, states=(1, 2), direction=direction)
    assert jnp.isfinite(value)
    print("TDHF 1 -> 2 mode connection, H3 x, bohr^-1", value)

    # A small frequency grid suffices to exercise the derivative machinery.
    from gradscf_tools.gw_response import MolecularGW

    gw = MolecularGW(mf, method="g0w0", nw=24, eta=.001, auxbasis="weigend")
    problem = gw.nac_problem(config=bse.BSEConfig(tda=False))
    result = jax.jit(lambda: nac.coupling(problem, states=(1, 2)))()
    assert result.valid
    print("G0W0/BSE 1 -> 2 mode connection, H3 x, bohr^-1", result.vector[2, 0])
    print("BSE gap, Ha", result.energy_gap)


if __name__ == "__main__":
    main()
