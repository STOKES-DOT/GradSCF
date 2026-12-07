"""Spin-unrestricted local inversion with fixed-spin Fermi occupations."""
from math import isfinite

from .local import invert


def iuks(target, potential, base_fock, *, temperature=3.166811563e-4,
         weight_exponents=(0., 1., 2.), initial=None, regularization=1e-8,
         tolerance=1e-5, gradient_tolerance=1e-8, maxiter=300,
         rank_tolerance=1e-10, density_metric='absolute_l2'):
    """Fit a multiplicative local potential independently for each spin.

    The Kanungo open-shell formulation (arXiv:2305.15620) is discretized in
    the supplied Gaussian AO and potential bases. The default kBT is 100 K
    in Hartree. Each exponent t applies (rho_target + 1e-6)**(-t), using the
    preceding fit as the initial point. maxiter applies to each stage.
    The final density check uses the unweighted grid error.

    base_fock is a fixed local Hamiltonian in the same AO basis. The fitted
    coefficients and constants describe the correction to that Hamiltonian.
    Empty and fully occupied spin channels have no fitted correction.
    """
    weight_exponents = tuple(weight_exponents)
    if not weight_exponents or any(not isfinite(t) or t < 0
                                   for t in weight_exponents):
        raise ValueError('Supply at least one finite nonnegative density weight exponent')
    return invert(target, potential, base_fock, initial=initial,
                  regularization=regularization, tolerance=tolerance,
                  gradient_tolerance=gradient_tolerance, maxiter=maxiter,
                  rank_tolerance=rank_tolerance, density_metric=density_metric,
                  objective_kind='iuks', temperature=temperature,
                  weight_exponents=weight_exponents)
