"""Complete orbital clusters and nonlinear matrix quasiparticle roots."""
import jax
import jax.numpy as jnp
import numpy as np

from ..solvers.eigen.dense import dense_vectors
from ..solvers.operators import as_operator


def cluster_labels(energy, tolerance):
    """Label a sorted spectrum from zero, joining adjacent gaps ≤ tolerance.

    The tolerance can be scalar or one value per adjacent gap. NumPy
    inputs stay on the host during eager periodic setup. Traced inputs
    use a fixed-size JAX scan, including empty spin sectors.
    """
    host = isinstance(energy, np.ndarray) and (
        np.isscalar(tolerance) or isinstance(tolerance, np.ndarray))
    xp = np if host else jnp
    values = xp.asarray(energy)
    if values.ndim != 1:
        raise ValueError("cluster_labels requires a one-dimensional sorted spectrum")
    gaps = xp.diff(values)
    threshold = tolerance if host else jnp.asarray(tolerance)
    if xp.ndim(threshold) and xp.shape(threshold) != gaps.shape:
        raise ValueError("Expected a scalar tolerance or one per adjacent gap")
    cuts = xp.concatenate((xp.zeros_like(values[:1], dtype=bool), gaps > threshold))
    return xp.cumsum(cuts, dtype=xp.int32)


def complete_subspaces(energy, selected, tolerance):
    """Partition requested bands, rejecting a cut through any KS cluster."""
    requested = set(map(int, selected))
    groups = []
    for values in np.asarray(energy):
        labels = cluster_labels(values, tolerance)
        cuts = np.flatnonzero(np.diff(labels))+1
        local = []
        for cluster in np.split(np.arange(len(values)), cuts):
            indices = tuple(map(int, cluster))
            if requested.intersection(indices):
                if not set(indices).issubset(requested):
                    raise ValueError('Query bands must include the complete degenerate subspace self-energy')
                local.append(indices)
        groups.append(tuple(local))
    return groups


def solve_subspace_qp(energy, exchange, vxc, correlation, *, config, occupied,
                      initial_guess=None, prediction=None):
    """Solve the projected Dyson equation for each ordered Hermitian branch.

    ``correlation(omega)`` returns the full complex self-energy block.
    The reference energies, exchange and reference potential must share
    the same basis. A frequency JVP checks whether the slope is independent
    of rotations within an unresolved eigenvalue cluster. This does not
    provide an orbital or geometry derivative of the nonlinear roots.
    """
    from .qp import solve_quasiparticle_roots

    size = len(energy)
    static = jnp.diag(energy)+exchange-vxc
    shift = jnp.broadcast_to(jnp.where(jnp.asarray(occupied), -.01, .01), energy.shape)

    def hermitian(value):
        return (value+value.conj().T)/2

    def spectrum(sigma):
        matrix = static+hermitian(sigma)
        vectors = dense_vectors(as_operator(matrix), nroots=size, max_dense=size)
        images = matrix@vectors
        values = jnp.sum(vectors.conj()*images, axis=0).real
        return values, vectors, matrix, images

    roots, sigmas, residuals, projected, valid = [], [], [], [], []
    diagnostics = {name: [] for name in ('weight', 'on_shell', 'linearized',
                                         'candidate_count', 'branch_valid', 'vectors')}
    for branch in range(size):
        def equation(omega):
            values, _, _, _ = spectrum(correlation(omega[0]))
            return omega-values[branch]
        start = (energy[branch]+shift[branch] if initial_guess is None
                 else initial_guess[branch])
        if initial_guess is None and prediction is not None:
            start = jax.lax.stop_gradient(prediction[branch])
        solved = solve_quasiparticle_roots(equation, energy[branch:branch+1],
            initial_guess=start[None],
            target=None if initial_guess is None else initial_guess[branch:branch+1],
            config=config)
        omega = solved.roots[0]
        sigma, dsigma = jax.jvp(correlation, (omega,), (jnp.ones_like(omega),))
        values, vectors, matrix, images = spectrum(sigma)
        vector = vectors[:, branch]
        error = jnp.linalg.norm(images[:, branch]-omega*vector)
        sigma_value = jnp.vdot(vector, sigma@vector)
        derivative = vectors.conj().T@hermitian(dsigma)@vectors
        # Root stopping tolerances do not measure eigenvalue resolution.
        # Combine eigensolve backward error with twice the actual Newton
        # correction. This is a local crossing guard, not a global nonlinear
        # root-isolation bound.
        eigen_error = (jnp.linalg.norm(images-vectors*values)
            +32*size*jnp.finfo(values.dtype).eps*jnp.maximum(1., jnp.linalg.norm(matrix)))
        weight = solved.weight[0]
        finite_weight = jnp.isfinite(weight)
        slope_valid = finite_weight & (weight > 0)
        frequency_error = 2*(jnp.abs(solved.residual[0])+eigen_error)*jnp.where(finite_weight, jnp.abs(weight), jnp.inf)
        coupling = jnp.where(jnp.arange(size) == branch, 0., derivative[branch])
        pair_speed = jnp.sqrt((jnp.diag(derivative).real-derivative[branch, branch].real)**2
                             +4*jnp.abs(coupling)**2)
        crossing_error = jnp.where(pair_speed > 0, pair_speed*frequency_error, 0.)
        degenerate = jnp.abs(values-values[branch]) <= 2*eigen_error+crossing_error
        count = jnp.sum(degenerate)
        restricted = jnp.where(degenerate[:, None]&degenerate[None, :], derivative, 0.)
        average = jnp.trace(restricted).real/count
        projected_derivative = restricted-average*jnp.diag(degenerate)
        # At a frequency crossing, an arbitrary raw eigenvector does not
        # identify a differentiable ordered branch if H' splits the cluster.
        # No inverse eigenvalue gap or clipping enters this certificate.
        unambiguous = (finite_weight & jnp.all(jnp.isfinite(derivative))
            & (jnp.linalg.norm(projected_derivative)
               <= config.slope_floor*jnp.maximum(1., jnp.linalg.norm(restricted))))
        # Preserve a finite negative Z for diagnosis, but never certify it.
        eligible = slope_valid & unambiguous
        roots.append(omega)
        sigmas.append(sigma_value)
        residuals.append(solved.residual[0])
        projected.append(error)
        valid.append(solved.converged[0] & jnp.isfinite(sigma_value) & jnp.isfinite(error)
                     & (error < config.ftol) & eligible)
        for name in diagnostics:
            value = vector if name == 'vectors' else getattr(solved, name)[0]
            if name == 'weight':
                value = jnp.where(unambiguous, value, jnp.nan)
            elif name == 'branch_valid':
                value = value & eligible
            diagnostics[name].append(value)
    result = dict(roots=jnp.stack(roots), sigma=jnp.stack(sigmas), residual=jnp.stack(residuals),
                  projected_residual=jnp.stack(projected), converged=jnp.stack(valid))
    result.update({name: jnp.stack(values, axis=1 if name == 'vectors' else 0)
                   for name, values in diagnostics.items()})
    return result
