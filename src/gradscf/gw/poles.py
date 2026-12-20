"""Real molecular direct-RPA screening, with spectral primal/implicit response."""
from __future__ import annotations

from math import isqrt
import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap
from ..solvers.linear import factor_shifted, solve_shifted


def _rpa_matrices(mo_energy, b_ov, b_mn, *, eta=None):
    energy, ov, mn = map(jnp.asarray, (mo_energy, b_ov, b_mn))
    if energy.ndim != 1 or ov.ndim != 3 or mn.ndim != 3:
        raise ValueError('Expected energies (n,), OV factors (P,i,a) and MO factors (P,m,n)')
    if any(jnp.iscomplexobj(x) for x in (energy, ov, mn)):
        raise NotImplementedError('RPA resolvent requires real molecular inputs')
    nocc, nvirt = ov.shape[1:]
    if energy.size != nocc+nvirt or mn.shape[0] != ov.shape[0] or mn.shape[1] != mn.shape[2]:
        raise ValueError('Incompatible RPA energy/factor shapes')
    gaps = (energy[nocc:][None, :]-energy[:nocc, None]).reshape(-1)
    if eta is not None:
        gaps = gaps - 1j*jnp.asarray(eta)
    transition = ov.reshape(ov.shape[0], nocc*nvirt) * jnp.sqrt(gaps)[None, :]
    matrix = jnp.diag(gaps**2)+4*(transition.T @ transition)
    coupling = transition.T @ mn.reshape(mn.shape[0], mn.shape[1]**2)
    return matrix, coupling


def _transition_operator(gaps, matrix):
    scale = 2*jnp.sqrt(gaps)
    return jnp.diag(gaps**2)+scale[:, None]*matrix*scale, scale


def transition_poles(gaps, matrix, pair):
    """Real restricted dRPA modes and ordered couplings from OV blocks."""
    operator, scale = _transition_operator(gaps, matrix)
    eigenvalues, u = jnp.linalg.eigh(operator)
    return jnp.sqrt(eigenvalues), (u.T*scale) @ pair


def contour_frame(gaps, matrix, pair, grid):
    """Numerical on-shell correction and its first state linearization only.

    In a frozen eigenframe of M, Q(M) = sum_j w_j/pi (M + nu_j² I)^-1
    is diagonal. Its variation is the sum of -R_j dM R_j, including
    off-diagonal terms at coincident eigenvalues. The grid is fixed.
    """
    operator, scale = _transition_operator(gaps, matrix)
    values, u = jnp.linalg.eigh(jax.lax.stop_gradient(operator))
    projected = u.T @ operator @ u
    vertices = (u.T*scale) @ pair
    nu, wt = grid
    inv = 1/(values[:, None]+nu**2)
    weighted = inv*(wt/jnp.pi)
    q = weighted.sum(axis=1)

    @jax.custom_jvp
    def apply_grid(m, b):
        return q[:, None]*b

    @apply_grid.defjvp
    def apply_jvp(primals, tangents):
        m, b = primals
        dm, db = tangents
        dq = -(weighted @ inv.T)*dm
        return apply_grid(m, b), q[:, None]*db + dq @ b

    return projected, values, vertices, apply_grid(projected, vertices)


def contour_contraction(frame, z, sign, blocks=1):
    """Combine both terms of the finite-grid subtraction before summing poles."""
    matrix, values, right, integrated = frame

    def contract(args):
        freq, s, b, q = args
        left = (.5*s)*b + freq*q
        return -_projected_contraction(matrix, values, left, b, freq**2)

    if blocks == 1:
        return contract((z, sign, right, integrated))

    def panels(b):
        return b.reshape(values.size, blocks, -1).swapaxes(0, 1)

    inputs = (z.reshape(blocks, -1), sign.reshape(blocks, -1), panels(right), panels(integrated))
    return jax.lax.map(jax.checkpoint(contract), inputs).ravel()


def rpa_pole_expansion(mo_energy, b_ov, b_mn):
    """Reference pole representation; individual eigenbasis AD is not promised."""
    matrix, coupling = _rpa_matrices(mo_energy, b_ov, b_mn)
    values, vectors = jnp.linalg.eigh(matrix)
    nmo = b_mn.shape[1]
    return jnp.sqrt(values), (2*vectors.T @ coupling).reshape(values.size, nmo, nmo)


def screened_w_imag_poles(poles, couplings, frequencies):
    poles, couplings, frequencies = map(jnp.asarray, (poles, couplings, frequencies))
    weights = -1/(poles[None, :]**2+frequencies[:, None]**2)
    return jnp.einsum('wl,lmn->wmn', weights, couplings**2)


def screened_w_real_poles(poles, couplings, frequencies, *, eta=1e-3):
    poles, couplings, frequencies = map(jnp.asarray, (poles, couplings, frequencies))
    weights = -1/(poles[None, :]**2-(frequencies[:, None]+1j*eta)**2)
    return jnp.einsum('wl,lmn->wmn', weights, couplings**2)


def rpa_resolvent(mo_energy, b_ov, b_mn, *, eta=0.):
    """Prepare M and G once: Wc(z)[mn] = -4 G_mn.T (M-z^2 I)^-1 G_mn.

    The real-axis model preserves rho_response_real's asymmetric 2i*eta
    convention: d=gap-i*eta, z=omega+i*eta, M=diag(d**2)+4*T.T@T,
    T=B_ov*sqrt(d). Both models and the broadening are cached together.
    The returned MO-pair values are the diagonal of the pair-space quadratic
    form, not its full four-index matrix. Eigenvectors are cached exclusively
    for solving; the shared solver differentiates the matrix equation itself.
    """
    matrix, coupling = _rpa_matrices(mo_energy, b_ov, b_mn)
    model = dict(matrix=matrix, coupling=coupling, factorization=factor_shifted(matrix))
    if isinstance(eta, (int, float)) and eta == 0:
        retarded = dict(model)
    else:
        retarded_matrix, retarded_coupling = _rpa_matrices(mo_energy, b_ov, b_mn, eta=eta)
        retarded = dict(matrix=retarded_matrix, coupling=retarded_coupling,
                        factorization=factor_shifted(retarded_matrix))
    return dict(model, retarded=retarded, eta=jnp.asarray(eta))


@custom_vmap
def _certified(flags):
    """A single conservative solve choice across all external QP lanes."""
    return jnp.all(flags)


@_certified.def_vmap
def _certified_vmap(axis_size, in_batched, flags):
    # Keeping this predicate unbatched avoids evaluating every dense fallback
    # under vmap. A single uncertain bound sends all lanes to checked solves.
    return _certified(flags), False


def _projected_contraction(matrix, values, left, right, shifts):
    """A common shift or one shift per column in a stopped spectral frame."""
    def action(x):
        return matrix @ x - shifts*x

    def solve(_, rhs):
        return rhs / (values[:, None]-shifts)

    x = jax.lax.custom_linear_solve(action, right.astype(jnp.result_type(right, shifts)),
                                    solve=solve, transpose_solve=solve)
    return jnp.sum(left*x, axis=0)


def _screened_w_resolvent(model, shifts, pairs=None):
    """Evaluate a whole frequency grid in one spectral projection.

    For X=V Y, P=V^-1 G and Y_i=P_i/(d_i-s), bound the physical residual
    ||(M-s) X-G||_F by ||V P-G||_F + sum_i ||(MV-VD)_i|| ||Y_i||.
    The ordinary checked solver handles inconclusive bounds and bad frames.
    The response uses the full V^-1 M V, including degenerate off-diagonals.
    """
    coupling, state = model['coupling'], model['factorization']
    # A failed complex eigenbasis may itself contain NaNs. Zero cotangents
    # from the unused projection must not contaminate a dense-solve VJP.
    d = state.values
    v = jnp.where(state.spectral_valid, state.vectors, 0.)
    inv = (v.T if state.inverse_vectors is None
           else jnp.where(state.spectral_valid, state.inverse_vectors, 0.))
    right = inv @ coupling
    left = right if state.inverse_vectors is None else v.T @ coupling
    mv = state.matrix @ v
    defect = jnp.linalg.norm(mv-v*d, axis=0)
    error = v @ right-coupling
    if pairs is None:
        estimate = (jnp.linalg.norm(error)
                    + (1/jnp.abs(d-shifts[:, None])) @ (defect*jnp.linalg.norm(right, axis=1)))
        scale = jnp.linalg.norm(coupling)
    else:
        # Each shift requests just one column of the MO-pair quadratic form.
        estimate = (jnp.linalg.norm(error, axis=0)[pairs]
                    + defect @ jnp.abs(right[:, pairs]/(d[:, None]-shifts)))
        scale = jnp.linalg.norm(coupling, axis=0)[pairs]
    valid = _certified(state.spectral_valid & jnp.isfinite(estimate)
                       & (estimate <= 1e-13 + 1e-11*scale))

    def projected():
        matrix = inv @ mv
        if pairs is not None:
            return _projected_contraction(matrix, d, left[:, pairs], right[:, pairs], shifts)
        return jax.vmap(lambda s: _projected_contraction(matrix, d, left, right, s))(shifts)

    def checked():
        def one(s, b):
            return jnp.sum(b*solve_shifted(state, b, s), axis=0)
        if pairs is not None:
            return jax.lax.map(lambda args: one(*args), (shifts, coupling[:, pairs].T))
        return jax.lax.map(lambda s: one(s, coupling), shifts)

    flat = -4*jax.lax.cond(valid, projected, checked)
    if pairs is not None:
        return flat
    nmo = isqrt(coupling.shape[1])
    return flat.reshape((shifts.shape[0], nmo, nmo))


def screened_w_imag_resolvent(model, frequencies):
    return _screened_w_resolvent(model, -jnp.asarray(frequencies)**2)


def spin_retarded_resolvent(channels, vertices, eta):
    """Share one retarded RPA factorization across two real spin frames.

    Per spin, Pi = -T (diag(d²) - z² I)^-1 T.T with T=B sqrt(2d),
    d=gap-i*eta and z=omega+i*eta. The pair vertices may be ordered.
    The spectral frame V is a stopped numerical coordinate system. Keep
    V^-1 M V live so implicit response includes the full off-diagonal dM
    even at repeated eigenvalues, without differentiating eigenvectors.
    """
    gaps, panels = [], []
    for energy, ov, _ in channels:
        no = ov.shape[1]
        gaps.append((energy[None, no:]-energy[:no, None]).reshape(-1))
        panels.append(ov.reshape(ov.shape[0], -1))
    d = jnp.concatenate(gaps) - 1j*eta
    t = jnp.concatenate(panels, axis=1)*jnp.sqrt(2*d)
    state = factor_shifted(jnp.diag(d**2) + t.T @ t)
    inverse, vectors = state.inverse_vectors, state.vectors
    matrix = inverse @ state.matrix @ vectors
    left, right = vectors.T @ t.T, inverse @ t.T

    def project(v):
        return dict(projected_matrix=matrix, values=state.values, eta=eta,
                    dual=left @ v["b_pm"].reshape(t.shape[0], -1),
                    coupling=right @ v["b_mp"].reshape(t.shape[0], -1))

    return state.spectral_valid, tuple(project(v) for v in vertices)


def screened_w_real_resolvent(model, frequencies, *, pairs=None):
    shifts = (jnp.asarray(frequencies)+1j*model['eta'])**2
    if "projected_matrix" in model:
        return -_projected_contraction(model["projected_matrix"], model["values"],
                                       model["dual"][:, pairs], model["coupling"][:, pairs], shifts)
    return _screened_w_resolvent(model['retarded'], shifts, pairs)
