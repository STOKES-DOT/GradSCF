"""Factorized static BSE actions with bounded screening right-hand sides."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from ..solvers import LinearOperator
from ..solvers.diagnostics import require_converged_derivative
from ..gw.screened import apply_static_screening, solve_static_screening
from .space import SpinBSESpace


def build_tda_operator(
    qp_energy, mo_factors, space, screening, *, singlet=True, block_size=16
):
    if isinstance(space, SpinBSESpace):
        return _spin_operators(qp_energy, mo_factors, space, screening,
                               singlet=singlet, block_size=block_size, tda=True)[0]
    qp, l = jnp.asarray(qp_energy), jnp.asarray(mo_factors)
    if qp.shape != (space.nmo,) or l.ndim != 3 or l.shape[1:] != (space.nmo, space.nmo):
        raise ValueError("BSE energy/factor shapes do not match the orbital space")
    if jnp.iscomplexobj(qp) or jnp.iscomplexobj(l):
        raise NotImplementedError("Molecular TDA-BSE currently requires real inputs")
    if screening.naux != l.shape[0]:
        raise ValueError("Screening and factors have different auxiliary dimensions")
    if not space.size or block_size < 1:
        raise ValueError("BSE requires nonempty transitions and a positive block_size")
    oi, va = np.asarray(space.occupied), np.asarray(space.virtual)
    no, nv = len(space.occupied), len(space.virtual)
    loo = l[:, oi[:, None], oi[None, :]]
    gap = qp[va][None, :] - qp[oi][:, None]
    # Spin-conserving BSE adds charge exchange once across both spins.
    diagonal = gap.astype(jnp.result_type(qp, l))
    if singlet:
        lov = l[:, oi[:, None], va[None, :]]
        diagonal = diagonal + 2.0 * jnp.sum(lov**2, axis=0)
    # With a small occupied space, move the symmetric inverse dielectric
    # to the occupied side once. Keep one Qoo panel and no screened Qvv.
    screen_occupied = screening.direct and no <= min(nv, block_size)
    if screen_occupied:
        loo = apply_static_screening(screening, loo)
    diag_oo = jnp.diagonal(loo, axis1=1, axis2=2)
    for start in range(0, nv, block_size):
        vb = va[start : start + block_size]
        pairs = l[:, vb, vb]
        if not screen_occupied:
            pairs = apply_static_screening(screening, pairs)
        diagonal = diagonal.at[:, start : start + block_size].add(
            -jnp.einsum("Pi,Pa->ia", diag_oo, pairs)
        )

    # Spectral closure conversion lifts inexact leaves, not boolean tracers.
    # Capture a floating gate; recover the original validity inside each action.
    screening = replace(screening, valid=screening.valid.astype(jnp.result_type(l, 1.0)))

    @jax.checkpoint
    def direct_block(x, virtual_pairs):
        state = replace(screening, valid=screening.valid != 0)
        # Contract before screening: RHS is (naux,nocc,block,nvec), not
        # (naux,nvir,nvir). Rematerialize these temporaries in reverse mode.
        if no * x.shape[-1] <= nv:
            rhs = jnp.einsum("Pab,jbk->Pjak", virtual_pairs, x)
            if not screen_occupied:
                rhs = solve_static_screening(state, rhs).solution
            return jnp.einsum("Pij,Pjak->iak", loo, rhs)
        # Wide Davidson blocks use fewer RHS by screening a bare pair slab.
        # Auxiliary blocking also bounds the subsequent trial-vector workspace.
        screened = (virtual_pairs if screen_occupied else
                    apply_static_screening(state, virtual_pairs))
        out = jnp.zeros((no, virtual_pairs.shape[1], x.shape[-1]), dtype=x.dtype)
        for start in range(0, l.shape[0], block_size):
            partial = jnp.einsum("Pab,jbk->Pjak", screened[start:start+block_size], x)
            out += jnp.einsum("Pij,Pjak->iak", loo[start:start+block_size], partial)
        return out

    def apply(values):
        x = values.reshape(no, nv, -1)
        y = gap[:, :, None] * x.astype(jnp.result_type(x, l))
        if singlet:
            charge = jnp.einsum("Pjb,jbk->Pk", lov, x)
            y = y + 2.0 * jnp.einsum("Pia,Pk->iak", lov, charge)
        for start in range(0, nv, block_size):
            pairs = l[:, va[start : start + block_size, None], va[None, :]]
            y = y.at[:, start : start + block_size, :].add(-direct_block(x, pairs))
        return require_converged_derivative(y.reshape(space.size, -1), screening.valid != 0)

    return LinearOperator(
        (space.size, space.size),
        jnp.result_type(qp, l),
        lambda x: apply(x[:, None])[:, 0],
        diagonal=diagonal.reshape(-1),
        matmat=apply,
    )


def build_bse_operators(
    qp_energy, mo_factors, space, screening, *, singlet=True, block_size=16
):
    """Return A/B actions with bounded occupied-side screening.

    B[ia,jb] = kappa (ia|jb) - W[ib,aj]. Reuse the screened diagonal
    panel when all occupied-virtual pairs fit. Otherwise stream blocks.
    """
    if isinstance(space, SpinBSESpace):
        return _spin_operators(qp_energy, mo_factors, space, screening,
                               singlet=singlet, block_size=block_size, tda=False)
    a = build_tda_operator(
        qp_energy, mo_factors, space, screening, singlet=singlet, block_size=block_size
    )
    l = jnp.asarray(mo_factors)
    oi, va = np.asarray(space.occupied), np.asarray(space.virtual)
    lov = l[:, oi[:, None], va[None, :]]
    return a, _build_b_operator(a, lov, space, screening, singlet, block_size)


def _build_b_operator(a, lov, space, screening, singlet, block_size):
    naux, no, nv = lov.shape
    vertex = lov.reshape(naux, space.size)
    diagonal = (2.0 * jnp.sum(vertex**2, axis=0) if singlet
                else jnp.zeros(space.size, dtype=lov.dtype))
    # The diagonal already needs epsilon^-1 L_ov. Retain at most one
    # direct-solve panel for W[ib,aj]. Bare exchange still uses lov.
    cache = screening.direct and space.size <= block_size
    direct_vertex = lov
    for start in range(0, space.size, block_size):
        pairs = vertex[:, start : start + block_size]
        screened = apply_static_screening(screening, pairs)
        if cache:
            direct_vertex = screened.reshape(lov.shape)
        diagonal = diagonal.at[start : start + block_size].add(
            -jnp.sum(pairs * screened, axis=0)
        )

    screening = replace(screening, valid=screening.valid.astype(jnp.result_type(lov, 1.0)))

    @jax.checkpoint
    def direct_block(x, occupied_virtual_pairs):
        state = replace(screening, valid=screening.valid != 0)
        if no * x.shape[-1] <= nv:
            rhs = jnp.einsum("Pib,jbk->Pijk", occupied_virtual_pairs, x)
            if not cache:
                rhs = solve_static_screening(state, rhs).solution
            return jnp.einsum("Pja,Pijk->iak", lov, rhs)
        screened = (occupied_virtual_pairs if cache else
                    apply_static_screening(state, occupied_virtual_pairs))
        out = jnp.zeros((occupied_virtual_pairs.shape[1], nv, x.shape[-1]), dtype=x.dtype)
        for start in range(0, naux, block_size):
            partial = jnp.einsum("Pib,jbk->Pijk", screened[start:start+block_size], x)
            out += jnp.einsum("Pja,Pijk->iak", lov[start:start+block_size], partial)
        return out

    def apply(values):
        x = values.reshape(no, nv, -1)
        if singlet:
            charge = jnp.einsum("Pjb,jbk->Pk", lov, x)
            y = 2.0 * jnp.einsum("Pia,Pk->iak", lov, charge)
        else:
            y = jnp.zeros_like(x, dtype=jnp.result_type(lov, x))
        for start in range(0, no, block_size):
            y = y.at[start : start + block_size].add(
                -direct_block(x, direct_vertex[:, start : start + block_size])
            )
        return require_converged_derivative(y.reshape(space.size, -1), screening.valid != 0)

    return LinearOperator(
        a.shape,
        a.dtype,
        lambda x: apply(x[:, None])[:, 0],
        diagonal=diagonal,
        matmat=apply,
    )


def _spin_operators(qp, factors, space, screening, *, singlet, block_size, tda):
    """Reuse same-spin direct kernels; add one common charge-exchange action.

    A_st = delta_st (gap - W_ij,ab) + (ia_s|jb_t).
    B_st = -delta_st W_ib,aj + (ia_s|jb_t).
    No doubled spin-orbital factor tensor or dense transition kernel is built.
    """
    if singlet is not None:
        raise ValueError("Unrestricted BSE requires singlet=None (spin-conserving)")
    blocks, vertices = [], []
    for s, channel in enumerate(space.channels):
        l = jnp.asarray(factors[s])
        oi, va = jnp.asarray(channel.occupied, dtype=int), jnp.asarray(channel.virtual, dtype=int)
        lov = l[:, oi[:, None], va[None, :]]
        vertices.append(lov.reshape(l.shape[0], channel.size))
        if not channel.size:
            blocks.append((None, None))
            continue
        a = build_tda_operator(qp[s], l, channel, screening, singlet=False,
                               block_size=block_size)
        b = None if tda else _build_b_operator(a, lov, channel, screening, False, block_size)
        blocks.append((a, b))
    vertex = jnp.concatenate(vertices, axis=1)
    exchange_diagonal = jnp.sum(vertex**2, axis=0)
    split = space.channels[0].size

    def operator(index):
        def apply(x):
            pieces = (x[:split], x[split:])
            direct = jnp.concatenate([jnp.zeros_like(piece) if block[index] is None
                                     else block[index].apply(piece)
                                     for piece, block in zip(pieces, blocks)], axis=0)
            return direct + vertex.T @ (vertex @ x)
        diagonal = jnp.concatenate([jnp.zeros(c.size, vertex.dtype) if block[index] is None
                                    else block[index].diagonal
                                    for c, block in zip(space.channels, blocks)])
        return LinearOperator((space.size, space.size), vertex.dtype, apply,
            matmat=apply, diagonal=diagonal + exchange_diagonal)
    return operator(0), None if tda else operator(1)
