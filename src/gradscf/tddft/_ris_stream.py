"""Live minimal fits with a global metric and bounded three-center panels."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ..integrals.basis.types import BasisParameters, BasisTopology
from ..integrals.molecular.density_fitting import make_auxiliary_plan, unpack_factors
from ..scf._pytree import pytree_dataclass


@pytree_dataclass(static_fields=("orbital", "auxiliary", "device", "terms",
                                "rows", "columns", "workspace"))
@dataclass(frozen=True)
class StreamedFit:
    """The metric and basis parameters are dynamic leaves, never cached host values."""

    orbital: BasisTopology
    auxiliary: BasisTopology
    device: str
    terms: tuple
    rows: int
    columns: int
    workspace: int
    parameters: BasisParameters
    aux_parameters: BasisParameters
    whitener: jax.Array

    def dual(self, rhs):
        """Apply the complete metric pseudoinverse without forming it."""
        w = self.whitener
        flat = rhs.reshape(w.shape[1], -1)
        projected = jnp.matmul(w, flat, precision="highest")
        return jnp.matmul(w.T, projected, precision="highest").reshape(rhs.shape)

    def panels(self):
        return tuple((weight, make_auxiliary_plan(
            self.orbital, self.auxiliary, omega=omega, integral_device=self.device
        ).geometry_panels(self.parameters, self.aux_parameters, max_rows=self.rows))
                     for omega, weight in self.terms)


def stream_fit(orbital, params, aux, device, budget, chunk, *, exchange, rsh=None):
    """Size raw AO panels and a strip of the occupied half transform."""
    top, p = aux
    terms = ((0., 1.),)
    if rsh is not None:
        omega, lr, sr = rsh
        terms = tuple((w, a) for w, a in ((0., sr), (omega, lr-sr)) if a)
    plans = [(make_auxiliary_plan(orbital, top, omega=w, integral_device=device), a)
             for w, a in terms]
    n, q = orbital.nao, top.nao
    shell = max(plans[0][0]._auxiliary_shell_widths())
    # A complete shell must fit. Charge packed/mixed raw rows, the AO tile
    # and its projection, plus simultaneous primal and dual column strips.
    panel = 8 * (4*n*n + 2*n)
    strip = 8 * 4*q*n
    rows = min(q, max(shell, min(chunk, budget//(10*panel))))
    columns = min(n, chunk, max(1, budget//(10*strip))) if exchange else 0
    workspace = rows*panel + columns*strip
    if workspace + 8*8*q*q > budget:
        raise ValueError("RIS memory budget cannot fit the metric and one native shell panel.")
    metric = sum(a*plan.geometry_metric(params, p) for plan, a in plans)
    # Apply the identical rank policy as the resident fit. Mix the 2c
    # interactions before forming W and the 3c interactions before projection.
    w = plans[0][0]._whiten_geometry(metric, jnp.eye(q, dtype=metric.dtype),
                                     1.e-12, omega=0. if rsh is None else rsh[0])
    return StreamedFit(orbital, top, device, terms, rows, columns, workspace,
                       params, p, w)


def streamed_action(fit, co, cv, alpha, *, exchange):
    """Accumulate J or K over the original auxiliary ordering.

    Apply M^+ to the auxiliary charges for J, or to a strip of T_P Co
    for K. Contract the result with a second pass over the *raw* panels.
    No slice of the metric is ever inverted separately.
    """
    from .lowrank_response import _exchange_back, _packed_exchange_a, _swap_rows

    n, no = co.shape
    q = fit.auxiliary.nao
    sources = fit.panels()

    def reduce(initial, body):
        value = initial
        for group in range(len(sources[0][1])):
            ids = jnp.asarray(sources[0][1][group].indices)

            def step(i, acc):
                packed = sum(a*buckets[group].read(i) for a, buckets in sources)
                return body(acc, ids[i], unpack_factors(packed, n))

            value = jax.lax.fori_loop(0, len(ids), jax.checkpoint(step), value)
        return value

    def coulomb(x):
        t = x @ cv.T

        def charges(acc, rows, b):
            rho = jnp.einsum("Qpi,nip->Qn", b @ co, t, precision="highest")
            return acc.at[rows].add(rho)

        rho = fit.dual(reduce(jnp.zeros((q, len(x)), t.dtype), charges))

        def project(acc, rows, b):
            return acc + jnp.einsum("Qpi,Qn->nip", b @ co, rho[rows], precision="highest")

        return 2 * (reduce(jnp.zeros_like(t), project) @ cv)

    def apply(x, bottom_density=False, bottom_projection=False, *, y=None):
        pair = y is not None
        if not exchange:
            j = coulomb(x+y if pair else x)
            return (j, j) if pair else j

        values = jnp.concatenate((x, y), axis=0) if pair else x
        t = values @ cv.T
        same = bottom_density == bottom_projection
        # An A-only product can apply both occupied projections before
        # mixing auxiliary rows. B additionally needs the open AO leg.
        oo_only = same and not pair
        length = no if oo_only else n
        width = min(no, fit.columns*n//length)
        count = (no+width-1)//width
        padded = jnp.pad(co, ((0, 0), (0, count*width-no)))

        def step(i, out):
            c = jax.lax.dynamic_slice_in_dim(padded, i*width, width, axis=1)

            def transform(acc, rows, b):
                left = b @ c
                return acc.at[rows].add(co.T @ left if oo_only else left)

            half = reduce(jnp.zeros((q, length, width), t.dtype), transform)
            dual = fit.dual(half)

            def contract(acc, rows, b):
                left = dual[rows]
                if pair or same:
                    oo = left.swapaxes(1, 2)
                    if not oo_only:
                        oo = oo @ co
                    acc = acc + _packed_exchange_a(b, oo, t)
                if pair or not same:
                    cross = jnp.einsum("Qqi,njq->Qjni", left, t, precision="highest")
                    k = _exchange_back(b @ co, cross)
                    acc = acc + (_swap_rows(k) if pair else k)
                return acc

            ao = reduce(jnp.zeros((len(t), width, n), t.dtype), contract)
            return jax.lax.dynamic_update_slice_in_dim(out, ao @ cv, i*width, axis=1)

        initial = jnp.zeros((len(t), count*width, cv.shape[1]), t.dtype)
        out = jax.lax.fori_loop(0, count, jax.checkpoint(step), initial)
        out = -alpha*out[:, :no]
        return (out[:len(x)], out[len(x):]) if pair else out

    return apply
