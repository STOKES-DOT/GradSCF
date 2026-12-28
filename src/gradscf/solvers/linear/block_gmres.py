"""Restarted, right-preconditioned block GMRES for real matrix-free actions."""
import jax
import jax.numpy as jnp

from .._gram import _gram


def block_gmres_workspace_elements(n, restart, nrhs, *, shifted=False, recycle_size=0):
    """Estimate scalar slots for Arnoldi, image QR, scratch panels and recycling."""
    q = nrhs if shifted else 1
    panels = (1 + 2*q)*min(n, restart) + 12 + 8*q
    return n*nrhs*panels + 4*q*nrhs**2 + 2*n*min(n, recycle_size)


def _orthogonal_panel(panel, width, history=None):
    """Two-pass block Gram-Schmidt with deflation and zero-padded output.

    Transform any companion by the same column operations as the first array.
    For image QR this maintains A P = C with orthonormal nonzero columns of C.
    """
    def remove(values, basis):
        coefficients = _gram(basis[0], values[0])
        return tuple(v - b @ coefficients for v, b in zip(values, basis))

    def factor(values):
        cutoff = 64*jnp.finfo(values[0].dtype).eps*jnp.linalg.norm(values[0], axis=0)
        if history is not None:
            values = remove(values, history)

        def normalize(i, output):
            column = tuple(x[:, i] for x in values)
            if output:
                for _ in range(2):
                    coeff = jnp.sum(output[0] * column[0][:, None], axis=0)
                    column = tuple(v - jnp.sum(b * coeff, axis=1)
                                   for v, b in zip(column, output))
            length = jnp.linalg.norm(column[0])
            keep = jnp.isfinite(length) & (length > cutoff[i])
            inverse = 1. / jnp.where(keep, length, 1.)
            return keep, tuple(jnp.where(keep, v * inverse, 0.) for v in column)

        # Small fixed panels need no dynamic scatter or loop condition.
        # Keeping a deflated slot zero preserves the same trial span.
        if width <= 4 and values[0].shape[1] == width:
            columns, output = [], ()
            for i in range(width):
                columns.append(normalize(i, output)[1])
                output = tuple(jnp.stack(col, axis=1) for col in zip(*columns))
            return output

        empty = tuple(jnp.zeros_like(x[:, :width]) for x in values)

        def add(state):
            i, count, output = state
            keep, column = normalize(i, output)
            updated = tuple(u.at[:, count].set(v) for u, v in zip(output, column))
            return i + 1, count + keep.astype(jnp.int32), updated

        return jax.lax.while_loop(
            lambda s: (s[0] < values[0].shape[1]) & (s[1] < width),
            add, (0, jnp.int32(0), empty))[2]

    # Reproject *after* normalizing the panel. Nearly dependent columns can
    # amplify roundoff along the old basis by many orders of magnitude.
    result = factor(panel)
    return factor(result) if history is not None else result


def block_gmres(action, rhs, *, config, preconditioner=None, initial=None,
                shifts=None, metric=None, gauges=None, recycle_size=0):
    """Solve A X = B or A X + M X diag(shifts) = B with shared trials.

    All actions, including the common right preconditioner, take (n, p)
    panels. Each of the p solutions minimizes its residual over **all** trial
    columns. For distinct shifts, the common A Z and M Z feed separate image
    QR updates. A missing metric means identity. Optional gauges=(L, R) with
    shape (n, p, r) add L[:, j] @ R[:, j].T to operator j. Restart counts block steps
    and maxiter counts restart cycles. Call inside an opaque numerical solve.

    Return solutions, true residual norms and validity per column. With
    recycle_size > 0 also return physical search directions, padded by zeros.
    """
    rhs = jnp.asarray(rhs)
    n, p = rhs.shape
    steps = min(config.restart, n)
    shifted = shifts is not None
    if gauges is not None:
        left, right = (jnp.asarray(x, dtype=rhs.dtype) for x in gauges)
        if (not shifted or left.ndim != 3 or left.shape[:2] != rhs.shape
                or left.shape != right.shape):
            raise ValueError("Expected shifted gauges (left, right) with shape (n, p, r)")
    if shifted:
        shifts = jnp.asarray(shifts, dtype=rhs.dtype)
        if shifts.shape != (p,):
            raise ValueError("Expected one shift per RHS column")
        if metric is None:
            metric = lambda x: x
    scale = jnp.max(jnp.abs(rhs), axis=0)
    scale = jnp.where(scale > 0., scale, 1.)
    rhs_norm = jnp.linalg.norm(rhs / scale, axis=0)
    target = config.atol / scale + config.rtol * rhs_norm
    slots = min(n, recycle_size)
    empty = jnp.zeros((n, steps*p), rhs.dtype)

    def shifted_image(ax, mx, x):
        image = ax + mx*shifts
        if gauges is not None:
            dots = jnp.einsum("npr,np->pr", right, x)
            image = image + jnp.einsum("npr,pr->np", left, dots)
        return image

    def check(x):
        image = action(x)
        if shifted:
            image = shifted_image(image, metric(x), x)
        residual = (rhs - image) / scale
        norms = jnp.linalg.norm(residual, axis=0)
        margin = 32*jnp.finfo(rhs.dtype).eps*(rhs_norm + jnp.linalg.norm(image/scale, axis=0))
        valid = (jnp.all(jnp.isfinite(x), axis=0) & jnp.isfinite(norms)
                 & (norms <= target + margin))
        return residual, norms, valid

    def record(storage, trial):
        if not slots:
            return storage

        def store(state):
            i, count, cache = state
            length = jnp.linalg.norm(trial[:, i])
            keep = (length > 0.) & jnp.isfinite(length)
            vector = trial[:, i] / jnp.where(keep, length, 1.)
            return (i + 1, count + keep.astype(jnp.int32),
                    cache.at[:, count].set(jnp.where(keep, vector, 0.)))
        return jax.lax.while_loop(lambda s: (s[0] < p) & (s[1] < slots),
                                  store, (0, *storage))[1:]

    def step(state):
        i, basis, qr, frontier, delta, residual, storage = state
        offset = i*p
        basis = jax.lax.dynamic_update_slice_in_dim(basis, frontier, offset, axis=1)
        z = frontier if preconditioner is None else preconditioner(frontier)
        az = action(z)
        if shifted:
            mz = metric(z)
            # Each shifted image uses every column of the same z panel.
            def image_qr(j, hist):
                image = az + shifts[j]*mz
                if gauges is not None:
                    image = image + left[:, j] @ (right[:, j].T @ z)
                return _orthogonal_panel((image, z), p, hist)

            c, directions = jax.vmap(image_qr)(jnp.arange(p), qr)
            coefficients = jnp.einsum("jnk,nj->jk", c, residual)
            increment = lambda block: jnp.einsum("jnk,jk->nj", block, coefficients)
        else:
            c, directions = _orthogonal_panel((az, z), p, qr)
            coefficients = _gram(c, residual)
            increment = lambda block: block @ coefficients

        delta = delta + increment(directions)
        residual = residual - increment(c)
        qr = tuple(jax.lax.dynamic_update_slice_in_dim(
            old, new, offset, axis=old.ndim-1) for old, new in zip(qr, (c, directions)))
        # With a general metric, residuals may contain new directions outside
        # the unshifted Arnoldi space. Complete their span on stagnation.
        active = jnp.linalg.norm(residual, axis=0) > .1*target

        def extend():
            candidates = az
            if shifted:
                images = shifted_image(az, mz, z)
                candidates = jnp.concatenate((jnp.where(active, residual, 0.), images), axis=1)
            return _orthogonal_panel((candidates,), p, (basis,))[0]

        frontier = jax.lax.cond((i+1 < steps) & jnp.any(active), extend,
                                lambda: jnp.zeros_like(frontier))
        return i + 1, basis, qr, frontier, delta, residual, record(storage, z)

    def restart(state):
        cycle, x, residual, norms, valid, storage, _ = state
        residual = jnp.where(valid, 0., residual)
        frontier, = _orthogonal_panel((residual,), p)
        shape = (p, *empty.shape) if shifted else empty.shape
        blank = jnp.zeros(shape, rhs.dtype)
        _, _, _, _, delta, _, storage = jax.lax.while_loop(
            lambda s: jnp.any(s[3] != 0.), step,
            (0, empty, (blank, blank), frontier, jnp.zeros_like(rhs), residual, storage))
        x = x + delta * scale
        r, measured, passed = check(x)
        return cycle + 1, x, r, measured, passed, storage, jnp.any(measured < norms)

    storage = jnp.int32(0), jnp.zeros((n, slots), rhs.dtype)
    if initial is None:
        # One certification even on an all-zero block checks A(0).
        x = jnp.zeros_like(rhs)
        data = rhs / scale, rhs_norm, jnp.zeros(p, dtype=bool)
    else:
        x = jnp.asarray(initial, dtype=rhs.dtype)
        data = check(x)
    _, x, _, norms, valid, storage, _ = jax.lax.while_loop(
        lambda s: (s[0] < config.maxiter) & ~jnp.all(s[4]) & s[6],
        restart, (0, x, *data, storage, True))
    result = x, norms * scale, valid
    return (*result, storage[1]) if slots else result
