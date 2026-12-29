"""Auxiliary-basis RI from native 2c/3c integrals, never from full ERIs.

With a fixed auxiliary metric and geometry, native contracted three-center
integrals support orbital coefficient and first-order exponent AD. Primitive
RI factors may also be cached at fixed exponents and projected in JAX.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
import hashlib
from numbers import Integral
import jax
import jax.numpy as jnp
import numpy as np
from gradscf.integrals.basis import BasisTopology, BasisParameters
from gradscf.integrals.plan import _validate_omega, make_plan


def _ri_device(destination, plan=None):
    """Choose a preparation device without initializing CUDA on a CPU call."""
    policy = getattr(plan, "integral_device", "auto")
    if policy == "gpu":
        if getattr(destination, "platform", None) != "gpu":
            raise RuntimeError("Strict GPU RI requires a GPU destination.")
        return destination
    if policy == "auto" and getattr(destination, "platform", None) == "gpu":
        from ..backends.native.density_fitting import cuda_ri_available, supports_cuda_ri
        if getattr(plan, "omega", 0.):
            plan._require_cuda()
            if "rocm" in destination.client.platform_version.lower():
                raise NotImplementedError("GPU RI with positive omega requires CUDA.")
            return destination
        if plan is not None:
            top = plan.combined.topology
            if not supports_cuda_ri(top.angular_momenta, top.contraction_counts):
                return jax.devices("cpu")[0]
        if cuda_ri_available() and "rocm" not in destination.client.platform_version.lower():
            return destination
    return jax.devices("cpu")[0]


def _check_lindep(lindep):
    if not np.isfinite(lindep) or lindep <= 0:
        raise ValueError("lindep must be finite and positive.")


def _shell_widths(top):
    return tuple(nc * ((l+1)*(l+2)//2 if top.cart else 2*l+1)
                 for l, nc in zip(top.angular_momenta, top.contraction_counts))


_RI_PANEL_BYTES = 64 << 20


def _whitening_width(naux, columns, itemsize):
    """Balance the RHS columns to avoid an almost empty final solve."""
    limit = max(1, _RI_PANEL_BYTES // (naux * itemsize))
    panels = max(1, (columns + limit - 1) // limit)
    return (columns + panels - 1) // panels


def ri_whitening_workspace_bytes(naux, columns, *, itemsize=8):
    """Estimate live CUDA whitening arrays, including input and result.

    Reserve four metric arrays and allow four panel-sized buffers for
    the triangular solve, its layout conversions and compiler tuning.
    A single-panel solve already includes its input and output.
    """
    width = _whitening_width(naux, columns, itemsize)
    full = 2 * columns if width < columns else 0
    return itemsize * naux * (4*naux + full + 4*width)


def _whiten_panels(lower, rhs, *, width):
    @partial(jax.checkpoint, prevent_cse=False)
    def step(i, out):
        # Clamp the last panel on both read and write. Overlapping columns
        # are overwritten, so the transpose also counts them exactly once.
        start = jnp.minimum(i*width, rhs.shape[1]-width)
        block = jax.lax.dynamic_slice_in_dim(rhs, start, width, axis=1)
        # X.T @ L.T = B.T keeps the RHS in its native row-major layout.
        # A left solve can hoist a copy of the full table outside this loop.
        solved = jax.lax.linalg.triangular_solve(
            lower, block.T, left_side=False, lower=True, transpose_a=True).T
        return jax.lax.dynamic_update_slice_in_dim(out, solved, start, axis=1)

    panels = (rhs.shape[1] + width - 1) // width
    return jax.lax.fori_loop(0, panels, step, jnp.zeros_like(rhs))


@jax.jit
def _whiten_solve(lower, rhs):
    from jax.scipy.linalg import solve_triangular

    dtype = jnp.result_type(lower, rhs)
    lower, rhs = lower.astype(dtype), rhs.astype(dtype)
    width = _whitening_width(*rhs.shape, rhs.dtype.itemsize)
    if width == rhs.shape[1]:
        return solve_triangular(lower, rhs, lower=True)
    return jax.lax.platform_dependent(
        lower, rhs, cuda=partial(_whiten_panels, width=width),
        default=partial(solve_triangular, lower=True))


def _metric_roundoff(values):
    return 32 * jnp.finfo(values.dtype).eps * jnp.max(jnp.abs(values))


@partial(jax.custom_jvp, nondiff_argnums=(4,))
def _range_maps(metric, values, vectors, cutoff, with_projector):
    """Truncated inverse root F, its projector P and H = sqrt(A) P + I - P.

    Only the symmetric metric is an independent input. Its stopped spectral
    decomposition supplies a numerical basis for the primal and implicit solves.
    """
    del metric
    keep = values > cutoff
    root = jnp.sqrt(jnp.where(keep, values, 1.))

    def matrix(diagonal):
        return (vectors * diagonal) @ vectors.T

    # Only derivative calls need two additional square matrices.
    f = matrix(keep / root)
    return (f, matrix(keep), matrix(root)) if with_projector else f


@_range_maps.defjvp
def _range_maps_jvp(with_projector, primals, tangents):
    """Differentiate the whole retained subspace, including its rotations."""
    metric, values, vectors, cutoff = primals
    f, p, h = _range_maps(*primals, True)
    resolved = jnp.min(jnp.abs(values - cutoff)) > _metric_roundoff(values)
    if not isinstance(resolved, jax.core.Tracer) and not bool(resolved):
        raise ValueError("RI derivative is undefined at an unresolved metric cutoff.")
    da = tangents[0] * jnp.where(resolved, 1., jnp.nan)
    keep = values > cutoff
    identity = jnp.eye(len(values), dtype=values.dtype)
    q = identity - p

    def solve(action, rhs, denominators):
        # Differentiate the operator in subsequent JVPs, never its eigenvectors.
        def inverse(_, b):
            return vectors @ ((vectors.T @ b @ vectors) / denominators) @ vectors.T
        return jax.lax.custom_linear_solve(action, rhs, solve=inverse, symmetric=True)

    # Differentiate AP = PA. Only cross-subspace gaps occur. The two
    # diagonal blocks of dP vanish, so impose identity there even at ties.
    def projector_action(x):
        comm = metric @ x - x @ metric
        return p @ comm @ q - q @ comm @ p + p @ x @ p + q @ x @ q

    gaps = jnp.where(keep[:, None] != keep, jnp.abs(values[:, None] - values), 1.)
    cross = p @ da @ q
    dp = solve(projector_action, cross + cross.T, gaps)
    # Within P, H dH + dH H = P dA P. Restore off-diagonal blocks of
    # both spectral functions by differentiating the moving projector.
    roots = jnp.sqrt(jnp.where(keep, values, 1.))
    block = solve(lambda x: h @ x + x @ h, p @ da @ p, roots[:, None] + roots)
    df = -f @ block @ f + f @ dp + dp @ f
    if not with_projector:
        return f, df
    dh = block + (h - identity) @ dp + dp @ (h - identity)
    return (f, p, h), (df, dp, dh)


def _range_whitener(metric, lindep):
    """Symmetric spectral whitening with a fixed array shape at any rank."""
    metric = .5 * (metric + metric.T)
    values, vectors = jnp.linalg.eigh(jax.lax.stop_gradient(metric))
    valid = (jnp.all(jnp.isfinite(values)) & (values[-1] > lindep)
             & (values[0] >= -_metric_roundoff(values)))
    if not isinstance(valid, jax.core.Tracer) and not bool(valid):
        raise ValueError("Long-range RI metric must be positive semidefinite with a retained mode.")
    f = _range_maps(metric, values, vectors, lindep, False)
    return f * jnp.where(valid, 1., jnp.nan)


@dataclass(frozen=True)
class AuxiliaryMetricFactor:
    """Host-only whitening cache bound to its auxiliary basis and geometry."""

    signature: str
    lindep: float
    method: str
    matrix: object

    def __post_init__(self):
        _check_lindep(self.lindep)
        matrix = np.array(self.matrix, dtype=np.float64, copy=True)
        if (matrix.ndim != 2 or not all(matrix.shape)
                or not np.all(np.isfinite(matrix))):
            raise ValueError("Auxiliary metric factor must be a finite nonempty matrix.")
        if self.method == "cholesky":
            if (matrix.shape[0] != matrix.shape[1] or np.any(np.diag(matrix) <= 0)
                    or np.any(np.triu(matrix, 1) != 0)):
                raise ValueError("Auxiliary Cholesky factor must be lower triangular.")
        elif self.method != "eigh" or matrix.shape[0] > matrix.shape[1]:
            raise ValueError("Unknown auxiliary metric factorization or rank.")
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)

    def whiten(self, three):
        from scipy.linalg import solve_triangular

        three = np.asarray(three)
        if (three.ndim != 2 or three.shape[0] != self.matrix.shape[1]
                or not np.all(np.isfinite(three))):
            raise ValueError("Three-center integrals must be finite and match the auxiliary metric.")
        factors = (solve_triangular(self.matrix, three, lower=True, check_finite=False)
                   if self.method == "cholesky" else self.matrix @ three)
        if not np.all(np.isfinite(factors)):
            raise ValueError("Whitened auxiliary factors must be finite.")
        return factors

    def whiten_differentiable(self, three):
        """Whiten orbital-parameter-dependent 3c data with a fixed metric."""
        three = jnp.asarray(three)
        if three.ndim != 2 or three.shape[0] != self.matrix.shape[1]:
            raise ValueError("Three-center shape differs from the auxiliary metric.")
        matrix = jax.device_put(self.matrix, getattr(three, "device", None))
        factors = (_whiten_solve(matrix, three)
                   if self.method == "cholesky" else matrix @ three)
        finite = jnp.all(jnp.isfinite(three)) & jnp.all(jnp.isfinite(factors))
        if isinstance(finite, jax.core.Tracer):
            return jnp.where(finite, factors, jnp.nan)
        if not bool(finite):
            raise ValueError("Whitened auxiliary factors must be finite.")
        return factors


@jax.custom_jvp
def _fixed_radial_table(env):
    return env


@_fixed_radial_table.defjvp
def _reject_radial_derivative(primals, tangents):
    raise NotImplementedError("RI geometry panels require fixed basis exponent/coefficient data")


@dataclass(frozen=True)
class _GeometryPanels:
    indices: jax.Array
    read: Callable


@dataclass(frozen=True)
class AuxiliaryPlan:
    orbital: BasisTopology
    auxiliary: BasisTopology
    combined: object
    integral_device: str = "auto"
    omega: float = 0.

    def __post_init__(self):
        from ..backends.native.autodiff.common import validate_integral_device

        object.__setattr__(self, "omega", _validate_omega(self.omega))
        if validate_integral_device(self.integral_device) == "gpu":
            self._require_cuda()

    def _require_cuda(self):
        from ..backends.native.density_fitting import require_ri_range, supports_cuda_ri

        top = self.combined.topology
        if not supports_cuda_ri(top.angular_momenta, top.contraction_counts):
            raise NotImplementedError("GPU RI requires s–g shells and at most 65535 Cartesian AOs.")
        if self.omega:
            require_ri_range("gpu")

    def _operator_env(self, env):
        """Use one libcint PTR_RANGE_OMEGA for both the metric and vertices."""
        if not self.omega:
            return env
        from gradscf._memory import array_device
        from ..backends.native.density_fitting import require_ri_range

        route = self.integral_device
        if route == "auto":
            device = array_device(env)
            route = getattr(device, "platform", device) or jax.default_backend()
            if route == "gpu":
                self._require_cuda()
        if route == "cpu":
            require_ri_range("cpu")
        return env.at[8].set(self.omega)

    def _pack(self, parameters, auxiliary_parameters):
        p, a = parameters, auxiliary_parameters
        combined = BasisParameters(
            p.exponents + a.exponents,
            p.coefficients + a.coefficients,
            jnp.concatenate((p.centers, a.centers)),
            p.nuclear_coords,
        )
        atm, bas, env = self.combined.pack(combined)
        return atm, bas, self._operator_env(env)

    def _three_center(self, parameters, auxiliary_parameters):
        from gradscf.integrals.backends.native.autodiff.evaluation import evaluate_differentiable

        p, a = parameters, auxiliary_parameters
        combined = BasisParameters(p.exponents + a.exponents,
            p.coefficients + a.coefficients, jnp.concatenate((p.centers, a.centers)),
            p.nuclear_coords)
        coords = jnp.concatenate((combined.nuclear_coords, combined.centers))
        # Coordinates and fixed auxiliaries remain explicit nondifferentiable
        # operands; orbital normalized coefficients and exponents enter native AD.
        fixed = BasisParameters(combined.exponents, combined.coefficients,
                                jnp.zeros_like(combined.centers),
                                jnp.zeros_like(combined.nuclear_coords))
        split = len(self.orbital.angular_momenta)
        atm, bas, env, coefficients, exponents = self.combined.coefficient_data(fixed,
            active_shells=split,separate_exponents=True)
        return evaluate_differentiable("three_center", atm, bas, self._operator_env(env), coefficients,
            coords, jnp.zeros(3, dtype=jnp.float64), self.combined.topology.nao,
            cart=self.orbital.cart, split=split, exponents=exponents,
            integral_device=self.integral_device)

    def _signature(self, parameters, auxiliary_parameters):
        """Exclude orbital coefficients/exponents and repeated shell centers."""
        if self.integral_device == "gpu":
            raise NotImplementedError("GPU RI does not support host metric caching or truncation. "
                                      "Use geometry_factors with a full-rank auxiliary basis.")
        a = auxiliary_parameters
        fixed = (*a.exponents, *a.coefficients, a.centers, a.nuclear_coords,
                 parameters.centers, parameters.nuclear_coords)
        if any(isinstance(value, jax.core.Tracer) for value in fixed):
            raise NotImplementedError(
                "DF basis AD requires fixed auxiliary basis and geometry; "
                "auxiliary-parameter or geometry differentiation is not implemented.")
        digest = hashlib.sha256(repr(self.auxiliary).encode())
        digest.update(repr(self.orbital.nuclear_charges).encode())
        if self.omega:
            digest.update(self.omega.hex().encode())

        def add(value):
            array = np.ascontiguousarray(value, dtype=np.float64)
            if not np.all(np.isfinite(array)):
                raise ValueError("Auxiliary basis and geometry parameters must be finite.")
            digest.update(repr(array.shape).encode())
            digest.update(array.tobytes())
            return array

        for alpha in a.exponents:
            if np.any(add(alpha) <= 0):
                raise ValueError("Auxiliary exponents must be positive.")
        for coefficients in a.coefficients:
            add(coefficients)
        for coords in (a.centers, a.nuclear_coords, parameters.nuclear_coords):
            add(coords)
        centers = np.asarray(parameters.centers)
        if centers.ndim != 2 or centers.shape[1] != 3:
            raise ValueError("Orbital geometry centers must have shape (nshell,3).")
        add(np.unique(centers, axis=0))
        return digest.hexdigest()

    def evaluate(self, parameters, auxiliary_parameters):
        from gradscf.integrals.backends.native.density_fitting import evaluate

        atm, bas, env = self._pack(parameters, auxiliary_parameters)
        n, m = self.orbital.nao, self.auxiliary.nao
        kwargs = dict(cart=self.orbital.cart, split=len(self.orbital.angular_momenta),
                      integral_device=self.integral_device)
        metric = evaluate(atm, bas, env, (m, m), layout=2, **kwargs)
        three = evaluate(atm, bas, env, (m, n * (n + 1) // 2), layout=3, **kwargs)
        return metric, three

    def _projector(self, left):
        left = jnp.asarray(left)
        if jnp.iscomplexobj(left):
            raise NotImplementedError("Three-center MO projection requires real coefficients.")
        if left.ndim != 2 or left.shape[0] != self.orbital.nao or not left.shape[1]:
            raise ValueError("Expected a nonempty coefficient matrix of shape (nao, nleft).")
        return left.astype(jnp.float64)

    def project_three_center(self, parameters, auxiliary_parameters, left, *, ad_cache_bytes=64 << 20):
        """Return raw (P, a, j) integrals, contracting the first AO with left[:, a].

        The fixed-basis map is linear in real MO coefficients. CUDA accumulates
        both images of each AO pair without storing the packed 3c tensor
        for value-only calls. During MO AD, retain packed values up to
        ad_cache_bytes (64 MiB by default). Zero forces recomputation.
        """
        from ..backends.native.density_fitting import project

        return project(*self._pack(parameters, auxiliary_parameters), self._projector(left),
                       naux=self.auxiliary.nao, cart=self.orbital.cart, ad_cache_bytes=ad_cache_bytes,
                       split=len(self.orbital.angular_momenta), integral_device=self.integral_device)

    def _auxiliary_shell_widths(self):
        return _shell_widths(self.auxiliary)

    def evaluate_geometry(self, parameters, auxiliary_parameters):
        """Return the Coulomb metric and packed 3c values with geometry AD.

        Orbital and auxiliary shell centers move independently in Bohr.
        Tie them to nuclei in the calling graph for molecular gradients.
        Both bases' exponents and coefficients must remain fixed.
        """
        return self._geometry_integrals(parameters, auxiliary_parameters)

    def _geometry_tables(self, parameters, auxiliary_parameters):
        from dataclasses import replace

        p, a = parameters, auxiliary_parameters
        atm, bas, env = self._pack(
            replace(p, centers=jnp.zeros_like(p.centers), nuclear_coords=jnp.zeros_like(p.nuclear_coords)),
            replace(a, centers=jnp.zeros_like(a.centers)))
        coords = jnp.concatenate((p.nuclear_coords, p.centers, a.centers))
        return atm, bas, env, coords

    def _geometry_integrals(self, parameters, auxiliary_parameters, left=None, *, layout=None):
        from ..backends.native.autodiff.geometry import evaluate_ri_geometry

        tables = self._geometry_tables(parameters, auxiliary_parameters)
        return evaluate_ri_geometry(*tables, self.orbital.nao, self.auxiliary.nao,
                                    len(self.orbital.angular_momenta), self.orbital.cart, left=left,
                                    integral_device=self.integral_device, layout=layout)

    def geometry_metric(self, parameters, auxiliary_parameters):
        """Return the full differentiable 2c metric without evaluating vertices."""
        return self._geometry_integrals(parameters, auxiliary_parameters, layout=2)

    def geometry_panels(self, parameters, auxiliary_parameters, *, max_rows):
        """Bucket raw packed 3c rows by shell shape for bounded JAX scans.

        Each bucket exposes original auxiliary AO indices (panel, row) and
        read(i) for a traced panel index. Padding has index -1 and zero value.
        Apply the complete metric across all buckets. Geometry derivatives
        support independent orbital/auxiliary centers through second order.
        """
        from ..backends.native.autodiff.geometry import evaluate_ri_geometry

        widths = self._auxiliary_shell_widths()
        if isinstance(max_rows, bool) or not isinstance(max_rows, Integral) or max_rows < max(widths):
            raise ValueError("max_rows must fit one complete auxiliary shell")
        atm, bas, env, coords = self._geometry_tables(parameters, auxiliary_parameters)
        # Reject a live radial perturbation before the numerical operator is
        # closed over by custom_root. It may later materialize zero tangents
        # for all its constants. The independent coordinates remain live.
        env = _fixed_radial_table(env)
        split = len(self.orbital.angular_momenta)
        offsets = np.cumsum((0, *widths), dtype=np.int32)
        groups = {}
        for shell, row in enumerate(bas[split:]):
            groups.setdefault(tuple(row[1:4]), []).append(shell)

        def bucket(shells):
            size = widths[shells[0]]
            count = min(len(shells), max_rows // size)
            # Every panel has the same FFI signature. Populate the first
            # panel's slots from live centers and normalized radial data.
            padding = -len(shells) % count
            ids = np.pad(shells, (0, padding), mode="edge").reshape(-1, count)
            rows = (offsets[ids, None] + np.arange(size)).reshape(len(ids), -1)
            if padding:
                rows[-1, -padding*size:] = -1
            indices = np.asarray(rows, dtype=np.int32)
            labels = bas[split + ids]
            table = np.concatenate((bas[:split], labels[0]))
            centers = labels[..., 0]
            # Native packing stores each shell's exponents immediately
            # followed by its contraction-major coefficients.
            nprim, nctr = table[-1, 2:4]
            radial = np.asarray(labels[..., 5, None] + np.arange(nprim*(1+nctr)), np.int32)

            def read(i):
                data, xyz = jax.lax.stop_gradient(env), coords
                if len(ids) > 1:
                    data = data.at[radial[0]].set(data[jnp.asarray(radial)[i]], unique_indices=True)
                    xyz = coords.at[centers[0]].set(coords[jnp.asarray(centers)[i]], unique_indices=True)
                values = evaluate_ri_geometry(
                    atm, table, data, xyz, self.orbital.nao, count*size, split,
                    self.orbital.cart, layout=3, integral_device=self.integral_device)
                return jnp.where(jnp.asarray(indices)[i, :, None] >= 0, values, 0.) if padding else values

            return _GeometryPanels(indices, read)

        return tuple(bucket(shells) for shells in groups.values())

    def geometry_factors(self, parameters, auxiliary_parameters, *, lindep=1e-12):
        """Whiten with live metric and 3c derivatives through second order.

        Ordinary Coulomb requires full rank and squared Cholesky pivots
        above lindep. Positive omega retains eigenmodes above lindep.
        Derivatives require separation from the spectral cutoff.
        """
        _check_lindep(lindep)
        metric, three = self.evaluate_geometry(parameters, auxiliary_parameters)
        return self._whiten_geometry(metric, three, lindep, omega=self.omega)

    def geometry_mo_factors(self, parameters, auxiliary_parameters, left, right, *, lindep=1e-12):
        """Return whitened (Q,i,j) factors with joint MO and center response.

        Project the narrower space while generating the three-center
        products. Both coefficient matrices are live, real and in AO order.
        The rank and primitive-parameter restrictions of geometry_factors apply.
        """
        _check_lindep(lindep)
        left, right = self._projector(left), self._projector(right)
        swap = left.shape[1] > right.shape[1]
        if swap:
            left, right = right, left
        metric, half = self._geometry_integrals(parameters, auxiliary_parameters, left)
        raw = jnp.einsum("Pij,jb->Pib", half, right, precision="highest")
        result = self._whiten_geometry(metric, raw, lindep, omega=self.omega)
        return result.swapaxes(1, 2) if swap else result

    @staticmethod
    def _whiten_geometry(metric, three, lindep, *, omega=0.):
        if omega:
            flat = three.reshape(three.shape[0], -1)
            return (_range_whitener(metric, lindep) @ flat).reshape(three.shape)
        lower = jnp.linalg.cholesky(metric)
        valid = jnp.all(jnp.isfinite(lower)) & jnp.all(jnp.diag(lower)**2 > lindep)
        if not isinstance(valid, jax.core.Tracer) and not bool(valid):
            raise ValueError("RI geometry AD requires a full-rank auxiliary Coulomb metric.")
        flat = three.reshape(three.shape[0], -1)
        return _whiten_solve(jnp.where(valid, lower, jnp.nan), flat).reshape(three.shape)

    def three_center_blocks(self, parameters, auxiliary_parameters, *, max_rows, left=None):
        """Yield unwhitened packed AO-pair blocks in auxiliary shell order.

        Use the complete ATM/ENV tables and restrict only the BAS rows
        of the auxiliary shells. Supply left to generate projected (P,a,j)
        tiles at fixed basis, otherwise return packed (P,ij) values.
        """
        yield from self._blocks(self._pack(parameters, auxiliary_parameters), max_rows, left)

    def _blocks(self, tables, max_rows, left):
        from ..backends.native.density_fitting import evaluate, project

        if left is not None:
            left = self._projector(left)
        if isinstance(max_rows, bool) or not isinstance(max_rows, Integral) or max_rows < 1:
            raise ValueError("max_rows must be a positive integer")
        cart = self.orbital.cart
        widths = self._auxiliary_shell_widths()
        if max(widths) > max_rows:
            raise ValueError("Three-center workspace must fit one complete auxiliary shell")
        offsets = np.concatenate(([0], np.cumsum(widths)))
        atm, bas, env = tables
        bas = np.asarray(bas)
        split = len(self.orbital.angular_momenta)
        n = self.orbital.nao
        npair = n*(n+1)//2
        first = 0
        while first < len(widths):
            last = int(np.searchsorted(offsets, offsets[first]+max_rows, side="right")-1)
            block_basis = np.concatenate((bas[:split], bas[split+first:split+last]), axis=0)
            rows = int(offsets[last]-offsets[first])
            if left is None:
                yield evaluate(atm, block_basis, env, (rows, npair), layout=3, cart=cart, split=split,
                               integral_device=self.integral_device)
            else:
                yield project(atm, block_basis, env, left, naux=rows, cart=cart, split=split,
                              ad_cache_bytes=0, integral_device=self.integral_device)
            first = last

    def metric_factor(self, parameters, auxiliary_parameters, *, lindep=1e-12):
        """Cache the 2c metric only, for repeated 3c evaluations at fixed geometry.

        Orbital exponent/coefficient or shell-count changes preserve this cache
        when their physical centers and the complete auxiliary basis are fixed.
        This host factorization provides no exponent or geometry AD rule.
        """
        _check_lindep(lindep)
        signature = self._signature(parameters, auxiliary_parameters)
        return self._metric(self._pack(parameters, auxiliary_parameters), signature, lindep)

    def metric_and_blocks(self, parameters, auxiliary_parameters, *, max_rows, left=None, lindep=1e-12):
        """Bind the current basis once for both the metric and a single block stream."""
        _check_lindep(lindep)
        signature = self._signature(parameters, auxiliary_parameters)
        tables = self._pack(parameters, auxiliary_parameters)
        return self._metric(tables, signature, lindep), self._blocks(tables, max_rows, left)

    def _metric(self, tables, signature, lindep):
        from ..backends.native.density_fitting import evaluate

        m = self.auxiliary.nao
        metric = evaluate(*tables, (m, m), layout=2,
                          cart=self.orbital.cart, split=len(self.orbital.angular_momenta),
                          integral_device=self.integral_device)
        if self.omega:
            return AuxiliaryMetricFactor(signature, lindep, "eigh", _range_whitener(metric, lindep))
        return self._factor_metric(metric, signature, lindep)

    @staticmethod
    def _factor_metric(metric, signature, lindep):
        from scipy.linalg import cholesky, eigh

        m = np.asarray(metric)
        if not np.all(np.isfinite(m)):
            raise ValueError("Auxiliary Coulomb metric must be finite.")
        try:
            matrix = cholesky(m, lower=True)
            method = "cholesky"
        except np.linalg.LinAlgError:
            values, vectors = eigh(m)
            keep = values > lindep
            if not np.any(keep):
                raise ValueError("Auxiliary Coulomb metric has no positive independent modes.")
            matrix = (vectors[:, keep] / np.sqrt(values[keep])).T
            method = "eigh"
        return AuxiliaryMetricFactor(signature, lindep, method, matrix)

    def _fixed_factors(self, parameters, auxiliary_parameters, lindep):
        signature = self._signature(parameters, auxiliary_parameters)
        metric, three = self.evaluate(parameters, auxiliary_parameters)
        factor = self._factor_metric(metric, signature, lindep)
        if three.device.platform == "cpu":
            return factor.whiten(three)
        return factor.whiten_differentiable(three)

    def host_factors(self, parameters, auxiliary_parameters, *, lindep=1e-12, max_rows=None):
        """Whiten fixed CPU integrals into a row-major table, optionally in panels."""
        from .host_ri import _whiten_blocks

        _check_lindep(lindep)
        values = parameters, auxiliary_parameters
        if any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(values)):
            raise NotImplementedError("Host RI storage requires fixed geometry and basis parameters.")
        cpu = jax.devices("cpu")[0]
        with jax.default_device(cpu):
            rows = self.auxiliary.nao if max_rows is None else max_rows
            metric, blocks = self.metric_and_blocks(*jax.device_put(values, cpu),
                                                    max_rows=rows, lindep=lindep)
            n = self.orbital.nao
            return _whiten_blocks(metric, blocks, n*(n+1)//2)

    def factors(self, parameters, auxiliary_parameters, *, lindep=1e-12, metric_factor=None):
        """Whiten packed three-center integrals by the auxiliary Coulomb metric.

        Positive omega uses the symmetric truncated inverse square root on
        every device. Its output retains the original auxiliary dimension.
        Ordinary strict GPU plans require full rank and use the live metric. Other plans
        factor the small metric on the host. With integral_device="cpu"
        a fixed fit is prepared entirely on CPU and only the packed result
        moves to the orbital centers' device. Under "auto" CUDA three-center
        arrays stay on device for the triangular solve or eigenspace projection. If
        the auxiliary metric is numerically dependent, discard eigenmodes
        below ``lindep``. This rank choice is not a basis/geometry AD rule.
        Orbital coefficient AD requires a precomputed ``metric_factor``; its
        whitening is then performed in JAX. Auxiliary parameters and geometry
        must remain fixed, concrete values for cache signature validation.
        """
        if metric_factor is None and (self.integral_device == "gpu" or
                                      (self.omega and self.integral_device == "auto")):
            return self.geometry_factors(parameters, auxiliary_parameters, lindep=lindep)
        if metric_factor is None and self.integral_device == "cpu":
            packed = self.host_factors(parameters, auxiliary_parameters, lindep=lindep)
            centers = parameters.centers
            return jax.device_put(packed, centers.device if isinstance(centers, jax.Array) else None)
        _check_lindep(lindep)
        if metric_factor is None:
            return jnp.asarray(self._fixed_factors(parameters, auxiliary_parameters, lindep))
        signature = self._signature(parameters, auxiliary_parameters)
        if (not isinstance(metric_factor, AuxiliaryMetricFactor)
                or metric_factor.signature != signature or metric_factor.lindep != lindep
                or metric_factor.matrix.shape[1] != self.auxiliary.nao):
            raise ValueError("Cached auxiliary metric signature, geometry or lindep differs.")
        three = self._three_center(parameters, auxiliary_parameters)
        return metric_factor.whiten_differentiable(three)


def make_auxiliary_plan(orbital, auxiliary, *, omega=0., integral_device="auto"):
    """Bind the same interaction to the 2c metric and 3c vertices.

    Static positive omega (inverse bohr) selects erf(omega*r12)/r12.
    Zero selects ordinary Coulomb. Range-parameter AD is unsupported.
    """
    if orbital.cart != auxiliary.cart:
        raise ValueError("Orbital and auxiliary angular representations must match.")
    top = BasisTopology(
        orbital.angular_momenta + auxiliary.angular_momenta,
        orbital.primitive_counts + auxiliary.primitive_counts,
        orbital.contraction_counts + auxiliary.contraction_counts,
        orbital.nuclear_charges,
        orbital.cart,
    )
    return AuxiliaryPlan(orbital, auxiliary, make_plan(top), integral_device, omega)


@partial(jax.jit, static_argnames=("nao",))
def unpack_factors(packed, nao):
    """Unpack only a three-index tensor, never a four-index ERI."""
    packed = jnp.asarray(packed)
    if packed.ndim != 2 or packed.shape[1] != nao * (nao + 1) // 2:
        raise ValueError("Packed RI factor shape mismatch.")
    # One gather touches the diagonal once. Its transpose accumulates
    # both off-diagonal cotangents into their shared packed element.
    ids = jnp.arange(nao, dtype=jnp.int32 if nao <= 46340 else jnp.int64)
    hi = jnp.maximum(ids[:, None], ids)
    index = hi*(hi+1)//2 + jnp.minimum(ids[:, None], ids)
    return packed[:, index]


def project_factors(packed_primitive, transform, *, block_size=64):
    """B_c[Q] = T.T B_p[Q] T, unpacking at most block_size auxiliary rows."""
    t = jnp.asarray(transform)
    factors = jnp.asarray(packed_primitive)
    rank = factors.shape[0]
    width = min(int(block_size), rank)
    if rank == 0:
        return jnp.zeros((0, t.shape[1], t.shape[1]), dtype=t.dtype)
    if width < 1:
        raise ValueError("block_size must be positive.")

    def block(f):
        return jnp.einsum(
            "pi,Qpq,qj->Qij",
            t,
            unpack_factors(f, t.shape[0]),
            t,
            precision=jax.lax.Precision.HIGHEST,
        )

    out = jnp.zeros((rank, t.shape[1], t.shape[1]), dtype=jnp.result_type(t, factors))

    def step(i, out):
        b = jax.lax.dynamic_slice_in_dim(factors, i * width, width, axis=0)
        return jax.lax.dynamic_update_slice_in_dim(out, block(b), i * width, axis=0)

    # Recompute each block during reverse AD instead of saving every unpacked
    # primitive matrix; the loop boundary already prevents cross-step CSE.
    out = jax.lax.fori_loop(
        0, rank // width, jax.checkpoint(step, prevent_cse=False), out
    )
    start = rank // width * width
    if start < rank:
        out = out.at[start:].set(block(factors[start:]))
    return out


__all__ = ["AuxiliaryPlan", "AuxiliaryMetricFactor", "make_auxiliary_plan", "unpack_factors", "project_factors"]
