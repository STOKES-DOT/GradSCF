"""Native direct and packed J/K operators and bound direct-SCF providers."""

from functools import lru_cache, partial
from dataclasses import dataclass, field, replace
from numbers import Integral
import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core
from jax.interpreters import ad, batching, mlir
from ..._native import register_integrals
from .autodiff.common import MAX_GEOMETRY_TARGETS, batch_density, validate_integral_device


_DIRECT_JK_PRIVATE_MAX_BYTES = 64 * 1024**2
_DIRECT_JK_PRIVATE_MAX_BATCH = 8


def _private_output_limit(value):
    if value is None:
        return _DIRECT_JK_PRIVATE_MAX_BYTES
    if (isinstance(value, bool) or not isinstance(value, Integral)
            or value < 0 or value > np.iinfo(np.int64).max):
        raise ValueError('private_output_bytes must be a nonnegative int64 byte count.')
    return int(value)


def native_jk_workspace_bytes(provider, workers, cutoff, *, private_output_bytes=None):
    """Bound one native call's optimizer, shell arrays and private outputs.

    The pinned native ABI uses float64, int32 and 64-bit pointers. Return
    None for dimension-only placeholders without a complete shell topology.
    SCF and response share this estimate; no integrals are evaluated here.
    Small native batches admit at most eight real payload matrices (four
    complex densities) and a private-output quota (64 MiB when unbound),
    reducing active workers to fit. With no batch/selection arguments,
    reserve both J and K at that batch limit;
    larger batches keep the original output-row ownership and worker count.
    """
    return _native_workspace_bytes(provider, workers, cutoff, private_output_bytes, slab=False)


def native_eri_slab_workspace_bytes(provider):
    """One ERI slab and its coordinate kernels have no J/K basis products."""
    return _native_workspace_bytes(provider, 1, 0., 0, slab=True)


def _native_workspace_bytes(provider, workers, cutoff, private_output_bytes, *, slab):
    topology = provider.plan.topology
    names = ("angular_momenta", "primitive_counts", "contraction_counts",
             "nuclear_charges", "cart")
    if any(not hasattr(topology, name) for name in names):
        return None
    angular = topology.angular_momenta
    primitive = topology.primitive_counts
    contractions = topology.contraction_counts
    shells = len(angular)
    workers = min(workers, shells)
    total_primitive = sum(primitive)
    total_coefficients = sum(p*c for p, c in zip(primitive, contractions))
    max_l, max_p = max(angular), max(primitive)
    cart_dims = tuple((l+1)*(l+2)//2 for l in angular)
    max_cart = max(f*c for f, c in zip(cart_dims, contractions))
    # A spherical MO transform can lift its coefficients and request a
    # Cartesian slab. Budget the wider native shell even for that input.
    max_output = max(c*(f if slab or topology.cart else 2*l+1)
                     for l, f, c in zip(angular, cart_dims, contractions))
    nf, nc = max(cart_dims)**4, max_cart**4
    g_size = (2*max_l+1)**3 * (max_l+1)**2
    pair_scratch = (10*max_p**2 + 4*max(p*c for p, c in zip(primitive, contractions))
                    + 8*max_p + 3*nf)
    cache = max(6*g_size + nf + 3*nc + pair_scratch, nc + 4*nf)
    # Retained vector capacities can exceed the current shell's logical size.
    shapes = len(set(zip(angular, primitive, contractions)))
    scratch = 16*(max_output**4 + cache) + 128*shapes**4
    targets = 1 if slab else MAX_GEOMETRY_TARGETS
    # The geometry family has nine components and up to eight arrays of
    # contracted directions or adjoint weights per worker. Derivative
    # angular increments total two: either +2 on one leg or +1 on two legs.
    # Include that shell/cache envelope as well as the ordinary value kernel.
    cart0 = max(cart_dims)
    cart1, cart2 = (max_l+2)*(max_l+3)//2, (max_l+3)*(max_l+4)//2
    derivative_nf = max(cart2*cart0**3, cart1**2*cart0**2)
    derivative_g = (2*max_l+3)**3*(max_l+2)**2
    derivative_cache = max(6*derivative_g+9*derivative_nf+3*nc+pair_scratch,
                           nc+4*derivative_nf)
    scratch = max(scratch, 16*((9+targets)*max_output**4+derivative_cache)+128*shapes**4+8*9*targets)
    allowed_l = min(max_l, 6)
    cumulative_cart = (allowed_l+1)*(allowed_l+2)*(allowed_l+3)//6
    optimizer = (48 + 12*cumulative_cart**4 + 8*(max_l+1)*16**3
                 + 24*shells + 12*total_primitive + 4*total_coefficients)
    if total_primitive <= 2048:
        optimizer += 40*total_primitive**2 + 8*shells**2
    atoms = len(topology.nuclear_charges) + shells
    tables = (4*(6*atoms + 8*shells + shells+1)
              + 8*(20 + 3*atoms + total_primitive + total_coefficients))
    # ERICanonicalQuartets owns Pair{int,int,unsigned} and two size_t index
    # arrays. Full direct windows reserve each array exactly, with no map or
    # growth/copy peak. Budget 16 bytes per Pair (12 on the pinned LP64 ABI),
    # two 8-byte indices, plus vector/control-block/allocation overhead. Basis
    # and coordinate VJP workers share this immutable schedule once per call.
    shell_pairs = shells*(shells+1)//2
    schedule = 32*shell_pairs + 256
    if slab:
        # Slabs stage their own integral buffers in the AO2MO planner. The
        # host evaluator uses one integral table and no J/K private outputs,
        # shadow basis, or grouped adjoints. Include coordinate derivatives.
        # Partial windows also build an ordered map of shell memberships
        # before the three vectors, whose capacities can grow geometrically.
        return optimizer + tables + 2*schedule + 96*shell_pairs + scratch
    # A coefficient pull uncontracts one leg to nprim functions; exponent
    # raising retains one l+2 Cartesian leg plus reduced/transform buffers.
    basis_block = max(max_p*cart0, max(contractions)*cart2)*max_cart**3
    cart3 = (max_l+4)*(max_l+5)//2
    mixed_nf = max(cart3*cart0**3, cart2*cart1*cart0**2)
    mixed_g = (2*max_l+4)**3*(max_l+3)**2
    basis_cache = max(6*mixed_g+9*mixed_nf+3*basis_block+pair_scratch,
                      basis_block+4*mixed_nf)
    # ip1 adds three components; permuted, reduced and spherical scratch
    # remain at most shell-sized even for a one-leg identity contraction.
    scratch = max(scratch, 16*(13*basis_block+basis_cache)+128*shapes**4)
    shadow_capacity = max(p*max(p, c) for p, c in zip(primitive, contractions))
    basis_tables = 8*(total_coefficients+4*shadow_capacity)+4*4*8
    bounds = 16*shells**2 if cutoff > 0 else 0  # Schwarz plus optional density bounds
    # Each additional VJP target reduces one more ENV vector per worker.
    scratch += (targets-1)*8*(20+3*atoms+total_primitive+total_coefficients)
    # Private value outputs have a separate native cap and are absent for one worker.
    nao = sum(c*(f if topology.cart else 2*l+1)
              for l, f, c in zip(angular, cart_dims, contractions))
    limit = _private_output_limit(getattr(provider, 'private_output_bytes', None)
        if private_output_bytes is None else private_output_bytes)
    private = (min(limit,
                   workers*2*_DIRECT_JK_PRIVATE_MAX_BATCH*nao**2*8) if workers > 1 else 0)
    return (optimizer + bounds + schedule + (2*workers+1)*tables + workers*scratch + private
            + (workers+1)*basis_tables + 8*(total_coefficients+total_primitive))


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class NativeDirectBasis:
    """Native AO action with static topology and dynamic basis parameters.

    J/K density response and first/second coordinate response are supported.
    First primitive exponent/coefficient and mixed geometry/basis products
    retain a static Coulomb range parameter. Positive-cutoff AD differentiates the selected quartet
    set away from mask changes. Construction binds independent normalized
    coefficient/exponent operands and fixed control ENV inside the caller's differentiable
    graph. Mutable host parameters are copied into immutable JAX arrays;
    subsequent caller edits require a new provider. Only static topology and
    programs are globally cached; this numerical preparation belongs here.
    The static integral device follows values, density and geometry products.
    CPU selection allows CPU shell contractions inside CUDA computations.
    """

    plan: object
    parameters: object
    private_output_bytes: int | None = None
    _prepared: object = field(default=None, repr=False, compare=False)
    integral_device: str = field(default="auto", kw_only=True)

    def __post_init__(self):
        validate_integral_device(self.integral_device)
        if self.private_output_bytes is not None:
            object.__setattr__(self, 'private_output_bytes', _private_output_limit(self.private_output_bytes))
        prepared = self._prepared
        if self.parameters is not None and (prepared is None or
                prepared[0] is not self.plan or prepared[1] is not self.parameters):
            # Identity only decides reuse within this immutable object family
            # (e.g. a workspace-quota replace), never a JIT/global cache key.
            is_dynamic = lambda value: isinstance(value, (jax.Array, jax.core.Tracer))
            if not all(is_dynamic(value) for value in jax.tree.leaves(self.parameters)):
                parameters = jax.tree.map(
                    lambda value: value if is_dynamic(value) else jnp.array(value, copy=True),
                    self.parameters)
                object.__setattr__(self, 'parameters', parameters)
            inputs = self.plan._direct_inputs(self.parameters)
            object.__setattr__(self, '_prepared', (self.plan, self.parameters, inputs))

    def tree_flatten(self):
        # Canonical raw state only: any tree update must rederive preparation.
        return (self.parameters,), (self.plan.topology, self.plan.backend,
                                    self.private_output_bytes, self.integral_device)

    @classmethod
    def tree_unflatten(cls, metadata, children):
        from ...plan import make_plan

        topology, backend, *options = metadata
        plan = make_plan(topology, backend=backend)
        # Unflatten also handles abstract values and tangent trees. Never
        # normalize their parameters or perform array operations here.
        result = object.__new__(cls)
        object.__setattr__(result, 'plan', plan)
        object.__setattr__(result, 'parameters', children[0])
        object.__setattr__(result, 'private_output_bytes', options[0] if options else None)
        device = validate_integral_device(options[1] if len(options) > 1 else "auto")
        object.__setattr__(result, 'integral_device', device)
        object.__setattr__(result, '_prepared', None)
        return result

    @property
    def nao(self):
        return self.plan.topology.nao

    def get_jk(self, density, *, screening_threshold=0.0, workers=1,
               with_j=True, with_k=True, omega=0., screen_density=None, _rsh_mix=None):
        from ...plan import _validate_omega

        omega = _validate_omega(omega)
        range_options = {"omega": omega} if omega else {}
        if _rsh_mix is not None:
            range_options["_rsh_mix"] = _rsh_mix
        if screen_density is not None:
            range_options["screen_density"] = screen_density
        return self.plan.get_jk(
            self.parameters, density, screening_threshold=screening_threshold,
            workers=workers, with_j=with_j, with_k=with_k,
            private_output_bytes=self.private_output_bytes,
            integral_device=self.integral_device,
            _inputs=None if self._prepared is None else self._prepared[2], **range_options,
        )

    def response_eri_pair_matrix(self):
        if self.integral_device == "gpu":
            raise NotImplementedError("The packed ERI response cache requires CPU integrals.")
        return self.plan.evaluate("eri", self.parameters, aosym="s4")

    @property
    def eri_cache_nbytes(self):
        """Exact s8 storage; no numerical integrals are held by the provider."""
        pairs = self.nao * (self.nao + 1) // 2
        return 8 * pairs * (pairs + 1) // 2

    def prepare_jk(self, *, cache_bytes=0, screening_threshold=0.0, workers=1,
                   with_j=True, with_k=True, omega=0.):
        """Bind one CPU response action, optionally retaining exact s8 ERIs.

        The caller pays for both the cache and contraction workspaces. The
        returned closure owns the cache; neither the reference nor a global
        cache is mutated. Any traced basis/coordinate state uses the direct
        response action, retaining its normalization and parameter products.
        Nonzero omega always uses direct J/K; the cached s8 values are ordinary
        Coulomb integrals and must not be reused for a long-range operator.
        """
        from ...plan import _validate_omega

        omega = _validate_omega(omega)
        range_options = {"omega": omega} if omega else {}
        bound = _prepare_direct_basis(self)
        direct = lambda density: bound.get_jk(
            density, screening_threshold=screening_threshold, workers=workers,
            with_j=with_j, with_k=with_k, **range_options)
        parameters_traced = any(isinstance(value, jax.core.Tracer) for value in
                                jax.tree.leaves(self.parameters))
        if (self.integral_device == "gpu" or omega or parameters_traced or not (with_j or with_k)
                or cache_bytes < self.eri_cache_nbytes
                or screening_threshold > 0):
            return direct
        if self.integral_device == "cpu":
            # A hybrid action must never build a discarded s8 cache on GPU.
            device = getattr(self.parameters.centers, "device", None) or jax.config.jax_default_device
            if getattr(device, "platform", None) == "gpu":
                return direct

        @jax.custom_jvp
        def evaluate(parameters):
            return self.plan.evaluate("eri", parameters, aosym="s8")

        def jvp(primals, tangents):
            value = evaluate(primals[0])
            zero = jnp.asarray(0., dtype=value.dtype)
            for tangent in jax.tree.leaves(tangents[0]):
                if not isinstance(tangent, (ad.Zero, jax.custom_derivatives.SymbolicZero)):
                    zero = zero + _zero_basis_tangent().bind(tangent)
            return value, jnp.zeros_like(value) + zero

        evaluate.defjvp(jvp, symbolic_zeros=True)
        eri = evaluate(self.parameters)
        # A prepared CPU action on another device uses the direct engine
        # there, avoiding a transfer of the packed four-index cache.
        return lambda density: jax.lax.platform_dependent(
            density, cpu=lambda d: packed_jk(eri, d, with_j=with_j, with_k=with_k),
            default=lambda d: bound.get_jk(d, screening_threshold=screening_threshold,
                                          workers=min(workers, 8),
                                          with_j=with_j, with_k=with_k))


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class ProjectedNativeDirectBasis:
    """Exact contracted J/K with coordinate and contraction-matrix response.

    JAX owns both contractions with ``transform``. Primitive AO coordinates
    retain their native geometry response. First primitive exponent/coefficient
    products follow the native direct contract.
    """

    primitive_basis: NativeDirectBasis
    transform: object

    def tree_flatten(self):
        return (self.primitive_basis, self.transform), None

    @classmethod
    def tree_unflatten(cls, metadata, children):
        return cls(*children)

    @property
    def nao(self):
        return self.transform.shape[1]

    def get_jk(self, density, *, screening_threshold=0.0, workers=1,
               with_j=True, with_k=True, omega=0., screen_density=None):
        from ...plan import _validate_omega

        omega = _validate_omega(omega)
        range_options = {"omega": omega} if omega else {}
        if not (with_j or with_k):
            return jnp.zeros_like(density), jnp.zeros_like(density)
        transform = jnp.asarray(self.transform)
        primitive_density = jnp.einsum(
            "pi,...ij,qj->...pq", transform, density, transform
        )
        if screen_density is not None:
            range_options["screen_density"] = jnp.einsum(
                "pi,...ij,qj->...pq", transform, screen_density, transform)
        primitive_j, primitive_k = self.primitive_basis.get_jk(
            primitive_density,
            screening_threshold=screening_threshold,
            workers=workers, with_j=with_j, with_k=with_k, **range_options,
        )
        project = lambda matrix: jnp.einsum(
            "pi,...pq,qj->...ij", transform, matrix, transform
        )
        return project(primitive_j), project(primitive_k)


def _prepare_direct_basis(provider):
    """Bind fresh state locally, before a consumer's repeated density actions.

    PyTree reconstruction deliberately discards derived preparation. Return a
    new provider when rebinding is needed; never write a tracer into an input
    object that can outlive this trace. No numerical cache survives raw-tree
    updates or appears as an independent differentiable state variable.
    """
    if isinstance(provider, NativeDirectBasis):
        if provider._prepared is not None or provider.parameters is None:
            return provider
        return replace(provider)
    if isinstance(provider, ProjectedNativeDirectBasis):
        primitive = _prepare_direct_basis(provider.primitive_basis)
        return (provider if primitive is provider.primitive_basis else
                replace(provider, primitive_basis=primitive))
    return provider


@lru_cache(maxsize=16)
def _zero_basis_tangent(message="Direct J/K supports density AD only; basis/geometry derivatives are not implemented.",
                        *, strict=False):
    """Accept materialized zero tangents, never an active basis derivative.

    custom_root can instantiate symbolic zeros in closed-over constants.
    This partial linear operation is defined only on the zero tangent; its
    transpose explicitly rejects differentiation with respect to the basis.
    """
    primitive = core.Primitive("gradscf_direct_jk_zero_basis_tangent")

    def check(tangent):
        if np.any(np.asarray(tangent) != 0):
            raise NotImplementedError(message)
        return np.asarray(0., dtype=tangent.dtype)

    def device_check(tangent):
        # A strict CUDA program cannot use a host assertion to inspect a
        # materialized closure zero. Make invalid dynamic directions nonfinite.
        return jnp.where(jnp.any(tangent != 0), jnp.nan, 0.).astype(tangent.dtype)

    def host_check(tangent):
        return jax.pure_callback(check, jax.ShapeDtypeStruct((), tangent.dtype),
                                 tangent, vmap_method="sequential")

    primitive.def_impl(device_check if strict else check)
    primitive.def_abstract_eval(lambda tangent: jax.core.ShapedArray((), tangent.dtype))
    mlir.register_lowering(primitive, mlir.lower_fun(
        device_check if strict else host_check, multiple_results=False))

    def jvp(primals, tangents):
        value = primitive.bind(primals[0])
        tangent = (ad.Zero(jax.core.ShapedArray((), value.dtype))
                   if isinstance(tangents[0], ad.Zero) else primitive.bind(tangents[0]))
        return value, tangent

    def transpose(cotangent, tangent):
        if not isinstance(cotangent, ad.Zero) and ad.is_undefined_primal(tangent):
            raise NotImplementedError(message)
        return (ad.Zero(tangent.aval) if ad.is_undefined_primal(tangent) else None,)

    ad.primitive_jvps[primitive] = jvp
    ad.primitive_transposes[primitive] = transpose
    batching.primitive_batchers[primitive] = lambda args, axes: (
        jax.lax.map(primitive.bind, batching.bdim_at_front(args[0], axes[0], args[0].shape[axes[0]])), 0)
    return primitive


@lru_cache(maxsize=32)
def _direct_operator(atoms_key, basis_key, cart, cutoff, workers, with_j, with_k,
                     private_output_bytes, screened=False, integral_device="auto", rsh_mix=None):
    from .autodiff.common import register_cpu_product

    atoms = np.asarray(atoms_key, dtype=np.int32)
    basis = np.asarray(basis_key, dtype=np.int32)
    primitive = core.Primitive("gradscf_direct_jk")
    nops = int(with_j) + int(with_k)

    def apply(env, density, *reference):
        if density.ndim == 4:
            return _density_transpose(lambda d: apply(env, d, *reference), density)
        handle = register_integrals()
        if screened and not hasattr(handle, "GradSCFDirectJKScreened"):
            raise RuntimeError("Density-screened direct J/K requires rebuilding with "
                               "python -m gradscf.integrals._native.build and restarting the process")
        call = jax.ffi.ffi_call(
            "gradscf_direct_jk_screened_cpu_v1" if screened else "gradscf_direct_jk_cpu_v2",
            jax.ShapeDtypeStruct((nops, *density.shape), jnp.float64),
            vmap_method="sequential",
        )
        return call(
            jnp.asarray(atoms),
            jnp.asarray(basis),
            env,
            density,
            *reference,
            cart=np.int32(cart),
            cutoff=np.float64(cutoff),
            workers=np.int32(workers),
            with_j=np.int32(with_j),
            with_k=np.int32(with_k),
            private_output_bytes=np.int64(private_output_bytes),
        )

    from .autodiff.libintx_jk import cuda_jk_rule
    cuda_rule = cuda_jk_rule(atoms_key, basis_key, cart, cutoff, with_j, with_k,
                             strict=integral_device == "gpu", rsh_mix=rsh_mix)
    register_cpu_product(primitive, apply, lambda env, d, *s: _jk_shape(d, nops),
                         cuda_rule=partial(cuda_rule, False), integral_device=integral_device)

    def jvp(primals, tangents):
        env, d, *reference = primals
        de, dd, *_ = tangents  # The discrete reference indicator has a.e. zero derivative.
        basis_zero = (None if isinstance(de, ad.Zero) else
                      _zero_basis_tangent(strict=integral_device == "gpu").bind(de))
        value = primitive.bind(env, d, *reference)
        tangent = (
            ad.Zero(jax.core.ShapedArray(value.shape, value.dtype))
            if isinstance(dd, ad.Zero)
            else primitive.bind(env, dd, *reference)
        )
        if basis_zero is not None:
            tangent = (jnp.zeros_like(value) if isinstance(tangent, ad.Zero) else tangent) + basis_zero
        return value, tangent

    _register_density_rules(primitive, 1, nops, jvp)
    return primitive


@lru_cache(maxsize=32)
def _direct_geometry_value(atoms_key, basis_key, cart, cutoff, workers, with_j, with_k,
                           private_output_bytes, screened=False, integral_device="auto"):
    from .autodiff.direct_jk import geometry_products

    atoms = np.asarray(atoms_key, dtype=np.int32)
    offsets = atoms[:, 1, None] + np.arange(3)[None, :]
    operator = _direct_operator(atoms_key, basis_key, cart, cutoff, workers, with_j, with_k,
                                private_output_bytes, screened, integral_device)
    geometry, _ = geometry_products(atoms_key, basis_key, cart, with_j, with_k, workers=workers,
                                    cutoff=cutoff, private_output_bytes=private_output_bytes,
                                    integral_device=integral_device)

    def pack(env, coordinates):
        return env.at[offsets].set(coordinates, unique_indices=True)

    value = core.Primitive("gradscf_direct_jk_coordinates")

    def apply(env, coordinates, density, *reference):
        return operator.bind(pack(env, coordinates), density, *reference)

    value.def_impl(apply)
    value.def_abstract_eval(lambda env, coordinates, density, *s:
        jax.core.ShapedArray(_jk_shape(density, int(with_j)+int(with_k)), jnp.float64))
    mlir.register_lowering(value, mlir.lower_fun(apply, multiple_results=False))

    def value_jvp(primals, tangents):
        env, coordinates, density, *reference = primals
        denv, dcoordinates, ddensity, *_ = tangents
        primal = value.bind(env, coordinates, density, *reference)
        terms = []
        if not isinstance(denv, ad.Zero):
            zero = _zero_basis_tangent(
                "Direct J/K basis exponent/coefficient derivatives are not implemented",
                strict=integral_device == "gpu").bind(denv)
            terms.append(jnp.zeros_like(primal) + zero)
        if not isinstance(ddensity, ad.Zero):
            # The recursive value retains the geometry response of a density
            # tangent under mixed and higher differentiation.
            terms.append(value.bind(env, coordinates, ddensity, *reference))
        if not isinstance(dcoordinates, ad.Zero):
            direction = pack(jnp.zeros_like(env), dcoordinates)
            # The absent-reference sentinel requests basis-only screening. Keep
            # the primal reference even when payloads become tangents/cotangents.
            screen = reference[0] if reference else jnp.zeros((0, *density.shape[-2:]), dtype=env.dtype)
            terms.append(geometry[1].bind(pack(env, coordinates), density, screen, direction))
        return primal, sum(terms) if terms else ad.Zero.from_primal_value(primal)

    _register_density_rules(value, 2, int(with_j)+int(with_k), value_jvp)
    return value.bind


def _jk_shape(density, nops):
    # Only the internal joint adjoint has a leading J/K axis.
    return density.shape[1:] if density.ndim == 4 else (nops, *density.shape)


def _register_density_rules(primitive, index, nops, forward_jvp):
    """Transpose J/K with every physical operand and screen reference intact.

    The ordinary map D -> (J(D), K(D)) and its adjoint (A,B) -> J(A)+K(B)
    use the same primitive. A second transpose returns the ordinary map.
    """
    def transpose(cot, *args):
        if any(ad.is_undefined_primal(x) for i, x in enumerate(args) if i != index):
            raise NotImplementedError("Direct J/K density transpose requires its physical inputs")
        result = [None] * len(args)
        d = args[index]
        if ad.is_undefined_primal(d):
            if isinstance(cot, ad.Zero):
                result[index] = ad.Zero(d.aval)
            else:
                payload = cot if nops == 2 else cot[0]
                value = primitive.bind(*args[:index], payload, *args[index+1:])
                result[index] = value if nops == 2 else value[0]
        return tuple(result)

    def jvp(primals, tangents):
        d = primals[index]
        if d.ndim == 3:
            return forward_jvp(primals, tangents)
        # Reuse the existing physical JVP for mixed derivatives. Preserve
        # symbolic zeros so inactive geometry/basis work stays inactive.
        def flatten(args):
            x = args[index]
            flat = (ad.Zero(jax.core.ShapedArray((2*d.shape[1], *d.shape[2:]), d.dtype))
                    if isinstance(x, ad.Zero) else x.reshape(-1, *x.shape[-2:]))
            return (*args[:index], flat, *args[index+1:])

        primal, tangent = forward_jvp(flatten(primals), flatten(tangents))
        value = _sum_density_blocks(primal)
        return value, (ad.Zero.from_primal_value(value) if isinstance(tangent, ad.Zero)
                       else _sum_density_blocks(tangent))

    ad.primitive_jvps[primitive] = jvp
    ad.primitive_transposes[primitive] = transpose
    batching.primitive_batchers[primitive] = partial(batch_density, primitive, index)


def _sum_density_blocks(value):
    count = value.shape[1] // 2
    return value[0, :count] + value[1, count:]


def _density_transpose(apply, cotangent):
    """J and K are self-adjoint linear maps on nonsymmetric AO densities."""
    if cotangent.shape[0] == 1:
        return apply(cotangent[0])[0]
    return _sum_density_blocks(apply(cotangent.reshape(-1, *cotangent.shape[-2:])))


def _validate_selection(with_j, with_k):
    if not all(isinstance(flag, (bool, np.bool_)) for flag in (with_j, with_k)):
        raise ValueError("with_j and with_k must be static booleans.")


def direct_jk(atm, bas, env, density, *, cart, cutoff=0.0, workers=1,
              with_j=True, with_k=True, coordinates=None, coefficients=None, exponents=None,
              private_output_bytes=None, screen_density=None, integral_device="auto", _rsh_mix=None):
    """Contract J/K; IntegralPlan supplies coordinates separately for geometry AD.

    A raw packed ENV remains a fixed-basis input. IntegralPlan supplies
    independent normalized coefficient/exponent and coordinate operands for
    basis AD, without repeating normalization. An explicit screen_density selects a
    canonical quartet subset using shell-pair L1 bounds (max over reference
    batches and transpose), independently of the live density payload. This
    local contribution bound is not a total Fock error bound. Its indicator
    derivative is zero almost everywhere; density JVP/VJP use the primal
    reference. None or cutoff=0 retains the original linear operator/ABI.
    """
    _validate_selection(with_j, with_k)
    if _rsh_mix is not None and not (integral_device == "gpu" and with_j and with_k
                                     and coefficients is not None and len(_rsh_mix) == 2):
        raise ValueError("Fused exchange requires the physical GPU J/K operator.")
    validate_integral_device(integral_device)
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError("workers must be a positive integer.")
    private_output_bytes = _private_output_limit(private_output_bytes)
    d = jnp.asarray(density)
    n = d.shape[-1]
    if d.shape[-2:] != (n, n) or d.dtype not in (jnp.float64, jnp.complex128):
        raise ValueError("Direct J/K requires (...,n,n) float64/complex128 density.")
    reference = ()
    if screen_density is not None:
        s = jnp.asarray(screen_density)
        if s.ndim < 2 or s.shape[-2:] != (n, n) or s.dtype not in (jnp.float64, jnp.complex128):
            raise ValueError("screen_density requires (...,n,n) float64/complex128 reference.")
        if float(cutoff) > 0:
            reference = (jnp.abs(s).reshape(-1, n, n),)
    env = jnp.asarray(env)
    if env.dtype != jnp.float64:
        raise ValueError("Direct J/K requires float64 environment.")
    if not (with_j or with_k):
        return jnp.zeros_like(d), jnp.zeros_like(d)
    # All wrappers must bind the same static topology, policy and primal mask.
    options = (
        tuple(map(tuple, np.asarray(atm).tolist())),
        tuple(map(tuple, np.asarray(bas).tolist())),
        bool(cart),
        float(cutoff),
        int(workers),
        bool(with_j), bool(with_k),
        private_output_bytes, bool(reference), integral_device,
    )
    flat = d.reshape(-1, n, n)
    count = len(flat)
    real = (
        jnp.concatenate((flat.real, flat.imag), axis=0) if jnp.iscomplexobj(d) else flat
    )
    if (coefficients is None) != (exponents is None):
        raise ValueError("Direct basis AD requires both coefficients and exponents.")
    if coefficients is not None:
        from .autodiff.direct_basis import basis_value

        coefficients, exponents = map(jnp.asarray, (coefficients, exponents))
        basis = np.asarray(bas)
        for name, value, size in (("coefficients", coefficients, int(np.sum(basis[:, 2]*basis[:, 3]))),
                                   ("exponents", exponents, int(np.sum(basis[:, 2])))):
            if value.dtype != jnp.float64 or value.shape != (size,):
                raise ValueError(f"Direct {name} must have float64 dtype and shape {(size,)}.")
        if coordinates is None:
            raise ValueError("Direct basis AD requires explicit coordinates.")
        coordinates = jnp.asarray(coordinates, dtype=env.dtype)
        if coordinates.shape != (len(atm), 3):
            raise ValueError("Direct J/K coordinates must contain every nuclear and basis-center atom.")
        screen = reference[0] if reference else jnp.zeros((0, n, n), dtype=env.dtype)
        out = basis_value(*options, rsh_mix=_rsh_mix)(env, coefficients, exponents, coordinates, real, screen)
    elif coordinates is None:
        out = _direct_operator(*options).bind(env, real, *reference)
    else:
        coordinates = jnp.asarray(coordinates, dtype=env.dtype)
        if coordinates.shape != (len(atm), 3):
            raise ValueError("Direct J/K coordinates must contain every nuclear and basis-center atom.")
        out = _direct_geometry_value(*options)(env, coordinates, real, *reference)
    if jnp.iscomplexobj(d):
        out = out[:, :count] + 1j * out[:, count:]
    out = out.reshape(int(with_j) + int(with_k), *d.shape)
    return (out[0] if with_j else jnp.zeros_like(d),
            out[-1] if with_k else jnp.zeros_like(d))


@lru_cache(maxsize=16)
def _packed_operator(with_j=True, with_k=True, max_memory=64.):
    from ...molecular.jk import _build_jk_from_packed_jax
    from .autodiff.common import register_eager_dispatch

    primitive = core.Primitive("gradscf_packed_jk")
    nops = int(with_j) + int(with_k)

    def reference(e, d):
        coulomb, exchange = _build_jk_from_packed_jax(
            e, d, with_j=with_j, with_k=with_k, max_memory=max_memory)
        return jnp.stack([v for v, include in ((coulomb, with_j), (exchange, with_k))
                          if include])

    def apply(eri, density):
        register_integrals()
        call = jax.ffi.ffi_call(
            "gradscf_packed_jk_cpu_v1",
            jax.ShapeDtypeStruct((nops, *density.shape), jnp.float64),
            vmap_method="sequential",
        )
        return call(eri, density, with_j=np.int32(with_j), with_k=np.int32(with_k))

    # Eager calls must honor the CPU FFI / portable CUDA lowering selection.
    register_eager_dispatch(primitive)
    primitive.def_abstract_eval(
        lambda e, d: jax.core.ShapedArray((nops, *d.shape), jnp.float64)
    )
    mlir.register_lowering(primitive, mlir.lower_fun(reference, multiple_results=False))
    mlir.register_lowering(
        primitive, mlir.lower_fun(apply, multiple_results=False), platform="cpu"
    )

    def jvp(primals, tangents):
        e, d = primals
        de, dd = tangents
        value = primitive.bind(e, d)
        tangent = ad.Zero(jax.core.ShapedArray(value.shape, value.dtype))
        if not isinstance(de, ad.Zero):
            tangent = primitive.bind(de, d)
        if not isinstance(dd, ad.Zero):
            part = primitive.bind(e, dd)
            tangent = part if isinstance(tangent, ad.Zero) else tangent + part
        return value, tangent

    def transpose(cot, e, d):
        if ad.is_undefined_primal(e):
            if ad.is_undefined_primal(d):
                raise ValueError("A bilinear J/K transpose needs one known primal.")
            if isinstance(cot, ad.Zero):
                return ad.Zero(e.aval), None
            # The ERI cotangent uses the portable bounded scatter path;
            # density derivatives use the fast self-adjoint native operator.
            _, pullback = jax.vjp(
                lambda x: reference(x, d), jnp.zeros(e.aval.shape, e.aval.dtype)
            )
            return pullback(cot)[0], None
        if not ad.is_undefined_primal(d):
            return None, None
        if isinstance(cot, ad.Zero):
            return None, ad.Zero(d.aval)
        return None, _density_transpose(lambda d: primitive.bind(e, d), cot)

    def batch(args, axes):
        size = next(x.shape[a] for x, a in zip(args, axes) if a is not None)
        arrays = tuple(batching.bdim_at_front(x, a, size) for x, a in zip(args, axes))
        return jax.lax.map(lambda xs: primitive.bind(*xs), arrays), 0

    ad.primitive_jvps[primitive] = jvp
    ad.primitive_transposes[primitive] = transpose
    batching.primitive_batchers[primitive] = batch
    return primitive


def packed_jk(eri, density, *, with_j=True, with_k=True, max_memory=None):
    """Native s8 value/density AD; ERI VJP uses bounded JAX scatters."""
    if eri.ndim != 1:
        raise ValueError("The native packed J/K operator requires s8 ERIs.")
    _validate_selection(with_j, with_k)
    if not (with_j or with_k):
        return jnp.zeros_like(density), jnp.zeros_like(density)
    n = density.shape[-1]
    flat = density.reshape(-1, n, n)
    count = len(flat)
    d = (
        jnp.concatenate((flat.real, flat.imag), axis=0)
        if jnp.iscomplexobj(flat)
        else flat
    )
    out = _packed_operator(bool(with_j), bool(with_k),
                           64. if max_memory is None else float(max_memory)).bind(eri, d)
    if jnp.iscomplexobj(flat):
        out = out[:, :count] + 1j * out[:, count:]
    out = out.reshape(int(with_j) + int(with_k), *density.shape)
    return (out[0] if with_j else jnp.zeros_like(density),
            out[-1] if with_k else jnp.zeros_like(density))


def _selected_jk(provider, density, *, with_j=True, with_k=True,
                 screening_threshold=0., workers=1, omega=0., screen_density=None):
    """Select native operators while preserving legacy provider signatures."""
    from ...plan import _validate_omega

    _validate_selection(with_j, with_k)
    omega = _validate_omega(omega)
    if type(provider) in (NativeDirectBasis, ProjectedNativeDirectBasis):
        range_options = {"omega": omega} if omega else {}
        if screen_density is not None:
            range_options["screen_density"] = screen_density
        return provider.get_jk(density, with_j=with_j, with_k=with_k,
                               screening_threshold=screening_threshold, workers=workers,
                               **range_options)
    if screen_density is not None:
        raise NotImplementedError("screen_density requires a canonical native J/K provider.")
    if omega:
        raise NotImplementedError("A nonzero omega requires a native long-range J/K provider.")
    j_mat, k_mat = provider.get_jk(density)
    return (j_mat if with_j else jnp.zeros_like(j_mat),
            k_mat if with_k else jnp.zeros_like(k_mat))
