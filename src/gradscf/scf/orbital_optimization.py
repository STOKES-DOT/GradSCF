"""Fixed-occupation SCF with shared JAX forward and implicit/explicit backward.

Occupations specify a static integer topology. All continuous integral inputs,
including overlap and grid arrays, are explicit differentiable parameters.
"""
from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
import numpy as np

from ._pytree import pytree_dataclass
from ..solvers.nonlinear.minimize import solve_orbitals
from ..solvers.nonlinear import stationary_value
from .autodiff import SCFDifferentiationConfig, attach_scf_backward, normalize_scf_gradient_mode
from .uks import UKSConfig, _raw_fock_and_energy_for_state
from ..dft.xc import hybrid_coeff, xc_type
from ..integrals.backends.native.jk import NativeDirectBasis, ProjectedNativeDirectBasis
from .rsh import local_xc_spec, rsh_preset, validate_rsh_inputs
from .._memory import (jaxpr_temporary_bytes, tree_storage_bytes,
    validate_memory_mb, validate_reserved_bytes, workspace_bytes)


@pytree_dataclass(static_fields=('optimizer_message', 'polishing_status', 'gradient_mode'))
@dataclass(frozen=True)
class OrbitalOptimizationResult:
    """Array-valued result usable under JIT/grad; stationarity is not stability.

    Gradient norm is half the real orbital-angle gradient norm in the final
    tangent frame. Histories have fixed shapes and include inactive entries.
    ``evaluations`` counts primary objective/line-search calls; HVP calls are
    not separately counted. Use the returned physical density for observables;
    individual orbitals retain gauge freedom within equal-occupation spaces.
    """
    total_energy: jax.Array
    density_matrix: jax.Array
    mo_coeff: jax.Array
    mo_occ: jax.Array
    fock_matrix: jax.Array
    gradient_norm: jax.Array
    stationary: jax.Array
    optimizer_success: jax.Array
    optimizer_status: jax.Array
    optimizer_message: str
    iterations: jax.Array
    evaluations: jax.Array
    initial_energy: jax.Array
    polishing_steps: jax.Array
    polishing_hvp_evaluations: None
    roundoff_energy_allowance: jax.Array
    polishing_status: str
    stage_history: tuple
    polishing_history: tuple
    gradient_mode: str


def _orthonormalize(coeff, metric, *, reference_metric=None):
    """Cholesky transport includes the moving AO metric without eigengauge AD."""
    def transport(c):
        gram = c.conj().T @ (metric if reference_metric is None else metric-reference_metric) @ c
        if reference_metric is not None:
            # A validated numerical SCF origin is already orthonormal within
            # roundoff. Keep it fixed at S=S0; the live S-S0 retains Pulay AD.
            gram = gram+jnp.eye(gram.shape[-1], dtype=gram.dtype)
        lower = jnp.linalg.cholesky(.5*(gram+gram.conj().T))
        return solve_triangular(lower.conj(), c.T, lower=True).T
    return jax.vmap(transport)(coeff)


def _concrete(value):
    return None if isinstance(value, jax.core.Tracer) else np.asarray(value)


def _native_workspace(provider, workers, cutoff=0.):
    if provider is None:
        return 0
    from ..integrals.backends.native.jk import NativeDirectBasis, native_jk_workspace_bytes
    primitive = getattr(provider, 'primitive_basis', provider)
    if not isinstance(primitive, NativeDirectBasis):
        # Opaque providers remain caller-owned through reserved_bytes.
        return 0
    size = native_jk_workspace_bytes(primitive, workers, cutoff)
    if size is None:
        raise ValueError('Native orbital workspace requires complete shell metadata')
    # The existing native estimate includes worker-private shell/table/ENV
    # storage; primal and the two derivative orientations can overlap.
    return 3*size


def _rotation_pairs(method, occupation_rows):
    """Static unequal-occupation pairs in the orbital-angle packing order."""
    occupations = np.asarray(occupation_rows)
    pairs = []
    for occ in ([occupations] if method == 'roks' else occupations):
        different = occ[..., :, None] != occ[..., None, :]
        if different.ndim == 3:
            different = np.any(different, axis=0)
        pairs.append(np.where(np.triu(different, 1)))
    return tuple(pairs)


def _orbital_gap_diagonal(method, occupation_rows, coeff, fock):
    """Frozen-Fock part of the full energy-angle Hessian, in Hartree."""
    occupations = jnp.asarray(occupation_rows)
    pairs = _rotation_pairs(method, occupation_rows)
    blocks = jnp.broadcast_to(coeff, fock.shape) if method == 'roks' else coeff
    eps = jnp.einsum('spi,spq,sqi->si', blocks.conj(), fock, blocks).real
    if method == 'roks':
        i, a = pairs[0]
        return 2*jnp.sum((occupations[:, i]-occupations[:, a])*(eps[:, a]-eps[:, i]), axis=0)
    gaps = []
    for spin, (i, a) in enumerate(pairs):
        gap = 2*(occupations[spin, i]-occupations[spin, a])*(eps[spin, a]-eps[spin, i])
        gaps.extend((gap, gap) if method == 'gks' else (gap,))
    return jnp.concatenate(gaps)


@lru_cache(maxsize=64)
def _gap_function(method, occupation_rows, density_from, evaluate):
    """Cache only the callback identity; physical arrays remain arguments."""
    def diagonal(coeff, args):
        _, fock = evaluate(density_from(coeff), args)
        return _orbital_gap_diagonal(method, occupation_rows, coeff, fock)
    return diagonal


@lru_cache(maxsize=64)
def _rotation_functions(method, occupation_rows):
    """Shared occupation topology, Cayley rotations and density construction."""
    occupations = np.asarray(occupation_rows)
    common = method == 'roks'
    generalized = method == 'gks'
    n = occupations.shape[-1]
    pairs = _rotation_pairs(method, occupation_rows)
    sizes = [len(i) for i, _ in pairs]
    dimension = sum(sizes)*(2 if generalized else 1)

    def rotate(angles, base):
        matrices, offset = [], 0
        for block, ((i, a), size) in enumerate(zip(pairs, sizes)):
            values = angles[offset:offset+size]
            offset += size
            if generalized:
                values = values+1j*angles[offset:offset+size]
                offset += size
            kappa = jnp.zeros((n,n), dtype=base.dtype)
            kappa = kappa.at[i,a].set(values).at[a,i].set(-values.conj())
            # Cayley retraction is unitary for anti-Hermitian kappa and has
            # the same tangent at zero as exp(kappa). Its linear-solve AD avoids
            # the large higher-order scaling/squaring graph in force training.
            identity=jnp.eye(n,dtype=base.dtype)
            rotation=jnp.linalg.solve(identity-.5*kappa,identity+.5*kappa)
            matrices.append(base[block] @ rotation)
        return jnp.stack(matrices)

    def density_from(coeff):
        blocks = jnp.broadcast_to(coeff, (len(occupations),n,n)) if common else coeff
        return jnp.einsum('spi,si,sqi->spq', blocks, jnp.asarray(occupations), blocks.conj())

    return dimension, rotate, density_from


@lru_cache(maxsize=64)
def _problem_functions(method, xc_spec, collinear, occupation_rows, *, uks_config=None):
    dimension, rotate, density_from = _rotation_functions(method, occupation_rows)
    generalized = method == 'gks'
    if generalized:
        from .gks import GKSConfig, generalized_energy_and_fock
        cfg = GKSConfig(xc_spec=xc_spec, collinear=collinear)
        def evaluate(density, args, *, compute_potential=True):
            if args.get('grid_ao') is not None:
                raise NotImplementedError('Generalized orbital minimization requires dense grid AO data.')
            total, _, fock = generalized_energy_and_fock(density=density[0],
                hcore=args['hcore'], eri=args['eri'], nuclear_repulsion=args['nuclear_repulsion'],
                ao=args['ao'], ao_deriv1=args['ao_deriv1'], grid_weights=args['grid_weights'], config=cfg,
                compute_potential=compute_potential)
            return total, fock[None] if compute_potential else None
    else:
        kind = xc_type(local_xc_spec(xc_spec))
        if kind not in {'HF','LDA','GGA'}:
            raise NotImplementedError('Orbital minimization supports HF, LDA and GGA/global hybrids.')
        cfg = uks_config or UKSConfig(xc_spec=xc_spec)
        def evaluate(density, args, *, compute_potential=True):
            if (compute_potential and method == 'roks' and cfg.jk_backend == 'direct'
                    and occupation_rows[0] == occupation_rows[1]
                    and type(args.get('direct_basis')) in (NativeDirectBasis, ProjectedNativeDirectBasis)):
                # The shared-orbital tangent remains spin unpolarized. Reuse
                # the SCF one-density builder instead of two identical spins.
                from .rks import RKSConfig, _make_jk_builder, _energy_and_raw_fock_for_density
                restricted = RKSConfig(xc_spec=xc_spec, jk_backend='direct',
                    direct_scf_tol=cfg.direct_scf_tol, direct_scf_workers=cfg.direct_scf_workers,
                    density_floor=cfg.density_floor, potential_clip=cfg.potential_clip)
                alpha = 1. if rsh_preset(xc_spec) is not None else float(hybrid_coeff(xc_spec))
                builder = _make_jk_builder(None, restricted, direct_basis=args['direct_basis'],
                                           with_k=abs(alpha) > 1e-14)
                total, _, fock, _, _ = _energy_and_raw_fock_for_density(
                    density=density.sum(axis=0), mo_coeff=None, mo_occ=None, mo_energy=None,
                    jk_builder=builder, ao=args['ao'], ao_deriv1=args['ao_deriv1'],
                    weights=args['grid_weights'], h=args['hcore'], enuc=args['nuclear_repulsion'],
                    alpha=jnp.asarray(alpha, dtype=density.dtype), cfg=restricted, xc_kind=kind,
                    grid_ao=args.get('grid_ao'))
                if args.get('dispersion_energy') is not None:
                    total = total+args['dispersion_energy']
                return total, jnp.stack([fock, fock]) if compute_potential else None
            total, _, fa, fb = _raw_fock_and_energy_for_state(
                density_a=density[0], density_b=density[1], ao=args['ao'],
                ao_deriv1=args['ao_deriv1'], weights=args['grid_weights'], h=args['hcore'],
                eri=args['eri'], df_factors=None, enuc=args['nuclear_repulsion'],
                alpha=jnp.asarray(1. if rsh_preset(xc_spec) is not None else hybrid_coeff(xc_spec),
                                  dtype=density.dtype), cfg=cfg, xc_kind=kind,
                eri_lr=args.get('eri_lr'), dispersion_energy=args.get('dispersion_energy'),
                compute_potential=compute_potential, direct_basis=args.get('direct_basis'),
                grid_ao=args.get('grid_ao'))
            return total, jnp.stack([fa,fb]) if compute_potential else None

    def energy(angles, base, args):
        return evaluate(density_from(rotate(angles, base)), args, compute_potential=False)[0]
    return dimension, rotate, density_from, evaluate, energy


def _brillouin_gradient(method, occupation_rows, coeff, density_from, evaluate, args, *,
                       known_variational=False):
    """Body-frame residual packed into the real orbital-rotation coordinates."""
    density = density_from(coeff)
    fock = (evaluate(density, args)[1] if known_variational else
            jax.grad(lambda d: evaluate(d, args, compute_potential=False)[0])(density))
    if method == 'gks' and not known_variational:
        # JAX's complex scalar gradient is conjugate to the physical Fock.
        fock = fock.conj()
    fock = .5*(fock+jnp.swapaxes(fock.conj(), -1, -2))
    blocks = jnp.broadcast_to(coeff, fock.shape)
    fock_mo = jnp.einsum('spi,spq,sqj->sij', blocks.conj(), fock, blocks, precision='highest')
    occupations = jnp.asarray(occupation_rows)
    gradient = 2*(occupations[:, None, :]-occupations[:, :, None])*fock_mo
    pairs = _rotation_pairs(method, occupation_rows)
    if method == 'roks':
        return gradient.sum(axis=0)[pairs[0]]
    if method == 'gks':
        packed = gradient[0][pairs[0]]
        return jnp.concatenate([packed.real, packed.imag])
    return jnp.concatenate([block[pair] for block, pair in zip(gradient, pairs)])


def _small_response_memory(residual, origin, inputs, memory):
    """Budget both batched orbital actions before replacing a Krylov solve."""
    if not memory:
        return memory
    from ..solvers.memory import plan_linear
    from ..solvers.types import LinearSolverConfig

    n = origin.size
    # Trace shapes only. The direct solve applies the live orbital Jacobian
    # (or its transpose) to n columns, with the same AO inputs in every lane.
    action = lambda x: residual(x, inputs)
    scratch = sum(jaxpr_temporary_bytes(jax.make_jaxpr(derivative(action))(origin))
                  for derivative in (jax.jacfwd, jax.jacrev))
    reserved = memory['reserved_bytes'] + tree_storage_bytes(inputs, origin) + origin.nbytes
    scratch += memory['operator_min_bytes']
    try:
        plan_linear(n, origin.dtype, LinearSolverConfig(method='direct', max_dense=n),
                    memory['max_memory'], resident_bytes=reserved + origin.nbytes,
                    operator_min_bytes=scratch)
    except ValueError:
        return None  # Keep the original, independently budgeted GMRES route.
    return dict(memory, reserved_bytes=reserved, operator_min_bytes=scratch)


def _minimize(*, method, overlap, hcore, eri, nuclear_repulsion, ao, ao_deriv1,
              grid_weights, mo_coeff, mo_occ, xc_spec, collinear, max_iterations,
              gradient_tolerance, gradient_mode, differentiation, orthonormalize_initial,
              eri_lr=None, dispersion_energy=None, grid_ao=None,
              direct_basis=None, direct_scf_tol=0.0, direct_scf_workers=1,
              max_memory=None, reserved_bytes=0, orbital_cholesky=None, _moving_scf=False):
    maximum = None if max_memory is None else validate_memory_mb(max_memory)
    reserved = validate_reserved_bytes(reserved_bytes)
    sources = (overlap, hcore, eri, nuclear_repulsion, ao, ao_deriv1, grid_weights,
               mo_coeff, mo_occ, eri_lr, dispersion_energy, grid_ao, direct_basis, orbital_cholesky)
    jk_backend = 'direct' if direct_basis is not None else 'full'
    if direct_basis is not None:
        if method == 'gks':
            raise NotImplementedError('Direct GKS orbital minimization is not supported.')
        if not callable(getattr(direct_basis, 'get_jk', None)) or not hasattr(direct_basis, 'nao'):
            raise TypeError('direct_basis must provide nao and a callable get_jk.')
        if eri is not None and jnp.size(eri):
            raise ValueError('Direct orbital minimization requires eri=None or an empty ERI array.')
    elif eri is None or not jnp.size(eri):
        raise ValueError('Orbital minimization requires ERIs or a direct_basis provider.')
    rsh = validate_rsh_inputs(xc_spec, eri, eri_lr, dispersion_energy,
                              jk_backend=jk_backend, direct_basis=direct_basis)
    if rsh is not None and method == 'gks':
        raise NotImplementedError('Range-separated GKS orbital minimization is not supported.')
    config = differentiation or SCFDifferentiationConfig(mode=gradient_mode or 'implicit')
    preserve_seed = (max_iterations == 0 and not orthonormalize_initial and method != 'gks'
                     and config.require_converged and config.regularization == 0.)
    if (max_iterations < 0 or gradient_tolerance <= 0
            or (max_iterations == 0 and config.mode != 'implicit')):
        raise ValueError('Optimizer iterations must be positive (zero requires implicit mode), and gradient tolerance positive.')
    if gradient_mode is not None and normalize_scf_gradient_mode(gradient_mode) != config.mode:
        raise ValueError('gradient_mode and differentiation.mode disagree.')
    s, c = jnp.asarray(overlap), jnp.asarray(mo_coeff)
    if not jax.config.x64_enabled:
        raise ValueError('Orbital minimization requires JAX float64/complex128.')
    n = s.shape[0]
    if s.shape != (n,n):
        raise ValueError('Overlap must be square.')
    if direct_basis is not None and direct_basis.nao != n:
        raise ValueError('direct_basis AO dimensions must match the overlap.')
    try:
        occ = np.asarray(mo_occ)
    except jax.errors.TracerArrayConversionError as exc:
        raise ValueError('mo_occ is a static integer occupation topology; close over it before JIT.') from exc
    if method == 'gks':
        if c.shape != (2*n,2*n) or occ.shape != (2*n,):
            raise ValueError('Expected complete spinor coefficients and occupations.')
        metric, coeff, occ = jnp.kron(jnp.eye(2),s), c.astype(jnp.complex128)[None], occ[None]
    else:
        expected = (n,n) if method=='roks' else (2,n,n)
        if c.shape != expected or occ.shape != (2,n):
            raise ValueError(f'Expected mo_coeff shape {expected} and mo_occ shape {(2,n)}.')
        if jnp.iscomplexobj(c) or jnp.iscomplexobj(s):
            raise ValueError('UKS/ROKS currently requires real inputs.')
        if c.dtype != jnp.float64:
            raise ValueError('Orbital minimization requires float64 coefficients.')
        metric, coeff = s, c[None] if method=='roks' else c
    if not np.all(np.isfinite(occ)) or np.any((occ!=0.) & (occ!=1.)):
        raise ValueError('Orbital minimization requires integer occupations 0/1.')
    if rsh is not None and method == 'roks' and not np.array_equal(occ[0], occ[1]):
        raise NotImplementedError('Range-separated shared orbitals currently require closed-shell occupations.')
    for array in (coeff, metric):
        concrete = _concrete(array)
        if concrete is not None and not np.all(np.isfinite(concrete)):
            raise ValueError('Orbital inputs must be finite.')
    native = 0
    if maximum is not None:
        resident = reserved+tree_storage_bytes(sources, coeff, metric)
        workspace_bytes(maximum, resident_bytes=resident)
        # Initial transport, density/Fock outputs and returned coefficients
        # are complete mandatory matrices, including a zero-angle space.
        matrix = jax.ShapeDtypeStruct(coeff.shape, coeff.dtype)
        spin = jax.ShapeDtypeStruct((2, n, n), coeff.dtype)
        outputs = tree_storage_bytes(matrix)+2*tree_storage_bytes(spin)
        transport = jaxpr_temporary_bytes(jax.make_jaxpr(_orthonormalize)(coeff, metric))
        from ..integrals.backends.native.workspace import bind_jk_workspace
        direct_basis = bind_jk_workspace(direct_basis, workers=direct_scf_workers,
            max_memory=maximum, resident_bytes=resident+outputs+transport, cutoff=direct_scf_tol)
        native = _native_workspace(direct_basis, direct_scf_workers, direct_scf_tol)
        workspace_bytes(maximum, resident_bytes=resident+native+outputs+transport)
    gram = coeff.conj().swapaxes(-1,-2) @ metric @ coeff
    concrete = _concrete(gram)
    if concrete is not None and not orthonormalize_initial:
        if not np.allclose(concrete, np.eye(coeff.shape[-1]), atol=1e-8, rtol=0):
            raise ValueError('Initial orbitals must be metric-orthonormal; set orthonormalize_initial=True to transport a seed.')
    topology = tuple(tuple(float(x) for x in row) for row in occ)
    uks_config = UKSConfig(xc_spec=xc_spec, jk_backend=jk_backend,
                           direct_scf_tol=direct_scf_tol, direct_scf_workers=direct_scf_workers)
    known_variational = (method != 'gks' and
        type(direct_basis) in (NativeDirectBasis, ProjectedNativeDirectBasis))
    dimension, rotate, density_from, evaluate, energy = _problem_functions(
        method, xc_spec, collinear, topology, uks_config=uks_config)
    if orbital_cholesky is not None:
        if (method != "roks" or not preserve_seed or topology[0] != topology[1]
                or direct_scf_tol != 0 or not known_variational or dimension == 0):
            raise ValueError("Orbital factors require unscreened closed-shell direct reference response.")
        if orbital_cholesky.shape != (dimension, dimension) or orbital_cholesky.dtype != coeff.dtype:
            raise ValueError("Orbital factor shape or dtype does not match the rotation space.")
    diagonal = (_gap_function(method, topology, density_from, evaluate)
        if dimension > 32 and method in {'uks', 'roks'}
        and xc_type(local_xc_spec(xc_spec)) == 'HF' else None)
    args = dict(metric=metric, hcore=jnp.asarray(hcore), eri=None if eri is None else jnp.asarray(eri),
        nuclear_repulsion=jnp.asarray(nuclear_repulsion), ao=jnp.asarray(ao),
        ao_deriv1=jnp.asarray(ao_deriv1), grid_weights=jnp.asarray(grid_weights),
        grid_ao=grid_ao, direct_basis=direct_basis)
    if rsh is not None:
        # Present physical arrays cross the implicit boundary as dynamic leaves.
        # A native direct provider supplies LR exchange without an ERI array.
        args.update(eri_lr=None if eri_lr is None else jnp.asarray(eri_lr),
                    dispersion_energy=None if dispersion_energy is None else jnp.asarray(dispersion_energy))
    initial = coeff if preserve_seed else _orthonormalize(coeff, metric)
    if maximum is None:
        initial_energy = evaluate(density_from(initial),args)[0]
    solve_args, solve_coeff = args, initial
    if config.mode == 'implicit':
        solve_args, solve_coeff = jax.tree.map(jax.lax.stop_gradient, (args,initial))
    forward = None
    if dimension and max_iterations:
        memory = ({} if maximum is None else dict(max_memory=maximum,
            reserved_bytes=reserved+tree_storage_bytes(sources, coeff, metric,
                exclude=(args, initial)), operator_min_bytes=native))
        forward = solve_orbitals(solve_args, solve_coeff, energy=energy, rotate=rotate,
            dimension=dimension, max_iterations=max_iterations, gradient_tolerance=gradient_tolerance,
            hessian_diagonal=diagonal, **memory)
        final, norm = forward.coeff, forward.gradient_norm
        iterations, evaluations, stages, history = forward.iterations, forward.evaluations, forward.stages, forward.polishing
    else:
        final = solve_coeff
        origin = jnp.zeros(dimension, dtype=coeff.real.dtype)
        norm = jnp.asarray(0., dtype=coeff.real.dtype)
        if dimension:
            gradient = _brillouin_gradient(method, topology, final, density_from, evaluate, solve_args,
                                           known_variational=known_variational)
            norm = .5*jnp.linalg.norm(gradient)
        iterations, evaluations, stages, history = jnp.asarray(0), jnp.asarray(1), (), ()
    if maximum is not None:
        # The same initial observable follows the fixed-buffer preflight;
        # immutable `initial` and live physical args keep its original AD.
        initial_energy = evaluate(density_from(initial),args)[0]
    stationary = jnp.isfinite(norm) & (norm <= gradient_tolerance)
    if preserve_seed:
        stationary &= jnp.all(jnp.isfinite(gram)) & jnp.all(
            jnp.abs(gram-jnp.eye(coeff.shape[-1], dtype=gram.dtype)) <= 1e-8)
    if config.mode == 'implicit' and dimension:
        anchor = jax.lax.stop_gradient(final)
        origin = jnp.zeros(dimension, dtype=coeff.real.dtype)
        reference_metric = solve_args['metric'] if preserve_seed else None
        root_inputs = args, anchor, reference_metric
        def tangent_energy(angles, root_inputs):
            parameters, anchor, reference = root_inputs
            return energy(angles, _orthonormalize(anchor, parameters['metric'],
                                                reference_metric=reference), parameters)
        def tangent_residual(angles, root_inputs):
            parameters, anchor, reference = root_inputs
            current = rotate(angles, _orthonormalize(anchor, parameters['metric'],
                                                    reference_metric=reference))
            return _brillouin_gradient(method, topology, current, density_from, evaluate, parameters,
                                       known_variational=known_variational)
        # Unchecked/regularized response retains its original chart semantics.
        use_brillouin = config.require_converged and config.regularization == 0.
        residual = tangent_residual if use_brillouin else jax.grad(tangent_energy)
        memory = ({} if maximum is None else dict(max_memory=maximum,
            reserved_bytes=reserved+tree_storage_bytes(sources, coeff, metric, initial, initial_energy, forward,
                exclude=(args, anchor, origin, reference_metric)), operator_min_bytes=native))
        # Moving GPU HF models can batch a tiny angle Jacobian in one
        # geometry. A user-supplied factor retains its own checked solve.
        direct_memory = memory if orbital_cholesky is not None else None
        if (_moving_scf and preserve_seed and orbital_cholesky is None and dimension <= 8
                and direct_scf_tol == 0. and rsh is None and xc_type(xc_spec) == 'HF'
                and (known_variational or (direct_basis is None and jnp.ndim(eri) == 4))):
            direct_memory = _small_response_memory(residual, origin, root_inputs, memory)
        if direct_memory is None:
            angles = attach_scf_backward(root_inputs, solution=origin, residual=residual,
                                         config=config, converged=stationary, **memory)
        else:
            from ..solvers.nonlinear import attach_root
            from ..solvers.linear.implicit import checked_linear_solve
            from ..solvers.types import LinearSolverConfig

            # Without a factor the shared direct solver builds the current
            # angle Jacobian. Both cases check the live action and retain AD.
            linear = LinearSolverConfig(method="direct", rtol=config.tolerance,
                                        max_dense=dimension)

            def solve(operator, rhs):
                return checked_linear_solve(operator, rhs, config=linear,
                    cholesky=orbital_cholesky, converged=stationary, **direct_memory)[0]

            angles = attach_root(lambda x: residual(x, root_inputs), origin, tangent_solve=solve)
        final = rotate(angles, _orthonormalize(anchor, metric, reference_metric=reference_metric))
    elif config.mode == 'implicit':
        final = _orthonormalize(jax.lax.stop_gradient(final), metric,
            reference_metric=solve_args['metric'] if preserve_seed else None)
    density = density_from(final)
    total, fock = evaluate(density,args)
    stationary &= jnp.isfinite(total)
    if config.mode == 'implicit' and config.require_converged and dimension:
        # The orbital-angle chart is stationary, not the raw AO coefficients.
        # Its partial input derivative retains metric transport (Pulay terms).
        # Only the reported energy uses this rule; state response and the
        # optimizer/residual callbacks remain unchanged, including failures.
        total = stationary_value(tangent_energy, angles, root_inputs, converged=stationary)
    polishing_steps = sum((row['accepted'].astype(jnp.int32) for row in history), jnp.asarray(0))
    allowance = (jnp.max(jnp.stack([row['energy_allowance'] for row in history]))
                 if history else jnp.asarray(0., dtype=coeff.real.dtype))
    return OrbitalOptimizationResult(
        total_energy=total, density_matrix=density[0] if method=='gks' else density,
        mo_coeff=final if method=='uks' else final[0],
        mo_occ=jnp.asarray(occ[0] if method=='gks' else occ),
        fock_matrix=fock[0] if method=='gks' else fock, gradient_norm=norm, stationary=stationary,
        optimizer_success=stationary, optimizer_status=jnp.where(stationary,0,1),
        optimizer_message='JAX L-BFGS; inspect stationary and gradient_norm',
        iterations=iterations, evaluations=evaluations, initial_energy=initial_energy,
        polishing_steps=polishing_steps, polishing_hvp_evaluations=None,
        roundoff_energy_allowance=allowance, polishing_status='see polishing_history',
        stage_history=stages, polishing_history=history, gradient_mode=config.mode)


def minimize_uks_from_integrals(*, overlap, hcore, eri, nuclear_repulsion, ao, ao_deriv1,
    grid_weights, mo_coeff, mo_occ, xc_spec='hf', max_iterations=500, gradient_tolerance=1e-7,
    gradient_mode=None, differentiation=None, orthonormalize_initial=False,
    eri_lr=None, dispersion_energy=None, grid_ao=None,
    direct_basis=None, direct_scf_tol=0.0, direct_scf_workers=1,
    max_memory=None, reserved_bytes=0, _moving_scf=False):
    """UHF/UKS fixed occupations; backward mode is ``implicit`` or ``explicit``.

    Supply static ``mo_occ`` of shape (2,nao), and float64 coefficients of shape
    (2,nao,nao). Set ``orthonormalize_initial=True`` when varying an overlap with
    a fixed seed. Positive iteration limits use the same forward in both modes.
    Implicit ``max_iterations=0`` validates the supplied seed without L-BFGS or
    Newton polishing, then attaches the same response to a stationary seed.
    With ``orthonormalize_initial=False``, checked real zero-step states keep
    the supplied origin and use a local moving-metric chart for Pulay response.
    A nonstationary seed retains nonfinite derivatives. Unrolled follows
    finite iterates, including initial-orbital dependence; implicit follows the
    stationary branch and returns nonfinite gradients if it has not converged.
    A JAX-pytree AO J/K ``direct_basis`` replaces ERIs; pass ``eri=None``.
    Native providers retain moving coordinates in the stationary response.
    Positive-cutoff geometry AD follows the selected quartet mask away from
    threshold changes. Basis-parameter orders follow the direct provider contract.
    Optional decimal-MB planning covers known forward and implicit-response
    arrays; explicit outer AD, compilation and opaque library storage are not
    a process cap. None retains the original numerical path.
    """
    return _minimize(method='uks', collinear='col', **locals())


def minimize_roks_from_integrals(*, overlap, hcore, eri, nuclear_repulsion, ao, ao_deriv1,
    grid_weights, mo_coeff, mo_occ, xc_spec='hf', max_iterations=500, gradient_tolerance=1e-7,
    gradient_mode=None, differentiation=None, orthonormalize_initial=False,
    eri_lr=None, dispersion_energy=None, grid_ao=None,
    direct_basis=None, direct_scf_tol=0.0, direct_scf_workers=1,
    max_memory=None, reserved_bytes=0, orbital_cholesky=None, _moving_scf=False):
    """ROHF/ROKS shared spatial orbitals; see ``minimize_uks_from_integrals``.

    A lower Cholesky factor of the energy-angle Hessian may be supplied
    for a stationary unscreened direct closed-shell reference. It is used
    only at this anchor. Both linear solves check the original operator.
    """
    return _minimize(method='roks', collinear='col', **locals())


def minimize_gks_from_integrals(*, overlap, hcore, eri, nuclear_repulsion, ao, ao_deriv1,
    grid_weights, mo_coeff, mo_occ, xc_spec='hf', collinear='col', max_iterations=500,
    gradient_tolerance=1e-7, gradient_mode=None, differentiation=None, orthonormalize_initial=False,
    grid_ao=None):
    """GHF/GKS complex spinors with spatial overlap and static 0/1 occupations."""
    return _minimize(method='gks', **locals())


__all__ = ['OrbitalOptimizationResult', 'minimize_uks_from_integrals',
           'minimize_roks_from_integrals', 'minimize_gks_from_integrals']
