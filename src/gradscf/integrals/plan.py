"""Reusable static integral plans with freshly bound basis parameters."""
from dataclasses import dataclass, replace
from functools import lru_cache
from numbers import Real

import jax
import jax.numpy as jnp
import numpy as np

from .capabilities import backend_capabilities
from .basis.types import BasisTopology
from .backends.native import packing as native_packing
from .basis.types import check_parameter_shapes


def _validate_omega(omega):
    """Static nonnegative erf-Coulomb range parameter, in inverse Bohr."""
    if isinstance(omega, jax.core.Tracer):
        raise NotImplementedError("omega must be static; omega differentiation is not supported.")
    if isinstance(omega, (bool, np.bool_)) or not isinstance(omega, Real):
        raise TypeError("omega must be a static real scalar.")
    omega = float(omega)
    if not np.isfinite(omega) or omega < 0 or omega > np.sqrt(np.finfo(np.float64).max) / 2:
        raise ValueError("omega must be finite, nonnegative and at most sqrt(float64.max)/2.")
    return omega


@dataclass(frozen=True)
class IntegralPlan:
    topology: BasisTopology
    backend: str
    atm: object
    bas: object
    env_size: int

    def pack(self, parameters, *, origin=None):
        """Pack native tables with current differentiable basis parameters."""
        return native_packing.pack(self, parameters, origin=origin)

    def _pack(self, parameters, coefficients, *, origin=None):
        return native_packing.pack_environment(self, parameters, coefficients, origin=origin)

    def coefficient_data(self, parameters, *, active_shells=None, separate_exponents=False):
        """Separate normalized coefficients and optional exponents from ENV."""
        return native_packing.coefficient_data(
            self, parameters, active_shells=active_shells,
            separate_exponents=separate_exponents)

    def _direct_inputs(self, parameters):
        """Normalize once, retaining independent coefficient/exponent operands."""
        fixed = replace(parameters, centers=jnp.zeros_like(parameters.centers),
                        nuclear_coords=jnp.zeros_like(parameters.nuclear_coords))
        _, _, env, coefficients, exponents = self.coefficient_data(fixed, separate_exponents=True)
        return env, coefficients, exponents

    def _dipole_origin(self, parameters):
        total = sum(self.topology.nuclear_charges)
        if not total:
            return jnp.zeros(3)
        charges = jnp.asarray(self.topology.nuclear_charges)
        return jnp.einsum("a,ar->r", charges, parameters.nuclear_coords) / total

    def _evaluate_one_electron(self, operator, operands, coords, origin):
        from .backends.native.autodiff.evaluation import evaluate_differentiable

        env, coefficients, exponents = operands
        return evaluate_differentiable(
            operator, self.atm, self.bas, env, coefficients, coords, origin,
            self.topology.nao, cart=self.topology.cart, exponents=exponents,
        )

    def evaluate_scf_one_electron(self, parameters, *, include_dipole, _inputs=None):
        """Evaluate S, T, nuclear attraction and optional dipole with one binding."""
        operands = self._direct_inputs(parameters) if _inputs is None else _inputs
        coords = jnp.concatenate((parameters.nuclear_coords, parameters.centers), axis=0)
        origin = jnp.zeros(3, dtype=jnp.float64)
        overlap, kinetic, nuclear = (
            self._evaluate_one_electron(operator, operands, coords, origin)
            for operator in ("overlap", "kinetic", "nuclear")
        )
        dipole = (
            self._evaluate_one_electron("dipole", operands, coords, self._dipole_origin(parameters))
            if include_dipole else None
        )
        return overlap, kinetic, nuclear, dipole

    def projected_direct(self, parameters, *, integral_device="auto"):
        """Direct J/K with explicit contraction-coefficient response.

        For fixed exponents, differentiate both density and output projections
        in JAX. Primitive integrals follow integral_device and never form a
        four-index tensor. Use zero screening for parity with contracted J/K.
        Storage and cost now scale with the primitive AO count. The regular
        get_jk path does not pay for this opt-in basis response.
        """
        from .basis.contraction import _single_primitive_shells, contraction_matrix
        from .backends.native.jk import NativeDirectBasis, ProjectedNativeDirectBasis

        transform = contraction_matrix(self.topology, parameters)
        primitive, raw = _single_primitive_shells(self.topology, parameters)
        direct = NativeDirectBasis(make_plan(primitive), raw, integral_device=integral_device)
        return ProjectedNativeDirectBasis(direct, transform)

    def get_jk(self, parameters, density, *, screening_threshold=0., workers=1,
               with_j=True, with_k=True, omega=0., private_output_bytes=None, screen_density=None,
               integral_device="auto", _inputs=None, _rsh_mix=None):
        """Native shell-direct J/K with density and coordinate response.

        Density, first basis-parameter and first/second coordinate responses
        are supported. Positive-cutoff AD follows the selected quartet mask
        away from threshold changes. Mixed basis/coordinate products require
        CPU kernels. Pure/cross basis Hessians and third derivatives are
        unsupported. CUDA primitive basis response needs a plugin exporting
        GradSCFLibintXJKBasisCUDA.
        A static positive omega selects erf(omega*r12)/r12 in inverse Bohr;
        omega=0 retains ordinary Coulomb, including its exact density response.
        Set integral_device="cpu" to keep shell contractions on the host in
        a GPU solve, or "gpu" to require native CUDA support for each product.
        """
        omega = _validate_omega(omega)
        if omega and integral_device == "gpu":
            from .backends.native.autodiff.libintx_jk import cuda_range_available
            if not cuda_range_available():
                raise NotImplementedError("GPU direct J/K with positive omega requires the "
                                          "range-aware CUDA extension. Rebuild and restart Python.")
        from .backends.native.jk import direct_jk
        if _inputs is None:
            env, coefficients, exponents = self._direct_inputs(parameters)
        else:
            # Derived operands belong to this bound raw state, never a global
            # numerical cache. Normalization retains its ordinary JAX graph.
            check_parameter_shapes(self.topology, parameters)
            env, coefficients, exponents = _inputs
            if env.shape != (self.env_size,):
                raise ValueError("Prepared direct ENV does not match the plan.")
        atm, bas = self.atm, self.bas
        if omega:
            env=env.at[8].set(omega)  # libcint PTR_RANGE_OMEGA
        coordinates=jnp.concatenate((parameters.nuclear_coords,parameters.centers))
        if density.shape[-2:]!=(self.topology.nao,)*2:raise ValueError('Density AO dimensions do not match the plan.')
        return direct_jk(atm,bas,env,density,cart=self.topology.cart,
                         cutoff=screening_threshold,workers=workers,
                         with_j=with_j,with_k=with_k,coordinates=coordinates,
                         coefficients=coefficients, exponents=exponents,
                         private_output_bytes=private_output_bytes, screen_density=screen_density,
                         integral_device=integral_device, _rsh_mix=_rsh_mix)

    def evaluate(self, operator, parameters, *, origin=None, ecps=None, aosym='s1', omega=0.0,zeta=None,
                 shell_slice=None, integral_device="auto"):
        """Bind current values and evaluate an operator.

        For standalone Rinv, `integral_device` selects the host libcint
        engine ("cpu"), the CUDA-resident s–g recurrence ("gpu"), or the
        corresponding native route at execution ("auto"). Use static
        zeta in Bohr**-2, None or +inf for a point, zero for a zero matrix.

        For scalar ECP, "auto" retains the CPU libcint value contract.
        Explicit "gpu" enables a differentiable s–g CUDA evaluation with
        static potentials. Local radial powers 2, 4 and 6 and all semilocal
        Gaussian projector terms are supported. A failed nested radial
        quadrature check produces nonfinite values.

        Reference one-electron calls skip ERI layouts. Reference eager ERI
        calls still rebuild their layouts when binding the current parameters.
        For native ERIs, fixed ``omega > 0`` selects ``erf(omega*r12)/r12``;
        zero retains ordinary Coulomb. Omega is a static nonnegative scalar
        in inverse Bohr; its derivatives and short-range ERIs are unsupported.
        Long-range s4/s8 values and geometry AD currently gather from the full
        ERI, so their temporary storage remains O(nao**4).
        A static eight-endpoint ``shell_slice`` selects four half-open native
        s1 ERI shell ranges with local AO axes. Ordinary Cartesian windows
        retain coordinate products through order four; other windows retain
        order two. Coefficient/exponent products use only the selected shell
        quartets. On CUDA, bounded windows/products use the CPU shell engine.
        """
        omega = _validate_omega(omega)
        if operator not in ("rinv", "ecp") and integral_device != "auto":
            raise ValueError("Explicit integral_device in evaluate applies only to rinv and ecp.")
        if shell_slice is not None:
            if operator != "eri":
                raise ValueError("shell_slice applies only to ERI.")
            if aosym != "s1":
                raise ValueError("shell_slice requires the s1 ERI layout.")
            from .backends.native.ffi import _eri_shell_slice
            shell_slice, _ = _eri_shell_slice(self.bas, self.topology.cart, shell_slice)
        if omega and operator != "eri":
            raise ValueError("Nonzero omega applies only to the eri operator.")
        if aosym not in {'s1','s4','s8'}:raise ValueError('aosym must be s1, s4 or s8.')
        if aosym!='s1':
            if operator!='eri' or origin is not None or ecps is not None:
                raise ValueError('Packed layouts apply only to ordinary ERI.')
            from .backends.native.autodiff.geometry import evaluate_geometry
            fixed=replace(parameters,centers=jnp.zeros_like(parameters.centers),
                          nuclear_coords=jnp.zeros_like(parameters.nuclear_coords))
            atm,bas,env=self.pack(fixed)
            env=env.at[8].set(omega)
            coords=jnp.concatenate((parameters.nuclear_coords,parameters.centers))
            return evaluate_geometry('eri',atm,bas,env,coords,jnp.zeros(3),
                self.topology.nao,cart=self.topology.cart,compact_layout=0 if aosym=='s4' else 1)
        if operator == "ecp":
            if origin is not None: raise ValueError("origin is not used for ECP integrals.")
            from .basis.ecp import evaluate_ecp
            return evaluate_ecp(self, parameters, ecps, integral_device=integral_device)
        if ecps is not None: raise ValueError("ecps is only used for the ecp operator.")
        caps = backend_capabilities(self.backend)
        if not caps.supports(operator):
            raise NotImplementedError(f"{operator!r} is not supported by {self.backend}.")
        check_parameter_shapes(self.topology, parameters)
        if origin is not None and operator not in {"dipole","rinv"}:
            raise ValueError("origin is meaningful only for dipole or rinv.")
        if origin is not None:
            origin = jnp.asarray(origin,dtype=jnp.float64)
            if origin.shape != (3,):
                raise ValueError("Integral origin must have shape (3,).")
        if operator == "dipole" and origin is None:
            origin = self._dipole_origin(parameters)
        if operator == "rinv":
            if origin is None:
                raise ValueError("rinv requires an explicit origin.")
            from .libcint import _rinv
            return _rinv(self, parameters, origin, zeta, integral_device)
        coords = jnp.concatenate([parameters.nuclear_coords, parameters.centers], axis=0)
        origin = jnp.zeros(3, dtype=jnp.float64) if origin is None else origin
        if operator != "eri":
            operands = self._direct_inputs(parameters)
            return self._evaluate_one_electron(operator, operands, coords, origin)
        fixed = replace(parameters, centers=jnp.zeros_like(parameters.centers),
                        nuclear_coords=jnp.zeros_like(parameters.nuclear_coords))
        if omega:
            # Range-separated basis-parameter products are outside the current
            # contract. Keep ENV live so unsupported tangents fail explicitly;
            # the same libcint geometry family supplies the supported products.
            from .backends.native.autodiff.geometry import evaluate_geometry
            atm,bas,env=self.pack(fixed)
            env=env.at[8].set(omega)
            return evaluate_geometry('eri',atm,bas,env,coords,origin,
                self.topology.nao,cart=self.topology.cart,shell_slice=shell_slice)
        from .backends.native.autodiff.eri_basis import evaluate_eri_basis
        atm,bas,env,coefficients,exponents=self.coefficient_data(fixed,separate_exponents=True)
        env=env.at[8].set(omega)
        return evaluate_eri_basis(atm,bas,env,coefficients,coords,origin,
            self.topology.nao,cart=self.topology.cart,exponents=exponents,shell_slice=shell_slice)


@lru_cache(maxsize=32)
def make_plan(topology, *, backend="libcint"):
    """Cache immutable topology for the sole libcint production interface."""
    if backend != "libcint":
        raise ValueError("Only the libcint integral interface is supported. Remove the old backend selection.")
    atm, bas, offset = native_packing.build_tables(topology)
    return IntegralPlan(topology, backend, atm, bas, offset)
