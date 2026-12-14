"""Scalar semilocal Gaussian ECP values, with no external chemistry runtime.

Nuclear charges in the ordinary IntegralPlan must already be effective core
charges Z-ncore. Coefficient differentiation uses fixed primitive ECP matrices
and JAX contraction on CPU. The explicit CUDA path differentiates the
AO parameters, floating centers and ECP locations directly.
"""
from dataclasses import dataclass
from collections import defaultdict
import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class AtomicECP:
    ncore: int
    # (angular channel: -1 local, radial power, exponent, coefficient)
    terms: tuple[tuple[int,int,float,float],...]

    def __post_init__(self):
        if not isinstance(self.ncore,int) or self.ncore<0:raise ValueError('ncore must be a nonnegative integer.')
        for l,power,a,c in self.terms:
            if l not in range(-1,5) or power not in range(7) or not np.isfinite([a,c]).all() or a<=0:
                raise ValueError('Invalid scalar ECP term.')

    def as_raw(self):
        """Return the common [ncore, angular channels / radial powers] data format."""
        groups=defaultdict(lambda:[[] for _ in range(7)])
        for l,power,a,c in self.terms:groups[l][power].append([a,c])
        return [self.ncore,[[l,groups[l]] for l in sorted(groups)]]


def evaluate_ecp(plan,parameters,ecps, *, integral_device="auto"):
    if plan.backend!='libcint':raise NotImplementedError('ECP requires the libcint integral interface.')
    if ecps is None or len(ecps)!=len(plan.topology.nuclear_charges):
        raise ValueError('Provide one AtomicECP or None per nucleus.')
    from ..backends.native.autodiff.common import validate_integral_device
    if validate_integral_device(integral_device) == "gpu":
        from ..backends.native.ecp import device_ecp
        return jax.lax.platform_dependent(
            parameters, cuda=lambda p: device_ecp(plan, p, ecps))
    if max(plan.topology.angular_momenta)>3:raise NotImplementedError('Scalar ECP supports orbital l<=3.')
    atm,bas,env=plan.pack(parameters)
    rows=[];values=[];offset=env.size
    for atom,potential in enumerate(ecps):
        if potential is None:continue
        groups=defaultdict(list)
        for l,power,a,c in potential.terms:groups[l,power].append((a,c))
        for (l,power),terms in sorted(groups.items()):
            n=len(terms)
            rows.append([atom,l,n,power,0,offset,offset+n,0])
            values.extend(a for a,c in terms);values.extend(c for a,c in terms);offset+=2*n
    if not rows:return jnp.zeros((plan.topology.nao,)*2,dtype=env.dtype)
    env=jnp.concatenate((env,jnp.asarray(values,dtype=env.dtype)))
    from gradscf.integrals._native import register_integrals
    register_integrals()
    shape = jax.ShapeDtypeStruct((plan.topology.nao,)*2, jnp.float64)
    call = jax.ffi.ffi_call("gradscf_ecp_cpu_v1", shape, vmap_method="sequential")

    def native(buffer):
        return call(jnp.asarray(atm), jnp.asarray(bas), jnp.asarray(rows, dtype=jnp.int32),
                    buffer, cart=np.int32(plan.topology.cart))

    def host(buffer):
        cpu = jax.devices("cpu")[0]
        with jax.default_device(cpu):
            return np.asarray(native(jax.device_put(buffer, cpu)))

    def bridge(buffer):
        return jax.pure_callback(host, shape, buffer, vmap_method="sequential")

    return jax.lax.platform_dependent(env, cpu=native, default=bridge)


__all__=['AtomicECP']
