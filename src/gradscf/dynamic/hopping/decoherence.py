"""Post-switch electronic decoherence in the adiabatic frame."""
import jax.numpy as jnp


def energy_decoherence(c, energies, active, kinetic, dt, *, constant=.1):
    """Apply Granucci & Persico, JCP 126, 134114 (2007), Eq. (17).

    https://doi.org/10.1063/1.2715585. After the hop decision, multiply
    each inactive amplitude by exp(-dt |E_i-E_a| T/(T+C)) and transfer
    the removed population to the active state without changing its phase.
    T is the post-hop nuclear kinetic energy, C defaults to 0.1 Ha and
    dt is in atomic time. At T=0 the correction vanishes for C>0.
    C=0 uses the unsuppressed rate, including the limit T -> 0+.

    Input is one normalized state vector. Invalid numerical data or a
    positive transfer to a zero amplitude (undefined phase) yield NaNs.
    """
    c, e, a, t, dt, k = map(jnp.asarray, (c, energies, active, kinetic, dt, constant))
    if c.ndim != 1 or not c.size or c.shape != e.shape:
        raise ValueError("Expected matching nonempty amplitude and energy vectors")
    if a.ndim or not jnp.issubdtype(a.dtype, jnp.integer):
        raise ValueError("active must be a scalar integer index")
    if any(x.ndim for x in (t, dt, k)) or any(jnp.iscomplexobj(x) for x in (e, t, dt, k)):
        raise ValueError("Expected real energies and scalar kinetic, dt and constant")

    valid = ((a >= 0) & (a < c.size) & jnp.all(jnp.isfinite(e))
             & (t >= 0.) & (dt >= 0.) & (k >= 0.)
             & jnp.isfinite(t) & jnp.isfinite(dt) & jnp.isfinite(k))
    population = abs(c)**2
    valid &= abs(population.sum()-1.) < 1.e-8
    scale = jnp.where(k == 0., 1., t/jnp.where(k == 0., 1., t+k))
    decay = dt*scale*abs(e-e[a])
    # Preserve very small transfers even if exp(-decay) rounds to 1.
    gain = jnp.sum(population*(-jnp.expm1(-2.*decay)))
    size = abs(c[a])
    valid &= (size > 0.) | (gain == 0.)
    phase = c[a]/jnp.where(size > 0., size, 1.)
    restored = phase*jnp.sqrt(population[a]+gain)
    result = (c*jnp.exp(-decay)).at[a].set(jnp.where(gain == 0., c[a], restored))
    return jnp.where(valid, result, jnp.nan)
