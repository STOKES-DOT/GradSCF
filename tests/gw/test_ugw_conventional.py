"""Four-center unrestricted kernels against exact symmetric factor contractions."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import gw, scf


def _model(t, counts, four):
    b = jnp.asarray(np.random.default_rng(114).normal(size=(4, 3, 3)))*.04
    b = (b + b.swapaxes(-1, -2)) * (.5+t)
    c = jnp.eye(3)
    u = jnp.array([[jnp.cos(t),-jnp.sin(t),0.],[jnp.sin(t),jnp.cos(t),0.],[0.,0.,1.]])
    coeffs = (c,u)
    densities = tuple(x[:, :n] @ x[:, :n].T for x,n in zip(coeffs, counts))
    src = dict(eri=jnp.einsum('Pij,Pkl->ijkl', b, b)) if four else dict(df_factors=b)
    return dict(mo_energy=(jnp.array([-.8,-.3,.45]),jnp.array([-.62,.11,.65])),
                nocc=counts, mo_coeff=coeffs, nw=20, eta=.003, density_matrix=densities,
                fock_matrix=(c*.02, c*.03), hcore_matrix=c*.01, **src)


@pytest.mark.parametrize('counts,orbs', [((2,1),None), ((1,0),(2,0)), ((3,1),None), ((3,0),None)])
def test_four_center_spin_values_and_derivatives(counts, orbs):
    def run(t, four):
        q=gw.g0w0_cd_unrestricted(**_model(t,counts,four), orbs=orbs, qp_tol=1.e-10,
                                  retarded_config=gw.RetardedBatch(3))
        return q.mo_energy, q.converged, q.qp_graphical.selected_index
    def check(t,four):
        value,done,selected=run(t,four)
        d=jax.jvp(lambda a:run(a,four)[0],(t,),(1.,))[1]
        g=jax.grad(lambda a:run(a,four)[0].sum())(t)
        return value,done,selected,d,g
    a,b = [jax.jit(lambda t: check(t,k))(.06) for k in (False,True)]
    assert a[1] and b[1]
    for x,y in zip(a,b):
        np.testing.assert_allclose(x,y,atol=2.e-9,rtol=1.e-8)
    np.testing.assert_allclose(b[3].sum(), b[4], atol=1.e-9)


@pytest.mark.parametrize('update',[False, True])
def test_four_center_outer_response(update):
    def value(t,four):
        q=gw.evgw_cd_unrestricted(**_model(t,(2,1),four), update_w=update, tol=1.e-10,
            max_iter=60,differentiation=scf.SCFDifferentiationConfig(tolerance=1.e-10))
        return q.mo_energy[0,1]-.3*q.mo_energy[1,2]
    x=.04
    a,grad=jax.jit(jax.value_and_grad(lambda t:value(t,True)))(x)
    ref=jax.jit(lambda t:value(t,False))
    np.testing.assert_allclose(a,ref(x),atol=1.e-9,rtol=0.)
    h=1.e-4
    np.testing.assert_allclose(grad,(ref(x+h)-ref(x-h))/(2*h),atol=2.e-7,rtol=1.e-5)


def test_hf_density_subtraction_is_live_in_both_representations():
    def value(t, four):
        kw = _model(.04, (2,1), four)
        kw.pop('fock_matrix')
        a,b = kw['density_matrix']
        kw['density_matrix'] = a+t*jnp.eye(3),b
        return gw.g0w0_cd_unrestricted(**kw, qp_tol=1.e-10).mo_energy[0,1]
    ref = jax.grad(lambda t:value(t,False))(0.)
    assert abs(ref) > 1.e-5
    np.testing.assert_allclose(jax.grad(lambda t:value(t,True))(0.),ref,rtol=1.e-8,atol=1.e-10)
