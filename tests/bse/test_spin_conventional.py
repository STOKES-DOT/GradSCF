"""Unrestricted four-center BSE compared to identical AO factors."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gradscf import bse, gto, gw, scf
from gradscf.bse._spin_conventional import build_spin_operators
from gradscf.gw.screened import build_static_screening


@pytest.mark.parametrize("counts", [(2,1),(1,0),(3,1)])
@pytest.mark.parametrize("tda", [True,False])
def test_spin_operators(counts, tda):
    eye = jnp.eye(3)
    b = jnp.asarray(np.random.default_rng(913).normal(size=(5,3,3)))*.04
    b += b.swapaxes(1,2)
    space = bse.make_bse_space(3,counts)
    cfg = bse.BSEConfig(nroots=1,tda=tda,singlet=None,solver='dense')
    def blocks(t, conventional):
        u = jnp.array([[jnp.cos(t),-jnp.sin(t),0.],[jnp.sin(t),jnp.cos(t),0.],[0.,0.,1.]])
        e = jnp.array([[-.8,-.35,.76],[-.6,.27,.9]])+t*eye[:2]
        f = b*(1+.3*t)
        if conventional:
            source=bse.ConventionalSource(jnp.stack([eye,u]),eri=jnp.einsum("Pij,Pkl->ijkl",f,f))
            a,bb,valid,_=build_spin_operators(e,e,source,space,space,cfg)
        else:
            factors=jnp.stack([f,u.T@f@u])
            w=build_static_screening(e,factors,occupied=space.occupied,virtual=space.virtual)
            a,bb=bse.build_bse_operators(e,factors,space,w,singlet=None)
        trial=jnp.eye(space.size)
        return a.apply(trial) if tda else jnp.stack((a.apply(trial),bb.apply(trial)))
    for actual,ref in zip(jax.jvp(lambda x:blocks(x,True),(.11,),(1.,)),
                          jax.jvp(lambda x:blocks(x,False),(.11,),(1.,))):
        np.testing.assert_allclose(actual,ref,atol=2.e-10,rtol=0.)


@pytest.mark.parametrize("direct", [False,True])
def test_doublet_no_factorization_and_optical_reference(direct,monkeypatch):
    from gradscf.gw import ugw
    mol=gto.M(atom="H 0 0 0; H 0 0 1.4; H 1 .1 3.5",unit="Bohr",basis="sto-3g",spin=1,cart=True)
    mf=scf.UHF(mol,conv_tol=1.e-12,max_cycle=120)
    mf=(mf.direct_scf() if direct else mf).run()
    cfg=dict(nroots=2,singlet=None,tda=False,solver='dense')
    ref=gw.UGW(mf,nw=24).run()
    optical=bse.BSE(ref,**cfg).run()
    f=optical.oscillator_strength()
    def forbidden(*args,**kw):
        raise AssertionError("The four-center path cannot use an AO pair factorization")
    monkeypatch.setattr(ugw,'eri_pair_matrix_to_df_factors',forbidden)
    calc=gw.UGW(mf,nw=24).conventional().run()
    assert calc.converged and calc._ao_factors is None
    actual=bse.BSE(calc,**cfg).run()
    assert actual.converged.all()
    np.testing.assert_allclose(calc.mo_energy,ref.mo_energy,atol=1.e-8,rtol=0.)
    np.testing.assert_allclose(actual.e,optical.e,atol=1.e-8,rtol=0.)
    np.testing.assert_allclose(actual.oscillator_strength(),f,atol=1.e-8,rtol=0.)


@pytest.mark.parametrize("subset", [False, True])
def test_unequal_spin_spaces_have_occupied_major_transition_order(subset):
    n = 5
    rng = np.random.default_rng(271)
    c = jnp.asarray(np.stack([np.linalg.qr(rng.normal(size=(n,n)))[0] for _ in range(2)]))
    b = jnp.asarray(rng.normal(size=(8,n,n))*.025)
    b = b+b.transpose(0,2,1)
    e = jnp.array([[-1.,-.6,-.2,.3,.65],[-.9,-.4,.1,.62,.8]])
    screen = bse.make_bse_space(n,(3,2))
    space = (bse.make_bse_space(n,(3,2),occupied=((1,0),(1,)),virtual=((4,3),(2,4)))
             if subset else screen)
    cfg = bse.BSEConfig(nroots=1,tda=False,singlet=None,solver="dense")
    source = bse.ConventionalSource(c,eri=jnp.einsum("Qij,Qkl->ijkl",b,b))
    a, bb, ok, gap = build_spin_operators(e,e,source,space,screen,cfg)
    assert ok
    factors = jnp.stack([x.T@b@x for x in c])
    state = build_static_screening(e,factors,occupied=screen.occupied,virtual=screen.virtual)
    aref,bref=bse.build_bse_operators(e,factors,space,state,singlet=None)
    trial=jnp.eye(space.size)
    np.testing.assert_allclose(gap,state.min_gap,atol=1.e-14)
    np.testing.assert_allclose(a.apply(trial),aref.apply(trial),atol=2.e-11,rtol=0.)
    np.testing.assert_allclose(bb.apply(trial),bref.apply(trial),atol=2.e-11,rtol=0.)


def test_invalid_spin_integrals_are_rejected():
    e = jnp.array([[-1., .2], [-.9, .3]])
    c = jnp.stack([jnp.eye(2)]*2)
    space = bse.make_bse_space(2, (1,1))
    config = bse.BSEConfig(nroots=1, singlet=None)
    raw = jnp.zeros((2,)*4).at[0,1,1,1].set(.02)
    def validate(tensor):
        source = bse.ConventionalSource(c, eri=tensor)
        return build_spin_operators(e,e,source,space,space,config)[2]
    assert not validate(raw)
    with pytest.raises(NotImplementedError, match="real"):
        validate(raw.astype(jnp.complex128))
