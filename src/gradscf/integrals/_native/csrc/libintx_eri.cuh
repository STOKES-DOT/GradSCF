// Shared Cartesian Coulomb integrals, gradients and Hessian products.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <type_traits>
#ifdef GRADSCF_USE_LIBINTX_BOYS
#include "libintx/boys/cuda/chebyshev.h"
#include "libintx/cuda/forward.h"
#endif

namespace gradscf::libintx_ffi {
namespace {

constexpr int kMaxL = 4;  // gggg needs Boys orders 0 through 17 (gradient) or 18 (HVP)
constexpr double kPi = 3.14159265358979323846;

#ifdef GRADSCF_USE_LIBINTX_BOYS
using BoysSeed = ::libintx::cuda::Boys;
inline decltype(auto) boys_seed() { return ::libintx::cuda::boys(); }
#else
// F_m(t) = exp(-t)/(2m+1) * 1F1(1, m+3/2, t). Only the downward
// branch requests m>0, with t<=m+1 and m<=18. Cache the FP64 series
// denominators in constant memory to avoid a division in every term.
constexpr int kSeriesTerms = 48;
struct Reciprocals { double v[4*kMaxL+3+kSeriesTerms]; };
__host__ __device__ constexpr Reciprocals half_inverses() {
  Reciprocals result{};
  for (int i=0; i<4*kMaxL+3+kSeriesTerms; ++i) result.v[i]=1./(i+.5);
  return result;
}
__constant__ Reciprocals inverse_half=half_inverses();

struct BoysSeed {
  __device__ double compute(double t, int m) const {
    if (m==0) {
      const double root=sqrt(t);  // radial_terms handles t == 0
      return .5*sqrt(kPi)*erf(root)/root;
    }
    double series=1.;
#pragma unroll 8
    for (int j=kSeriesTerms; j>0; --j)
      series=1.+t*inverse_half.v[m+j]*series;
    return .5*inverse_half.v[m]*exp(-t)*series;
  }
};
inline BoysSeed boys_seed() { return {}; }
#endif

struct AO {
  int center, exponent, coefficient, count, power[3], shell;
  __device__ bool valid(int nenv, int max_l) const {
    if (center < 0 || center > nenv-3 || count < 1 || exponent < 0 ||
        coefficient < 0 || exponent > nenv-count || coefficient > nenv-count)
      return false;
    for (int i=0; i<3; ++i) if (power[i]<0 || power[i]>max_l) return false;
    return power[0]+power[1]+power[2] <= max_l;
  }
  __device__ double scale() const {
    const int l=power[0]+power[1]+power[2];
    return l==0 ? 0.282094791773878143 : (l==1 ? 0.488602511902919921 : 1.);
  }
};

__device__ AO load_ao(const int32_t* rows, int i) {
  const int32_t* p=rows+size_t(i)*8;
  return {p[0],p[1],p[2],p[3],{p[4],p[5],p[6]},p[7]};
}

// Differentiate only the center-dependent scalars. Exponents, contraction
// coefficients and rho remain doubles in both instantiations. The gradient
// path uses ordinary doubles and does not load any tangent data.
struct Dual {
  double value, dot;
  __device__ Dual() = default;
  __device__ Dual(double x, double dx=0.) : value(x), dot(dx) {}
  __device__ Dual& operator+=(Dual b) {
    value+=b.value;
    dot+=b.dot;
    return *this;
  }
  __device__ Dual& operator*=(Dual b) {
    dot=dot*b.value+value*b.dot;
    value*=b.value;
    return *this;
  }
};

__device__ Dual operator+(Dual a, Dual b) { return a+=b; }
__device__ Dual operator-(Dual a, Dual b) { return {a.value-b.value,a.dot-b.dot}; }
__device__ Dual operator-(Dual a) { return {-a.value,-a.dot}; }
__device__ Dual operator*(Dual a, Dual b) { return a*=b; }
__device__ Dual operator*(double a, Dual b) { return {a*b.value,a*b.dot}; }
__device__ Dual operator*(Dual a, double b) { return b*a; }
__device__ Dual operator/(Dual a, double b) { return {a.value/b,a.dot/b}; }
__device__ double primal(double a) { return a; }
__device__ double primal(Dual a) { return a.value; }
__device__ double component(double a) { return a; }
__device__ double component(Dual a) { return a.dot; }
__device__ double exponential(double a) { return exp(a); }
__device__ Dual exponential(Dual a) {
  const double v=exp(a.value);
  return {v,v*a.dot};
}

template<class Scalar>
__device__ Scalar coordinate(const double* env, const double* tangent, int index) {
  if constexpr (std::is_same_v<Scalar,Dual>) return {env[index],tangent[index]};
  else return env[index];
}

template<class Scalar>
struct Pair {
  double p, fraction, mu;
  Scalar weight, center[3], separation[3];
};

template<class Scalar, bool Bare=false>
__device__ Pair<Scalar> make_pair(const AO& a, const AO& b, int i, int j,
                                  const double* env, const double* tangent) {
  const double alpha=env[a.exponent+i], beta=env[b.exponent+j];
  Pair<Scalar> pair;
  pair.p=alpha+beta;
  pair.fraction=beta/pair.p;
  pair.mu=alpha*pair.fraction;
  Scalar rr=0.;
#pragma unroll
  for (int axis=0; axis<3; ++axis) {
    const Scalar left=coordinate<Scalar>(env,tangent,a.center+axis);
    const Scalar delta=coordinate<Scalar>(env,tangent,b.center+axis)-left;
    pair.separation[axis]=delta;
    pair.center[axis]=left+pair.fraction*delta;
    rr+=delta*delta;
  }
  if constexpr (Bare) pair.weight=exponential(-pair.mu*rr);
  else pair.weight=env[a.coefficient+i]*env[b.coefficient+j]*exponential(-pair.mu*rr);
  if (!(alpha>0. && beta>0. && isfinite(pair.p))) pair.weight=CUDART_NAN;
  return pair;
}

// The energy and Schwarz kernels store just one double per coefficient.
template<class Scalar>
struct Value { Scalar value; };

// Hermite Gaussian expansion E and its derivative with respect to B-A.
// The Gaussian product prefactor is differentiated separately.
template<class Scalar>
struct Hermite { Scalar value, deriv; };

template<class Scalar, class E>
__device__ void hermite(int a, int b, const Pair<Scalar>& p, Scalar separation,
                        E* e) {
  e[0]={};
  e[0].value=1.;
  for (int n=0; n<a+b; ++n) {
    const double f=p.fraction-(n>=a ? 1.:0.);
    const Scalar shift=f*separation;
    E above={};
    for (int t=n+1; t>=0; --t) {
      const E current=t<=n ? e[t] : E{};
      const E below=t>0 ? e[t-1] : E{};
      e[t].value=.5/p.p*below.value+shift*current.value+(t+1)*above.value;
      if constexpr (std::is_same_v<E,Hermite<Scalar>>)
        e[t].deriv=.5/p.p*below.deriv+shift*current.deriv+(t+1)*above.deriv+f*current.value;
      above=current;
    }
  }
}

// A pair of Cartesian functions needs sum(power_a + power_b) + 3
// Hermite coefficients across x, y and z. Keep the three axes contiguous.
template<int MaxL, class Scalar, bool Deriv>
struct Expansion {
  using E=std::conditional_t<Deriv,Hermite<Scalar>,Value<Scalar>>;
  Pair<Scalar> pair;
  E coeff[2*MaxL+3];

  __device__ void build(const AO& a, const AO& b, int i, int j,
                        const double* env, const double* tangent) {
    pair=make_pair<Scalar>(a,b,i,j,env,tangent);
    expand(a,b);
  }

  __device__ void expand(const AO& a, const AO& b) {
    int offset=0;
#pragma unroll
    for (int l=0; l<3; ++l) {
      hermite(a.power[l],b.power[l],pair,pair.separation[l],coeff+offset);
      offset+=a.power[l]+b.power[l]+1;
    }
  }
};

// Treat u as the radial shift operator, u^m F0 = (-2 rho)^m F_m.
// The nth derivative along r=P-Q has polynomial coefficients
//   n! r^(n-2l) u^(n-l) / (2^l l! (n-2l)!).
// Transform each axis once, propagating both pair separations and r.
// Writing ascending powers of u consumes E[k] before reusing its slot.
template<class Scalar>
struct Term { Scalar value, bra, ket, radial; };

template<class Scalar, class T, class E>
__device__ void axis_terms(int bra, int ket, const E* f, const E* g, Scalar r, T* t) {
  constexpr bool deriv=std::is_same_v<T,Term<Scalar>>;
  const int n=bra+ket;
  if (!n) {
    t[0]={};
    t[0].value=1.;
    return;
  }
  for (int k=0; k<=n; ++k) {
    T s={};
    for (int j=max(0,k-bra); j<=min(k,ket); ++j) {
      const double sign=(j&1) ? -1.:1.;
      s.value+=sign*f[k-j].value*g[j].value;
      if constexpr (deriv) {
        s.bra+=sign*f[k-j].deriv*g[j].value;
        s.ket+=sign*f[k-j].value*g[j].deriv;
      }
    }
    t[k]=s;
  }
  for (int k=1; k<=n; ++k) {
    T s=t[k];
    double weight=1.;
    for (int l=1; l<=k; ++l) {
      if constexpr (deriv) {
        s.radial=r*s.radial+s.value;
        s.bra*=r;
        s.ket*=r;
      }
      s.value*=r;
      if (k+l<=n) {
        weight*=double((k+l)*(k-l+1))/(2*l);
        s.value+=weight*t[k+l].value;
        if constexpr (deriv) {
          s.bra+=weight*t[k+l].bra;
          s.ket+=weight*t[k+l].ket;
        }
      }
    }
    t[k]=s;
  }
}

struct Gradient { double v[4][3]; };
struct RangeValues { double full, lr; };
// The projected RI product rule also needs the value (or its directional
// derivative) and the original three-center gradient for the mixed term.
struct ProjectedGradient : Gradient { double value, first[3][3]; };

// One Boys seed suffices for a quartet. Recur down at small T and
// up at large T, where the subtraction in the upward recurrence is safe.
// For Hessian products dF_m/dT = -F_{m+1} requires one extra order.
template<class Scalar>
__device__ void radial_terms(const BoysSeed& boys, double rho,
                             Scalar rr, int last, Scalar* radial) {
  constexpr bool dual=std::is_same_v<Scalar,Dual>;
  const int top=last+dual;
  const double t=rho*primal(rr);
  if (t==0.) {
    for (int m=0; m<=top; ++m) radial[m]=1./(2*m+1);
  } else if (top==0) {
    radial[0]=boys.compute(t,0);
  } else if (t<=top+1) {
    const double tail=exp(-t);
    radial[top]=boys.compute(t,top);
    for (int m=top; m>0; --m)
      radial[m-1]=(2*t*primal(radial[m])+tail)/(2*m-1);
  } else {
    const double tail=exp(-t), inverse=.5/t;
    radial[0]=boys.compute(t,0);
    for (int m=0; m<top; ++m)
      radial[m+1]=((2*m+1)*primal(radial[m])-tail)*inverse;
  }
  double factor=1.;
  for (int m=0; m<=last; ++m) {
    if constexpr (dual) radial[m].dot=-rho*rr.dot*radial[m+1].value;
    radial[m]*=factor;
    factor*=-2.*rho;
  }
}

template<int MaxL, class Scalar, bool deriv, class Result>
__device__ void add_primitive(const BoysSeed& boys,
    const AO& a, const AO& b, const AO& c, const AO& d,
    const Expansion<MaxL,Scalar,deriv>& left, const Expansion<MaxL,Scalar,deriv>& right,
    double norm, Result& out, double omega=0., int mask=1) {
  constexpr bool paired=std::is_same_v<Result,RangeValues>;
  const auto& p=left.pair;
  const auto& q=right.pair;
  const auto *f=left.coeff, *g=right.coeff;
  using T=std::conditional_t<deriv,Term<Scalar>,Value<Scalar>>;
  Scalar r[3], rr=0.;
  int dims[3], count=0;
  // Across three axes the total number of coefficients is L+3.
  constexpr int kDegree=4*MaxL;
  T terms[kDegree+3];
#pragma unroll
  for (int l=0; l<3; ++l) {
    r[l]=p.center[l]-q.center[l];
    rr+=r[l]*r[l];
    const int bra=a.power[l]+b.power[l], ket=c.power[l]+d.power[l];
    dims[l]=bra+ket+1;
    axis_terms(bra,ket,f,g,r[l],terms+count);
    f+=bra+1;
    g+=ket+1;
    count+=dims[l];
  }
  const double sum=p.p+q.p;
  double rho=p.p*(q.p/sum);
  // For erf(omega*r12)/r12 the Boys upper limit is tau. Rescaling
  // the integration variable replaces rho by tau^2*rho at every order.
  // With fixed exponents and omega neither factor has a center tangent.
  if (!paired && omega>0.) {
    const double tau=omega/sqrt(omega*omega+rho);
    rho*=tau*tau;
    norm*=tau;
  }
  const double arg=rho*primal(rr);
  if (!(arg>=0. && isfinite(arg))) {
    if constexpr (paired) out={CUDART_NAN,CUDART_NAN};
    else if constexpr (deriv) out.v[0][0]=CUDART_NAN;
    else out=CUDART_NAN;
    return;
  }
  Scalar radial[kDegree+1+deriv+std::is_same_v<Scalar,Dual>];
  radial_terms(boys,rho,rr,count-3+deriv,radial);
  // The two interactions share both Gaussian expansions and all three
  // angular polynomials. Only the radial seeds and prefactors differ.
  double lr_radial[paired ? kDegree+1 : 1], tau=0.;
  if constexpr (paired) {
    if (mask&2) {
      tau=omega/sqrt(omega*omega+rho);
      radial_terms(boys,rho*(tau*tau),rr,count-3,lr_radial);
    }
  }
  // Separate radial contraction: the m+1 seed also supplies dF_m/dr.
  Scalar value=0., shift=0.;
  double lr_value=0.;
  Scalar ab[3]={}, cd[3]={}, dr[3]={};
  for (int i=0; i<dims[0]; ++i) {
    const T x=terms[i];
    Scalar yz=0.;
    double lr_yz=0.;
    for (int j=0; j<dims[1]; ++j) {
      const T y=terms[dims[0]+j];
      const Scalar xy=x.value*y.value;
      Scalar zsum=0.;
      double lr_zsum=0.;
      for (int k=0; k<dims[2]; ++k) {
        const T z=terms[dims[0]+dims[1]+k];
        const Scalar seed=radial[i+j+k];
        zsum+=z.value*seed;
        if constexpr (paired)
          if (mask&2) lr_zsum+=z.value*lr_radial[i+j+k];
        if constexpr (deriv) {
          const Scalar zweight=xy*seed;
          shift+=xy*z.value*radial[i+j+k+1];
          ab[2]+=zweight*z.bra;
          cd[2]+=zweight*z.ket;
          dr[2]+=zweight*z.radial;
        }
      }
      yz+=y.value*zsum;
      if constexpr (paired) lr_yz+=y.value*lr_zsum;
      if constexpr (deriv) {
        const Scalar yweight=x.value*zsum;
        ab[1]+=yweight*y.bra;
        cd[1]+=yweight*y.ket;
        dr[1]+=yweight*y.radial;
      }
    }
    value+=x.value*yz;
    if constexpr (paired) lr_value+=x.value*lr_yz;
    if constexpr (deriv) {
      ab[0]+=yz*x.bra;
      cd[0]+=yz*x.ket;
      dr[0]+=yz*x.radial;
    }
  }
  const Scalar prefactor=norm*p.weight*q.weight*sqrt(kPi/sum)/(p.p*q.p);
  if constexpr (paired) {
    if (mask&1) out.full+=prefactor*value;
    // Keep the same multiplication order as the independent erf path.
    if (mask&2) out.lr+=(norm*tau*p.weight*q.weight*sqrt(kPi/sum)/(p.p*q.p))*lr_value;
  } else if constexpr (!deriv) {
    out+=prefactor*value;
  } else {
    if constexpr (std::is_same_v<Result,ProjectedGradient>)
      out.value+=component(prefactor*value);
#pragma unroll
    for (int l=0; l<3; ++l) {
      // Chain P-Q, B-A, D-C back to all four centers, including pair weights.
      const Scalar radial_deriv=dr[l]+r[l]*shift;
      const Scalar db=ab[l]-2.*p.mu*p.separation[l]*value+p.fraction*radial_deriv;
      const Scalar dd=cd[l]-2.*q.mu*q.separation[l]*value-q.fraction*radial_deriv;
      out.v[0][l]+=component(prefactor*(radial_deriv-db));
      out.v[1][l]+=component(prefactor*db);
      out.v[2][l]+=component(prefactor*(-radial_deriv-dd));
      out.v[3][l]+=component(prefactor*dd);
      if constexpr (std::is_same_v<Result,ProjectedGradient> && std::is_same_v<Scalar,Dual>) {
        out.first[0][l]+=primal(prefactor*(radial_deriv-db));
        out.first[1][l]+=primal(prefactor*db);
        out.first[2][l]+=primal(prefactor*(-radial_deriv-dd));
      }
    }
  }
}

template<int MaxL, class Scalar, class Result, bool Cached=false, bool CachedKet=Cached>
__device__ Result quartet(const BoysSeed& boys, const AO& a,
                           const AO& b, const AO& c, const AO& d, const double* env,
                           const double* tangent, const void* cache=nullptr,
                           int bra=0, int ket=0, int mask=1) {
  using Product=Expansion<MaxL,Scalar,std::is_same_v<Result,Gradient>>;
  auto product=[&](auto cached, const AO& x, const AO& y, int i, int j, int start) -> decltype(auto) {
    if constexpr (decltype(cached)::value) {
      return static_cast<const Product*>(cache)[start+i*y.count+j];
    } else {
      Product record;
      record.build(x,y,i,j,env,tangent);
      return record;
    }
  };
  Result out={};
  const double norm=2.*kPi*kPi*a.scale()*b.scale()*c.scale()*d.scale();
  const double omega=env[8];  // libcint PTR_RANGE_OMEGA, shared with Schwarz
  for (int i=0; i<a.count; ++i) for (int j=0; j<b.count; ++j) {
    const auto& p=product(std::bool_constant<Cached>{},a,b,i,j,bra);
    if (primal(p.pair.weight)==0.) continue;
    for (int k=0; k<c.count; ++k) for (int l=0; l<d.count; ++l) {
      const auto& q=product(std::bool_constant<CachedKet>{},c,d,k,l,ket);
      if (primal(q.pair.weight)!=0.) add_primitive(boys,a,b,c,d,p,q,norm,out,omega,mask);
    }
  }
  return out;
}

template<int MaxL>
__device__ double quartet_value(const BoysSeed& boys, const AO& a,
                                const AO& b, const AO& c, const AO& d, const double* env) {
  return quartet<MaxL,double,double>(boys,a,b,c,d,env,nullptr);
}

}  // namespace
}  // namespace gradscf::libintx_ffi
