// First and second geometry products of unscreened real Cartesian Coulomb J/K.
// An AO orbit is contracted directly. There is no four-index output or
// intermediate and no host transfer of basis or density data.
#include "libintx_geometry.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include "libintx/boys/cuda/chebyshev.h"
#include "libintx/cuda/forward.h"

namespace gradscf::libintx_ffi {
namespace {

constexpr int kMaxL = 4;  // gggg needs Boys orders 0 through 17 (gradient) or 18 (HVP)
constexpr double kPi = 3.14159265358979323846;

struct AO {
  int center, exponent, coefficient, count, power[3];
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
  const int32_t* p=rows+size_t(i)*7;
  return {p[0],p[1],p[2],p[3],{p[4],p[5],p[6]}};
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

template<class Scalar>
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
  pair.weight=env[a.coefficient+i]*env[b.coefficient+j]*exponential(-pair.mu*rr);
  if (!(alpha>0. && beta>0. && isfinite(pair.p))) pair.weight=CUDART_NAN;
  return pair;
}

// Hermite Gaussian expansion E and its derivative with respect to B-A.
// The Gaussian product prefactor is differentiated separately.
template<class Scalar>
struct Hermite { Scalar value, deriv; };

template<class Scalar>
__device__ void hermite(int a, int b, const Pair<Scalar>& p, Scalar separation,
                        Hermite<Scalar>* e) {
  e[0]={1.,0.};
  for (int n=0; n<a+b; ++n) {
    const double f=p.fraction-(n>=a ? 1.:0.);
    const Scalar shift=f*separation;
    Hermite<Scalar> above={};
    for (int t=n+1; t>=0; --t) {
      const Hermite<Scalar> current=t<=n ? e[t] : Hermite<Scalar>{};
      const Hermite<Scalar> below=t>0 ? e[t-1] : Hermite<Scalar>{};
      e[t]={.5/p.p*below.value+shift*current.value+(t+1)*above.value,
            .5/p.p*below.deriv+shift*current.deriv+(t+1)*above.deriv+f*current.value};
      above=current;
    }
  }
}

// Treat u as the radial shift operator, u^m F0 = (-2 rho)^m F_m.
// The nth derivative along r=P-Q has polynomial coefficients
//   n! r^(n-2l) u^(n-l) / (2^l l! (n-2l)!).
// Transform each axis once, propagating both pair separations and r.
// Writing ascending powers of u consumes E[k] before reusing its slot.
template<class Scalar>
struct Term { Scalar value, bra, ket, radial; };

template<int MaxL, class Scalar>
__device__ void axis_terms(int a, int b, int c, int d, const Pair<Scalar>& p, const Pair<Scalar>& q,
                           Scalar ab, Scalar cd, Scalar r, Term<Scalar>* t) {
  constexpr int kPair=2*MaxL;
  Hermite<Scalar> f[kPair+1], g[kPair+1];
  hermite(a,b,p,ab,f);
  hermite(c,d,q,cd,g);
  const int n=a+b+c+d;
  for (int k=0; k<=n; ++k) {
    Term<Scalar> s={};
    for (int j=max(0,k-a-b); j<=min(k,c+d); ++j) {
      const double sign=(j&1) ? -1.:1.;
      s.value+=sign*f[k-j].value*g[j].value;
      s.bra+=sign*f[k-j].deriv*g[j].value;
      s.ket+=sign*f[k-j].value*g[j].deriv;
    }
    t[k]=s;
  }
  for (int k=1; k<=n; ++k) {
    Term<Scalar> s=t[k];
    double weight=1.;
    for (int l=1; l<=k; ++l) {
      s.radial=r*s.radial+s.value;
      s.value*=r;
      s.bra*=r;
      s.ket*=r;
      if (k+l<=n) {
        weight*=double((k+l)*(k-l+1))/(2*l);
        s.value+=weight*t[k+l].value;
        s.bra+=weight*t[k+l].bra;
        s.ket+=weight*t[k+l].ket;
      }
    }
    t[k]=s;
  }
}

struct Gradient { double v[4][3]; };

template<int MaxL, class Scalar>
__device__ void add_primitive(const ::libintx::cuda::Boys& boys,
    const AO& a, const AO& b, const AO& c, const AO& d,
    const Pair<Scalar>& p, const Pair<Scalar>& q, double norm, Gradient& grad) {
  Scalar r[3], rr=0.;
  int dims[3], count=0;
  // Across three axes the total number of coefficients is L+3.
  constexpr int kDegree=4*MaxL;
  Term<Scalar> terms[kDegree+3];
#pragma unroll
  for (int l=0; l<3; ++l) {
    r[l]=p.center[l]-q.center[l];
    rr+=r[l]*r[l];
    dims[l]=a.power[l]+b.power[l]+c.power[l]+d.power[l]+1;
    axis_terms<MaxL>(a.power[l],b.power[l],c.power[l],d.power[l],p,q,
               p.separation[l],q.separation[l],r[l],terms+count);
    count+=dims[l];
  }
  const double sum=p.p+q.p;
  const double rho=p.p*(q.p/sum);
  const double arg=rho*primal(rr);
  if (!(arg>=0. && isfinite(arg))) {
    grad.v[0][0]=CUDART_NAN;
    return;
  }
  // dF_m(T)/dT = -F_{m+1}(T). Sliding the radial seeds adds one
  // Boys evaluation per primitive quartet for all 12 Hessian components.
  Scalar radial[kDegree+2];
  const auto seed=[&](int m) { return arg==0. ? 1./(2*m+1) : boys.compute(arg,m); };
  double factor=1., current=seed(0);
  for (int m=0; m<=count-2; ++m) {
    if constexpr (std::is_same_v<Scalar,Dual>) {
      const double next=seed(m+1);
      radial[m]={factor*current,-factor*next*rho*rr.dot};
      current=next;
    } else {
      radial[m]=factor*(m==0 ? current:seed(m));
    }
    factor*=-2.*rho;
  }
  // Separate radial contraction: the m+1 seed also supplies dF_m/dr.
  Scalar value=0., shift=0.;
  Scalar ab[3]={}, cd[3]={}, dr[3]={};
  for (int i=0; i<dims[0]; ++i) {
    const Term<Scalar> x=terms[i];
    Scalar yz=0.;
    for (int j=0; j<dims[1]; ++j) {
      const Term<Scalar> y=terms[dims[0]+j];
      const Scalar xy=x.value*y.value;
      Scalar zsum=0.;
      for (int k=0; k<dims[2]; ++k) {
        const Term<Scalar> z=terms[dims[0]+dims[1]+k];
        const Scalar seed=radial[i+j+k];
        const Scalar zweight=xy*seed;
        zsum+=z.value*seed;
        shift+=xy*z.value*radial[i+j+k+1];
        ab[2]+=zweight*z.bra;
        cd[2]+=zweight*z.ket;
        dr[2]+=zweight*z.radial;
      }
      yz+=y.value*zsum;
      const Scalar yweight=x.value*zsum;
      ab[1]+=yweight*y.bra;
      cd[1]+=yweight*y.ket;
      dr[1]+=yweight*y.radial;
    }
    value+=x.value*yz;
    ab[0]+=yz*x.bra;
    cd[0]+=yz*x.ket;
    dr[0]+=yz*x.radial;
  }
  const Scalar prefactor=norm*p.weight*q.weight*sqrt(kPi/sum)/(p.p*q.p);
#pragma unroll
  for (int l=0; l<3; ++l) {
    // Chain P-Q, B-A, D-C back to all four centers, including pair weights.
    const Scalar radial_deriv=dr[l]+r[l]*shift;
    const Scalar db=ab[l]-2.*p.mu*p.separation[l]*value+p.fraction*radial_deriv;
    const Scalar dd=cd[l]-2.*q.mu*q.separation[l]*value-q.fraction*radial_deriv;
    grad.v[0][l]+=component(prefactor*(radial_deriv-db));
    grad.v[1][l]+=component(prefactor*db);
    grad.v[2][l]+=component(prefactor*(-radial_deriv-dd));
    grad.v[3][l]+=component(prefactor*dd);
  }
}

template<int MaxL, class Scalar>
__device__ Gradient quartet(const ::libintx::cuda::Boys& boys, const AO& a,
                           const AO& b, const AO& c, const AO& d, const double* env,
                           const double* tangent) {
  Gradient grad={};
  const double norm=2.*kPi*kPi*a.scale()*b.scale()*c.scale()*d.scale();
  for (int i=0; i<a.count; ++i) for (int j=0; j<b.count; ++j) {
    const auto p=make_pair<Scalar>(a,b,i,j,env,tangent);
    if (primal(p.weight)==0.) continue;
    for (int k=0; k<c.count; ++k) for (int l=0; l<d.count; ++l) {
      const auto q=make_pair<Scalar>(c,d,k,l,env,tangent);
      if (primal(q.weight)!=0.) add_primitive<MaxL>(boys,a,b,c,d,p,q,norm,grad);
    }
  }
  return grad;
}

struct Work {
  const int32_t* ao;
  const double *env, *density, *cotangent, *direction, *tangent;
  double* output;
  int n, nenv, nb, targets, max_l;
  bool j, k;
};

struct Indices { int hi, lo; };

__device__ Indices unsym(int pair) {
  const int i=int((sqrt(8.*pair+1.)-1.)*.5);
  return {i,pair-int(int64_t(i)*(i+1)/2)};
}

// Enumerate *distinct* ordered images. In particular neither D nor the
// cotangents need be symmetric. Coincident AO labels remove permutations.
template<bool transpose>
__device__ double contract(Work w, int target, Indices bra, Indices ket, double dv) {
  const size_t n=w.n, nn=n*n;
  double weight=0.;
  const bool same=bra.hi==ket.hi && bra.lo==ket.lo;
  for (int swap=0; swap<(same ? 1:2); ++swap) {
    const Indices first=swap ? ket:bra, second=swap ? bra:ket;
    for (int f=0; f<(first.hi==first.lo ? 1:2); ++f) {
      const int p=f ? first.lo:first.hi, q=f ? first.hi:first.lo;
      for (int s=0; s<(second.hi==second.lo ? 1:2); ++s) {
        const int r=s ? second.lo:second.hi, t=s ? second.hi:second.lo;
        for (int batch=0; batch<w.nb; ++batch) {
          const double* dm=w.density+batch*nn;
          const size_t j=batch*nn+p*n+q;
          const size_t k=(size_t(w.j)*w.nb+batch)*nn+p*n+r;
          if constexpr (transpose) {
            const double* adj=w.cotangent+size_t(target)*(w.j+w.k)*w.nb*nn;
            if (w.j) weight+=adj[j]*dm[r*n+t];
            if (w.k) weight+=adj[k]*dm[q*n+t];
          } else {
            if (w.j) atomicAdd(w.output+j,dv*dm[r*n+t]);
            if (w.k) atomicAdd(w.output+k,dv*dm[q*n+t]);
          }
        }
      }
    }
  }
  return weight;
}

// Every lane in a warp uses the same first pair, including padded lanes.
__device__ void add_bra(double* destination, double v) {
#pragma unroll
  for (int offset=16; offset>0; offset/=2)
    v+=__shfl_down_sync(0xffffffffu,v,offset);
  if ((threadIdx.x&31)==0) atomicAdd(destination,v);
}

template<bool transpose, int MaxL, class Scalar>
__global__ void gradient_kernel(::libintx::cuda::Boys boys, Work w, int pairs, int64_t tiles) {
  // One tile spans consecutive lower-triangle ket pairs for a fixed bra.
  // Grid strides handle large counts without narrowing a quartet index.
  for (int64_t tile=blockIdx.x; tile<tiles; tile+=gridDim.x) {
    const int bra_id=int(tile%pairs);
    const int64_t start=(tile/pairs)*blockDim.x;
    if (start>bra_id) continue;
    const Indices bra=unsym(bra_id);
    bool live=start+threadIdx.x<=bra_id;
    const Indices ket=unsym(live ? int(start+threadIdx.x) : 0);
    const AO a=load_ao(w.ao,bra.hi), b=load_ao(w.ao,bra.lo);
    const AO c=load_ao(w.ao,ket.hi), d=load_ao(w.ao,ket.lo);
    if (!a.valid(w.nenv,w.max_l) || !b.valid(w.nenv,w.max_l)) {
      if (threadIdx.x==0) atomicAdd(w.output,CUDART_NAN);
      continue;
    }
    if (live && (!c.valid(w.nenv,w.max_l) || !d.valid(w.nenv,w.max_l))) {
      atomicAdd(w.output,CUDART_NAN);
      live=false;
    }
    Gradient g={};
    if (live) g=quartet<MaxL,Scalar>(boys,a,b,c,d,w.env,w.tangent);
    if constexpr (transpose) {
      for (int v=0; v<w.targets; ++v) {
        const double weight=live ? contract<true>(w,v,bra,ket,0.) : 0.;
        double* out=w.output+size_t(v)*w.nenv;
#pragma unroll
        for (int l=0; l<3; ++l) {
          add_bra(out+a.center+l,weight*g.v[0][l]);
          add_bra(out+b.center+l,weight*g.v[1][l]);
          if (live) {
            atomicAdd(out+c.center+l,weight*g.v[2][l]);
            atomicAdd(out+d.center+l,weight*g.v[3][l]);
          }
        }
      }
    } else if (live) {
      double dv=0.;
#pragma unroll
      for (int l=0; l<3; ++l) {
        dv+=g.v[0][l]*w.direction[a.center+l]+g.v[1][l]*w.direction[b.center+l]
            +g.v[2][l]*w.direction[c.center+l]+g.v[3][l]*w.direction[d.center+l];
      }
      contract<false>(w,0,bra,ket,dv);
    }
  }
}

template<int MaxL, class Scalar>
void launch(cudaStream_t stream, Work w, int64_t pairs) {
  constexpr int threads=64;
  const int64_t tiles=pairs*((pairs+threads-1)/threads);
  const int blocks=int(std::min<int64_t>(tiles,262144));
  if (w.cotangent)
    gradient_kernel<true,MaxL,Scalar><<<blocks,threads,0,stream>>>(::libintx::cuda::boys(),w,int(pairs),tiles);
  else
    gradient_kernel<false,MaxL,Scalar><<<blocks,threads,0,stream>>>(::libintx::cuda::boys(),w,int(pairs),tiles);
}

}  // namespace

cudaError_t LaunchJKGeometry(cudaStream_t stream, const int32_t* ao,
    const double* env, const double* density, const double* cotangent,
    const double* direction, int nao, int nenv, int nb, int ntarget, int max_l,
    bool with_j, bool with_k, double* output, const double* tangent) {
  if (!ao || !env || !density || !output || ((cotangent==nullptr)==(direction==nullptr)) ||
      max_l<0 || max_l>kMaxL || nao<1 || nenv<3 || nb<1 || ntarget<1 || (direction && ntarget!=1) ||
      !(with_j || with_k)) return cudaErrorInvalidValue;
  const int64_t pairs=int64_t(nao)*(int64_t(nao)+1)/2;
  if (pairs>std::numeric_limits<int>::max()) return cudaErrorInvalidValue;
  const size_t bound=std::numeric_limits<size_t>::max()/sizeof(double)/ntarget;
  if (size_t(nenv)>bound || size_t(nao)*nao>bound/nb/(with_j+with_k))
    return cudaErrorInvalidValue;
  const size_t count=cotangent ? size_t(ntarget)*nenv : size_t(nao)*nao*nb*(with_j+with_k);
  const auto status=cudaMemsetAsync(output,0,count*sizeof(double),stream);
  if (status!=cudaSuccess) return status;
  const Work w{ao,env,density,cotangent,direction,tangent,output,nao,nenv,nb,ntarget,max_l,with_j,with_k};
  // Keep the compact s--d frame for common orbital bases. Only the f/g
  // variant needs order-16 Cartesian moments and its extra radial seed.
  if (max_l<=2) {
    if (tangent) launch<2,Dual>(stream,w,pairs);
    else launch<2,double>(stream,w,pairs);
  } else {
    if (tangent) launch<kMaxL,Dual>(stream,w,pairs);
    else launch<kMaxL,double>(stream,w,pairs);
  }
  return cudaGetLastError();
}

}  // namespace gradscf::libintx_ffi
