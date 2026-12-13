// Shared shell-class schedule for Cartesian Coulomb values and derivatives.
#include "libintx_jk.h"
#include "libintx_screen.cuh"
#include <algorithm>
#include <limits>

namespace gradscf::libintx_ffi {
namespace {

struct Work {
  const int32_t *ao, *pairs;
  const double *env, *density, *cotangent, *direction, *tangent, *bounds;
  double *output, *cache;
  int capacity;
  double cutoff;
  int n, nenv, nb, targets, max_l, nshell;
  bool j, k, density_pull;

  __device__ const double* bound(int a, int b) const {
    return bounds + 2*(size_t(a)*nshell+b);
  }

  // Keep the entire eightfold orbit. The mask depends on the physical
  // shell pair and the fixed screen reference, never on a response vector.
  __device__ bool keep(int a, int b, int c, int d) const {
    if (!bounds) return true;
    if (unsigned(a)>=nshell || unsigned(b)>=nshell || unsigned(c)>=nshell || unsigned(d)>=nshell)
      return false;
    const double* ab=bound(a,b);
    const double* cd=bound(c,d);
    const double product=ab[0]*cd[0];
    if (product < cutoff) return false;
    if (ab[1]<0.) return true;
    double magnitude=j ? fmax(ab[1],cd[1]):0.;
    if (k) {
      magnitude=fmax(magnitude,fmax(bound(a,c)[1],bound(a,d)[1]));
      magnitude=fmax(magnitude,fmax(bound(b,c)[1],bound(b,d)[1]));
    }
    return 8.*product*magnitude >= cutoff;
  }
};

struct Indices {
  int hi, lo, offset;
  __device__ bool fits(const AO& a, const AO& b, int capacity) const {
    return offset>=0 && int64_t(offset)+int64_t(a.count)*b.count<=capacity;
  }
};

__device__ Indices pair_at(const int32_t* pairs, int index) {
  const int32_t* p=pairs+3*size_t(index);
  return {p[0],p[1],p[2]};
}

template<class Product>
__global__ void prepare_pairs(Work w, int pairs) {
  const int id=blockIdx.x*blockDim.x+threadIdx.x;
  if (id>=pairs) return;
  const Indices ij=pair_at(w.pairs,id);
  if (unsigned(ij.hi)>=w.n || unsigned(ij.lo)>=w.n) return;
  const AO a=load_ao(w.ao,ij.hi), b=load_ao(w.ao,ij.lo);
  if (!a.valid(w.nenv,w.max_l) || !b.valid(w.nenv,w.max_l) || !ij.fits(a,b,w.capacity)) return;
  auto* products=reinterpret_cast<Product*>(w.cache)+ij.offset;
  for (int i=0; i<a.count; ++i) for (int j=0; j<b.count; ++j)
    products[i*b.count+j].build(a,b,i,j,w.env,w.tangent);
}

// Each pair can flip, and the two pairs can swap. Correct the multiplicity
// of coincident labels once, outside the batch loop. Only J is symmetric.
template<bool transpose>
__device__ double contract(Work w, int target, Indices bra, Indices ket, double dv) {
  const size_t n=w.n, nn=n*n;
  const size_t a=bra.hi, b=bra.lo, c=ket.hi, d=ket.lo;
  const double scale=(a==b ? .5:1.)*(c==d ? .5:1.)*(a==c && b==d ? .5:1.);
  const size_t span=w.nb*nn;
  const size_t exchange=w.j && !w.density_pull ? span : 0;
  double weight=0.;
  for (int batch=0; batch<w.nb; ++batch) {
    const double* dm=w.density+batch*nn;
    auto accumulate=[&](size_t index, double value) {
      index+=batch*nn;
      if constexpr (transpose)
        weight+=w.cotangent[size_t(target)*(w.j+w.k)*span+index]*value;
      else
        atomicAdd(w.output+index,(dv*scale)*value);
    };
    if (w.j) {
      const double ab=dm[a*n+b]+dm[b*n+a], cd=dm[c*n+d]+dm[d*n+c];
      accumulate(a*n+b,cd);
      accumulate(b*n+a,cd);
      accumulate(c*n+d,ab);
      accumulate(d*n+c,ab);
    }
    if (w.k) {
      const double* kdm=dm+(w.density_pull ? span:0);
      accumulate(exchange+a*n+c,kdm[b*n+d]);
      accumulate(exchange+a*n+d,kdm[b*n+c]);
      accumulate(exchange+b*n+c,kdm[a*n+d]);
      accumulate(exchange+b*n+d,kdm[a*n+c]);
      accumulate(exchange+c*n+a,kdm[d*n+b]);
      accumulate(exchange+d*n+a,kdm[c*n+b]);
      accumulate(exchange+c*n+b,kdm[d*n+a]);
      accumulate(exchange+d*n+b,kdm[c*n+a]);
    }
  }
  return scale*weight;
}

// Every lane in a warp uses the same first pair, including padded lanes.
__device__ void add_bra(double* destination, double v) {
#pragma unroll
  for (int offset=16; offset>0; offset/=2)
    v+=__shfl_down_sync(0xffffffffu,v,offset);
  if ((threadIdx.x&31)==0) atomicAdd(destination,v);
}

template<bool transpose, int MaxL, class Scalar, bool Cached>
__global__ void jk_kernel(::libintx::cuda::Boys boys, Work w, int pairs, int64_t tiles) {
  // One tile spans consecutive lower-triangle ket pairs for a fixed bra.
  // Grid strides handle large counts without narrowing a quartet index.
  for (int64_t tile=blockIdx.x; tile<tiles; tile+=gridDim.x) {
    const int bra_id=int(tile%pairs);
    const int64_t start=(tile/pairs)*blockDim.x;
    if (start>bra_id) continue;
    const Indices bra=pair_at(w.pairs,bra_id);
    bool live=start+threadIdx.x<=bra_id;
    const Indices ket=pair_at(w.pairs,live ? int(start+threadIdx.x) : 0);
    if (__any_sync(0xffffffffu, bra.hi<0 || bra.hi>=w.n || bra.lo<0 || bra.lo>=w.n ||
        ket.hi<0 || ket.hi>=w.n || ket.lo<0 || ket.lo>=w.n)) {
      atomicAdd(w.output,CUDART_NAN);
      continue;
    }
    const AO a=load_ao(w.ao,bra.hi), b=load_ao(w.ao,bra.lo);
    const AO c=load_ao(w.ao,ket.hi), d=load_ao(w.ao,ket.lo);
    if (!a.valid(w.nenv,w.max_l) || !b.valid(w.nenv,w.max_l) ||
        (Cached && !bra.fits(a,b,w.capacity))) {
      if (threadIdx.x==0) atomicAdd(w.output,CUDART_NAN);
      continue;
    }
    if (live && (!c.valid(w.nenv,w.max_l) || !d.valid(w.nenv,w.max_l) ||
                 (Cached && !ket.fits(c,d,w.capacity)))) {
      atomicAdd(w.output,CUDART_NAN);
      live=false;
    }
    live=live && w.keep(a.shell,b.shell,c.shell,d.shell);
    if (!__any_sync(0xffffffffu, live)) continue;
    if constexpr (std::is_void_v<Scalar>) {
      if (live) contract<false>(w,0,bra,ket,quartet<MaxL,double,double,Cached>(
          boys,a,b,c,d,w.env,nullptr,w.cache,bra.offset,ket.offset));
    } else {
      Gradient g={};
      if (live) g=quartet<MaxL,Scalar,Gradient,Cached>(
          boys,a,b,c,d,w.env,w.tangent,w.cache,bra.offset,ket.offset);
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
}

template<int MaxL, class Scalar, bool transpose>
void launch(cudaStream_t stream, Work w, int pairs, size_t bytes) {
  constexpr int threads=64;
  const int64_t tiles=int64_t(pairs)*((int64_t(pairs)+threads-1)/threads);
  const int blocks=int(std::min<int64_t>(tiles,262144));
  const auto& boys=::libintx::cuda::boys();
  if (bytes) {
    constexpr bool deriv=!std::is_void_v<Scalar>;
    using Product=Expansion<MaxL,std::conditional_t<deriv,Scalar,double>,deriv>;
    w.capacity=int(bytes/sizeof(Product));
    prepare_pairs<Product><<<(pairs+127u)/128,128,0,stream>>>(w,pairs);
    jk_kernel<transpose,MaxL,Scalar,true><<<blocks,threads,0,stream>>>(boys,w,pairs,tiles);
  } else {
    jk_kernel<transpose,MaxL,Scalar,false><<<blocks,threads,0,stream>>>(boys,w,pairs,tiles);
  }
}

template<int MaxL>
void dispatch(cudaStream_t stream, Work w, int pairs, size_t bytes) {
  if (w.cotangent) {
    if (w.tangent) launch<MaxL,Dual,true>(stream,w,pairs,bytes);
    else launch<MaxL,double,true>(stream,w,pairs,bytes);
  } else if (w.direction) {
    if (w.tangent) launch<MaxL,Dual,false>(stream,w,pairs,bytes);
    else launch<MaxL,double,false>(stream,w,pairs,bytes);
  } else {
    launch<MaxL,void,false>(stream,w,pairs,bytes);
  }
}

}  // namespace

cudaError_t LaunchSchwarz(cudaStream_t stream, const int32_t* ao, const double* env,
    const int32_t* offsets, const int32_t* indices, const double* coefficients,
    const double* reference, int nao, int nenv, int nshell, int nphys, int width,
    int nref, int max_l, double* bounds) {
  launch_screen(stream,ao,env,offsets,indices,coefficients,reference,
                nao,nenv,nshell,nphys,width,nref,max_l,bounds);
  return cudaGetLastError();
}

cudaError_t LaunchJK(cudaStream_t stream, const int32_t* ao, const int32_t* pairs,
    const double* env, const double* density, const double* bounds, int nshell,
    double cutoff, const double* tangent, const double* vector, JKMode mode,
    int nao, int nenv, int nb, int ntarget, int max_l, bool with_j, bool with_k,
    double* output, double* cache, size_t bytes) {
  const int64_t count=int64_t(nao)*(int64_t(nao)+1)/2;
  if (count>std::numeric_limits<int>::max()) return cudaErrorInvalidValue;
  const bool transpose=mode==JKMode::GeometryPull;
  const bool density_pull=mode==JKMode::DensityPull;
  const size_t size=transpose ? size_t(ntarget)*nenv :
                    size_t(nao)*nao*nb*(density_pull ? 1:with_j+with_k);
  const auto status=cudaMemsetAsync(output,0,size*sizeof(double),stream);
  if (status!=cudaSuccess) return status;
  const Work w{ao,pairs,env,density,transpose ? vector:nullptr,transpose ? nullptr:vector,
               tangent,bounds,output,cache,0,cutoff,nao,nenv,nb,ntarget,max_l,nshell,with_j,with_k,density_pull};
  if (max_l<=2) dispatch<2>(stream,w,int(count),bytes);
  else dispatch<kMaxL>(stream,w,int(count),bytes);
  return cudaGetLastError();
}

}  // namespace gradscf::libintx_ffi
