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
  double* output;
  double cutoff;
  int n, nenv, nb, targets, max_l, nshell;
  bool j, k;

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

struct Indices { int hi, lo; };

__device__ Indices pair_at(const int32_t* pairs, int index) {
  return {pairs[2*size_t(index)],pairs[2*size_t(index)+1]};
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
    if (!a.valid(w.nenv,w.max_l) || !b.valid(w.nenv,w.max_l)) {
      if (threadIdx.x==0) atomicAdd(w.output,CUDART_NAN);
      continue;
    }
    if (live && (!c.valid(w.nenv,w.max_l) || !d.valid(w.nenv,w.max_l))) {
      atomicAdd(w.output,CUDART_NAN);
      live=false;
    }
    live=live && w.keep(a.shell,b.shell,c.shell,d.shell);
    if (!__any_sync(0xffffffffu, live)) continue;
    if constexpr (std::is_void_v<Scalar>) {
      if (live) contract<false>(w,0,bra,ket,quartet_value<MaxL>(boys,a,b,c,d,w.env));
    } else {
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
}

template<int MaxL>
void launch(cudaStream_t stream, Work w, int pairs) {
  constexpr int threads=64;
  const int64_t tiles=int64_t(pairs)*((int64_t(pairs)+threads-1)/threads);
  const int blocks=int(std::min<int64_t>(tiles,262144));
  const auto& boys=::libintx::cuda::boys();
  if (w.cotangent) {
    if (w.tangent) jk_kernel<true,MaxL,Dual><<<blocks,threads,0,stream>>>(boys,w,pairs,tiles);
    else jk_kernel<true,MaxL,double><<<blocks,threads,0,stream>>>(boys,w,pairs,tiles);
  } else if (w.direction) {
    if (w.tangent) jk_kernel<false,MaxL,Dual><<<blocks,threads,0,stream>>>(boys,w,pairs,tiles);
    else jk_kernel<false,MaxL,double><<<blocks,threads,0,stream>>>(boys,w,pairs,tiles);
  } else {
    jk_kernel<false,MaxL,void><<<blocks,threads,0,stream>>>(boys,w,pairs,tiles);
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
    double cutoff, const double* tangent, const double* vector, bool transpose,
    int nao, int nenv, int nb, int ntarget, int max_l, bool with_j, bool with_k,
    double* output) {
  const int64_t count=int64_t(nao)*(int64_t(nao)+1)/2;
  if (count>std::numeric_limits<int>::max()) return cudaErrorInvalidValue;
  const size_t size=transpose ? size_t(ntarget)*nenv : size_t(nao)*nao*nb*(with_j+with_k);
  const auto status=cudaMemsetAsync(output,0,size*sizeof(double),stream);
  if (status!=cudaSuccess) return status;
  const Work w{ao,pairs,env,density,transpose ? vector:nullptr,transpose ? nullptr:vector,
               tangent,bounds,output,cutoff,nao,nenv,nb,ntarget,max_l,nshell,with_j,with_k};
  if (max_l<=2) launch<2>(stream,w,int(count));
  else launch<kMaxL>(stream,w,int(count));
  return cudaGetLastError();
}

}  // namespace gradscf::libintx_ffi
