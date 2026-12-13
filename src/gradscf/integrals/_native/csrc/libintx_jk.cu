// Direct J/K on the common four-center traversal.
#include "libintx_jk.h"
#include "libintx_quartets.cuh"
#include "libintx_screen.cuh"
#include <limits>

namespace gradscf::libintx_ffi {
namespace {

// Every lane in a warp uses the same first pair, including padded lanes.
__device__ void add_bra(double* destination, double v) {
#pragma unroll
  for (int offset=16; offset>0; offset/=2)
    v+=__shfl_down_sync(0xffffffffu,v,offset);
  if ((threadIdx.x&31)==0) atomicAdd(destination,v);
}

struct JK {
  const double *density, *vector, *bounds;
  double* output;
  double cutoff;
  int nao, nenv, nb, targets, nshell;
  bool j, k, density_pull;

  __device__ void invalid() const { atomicAdd(output,CUDART_NAN); }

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

  // Each pair can flip, and the two pairs can swap. Correct the multiplicity
  // of coincident labels once, outside the batch loop. Only J is symmetric.
  template<bool transpose>
  __device__ double contract(int target, const Quartet& q, double dv) const {
    const size_t n=nao, nn=n*n;
    const size_t a=q.bra.hi, b=q.bra.lo, c=q.ket.hi, d=q.ket.lo;
    const double scale=(a==b ? .5:1.)*(c==d ? .5:1.)*(a==c && b==d ? .5:1.);
    const size_t span=nb*nn;
    const size_t exchange=j && !density_pull ? span : 0;
    double weight=0.;
    for (int batch=0; batch<nb; ++batch) {
      const double* dm=density+batch*nn;
      auto accumulate=[&](size_t index, double value) {
        index+=batch*nn;
        if constexpr (transpose)
          weight+=vector[size_t(target)*(j+k)*span+index]*value;
        else
          atomicAdd(output+index,(dv*scale)*value);
      };
      if (j) {
        const double ab=dm[a*n+b]+dm[b*n+a], cd=dm[c*n+d]+dm[d*n+c];
        accumulate(a*n+b,cd);
        accumulate(b*n+a,cd);
        accumulate(c*n+d,ab);
        accumulate(d*n+c,ab);
      }
      if (k) {
        const double* kdm=dm+(density_pull ? span:0);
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

  __device__ void operator()(const Quartet& q, double value, bool live) const {
    if (live) contract<false>(0,q,value);
  }
};

template<bool transpose>
struct GeometryJK : JK {
  __device__ void operator()(const Quartet& q, const Gradient& g, bool live) const {
    if constexpr (transpose) {
      for (int v=0; v<targets; ++v) {
        const double weight=live ? contract<true>(v,q,0.) : 0.;
        double* out=output+size_t(v)*nenv;
#pragma unroll
        for (int l=0; l<3; ++l) {
          add_bra(out+q.center[0]+l,weight*g.v[0][l]);
          add_bra(out+q.center[1]+l,weight*g.v[1][l]);
          if (live) {
            atomicAdd(out+q.center[2]+l,weight*g.v[2][l]);
            atomicAdd(out+q.center[3]+l,weight*g.v[3][l]);
          }
        }
      }
    } else if (live) {
      double dv=0.;
#pragma unroll
      for (int l=0; l<3; ++l) {
        dv+=g.v[0][l]*vector[q.center[0]+l]+g.v[1][l]*vector[q.center[1]+l]
            +g.v[2][l]*vector[q.center[2]+l]+g.v[3][l]*vector[q.center[3]+l];
      }
      contract<false>(0,q,dv);
    }
  }
};

template<int MaxL>
void dispatch(cudaStream_t stream, QuartetPlan plan, JK jk, int pairs, size_t bytes, bool transpose) {
  auto geometry=[&](auto consumer) {
    if (plan.tangent) launch_quartets<MaxL,Gradient,Dual>(stream,plan,pairs,bytes,consumer);
    else launch_quartets<MaxL,Gradient>(stream,plan,pairs,bytes,consumer);
  };
  if (transpose) geometry(GeometryJK<true>{jk});
  else if (jk.vector) geometry(GeometryJK<false>{jk});
  else launch_quartets<MaxL,double>(stream,plan,pairs,bytes,jk);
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
  const QuartetPlan plan{ao,pairs,env,tangent,cache,nao,nenv,max_l,0};
  const JK jk{density,vector,bounds,output,cutoff,nao,nenv,nb,ntarget,nshell,with_j,with_k,density_pull};
  if (max_l<=2) dispatch<2>(stream,plan,jk,int(count),bytes,transpose);
  else dispatch<kMaxL>(stream,plan,jk,int(count),bytes,transpose);
  return cudaGetLastError();
}

}  // namespace gradscf::libintx_ffi
