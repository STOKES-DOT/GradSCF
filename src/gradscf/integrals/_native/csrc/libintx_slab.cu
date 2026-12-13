// Stream one padded AO window into the existing JAX MO contractions.
#include "libintx_jk.h"
#include "libintx_quartets.cuh"

namespace gradscf::libintx_ffi {
namespace {

struct Slab {
  const int32_t* window;  // Four shell intervals followed by their AO intervals.
  const double* vector;
  double* output;
  size_t stride[3];

  __device__ void invalid() const { atomicAdd(output,CUDART_NAN); }

  __device__ bool accepts(int leg, int first, int second) const {
    const int32_t* w=window+2*leg;
    return w[0]<=first && first<w[1] && w[2]<=second && second<w[3];
  }

  __device__ bool keep(int a, int b, int c, int d) const {
    return ((accepts(0,a,b) || accepts(0,b,a)) && (accepts(2,c,d) || accepts(2,d,c)))
        || ((accepts(0,c,d) || accepts(0,d,c)) && (accepts(2,a,b) || accepts(2,b,a)));
  }

  // A canonical quartet owns each distinct image in this window. Do not
  // multiply by a degeneracy factor: the four MO spaces can all differ.
  template<bool pull>
  __device__ double images(const Quartet& q, double value) const {
    const int32_t* w=window+8;
    double weight=0.;
    for (int swap=0; swap<2; ++swap) {
      if (swap && q.bra.hi==q.ket.hi && q.bra.lo==q.ket.lo) break;
      const Indices left=swap ? q.ket:q.bra, right=swap ? q.bra:q.ket;
      for (int f=0; f<1+(left.hi!=left.lo); ++f) {
        const int a=f ? left.lo:left.hi, b=f ? left.hi:left.lo;
        if (a<w[0] || a>=w[1] || b<w[2] || b>=w[3]) continue;
        for (int g=0; g<1+(right.hi!=right.lo); ++g) {
          const int c=g ? right.lo:right.hi, d=g ? right.hi:right.lo;
          if (c<w[4] || c>=w[5] || d<w[6] || d>=w[7]) continue;
          const size_t index=(a-w[0])*stride[0]+(b-w[2])*stride[1]+(c-w[4])*stride[2]+(d-w[6]);
          if constexpr (pull) weight+=vector[index];
          else output[index]=value;
        }
      }
    }
    return weight;
  }

  __device__ void operator()(const Quartet& q, double value, bool live) const {
    if (live) images<false>(q,value);
  }
};

template<bool pull>
struct GeometrySlab : Slab {
  __device__ void operator()(const Quartet& q, const Gradient& g, bool live) const {
    if (!live) return;
    const double weight=pull ? images<true>(q,0.):0.;
    double value=0.;
#pragma unroll
    for (int a=0; a<4; ++a) {
#pragma unroll
      for (int x=0; x<3; ++x) {
        if constexpr (pull) atomicAdd(output+q.center[a]+x,weight*g.v[a][x]);
        else value+=vector[q.center[a]+x]*g.v[a][x];
      }
    }
    if constexpr (!pull) images<false>(q,value);
  }
};

}  // namespace

cudaError_t LaunchSlab(cudaStream_t stream, const int32_t* ao, const int32_t* pairs,
    const double* env, const int32_t* window, const double* tangent, const double* vector,
    bool pull, int n, int nenv, int max_l, const int64_t* shape,
    double* output, double* cache, size_t bytes) {
  const size_t s2=shape[3], s1=s2*shape[2], s0=s1*shape[1];
  const size_t size=pull ? size_t(nenv) : s0*shape[0];
  const auto status=cudaMemsetAsync(output,0,size*sizeof(double),stream);
  if (status!=cudaSuccess) return status;
  const QuartetPlan plan{ao,pairs,env,tangent,cache,n,nenv,max_l,0};
  const Slab slab{window,vector,output,{s0,s1,s2}};
  const int count=int(int64_t(n)*(n+1)/2);
  dispatch_quartets<GeometrySlab>(stream,plan,slab,int(count),bytes,pull);
  return cudaGetLastError();
}

}  // namespace gradscf::libintx_ffi
