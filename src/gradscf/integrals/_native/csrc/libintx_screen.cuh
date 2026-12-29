// Shell-pair Schwarz and density bounds in the original physical AO basis.
#pragma once
#include "libintx_eri.cuh"

namespace gradscf::libintx_ffi {
namespace {

// Every product in a shell pair has mu = alpha*beta/(alpha+beta)
// >= min(alpha,beta)/2. Beyond exp(-750) the FP64 product prefactor is
// identically zero. This test changes no user cutoff or derivative mask.
__device__ bool zero_products(const AO& a, const AO& b, const double* env) {
  if (a.center==b.center) return false;
  double rr=0.;
  for (int axis=0; axis<3; ++axis) {
    const double delta=env[a.center+axis]-env[b.center+axis];
    rr+=delta*delta;
  }
  double least=env[a.exponent];
  for (int i=1; i<a.count; ++i) least=fmin(least,env[a.exponent+i]);
  for (int i=0; i<b.count; ++i) least=fmin(least,env[b.exponent+i]);
  return .5*least*rr>750.;
}

// T maps physical orbitals to Cartesian components. Compute the diagonal
// (pq|pq) as a sparse quadratic form in T[:,p] x T[:,q]. Bra/ket symmetry
// halves the off-diagonal work. A Cartesian pair needs just one integral.
template<int MaxL, bool Paired>
__device__ RangeValues self_integral(const BoysSeed& boys,
                               const int32_t* ao, const double* env,
                               const int32_t* indices, const double* coefficients,
                               int nao, int nenv, int width, int p, int q) {
  const size_t ip=size_t(p)*width, iq=size_t(q)*width;
  RangeValues result{};
  auto add=[&](double weight, const AO& a, const AO& b, const AO& c, const AO& d) {
    if constexpr (Paired) {
      const auto value=quartet<MaxL,double,RangeValues>(boys,a,b,c,d,env,nullptr,nullptr,0,0,3);
      result.full+=weight*value.full;
      result.lr+=weight*value.lr;
    } else {
      result.full+=weight*quartet_value<MaxL>(boys,a,b,c,d,env);
    }
  };
  for (int x=0; x<width; ++x) {
    const int i=indices[ip+x];
    if (i<0) continue;
    if (i>=nao) return {CUDART_NAN,CUDART_NAN};
    const AO a=load_ao(ao,i);
    if (!a.valid(nenv,MaxL)) return {CUDART_NAN,CUDART_NAN};
    for (int y=0; y<width; ++y) {
      const int j=indices[iq+y];
      if (j<0) continue;
      if (j>=nao) return {CUDART_NAN,CUDART_NAN};
      const AO b=load_ao(ao,j);
      if (!b.valid(nenv,MaxL)) return {CUDART_NAN,CUDART_NAN};
      if constexpr (Paired)
        if (x==0 && y==0 && zero_products(a,b,env)) return {};
      const double weight=coefficients[ip+x]*coefficients[iq+y];
      add(weight*weight,a,b,a,b);
      // Every earlier component pair has already passed the checks above.
      for (int u=0; u<=x; ++u) {
        const int k=indices[ip+u];
        if (k<0) continue;
        const AO c=load_ao(ao,k);
        for (int v=0; v<(u==x ? y:width); ++v) {
          const int l=indices[iq+v];
          if (l<0) continue;
          const double cross=coefficients[ip+u]*coefficients[iq+v];
          add(2.*weight*cross,a,b,c,load_ao(ao,l));
        }
      }
    }
  }
  return result;
}

// Sum the magnitudes in the same order as eri_density_bounds on the CPU.
__device__ double block_l1(const double* reference, int n, const int32_t* offsets,
                           int i, int j) {
  double sum=0.;
  for (int p=offsets[i]; p<offsets[i+1]; ++p)
    for (int q=offsets[j]; q<offsets[j+1]; ++q)
      sum+=reference[size_t(p)*n+q];
  return sum;
}

// One warp owns a full pair of contracted shells, including all contractions.
template<int MaxL, bool Paired>
__global__ void shell_bounds(BoysSeed boys, const int32_t* ao, const double* env,
                             const int32_t* offsets, const int32_t* indices,
                             const double* coefficients, const double* reference,
                             int nao, int nenv, int nshell, int nphys, int width,
                             int nref, double* bounds) {
  const int i=int((sqrt(8.*blockIdx.x+1.)-1.)*.5);
  const int j=int(blockIdx.x-size_t(i)*(i+1)/2);
  const int ni=offsets[i+1]-offsets[i], nj=offsets[j+1]-offsets[j];
  double largest=0., lr=0., magnitude=0.;
  bool invalid=false;
  for (int k=threadIdx.x; k<ni*nj; k+=32) {
    const int p=offsets[i]+k/nj, q=offsets[j]+k%nj;
    if (i==j && p<q) continue;
    const auto diagonal=self_integral<MaxL,Paired>(boys,ao,env,indices,coefficients,
                                              nao,nenv,width,p,q);
    invalid|=!isfinite(diagonal.full) || !isfinite(diagonal.lr);
    largest=fmax(largest,fabs(diagonal.full));
    if constexpr (Paired) lr=fmax(lr,fabs(diagonal.lr));
  }
  for (int b=threadIdx.x; b<nref; b+=32) {
    const double* ref=reference+size_t(b)*nphys*nphys;
    magnitude=fmax(magnitude,block_l1(ref,nphys,offsets,i,j));
    if (i!=j) magnitude=fmax(magnitude,block_l1(ref,nphys,offsets,j,i));
  }
  invalid=__any_sync(0xffffffffu,invalid);
  for (int delta=16; delta; delta/=2) {
    largest=fmax(largest,__shfl_down_sync(0xffffffffu,largest,delta));
    if constexpr (Paired) lr=fmax(lr,__shfl_down_sync(0xffffffffu,lr,delta));
    if (nref) magnitude=fmax(magnitude,__shfl_down_sync(0xffffffffu,magnitude,delta));
  }
  if (threadIdx.x==0) {
    constexpr int stride=Paired ? 3:2;
    const size_t ij=stride*(size_t(i)*nshell+j), ji=stride*(size_t(j)*nshell+i);
    if constexpr (Paired) bounds[ij+2]=bounds[ji+2]=invalid ? CUDART_NAN : sqrt(lr);
    bounds[ij]=bounds[ji]=invalid ? CUDART_NAN : sqrt(largest);
    // A missing reference disables the density test. A zero reference rejects all.
    bounds[ij+1]=bounds[ji+1]=nref ? magnitude : -1.;
  }
}

void launch_screen(cudaStream_t stream, const int32_t* ao, const double* env,
                   const int32_t* offsets, const int32_t* indices, const double* coefficients,
                   const double* reference, int nao, int nenv, int nshell, int nphys,
                   int width, int nref, int max_l, double* bounds, bool paired) {
  const unsigned pairs=unsigned(size_t(nshell)*(nshell+1)/2);
  const auto& boys=boys_seed();
  auto dispatch=[&](auto limit) {
    constexpr int l=decltype(limit)::value;
    if (paired)
      shell_bounds<l,true><<<pairs,32,0,stream>>>(boys,ao,env,offsets,indices,coefficients,reference,
                                                  nao,nenv,nshell,nphys,width,nref,bounds);
    else
      shell_bounds<l,false><<<pairs,32,0,stream>>>(boys,ao,env,offsets,indices,coefficients,reference,
                                                   nao,nenv,nshell,nphys,width,nref,bounds);
  };
  if (max_l<=2) dispatch(std::integral_constant<int,2>{});
  else dispatch(std::integral_constant<int,kMaxL>{});
}

}  // namespace
}  // namespace gradscf::libintx_ffi
