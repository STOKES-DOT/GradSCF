// Shell-pair Schwarz and density bounds in the original physical AO basis.
#pragma once
#include "libintx_eri.cuh"

namespace gradscf::libintx_ffi {
namespace {

// T maps physical orbitals to Cartesian components. Compute the diagonal
// (pq|pq) as a sparse quadratic form in T[:,p] x T[:,q]. Bra/ket symmetry
// halves the off-diagonal work. A Cartesian pair needs just one integral.
template<int MaxL>
__device__ double self_integral(const ::libintx::cuda::Boys& boys,
                               const int32_t* ao, const double* env,
                               const int32_t* indices, const double* coefficients,
                               int nao, int nenv, int width, int p, int q) {
  const size_t ip=size_t(p)*width, iq=size_t(q)*width;
  double result=0.;
  for (int x=0; x<width; ++x) {
    const int i=indices[ip+x];
    if (i<0) continue;
    if (i>=nao) return CUDART_NAN;
    const AO a=load_ao(ao,i);
    if (!a.valid(nenv,MaxL)) return CUDART_NAN;
    for (int y=0; y<width; ++y) {
      const int j=indices[iq+y];
      if (j<0) continue;
      if (j>=nao) return CUDART_NAN;
      const AO b=load_ao(ao,j);
      if (!b.valid(nenv,MaxL)) return CUDART_NAN;
      const double weight=coefficients[ip+x]*coefficients[iq+y];
      result+=weight*weight*quartet_value<MaxL>(boys,a,b,a,b,env);
      // Every earlier component pair has already passed the checks above.
      for (int u=0; u<=x; ++u) {
        const int k=indices[ip+u];
        if (k<0) continue;
        const AO c=load_ao(ao,k);
        for (int v=0; v<(u==x ? y:width); ++v) {
          const int l=indices[iq+v];
          if (l<0) continue;
          const double cross=coefficients[ip+u]*coefficients[iq+v];
          result+=2.*weight*cross*quartet_value<MaxL>(boys,a,b,c,load_ao(ao,l),env);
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
template<int MaxL>
__global__ void shell_bounds(::libintx::cuda::Boys boys, const int32_t* ao, const double* env,
                             const int32_t* offsets, const int32_t* indices,
                             const double* coefficients, const double* reference,
                             int nao, int nenv, int nshell, int nphys, int width,
                             int nref, double* bounds) {
  const int i=int((sqrt(8.*blockIdx.x+1.)-1.)*.5);
  const int j=int(blockIdx.x-size_t(i)*(i+1)/2);
  const int ni=offsets[i+1]-offsets[i], nj=offsets[j+1]-offsets[j];
  double largest=0., magnitude=0.;
  bool invalid=false;
  for (int k=threadIdx.x; k<ni*nj; k+=32) {
    const int p=offsets[i]+k/nj, q=offsets[j]+k%nj;
    if (i==j && p<q) continue;
    const double diagonal=self_integral<MaxL>(boys,ao,env,indices,coefficients,
                                              nao,nenv,width,p,q);
    invalid|=!isfinite(diagonal);
    largest=fmax(largest,fabs(diagonal));
  }
  for (int b=threadIdx.x; b<nref; b+=32) {
    const double* ref=reference+size_t(b)*nphys*nphys;
    magnitude=fmax(magnitude,block_l1(ref,nphys,offsets,i,j));
    if (i!=j) magnitude=fmax(magnitude,block_l1(ref,nphys,offsets,j,i));
  }
  invalid=__any_sync(0xffffffffu,invalid);
  for (int delta=16; delta; delta/=2) {
    largest=fmax(largest,__shfl_down_sync(0xffffffffu,largest,delta));
    if (nref) magnitude=fmax(magnitude,__shfl_down_sync(0xffffffffu,magnitude,delta));
  }
  if (threadIdx.x==0) {
    const size_t ij=2*(size_t(i)*nshell+j), ji=2*(size_t(j)*nshell+i);
    bounds[ij]=bounds[ji]=invalid ? CUDART_NAN : sqrt(largest);
    // A missing reference disables the density test. A zero reference rejects all.
    bounds[ij+1]=bounds[ji+1]=nref ? magnitude : -1.;
  }
}

void launch_screen(cudaStream_t stream, const int32_t* ao, const double* env,
                   const int32_t* offsets, const int32_t* indices, const double* coefficients,
                   const double* reference, int nao, int nenv, int nshell, int nphys,
                   int width, int nref, int max_l, double* bounds) {
  const unsigned pairs=unsigned(size_t(nshell)*(nshell+1)/2);
  const auto& boys=::libintx::cuda::boys();
  if (max_l<=2)
    shell_bounds<2><<<pairs,32,0,stream>>>(boys,ao,env,offsets,indices,coefficients,reference,
                                          nao,nenv,nshell,nphys,width,nref,bounds);
  else
    shell_bounds<kMaxL><<<pairs,32,0,stream>>>(boys,ao,env,offsets,indices,coefficients,reference,
                                              nao,nenv,nshell,nphys,width,nref,bounds);
}

}  // namespace
}  // namespace gradscf::libintx_ffi
