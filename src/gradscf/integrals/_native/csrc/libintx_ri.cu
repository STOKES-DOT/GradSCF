// Coulomb metric and packed three-center vertices in physical AO order.
#include <algorithm>
#include "libintx_jk.h"
#include "libintx_eri.cuh"

namespace gradscf::libintx_ffi {
namespace {

struct RI {
  const int32_t *ao, *indices, *order;
  const double *projection, *env, *vector;
  double* output;
  int ncart, nenv, width, n, m;
  bool pull;

  __device__ bool orbital(int row, int col, AO& a, double& weight) const {
    const size_t slot=size_t(row)*width+col;
    const int id=indices[slot];
    if (id<0) return false;
    if (id>=ncart) { atomicAdd(output,CUDART_NAN); return false; }
    a=load_ao(ao,id);
    if (!a.valid(nenv,kMaxL)) { atomicAdd(output,CUDART_NAN); return false; }
    weight=projection[slot];
    return true;
  }

  // The two orbital slots can refer to the same primitive or coefficient.
  __device__ double product(size_t slot, int u, int v, double du, double dv) const {
    if (!pull) return vector[u]*du+vector[v]*dv;
    atomicAdd(output+u,vector[slot]*du);
    atomicAdd(output+v,vector[slot]*dv);
    return 0.;
  }
};

// A single auxiliary Gaussian has the Hermite expansion of a product
// with the constant function. The constant carries no s normalization.
template<int L>
using Terms = Expansion<L,double,false>;

template<int L>
__device__ void single(Terms<L>& t, const AO& a, int i, const double* env) {
  t.pair={};
  t.pair.p=env[a.exponent+i];
  t.pair.weight=env[a.coefficient+i];
  for (int x=0;x<3;++x) t.pair.center[x]=env[a.center+x];
  t.expand(a,AO{});
}

template<int L>
__device__ double metric(const ::libintx::cuda::Boys& boys, const RI& w,
                         const AO& a, const AO& b) {
  double value=0.;
  const double norm=2.*kPi*kPi*a.scale()*b.scale();
  Terms<L> left,right;
  for (int i=0;i<a.count;++i) {
    single(left,a,i,w.env);
    for (int j=0;j<b.count;++j) {
      single(right,b,j,w.env);
      add_primitive(boys,a,AO{},b,AO{},left,right,norm,value);
    }
  }
  return value;
}

// Derivative 1 acts on normalized orbital coefficients. Derivative 2
// raises one Cartesian leg by two, with the original scale and projection.
template<int L,int Derivative>
__device__ double vertex(const ::libintx::cuda::Boys& boys, const RI& w, size_t slot,
                         const AO& a, const AO& b, const AO& c, double weight) {
  const double norm=2.*kPi*kPi*a.scale()*b.scale()*c.scale()*weight;
  double value=0.;
  Terms<L> right;
  for (int k=0;k<c.count;++k) {
    single(right,c,k,w.env);
    for (int i=0;i<a.count;++i) for (int j=0;j<b.count;++j) {
      Terms<L> left;
      left.pair=make_pair<double,Derivative==1>(a,b,i,j,w.env,nullptr);
      if constexpr (Derivative==2) {
        double da=0.,db=0.;
        for (int x=0;x<3;++x) {
          AO u=a, v=b;
          u.power[x]+=2;
          v.power[x]+=2;
          left.expand(u,b);
          add_primitive(boys,u,b,c,AO{},left,right,-norm,da);
          left.expand(a,v);
          add_primitive(boys,a,v,c,AO{},left,right,-norm,db);
        }
        value+=w.product(slot,a.exponent+i,b.exponent+j,da,db);
      } else {
        double integral=0.;
        left.expand(a,b);
        add_primitive(boys,a,b,c,AO{},left,right,norm,integral);
        if constexpr (Derivative==1) {
          const int u=a.coefficient+i,v=b.coefficient+j;
          value+=w.product(slot,u,v,w.env[v]*integral,w.env[u]*integral);
        } else value+=integral;
      }
    }
  }
  return value;
}

template<int L, int Derivative, bool Metric=false>
__global__ void ri_kernel(::libintx::cuda::Boys boys, RI w, size_t count) {
  const int n=Metric ? w.m:w.n;
  const size_t pairs=size_t(n)*(n+1)/2;
  for (size_t id=size_t(blockIdx.x)*blockDim.x+threadIdx.x;id<count;
       id+=size_t(gridDim.x)*blockDim.x) {
    const size_t pos=Metric ? id:id%pairs;
    const size_t pair=w.order ? w.order[pos]:pos;
    if (pair>=pairs) { atomicAdd(w.output,CUDART_NAN); continue; }
    const size_t slot=id-pos+pair;
    const int i=int((sqrt(8.*pair+1.)-1.)*.5);
    const int j=int(pair-size_t(i)*(i+1)/2);
    double sum=0.;
    AO a,b,c;
    double x,y,z;
    for (int u=0;u<w.width && w.orbital(i,u,a,x);++u)
      for (int v=0;v<w.width && w.orbital(j,v,b,y);++v) {
        if constexpr (Metric) sum+=x*y*metric<L>(boys,w,a,b);
        else {
          const int aux=w.n+int(id/pairs);
          for (int k=0;k<w.width && w.orbital(aux,k,c,z);++k)
            sum+=vertex<L,Derivative>(boys,w,slot,a,b,c,x*y*z);
        }
      }
    if constexpr (Metric) w.output[size_t(i)*w.m+j]=w.output[size_t(j)*w.m+i]=sum;
    else if (!w.pull) w.output[slot]=sum;
  }
}
}  // namespace

cudaError_t LaunchRI(cudaStream_t stream,const int32_t* ao,const int32_t* indices,const int32_t* order,
    const double* projection,const double* env,const double* vector,double* output,
    int ncart,int nenv,int width,int n,int m,int max_l,int derivative,bool pull) {
  if (pull) {
    const auto status=cudaMemsetAsync(output,0,size_t(nenv)*sizeof(double),stream);
    if (status!=cudaSuccess) return status;
  }
  const RI work{ao,indices,order,projection,env,vector,output,ncart,nenv,width,n,m,pull};
  const size_t count=n ? size_t(m)*n*(n+1)/2 : size_t(m)*(m+1)/2;
  const int blocks=int(std::min<size_t>((count+127)/128,262144));
  const auto& boys=::libintx::cuda::boys();
  if (!n) ri_kernel<4,0,true><<<blocks,128,0,stream>>>(boys,work,count);
  else if (derivative==2) ri_kernel<5,2><<<blocks,128,0,stream>>>(boys,work,count);
  else if (derivative==1) ri_kernel<4,1><<<blocks,128,0,stream>>>(boys,work,count);
  else if (max_l<=2) ri_kernel<2,0><<<blocks,128,0,stream>>>(boys,work,count);
  else ri_kernel<4,0><<<blocks,128,0,stream>>>(boys,work,count);
  return cudaGetLastError();
}

}  // namespace gradscf::libintx_ffi
