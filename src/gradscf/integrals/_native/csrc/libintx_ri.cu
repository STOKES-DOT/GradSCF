// Coulomb metric and packed three-center vertices in physical AO order.
#include <algorithm>
#include "libintx_jk.h"
#include "libintx_eri.cuh"

// Older RI extensions ignore PTR_RANGE_OMEGA. Identify this implementation
// separately from direct J/K, which acquired range support earlier.
extern "C" __attribute__((visibility("default"))) int GradSCFLibintXRIRangeCUDA() { return 1; }

namespace gradscf::libintx_ffi {
namespace {

struct RI {
  const int32_t *ao, *indices, *order;
  const double *projection, *env, *vector, *tangent, *operand;
  double* output;
  int ncart, nenv, width, n, m, columns;
  bool pull, mo_pull;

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

  // Accumulate both images of an unordered orbital pair. In transpose
  // mode apply exactly the same map to the incoming (P, a, j) weights.
  __device__ void project(size_t aux, int i, int j, double integral,
                          const double* source, double* dest, bool transposed) const {
    for (int a=0;a<columns;++a) {
      const size_t ci=size_t(i)*columns+a, cj=size_t(j)*columns+a;
      const size_t base=(aux*columns+a)*n;
      if (transposed) {
        atomicAdd(dest+ci,integral*source[base+j]);
        if (i!=j) atomicAdd(dest+cj,integral*source[base+i]);
      } else {
        atomicAdd(dest+base+j,integral*source[ci]);
        if (i!=j) atomicAdd(dest+base+i,integral*source[cj]);
      }
    }
  }

  // Fold a projected cotangent into one pair weight in registers.
  __device__ double pair_weight(size_t aux, int i, int j, const double* coeff) const {
    double sum=0.;
    for (int a=0;a<columns;++a) {
      const size_t base=(aux*columns+a)*n;
      sum+=coeff[size_t(i)*columns+a]*vector[base+j];
      if (i!=j) sum+=coeff[size_t(j)*columns+a]*vector[base+i];
    }
    return sum;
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

template<int L,class Scalar,bool Deriv>
__device__ void single(Expansion<L,Scalar,Deriv>& t, const AO& a, int i, const double* env,
                       const double* tangent=nullptr) {
  t.pair={};
  t.pair.p=env[a.exponent+i];
  t.pair.weight=env[a.coefficient+i];
  for (int x=0;x<3;++x) t.pair.center[x]=coordinate<Scalar>(env,tangent,a.center+x);
  t.expand(a,AO{});
}

template<int L>
__device__ double metric(const BoysSeed& boys, const RI& w,
                         const AO& a, const AO& b) {
  double value=0.;
  const double norm=2.*kPi*kPi*a.scale()*b.scale();
  Terms<L> left,right;
  for (int i=0;i<a.count;++i) {
    single(left,a,i,w.env);
    for (int j=0;j<b.count;++j) {
      single(right,b,j,w.env);
      add_primitive(boys,a,AO{},b,AO{},left,right,norm,value,w.env[8]);
    }
  }
  return value;
}

// Derivative 1 acts on normalized orbital coefficients. Derivative 2
// raises one Cartesian leg by two, with the original scale and projection.
template<int L,int Derivative>
__device__ double vertex(const BoysSeed& boys, const RI& w, size_t slot,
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
          add_primitive(boys,u,b,c,AO{},left,right,-norm,da,w.env[8]);
          left.expand(a,v);
          add_primitive(boys,a,v,c,AO{},left,right,-norm,db,w.env[8]);
        }
        value+=w.product(slot,a.exponent+i,b.exponent+j,da,db);
      } else {
        double integral=0.;
        left.expand(a,b);
        add_primitive(boys,a,b,c,AO{},left,right,norm,integral,w.env[8]);
        if constexpr (Derivative==1) {
          const int u=a.coefficient+i,v=b.coefficient+j;
          value+=w.product(slot,u,v,w.env[v]*integral,w.env[u]*integral);
        } else value+=integral;
      }
    }
  }
  return value;
}

// An auxiliary Gaussian is a product with a constant. Its second
// center has zero weight and zero displacement derivative. The same
// Hermite gradient and directional derivative as direct J/K apply.
template<int L,class Scalar,bool Metric,class Result>
__device__ void geometry(const BoysSeed& boys, const RI& w, Result& grad,
                         const AO& a, const AO& b, const AO& c, double weight) {
  Expansion<L,Scalar,true> left,right;
  const double norm=2.*kPi*kPi*a.scale()*b.scale()*weight*(Metric ? 1.:c.scale());
  const AO& aux=Metric ? b:c;
  for (int k=0;k<aux.count;++k) {
    single(right,aux,k,w.env,w.tangent);
    for (int i=0;i<a.count;++i) {
      if constexpr (Metric) {
        single(left,a,i,w.env,w.tangent);
        add_primitive(boys,a,AO{},b,AO{},left,right,norm,grad,w.env[8]);
      } else for (int j=0;j<b.count;++j) {
        left.build(a,b,i,j,w.env,w.tangent);
        add_primitive(boys,a,b,c,AO{},left,right,norm,grad,w.env[8]);
      }
    }
  }
}

template<int L, int Derivative, bool Metric=false>
__global__ void ri_kernel(BoysSeed boys, RI w, size_t count) {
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
    constexpr bool geom=Derivative>=3;
    constexpr bool joint=Derivative>=5;
    using Scalar=std::conditional_t<Derivative==4 || Derivative==6,Dual,double>;
    std::conditional_t<joint,ProjectedGradient,Gradient> grad={};
    for (int u=0;u<w.width && w.orbital(i,u,a,x);++u)
      for (int v=0;v<w.width && w.orbital(j,v,b,y);++v) {
        if constexpr (Metric) {
          if constexpr (geom) geometry<L,Scalar,true>(boys,w,grad,a,b,AO{},x*y);
          else sum+=x*y*metric<L>(boys,w,a,b);
        } else {
          const int aux=w.n+int(id/pairs);
          for (int k=0;k<w.width && w.orbital(aux,k,c,z);++k) {
            if constexpr (geom) geometry<L,Scalar,false>(boys,w,grad,a,b,c,x*y*z);
            else sum+=vertex<L,Derivative>(boys,w,slot,a,b,c,x*y*z);
          }
        }
      }
    if constexpr (geom) {
      // Every Cartesian component of one spherical AO has the same center.
      const int center[3]={a.center,b.center,Metric ? b.center:c.center};
      double scale=0., mixed_scale=0., mixed=0.;
      if (w.pull) {
        if constexpr (Metric) {
          scale=w.vector[size_t(i)*w.m+j];
          if (i!=j) scale+=w.vector[size_t(j)*w.m+i];
        } else scale=w.columns ? w.pair_weight(id/pairs,i,j,w.operand):w.vector[slot];
        if constexpr (Derivative==6)
          mixed_scale=w.pair_weight(id/pairs,i,j,w.tangent+w.nenv);
      }
      for (int p=0;p<3;p+=Metric ? 2:1) for (int axis=0;axis<3;++axis) {
        const int offset=center[p]+axis;
        const double d=grad.v[p][axis];
        if (w.pull) {
          double adj=scale*d;
          if constexpr (Derivative==6) adj+=mixed_scale*grad.first[p][axis];
          atomicAdd(w.output+offset,adj);
        } else {
          sum+=w.vector[offset]*d;
          if constexpr (Derivative==6) mixed+=w.vector[offset]*grad.first[p][axis];
        }
      }
      if constexpr (joint) {
        // Directions and pullbacks concatenate ENV and the left MO panel.
        // d(BC)=dB C+B dC. A second direction contributes both mixed terms.
        if (w.pull) w.project(id/pairs,i,j,grad.value,w.vector,w.output+w.nenv,true);
        else {
          w.project(id/pairs,i,j,grad.value,w.vector+w.nenv,w.output,false);
          if constexpr (Derivative==6)
            w.project(id/pairs,i,j,mixed,w.tangent+w.nenv,w.output,false);
        }
      }
      if (w.pull) continue;
    }
    if constexpr (Metric) w.output[size_t(i)*w.m+j]=w.output[size_t(j)*w.m+i]=sum;
    else if constexpr (Derivative==0 || geom) {
      if (w.columns) w.project(id/pairs,i,j,sum,w.operand ? w.operand:w.vector,w.output,w.mo_pull);
      else w.output[slot]=sum;
    } else if (!w.pull) w.output[slot]=sum;
  }
}
}  // namespace

cudaError_t LaunchRI(cudaStream_t stream,const int32_t* ao,const int32_t* indices,const int32_t* order,
    const double* projection,const double* env,const double* vector,double* output,
    int ncart,int nenv,int width,int n,int m,int max_l,int derivative,int mode,int columns,
    const double* tangent,const double* operand) {
  const bool pull=operand ? mode==2:mode==1;
  const bool mo_pull=columns && mode==1;
  if (pull || columns) {
    const size_t coords=nenv+(derivative>=5 ? size_t(n)*columns:0);
    const size_t size=columns && mode!=2 ? size_t(n)*columns*(mo_pull ? 1:m):coords;
    const auto status=cudaMemsetAsync(output,0,size*sizeof(double),stream);
    if (status!=cudaSuccess) return status;
  }
  const RI work{ao,indices,order,projection,env,vector,tangent,operand,output,ncart,nenv,width,n,m,columns,pull,mo_pull};
  const size_t count=n ? size_t(m)*n*(n+1)/2 : size_t(m)*(m+1)/2;
  const int blocks=int(std::min<size_t>((count+127)/128,262144));
  const auto& boys=boys_seed();
  if (derivative>=5) {
    if (tangent) ri_kernel<4,6><<<blocks,128,0,stream>>>(boys,work,count);
    else ri_kernel<4,5><<<blocks,128,0,stream>>>(boys,work,count);
  } else if (derivative>=3) {
    if (!n) {
      if (tangent) ri_kernel<4,4,true><<<blocks,128,0,stream>>>(boys,work,count);
      else ri_kernel<4,3,true><<<blocks,128,0,stream>>>(boys,work,count);
    } else {
      if (tangent) ri_kernel<4,4><<<blocks,128,0,stream>>>(boys,work,count);
      else ri_kernel<4,3><<<blocks,128,0,stream>>>(boys,work,count);
    }
  } else if (!n) ri_kernel<4,0,true><<<blocks,128,0,stream>>>(boys,work,count);
  else if (derivative==2) ri_kernel<5,2><<<blocks,128,0,stream>>>(boys,work,count);
  else if (derivative==1) ri_kernel<4,1><<<blocks,128,0,stream>>>(boys,work,count);
  else if (max_l<=2) ri_kernel<2,0><<<blocks,128,0,stream>>>(boys,work,count);
  else ri_kernel<4,0><<<blocks,128,0,stream>>>(boys,work,count);
  return cudaGetLastError();
}

}  // namespace gradscf::libintx_ffi
