// Direct J/K on the common four-center traversal.
#include "libintx_jk.h"
#include "libintx_quartets.cuh"
#include "libintx_screen.cuh"
#include <limits>

// Older v4 builds ignore PTR_RANGE_OMEGA. Export the capability from
// the translation unit that compiles both the J/K and Schwarz kernels.
extern "C" __attribute__((visibility("default"))) int GradSCFLibintXJKRangeCUDA() { return 1; }
extern "C" __attribute__((visibility("default"))) int GradSCFLibintXJKCompactCUDA() { return 1; }
// v2 also accepts both Schwarz diagonals in one shell traversal.
extern "C" __attribute__((visibility("default"))) int GradSCFLibintXJKLargeCUDA() { return 2; }

namespace gradscf::libintx_ffi {
namespace {

// Every lane in a warp uses the same first pair, including padded lanes.
__device__ void add_bra(double* destination, double v, double* mirror=nullptr) {
#pragma unroll
  for (int offset=16; offset>0; offset/=2)
    v+=__shfl_down_sync(0xffffffffu,v,offset);
  if ((threadIdx.x&31)==0) {
    atomicAdd(destination,v);
    if (mirror) atomicAdd(mirror,v);  // Diagonal bra images count twice before scaling.
  }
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
  template<bool transpose, bool reduce_bra=false, bool paired=false>
  __device__ double contract(int target, const Quartet& q, double dv, bool live=true,
                             double exchange_value=0.) const {
    static_assert(!transpose || !reduce_bra);
    const size_t n=nao, nn=n*n;
    const size_t a=q.bra.hi, b=q.bra.lo, c=q.ket.hi, d=q.ket.lo;
    const double scale=(a==b ? .5:1.)*(c==d ? .5:1.)*(a==c && b==d ? .5:1.);
    const size_t span=nb*nn;
    const size_t exchange=j && !density_pull ? span : 0;
    double weight=0.;
    for (int batch=0; batch<nb; ++batch) {
      const double* dm=density+batch*nn;
      double integral=dv;
      auto accumulate=[&](size_t index, double value) {
        index+=batch*nn;
        if constexpr (transpose)
          weight+=vector[size_t(target)*(j+k)*span+index]*value;
        else
          atomicAdd(output+index,(integral*scale)*value);
      };
      if (j) {
        if constexpr (reduce_bra) {
          // Every lane must participate, including masked and padded kets.
          // The ket-dependent multiplicity belongs inside the reduction.
          const double v=live ? (dv*scale)*(dm[c*n+d]+dm[d*n+c]) : 0.;
          double* out=output+batch*nn;
          add_bra(out+a*n+b,v,out+b*n+a);
        } else {
          const double cd=dm[c*n+d]+dm[d*n+c];
          accumulate(a*n+b,cd);
          accumulate(b*n+a,cd);
        }
        if (live) {
          const double ab=dm[a*n+b]+dm[b*n+a];
          accumulate(c*n+d,ab);
          accumulate(d*n+c,ab);
        }
      }
      if (k && live) {
        if constexpr (paired) integral=exchange_value;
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
    // Only the value and density pullback consumers have a warp-wide call.
    if (j || live) contract<false,true>(0,q,value,live);
  }
};

// A joint full-range J/K mask and a separate long-range K-only mask
// reproduce the two original operators, even for nonsymmetric densities.
struct RangeJK : JK {
  const double *mix, *lr_bounds;

  __device__ int keep(int a, int b, int c, int d) const {
    JK lr=*this;
    lr.bounds=lr_bounds;
    lr.j=false;
    return int(JK::keep(a,b,c,d)) | (int(lr.keep(a,b,c,d))<<1);
  }

  __device__ void operator()(const Quartet& q, RangeValues value, int mask) const {
    contract<false,true,true>(0,q,value.full,mask!=0,mix[0]*value.full+mix[1]*value.lr);
  }
};

// Coefficient and exponent products operate on the normalized ENV. JAX
// differentiates the normalization separately. Raising one Cartesian leg
// by two requires pair order 10 and Boys order 18 for a gggg quartet.
struct BasisJK : JK {
  bool exponent, pull;
  using Product = Expansion<kMaxL+1,double,false>;

  __device__ void operator()(const BoysSeed& boys, const Quartet& q, const double* env,
                             const AO& a, const AO& b, const AO& c, const AO& d) const {
    const double weight=pull ? contract<true>(0,q,0.) : 1.;
    if (weight==0.) return;
    const double norm=2.*kPi*kPi*a.scale()*b.scale()*c.scale()*d.scale();
    double dv=0.;
    auto accumulate=[&](int slot, double partial) {
      if (pull) atomicAdd(output+slot,weight*partial);
      else dv+=vector[slot]*partial;
    };
    for (int i=0; i<a.count; ++i) for (int j=0; j<b.count; ++j) {
      const int ai=a.coefficient+i, bj=b.coefficient+j;
      const double ab=env[ai]*env[bj];
      if (exponent && ab==0.) continue;
      Product left;
      left.pair=make_pair<double,true>(a,b,i,j,env,nullptr);
      left.expand(a,b);
      for (int k=0; k<c.count; ++k) for (int l=0; l<d.count; ++l) {
        const int ck=c.coefficient+k, dl=d.coefficient+l;
        const double cd=env[ck]*env[dl];
        if (cd==0. && (exponent || ab==0.)) continue;
        Product right;
        right.pair=make_pair<double,true>(c,d,k,l,env,nullptr);
        right.expand(c,d);
        if (!exponent) {
          // Omit the differentiated factor explicitly, including at zero.
          double value=0.;
          add_primitive(boys,a,b,c,d,left,right,norm,value,env[8]);
          accumulate(ai,env[bj]*cd*value);
          accumulate(bj,env[ai]*cd*value);
          accumulate(ck,env[dl]*ab*value);
          accumulate(dl,env[ck]*ab*value);
        } else {
          // d exp(-alpha*r^2)/d alpha = -sum_l r_l^2 exp(-alpha*r^2).
          // Keep the original AO scaling and the primal quartet mask.
          auto differentiate=[&](const AO& x, const AO& y, const AO& z, const AO& w,
                                 int ix, int iy, const Product& p, const Product& other) {
            Product shifted;
            shifted.pair=p.pair;
            double dx=0., dy=0.;
#pragma unroll 1
            for (int axis=0; axis<3; ++axis) {
              AO u=x, v=y;
              u.power[axis]+=2;
              v.power[axis]+=2;
              shifted.expand(u,y);
              add_primitive(boys,u,y,z,w,shifted,other,-norm*ab*cd,dx,env[8]);
              shifted.expand(x,v);
              add_primitive(boys,x,v,z,w,shifted,other,-norm*ab*cd,dy,env[8]);
            }
            accumulate(x.exponent+ix,dx);
            accumulate(y.exponent+iy,dy);
          };
          differentiate(a,b,c,d,i,j,left,right);
          differentiate(c,d,a,b,k,l,right,left);
        }
      }
    }
    if (!pull) contract<false>(0,q,dv);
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

}  // namespace

cudaError_t LaunchSchwarz(cudaStream_t stream, const int32_t* ao, const double* env,
    const int32_t* offsets, const int32_t* indices, const double* coefficients,
    const double* reference, int nao, int nenv, int nshell, int nphys, int width,
    int nref, int max_l, double* bounds, bool paired) {
  launch_screen(stream,ao,env,offsets,indices,coefficients,reference,
                nao,nenv,nshell,nphys,width,nref,max_l,bounds,paired);
  return cudaGetLastError();
}

cudaError_t LaunchJK(cudaStream_t stream, const int32_t* ao, const int32_t* pairs,
    const double* env, const double* density, const double* bounds, int nshell,
    double cutoff, const double* tangent, const double* vector, JKMode mode,
    int nao, int nenv, int nb, int ntarget, int max_l, bool with_j, bool with_k,
    double* output, double* cache, size_t bytes, const int32_t* active_pairs,
    const int32_t* ket_limits, bool large, const double* mix, const double* lr_bounds) {
  const int64_t count=int64_t(nao)*(int64_t(nao)+1)/2;
  if (count>std::numeric_limits<int>::max()) return cudaErrorInvalidValue;
  const bool transpose=mode==JKMode::GeometryPull || mode==JKMode::CoefficientPull || mode==JKMode::ExponentPull;
  const bool density_pull=mode==JKMode::DensityPull;
  const size_t size=transpose ? size_t(ntarget)*nenv :
                    size_t(nao)*nao*nb*(density_pull ? 1:with_j+with_k);
  const auto status=cudaMemsetAsync(output,0,size*sizeof(double),stream);
  if (status!=cudaSuccess) return status;
  const QuartetPlan plan{ao,pairs,env,tangent,cache,nao,nenv,max_l,0,active_pairs,ket_limits,large};
  const JK jk{density,vector,bounds,output,cutoff,nao,nenv,nb,ntarget,nshell,with_j,with_k,density_pull};
  if (mix) {
    const RangeJK fused{jk,mix,lr_bounds};
    if (max_l<=2) launch_quartets<2,RangeValues>(stream,plan,int(count),bytes,fused);
    else launch_quartets<kMaxL,RangeValues>(stream,plan,int(count),bytes,fused);
  } else if (mode>=JKMode::CoefficientPush)
    launch_quartets<kMaxL,void>(stream,plan,int(count),0,BasisJK{jk,mode>=JKMode::ExponentPush,transpose});
  else
    dispatch_quartets<GeometryJK>(stream,plan,jk,int(count),bytes,transpose);
  return cudaGetLastError();
}

}  // namespace gradscf::libintx_ffi
