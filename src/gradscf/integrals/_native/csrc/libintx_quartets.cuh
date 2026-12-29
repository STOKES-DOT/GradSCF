// Stream canonical Cartesian four-center integrals to a device consumer.
#pragma once

#include <algorithm>
#include "libintx_eri.cuh"

namespace gradscf::libintx_ffi {
namespace {

struct QuartetPlan {
  const int32_t *ao, *pairs;
  const double *env, *tangent;
  double* cache;
  int n, nenv, max_l, capacity;
  const int32_t* active_pairs = nullptr;
  const int32_t* ket_limits = nullptr;
  bool large = false;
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
__global__ void prepare_pairs(QuartetPlan w, int pairs) {
  const int id=blockIdx.x*blockDim.x+threadIdx.x;
  if (id>=pairs || (w.active_pairs && id>=*w.active_pairs)) return;
  const Indices ij=pair_at(w.pairs,id);
  if (unsigned(ij.hi)>=w.n || unsigned(ij.lo)>=w.n) return;
  const AO a=load_ao(w.ao,ij.hi), b=load_ao(w.ao,ij.lo);
  if (!a.valid(w.nenv,w.max_l) || !b.valid(w.nenv,w.max_l) || !ij.fits(a,b,w.capacity)) return;
  auto* products=reinterpret_cast<Product*>(w.cache)+ij.offset;
  for (int i=0; i<a.count; ++i) for (int j=0; j<b.count; ++j)
    products[i*b.count+j].build(a,b,i,j,w.env,w.tangent);
}

// Every lane of an active warp visits the same bra. Padded or rejected
// lanes pass live=false and zero so the consumer can safely reduce a warp.
// The integral is unscaled. Permutation weights belong to the contraction.
struct Quartet {
  Indices bra, ket;
  int center[4];
};

template<int MaxL, class Scalar, class Result, bool Cached, class Consumer>
__global__ void quartet_kernel(BoysSeed boys, QuartetPlan w,
                               int pairs, int64_t tiles, Consumer consumer) {
  // A screened schedule can have a shorter active prefix. Its length stays
  // on device so the caller need not synchronize or specialize a new shape.
  if (w.active_pairs) {
    const int count=*w.active_pairs;
    if (count<0 || count>pairs) {
      if (!blockIdx.x && !threadIdx.x) consumer.invalid();
      return;
    }
    if (!count) return;
    pairs=count;
    tiles=int64_t(count)*((int64_t(count)+blockDim.x-1)/blockDim.x);
  }
  auto row=[&](int bra_id, int64_t start, int64_t stride) {
    if (start>bra_id) return;
    const int limit=w.ket_limits ? min(bra_id+1,w.ket_limits[bra_id]) : bra_id+1;
    if (start>=limit) return;
    const Indices bra=pair_at(w.pairs,bra_id);
    if (unsigned(bra.hi)>=w.n || unsigned(bra.lo)>=w.n) {
      if (threadIdx.x==0) consumer.invalid();
      return;
    }
    const AO a=load_ao(w.ao,bra.hi), b=load_ao(w.ao,bra.lo);
    const bool partial=w.large || w.ket_limits;
    const bool uncached_bra=partial && bra.offset==-1;
    if (!a.valid(w.nenv,w.max_l) || !b.valid(w.nenv,w.max_l) ||
        (Cached && !uncached_bra && !bra.fits(a,b,w.capacity))) {
      if (threadIdx.x==0) consumer.invalid();
      return;
    }
    for (; start<limit; start+=stride) {
      bool live=start+threadIdx.x<limit;
      const Indices ket=pair_at(w.pairs,live ? int(start+threadIdx.x) : 0);
      if (__any_sync(0xffffffffu, unsigned(ket.hi)>=w.n || unsigned(ket.lo)>=w.n)) {
        consumer.invalid();
        continue;
      }
      const AO c=load_ao(w.ao,ket.hi), d=load_ao(w.ao,ket.lo);
      const bool uncached_ket=partial && ket.offset==-1;
      if (live && (!c.valid(w.nenv,w.max_l) || !d.valid(w.nenv,w.max_l) ||
                   (Cached && !uncached_ket && !ket.fits(c,d,w.capacity)))) {
        consumer.invalid();
        live=false;
      }
      // A fused range-separated contraction has two independent masks.
      const int mask=live ? consumer.keep(a.shell,b.shell,c.shell,d.shell) : 0;
      live=mask!=0;
      if (!__any_sync(0xffffffffu, live)) continue;
      const Quartet q{bra,ket,{a.center,b.center,c.center,d.center}};
      if constexpr (std::is_void_v<Result>) {
        // Primitive parameter products contract before the shell sum.
        if (live) consumer(boys,q,w.env,a,b,c,d);
      } else {
        Result result={};
        if (live) {
          // The pair cache stores a prefix. A late bra can still reuse an
          // early ket across all primitive products of the bra.
          if (Cached && w.large && uncached_bra && !uncached_ket)
            result=quartet<MaxL,Scalar,Result,false,true>(
                boys,a,b,c,d,w.env,w.tangent,w.cache,0,ket.offset,mask);
          else if (Cached && (uncached_bra || uncached_ket))
            result=quartet<MaxL,Scalar,Result,false>(
                boys,a,b,c,d,w.env,w.tangent,nullptr,0,0,mask);
          else
            result=quartet<MaxL,Scalar,Result,Cached>(
                boys,a,b,c,d,w.env,w.tangent,w.cache,bra.offset,ket.offset,mask);
        }
        consumer(q,result,mask);
      }
    }
  };
  if (w.large) {
    // Blocks sharing a row own disjoint ket stripes. The last partial
    // stripe group may assign different numbers of blocks to each row.
    const int rows=min(pairs,max(1,int(gridDim.x)/16));
    const int first=int(blockIdx.x)%rows;
    const int stripes=1+(int(gridDim.x)-1-first)/rows;
    const int64_t start=int64_t(int(blockIdx.x)/rows)*blockDim.x;
    for (int64_t bra=first; bra<pairs; bra+=rows)
      row(int(bra),start,int64_t(stripes)*blockDim.x);
  } else {
    // Legacy flat traversal, one tile per call.
    for (int64_t tile=blockIdx.x; tile<tiles; tile+=gridDim.x)
      row(int(tile%pairs),(tile/pairs)*blockDim.x,pairs);
  }
}

// Cache construction and traversal share the same angular and derivative
// specialization. An empty workspace computes expansions on demand.
template<int MaxL, class Result, class Scalar=double, class Consumer>
void launch_quartets(cudaStream_t stream, QuartetPlan w, int pairs, size_t bytes,
                     Consumer consumer) {
  constexpr int threads=64;
  const int64_t tiles=int64_t(pairs)*((int64_t(pairs)+threads-1)/threads);
  const int blocks=int(std::min<int64_t>(tiles,262144));
  const auto& boys=boys_seed();
  if (!bytes) {
    quartet_kernel<MaxL,Scalar,Result,false><<<blocks,threads,0,stream>>>(boys,w,pairs,tiles,consumer);
  } else if constexpr (!std::is_void_v<Result>) {
    using Product=Expansion<MaxL,Scalar,std::is_same_v<Result,Gradient>>;
    w.capacity=int(bytes/sizeof(Product));
    prepare_pairs<Product><<<(pairs+127u)/128,128,0,stream>>>(w,pairs);
    quartet_kernel<MaxL,Scalar,Result,true><<<blocks,threads,0,stream>>>(boys,w,pairs,tiles,consumer);
  }
}

// Consumers use a value operator and two geometry modes. Select the
// directional scalar and angular specialization once, outside the grid.
template<template<bool> class Geometry, class Value>
void dispatch_quartets(cudaStream_t stream, QuartetPlan plan, Value value,
                       int pairs, size_t bytes, bool transpose) {
  auto dispatch=[&](auto limit) {
    constexpr int l=decltype(limit)::value;
    auto geometry=[&](auto consumer) {
      if (plan.tangent) launch_quartets<l,Gradient,Dual>(stream,plan,pairs,bytes,consumer);
      else launch_quartets<l,Gradient>(stream,plan,pairs,bytes,consumer);
    };
    if (transpose) geometry(Geometry<true>{value});
    else if (value.vector) geometry(Geometry<false>{value});
    else launch_quartets<l,double>(stream,plan,pairs,bytes,value);
  };
  if (plan.max_l<=2) dispatch(std::integral_constant<int,2>{});
  else dispatch(std::integral_constant<int,kMaxL>{});
}

}  // namespace
}  // namespace gradscf::libintx_ffi
