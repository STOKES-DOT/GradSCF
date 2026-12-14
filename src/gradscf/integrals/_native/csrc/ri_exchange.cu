// Accumulate the symmetric occupied-orbital RI exchange in Q, AO, i order.
// One block owns each lower-triangular AO tile and auxiliary partition.
#include <cuda_runtime.h>
#include <cstdint>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
namespace {
constexpr int Tile = 32, Depth = 8, Side = 8, Rows = Tile/Side;

__global__ void Exchange(const double* __restrict__ x, double* __restrict__ y,
                         int naux, int n, int occ) {
  __shared__ double a[Tile][Depth+1], b[Tile][Depth+1];
  const int col = threadIdx.x % Side, row = threadIdx.x / Side;
  const int hi = int((sqrt(8.*blockIdx.x+1.)-1.)*.5);
  const int lo = blockIdx.x-int(int64_t(hi)*(hi+1)/2);
  const int p0 = hi*Tile, q0 = lo*Tile;
  double acc[Rows][Rows] = {};
  for (int64_t f=blockIdx.y; f<naux; f+=gridDim.y) {
    const double* z = x+f*n*occ;
    for (int k=0; k<occ; k+=Depth) {
#pragma unroll
      for (int t=0; t<Tile*Depth; t+=Side*Side) {
        const int r = (threadIdx.x+t)/Depth, u = threadIdx.x%Depth;
        a[r][u] = r+p0<n && k+u<occ ? z[size_t(r+p0)*occ+k+u] : 0.;
        b[r][u] = r+q0<n && k+u<occ ? z[size_t(r+q0)*occ+k+u] : 0.;
      }
      __syncthreads();
#pragma unroll
      for (int u=0; u<Depth; ++u)
#pragma unroll
        for (int i=0; i<Rows; ++i)
#pragma unroll
          for (int j=0; j<Rows; ++j)
            acc[i][j] += a[row+i*Side][u]*b[col+j*Side][u];
      __syncthreads();
    }
  }
  // Partitions have disjoint outputs. XLA reduces them without atomics.
  double* out = y+size_t(blockIdx.y)*n*n;
#pragma unroll
  for (int i=0; i<Rows; ++i)
#pragma unroll
    for (int j=0; j<Rows; ++j) {
      const int p = p0+row+i*Side, q = q0+col+j*Side;
      if (p<n && q<n) {
        out[size_t(p)*n+q] = acc[i][j];
        if (hi!=lo) out[size_t(q)*n+p] = acc[i][j];
      }
    }
}

using Tensor = ffi::BufferR3<ffi::F64>;
ffi::Error Launch(cudaStream_t stream, Tensor x, ffi::Result<Tensor> y) {
  const auto in = x.dimensions(), out = y->dimensions();
  if (in[0]<1 || in[0]>INT32_MAX || in[1]<1 || in[1]>65535 || in[2]<1 || in[2]>in[1] ||
      out[0]<1 || out[0]>8 || out[0]>in[0] || out[1]!=in[1] || out[2]!=in[1])
    return ffi::Error::InvalidArgument("Invalid RI exchange panel shape");
  const int tiles = (in[1]+Tile-1)/Tile;
  Exchange<<<dim3(tiles*(tiles+1)/2,out[0]),Side*Side,0,stream>>>(
      x.typed_data(), y->typed_data(), in[0], in[1], in[2]);
  const auto err = cudaGetLastError();
  return err == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(err));
}
}  // namespace

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFRIExchangeCUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(GradSCFRIExchangeCUDA, Launch,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<Tensor>().Ret<Tensor>(),
    {ffi::Traits::kCmdBufferCompatible});
