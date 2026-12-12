// CUDA lowering of molecular Becke weights on the XLA-owned stream.
#include <cstdint>
#include <limits>

#include <cuda_runtime.h>
#include <math_constants.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kWarpSize = 32;
constexpr unsigned int kFullWarp = 0xffffffffu;
constexpr int kWarpsPerBlock = 4;
constexpr int kCacheAtomLimit = 1024;  // At most 32 KiB shared memory per block.

struct BeckeBuffers {
  const double* points;
  const double* centers;
  const double* pair_inv;
  const double* radii_adjust;
  const double* volumes;
  const int32_t* owners;
  double* weights;
  int64_t ngrid;
  int64_t natm;
};

__device__ __forceinline__ double Distance(double x, double y, double z,
                                           const double* center) {
  const double dx = x - center[0];
  const double dy = y - center[1];
  const double dz = z - center[2];
  return sqrt(fmax(dx * dx + dy * dy + dz * dz, 1.e-32));
}

__device__ __forceinline__ double BeckeFactor(double distance_difference,
                                              double pair_inv, double adjust) {
  double g = distance_difference * pair_inv;
  g += adjust * (1.0 - g * g);
  for (int repeat = 0; repeat < 3; ++repeat) {
    g = 0.5 * (3.0 - g * g) * g;
  }
  return 0.5 * (1.0 - g);
}

template <bool CacheDistances>
__global__ void PartitionWeights(BeckeBuffers buffers) {
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  const int64_t point = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp;
  if (point >= buffers.ngrid) return;

  const int owner = buffers.owners[point];
  if (owner < 0 || owner >= buffers.natm) {
    if (lane == 0) buffers.weights[point] = CUDART_NAN;
    return;
  }

  const double x = buffers.points[3 * point];
  const double y = buffers.points[3 * point + 1];
  const double z = buffers.points[3 * point + 2];
  extern __shared__ double shared_distances[];
  double* distances = nullptr;
  if constexpr (CacheDistances) {
    distances = shared_distances + warp * buffers.natm;
    for (int64_t i = lane; i < buffers.natm; i += kWarpSize) {
      distances[i] = Distance(x, y, z, buffers.centers + 3 * i);
    }
    __syncwarp(kFullWarp);
  }

  double lane_sum = 0.0;
  double owner_product = 0.0;
  // Each lane accumulates its own candidate atoms, in ascending pair order.
  for (int64_t i = lane; i < buffers.natm; i += kWarpSize) {
    const double di =
        CacheDistances ? distances[i] : Distance(x, y, z, buffers.centers + 3 * i);
    double product = 1.0;
    for (int64_t j = 0; j < buffers.natm; ++j) {
      if (j == i) continue;
      const double dj =
          CacheDistances ? distances[j] : Distance(x, y, z, buffers.centers + 3 * j);
      // The FFI requests column-major pair matrices so warp lanes read each
      // fixed j across their candidate atoms i contiguously.
      const int64_t pair = j * buffers.natm + i;
      product *= BeckeFactor(di - dj, buffers.pair_inv[pair],
                             buffers.radii_adjust[pair]);
      // A zero product stays zero under the remaining finite factors.
      if (product == 0.0) break;
    }
    lane_sum += product;
    if (i == owner) owner_product = product;
  }

  owner_product = __shfl_sync(kFullWarp, owner_product, owner % kWarpSize);
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    lane_sum += __shfl_down_sync(kFullWarp, lane_sum, offset);
  }
  if (lane == 0) {
    buffers.weights[point] = buffers.volumes[point] * owner_product / lane_sum;
  }
}

ffi::Error BeckeGridCUDA(cudaStream_t stream, ffi::BufferR2<ffi::F64> points,
                         ffi::BufferR2<ffi::F64> centers,
                         ffi::BufferR2<ffi::F64> pair_inv,
                         ffi::BufferR2<ffi::F64> radii_adjust,
                         ffi::BufferR1<ffi::F64> volumes,
                         ffi::BufferR1<ffi::S32> owners,
                         ffi::ResultBufferR1<ffi::F64> weights) {
  const int64_t ngrid = points.dimensions()[0];
  const int64_t natm = centers.dimensions()[0];
  if (points.dimensions()[1] != 3 || centers.dimensions()[1] != 3 ||
      pair_inv.dimensions()[0] != natm || pair_inv.dimensions()[1] != natm ||
      radii_adjust.dimensions()[0] != natm || radii_adjust.dimensions()[1] != natm ||
      volumes.dimensions()[0] != ngrid || owners.dimensions()[0] != ngrid ||
      weights->dimensions()[0] != ngrid) {
    return ffi::Error::InvalidArgument("Inconsistent CUDA Becke grid buffer shapes");
  }
  if (ngrid == 0) return ffi::Error::Success();
  if (natm == 0 || natm > std::numeric_limits<int32_t>::max()) {
    return ffi::Error::InvalidArgument("Invalid CUDA Becke center count");
  }
  const int64_t block_count = 1 + (ngrid - 1) / kWarpsPerBlock;
  if (block_count > std::numeric_limits<int32_t>::max()) {
    return ffi::Error::InvalidArgument("CUDA Becke grid is too large");
  }

  const unsigned int blocks = static_cast<unsigned int>(block_count);
  constexpr int threads = kWarpsPerBlock * kWarpSize;
  const BeckeBuffers buffers{points.typed_data(), centers.typed_data(),
                             pair_inv.typed_data(), radii_adjust.typed_data(),
                             volumes.typed_data(), owners.typed_data(),
                             weights->typed_data(), ngrid, natm};
  if (natm <= kCacheAtomLimit) {
    const size_t shared_bytes = kWarpsPerBlock * natm * sizeof(double);
    PartitionWeights<true><<<blocks, threads, shared_bytes, stream>>>(buffers);
  } else {
    PartitionWeights<false><<<blocks, threads, 0, stream>>>(buffers);
  }
  const cudaError_t error = cudaGetLastError();
  return error == cudaSuccess ? ffi::Error::Success()
                              : ffi::Error::Internal(cudaGetErrorString(error));
}

}  // namespace

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFBeckeGridCUDA(
    XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    GradSCFBeckeGridCUDA, BeckeGridCUDA,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR1<ffi::F64>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Ret<ffi::BufferR1<ffi::F64>>(),
    {ffi::Traits::kCmdBufferCompatible});
