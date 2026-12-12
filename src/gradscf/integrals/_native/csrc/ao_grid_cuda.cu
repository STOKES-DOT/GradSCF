// CUDA lowering for shell-local AO quadrature with an XLA-owned stream.
#include <algorithm>
#include <cstdint>
#include <limits>

#include <cuda_runtime.h>

#include "ao_grid.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

struct GridBuffers {
  const double* coords;
  const double* centers;
  const double* exponents;
  const double* prefactors;
  const int32_t* shells;
  const int32_t* row_ptr;
  const int32_t* powers;
  const double* projection;
  double* output;
  int64_t grid_count;
  int64_t shell_count;
  int64_t primitive_width;
  int64_t ao_count;
};

template <int Deriv>
__global__ void EvaluateGrid(GridBuffers buffers) {
  // Threads in a warp serve nearby grid points of one shell. Shell metadata
  // and primitive rows are shared by those threads; each AO store is contiguous.
  const int64_t point = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (point >= buffers.grid_count) return;
  for (int64_t shell = blockIdx.y; shell < buffers.shell_count; shell += gridDim.y) {
    const int64_t primitive_start = shell * buffers.primitive_width;
    gradscf::ao_grid::EvaluateShellPoint<Deriv>(
        buffers.coords + 3 * point, buffers.centers + 3 * shell,
        buffers.exponents + primitive_start, buffers.prefactors + primitive_start,
        buffers.shells + 4 * shell, buffers.row_ptr, buffers.powers, buffers.projection,
        point, buffers.grid_count, buffers.ao_count, buffers.output);
  }
}

ffi::Error AOGridCUDA(
    cudaStream_t stream, ffi::BufferR2<ffi::F64> coords,
    ffi::BufferR2<ffi::F64> centers, ffi::BufferR2<ffi::F64> exponents,
    ffi::BufferR2<ffi::F64> prefactors, ffi::BufferR2<ffi::S32> shells,
    ffi::BufferR1<ffi::S32> row_ptr, ffi::BufferR2<ffi::S32> powers,
    ffi::BufferR1<ffi::F64> projection, ffi::ResultBufferR3<ffi::F64> output,
    int64_t deriv) {
  if (deriv < 0 || deriv > 2) {
    return ffi::Error::InvalidArgument("AO grid supports derivative orders 0, 1 and 2");
  }
  const int64_t grid_count = coords.dimensions()[0];
  const int64_t shell_count = centers.dimensions()[0];
  const int64_t primitive_width = exponents.dimensions()[1];
  const int64_t ao_count = output->dimensions()[1];
  const int64_t components[] = {1, 4, 5};
  if (coords.dimensions()[1] != 3 || centers.dimensions()[1] != 3 ||
      exponents.dimensions()[0] != shell_count ||
      prefactors.dimensions()[0] != shell_count ||
      prefactors.dimensions()[1] != primitive_width ||
      shells.dimensions()[0] != shell_count || shells.dimensions()[1] != 4 ||
      row_ptr.dimensions()[0] != ao_count + 1 || powers.dimensions()[1] != 3 ||
      projection.dimensions()[0] != powers.dimensions()[0] ||
      output->dimensions()[0] != components[deriv] ||
      output->dimensions()[2] != grid_count) {
    return ffi::Error::InvalidArgument("Inconsistent CUDA AO grid buffer shapes");
  }
  if (grid_count == 0 || ao_count == 0) return ffi::Error::Success();
  if (shell_count == 0 || primitive_width == 0) {
    return ffi::Error::InvalidArgument("Nonempty CUDA AO grid requires contracted shells");
  }

  constexpr int threads = 128;
  const int64_t tiles = 1 + (grid_count - 1) / threads;
  if (tiles > std::numeric_limits<int32_t>::max()) {
    return ffi::Error::InvalidArgument("CUDA AO grid block is too large");
  }
  const dim3 blocks(static_cast<unsigned int>(tiles),
                    static_cast<unsigned int>(std::min<int64_t>(shell_count, 65535)));
  const GridBuffers buffers{
      coords.typed_data(), centers.typed_data(), exponents.typed_data(),
      prefactors.typed_data(), shells.typed_data(), row_ptr.typed_data(),
      powers.typed_data(), projection.typed_data(), output->typed_data(),
      grid_count, shell_count, primitive_width, ao_count};

  switch (deriv) {
    case 0: EvaluateGrid<0><<<blocks, threads, 0, stream>>>(buffers); break;
    case 1: EvaluateGrid<1><<<blocks, threads, 0, stream>>>(buffers); break;
    case 2: EvaluateGrid<2><<<blocks, threads, 0, stream>>>(buffers); break;
  }
  const cudaError_t error = cudaGetLastError();
  return error == cudaSuccess ? ffi::Error::Success()
                              : ffi::Error::Internal(cudaGetErrorString(error));
}

}  // namespace

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFAOGridCUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    GradSCFAOGridCUDA, AOGridCUDA,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::F64>>()
        .Ret<ffi::BufferR3<ffi::F64>>()
        .Attr<int64_t>("deriv"),
    {ffi::Traits::kCmdBufferCompatible});
