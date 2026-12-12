// Typed JAX FFI for the optional LibintX-backed Cartesian geometry kernels.
#include <cstdint>
#include <exception>
#include <limits>

#include "libintx_geometry.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

ffi::Error JKGeometryCUDA(
    cudaStream_t stream, ffi::BufferR2<ffi::S32> ao, ffi::BufferR1<ffi::F64> env,
    ffi::BufferR3<ffi::F64> density, ffi::BufferR1<ffi::F64> tangent,
    ffi::Buffer<ffi::F64> vector,
    ffi::ResultBuffer<ffi::F64> output, int32_t with_j, int32_t with_k, int32_t transpose, int32_t max_l) {
  if (max_l < 0 || max_l > 4 || (with_j != 0 && with_j != 1) || (with_k != 0 && with_k != 1) ||
      !(with_j || with_k) || (transpose != 0 && transpose != 1)) {
    return ffi::Error::InvalidArgument("Invalid LibintX J/K geometry flags");
  }
  constexpr int64_t max_int = std::numeric_limits<int>::max();
  const int64_t nao = ao.dimensions()[0];
  const int64_t nenv = env.dimensions()[0];
  const int64_t nb = density.dimensions()[0];
  if (ao.dimensions()[1] != 7 || nao < 1 || nao > max_int ||
      nenv < 3 || nenv > max_int || nb < 1 || nb > max_int ||
      (tangent.element_count() != 0 && tangent.element_count() != env.element_count()) ||
      density.dimensions()[1] != nao || density.dimensions()[2] != nao) {
    return ffi::Error::InvalidArgument("Invalid LibintX AO, environment or density shape");
  }

  const int nops = with_j + with_k;
  const auto v = vector.dimensions();
  const auto out = output->dimensions();
  if (transpose) {
    if (v.size() != 5 || v[0] < 1 || v[0] > max_int || v[1] != nops ||
        v[2] != nb || v[3] != nao || v[4] != nao ||
        out.size() != 2 || out[0] != v[0] || out[1] != nenv) {
      return ffi::Error::InvalidArgument("Invalid LibintX J/K VJP cotangent or output shape");
    }
  } else if (v.size() != 1 || v[0] != nenv || out.size() != 4 || out[0] != nops ||
             out[1] != nb || out[2] != nao || out[3] != nao) {
    return ffi::Error::InvalidArgument("Invalid LibintX J/K JVP direction or output shape");
  }

  // Only shape metadata live on the host. The launch uses the XLA stream,
  // including initialization of the output. Boys table setup may throw.
  try {
    const auto status = gradscf::libintx_ffi::LaunchJKGeometry(
        stream, ao.typed_data(), env.typed_data(), density.typed_data(),
        transpose ? vector.typed_data() : nullptr, transpose ? nullptr : vector.typed_data(),
        static_cast<int>(nao), static_cast<int>(nenv), static_cast<int>(nb),
        transpose ? static_cast<int>(v[0]) : 1, max_l, with_j != 0, with_k != 0,
        output->typed_data(), tangent.element_count() ? tangent.typed_data() : nullptr);
    if (status == cudaErrorInvalidValue) {
      return ffi::Error::InvalidArgument("Invalid LibintX J/K buffers or index bounds");
    }
    if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
    return ffi::Error::Success();
  } catch (const std::exception& ex) {
    return ffi::Error::Internal(ex.what());
  } catch (...) {
    return ffi::Error::Internal("LibintX J/K geometry launch failed");
  }
}

}  // namespace

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFLibintXJKGeometryCUDA(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    GradSCFLibintXJKGeometryCUDA, JKGeometryCUDA,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::F64>>()
        .Arg<ffi::BufferR3<ffi::F64>>()
        .Arg<ffi::BufferR1<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Attr<int32_t>("with_j")
        .Attr<int32_t>("with_k")
        .Attr<int32_t>("transpose")
        .Attr<int32_t>("max_l"));
