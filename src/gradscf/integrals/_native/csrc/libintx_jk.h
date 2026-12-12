#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace gradscf::libintx_ffi {

// Two bounds per physical shell pair, independent of AO ordering in the kernel.
cudaError_t LaunchSchwarz(cudaStream_t stream, const int32_t* ao, const double* env,
    const int32_t* offsets, const int32_t* indices, const double* coefficients,
    const double* reference, int nao, int nenv, int nshell, int nphys, int width,
    int nref, int max_l, double* bounds);

// No vector requests values. A direction or stack of cotangents selects a
// JVP or VJP. An additional fixed tangent selects a second derivative.
cudaError_t LaunchJK(cudaStream_t stream, const int32_t* ao, const int32_t* pairs,
    const double* env, const double* density, const double* bounds, int nshell,
    double cutoff, const double* tangent, const double* vector, bool transpose,
    int nao, int nenv, int nb, int ntarget, int max_l, bool with_j, bool with_k,
    double* output, double* cache, size_t bytes);

}  // namespace gradscf::libintx_ffi
