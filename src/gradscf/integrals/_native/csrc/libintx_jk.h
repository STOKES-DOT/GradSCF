#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_runtime_api.h>

namespace gradscf::libintx_ffi {

// Physical shell bounds (full, density, optional erf), before Cartesian lifting.
cudaError_t LaunchSchwarz(cudaStream_t stream, const int32_t* ao, const double* env,
    const int32_t* offsets, const int32_t* indices, const double* coefficients,
    const double* reference, int nao, int nenv, int nshell, int nphys, int width,
    int nref, int max_l, double* bounds, bool paired);

// Density pullbacks use the same physical mask as the joint J/K primal.
// The input contains nb J weights followed by nb K weights.
enum class JKMode : int32_t {
  Forward, GeometryPull, DensityPull,
  CoefficientPush, CoefficientPull, ExponentPush, ExponentPull
};

// No vector requests values. A direction or stack of cotangents selects a
// JVP or VJP. An additional fixed tangent selects a second derivative.
cudaError_t LaunchJK(cudaStream_t stream, const int32_t* ao, const int32_t* pairs,
    const double* env, const double* density, const double* bounds, int nshell,
    double cutoff, const double* tangent, const double* vector, JKMode mode,
    int nao, int nenv, int nb, int ntarget, int max_l, bool with_j, bool with_k,
    double* output, double* cache, size_t bytes, const int32_t* active_pairs,
    const int32_t* ket_limits, bool large, const double* mix, const double* lr_bounds);

// n=0 selects the auxiliary metric. Otherwise return three-center data
// in packed lower-triangle order or their orbital parameter products.
cudaError_t LaunchRI(cudaStream_t stream,const int32_t* ao,const int32_t* indices,const int32_t* order,
    const double* projection,const double* env,const double* vector,double* output,
    int ncart,int nenv,int width,int n,int m,int max_l,int derivative,int mode,int columns,
    const double* tangent,const double* operand);

// Padded Cartesian AO window. The same operands describe its coordinate
// products. In pull mode the slab is an input and the output is an ENV.
cudaError_t LaunchSlab(cudaStream_t stream, const int32_t* ao, const int32_t* pairs,
    const double* env, const int32_t* window, const double* tangent, const double* vector,
    bool pull, int n, int nenv, int max_l, const int64_t* shape,
    double* output, double* cache, size_t bytes);

}  // namespace gradscf::libintx_ffi
