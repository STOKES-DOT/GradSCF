#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

namespace gradscf::libintx_ffi {

// Unscreened Cartesian s/p/d/f/g Coulomb derivatives in the packed libcint basis.
// ao[nao,7] stores offsets to center, exponents and one contraction's
// coefficients in env, followed by nprim, lx, ly and lz. Density is [nb,N,N].
// VJP: cotangent[T,nops,nb,N,N], direction=nullptr, output[T,nenv].
// JVP: cotangent=nullptr, direction[nenv], ntarget=1, output[nops,nb,N,N].
// max_l is the largest shell angular momentum in ao, from 0 through 4.
// Set tangent[nenv] to differentiate the product along a fixed center
// direction. The VJP then shares this direction across all targets.
// J precedes K when both are selected. The launcher zeros the output.
cudaError_t LaunchJKGeometry(cudaStream_t stream, const int32_t* ao,
    const double* env, const double* density, const double* cotangent,
    const double* direction, int nao, int nenv, int nb, int ntarget, int max_l,
    bool with_j, bool with_k, double* output, const double* tangent=nullptr);

}  // namespace gradscf::libintx_ffi
