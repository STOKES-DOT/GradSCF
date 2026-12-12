// XLA FFI entry point for the CPU AO quadrature kernel.
#include <cstdint>

#include "ao_grid.h"
#include "xla/ffi/api/ffi.h"

namespace gradscf::ao_grid {
namespace ffi = xla::ffi;
namespace {

template <int Deriv>
void EvaluateGrid(const double* coords, const double* centers,
                  const double* exponents, const double* prefactors,
                  const int32_t* shells, const int32_t* row_ptr,
                  const int32_t* powers, const double* projection,
                  int64_t nshell, int64_t nprim_max, int64_t ngrids,
                  int64_t nao, double* output) {
  for (int64_t shell = 0; shell < nshell; ++shell) {
    for (int64_t grid = 0; grid < ngrids; ++grid) {
      EvaluateShellPoint<Deriv>(
          coords + 3 * grid, centers + 3 * shell,
          exponents + nprim_max * shell, prefactors + nprim_max * shell,
          shells + 4 * shell, row_ptr, powers, projection,
          grid, ngrids, nao, output);
    }
  }
}

ffi::Error AOGrid(ffi::BufferR2<ffi::F64> coords,
                  ffi::BufferR2<ffi::F64> centers,
                  ffi::BufferR2<ffi::F64> exponents,
                  ffi::BufferR2<ffi::F64> prefactors,
                  ffi::BufferR2<ffi::S32> shells,
                  ffi::BufferR1<ffi::S32> row_ptr,
                  ffi::BufferR2<ffi::S32> powers,
                  ffi::BufferR1<ffi::F64> projection,
                  ffi::ResultBufferR3<ffi::F64> result, int64_t deriv) {
  if (deriv < 0 || deriv > 2) {
    return ffi::Error::InvalidArgument("AO grid derivative order must be 0, 1, or 2");
  }
  const int64_t ncomponents = deriv == 0 ? 1 : (deriv == 1 ? 4 : 5);
  const int64_t ngrids = coords.dimensions()[0];
  const int64_t nshell = centers.dimensions()[0];
  const int64_t nprim_max = exponents.dimensions()[1];
  const int64_t nao = result->dimensions()[1];
  const int64_t nnz = projection.dimensions()[0];
  if (coords.dimensions()[1] != 3 || centers.dimensions()[1] != 3 ||
      exponents.dimensions()[0] != nshell ||
      prefactors.dimensions()[0] != nshell ||
      prefactors.dimensions()[1] != nprim_max ||
      shells.dimensions()[0] != nshell || shells.dimensions()[1] != 4 ||
      row_ptr.dimensions()[0] != nao + 1 || powers.dimensions()[0] != nnz ||
      powers.dimensions()[1] != 3 || result->dimensions()[0] != ncomponents ||
      result->dimensions()[2] != ngrids) {
    return ffi::Error::InvalidArgument("Invalid AO grid buffer dimensions");
  }

  const auto* shell_data = shells.typed_data();
  const auto* rows = row_ptr.typed_data();
  const auto* angulars = powers.typed_data();
  if (rows[0] != 0 || rows[nao] != nnz) {
    return ffi::Error::InvalidArgument("Invalid AO grid projection offsets");
  }
  int64_t start = 0;
  for (int64_t shell = 0; shell < nshell; ++shell) {
    const int32_t* info = shell_data + 4 * shell;
    const auto l = info[0];
    const int64_t end = info[3];
    if (l < 0 || l > 4 || info[1] <= 0 || info[1] > nprim_max ||
        info[2] != start || end <= start || end > nao) {
      return ffi::Error::InvalidArgument("Invalid AO grid shell metadata");
    }
    for (int64_t ao = start; ao < end; ++ao) {
      if (rows[ao + 1] < rows[ao] || rows[ao + 1] > nnz) {
        return ffi::Error::InvalidArgument("Invalid AO grid projection row");
      }
      for (int64_t term = rows[ao]; term < rows[ao + 1]; ++term) {
        const auto* xyz = angulars + 3 * term;
        if (xyz[0] < 0 || xyz[0] > l || xyz[1] < 0 || xyz[1] > l ||
            xyz[2] < 0 || xyz[2] > l || xyz[0] + xyz[1] + xyz[2] != l) {
          return ffi::Error::InvalidArgument("Invalid AO grid angular powers");
        }
      }
    }
    start = end;
  }
  if (start != nao) {
    return ffi::Error::InvalidArgument("AO grid shells do not cover all output columns");
  }

  using Evaluator = decltype(&EvaluateGrid<0>);
  constexpr Evaluator evaluations[] = {EvaluateGrid<0>, EvaluateGrid<1>, EvaluateGrid<2>};
  evaluations[deriv](coords.typed_data(), centers.typed_data(),
                     exponents.typed_data(), prefactors.typed_data(),
                     shell_data, rows, angulars, projection.typed_data(),
                     nshell, nprim_max, ngrids, nao, result->typed_data());
  return ffi::Error::Success();
}

}  // namespace

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFAOGrid(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    GradSCFAOGrid, AOGrid,
    ffi::Ffi::Bind()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Arg<ffi::BufferR2<ffi::S32>>()
        .Arg<ffi::BufferR1<ffi::F64>>()
        .Ret<ffi::BufferR3<ffi::F64>>()
        .Attr<int64_t>("deriv"));

}  // namespace gradscf::ao_grid
