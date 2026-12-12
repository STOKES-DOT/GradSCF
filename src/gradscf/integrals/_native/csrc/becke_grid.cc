// XLA FFI entry point for the CPU molecular Becke partition.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <vector>

#include "parallel.h"
#include "xla/ffi/api/ffi.h"

namespace gradscf::becke_grid {
namespace ffi = xla::ffi;
namespace {

constexpr int64_t kTileSize = 256;

struct Grid {
  const double* points;
  const double* centers;
  const double* pair_inv;
  const double* radii_adjust;
  const double* volume;
  const int32_t* owners;
  double* weights;
  int64_t ngrid;
  int64_t natom;
};

void EvaluateTiles(const Grid& grid, int64_t begin, int64_t end) {
  // Each row contains contiguous points to support vectorization.
  std::vector<double> distances(grid.natom * kTileSize);
  std::vector<double> products(distances.size());
  for (int64_t tile = begin; tile < end; ++tile) {
    const int64_t start = tile * kTileSize;
    const int64_t count = std::min(grid.ngrid - start, kTileSize);
    for (int64_t i = 0; i < grid.natom; ++i) {
      const double* center = grid.centers + 3 * i;
      double* distance = distances.data() + i * kTileSize;
      for (int64_t g = 0; g < count; ++g) {
        const double* point = grid.points + 3 * (start + g);
        const double dx = point[0] - center[0];
        const double dy = point[1] - center[1];
        const double dz = point[2] - center[2];
        const double squared = dx * dx + dy * dy + dz * dz;
        distance[g] = std::sqrt(std::max(squared, 1e-32));
      }
      std::fill_n(products.data() + i * kTileSize, count, 1.);
    }
    for (int64_t i = 0; i < grid.natom; ++i) {
      const double* di = distances.data() + i * kTileSize;
      double* pi = products.data() + i * kTileSize;
      for (int64_t j = 0; j < i; ++j) {
        const double* dj = distances.data() + j * kTileSize;
        double* pj = products.data() + j * kTileSize;
        const double inverse = grid.pair_inv[i * grid.natom + j];
        const double shift = grid.radii_adjust[i * grid.natom + j];
        // Complementary factors share an unordered pair evaluation and each
        // atom accumulates factors in ascending partner order.
        for (int64_t g = 0; g < count; ++g) {
          double s = (di[g] - dj[g]) * inverse;
          s += shift * (1. - s * s);
          s = 0.5 * (3. - s * s) * s;
          s = 0.5 * (3. - s * s) * s;
          s = 0.5 * (3. - s * s) * s;
          pi[g] *= 0.5 * (1. - s);
          pj[g] *= 0.5 * (1. + s);
        }
      }
    }

    double denominator[kTileSize] = {};
    for (int64_t i = 0; i < grid.natom; ++i) {
      const double* product = products.data() + i * kTileSize;
      for (int64_t g = 0; g < count; ++g) {
        denominator[g] += product[g];
      }
    }
    for (int64_t g = 0; g < count; ++g) {
      const int64_t p = start + g;
      const double owned = products[grid.owners[p] * kTileSize + g];
      grid.weights[p] = grid.volume[p] * owned / denominator[g];
    }
  }
}

ffi::Future BeckeGrid(ffi::ThreadPool pool, ffi::BufferR2<ffi::F64> points,
                      ffi::BufferR2<ffi::F64> centers,
                      ffi::BufferR2<ffi::F64> pair_inv,
                      ffi::BufferR2<ffi::F64> radii_adjust,
                      ffi::BufferR1<ffi::F64> volume,
                      ffi::BufferR1<ffi::S32> owners,
                      ffi::ResultBufferR1<ffi::F64> weights) {
  ffi::Promise promise;
  ffi::Future future(promise);
  const int64_t ngrid = points.dimensions()[0];
  const int64_t natom = centers.dimensions()[0];
  if (natom < 1 || points.dimensions()[1] != 3 || centers.dimensions()[1] != 3 ||
      pair_inv.dimensions()[0] != natom || pair_inv.dimensions()[1] != natom ||
      radii_adjust.dimensions()[0] != natom || radii_adjust.dimensions()[1] != natom ||
      volume.dimensions()[0] != ngrid || owners.dimensions()[0] != ngrid ||
      weights->dimensions()[0] != ngrid) {
    promise.SetError(ffi::Error::InvalidArgument("Invalid Becke grid buffer dimensions"));
    return future;
  }
  if (ngrid == 0) {
    promise.SetAvailable();
    return future;
  }

  const Grid grid{points.typed_data(), centers.typed_data(), pair_inv.typed_data(),
                  radii_adjust.typed_data(), volume.typed_data(), owners.typed_data(),
                  weights->typed_data(), ngrid, natom};
  if (std::any_of(grid.owners, grid.owners + ngrid,
                  [natom](int32_t owner) { return owner < 0 || owner >= natom; })) {
    promise.SetError(ffi::Error::InvalidArgument("Invalid Becke grid owner index"));
    return future;
  }

  try {
    const int64_t tiles = 1 + (ngrid - 1) / kTileSize;
    const int64_t pool_limit =
        std::clamp<int64_t>(pool.num_threads(), 1, std::numeric_limits<int>::max());
    const int workers = native_threads(static_cast<int>(std::min(tiles, pool_limit)));
    if (workers == 1) {
      EvaluateTiles(grid, 0, tiles);
      promise.SetAvailable();
      return future;
    }

    auto remaining = std::make_shared<std::atomic<int>>(workers);
    auto errors = std::make_shared<std::vector<std::exception_ptr>>(workers);
    const int64_t tiles_per_worker = tiles / workers;
    const int64_t extra_tiles = tiles % workers;
    for (int worker = 0; worker < workers; ++worker) {
      const int64_t begin = tiles_per_worker * worker + std::min<int64_t>(worker, extra_tiles);
      const int64_t end = begin + tiles_per_worker + (worker < extra_tiles);
      auto task = [=]() mutable {
        try {
          EvaluateTiles(grid, begin, end);
        } catch (...) {
          (*errors)[worker] = std::current_exception();
        }
        if (remaining->fetch_sub(1, std::memory_order_acq_rel) == 1) {
          try {
            for (const auto& error : *errors) {
              if (error) std::rethrow_exception(error);
            }
            promise.SetAvailable();
          } catch (const std::exception& e) {
            promise.SetError(ffi::Error::Internal(e.what()));
          }
        }
      };
      // Return a future so the calling XLA worker can go back to its pool.
      // If scheduling's allocation fails, run that task without releasing
      // the buffers while any other tasks are still active.
      try {
        pool.Schedule([task]() mutable { task(); });
      } catch (const std::bad_alloc&) {
        task();
      }
    }
  } catch (const std::exception& e) {
    promise.SetError(ffi::Error::Internal(e.what()));
  }
  return future;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) XLA_FFI_Error* GradSCFBeckeGrid(XLA_FFI_CallFrame*);
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    GradSCFBeckeGrid, BeckeGrid,
    ffi::Ffi::Bind()
        .Ctx<ffi::ThreadPool>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR2<ffi::F64>>()
        .Arg<ffi::BufferR1<ffi::F64>>()
        .Arg<ffi::BufferR1<ffi::S32>>()
        .Ret<ffi::BufferR1<ffi::F64>>());

}  // namespace gradscf::becke_grid
