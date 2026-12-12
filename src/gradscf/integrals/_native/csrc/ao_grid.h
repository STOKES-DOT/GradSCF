#ifndef GRADSCF_AO_GRID_H_
#define GRADSCF_AO_GRID_H_

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define GRADSCF_AO_INLINE __host__ __device__ __forceinline__
#else
#define GRADSCF_AO_INLINE inline
#endif

namespace gradscf::ao_grid {

struct CoordinatePowers {
  double x, x2, x3, x4;

  GRADSCF_AO_INLINE explicit CoordinatePowers(double coordinate)
      : x(coordinate), x2(x * x), x3(x2 * x), x4(x2 * x2) {}

  GRADSCF_AO_INLINE double at(int power) const {
    switch (power) {
      case 0: return 1.;
      case 1: return x;
      case 2: return x2;
      case 3: return x3;
      default: return x4;
    }
  }
};

// Each projection row is a homogeneous polynomial P of total degree l.
// Contract the radial moments once, then evaluate each output phi=P*S0,
// grad(phi)=grad(P)*S0-2*r*P*S1 and
// lap(phi)=lap(P)*S0-2*(2*l+3)*P*S1+4*|r|^2*P*S2.
template <int Deriv>
GRADSCF_AO_INLINE void EvaluateShellPoint(
    const double* point, const double* center, const double* exponents,
    const double* prefactors, const int32_t* shell, const int32_t* row_ptr,
    const int32_t* powers, const double* projection, int64_t grid_index,
    int64_t grid_count, int64_t ao_count, double* output) {
  const double dx = point[0] - center[0];
  const double dy = point[1] - center[1];
  const double dz = point[2] - center[2];
  const double radius2 = dx * dx + dy * dy + dz * dz;
  double radial = 0.;
  double alpha_radial = 0.;
  double alpha2_radial = 0.;
  for (int primitive = 0; primitive < shell[1]; ++primitive) {
    const double alpha = exponents[primitive];
    const double value = prefactors[primitive] * ::exp(-alpha * radius2);
    radial += value;
    if constexpr (Deriv >= 1) {
      alpha_radial += alpha * value;
    }
    if constexpr (Deriv == 2) {
      alpha2_radial += alpha * (alpha * value);
    }
  }
  const CoordinatePowers x(dx), y(dy), z(dz);
  double lap_radial = 0.;
  if constexpr (Deriv == 2) {
    lap_radial = 4. * radius2 * alpha2_radial - 2. * (2 * shell[0] + 3) * alpha_radial;
  }
  const int64_t component_stride = ao_count * grid_count;
  for (int ao = shell[2]; ao < shell[3]; ++ao) {
    double polynomial = 0.;
    double polynomial_x = 0., polynomial_y = 0., polynomial_z = 0.;
    double polynomial_laplacian = 0.;
    for (int term = row_ptr[ao]; term < row_ptr[ao + 1]; ++term) {
      const int px = powers[3LL * term];
      const int py = powers[3LL * term + 1];
      const int pz = powers[3LL * term + 2];
      const double coefficient = projection[term];
      const double vx = x.at(px), vy = y.at(py), vz = z.at(pz);
      polynomial += coefficient * vx * vy * vz;
      if constexpr (Deriv >= 1) {
        if (px > 0) polynomial_x += coefficient * px * x.at(px - 1) * vy * vz;
        if (py > 0) polynomial_y += coefficient * py * vx * y.at(py - 1) * vz;
        if (pz > 0) polynomial_z += coefficient * pz * vx * vy * z.at(pz - 1);
      }
      if constexpr (Deriv == 2) {
        if (px > 1) {
          polynomial_laplacian += coefficient * px * (px - 1) * x.at(px - 2) * vy * vz;
        }
        if (py > 1) {
          polynomial_laplacian += coefficient * py * (py - 1) * vx * y.at(py - 2) * vz;
        }
        if (pz > 1) {
          polynomial_laplacian += coefficient * pz * (pz - 1) * vx * vy * z.at(pz - 2);
        }
      }
    }
    double* entry = output + ao * grid_count + grid_index;
    entry[0] = polynomial * radial;
    if constexpr (Deriv >= 1) {
      const double grad_radial = -2. * polynomial * alpha_radial;
      entry[component_stride] = polynomial_x * radial + dx * grad_radial;
      entry[2 * component_stride] = polynomial_y * radial + dy * grad_radial;
      entry[3 * component_stride] = polynomial_z * radial + dz * grad_radial;
    }
    if constexpr (Deriv == 2) {
      entry[4 * component_stride] = polynomial_laplacian * radial + polynomial * lap_radial;
    }
  }
}

}  // namespace gradscf::ao_grid

#undef GRADSCF_AO_INLINE

#endif  // GRADSCF_AO_GRID_H_
