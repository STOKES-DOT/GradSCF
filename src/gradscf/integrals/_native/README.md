# Private libcint build and FFI

This directory builds the private CPU library for the public Gaussian
interface, `libcint`, and the CPU/CUDA molecular grid evaluators with JAX
typed FFI entry points. Runtime evaluation does
not import PySCF/gpu4pyscf Python or load their `libcgto` libraries.

The Gaussian kernels are pinned to libcint v6.1.3. An ERI filling-driver
extension in `vendor/libcint/extensions/eri` is pinned to PySCF v2.13.0. Scalar ECP additionally uses the distinct
PySCF v2.9.0 C subset in `vendor/libcint/extensions/ecp`; it remains necessary for the ECP
Hamiltonian and is not a duplicate Gaussian runtime. Versions, source paths,
commit/blob IDs where available, file hashes and licenses are recorded in
`vendor/manifest.json` and the corresponding vendor directories. Vendor bytes
remain unmodified; adaptations belong in `patches/`.

## Directory layout

- `__init__.py`, `build.py`: private library loading and offline build CLI.
- `csrc/ffi.cc`: GradSCF C++ value FFI adapter.
- `csrc/ao_grid.cc`, `csrc/ao_grid_cuda.cu`, `csrc/ao_grid.h`: molecular AO grid collocation.
- `csrc/becke_grid.cc`, `csrc/becke_grid_cuda.cu`: Becke quadrature weight partitioning.
- `csrc/geometry.cc`: streaming analytic coordinate JVP/VJP drivers.
- `csrc/libintx_eri.cuh`, `csrc/libintx_quartets.cuh`: CUDA integral recurrence and traversal.
- `csrc/libintx_jk.cu`: J/K screening and contraction.
- `csrc/geometry_hessian.cc`: analytic bilinear coordinate Hessian products and adjoints.
- `csrc/geometry_contraction.h`: shared second-coordinate contraction and nuclear-center terms.
- `csrc/geometry_higher.cc`: Cartesian cubic/quartic products by exact Gaussian center recurrence.
- `csrc/coefficients.cc`: shell-local coefficient JVP/VJP and coefficient Hessian products.
- `csrc/exponents.cc`: analytic Gaussian-exponent JVP/VJP through Cartesian angular raising.
- `csrc/eri_basis.cc`: full-s1 four-leg coefficient first/second products and exponent first products.
- `csrc/eri_symmetry.h`: streaming canonical shell-orbit metadata for selected four-center products.
- `csrc/packed_eri.cc`, `csrc/density_fitting.cc`: compact ERI and auxiliary 2c/3c values.
- `csrc/direct_jk*.cc`, `csrc/packed_jk.cc`: shell-direct and packed density actions.
- `csrc/ecp.cc`, `vendor/libcint/extensions/ecp/`: the separate scalar ECP adapter and required C sources.
- `csrc/tables.h`: shared table validation and owned libcint buffers.
- `csrc/parallel.h`: bounded shell workers and parameter-gradient reduction.
- `vendor/`: pinned, unmodified upstream C sources, licenses and checksums.
- `include/`, `exports.*`, `CMakeLists.txt`: build configuration and ABI exports.
- `patches/`: documentation of upstream adaptations.
- `build/`, `lib/`: generated build products outside version control.

Source distributions include the pinned native sources. A source install
builds a platform wheel with the private shared library. Editable installs
place the generated library in `lib/` within the checkout. Isolated builds use
the XLA FFI headers of the minimum `jaxlib` pinned in `pyproject.toml` for
the active Python version. Linux builds need an
LP64 BLAS development library, and the installed library needs its BLAS
runtime. macOS builds use Accelerate.

## Manual rebuild

From the repository root, with JAX, CMake >= 3.20 and a C99/C++17 compiler already
installed:

```sh
PYTHONPATH=src python -m gradscf.integrals._native.build
PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m pytest -q tests/integrals/test_native_values.py
```

CPU builds verify every pinned vendor file before invoking CMake.
Native compilation downloads nothing. By default CMake uses a clean temporary
build directory. Pass `--build-dir` to retain build products, using a separate
directory for each compiler and architecture set. The private library goes
into `src/gradscf/integrals/_native/lib/`. An installed editable package does not need `PYTHONPATH`.
Rebuild against the installed JAX headers after changing JAX versions.
Linux and macOS are supported build targets. `--jobs` defaults to 2 for
compilation only. Integral
evaluation is serial by default and does not modify process-wide threading settings.

## CUDA molecular grids

For normal installations use the separate `gradscf-cuda` plugin. Developers
can still build a single CPU+CUDA library from a checkout on Linux. This
command builds grids and electronic integrals for V100 with CUDA 12.

```sh
PYTHONPATH=src python -m gradscf.integrals._native.build --cuda --cuda-architectures 70
PYTHONPATH=src JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 python -m pytest -q tests/test_native_grid_ao.py
```

Standard molecular SCF grids select the AO evaluator at JAX lowering time.
The CPU and CUDA implementations share contracted radial moments and sparse
angular polynomials for Cartesian or real spherical s–g shells. The CUDA
evaluator reads and writes JAX device buffers on the XLA stream. JAX evaluates
the same shell formulas on platforms without a matching native evaluator or
for non-FP64 inputs. The custom JVP differentiates the shell formulas with
respect to grid points, shell centers, primitive exponents, and coefficients.
JAX supplies the transposed and higher-order derivatives.

The same build includes the CUDA Becke weight partition. The CPU
partition processes point tiles and writes the normalized weight for each
point's owner. Set `GRADSCF_NATIVE_THREADS=4` to let up to four XLA CPU
workers process disjoint tiles. Each worker reuses tile-local distances
and products. Both native partitions evaluate every atom pair.

## Molecular device selection

See [the execution and storage API](../../../../API.md#molecular-execution-and-storage).
The low-level `integral_device` policy is static PyTree metadata. `auto`
retains the established lowering choices. `cpu` permits an explicit host
bridge for a GPU consumer. `gpu` rejects unavailable routes instead of
executing the host branch. The policy is carried by direct providers and
auxiliary plans, including their derivative and supported AO-to-MO routes.

In strict molecular SCF, `backends/native/one_electron.py` evaluates
overlap, kinetic, point-nucleus attraction and dipole matrices on device.
The kernel works on triangular primitive pairs, batches nuclei, and uses
Hermite moments with FP64 Boys functions. It descends from a positive
series at small arguments and uses upward recursion in the upper tail.
The Boys JVP uses the next order. Recomputing the pair tiles under AD
bounds the saved recurrence data. The kernel reuses the existing normalized
basis representation and the Cartesian-to-real-spherical transformation
through g. The CPU FFI described below remains the default for the raw
operator API.

The storage design draws on the distinction between resident and staged
three-center factors in [GPU4PySCF DF](https://github.com/pyscf/gpu4pyscf/blob/9cb9973888d5316653806d6926cc83067490a7ea/gpu4pyscf/df/df.py#L188-L285)
and the grouped work buffers of [LibintX's J engine](https://github.com/ValeevGroup/libintx/blob/dd5bb8b9536c913afea3260a1ef68dae4ce1dc0e/src/libintx/gpu/jengine/md/jengine.cc#L306-L391).
GradSCF uses JAX tile reductions and synchronous host-panel reads. Those
references add no runtime dependencies. The native build still uses the
pinned LibintX revision below.

## One-electron geometry pullbacks

For overlap, kinetic energy, nuclear attraction, dipole and Rinv,
`jax.vmap(pull)(weights)` contracts up to eight independent cotangents
per traversal when geometry and any fixed Hessian direction are shared.
Larger batches are tiled. Each worker accumulates one coordinate vector
per target. Set `GRADSCF_NATIVE_THREADS` to parallelize the outer shells
on the CPU. A CUDA program transfers each group through the host bridge.

For point nuclei the derivative of each Rinv term contributes opposite
signs to its nuclear position and AO center. The first derivative reuses
that term for both contributions. Independent floating centers and
explicit dipole and Rinv origins retain their own derivatives. Rebuild
the native library to use the additional leading cotangent dimension.

## CUDA direct J/K

The self-contained CUDA build uses GradSCF's FP64 Boys seeds with the
existing Hermite recurrence, directional derivatives and direct contractions.
At zero the moments are analytic. For positive arguments the upward path
starts at F0 from erf, while the downward path starts at order m with the
48-term positive Kummer series for T <= m+1. Geometric Hessian products
require at most order 18. The legacy FFI names remain unchanged.

To use upstream Boys interpolation tables instead, supply a local
[LibintX 098ffa5 source tree](https://github.com/ValeevGroup/libintx/tree/098ffa5e5df425ae78e4ed1302e3b4ec2735fe45)
including its headers. This optional backend requires a CUDA C++20 host
toolchain and retains the upstream license and source checks. The CPU
build has no LibintX dependency.

```sh
PYTHONPATH=src python -m gradscf.integrals._native.build --cuda --cuda-architectures 70 --libintx-source "$LIBINTX_SOURCE"
PYTHONPATH=src JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=1 python -m pytest -q tests/integrals/test_libintx_geometry_gpu.py
```

Restart Python after rebuilding. On a CUDA device this enables direct
Coulomb and exchange values, density response, and first and second
geometry products for Cartesian and real spherical s–g shells. The existing
`plan.get_jk` and SCF interfaces select the kernels. A build exporting
`GradSCFLibintXJKRangeCUDA` also accepts the fixed positive range parameter
of `erf(omega*r12)/r12`. At each primitive quartet the Boys transformation
uses `tau = omega / sqrt(omega**2 + rho)`, a prefactor `tau` and an effective
exponent `rho * tau**2`. The same transformation applies to Schwarz bounds
and center derivatives. The zero sentinel retains the ordinary Coulomb operator.
There is no omega derivative. Automatic placement on an older v4 library
uses CPU for positive omega. Strict mode rejects that combination. Rebuild
the CUDA library and restart Python to enable the new capability.

The optional `GradSCFLibintXJKBasisCUDA` symbol adds first derivatives on
the same direct traversal. For coefficients the kernel omits the
differentiated factor, so derivatives at zero coefficients are retained.
For an exponent the negative squared distance raises one Cartesian leg
by two powers on each axis, preserving the unraised AO scale. JAX also
differentiates the radial normalization. The gggg products require Boys
orders through 18. The contraction uses the original physical screening
mask. Dense ERIs and mixed basis/geometry derivatives remain separate.
GPU atomic sums can differ in the last few bits.

The device recurrence in `libintx_eri.cuh` is independent of the
contraction. `libintx_quartets.cuh` prepares pair expansions and streams
unscaled canonical quartets to the consumer supplied to `launch_quartets`.
The consumer selects quartets with `keep`, reports invalid inputs and
reduces values or gradients. It owns the symmetry weights and must honor
the lane mask during warp reductions. `libintx_jk.cu` provides the
J/K consumer. The Python and CUDA v4 calling conventions are unchanged.

Each unordered AO pair appears once in the schedule. The optional
`GradSCFLibintXJKRSHCUDA` extension adds a screened schedule with an
exclusive ket limit per bra. Stable sorting by the binary exponent of
the Schwarz bound preserves angular classes inside each bucket. A suffix
maximum and an FP64 product test skip tiles that cannot pass the cutoff.
Bounds and the final quartet test use the physical AO representation.
Legacy libraries retain the class-first schedule.

Above 5,000 physical AOs, a library exporting `GradSCFLibintXJKLargeCUDA`
builds the triangular pair indices on the GPU from one row per Cartesian
AO. Sparse shell maps embed densities and project J/K without dense
change-of-basis matrices in this operator. Each CUDA block visits a stripe
of a bra row up to its last possible ket, and uncached bras can reuse
cached kets. With no screening the stripes cover the full lower triangle.
The optimized schedule still has quadratic device storage and can require
quartic work for dense problems.

Version 2 of the large kernel computes both Schwarz diagonals and the
shared density norm in one pass for fused range-separated J/K. Each
diagonal retains its own FP64 cutoff test. An entire shell product may
be skipped when even its least localized Gaussian pair has a zero
FP64 exponential prefactor. Neither the orbital space nor the requested
screening tolerance changes. Rebuild the extension and restart Python
to enable this path. Earlier libraries continue to use their own kernels.

Only topology persists across calls. Each call can reuse the Gaussian
product centers, exponent sums, weights and Hermite coefficients of its
primitive pairs across quartets. Geometry products also store the required
derivatives for the current direction. XLA owns the temporary table, capped
at 256 MiB per call. The screened schedule assigns offsets after compaction
and caches only whole primitive-pair expansions. Quartets outside that
prefix use the same GPU recurrence on demand. Unscreened calls retain
the all-or-none allocation.

For strict GPU direct SCF with both full-range and long-range exchange,
the new target evaluates J and the weighted K in one traversal. The two
interaction bounds select a conservative union of pairs. The full J/K
and long-range K quartet masks are still tested independently. The kernel
shares Hermite expansions and angular polynomials, with separate radial
integrals. Density JVPs and transposes use the joint kernel. Geometry and
radial parameter responses reuse their individual analytic operators at
fixed range and fixed screening decisions. Older range-aware builds run
the two original GPU contractions.

For a joint density pullback the private primitive accepts two blocks
of weights, one for J and one for K. The CUDA kernel accumulates
`J(A) + K(B)` into one output per density in a single traversal of the
joint primal mask. Only Coulomb contributions exploit matrix symmetry.
Exchange supports nonsymmetric densities and weights. Outer derivatives
reuse the ordinary J/K response rules with explicit physical operands.

A positive `screening_threshold` retains a shell quartet when the product
of its Schwarz bounds reaches the threshold. With `screen_density`, the
same local contribution test as libcint also applies. An absent reference
disables this second test. An explicit zero reference screens every quartet.
JVPs and VJPs use the primal selection away from its discontinuities.
A batch of up to eight independent cotangents can reuse each selected
integral block. Larger batches are tiled. The pair schedule and screening
tables require quadratic storage. There is no four-index ERI buffer.

## Occupied RI exchange

`csrc/ri_exchange.cu` consumes a real projected panel X in auxiliary, AO,
occupied-orbital order. Each thread block accumulates a 32-by-32 tile of
the lower triangle of the Gram matrix. It mirrors off-diagonal tiles and
writes separate results for at most eight partitions. The JAX caller sums
these contributions. It bounds the extra output by the difference between
the full-density and occupied-projection workspaces. The custom JVP is
the sum of the cross product and its transpose. Density-based physical
response and inconsistent-orbital checks retain their existing semantics.
The routine is optional for ABI v1 and requires no new link dependency.

## CUDA auxiliary RI

The [CUDA build](#cuda-direct-jk) exports `gradscf_libintx_ri_cuda_v1`.
GradSCF's `csrc/libintx_ri.cu` uses the common Hermite recurrence and
the selected Boys evaluator for ordinary and long-range Coulomb integrals in FP64. A single
auxiliary Gaussian is expanded against the constant function with no
extra s normalization. The two-center metric is symmetric. Three-center
values have shape `(naux, nao * (nao + 1) // 2)` with the lower triangle
in libcint order and a full-weight diagonal. Sorting work by contraction
length leaves that order unchanged.

Both orbital and auxiliary bases support Cartesian and real spherical
s through g shells, including multiple contractions. The CUDA call
accepts up to 65535 Cartesian functions in its combined table. Automatic
ordinary Coulomb plans can use the CPU for unsupported tables. Only shell
maps and schedules can be reused across geometries.

`integrals.make_auxiliary_plan(orbital, auxiliary, omega=0.33)` binds
`erf(omega*r12)/r12` to **both** the metric and the packed three-center
vertices. The static range in inverse Bohr participates in the metric cache
signature. With the default `omega=0.`, both use ordinary Coulomb. Positive
omega requires a rebuilt CPU library exporting `GradSCFRIRange` for host
work and a CUDA extension exporting `GradSCFLibintXRIRangeCUDA` for device
work. The J/K capability alone cannot certify RI support. Select
`integral_device="cpu"` explicitly to run the integrals on a CPU in a GPU job.

`plan.evaluate` returns values. For fixed geometry and auxiliary parameters,
compute `metric = plan.metric_factor(p, aux)` once, then differentiate
`plan.factors(p, aux, metric_factor=metric)` with respect to the orbital
basis. The three-center products support coefficient JVPs, VJPs and
Hessian actions, and first-order exponent JVPs and VJPs. Auxiliary
primitive parameters and higher exponent products remain unsupported.
For ordinary Coulomb, the default fixed-geometry path selects the metric rank and computes its
Cholesky or spectral factor on the host. Strict GPU uses the full-rank
device Cholesky contract below. The ordinary CUDA path whitens packed three-center values on
device. [Streamed GW](../../gw/README.md#streamed-native-ri) projects
each raw block first.

Positive `omega` uses a symmetric inverse square root of the auxiliary
metric on the subspace with eigenvalues above `lindep` on both CPU and
GPU. The output keeps its auxiliary row count. The retained numerical
rank can be smaller. The tangent rule includes rotations between
retained and discarded subspaces and solves the inverse-square-root
response without individual eigenvector derivatives. An ambiguous
cutoff invalidates the derivative. The range is a fixed parameter.

## RI coordinate products

`plan.evaluate_geometry(p, aux)` treats orbital and auxiliary centers as
independent coordinates in Bohr. Bind both sets of centers to the nuclear
positions in the caller for molecular derivatives. The molecular SCF input
builders do this when tracing an explicit auxiliary fit. Fixed basis
exponents and contraction coefficients are required.

For ordinary Coulomb, `plan.geometry_factors(p, aux, lindep=1e-12)` computes `V = L @ L.T`
and solves `L @ factors = three` with JAX. Both `V` and `three` respond
to center displacements. Every squared Cholesky pivot must exceed
`lindep`. A failed rank check raises a value error in eager execution
and produces NaNs under JIT. The fixed-geometry cache retains its host
rank reduction and rejects differentiated coordinates.

The CPU driver contracts libcint derivatives with displacements or
cotangents shell by shell. Relative coordinates account for the auxiliary
center by translation invariance. CUDA uses the same Hermite gradient and
directional derivative as direct J/K, with one constant leg per auxiliary
Gaussian. Both implementations provide JVPs, VJPs and Hessian products
without storing an integral-coordinate Jacobian. Third derivatives and
mixed basis and geometry derivatives are unsupported. Rebuild the native
library before using these products.

### Projected 3c response

For `plan.geometry_mo_factors`, a single half transform has the form
`H = B C` with a symmetric AO matrix B for each auxiliary row.
CUDA evaluates `dH = dB C + B dC` in one pass when centers and the
projected MO coefficients both move. A second direction also contributes
the two cross terms. The joint derivative uses a concatenated direction
or cotangent for the packed environment and the MO coefficient matrix.
No full 3c AO cotangent is needed. The separate CPU driver contracts
libcint derivatives directly with MO weights and composes the joint
response with the existing coefficient products.

On the CUDA projected geometry target, derivative codes 3 and 4
use one and two center directions. The transpose flag selects
forward (0), MO adjoint (1) or center adjoint (2). Codes 5 and 6
take joint directions and select forward (0) or joint adjoint (2).
The projected response requires rebuilding the native library and
restarting Python. The ordinary fixed-basis projection and raw 2c/3c
interfaces retain their previous calling conventions.

## CUDA ERI slabs for MO blocks

The same optional build exports `gradscf_libintx_slab_cuda_v1`.
`csrc/libintx_slab.cu` consumes the shared canonical quartet traversal
for padded Cartesian windows, with all distinct AO permutations and
their coordinate pullbacks. See [AO-to-MO transformations](../../ao2mo/README.md)
for the spherical projection, memory limits and selection conditions.
The CPU s1 driver writes directly into exact-size or leading-padded
buffers and repacks when an inner-axis stride changes.

## Parameter VJP threading and reuse

The optimized implementation is the sole maintained libcint path. A thread count
of 1 uses the same workspace reuse and derivative kernels as parallel execution;
it is not a legacy backend. Rebuild this library when updating the native sources.

Set `GRADSCF_NATIVE_THREADS=4` before execution to parallelize coefficient VJP,
coefficient Hessian-VJP, and exponent VJP. Full/window four-center basis JVPs
also use this setting. The default is 1; workers are capped by the independent
outer-pair count for these four-center products and by the orbital-shell count
for existing one-/three-center parameter reductions. Other kernels retain
their existing execution paths. `OMP_NUM_THREADS` is not inherited.
Use `MKL_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` to avoid nested BLAS workers.
The limit applies **per FFI call**, not to all concurrent JAX calls combined;
budget for callback concurrency when choosing it within a Slurm allocation.

Workers own independent mutable BAS/ENV tables and shell buffers. They reduce
small parameter vectors in fixed worker order; no primitive ERI or integral
Jacobian is cached. Changing thread count can change floating-point summation
order. Within each call, one-/three-center and four-center derivative products reuse
libcint scratch sizes by actual kernel identity and all participating shell
shapes, including raised/identity shadow contractions. At most 4096 entries are
retained per driver. Exponent products also reuse angular-raising maps and
spherical scratch. These caches do not survive a call or retain numerical
integrals or stale basis parameters.

Four-center products enumerate physical shell-pair orbits with O(nshell²)
metadata, including orbits intersecting non-symmetric selected rectangles.
Coefficient products retain all four first-order or twelve ordered second-order
leg occurrences before emitting a complete tensor block. Adjoint products pool
all admitted symmetry-related cotangents before the local primitive reduction.
Coordinate kernels carry derivative-leg/component labels through permutations;
their fixed-leg kernels are not assumed to have full eightfold symmetry.
Repeated shell emissions are deduplicated separately from physical derivative
multiplicities. Packed geometry and direct J/K keep their own output/reduction
ownership; no full tensor or Jacobian is added to those consumers.

Direct J/K uses the caller's worker limit and JAX's FFI pool, without an
additional OpenMP team. For small density batches, workers accumulate private
outputs before a fixed-order reduction. SCF input assembly and orbital
optimization bind this storage to their existing `max_memory` allowance,
after charging resident arrays and fixed native work. Standalone providers
retain a 64 MiB quota. Large batches keep bounded output-row ownership.
The quota controls execution only; geometry, coefficients and projection
matrices retain their existing differentiable dependencies. `max_memory`
is a planning allowance, not a process RSS hard limit.

Coordinate J/K pullbacks distribute canonical outer shell pairs cyclically,
instead of assigning contiguous first-shell intervals. Each worker retains
its own small ENV adjoint, and reductions use a fixed worker order. Both
first and directional second coordinate products use this partition.
Rebuild after this interface update: the loader requires
`GradSCFDirectJKBudget` (`gradscf_direct_jk_cpu_v2`) and reports a stale library
explicitly. Restart Python after replacing a loaded shared library.

Run `tests/integrals/test_native_parallel.py` for serial/parallel checks. The
standalone `tools/benchmark_native_basis_vjp.py` compares thread counts in the
current library with identical CPU float64 inputs and reports warm timings
separately from the first call. It accepts no alternate/legacy library path.
Its timings exclude SCF, GPU transfers, and the neural network. For example:

```sh
PYTHONPATH=src python tools/benchmark_native_basis_vjp.py \
  --threads 1 8 16 --output artifacts/native-vjp-timings.json
```

All vendor symbols have hidden visibility and a linker export allowlist;
The derivative exports include `GradSCFGeometryJVP`, `GradSCFGeometryVJP`,
`GradSCFGeometryHessianJVP` and `GradSCFGeometryHessianVJP`,
`GradSCFGeometryHigherJVP` and `GradSCFGeometryHigherVJP`, plus
`GradSCFCoefficientJVP`, `GradSCFCoefficientVJP`,
`GradSCFCoefficientHessianJVP` and `GradSCFCoefficientHessianVJP`, and
`GradSCFExponentJVP`/`GradSCFExponentVJP`; the export lists
also contain the value, ECP, packed-ERI and J/K entry points. There is no dynamically
linked libcint, PySCF, OpenMP, or Python library. The build links an existing
platform BLAS provider (Accelerate on macOS). Loading uses `RTLD_LOCAL`.

## Public plans and private ABI

```python
from gradscf import integrals
topology, parameters = integrals.prepare_basis("H 0 0 0; H 0 0 .74", "3-21g")
plan = integrals.make_plan(topology)
values = plan.evaluate("overlap", parameters)
```

Ordinary HF/DFT constructors use this interface implicitly; they do not accept
an integral-engine selector. Private names such as `backends/native` describe
implementation files, not additional public engines. The removed `native`,
`cpu`, `jax` and `jax_reference` engine names are not aliases for `libcint`.

The following table details are for the private ABI, not required arguments
to ordinary public methods.

`atm` is a static NumPy int32 `(natm, 6)` array, and `bas` is a static NumPy
int32 `(nshell, 8)` array, using libcint's public table layout. The dynamic
`env` is a JAX float64 vector. The caller supplies normalized contraction
coefficients in libcint convention and coordinates in Bohr. The range parameter
`env[PTR_RANGE_OMEGA]` is zero for ordinary Coulomb and may be positive for the
ERI and auxiliary RI paths. Enable JAX x64 before constructing arrays. Tables may
be closed over by `jax.jit`; changing coordinates/exponents/coefficients in
`env` updates values without replacing the static topology.

| Operator | Shape | Meaning / units |
| --- | --- | --- |
| `overlap` | `(nao, nao)` | S, dimensionless for normalized AOs |
| `kinetic` | `(nao, nao)` | -1/2 Laplacian, Hartree |
| `nuclear` | `(nao, nao)` | Electron–point-nucleus attraction, Hartree |
| `dipole` | `(3, nao, nao)` | Position r relative to `env[1:4]`, Bohr; no electron charge factor |
| `rinv` | `(nao, nao)` | Coulomb potential about an explicit origin; static finite zeta gives `erf(sqrt(zeta)*r)/r` |
| `eri` | `(nao, nao, nao, nao)` | Chemists' `(ij|kl)`, Hartree, full s1 tensor |
| `ecp` (plan adapter) | `(nao, nao)` | Explicit scalar semilocal ECP, Hartree; separate vendored special kernel |

Both Cartesian and real spherical AOs use libcint/PySCF ordering and
normalization. This initial interface supports point nuclei, scalar Gaussian
orbitals with angular momentum 0..12, and ordinary or long-range Coulomb ERIs. It
rejects nonfinite environments, nonpositive exponents, unsupported nuclear
models, negative range parameters, range separation on other operators,
invalid pointers and inconsistent AO counts.
ERI shell workspaces that exceed the upstream int32 indexing range are rejected
before allocation. The adapter owns the ERI workspace with checked C++ allocation
and invokes the unmodified PySCF `GTOnr2e_fill_s1` filling kernel.
This check includes a Cartesian contraction-cache lower bound even for spherical
output. Every native shell cache query must also return a strictly positive size;
libcint's zero-on-overflow sentinel is returned to JAX as an error before filling.

## Coordinate derivatives

`integrals.make_plan(...).evaluate(...)` supports first- and second-order
`jax.jvp`, `jax.vjp`, `jax.grad`, `jax.jacfwd` and `jax.jacrev` for nuclear
coordinates and basis centers, including JIT/batching. Dipole origins also
participate in AD; a default charge-center origin follows nuclear motion.
C++ evaluates analytic derivative shell blocks and immediately contracts them
with the tangent or cotangent. No full coordinate Jacobian or Python callback
is used. Nuclear-attraction operator motion and AO-center motion are separate.

For an integral tensor `I(R)`, the second-order kernels evaluate
`H[u,v] = sum_ab (d²I/dR_a dR_b) u_a v_b` and its coordinate adjoint
`sum_bI (d²I/dR_a dR_b) u_b cot_I`. Both contract analytic libcint shell
blocks directly. Nested JVPs, forward-over-reverse HVPs, reverse-over-reverse
Hessians and derivatives with respect to tangent/cotangent vectors share these
two kernels. Independent nuclear/basis coordinates and dipole origins include
all mixed terms. No finite differences are used by the implementation.

```python
from dataclasses import replace
import jax
import jax.numpy as jnp
from gradscf import integrals

jax.config.update("jax_enable_x64", True)
topology, parameters = integrals.prepare_basis("H 0 0 0; H 0 0 .74", basis="3-21g")
plan = integrals.make_plan(topology)

def overlap_sum(centers):
    return plan.evaluate("overlap", replace(parameters, centers=centers)).sum()

centers = parameters.centers  # Bohr; move the basis centers independently here.
direction = jnp.zeros_like(centers).at[0, 2].set(1.)
hvp = jax.jit(lambda r, v: jax.jvp(jax.grad(overlap_sum), (r,), (v,))[1])
product = hvp(centers, direction)
hessian = jax.jit(jax.hessian(overlap_sum))(centers)
```

An SCF energy Hessian additionally needs the converged orbital/density response
and nuclear repulsion derivatives. Integral Hessians alone, or differentiating
a frozen-density force expression, do not supply that response.

The private raw-ENV value entry point remains value-only: an arbitrary
ENV vector mixes geometry, exponents and coefficients. Use integral plans for
geometry and basis-parameter AD. Cartesian overlap, kinetic, nuclear attraction
and full Coulomb ERIs support third/fourth coordinate products and their adjoints.
They apply exact Gaussian angular raising/lowering to second-derivative kernels,
including primitive exponent weights, original normalization and independently
moving nuclear potential centers. No displaced integrals are used in these AD
rules. Direction and cotangent arguments remain differentiable. Fifth coordinate
derivatives, third/fourth spherical or dipole derivatives, nonzero-omega higher
derivatives and mixed basis-parameter/geometry derivatives remain unsupported.
The higher-order shadow workspace requires original shell angular momentum
`l <= 10`; numerical higher-order tests cover s/p/d shells, not that entire bound.
Dipole and Rinv origin/coordinate products stop at order two. Ordinary static
Cartesian ERI shell windows retain coordinate products through order four;
spherical windows, packed s4/s8 buffers and bounded slabs retain the separate
first/second-order boundary. Packed values and coordinate products are produced
in their requested layout, without gathering a full ERI tensor. Shell-direct J/K
has its own density/coordinate rules, described below. The CPU ECP entry point
does not expose geometry AD.

CPU kernels provide the default integral products. The optional CUDA kernels
above cover specific J/K, RI and slab products. Selected bounded and
raw one-electron calls still use a CPU callback from CUDA outside strict molecular SCF. Periodic FFT/GTH
and spinor methods have separate interfaces.
An explicitly requested full-s1 ERI output still requires O(nao^4) storage.

### Fixed long-range ERIs

`plan.evaluate("eri", parameters, omega=0.2)` evaluates the operator
`erf(omega*r12)/r12`. Omega is a static, finite, nonnegative Python/NumPy real
scalar in inverse Bohr, at most `sqrt(float64.max)/2` to keep native squared-omega
arithmetic finite. Both Python and C++ enforce this bound. `omega=0.0` retains the existing ordinary Coulomb
behavior; it is not the zero-omega limit of the erf operator. Negative omega,
omega differentiation, dynamic omega under JIT, and nonzero omega on
one-electron/ECP operators are explicitly rejected.

At fixed positive omega, Cartesian and real spherical full ERIs support the
same first/second coordinate JVP/VJP and Hessian products as ordinary ERIs.
Packed values and first/second coordinate products use the compact layout
directly. Range-separated shell-direct J/K also accepts fixed omega, with its
own density/coordinate products and zero-screening requirement for geometry.
The [auxiliary RI path](#cuda-auxiliary-ri) has its own derivative contract.
Omega differentiation and higher range-separated coordinate products remain unsupported.

The focused check is `tests/integrals/test_native_long_range_eri.py`: PySCF
erf-Coulomb values, ordinary-Coulomb regression, first/second directional finite
differences, and adjoint identities, using float64 and d shells in both AO
representations. Build the native library before running it.

## Contraction-coefficient derivatives

For `overlap`, `kinetic`, `nuclear`, `dipole`, `rinv` and ordinary full-s1 ERIs,
integral plans accept raw
coefficient JVP/VJP, forward/reverse Hessians, HVP and batching. JAX retains the
primitive and contraction normalization in `normalization.py`. The native
drivers differentiate the normalized coefficients stored in libcint ENV;
normalization is not duplicated in C++.

Each orbital leg uses an independent shadow shell, including when both legs
refer to the same original shell. JVP replaces one leg with its coefficient
direction. VJP locally uncontracts only the differentiated leg and immediately
reduces the integral block against the cotangent. Zero and negative individual
coefficients are supported; no primal nonzero-coefficient optimizer mask is
reused. No complete coefficient Jacobian or primitive-pair integral cache is
created. ENV coefficient slots must be disjoint from other coefficients,
exponents and coordinates. Cartesian workspace checks apply to spherical
output as well, including the larger identity contraction used by VJP.

One-electron and orbital-3c kernels are quadratic in normalized orbital
coefficients. Full four-center ERIs instead have four independent orbital legs;
their second products retain the current primal coefficients and include the
ordered pairs of differentiated legs. Zero individual coefficients cannot be
used to prune their response. Raw coefficient derivatives include the JAX
normalization chain, but this does not establish arbitrary higher-order rules.
True third full-ERI coefficient products and mixed coefficient/exponent/geometry
products are explicitly rejected. Simultaneous first-order contributions do
not establish their mixed second derivatives.

```python
from dataclasses import replace
import jax
from gradscf import integrals

top, params = integrals.prepare_basis("H 0 0 0; H 0 0 .74", "3-21g", cart=False)
plan = integrals.make_plan(top)
kinetic = lambda coefficients: plan.evaluate(
    "kinetic", replace(params, coefficients=coefficients))
gradient = jax.jit(jax.grad(lambda c: kinetic(c).sum()))(params.coefficients)
```

Packed RI three-center orbital-coefficient AD requires a **precomputed fixed
auxiliary metric**. Cache signature and `lindep` checks stay active. Whitening
uses JAX triangular solves or a fixed eigenmode whitening matrix, so the
coefficient cotangent returns through the native three-center VJP.

```python
aux_top, aux_params = integrals.prepare_basis(
    "H 0 0 0; H 0 0 .74", "def2-universal-jkfit", cart=False)
ri = integrals.make_auxiliary_plan(top, aux_top)
metric = ri.metric_factor(params, aux_params)  # outside JIT/AD
factors = lambda c: ri.factors(
    replace(params, coefficients=c), aux_params, metric_factor=metric)
gradient = jax.jit(jax.grad(lambda c: (factors(c)**2).sum()))(params.coefficients)
```

The cached RI path supports orbital coefficient JVP/VJP/HVP at fixed auxiliary
basis and geometry. Use [RI coordinate products](#ri-coordinate-products)
for derivatives through a moving metric. Auxiliary primitive parameters
remain fixed. Packed/generic-window ERIs, direct ECP and primitive basis parameters
of shell-direct J/K retain their explicit basis-AD limits. An explicit projected
contraction matrix retains JAX dependence without creating missing primitive
rules. The [CUDA RI kernels](#cuda-auxiliary-ri) support the corresponding
fixed-metric orbital products in FP64.

The 1e/RI coefficient tests compare libcint products with fourth-order finite
differences and JAX contraction of fixed libcint primitive values, using s/p/d general
contractions in Cartesian/spherical representations. End-to-end H2 checks
compose contracted native S/H/RI directly with implicit SCF and compare its
energy, coefficient gradient and HVP with the fixed-primitive reference. These
checks store no complete four-center ERI. Separate full-s1 ERI basis-product
tests exercise the requested contracted four-index tensor without a complete
primitive four-index cache. These checks do not establish a molecular force
Hessian or force-loss support for the new coefficient/geometry combination.

## Gaussian-exponent derivatives

Plans support first-order orbital exponent JVP/VJP for overlap, kinetic,
nuclear attraction, dipole, Rinv and ordinary full-s1 ERIs, and for packed three-center RI with
a fixed auxiliary metric. Exponents are shared across all contraction columns
of a shell. JAX differentiates primitive/contraction normalization; C++ supplies
the derivative of the bare Gaussian, `d g / d alpha = -r^2 g`. Both terms are
required, including for a normalized single primitive.

The native driver raises the differentiated Cartesian leg by two powers along
each axis, sums the three terms, and then transforms the **original** angular
shell to spherical AOs. The ratio of libcint's s/p common factors compensates
for the changed shell convention. Each primitive uses an independent shadow
shell and each VJP block is reduced immediately, without a full exponent
Jacobian or primitive ERI cache. Full-s1 ERI products retain their requested
four-index output; 1e/3c paths do not construct one. Exponent AD requires
orbital `l <= 10` because the raised shell must fit the compiled `l <= 12` limit.

```python
def kinetic_from_log_scales(beta):
    alpha = tuple(a * jax.numpy.exp(b) for a, b in zip(params.exponents, beta))
    return plan.evaluate("kinetic", replace(params, exponents=alpha)).sum()

beta = tuple(jax.numpy.zeros_like(a) for a in params.exponents)
gradient = jax.jit(jax.grad(kinetic_from_log_scales))(beta)
```

Joint first-order exponent/coefficient differentiation is supported. Exponent
Hessians and mixed exponent/coefficient/geometry derivatives fail explicitly;
pure coefficient HVP support is unchanged. Packed/slab ERI basis AD and
auxiliary-basis AD remain unsupported. See the separate direct J/K and
device ECP contracts above and below. Tests compare
Cartesian/spherical s-through-g products against finite differences and verify
the complete log-exponent/coefficient gradient through reconverged implicit
DF-RHF. A small H2 joint Adam test establishes variational descent, not shared
MACE training or basis-set accuracy across molecules.

## Scalar ECP boundary

The default scalar ECP matrix uses the vendored C kernel through f.
Its raw output remains value-only. NNAO can contract fixed primitive ECP
matrices with live coefficients. Preserve the removed-core electron counts
and effective nuclear charges.

An explicit GPU request uses `backends/native/ecp.py` through g. The
local terms integrate polynomial Gaussian products with Gauss-Hermite
moments for radial powers 2, 4 and 6. For nonlocal channels through g,
the displaced Gaussian is projected using the finite angular orders that
survive integration. The 110-point Lebedev rule integrates the resulting
angular polynomials through degree 16. Radial integration follows the
nested Gauss-Chebyshev mapping in the vendored `nr_ecp.c` with 255 and
511 nonzero-weight nodes. The matrix becomes nonfinite if the two grids
disagree beyond 1e-10 absolute plus 1e-11 relative, or if a narrow
unresolved primitive has a non-negligible contribution bound. This check
does not certify errors for arbitrary basis sets. There is no spin-orbit
ECP, ECP parameter response or automatic replacement of molecular inputs.

## Why these upstream files

PySCF's `pyscf/lib/gto/fill_int2e.c` provides the shell-to-full-tensor ERI
driver. Its only headers are libcint's `cint.h` and a local build `config.h`.
Gaussian one-electron assembly lives in the GradSCF adapter and invokes libcint
shell kernels directly. The separate scalar ECP adapter has its own required
np_helper/BLAS dependencies, recorded below.
Shared libcint optimizer objects also reference grid and two-/three-center
environment helpers. The auxiliary RI and grid-Coulomb interfaces use their
required compiled kernels. Scalar ECP separately needs the vendored ECP C,
np_helper subset and a platform BLAS provider; these are not redundant
Gaussian engines. Large optional polynomial-fit tables, F12 code,
other generated operators, and upstream build/test machinery are excluded.
The pinned `autocode/grad1.c` and `autocode/grad2.c` provide the one-/two-electron
first-derivative kernels; their blob and SHA256 hashes are in the manifest.
The pinned `autocode/hess.c` supplies the second-derivative kernels.
All vendored files remain byte-identical to their pinned upstream blobs.

The numerical tests compare identical tables with PySCF at absolute tolerance
3e-11 and relative tolerance 3e-12, covering water/6-31g*, Cartesian and
spherical forms, eager/JIT values, and dynamic coordinate changes. A separate
process blocks all PySCF imports and checks a primitive overlap analytically.
Tests also verify unsupported AD and malformed-input rejection.

Second-coordinate tests compare analytic products with fourth-order finite
differences of first derivatives (CPU float64, step `2e-4` Bohr), including
independent nuclei, floating centers, origin motion and d shells. They also
check nonsymmetric cotangents, Hessian symmetry, JIT/batching and PySCF-free
execution. For H2/3-21G at 0.74 Angstrom, differentiating the converged implicit
SCF energy twice gives `0.400305894977` Hartree/Bohr² for the second H atom's
z-coordinate curvature, versus `0.400305897150` from PySCF's analytic RHF
Hessian (absolute difference `2.18e-9` Hartree/Bohr²). The focused SCF test
independently checks this curvature against finite differences of the
self-consistent energy gradient.

## Separate diagnostic builds

`python -m gradscf.integrals._native.build --diagnostics` enables private
per-family evaluation, scratch-query, scheduled-quartet and shell-emission
counters. Use a separate source/library directory for this build. The ordinary
build defaults to OFF and performs no atomic updates in integral kernels;
rebuilding without the flag explicitly clears the CMake option.

The private `diagnostics.reset_counts/get_counts` helpers expose the actual
library path, SHA256 and build mode. Disabled counters are unavailable rather
than measured zeros. Complete all outstanding JAX outputs before resetting,
execute and synchronize the requested product, then read the counts. A count
run is instrumentation, including any FD/validation calls within its boundary;
its time is not a clean performance sample. See the thin runners under
`tools/libcint_migration/` for isolated-process protocols and saved numerical
inputs/results.
