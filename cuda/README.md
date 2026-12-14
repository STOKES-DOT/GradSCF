# GradSCF CUDA integrals

Linux installations use the ordinary `gradscf` CPU wheel plus an optional
`gradscf-cuda` wheel. They share a version and expose separate native
libraries. The loader verifies the package version, plugin ABI and kernel
symbols before registration. An explicit `JAX_PLATFORMS=cpu` bypasses the
plugin. Existing combined native builds remain supported.

## Install from a checkout

Run one of the following commands at the repository root in a clean
environment. The main project provides JAX and the CPU integral library.
The second project compiles only the CUDA kernels.

```sh
python -m pip install '.[cuda12]' ./cuda
python -m pip install '.[cuda12,model]' ./cuda
python -m pip install '.[cuda13]' ./cuda
```

On a cluster with JAX, jaxlib, setuptools and wheel already available,
`--no-build-isolation` builds against that environment's FFI headers.
The default isolated build installs the declared jaxlib headers.
The CUDA extra selects JAX's CUDA packages. A local plugin build still
needs an actual NVIDIA compiler. Set `CUDACXX` to its executable or set
`CUDA_HOME` to the toolkit root. Compiler lookup checks `CUDACXX`,
`CUDA_HOME`, `CUDA_PATH`, then `nvcc` on PATH. Use `CUDAHOSTCXX` if
nvcc needs a specific compatible host compiler. Source builds require
CMake 3.20+, C++17 and NVIDIA CUDA Toolkit 12.1+. The CPU build also
requires an LP64 BLAS library. Set `GRADSCF_BLAS_LIBRARY` to its full
path if CMake cannot find it. `GRADSCF_BUILD_JOBS` defaults to 2.

## Build once for a cluster

For a mixed V100, A100/A800, H200 and RTX 5090 deployment, use a 12.8 or
12.9 compiler for native code on all four SM generations. Build in a
compatible Linux environment and install from the resulting wheelhouse.

```sh
export CUDACXX=/usr/local/cuda-12.9/bin/nvcc
export GRADSCF_CUDA_ARCHITECTURES='70-real;80-real;90-real;120'
python -m pip wheel --no-deps --wheel-dir wheelhouse . ./cuda
python -m pip install --find-links wheelhouse 'gradscf[cuda12]'
```

By default, the builder queries `nvcc --list-gpu-code`, including SM
70, 75, 80, 90, 100 and 120 where supported. Each selected family gets a
native image and the highest target also includes PTX. An explicit list
accepts numeric CMake architectures and the `-real` and `-virtual` suffixes.
Use native images for the actual nodes. PTX JIT can require a newer driver
than loading a native image. CUDA 13 removes SM 70 compilation, so V100
must use CUDA 12 for both JAX and the plugin. CUDA 13 capable drivers can
also run the tested CUDA 12 configuration on supported hardware.

The plugin links the CUDA runtime statically. It still needs the system's
NVIDIA driver and a working GPU-enabled JAX. The Python ABI, platform,
BLAS runtime and host C++ runtime must be compatible with the wheels.
Build different target sets in separate wheelhouses and install only the
matching set. Use `--no-cache-dir` for a changed build configuration and
restart Python after changing native libraries.

The default implementation is self-contained. To opt into LibintX Boys
tables, set `GRADSCF_LIBINTX_SOURCE` to the pinned 098ffa5 checkout with its
headers before building. This optional path requires CUDA C++20. The native
build guide records the source revision, kernel limits and derivatives.

## Verify on a GPU worker

Run from outside the checkout. This exercises the installed device kernels
and will fail if the mandatory CUDA route is missing.

```sh
JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=1 python - <<'PY'
import jax
from gradscf import gto, scf
assert jax.default_backend() == "gpu"
mol = gto.M(atom="H 0 0 0; H 0 0 .74", basis="sto-3g", cart=False)
mf = scf.RHF(mol, execution_device="gpu", strict_gpu=True, init_guess="hcore")
mf.direct_scf().run()
assert mf.converged and mf.mo_coeff.device.platform == "gpu"
print(jax.devices()[0], mf.e_tot)
PY
```

See [JAX CUDA installation](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu),
[NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
and [Blackwell application compatibility](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).
