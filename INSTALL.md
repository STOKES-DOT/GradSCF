# Installing GradSCF

For the BODIPY evGW–BSE example, the saved response can be analysed on CPU
with NumPy and JAX. Recomputing the electronic response requires the current
checkout with the [CUDA plugin](#nvidia-gpu-installation-on-linux) and a working
JAX-XC installation. The analytic pole backend postdates v1.0.0.

## Stable release

For the core CPU package from PyPI, run `python -m pip install gradscf==1.1.0`.
Add `[io]` for HDF5 or `[model]` for neural models, for example
`python -m pip install 'gradscf[io,model]==1.1.0'`.

Alternatively, choose **one** of these [v1.1.0 release](https://github.com/STOKES-DOT/GradSCF/releases/tag/v1.1.0)
files. They pin the release downloads by SHA-256. pip resolves other
dependencies from your index.

```sh
# CPU source distribution, with or without the model extra
python -m pip install -r https://github.com/STOKES-DOT/GradSCF/releases/download/v1.1.0/install-cpu.txt
python -m pip install -r https://github.com/STOKES-DOT/GradSCF/releases/download/v1.1.0/install-model.txt

# Linux with an NVIDIA toolkit, choose CUDA 12 or 13
python -m pip install -r https://github.com/STOKES-DOT/GradSCF/releases/download/v1.1.0/install-cuda12.txt
python -m pip install -r https://github.com/STOKES-DOT/GradSCF/releases/download/v1.1.0/install-cuda13.txt

# Apple silicon, native CPython 3.12, CPU with conventional XC
python -m pip install -r https://github.com/STOKES-DOT/GradSCF/releases/download/v1.1.0/install-macos-arm64.txt
```

The [publishing workflow](.github/RELEASING.md) publishes the core package
to PyPI first, then the matching `gradscf-cuda` package separately.
The CPU and CUDA source distributions require the [build tools](#source-builds)
below. For the GPU plugin, check [toolkit and driver compatibility](#nvidia-gpu-installation-on-linux)
before installing.

The Apple silicon command uses the matching GradSCF CPU package, JAX 0.8.1 and a
community build of [JAX-XC 0.0.11](https://github.com/sail-sg/jax_xc/tree/v0.0.11)
using native Libxc 6.0.0. The [build script](https://github.com/STOKES-DOT/GradSCF/releases/download/v1.0.0/build_jax_xc_arm64.py)
pins its inputs. Use GradSCF's DFT interface for conventional functionals.
Importing `jax_xc` directly can fail in the experimental AutoFD module with
this JAX version. Intel macOS checkouts select the [upstream x86-64 XC wheel](https://pypi.org/project/jax-xc/0.0.11/#files)
on CPython 3.10–3.12 and require a compatible JAX/JAXLIB installation.

The base package builds the native CPU integral backend without detecting
a GPU or invoking a CUDA compiler. Prebuilt wheels need no compiler. On glibc Linux
x86-64 with CPython 3.10–3.12 it also installs `jax-xc` and its bundled Libxc
for traditional DFT. The current upstream Libxc wheel requires glibc 2.34 or
newer. Other architectures and Python versions need a compatible `jax-xc`
build for conventional exchange-correlation functionals. The `model` extra
adds Flax for neural XC, neural dispersion, and model training. NNAO has a
separate [pinned MACE-JAX setup](src/gradscf/model/nnao/NNAO.md#mace-api-and-optional-dependencies).

## JAX requirements

Install a compatible JAX and JAXLIB pair for your
Python version and device. The isolated build uses the XLA FFI headers
from the corresponding JAXLIB minimum.

| CPython | Minimum JAX and JAXLIB |
| --- | --- |
| 3.10–3.13 | 0.6.2 |
| 3.14 | 0.8.1 |
| 3.15+ | 0.11.1 |

Optional dependencies such as Flax may require a newer JAX version. Set
`JAX_ENABLE_X64=1` before running native CPU integrals.

## Source builds

To install from a checkout, use Linux or Apple silicon macOS with
CMake 3.20+ and a C99/C++17 toolchain. Linux source
builds need an LP64 BLAS development library, such as `libblas-dev` or
`libopenblas-dev` on Debian. macOS uses Accelerate.

```sh
pip install .
pip install '.[model]'
```

## NVIDIA GPU installation on Linux

The CPU distribution and the optional `gradscf-cuda` kernel package have
separate wheels. The GPU package adds CUDA AO and Becke grids, direct J/K,
RI and ERI slabs. An existing JAX CUDA installation alone does not add
those kernels. Both packages must come from the same GradSCF release.

For this checkout, install both projects together. Choose **one** of these
commands. The CUDA extra selects the JAX runtime. The local `./cuda`
project builds the matching native plugin from this checkout.

```sh
python -m pip install '.[cuda12]' ./cuda
python -m pip install '.[cuda12,model]' ./cuda
python -m pip install '.[cuda13]' ./cuda
```

For a wheelhouse containing both matching distributions, use
`python -m pip install --find-links /path/to/wheels 'gradscf[cuda12]'`.
Use a clean environment when switching JAX CUDA major versions.
On machines that already have a suitable GPU-enabled JAX, the hybrid
CPU-integral/GPU-SCF configuration can use just the base GradSCF package.

| JAX extra | Linux driver family | Hardware and toolkit |
|---|---|---|
| `cuda12` | 525 or newer | Use this for V100 or mixed-generation clusters. Prefer CUDA Toolkit 12.8 or 12.9 for native RTX 5090 code. |
| `cuda13` | 580 or newer | Requires SM 7.5 or newer and a Python version supported by JAX 0.8.1+. V100 is excluded. |

These are JAX driver floors. Actual support depends on the GPU, compiled
targets and linked components. See [JAX installation](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu)
and [NVIDIA minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).
The CUDA version in `nvidia-smi` describes driver capability. Use
`nvcc --version` to check the compiler chosen for source builds.

Building the plugin locally requires CMake 3.20+, a compatible host compiler
and NVIDIA Toolkit 12.1 or later. The default build uses multiple GPU
architectures supported by that compiler. For a smaller local build set
`GRADSCF_CUDA_ARCHITECTURES='80;90'` or a single numeric SM. See the
[CUDA installation guide](cuda/README.md) for compiler selection and a
strict-device smoke test. Use `JAX_PLATFORMS=cpu` to force CPU execution
and bypass plugin loading.

Source installs compile the bundled integral library into a platform wheel.
Editable installs (`pip install -e .`) build the library for the editable
checkout. The native build uses pinned bundled sources. See the
[native build guide](src/gradscf/integrals/_native/README.md) for manual rebuilds.
