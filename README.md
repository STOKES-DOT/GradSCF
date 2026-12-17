<h1><picture><source
  media="(prefers-color-scheme: dark)"
  srcset="https://raw.githubusercontent.com/STOKES-DOT/GradSCF/f3a0c83b50ce2bb6c974ab01a95d825db293b535/assets/brand/gradscf-symbol-dark.svg"><source
  media="(prefers-color-scheme: light)"
  srcset="https://raw.githubusercontent.com/STOKES-DOT/GradSCF/f3a0c83b50ce2bb6c974ab01a95d825db293b535/assets/brand/gradscf-symbol.svg"><img
  src="https://raw.githubusercontent.com/STOKES-DOT/GradSCF/f3a0c83b50ce2bb6c974ab01a95d825db293b535/assets/brand/gradscf-symbol.png"
  alt="" width="64" height="64" align="center"></picture>GradSCF</h1>

**Differentiable electronic structure in JAX.**

GradSCF is a Python framework for molecular and periodic electronic-structure
calculations, response theory, and learning within self-consistent calculations.
It brings HF/DFT, correlated wavefunctions, GW/BSE, and external energy and basis
models into a common differentiable framework. Physical methods define their
energies, operators and residuals; shared numerical solvers provide forward
solutions and the corresponding response rules.

[Tutorials: English](https://stokes-dot.github.io/GradSCF_Tutorials/en/) ·
[Simplified Chinese tutorials](https://stokes-dot.github.io/GradSCF_Tutorials/zh_CN/) ·
[Methods](#supported-methods) · [Differentiation](#differentiation) ·
[Learning](#learning-with-gradscf) · [Installation](#installation) · [Citation](#citation)

## Highlights

- **Electronic structure and learning in one framework.** Ground states,
  excited states, quasiparticles and response properties can be composed with
  user-defined objectives and external models through JAX.
- **Derivatives of physical solutions.** Differentiate supported converged SCF,
  correlated-state and spectral problems using explicit computation or implicit
  response. Shared derivative rules include validity conditions for convergence,
  occupations and spectral separation.
- **External functionals with user-defined inputs.** Traditional formulas and
  neural networks supply scalar XC or kinetic energies. GradSCF updates their
  physical inputs during self-consistency and derives potentials and response
  actions from the same energy definition.
- **Learnable Gaussian basis sets.** NNAO models connect environment-dependent
  Gaussian contractions and supported exponent parameters to electronic
  energies, with normalization and parameter-response contracts.
- **Memory-aware execution.** Exact packed integrals, shell-direct J/K,
  auxiliary-basis RI, selected AO-to-MO blocks, streamed grids and matrix-free
  molecular response offer alternatives to full tensor storage. Response
  batches, workspaces and eigensolver subspaces share a planning budget.
- **Reusable numerical infrastructure.** HF/KS methods share SCF iteration
  machinery; electronic-structure modules reuse linear, nonlinear and
  Hermitian/non-Hermitian eigenvalue solvers instead of maintaining independent
  forward and backward implementations.
- **Calculation objects and functional APIs.** Familiar method-oriented objects
  support interactive calculations; array-level interfaces support JIT, automatic
  differentiation and custom research workflows.

```mermaid
%%{init: {"htmlLabels": false, "themeVariables": {"fontFamily": "Arial, sans-serif", "fontSize": "16px"}, "flowchart": {"padding": 24, "nodeSpacing": 36, "rankSpacing": 48}}}%%
flowchart TB
    G["Geometry and basis"] --> I["Integrals and grids"]
    N["NNAO basis model"] -.-> I
    M["External XC / KEDF"] -.->|XC| K["KS-DFT"]
    M -.->|XC / KEDF| O["OFDFT"]
    I --> H["HF"]
    I --> K
    I --> O

    H --> P["MP / CI / FCI"]
    H --> C["CC / QCI"]
    H --> T["TDA / TDHF / TDDFT"]
    K --> T
    H --> W["GW"]
    K --> W
    W --> B["BSE"]
    C -->|CCSD| E["EOM-CCSD"]

    H --> D["DFPT"]
    K --> D
    O --> D
    P -->|Reference data| A["iKS assessment"]
```

Solid arrows show reference/preparation paths; dashed arrows show external-model
inputs. Gaussian AO integrals use libcint; periodic grids and pseudopotentials
retain their FFT/GTH paths. iKS here denotes fixed-reference functional
assessment. The diagram summarizes available connections, not uniform derivative
or device coverage across every method.

## Supported methods


Forward availability, derivative coverage, and physical accuracy are separate.
The MP/CI/CC/EOM entries describe molecular calculations; periodic methods
have their own reference, solver and response contracts.

| Family | Available calculations | Reference / scope and guide |
| --- | --- | --- |
| Molecular HF/DFT | RHF/UHF/ROHF/GHF; RKS/UKS/ROKS/GKS; UHF/UKS stability | [SCF](src/gradscf/scf), [DFT](src/gradscf/dft); closed-shell HF uses `scf.RHF` |
| Periodic HF/DFT | Gamma/k-point calculations, GTH, FFT density fitting, bands | [Periodic modules](src/gradscf/pbc); method-specific periodic contracts |
| MP | MP2/MP3 and order-driven MPn; frozen orbitals, E2 spin components | [MP](src/gradscf/mp/README.md), [Taylor series](src/gradscf/mp/SERIES.md); real canonical RHF/UHF, capacity-limited high-order engine |
| CI | Singlet/triplet CIS, singlet CIS(D), spin-conserving UCIS, rank-truncated CI | [CI](src/gradscf/ci/README.md); real RHF/UHF/ROHF determinant spaces |
| FCI | Complete occupation-string spaces, core/active selection, RDMs, transition RDMs, spin diagnostics | [FCI](src/gradscf/fci/README.md); real common spatial orbitals, integer spin populations |
| CC/QCI | CCS/CCD/CCSD/CC2/LCCD/LCCSD, QCISD, CCSD(T)/QCISD(T), Lambda, 1/2-RDMs | [CC](src/gradscf/cc/README.md); restricted models and UCCSD/UCCD; model-specific properties |
| EOM-CCSD | EE singlet, IP/EA doublet energies, left/right states, first-order response | [EOM](src/gradscf/cc/eom/README.md); real restricted CCSD reference |
| TDHF/TDDFT | TDA/full response, transition properties and spectra; periodic q=0 response | [Molecular facade](src/gradscf/tdscf), [periodic response](src/gradscf/pbc/tdscf.py) |
| GW | Molecular G0W0-CD, evGW0, evGW, restricted qsGW/matrix Matsubara scGW; Gamma/k-point GW | [GW](src/gradscf/gw), [scGW](src/gradscf/gw/SCGW.md), [periodic GW](src/gradscf/gw/pbc) |
| BSE | Static TDA/full optics, singlet/triplet and unrestricted spin-conserving sectors | [BSE](src/gradscf/bse/README.md); molecular reference and screening conventions |
| RO-GW and X-BSE | Experimental high-spin reference and spin-adapted neutral excitations | [X-BSE](src/gradscf/bse/XBSE.md) with real orbitals and a static TDA kernel |
| OFDFT | Molecular/periodic Gaussian amplitudes and FFT grids; TF, vW, TF+vW, WT, WGC99, external KEDFs | [OFDFT](src/gradscf/ofdft/README.md); unpolarized density, WT/WGC periodic only |
| DFPT | Static molecular/periodic KS and OFDFT response; Taylor response series and supported finite-q perturbations | [DFPT](src/gradscf/dfpt/README.md); converged-reference, k-mesh and perturbation contracts |
| Inverse KS references | RKS/UKS/GKS density targets and local-potential maps; finite-temperature matrix references; fixed-reference functional assessment | [iKS](src/gradscf/dft/iks/README.md); explicit finite-basis reference method, zero-temperature Wu–Yang/coupled inverse-GKS unfinished |
| Vibrational coupling | Fan/Debye–Waller self-energies, spectra, exciton–vibration optics, finite-space vibronic Hamiltonians | [GW EP](src/gradscf/gw/ep_coupling/README.md), [BSE EP](src/gradscf/bse/ep_coupling/README.md); fixed bath, BSE projection restricted TDA |

Canonical real UHF CCSD(T), UCC Lambda and spin-resolved densities are available.
The [semicanonical triples option](src/gradscf/cc/SEMICANONICAL.md) supports its
specified noncanonical references through a tensor resolvent. ROHF-based UCCSD
uses unrestricted amplitudes on common orbitals, not a separate spin-adapted
ROCCSD formulation. See [open-shell scope](src/gradscf/cc/OPEN_SHELL.md).

FCI active spaces provide a foundation for future multireference drivers;
CASSCF orbital optimization is not implemented. Fixed-phonon GW/BSE coupling
has no self-consistent phonon feedback; Matsubara scGW has no analytic continuation.

## Differentiation

GradSCF treats the derivative of a converged electronic problem as part of the
method. Implicit response differentiates its stationarity, fixed-point or
spectral equations; explicit differentiation follows the supported JAX
computation. Geometry, basis and model parameters retain their dependencies
through the integral, grid and electronic-response layers where implemented.

| Differentiable object | Response and scope |
| --- | --- |
| SCF states and energies | Explicit JAX computation or implicit stationary/fixed-point response; requires a converged state and the corresponding integral/XC products |
| Correlated energies and amplitudes | Specialized MP kernels, residual-driven Taylor series, CI/FCI spectral response and CC nonlinear-root response |
| Excitation and quasiparticle energies | Shared TDA/RPA/EOM spectral rules and implicit molecular GW roots; outer self-consistency has method-specific contracts |
| Geometry, basis and external-model parameters | Operator-specific integral JVP/VJP composed with grid, functional and electronic response; supported derivative order depends on the complete path |

Internal degeneracy can permit derivatives of **complete-subspace projectors
and energy sums** when that space is separated from excluded states. An
individual sorted eigenvalue or arbitrary eigenvector need not have a unique
derivative. The shared [spectral response guide](src/gradscf/solvers/DEGENERACY.md)
defines these distinctions for Hermitian and supported non-Hermitian problems.

Derivative coverage is not implied by forward availability. Full nuclear
response includes orbital, integral, grid and XC contributions; higher and mixed
derivatives require a validated complete path. The generic facade nuclear-gradient
method remains disabled; supported array-level workflows are documented in the
[integral contracts](src/gradscf/integrals/README.md),
[GW response guide](src/gradscf/gw/OUTER_RESPONSE.md), and tutorials.

## Learning with GradSCF

**External XC and kinetic-energy functionals.** Users define the physical inputs,
network architecture and scalar energy. The functional interface supplies current
SCF density information, including supported grid derivatives and kinetic-energy
density. Differentiating the full feature-to-energy graph produces the AO
potential and response action. Global or neural callbacks retain their declared
nonlocal dependence. Traditional XC recipes and external models share the
[functional interface](src/gradscf/dft/FUNCTIONAL.md); available conventional
functionals are listed in the [XC library](src/gradscf/dft/xc/README.md).

Three training modes support different objectives:

| Mode | Role |
| --- | --- |
| Fixed density | Fit an energy functional or its supported derivatives on supplied reference states |
| Explicit | Differentiate the supported JAX SCF computation |
| Implicit | Differentiate the converged SCF fixed-point condition |

The [training guide](src/gradscf/model/neural_xc/training/README.md) specifies
reference labels, losses and update acceptance. Models own their architectures,
training and checkpoints; shared physical modules own SCF and response solvers.

**Neural basis sets.** [NNAO](src/gradscf/model/nnao/README.md) maps MACE outputs
to normalized Gaussian contractions. Fixed-primitive direct J/K and RI paths
support contraction optimization; contracted workflows also optimize supported
log-exponent scales. Coefficient, exponent, geometry and force-loss derivatives
have distinct contracts. Optimization on a training set does not establish
transferability.

**Inverse-reference assessment.** [iKS](src/gradscf/dft/iks/README.md) supplies
RKS/UKS/GKS density targets and local-potential maps for assessing analytical or
neural functionals. Its selected finite-temperature matrix reference supports
fixed-reference energy/operator training. Inverse-map AD/JIT, zero-temperature
Wu–Yang and coupled inverse-GKS optimization remain unfinished.

## Numerical infrastructure and execution

**One Gaussian integral interface.** The [libcint integral layer](src/gradscf/integrals/README.md)
provides full and packed integrals, shell-direct J/K, and explicit auxiliary RI.
JAX handles normalization, AO/grid evaluation, contractions and differentiation.
Necessary scalar ECP extensions retain their own provenance and licenses.
[Shared AO-to-MO transformations](src/gradscf/ao2mo/README.md) supply the selected
blocks needed by correlated and response methods.

**Memory planning without changing the requested physics.** Molecular
TDA/full TDDFT uses matrix-free AO-density or DF actions with shared Davidson/RPA
solvers. Streamed AO grids and reusable MO grid fields reduce repeated
preparation. The memory budget controls block sizes, trial-vector batches,
workspace and subspaces; it does not lower the grid level or truncate the
occupied/virtual space. The default response budget is 60000 decimal MB and is
a planning budget rather than a process-RSS limit.

Packing is exact; RI introduces an auxiliary-basis approximation. Some
correlated paths still expand inputs into full MO tensors, and explicitly
requested complete four-index outputs remain quartic. Available input formats
therefore do not imply the same storage or scaling for every method.

**Explicit CPU/GPU boundaries.** Libcint integral preparation executes on CPU;
supported JAX contractions and solvers can execute on GPU. Molecular RKS/UKS
with explicit auxiliary RI can stage a prepared CPU reference onto GPU for
supported response calculations and reuse its resident data. This does not
establish complete GPU or traced RI geometry-derivative coverage.

**Compilation reuse with live physical inputs.** Compatible molecular response
calculations reuse compiled numerical programs while orbitals, integrals and
external XC parameters remain dynamic. Physical data preparation and compilation
are separate concerns. Performance and memory depend on the method,
representation, grid, solver and device; no universal acceleration is claimed.

See the [shared solver guide](src/gradscf/solvers/README.md) and
[molecular response guide](src/gradscf/tddft/DIRECT_RESPONSE.md)
for implementation scope and measured workloads.

## Tutorials and documentation

The bilingual [GradSCF Tutorials](https://github.com/STOKES-DOT/GradSCF_Tutorials)
cover theory, computational graphs, public method calls and validated
calculation examples. Installation, executable code and step-by-step workflows
are maintained there rather than repeated in this README.

| Resource | Purpose |
| --- | --- |
| [English tutorials](https://stokes-dot.github.io/GradSCF_Tutorials/en/) / [Simplified Chinese tutorials](https://stokes-dot.github.io/GradSCF_Tutorials/zh_CN/) | Foundations, method usage, properties, development and machine learning |
| [Public API](API.md) | Calculation objects and array interfaces |
| [Examples](examples/README.md) | Runnable scripts grouped by method and task |
| [Migration guide](MIGRATION.md) / [import table](API_MIGRATION.csv) | Changes to public imports and interfaces |
| [Model development](src/gradscf/model/README.md) | External-model integration, ownership and training contracts |
| [Changelog](CHANGELOG.md) | Versioned changes |

Tutorial results identify their source revisions and numerical settings; a
recorded example is not a claim of validation for every current configuration.

## Installation

Install the [stable v1.0.0 release](https://github.com/STOKES-DOT/GradSCF/releases/tag/v1.0.0)
using **one** command for your environment. Each requirements file pins the
release downloads by SHA-256. pip resolves other dependencies from your index.

```sh
# Linux x86-64, CPython 3.11, CPU or CUDA 12
python -m pip install -r https://github.com/STOKES-DOT/GradSCF/releases/download/v1.0.0/install-linux-cpu.txt
python -m pip install -r https://github.com/STOKES-DOT/GradSCF/releases/download/v1.0.0/install-linux-cuda12.txt

# Apple silicon, native CPython 3.12, including conventional XC
python -m pip install -r https://github.com/STOKES-DOT/GradSCF/releases/download/v1.0.0/install-macos-arm64.txt

# CPU source distribution, with or without the model extra
python -m pip install -r https://github.com/STOKES-DOT/GradSCF/releases/download/v1.0.0/install-cpu.txt
python -m pip install -r https://github.com/STOKES-DOT/GradSCF/releases/download/v1.0.0/install-model.txt
```

For versions available on PyPI, use `python -m pip install gradscf` or
`python -m pip install 'gradscf[model]'`. The [publishing workflow](.github/RELEASING.md)
publishes the core package first. Until the matching CUDA plugin is on
PyPI, use the GitHub release installation files for GPU support.

The Apple silicon command pairs the GradSCF CPU wheel with JAX 0.8.1 and a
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

**JAX requirements.** Install a compatible JAX and JAXLIB pair for your
Python version and device. The isolated build uses the XLA FFI headers
from the corresponding JAXLIB minimum.

| CPython | Minimum JAX and JAXLIB |
| --- | --- |
| 3.10–3.13 | 0.6.2 |
| 3.14 | 0.8.1 |
| 3.15+ | 0.11.1 |

Optional dependencies such as Flax may require a newer JAX version. Set
`JAX_ENABLE_X64=1` before running native CPU integrals.

To install from a checkout, use Linux or Apple silicon macOS with
CMake 3.20+ and a C99/C++17 toolchain. Linux source
builds need an LP64 BLAS development library, such as `libblas-dev` or
`libopenblas-dev` on Debian. macOS uses Accelerate.

```sh
pip install .
pip install '.[model]'
```

### NVIDIA GPU installation on Linux

The CPU distribution and the optional `gradscf-cuda` kernel package have
separate wheels. The GPU package adds CUDA AO and Becke grids, direct J/K,
RI and ERI slabs. An existing JAX CUDA installation alone does not add
those kernels. Both packages must come from the same GradSCF release.

For this checkout, install both projects together. Choose **one** of these
commands. The CUDA extra selects the JAX runtime. The local `./cuda`
project supplies the matching native plugin before it is available on PyPI.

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

## Validation and contributing

Validation combines independent reference calculations, reconverged directional
finite differences, original-operator residuals, normalization, symmetry and
conservation checks. Method guides record systems, bases/functionals, units,
tolerances and device/derivative boundaries. See the validation records for
[MP](src/gradscf/mp/VALIDATION.md), [CI](src/gradscf/ci/VALIDATION.md),
[FCI](src/gradscf/fci/VALIDATION.md), [CC](src/gradscf/cc/VALIDATION.md),
[EOM](src/gradscf/cc/eom/MOLECULAR_VALIDATION.md),
[solvers](src/gradscf/solvers/VALIDATION.md), and
[OFDFT/WGC](examples/ofdft/WGC_REPRODUCTION.md).

These records establish scoped numerical and derivative checks, not uniform
method maturity, GPU support or physical accuracy. Performance comparisons
require matching workloads, precision, convergence and compilation policies.

Report bugs through [GitHub Issues](https://github.com/STOKES-DOT/GradSCF/issues)
with a minimal reproducer, commit/version, device, dtype, geometry/units,
basis/XC and convergence information. Contributions should preserve physical
and solver boundaries, add focused numerical regressions and retain upstream
notices.

## Citation

Identify the repository and commit/version used in published calculations.
Cite the methods and upstream software relevant to your calculation; references
and attribution are maintained in
[MP](src/gradscf/mp/REFERENCES.md), [CI](src/gradscf/ci/REFERENCES.md),
[FCI](src/gradscf/fci/REFERENCES.md), [CC](src/gradscf/cc/REFERENCES.md),
[BSE](src/gradscf/bse/REFERENCES.md), and [GW](src/gradscf/gw/__init__.py).

<a id="code-origins"></a>

## License and acknowledgments

Original GradSCF code uses the [MIT license](LICENSE). Foundational DFT/TDDFT
code originates from [GradTDDFT](https://github.com/STOKES-DOT/GradTDDFT).
Adapted/vendored components retain their own notices and licenses:
[PySCF CC contractions](src/gradscf/cc/NOTICE.md),
[native integral and ECP sources](src/gradscf/integrals/_native/README.md),
[OFDFT/libKEDF](src/gradscf/ofdft/LICENSE.libKEDF), and
[MACE-JAX provenance](src/gradscf/model/nnao/vendor/mace-jax/UPSTREAM.json).
