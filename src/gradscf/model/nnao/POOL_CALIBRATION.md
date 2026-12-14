# Calibrating primitive pools and evaluating compact contractions

The CHNOF/core6 numbers below retain the definitions of the original
small-sample experiment. [ELEMENTS.md](ELEMENTS.md) describes the current
core policy for the first four periods. With `core_primitives='6-31g'`, each
occupied radial orbital has one fixed contraction built from 6 primitives
for core s and p shells and 3 for 3d shells. New candidates must record
the `core_reference` policy and the original data hashes. Candidates and
caches from the old core policy cannot be reused directly.

The workflow proceeds in order from candidate pool calibration to a
small-sample free-contraction evaluation, initial exponent selection,
fixed-exponent MACE training and finally exponent fine-tuning with MACE
frozen. It does not yet use periodic alternating updates, distributed
multi-GPU training or a shared JIT across molecules. This module implements
the first two reference problems. No production MACE training was launched
as part of that work.

## Basis and parameters

Shared training explicitly selects `szp663_direct`, `core_primitives=6` and
spherical AOs. The public `prepare_direct_basis()` function retains its
`szp442_direct` default for other callers.

- For H, the target is 6s2p primitives → 1s1p, giving 4 contracted AOs and
  12 pool functions.
- For first-row p-block elements, the valence and polarization shells use
  6s6p3d → 1s1p1d, giving 9 contracted AOs and 39 pool functions.
- C/N/O/F each retain one fixed core s contraction with six primitives,
  for a total of 10 contracted AOs and 40 mixed-pool functions per atom.
- **Fixing the core basis parameters leaves all electrons active.** All
  electrons participate in the same RHF calculation.
- Optimize the contraction coefficients independently for each atom and
  active shell. The m components of a given l share radial coefficients.
  Free contraction imposes no equality constraint on chemically equivalent
  atoms and involves no MACE training.

The existing `primitive_basis()` also decontracts core shells. This workflow
uses `integrals.pool.active_pool_basis()` to decontract only shells with
`slot >= 0`. Fixed core blocks use the identity matrix in the pool-to-compact
transformation. Normalization and active blocks reuse `contraction_matrix()`,
avoiding duplicate Gaussian normalization. The procedure does not apply
ordinary PCA to the raw coefficients.

## Stage A — Candidate pools

Exponents are shared by `(element, l, shell_role)`. Let μ be the mean of
the logarithms of the reference exponents and d the offsets from that mean.

```text
log(alpha_p) = μ + scale + exp(log_spacing) * d_p
```

Zero parameters recover the original pool. The overall scale and spacing
can vary independently while all exponents stay positive. Core exponents
and coefficients remain fixed. Initialization rejects duplicate exponents
and inconsistent shared pools.

Each exponent update recomputes native integrals and converges all-electron
RHF. Gradients use the existing implicit SCF response and native exponent
derivatives. Geometry and the auxiliary basis stay fixed. The pool overlap
matrix must be positive definite, with a minimum eigenvalue above `1e-10`
and a condition number at most `1e10`. The workflow rejects violations
without silently discarding directions or changing solvers.

Calibration minimizes the mean SCF energy with explicit sample weights.
The default trial restricts both logarithmic parameters to `[-0.15, 0.15]`.
This local search cannot establish global optimality.

## Stage B — Free contraction

For each candidate and molecule, cache the mixed-pool S, h and packed DF
factors. Optimize the active contraction coefficients independently while
keeping the core and target AO count fixed. The transformation is

```text
S_c = T.T @ S_pool @ T
h_c = T.T @ h_pool @ T
B_c[Q] = T.T @ B_pool[Q] @ T
```

The cache excludes the full four-index ERI tensor. Both representations use
the same DF auxiliary basis, metric and Hamiltonian. Start from the current
template contraction and perturbations generated with a fixed seed. Record
each result and keep the lowest valid energy. Optimization uses Adam with
explicit backtracking to ensure energy descent. Accept candidate parameters
and Adam state only after checking SCF convergence, stability and gradient
finiteness. Retain the accepted state on failure.

Report `max_steps`, `rejected` and `converged` separately. A finite number
of free-contraction steps gives an attainable local energy and cannot
establish the optimal contraction limit. The uncontracted energy also
depends on the SCF solution branch. If the energies appear in reverse order,
the workflow raises an error and leaves the difference unclipped.

## Initial reference systems

`data/pool_pilot.json` gives idealized geometries in Å for H2, CH4, NH3,
H2O, HF and CO. All are neutral with `spin=0` and weight 1. These systems
are independent of GMTKN55 and cannot establish property accuracy or
transferability. Use RHF, `def2-universal-jkfit` and float64. Energies are
in Hartree. The workflow rejects open-shell atoms, ions and other electronic
states instead of silently substituting an RHF calculation.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
python -m gradscf.model.nnao.workflows.pool_calibration \
  --output-dir artifacts/pool-pilot \
  --calibration-steps 20 --contraction-steps 300 --starts 3
```

Select a smaller subset with `--ids H2 H2O` or replace the reference problems
with `--references file.json`. The output directory must be empty to protect
previous results. Each optimization checkpoint stores parameters, gradients,
Adam state, the starting point and provenance. This command runs stages A
and B only. Stage C uses the separate entry point below.

For larger reference sets, use `JAX_PLATFORMS=cuda,cpu` and add
`--scf-platform cuda`. The CPU handles native integrals, the auxiliary
metric and exponent VJPs. Integrals move to the GPU for SCF and implicit
response, and integral cotangents return to the CPU. Free contraction reuses
fixed integrals on the selected device. A CUDA request fails explicitly if
no GPU is available.

This arrangement avoids exhausting Linux `vm.max_map_count` with compiled
CPU SCF programs. Increasing the host memory allocation alone leaves that
limit unchanged. The fixed-exponent MACE execution path and convergence
thresholds stay the same. The files `phase.json`, `ensemble-progress.json`
and `timings.json` record the current phase, the active system and completed
timings to help diagnose interrupted runs.

## Recording results and choosing a pool

Outputs include a shell-by-shell basis inventory, shared parameters, hashes
of the native library and source, directional finite differences for
exponents, checkpoints for each starting point and energies for uncontracted,
template and freely contracted bases. Network energies and differences are
marked unevaluated. The template energy cannot stand in for a MACE result.

Time preparation, the first call including compilation, warm calls and the
full optimization separately. When available, psutil samples process RSS
every 20 ms. Its observed peak can miss brief allocations and does not
measure GPU memory. Missing measurements are recorded as null.

Choose a pool using the energy and stability of the thoroughly optimized
compact basis. A lower uncontracted energy alone is insufficient. The
workflow always writes `selected_initial_pool: null` and leaves production
exponents unchanged. Dipole moments, polarizabilities and BSSE require
separate validation.

## Stage C — Training MACE with the selected exponents fixed

Save the selected candidate as `candidate-exponents.json`. For each
`(element,l,role)` channel, include the original and candidate absolute
exponents in Bohr⁻² and the scale and spacing parameters in
`parameters.keys/values`. Loading cross-checks the original primitive order
and absolute candidate values while keeping the core unchanged. The file is
an explicit training input and leaves the public basis template untouched.

```bash
export PYTHONPATH="$PWD/src:$PWD/src/gradscf/model/nnao/vendor/mace-jax"
python -m gradscf.model.nnao.workflows.fixed_pool \
  --candidate path/to/candidate-exponents.json \
  --cache-dir artifacts/fixed-pool-cache \
  --output-dir artifacts/fixed-pool-train --epochs 5 --platform cpu
```

Use `--platform cuda` for GPU training. The CPU still prepares the native
cache. Projection, MACE and SCF run on the requested JAX device.
The cache supports `--storage device/host/mmap` and retains packed DF
factors without four-index ERIs. Reuse of a cache path fails if exponents,
core coefficients, the auxiliary basis or the native library differ.

By default the loss averages RHF total energies with equal weights over the
same six neutral singlets. Each epoch visits every structure, averages the
gradients and updates the shared MACE model once. The network predicts the
full raw contraction coefficients. Initialization uses the normalized
reference contraction of the current template. Subsequent updates have no
fixed baseline residual. Exponents stay outside the optimizer. Gradients
flow only through implicit SCF, JAX integral contraction and MACE.

Before training, the entry point checks directional finite differences of
network parameters for each molecule (step `1e-4`, absolute tolerance `2e-6`,
relative tolerance `2e-5`) and verifies warm-call consistency of energies
and gradients. SCF tolerances are `1e-12 Eh` for energy, `1e-10` for density
and `1e-9` for the orbital residual. Implicit GMRES uses `1e-8`. Any invalid
sample rejects the entire update. No sample is skipped and the accepted
Adam state remains intact.

Both signs of the finite difference reuse the warmed energy and gradient
executable and discard the extra gradient. This avoids compiling a separate
energy-only SCF program for each molecule. The file `phase.json` distinguishes
cold calls, warm calls, directional checks and training. The workflow writes
`gate-progress.json` after each molecule's directional check and `timings.json`
after each major phase. Directions include only parameters marked trainable
in NNX metadata. Both perturbations and Adam leave constants unchanged.
The checkpoint identity records the mask and trainable parameter count.
Flat state and Adam serialization retain their existing structure.

To resume, use the same inputs, source and directory with
`--resume --epochs <target-total-epochs>`. The workflow first recomputes
the accepted checkpoint's energy and gradient. The file `last.npz` holds
the latest valid state and `best.npz` the state with the lowest mean energy.
Both contain parameters, gradients and Adam state. The full identity includes
the exponents. The files `gate.json`, `metadata.json` and `timings.json`
record numerical checks, provenance and per-phase timings with sampled RSS,
respectively. This entry point does not yet include stage D. A short
successful run leaves full MACE optimization and property validation open.
