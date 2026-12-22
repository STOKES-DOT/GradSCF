# Primitive Pool Calibration and Compact-Contraction Evaluation

The CHNOF/core6 numerical definitions below document the original small-sample
experiment. See [ELEMENTS.md](ELEMENTS.md) for the current core-shell rules for
elements in the first four periods. With `core_primitives='6-31g'`, the core
s/p shells use six primitives and the core 3d shells use three, with one fixed
contracted function per occupied radial orbital. New candidates must include
the `core_reference` policy and original data hash. Candidate and cache reuse
requires matching core definitions.

The sequential workflow consists of candidate primitive-pool calibration,
small-sample free-contraction evaluation, initial exponent selection,
fixed-exponent MACE training, and exponent fine-tuning with frozen MACE
parameters. The initial implementation focuses on the first two reference
problems. Periodic alternating updates, multi-GPU distributed training, and
shared JIT compilation across molecules are outside this workflow.

## Basis and parameters

The original shared training workflow explicitly uses `szp663_direct`,
`core_primitives=6`, and spherical AOs. The public `prepare_direct_basis()`
default is `szp442_direct`. This workflow selects its basis explicitly.

- H uses a 6s2p primitive pool contracted to 1s1p, with 4 contracted AOs and
  12 pool functions.
- First-row p-block elements use a 6s6p3d valence/polarization pool contracted
  to 1s1p1d, with 9 contracted AOs and 39 pool functions.
- C, N, O, and F also retain a fixed core s contraction of six primitives,
  giving 10 contracted AOs and 40 mixed-pool functions per atom.
- Fixed core basis parameters retain all electrons in the same RHF SCF.
- Optimize the contraction coefficients independently for each atom and
  active shell. The m components of a given angular momentum l share the
  radial coefficients. Free-contraction optimization permits independent
  coefficients for chemically equivalent atoms. Each free-contraction
  optimization operates directly on the coefficients.

The generic `primitive_basis()` expands every shell, including the core.
`integrals.pool.active_pool_basis()` expands only shells with `slot >= 0`.
Fixed core blocks use the identity matrix in the pool-to-compact transformation.
Normalization and active blocks use the shared `contraction_matrix()`
implementation and the Gaussian basis metric.

## Stage A — Candidate primitive pool

Exponents are shared by `(element, l, shell_role)`. Given the mean μ of the
reference log exponents and their offsets d, use the parameterization

```text
log(alpha_p) = μ + scale + exp(log_spacing) * d_p
```

Zero parameters recover the original pool. Scale and exponent spacing vary
independently, and the exponents remain positive. Core exponents and
contraction coefficients stay fixed. Initialization rejects duplicate
exponents and inconsistent shared pools.

Each exponent update recomputes native integrals and converges the all-electron
RHF solution. Gradients use the existing implicit SCF solver and native
exponent derivatives, with fixed auxiliary basis and geometry. The pool overlap
matrix must be positive definite, with a minimum eigenvalue above `1e-10`
and condition number at most `1e10`. Invalid directions fail explicitly.

Candidate calibration minimizes the mean SCF energy with explicit sample
weights. The default trial bounds for the two log parameters are
`[-0.15, 0.15]`, which define a local candidate search.

## Stage B — Free contraction

For each candidate and molecule, cache the mixed pool's S, h, and packed DF
factors. Optimize the active contraction coefficients independently while
preserving the fixed core and target AO count. The projection is

```text
S_c = T.T @ S_pool @ T
h_c = T.T @ h_pool @ T
B_c[Q] = T.T @ B_pool[Q] @ T
```

The cache uses the DF representation of the electron-repulsion integrals.
The DF auxiliary basis, metric, and Hamiltonian are consistent between the two
representations. Starting points include the current contraction template and
perturbations with deterministic seeds. Record each starting point and retain
the lowest valid energy. The optimizer uses Adam and backtracking based on
energy decrease. Accept candidate parameters and Adam state only after the SCF,
stability, and finite-gradient checks pass. Failed candidates preserve the
accepted state.

The results distinguish `max_steps`, `rejected`, and `converged`. Finite-step
free-contraction results describe attainable local solutions. Uncontracted
energies also depend on the SCF solution branch. A violation of the variational
energy ordering raises an error and retains the original energy differences.

## Initial reference systems

`data/pool_pilot.json` explicitly records idealized H2, CH4, NH3, H2O, HF, and
CO geometries in Å, with unit weights, neutral charge, and `spin=0`. These
geometries form a manually specified calibration reference set outside
GMTKN55. Property and transferability
validation requires separate calculations. Use RHF, `def2-universal-jkfit`,
float64, and energies in Hartree. This workflow accepts neutral closed-shell
systems and explicitly rejects open-shell atoms, ions, and other electronic
states.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
python -m gradscf.model.nnao.workflows.pool_calibration \
  --output-dir artifacts/pool-pilot \
  --calibration-steps 20 --contraction-steps 300 --starts 3
```

Use `--ids H2 H2O` to select a smaller subset and `--references file.json`
to supply different reference problems. The output directory must be empty
to protect existing results. Each optimization checkpoint stores parameters,
gradients, Adam state, the starting point, and provenance. This command
performs stages A/B. Stage C has its own entry point below.

For larger reference sets, use `JAX_PLATFORMS=cuda,cpu` and
`--scf-platform cuda`. Native integrals, the auxiliary metric, and exponent
VJPs run on the CPU. Transfer the integrals to the GPU for SCF and implicit
response, then return their cotangents to the CPU. During free contraction,
reuse the fixed integrals on the selected device. A CUDA request requires an
available GPU and fails explicitly otherwise.

The GPU SCF path avoids exhausting Linux's `vm.max_map_count` through large
numbers of CPU SCF compilation artifacts. The mapping limit is independent
of the host-memory allocation. Fixed-exponent MACE calculations use the
same computation path and convergence thresholds. The `phase.json`,
`ensemble-progress.json`, and `timings.json` files record the current stage,
the system being processed, and completed timings to help locate failures.

## Records and pool selection

Outputs include the shell-level basis specification, shared parameters, native
library and source hashes, directional finite differences for exponents,
checkpoints for each starting point, and the uncontracted, template, and
free-contraction energies. Network energy and network error are marked as
uncomputed until MACE has been evaluated.

Record preparation, first calls including compilation, warm calls, and complete
optimization separately. The optional psutil measurement samples process RSS
every 20 ms and reports the maximum sampled value. Missing measurements are
recorded as null. GPU memory usage requires separate measurements.

Choose the final candidate based on the optimized compact energy and
stability, using the uncontracted energy as a reference. The workflow outputs
`selected_initial_pool: null` pending explicit candidate selection.
Dipole moments, polarizabilities, and BSSE require independent validation.

## Stage C — MACE training at selected fixed exponents

Save the selected candidate as `candidate-exponents.json`, containing the
original and candidate absolute exponents (Bohr⁻²) for each
`(element,l,role)` channel, together with the scale and spacing parameters
in `parameters.keys/values`. Loading cross-checks the original primitive
ordering and candidate absolute values and preserves the fixed core.
The candidate file is an explicit input to the run.

```bash
export PYTHONPATH="$PWD/src:$PWD/src/gradscf/model/nnao/vendor/mace-jax"
python -m gradscf.model.nnao.workflows.fixed_pool \
  --candidate path/to/candidate-exponents.json \
  --cache-dir artifacts/fixed-pool-cache \
  --output-dir artifacts/fixed-pool-train --epochs 5 --platform cpu
```

Use `--platform cuda` for GPU training. Native cache preparation takes place
on the CPU. Projection, MACE, and SCF run on the requested JAX device.
The cache supports `--storage device/host/mmap` and stores packed DF factors.
An existing cache requires matching exponents, core coefficients, auxiliary
basis, and native library.

By default, training uses the same six neutral singlet reference systems and
their equally weighted RHF total energies as the loss. The full-batch workflow
visits every structure per epoch and updates the shared MACE model once using
the mean gradient. The network outputs complete raw contraction coefficients,
initialized from the normalized reference template. Subsequent predictions
are direct coefficient predictions. Exponents remain fixed throughout the
optimizer updates. Backpropagation passes through implicit SCF, JAX integral
contraction, and MACE.

The full-batch validation entry point first checks directional derivatives
for network parameters in each molecule, with step `1e-4`, absolute tolerance
`2e-6`, and relative tolerance `2e-5`. It also verifies warm-call energy and
gradient consistency. SCF uses an energy tolerance of `1e-12 Eh`, a density
tolerance of `1e-10`, and an orbital residual tolerance of `1e-9`. The
implicit GMRES tolerance is `1e-8`. Any invalid sample rejects the entire
candidate update and preserves the accepted Adam state.

Positive and negative finite-difference perturbations reuse the warmed
energy-and-gradient executable and discard the extra gradients, avoiding a
separate energy-only SCF executable for each molecule. `phase.json` records
cold calls, warm calls, directional checks, and training. `gate-progress.json`
is written after each molecule's directional check, and `timings.json` is
saved after each major stage. The checks perturb only the parameters marked
trainable by NNX metadata, and Adam respects the same mask. The checkpoint
identity records this mask and the number of trainable parameters, using
the existing flattened state and Adam serialization formats.

To resume this full-batch workflow, use the same input, source, and output
directory with `--resume --epochs <target_total_epochs>`. Reevaluate the
accepted checkpoint's energy and gradient first. `last.npz` stores the
latest valid state, and `best.npz` stores the state with the lowest average
energy. Both include parameters, gradients, and Adam state, with exponents
stored in the full checkpoint identity. `gate.json`, `metadata.json`,
and `timings.json` record numerical checks, provenance, and timings with
sampled RSS. The entry point currently implements stage C. Full optimization,
stage D integration, and property validation require further work.
