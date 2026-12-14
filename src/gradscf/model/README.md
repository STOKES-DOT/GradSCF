# Developing neural network models

Each model owns its network, physics integration, training code and workflows
under `gradscf.model.<name>`. Shared GradSCF modules provide integrals, SCF,
response and differentiation operators. Training and workflows stay inside each
model package. Models do not import one another's trainers.

## Module responsibilities

| Location | Responsibility |
| --- | --- |
| `config.py` and network modules | Configure the architecture, initialize parameters and run predictions. |
| Input and assembly modules | Handle units, features, symmetries and physical constraints on outputs. |
| `integrals/` when needed | Call shared kernels and manage model-specific execution, device placement and caching. |
| `training/` | Define losses, gradients, optimizers, acceptance criteria and checkpoints. |
| `workflows/` | Select data, configure runs, launch training or evaluation and generate reports. |
| `data/` | Store small required physical assets and provenance. Keep training outputs elsewhere. |
| `vendor/` when needed | Preserve upstream snapshots, licenses and provenance. Leave upstream files unchanged. |

Create directories as needed. A small model can use a single `training.py`.
Export the public interface explicitly in `__init__.py` and load optional
neural network dependencies lazily.

## Adding a model

1. **Define the physical quantity.** Specify whether the model predicts energy,
   XC energy density, basis parameters or another quantity. Document units,
   shapes, element and shell ordering, dtype and supported systems. Separate
   trainable parameters from fixed assets.
2. **Implement initialization and prediction.** Pass parameters explicitly to
   differentiable functions. Linen, NNX and pure JAX are all supported. For NNX,
   manage the graph definition, trainable parameters and nontrainable state
   separately. Importing the library must leave device selection and global JAX
   settings untouched and must neither start calculations nor read training files.
3. **Connect the model to the physics.** Use `gradscf.dft.Functional` or an
   existing XC protocol for XC models. Basis models produce `BasisParameters`.
   State whether geometry corrections enter the SCF potential. Reuse assembly
   and normalization operators to avoid double counting.
4. **Implement model-specific integral workflows.** Document cache dependencies
   and invalidation rules, packed tensor conventions, CPU/GPU transfers and
   supported derivative orders. Raise explicit errors for unsupported derivatives.
   Avoid constructing the full ERI tensor for training.
5. **Define the loss and its gradient.** Use the existing implicit or explicit
   SCF differentiation interface. Basis optimization with a fixed Hamiltonian can
   minimize the converged SCF energy. Unconstrained energy minimization is invalid
   for a learnable XC energy. Specify sample weights and normalization.
6. **Implement updates and recovery.** Define an epoch, a batch, an attempted
   update and an accepted update. Freezing a parameter group must cover both
   gradient evaluation and optimizer state. Preserve the entire accepted state
   on failure and store rejected candidates separately. A model export and an
   exact restart checkpoint serve different purposes.
7. **Provide a minimal workflow.** Use
   `python -m gradscf.model.<name>.workflows.<task>`. Thin CLI wrappers may stay
   in `tools/`. Library modules must never load Python files from `tools/`.

## Acceptance criteria

- Verify the expected physical baseline at initialization, units, shapes,
  ordering and required symmetries.
- Check the full loss gradient against directional finite differences. Force
  and response objectives also require tests of the relevant mixed derivatives.
- Run at least one real update on a small system. Compare energies, gradients
  and the next optimizer step before and after a refactor.
- Save and restore the parameter tree, nontrainable state, optimizer, random
  state and data cursor. Save or deterministically reconstruct any SCF initial
  states needed to reproduce the solution branch.
- Inject SCF failures and nonfinite gradients. Verify that neither the proposed
  parameters nor the proposed Adam state are accepted.
- Time preparation, initial compilation, warm calls, transfers and a full
  training step. Record the hardware, dtype, seed and precision.
- Keep tests in `tests/` and collect upstream snapshot tests separately from
  GradSCF regressions.

## Current entry points

- Neural XC provides `gradscf.model.neural_xc.training.Sample/Trainer` and
  organizes experiments in `gradscf.model.neural_xc.workflows`. External
  `dft.Functional` implementations can use the trainer without importing
  the built-in networks.
- NNAO uses `gradscf.model.nnao.training`, `integrals` and `workflows`.
  See the [NNAO guide](nnao/README.md). Fixed exponents, alternating Powell
  optimization and joint training with native AD remain separate, explicitly
  selected workflows. The reorganization preserves their mathematics.
- Neural D provides dispersion models and functional composition in
  `gradscf.model.neural_d`. It currently has no standalone trainer. Add any
  future training code to that package.
- AutoXC provides analytic potentials, AD fitting and candidate evaluation in
  `gradscf.model.autoxc`. The six-gene search lives in `autoxc.swarm` and
  XC100 experiments in `autoxc.workflows.xc100`. See the
  [AutoXC guide](autoxc/README.md#xc100-experiment-and-swarm).
- `gradscf.scf.forces` provides force and mixed derivative helpers for scalar
  energy functions.

## Namespace migration

- `gradscf.training` → `gradscf.model.neural_xc.training`
- `gradscf.workflows` → `gradscf.model.neural_xc.workflows`

The old top-level packages have been removed. Internal callers use the new
paths directly, with no forwarding packages.

The AutoXC XC100 experiments moved to `gradscf.model.autoxc.workflows.xc100`.
Use the frozen source snapshot for each archived run to reproduce it.
