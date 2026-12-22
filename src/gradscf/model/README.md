# Neural Network Model Development

Each model maintains its network, physics interface, training code, and
workflows within `gradscf.model.<name>`. The shared GradSCF modules provide
integrals, SCF, response, and differentiation operators. Training and workflow
implementations belong to their respective models, and trainers are independent.

## Module responsibilities

| Location | Responsibility |
| --- | --- |
| `config.py` and network modules | Architecture, parameter initialization, and network predictions |
| Input and assembly modules | Units, features, symmetry, and physical constraints on predictions |
| `integrals/`, when needed | Model-specific integral execution, device placement, and caching through shared integral kernels |
| `training/` | Losses, gradients, optimizers, acceptance criteria, and checkpoints |
| `workflows/` | Data selection, run configuration, training and evaluation entry points, and reporting |
| `data/` | Small required physical assets and their provenance |
| `vendor/`, when needed | Pinned upstream dependencies, with their original source and licenses |

Create directories according to the complexity of the model. A small model can
use a single `training.py` file. Export public interfaces explicitly in
`__init__.py` and load optional neural-network dependencies lazily.

## Creating a model

1. **Define its physical role.** Specify the predicted quantity, such as energy,
   XC energy density, or basis parameters, together with units, shapes,
   element and shell ordering, dtype, and supported systems. Identify trainable
   parameters and fixed assets.
2. **Implement initialization and forward evaluation.** Pass parameters
   explicitly to differentiable functions. Linen, NNX, and pure JAX are all
   supported approaches. Manage the NNX graph definition, trainable parameters,
   and nontrainable state separately. Configure devices and JAX settings,
   initiate calculations, and read training files through explicit entry points.
3. **Implement the physics interface.** Use `gradscf.dft.Functional` or the
   existing XC protocol for XC models. Basis models produce `BasisParameters`.
   Geometry-dependent corrections declare whether they contribute to the SCF
   potential. Reuse the existing physical assembly and normalization routines
   to avoid double counting.
4. **Implement model-specific integral workflows.** Document cache dependencies,
   invalidation criteria, packed tensor conventions, CPU/GPU boundaries, and
   supported derivative orders. Report unsupported derivatives explicitly as
   errors. Use compressed integral representations for training.
5. **Define the loss and gradients.** Differentiate SCF through the existing
   implicit or explicit interfaces. Basis optimization at a fixed Hamiltonian
   can minimize the converged SCF energy variationally. Learnable XC energies
   require a constrained or reference-based training objective. Specify sample
   weights and normalization.
6. **Implement updates and recovery.** Define epochs, batches, attempted updates,
   and accepted updates. Freezing a parameter group must cover gradient
   evaluation and optimizer state. On failure, preserve the complete accepted
   state and save the failed candidate separately. Provide inference exports
   and checkpoints for exact training resumption.
7. **Provide a minimal workflow.** Use
   `python -m gradscf.model.<name>.workflows.<task>`. Keep any CLI in `tools/`
   as a thin wrapper around the library.

## Acceptance criteria

- Initialization reproduces the expected physical baseline, with the correct
  units, shapes, ordering, and required symmetries.
- Validate the complete loss gradient using directional finite differences.
  Force or response training also requires checks of the relevant mixed
  derivatives.
- Perform at least one real parameter update on a small system and compare the
  energy, gradient, and next optimizer update before and after a refactor.
- Checkpoint recovery preserves the parameter tree, nontrainable state,
  optimizer, random state, and dataset traversal position. Record or
  deterministically reconstruct SCF initial states where they determine the
  SCF solution branch.
- Inject SCF failures and nonfinite gradients to confirm that the accepted
  parameters and Adam state remain intact.
- Measure preparation, first compilation, warm calls, transfers, and complete
  training steps. Record hardware, dtype, random seeds, and numerical accuracy.
- Place project tests in `tests/` and collect upstream snapshot tests separately.

## Current entry points

- Neural XC uses `gradscf.model.neural_xc.training.Sample` and `Trainer`, with
  experiment orchestration in `gradscf.model.neural_xc.workflows`. External
  `dft.Functional` implementations can use the same trainer directly.
- NNAO uses `gradscf.model.nnao.training`, `integrals`, and `workflows`.
  The fixed-exponent, alternating Powell, and native-AD joint optimization
  workflows are selected explicitly. See the [NNAO guide](nnao/README.md).
- Neural D provides dispersion models and functional composition in
  `gradscf.model.neural_d`. Dedicated dispersion training belongs to this
  module when implemented.
- Force and mixed-derivative helpers for general scalar energies are available
  in `gradscf.scf.forces`.

## Migrated namespaces

- `gradscf.training` moved to `gradscf.model.neural_xc.training`.
- `gradscf.workflows` moved to `gradscf.model.neural_xc.workflows`.

Use these model-specific interfaces in all project callers.
