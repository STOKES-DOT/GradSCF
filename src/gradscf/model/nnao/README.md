# NNAO Model

NNAO uses MACE to predict radial Gaussian contraction coefficients conditioned
on the molecular environment. GradSCF assembles the contracted basis, evaluates
the integrals, solves SCF, and differentiates the converged energy. The native
integral kernels and implicit SCF solver are shared with the rest of GradSCF.
The pinned MACE implementation is in [vendor/mace-jax/](vendor/mace-jax/).
Its `UPSTREAM.json` records the upstream revision and file hashes, with the
original licenses alongside the source.

## Module responsibilities

### Basis, network, and runtime

| Module | Responsibility |
| --- | --- |
| [`__init__.py`](__init__.py) | Public NNAO interface with lazy imports of the basis, MACE model, and workflow subpackages. |
| [`config.py`](config.py) | Model architecture, ordered element vocabulary, basis family, and shared exponent-channel configuration. |
| [`graph.py`](graph.py) | Constructs molecular MACE graphs from positions, atomic species, and neighbor topology prepared outside autodiff. |
| [`encoder.py`](encoder.py) | Adapts MACE and Flax NNX to element-specific heads that predict radial contraction coefficients. |
| [`initialization.py`](initialization.py) | Provides reference core shells, primitive exponent pools, initial contractions, and candidate-pool parameterization and binding. |
| [`basis.py`](basis.py) | Builds per-atom shell layouts and assembles differentiable, normalized contracted basis parameters through `NeuralBasis` and `DirectBasis`. |
| [`grimme.py`](grimme.py) | Supports neural contractions using the published qavg-vSZPs primitive and ECP assets. |
| [`runtime.py`](runtime.py) | Reads structures and prepares explicit numerical runtime settings, source verification, cache locations, and experiment metadata. |
| [`data/`](data/) | Bundled basis templates, reference core basis data and provenance, small calibration structures, and qavg-vSZPs basis and ECP assets. |
| [`vendor/mace-jax/`](vendor/mace-jax/) | Pinned upstream MACE-JAX implementation and licenses used by source workflows. |

### Integral execution

The [`integrals/`](integrals/) subpackage owns NNAO's integral plans, contraction
operations, parameter derivatives, and numerical caches.

| Module | Responsibility |
| --- | --- |
| [`integrals/__init__.py`](integrals/__init__.py) | Lazy public interface for integral preparation and fixed- or variable-exponent evaluation. |
| [`integrals/context.py`](integrals/context.py) | Prepares native orbital and auxiliary basis plans and fixed primitive S, h, and density-fitting (DF) data. |
| [`integrals/cache.py`](integrals/cache.py) | Builds fixed-integral cache identities and handles NPZ storage and read-only memory mapping. |
| [`integrals/pool.py`](integrals/pool.py) | Uncontracts the active primitive pool while retaining contracted core shells and constructs the pool-to-compact projection. |
| [`integrals/fixed_exponents.py`](integrals/fixed_exponents.py) | Projects fixed primitive matrices and packed DF factors into the contracted AO representation through differentiable JAX operations. |
| [`integrals/fixed_pool.py`](integrals/fixed_pool.py) | Prepares and reuses persistent mixed-pool integral caches after an exponent candidate has been selected. |
| [`integrals/variable_exponents.py`](integrals/variable_exponents.py) | Evaluates native contracted integrals and their coefficient and exponent vector-Jacobian products (VJPs). |

### Training

The [`training/`](training/) subpackage supplies the variational objectives,
gradient evaluation, optimizer updates, and checkpoint recovery.

| Module | Responsibility |
| --- | --- |
| [`training/__init__.py`](training/__init__.py) | Lazy exports of the RHF objective, native joint-training engine, Adam optimizer, and shared training loop. |
| [`training/objective.py`](training/objective.py) | Defines `BasisRHF`, which evaluates restricted-HF energies and implicit SCF gradients with diagnostics for convergence, stability, and finite gradients. |
| [`training/initial_guess.py`](training/initial_guess.py) | Provides neutral main-group atomic population densities for bounded SCF initial-guess recovery. |
| [`training/pool.py`](training/pool.py) | Defines `PoolRHF` and `FreeContractionRHF` for uncontracted-pool calibration and independent compact-contraction optimization. |
| [`training/trainer.py`](training/trainer.py) | Implements batch evaluation, MACE predictor and evaluator construction, trainable-parameter masking, Adam, and accepted-state training updates. |
| [`training/minibatch.py`](training/minibatch.py) | Runs single-pass minibatch Adam with deterministic shuffling, resumable traversal, and optional energy-based early stopping. |
| [`training/native.py`](training/native.py) | Implements `NativeJointEngine` and `JointAdam` for shared MACE and exponent gradients through native integrals and implicit RHF. |
| [`training/alternating.py`](training/alternating.py) | Alternates coefficient optimization with element-specific Powell exponent calibration and evaluates molecular energies. |
| [`training/checkpoints.py`](training/checkpoints.py) | Saves and restores accepted training states and records failed candidates separately. |
| [`training/validation.py`](training/validation.py) | Checks integral cache identities, energy and gradient consistency, directional derivatives, and training acceptance criteria. |

### Workflows

The [`workflows/`](workflows/) subpackage combines the preceding modules into
runnable experiments. Execute a workflow with
`python -m gradscf.model.nnao.workflows.<module> --help`.

| Module | Responsibility |
| --- | --- |
| [`workflows/__init__.py`](workflows/__init__.py) | Defines the workflow namespace. Calculations begin at explicit entry points. |
| [`workflows/select.py`](workflows/select.py) | Selects deterministic GMTKN55 v2 training and validation structures by composition, eligibility, size, and integral-cache budget. |
| [`workflows/validate.py`](workflows/validate.py) | Prepares caches and validates model inputs, energies, and gradients for training. |
| [`workflows/pool_calibration.py`](workflows/pool_calibration.py) | Runs stage A uncontracted-pool calibration and stage B free-contraction evaluation on reference molecules. |
| [`workflows/basis_grid.py`](workflows/basis_grid.py) | Calibrates, selects a candidate, and trains one member of the S/M/L × SZP/DZP/TZP basis family. |
| [`workflows/fixed_pool.py`](workflows/fixed_pool.py) | Runs stage C MACE training using a selected fixed exponent pool and cached integrals. |
| [`workflows/train.py`](workflows/train.py) | Trains shared MACE contraction coefficients with fixed exponents using the prepared training inputs. |
| [`workflows/joint.py`](workflows/joint.py) | Runs alternating coefficient and Powell exponent optimization. |
| [`workflows/joint_ad.py`](workflows/joint_ad.py) | Runs joint coefficient and exponent training with native automatic differentiation. |
| [`workflows/optimize.py`](workflows/optimize.py) | Optimizes contraction coefficients for an individual molecule. |

## SCF with a pretrained checkpoint

The nine published models are available in
[`checkpoint/`](../../../../reproducibility/nnao/checkpoint/), with the
architecture and calibrated exponent pool linked by the
[model index](../../../../reproducibility/nnao/models/canonical-nine.json).
Run the shared prediction once, then choose GradSCF, PySCF, or GPU4PySCF
to compute the DF-RHF energy of water with the same spherical basis.

From the repository root on `gradscf_nnao`, use an environment with the NNAO
dependencies and the chosen SCF package. Set JAX to CPU for MACE inference
so GPU4PySCF can use the GPU for SCF.

```bash
git lfs pull --include='reproducibility/nnao/checkpoint/nnao_szp_s.npz'
export PYTHONPATH="$PWD/src:$PWD/src/gradscf/model/nnao/vendor/mace-jax"
export JAX_PLATFORMS=cpu
```

### Predict the basis

```python
import json
from pathlib import Path

import jax
import numpy as np
from gradscf.data.molecule import atomic_number
from gradscf.model.nnao import build_graph, prepare_direct_basis
from gradscf.model.nnao.initialization import bind_pool_candidate
from gradscf.model.nnao.training.trainer import make_mace_predictor

jax.config.update("jax_enable_x64", True)

root = Path("reproducibility/nnao")
family = "nnao_szp_s"
entry = json.loads((root / "models/canonical-nine.json").read_text())[family]
identity = json.loads((root / entry["metadata_path"]).read_text())["identity"]
with np.load(root / "checkpoint" / f"{family}.npz", allow_pickle=False) as checkpoint:
    weights = checkpoint["parameters"]

symbols = ["O", "H", "H"]
coords = [[0., 0., 0.], [0., 0., 0.958], [0.926, 0., -0.240]]  # Angstrom
atom = list(zip(symbols, coords))
config = identity["model_config"]
initial, predict, _ = make_mace_predictor(identity["seed"], config)
assert weights.shape == initial.shape
graph = build_graph([atomic_number(s) for s in symbols], coords,
                    element_order=config["elements"], cutoff=config["cutoff"])
layout = prepare_direct_basis(atom, basis_family=family,
                              core_primitives=identity["references"]["core_primitives"])
layout = bind_pool_candidate(layout, identity["candidate"])
coefficients = predict(weights, graph)
auxbasis = identity["auxbasis"]
```

To switch models, change `family` and download the matching checkpoint.
Repeat the prediction for each new geometry.

### GradSCF

Build the native library once with `python -m gradscf.integrals._native.build`.
Use `gradient=False` for energy-only evaluation.

```python
from tempfile import TemporaryDirectory
from gradscf.model.nnao.integrals.fixed_pool import prepare_fixed_pool

row = dict(structure_id="water", symbols=symbols, coords_angstrom=coords, charge=0, spin=0)
with TemporaryDirectory() as cache_dir:
    evaluator, _ = prepare_fixed_pool(row, layout, Path(cache_dir) / "water.npz",
                                      auxbasis=auxbasis)
    energy, _, info = evaluator.evaluate(coefficients, gradient=False)
print(f"RHF energy: {energy:.10f} Eh, converged: {info['converged']}, AOs: {layout.topology.nao}")
```

### PySCF and GPU4PySCF

After [predicting the basis](#predict-the-basis), build a PySCF molecule
and run either backend below. Unique atom labels (`O0`, `H1`, `H2`) preserve
the predicted coefficients for each site, including atoms of the same element.

```python
from pyscf import gto

labels = [f"{symbol}{i}" for i, symbol in enumerate(symbols)]
shells = layout.atom_shells(layout.bind(coefficients))
mol = gto.M(atom=list(zip(labels, coords)), basis=dict(zip(labels, shells)),
            unit="Angstrom", cart=False, verbose=0)
assert mol.nao_nr() == layout.topology.nao
```

**PySCF on CPU**

```python
from pyscf import scf

mf = scf.RHF(mol).density_fit(auxbasis=auxbasis)
mf.conv_tol = 1e-12
energy = mf.kernel()
assert mf.converged
print(f"PySCF RHF energy: {energy:.10f} Eh")
```

**GPU4PySCF on a CUDA GPU**

```python
from gpu4pyscf.scf import hf

mf = hf.RHF(mol).density_fit(auxbasis=auxbasis)
mf.conv_tol = 1e-12
energy = mf.kernel()
assert mf.converged
print(f"GPU4PySCF RHF energy: {energy:.10f} Eh")
```

For this water geometry, all three calculations converged to
`-75.9226489585 Eh` with 18 spherical AOs and `def2-universal-jkfit`.
The largest pairwise difference was below `1e-12 Eh` in a run with
PySCF 2.8.0 and GPU4PySCF 1.7.0 on an NVIDIA A800.

## Running NNAO

See [ELEMENTS.md](ELEMENTS.md) for the expanded element vocabulary and original
basis-set sources. The nine basis families support explicit element lists and
`core_primitives='6-31g'`. The core s/p shells use the original six-primitive
contractions. For Ga–Kr, the core 3d shell uses the original three-primitive
single contraction, preserving single-zeta core shells. `reference` is an
alias for this core policy. Historical CHNOF runs use their frozen source.

The [pool calibration guide](POOL_CALIBRATION.md) describes the stage A/B
reference workflows. Use `workflows.pool_calibration` for those stages and
`workflows.fixed_pool` for stage C at the selected fixed pool, which optimizes
the MACE parameters alone. With `batch_size` (CLI `--batch-size 50`), each
molecule receives one energy and implicit gradient evaluation per epoch.
Adam updates use the mean batch gradient. This path performs a single pass
without startup replay, post-update candidate reevaluation, end-of-epoch
full-dataset scoring, or directional finite differences. An unconverged SCF,
failed stability check, or nonfinite gradient stops the run and preserves the
latest checkpoint and failed input. The small-sample full-batch entry point
retains its independent validation workflow.

The training loss, recorded as `online_pre_update_mean`, averages energies
from batches evaluated at different parameter updates. It represents the
online training trajectory and is excluded from automatic `best.npz` selection.
Historical full-batch best checkpoints remain available. `last.npz` stores
the updated parameters and Adam state. Its gradient corresponds to the
preceding parameters, as indicated by `gradient_update_step`. The field
`parameters_evaluated=False` identifies an update awaiting reevaluation.
Resume from the saved batch position. When resuming an older run partway
through an epoch, report the remaining batches and their actual sample count,
leaving missing training losses unreported.

From the repository root, use the upstream source snapshot in an environment
with the required dependencies.

```bash
export PYTHONPATH="$PWD/src:$PWD/src/gradscf/model/nnao/vendor/mace-jax"
python -m gradscf.model.nnao.workflows.validate --help
python -m gradscf.model.nnao.workflows.train --help
python -m gradscf.model.nnao.workflows.fixed_pool --help
python -m gradscf.model.nnao.workflows.joint --help
python -m gradscf.model.nnao.workflows.joint_ad --help
python -m gradscf.model.nnao.workflows.optimize --help
```

Production shared training verifies that MACE comes from the local snapshot.
The optional installation entry point `GradSCF[nnao]` installs MACE as a
separate dependency. Existing `tools/train_nnao_*.py` CLIs
delegate to the model-owned workflows and retain their command-line arguments.

The training code is available through library imports.

```python
from gradscf.model.nnao.training import BasisRHF, NativeJointEngine, JointAdam
from gradscf.model.nnao.integrals import prepare_native_context, native_projection
```

`BasisRHF` currently supports neutral closed-shell RHF systems. Its default
methane geometry provides a minimal demonstration. The original shared
training workflow uses the CHNOF vocabulary and `szp663_direct`/core6
configuration with the original parameter order.

## Integral and differentiation conventions

At fixed geometries and exponents, the cache contains primitive S, h, and packed
DF factors. JAX projects these integrals into the contracted AO representation
using a normalized contraction matrix. DF projection expands auxiliary-index
blocks in turn and currently requires the complete packed input and contracted
three-index output in memory.

In stage C, `FreeContractionRHF` fuses fixed-integral projection, implicit SCF,
and coefficient backpropagation into one JIT call. `evaluate_device()` keeps
coefficient gradients on the device for MACE backpropagation, while
`evaluate()` returns host arrays for free-contraction reference optimization.
Each joint energy and gradient evaluation receives the mmap-backed primitive
factors once. Stability checks run at each evaluation. Their Hessian-vector
products use occupied/virtual DF blocks equivalent to the orbital-rotation
energy Hessian, with the existing stability thresholds and escape strategy.

The native joint pathway evaluates contracted S, h, and three-center integrals
directly and computes coefficient and exponent VJPs. It reuses the auxiliary
metric when the geometry and auxiliary basis are fixed. Electron-repulsion
integrals are represented by DF factors. DF parameter differentiation currently
covers coefficients and exponents. Full force training also requires geometry
and auxiliary-basis derivatives. Exponent fine-tuning uses the native pathway,
including derivatives of contraction normalization when the raw network
outputs are frozen. Stage C restricts its fused cache to fixed exponents.

Numerical cache signatures and strict source checks identify the inputs and
implementation used for a run. Source changes require explicit parameter
recovery and revalidation before training can resume from an earlier run.

The candidate workflow supports small-sample pool calibration, free-contraction
evaluation, and fixed-exponent MACE training. Candidate exponents are loaded
from explicit JSON inputs. Stage D (exponent fine-tuning with frozen MACE)
has a native derivative pathway but is not yet integrated into the new
candidate workflow. Complete stage C/D orchestration and larger-scale cache
management require further implementation and validation.

See [NNAO.md](NNAO.md) for recorded experiments and method details and
[BASIS_GRID.md](BASIS_GRID.md) for the nine-family basis design.

## Trainable parameters and constants

The flattened MACE state includes weights and activation-normalization constants
marked `is_mutable=False`. In the original shared pilot model, 7,167 of
7,171 state values are trainable. The four constants are also stored in the
checkpoint. `training.trainer.trainable_parameter_mask()` supplies the common
mask for fixed-exponent and joint training. Both Adam updates and directional
finite differences respect the mask. The upstream model applies
`stop_gradient` to constants, so finite-difference checks must perturb only
the actual trainable parameter space.
