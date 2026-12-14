# NNAO model

NNAO uses MACE to predict contraction coefficients. GradSCF assembles the
basis, evaluates integrals with libcint and differentiates through SCF
implicitly to obtain variational energies and gradients. This directory
contains the GradSCF implementation. The upstream MACE project lives in
[`vendor/mace-jax/`](vendor/mace-jax/), together with its license and an
`UPSTREAM.json` file that records the version and per-file hashes.

## File layout

- `encoder.py` and `graph.py` define the network and its input graph.
- `initialization.py` preserves the original exponents and reference
  contraction templates with their numerical values unchanged.
- `basis.py`, `grimme.py` and `data/` provide basis assembly and physical data.
- `integrals/context.py` prepares the orbital and auxiliary plans and fixed primitive data.
- `integrals/fixed_exponents.py` implements contraction and AD in JAX for fixed exponents.
- `integrals/variable_exponents.py` evaluates native contracted integrals and VJPs for coefficients and exponents.
- `integrals/cache.py` handles primitive cache identity, NPZ files and read-only memory maps.
- `integrals/fixed_pool.py` caches the selected exponent pool with the core still contracted.
- `training/objective.py` computes the `BasisRHF` energy and checks SCF validity.
- `training/trainer.py` and `checkpoints.py` manage accepted states, optimization and restarts.
- `training/alternating.py` and `native.py` implement the two exponent update schemes.
- `training/validation.py` runs numerical checks. `runtime.py` reads data and verifies provenance.
- `workflows/` provides fixed-exponent training, alternating calibration, native joint training and validation.

## Running NNAO

[ELEMENTS.md](ELEMENTS.md) describes the extended element configurations and
original basis sources. All nine basis configurations support an explicit
element table and `core_primitives='6-31g'`. Core s and p shells retain their
original six-primitive contractions. For Ga–Kr, each 3d shell uses only the
original three-primitive contraction, keeping the core single-zeta.
`reference` is an alias for this policy. Existing CHNOF runs continue to
use their frozen source snapshots.

The [pool calibration guide](POOL_CALIBRATION.md) describes the reference
procedures for primitive pools and free contraction in stages A and B.
Run `python -m gradscf.model.nnao.workflows.pool_calibration --help` for
options. Once a candidate pool is fixed, stage C runs through
`workflows.fixed_pool` and optimizes only the MACE parameters.

With `batch_size` set (for example, `--batch-size 50`), each molecule requires
one energy and implicit gradient evaluation per epoch. Adam uses the mean
gradient of each batch. Training skips cold and warm replays at startup,
candidate reevaluation after an update, full-set scoring at the end of an
epoch and directional finite differences. An unconverged SCF calculation,
a failed stability check or a nonfinite gradient stops the run and preserves
the latest checkpoint and the failing input. Small full-set runs without
`batch_size` retain a separate validation procedure.

The training loss, `online_pre_update_mean`, averages batch energies evaluated
at different updates. It cannot measure the full-set energy of the final
parameters or automatically select `best.npz`. Previous full-set best
checkpoints remain intact. `last.npz` stores the updated parameters and Adam
state. Its gradient belongs to the previous parameters, as recorded by
`gradient_update_step`. The flag `parameters_evaluated=False` indicates that
the updated parameters have yet to be evaluated. Restarts skip batches already
processed. When resuming a legacy run partway through an epoch, the count
includes only actual samples in the remaining batches. Missing training
losses are left unreported.

With the dependencies installed, run the following from the repository root
to use the local upstream snapshot.

```bash
export PYTHONPATH="$PWD/src:$PWD/src/gradscf/model/nnao/vendor/mace-jax"
python -m gradscf.model.nnao.workflows.validate --help
python -m gradscf.model.nnao.workflows.train --help
python -m gradscf.model.nnao.workflows.fixed_pool --help
python -m gradscf.model.nnao.workflows.joint --help
python -m gradscf.model.nnao.workflows.joint_ad --help
python -m gradscf.model.nnao.workflows.optimize --help
```

Fixed-exponent minibatch training supports `early_stop_window=10,
early_stop_tolerance=1e-4` or the corresponding CLI flags
`--early-stop-window 10 --early-stop-tolerance 1e-4`. The threshold is in
Hartree. The criterion sums the absolute changes in online mean energy for
the last ten complete epoch transitions. It requires at least eleven complete
epochs and excludes partial epochs. Early stopping defaults to off. Checkpoints
store the policy and its history. The check reuses existing forward and
backward energies without extra SCF evaluations. These online means do not
measure the full-set energy at the final saved parameters.

For production training of a shared model, the provenance check requires
MACE to come from the local snapshot. `gradscf[nnao]` supplies the model
dependencies. Pin MACE-JAX separately as described in the
[NNAO installation guide](NNAO.md#mace-api-and-optional-dependencies).
Commands such as `tools/train_nnao_*.py` retain their CLI arguments and
delegate to the workflows in this package.

The training code can be imported directly without the repository's `tools/`.

```python
from gradscf.model.nnao.training import BasisRHF, NativeJointEngine, JointAdam
from gradscf.model.nnao.integrals import prepare_native_context, native_projection
```

`BasisRHF` currently supports neutral closed-shell RHF. The default methane
geometry serves as a minimal example. Shared training retains the CHNOF
systems, `szp663_direct`/core6 configuration and parameter order. The file
reorganization leaves the validated scientific scope unchanged.

## Integral and differentiation conventions

These model workflows use libcint through `gradscf.integrals` as their sole
production integral interface. Explicit array transfers connect CPU integrals
to MACE and SCF on the GPU. CPU and GPU refer to execution devices.

For fixed geometry and exponents, the cache stores primitive S, h and packed
DF factors. JAX projects these into contracted AOs using the normalized
contraction matrix. DF projection unpacks blocks along the auxiliary index.
It still requires the complete packed input and the full contracted
three-index output in memory.

In stage C, `FreeContractionRHF` combines projection of fixed integrals,
implicit SCF and the coefficient pullback in one JIT call. `evaluate_device()`
keeps the coefficient gradient on the device for MACE backpropagation.
`evaluate()` returns host arrays for the free-contraction reference optimizer.
Each energy and gradient call takes the memory-mapped cache as one set of
inputs, avoiding duplicate transfers of primitive factors for the forward and
reverse passes. Each call still checks stability. Its internal HVP uses
occupied and virtual DF blocks equivalent to the orbital-rotation energy
Hessian. The stability threshold and the strategy for escaping stationary
points are unchanged.

The native joint path computes contracted S, h and three-center integrals
directly and evaluates coefficient and exponent VJPs. It reuses the auxiliary
metric when the geometry and auxiliary basis stay fixed. It never caches the
full four-index ERI tensor. DF parameter AD here excludes geometry and
auxiliary-basis derivatives, so full force training remains unverified.
The contracted joint path rejects layouts with an ECP to avoid omitting its
Hamiltonian contribution. The existing fixed-primitive/direct coefficient
path for `qvszps` still includes the scalar ECP. Exponent and ECP geometry
derivatives remain unavailable in that workflow.

Exponent fine-tuning still uses the native path. When network outputs are
frozen, native parameter rules retain the exponent dependence of contraction
normalization. The fused stage C code never treats variable exponents as
fixed cache entries.

Both fixed-exponent and joint training target the RHF total energy.
`encoder.py` disables `compute_force` and `compute_stress` in upstream MACE.
`assemble()` maps graph coordinates to basis centers in Bohr. The training
entry points do not yet implement a force loss. Changes in geometry require
new integrals and an updated auxiliary metric. A fixed-geometry cache cannot
provide the complete geometry response.

The two-geometry checks in `tests/nnao/test_libcint_consumers.py` use a small,
randomly initialized MACE model. They cover physical basis projection,
coefficient and log-exponent finite differences, energy gradients, one Adam
step and a checkpoint round trip. These checks use no archived training
weights and leave production checkpoints unverified. The migration worktree
on 2026-10-26 lacked the original best975 checkpoint, so the corresponding
historical checks explicitly report it as missing or skipped.

The migration preserves numerical cache signatures and strict provenance
checks. Previously verified caches retain their original identity. The
complete training source identity changed during migration. To continue an
old run, restore the parameters explicitly and revalidate them. Keep the
provenance checks enabled.

Current workflows support small-sample candidate pool calibration, free
contraction evaluation and fixed-exponent MACE training with an explicitly
selected pool. Candidate JSON files leave the default basis templates
unchanged. Stage D, which freezes MACE and fine-tunes exponents, is still
separate from the new candidate pool workflow. Periodic alternating updates
are off by default. Full C/D orchestration and larger-scale cache management
still require implementation and validation.

See [NNAO.md](NNAO.md) for further experiments and method details.

## Trainable parameters and constants

The flat MACE state includes weights and activation normalization constants
with `is_mutable=False`. Of the 7171 state values in the shared model, 7167
are trainable. Checkpoints retain the other 4 constants.
`training.trainer.trainable_parameter_mask()` supplies the same mask to the
fixed-exponent and joint paths. Adam and directional finite differences must
both respect this mask. Upstream code applies `stop_gradient` to the
constants. Perturbing them in a finite difference would test a different
parameter space from the one used for training.
