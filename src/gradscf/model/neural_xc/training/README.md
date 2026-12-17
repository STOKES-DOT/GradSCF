# Training API

```python
from gradscf.model.neural_xc import training

data = [training.Sample(mf, energy=e_fci)]
trainer = training.Trainer(functional, params=params)
trainer.mode = 'implicit'
trainer.loss = {'energy': {'mse': 1.0, 'mae': 1.0}}
trainer.learning_rate = 0.002
trainer.run(data, steps=100)

print(trainer.params)
print(trainer.history['loss'])
print(trainer.evaluate(data))
```

The functional can be built in or a generic `dft.Functional`. `mf` is a solved
RKS/UKS object; `Sample` eagerly captures its prepared reference without rerunning
SCF. An explicit `reference = mf.to_reference()` is also accepted. This state
contains integrals, grid and initial density/orbitals. Recreate samples after
changing the source. See [public API](../../../../../API.md).
Energies use Hartree; density targets use that state's grid. Parameters may
be supplied explicitly or initialized by the functional using `trainer.seed`
(default 0). This facade retains the existing loss, SCF and differentiation
implementations. It owns JIT, Adam state, update rejection, and history.

This trainer belongs to `gradscf.model.neural_xc`. It also accepts external
`dft.Functional` energy callbacks without importing the built-in network.
NNAO maintains its own training and workflows. The former top-level
`gradscf.training` package has been removed.

## Three modes

Inverse orbital references may be supplied as
`Sample(state, inverse=reference, nuclear_repulsion=enuc)`. They use the existing
fixed_density mode, with energy MSE/MAE and optional `operator: {'mse': w}`,
`xc_potential: {'mse': w}`, `stationarity: {'norm2': w}`, or
`predicted_density: {'norm2': w}`. The XC teacher is an explicitly labeled AO
operator on the inverse reference. Ordinary samples keep their grid-potential
target semantics. See the [iKS contracts](../../../dft/iks/README.md) for units,
gauge, fractional-occupation and self-consistent-validation boundaries.

| `trainer.mode` | Forward and derivative |
|---|---|
| `fixed_density` | Evaluate at the supplied fixed state |
| `explicit` | Run the existing SCF computation and differentiate it with JAX |
| `implicit` | Run SCF and differentiate its fixed-point condition |

`explicit` is the canonical name. SCF is represented by `jax.lax.scan`, not
manually expanded into separate iteration blocks. The rename does not freeze
its density response or change the executed numerical algorithm. The shared
low-level SCF normalizer accepts historical `expl`/`unrolled` aliases and
maps them to `explicit`; new high-level Trainer configurations use only the
three names above. `impl` remains a historical low-level alias for `implicit`.

## Periodic references

The same `Sample` and `Trainer` accept solved periodic Gamma/k-point HF/KS
facades, including unrestricted and finite-temperature references. Supply an
external `dft.Functional`; its input callback receives the existing periodic
density features, k weights and lattice. The snapshot retains integral arrays
and spin/k density as PyTree data, and freezes the mesh, electron populations,
temperature and exchange convention. Later facade changes do not refresh it.

```python
sample = training.Sample(periodic_mf, energy=target_energy_per_cell)
trainer = training.Trainer(functional, params=params)
trainer.mode = 'implicit'  # fixed_density and explicit use the same interface
trainer.scf = dict(max_cycle=100, damping=.1, conv_tol_energy=1e-12,
                   conv_tol_density=1e-10, conv_tol_grad=1e-9)
trainer.adjoint = dict(tolerance=1e-10, max_iter=60)
trainer.run(sample, steps=3)
```

Periodic supervision currently supports `energy` (MSE/MAE) and spin-summed
`density` (grid MSE); density supervision requires a self-consistent mode.
Energy labels and predictions are **internal energy E per cell in Hartree**,
matching `mf.e_tot`. Finite-temperature SCF minimizes free energy, but its
entropy term is not silently included in the energy label. To train a different
thermodynamic observable, use the corresponding array API explicitly.
Per-electron normalization uses the represented electrons; per-atom normalization
uses primitive-cell atoms. k weights and quadrature weights remain distinct.

Periodic self-consistent training calls the existing full-k SCF, even if the
source used time-reversal diagonalization. Its supported controls are cycles,
damping, level shift (zero temperature), energy/density/orbital-gradient
tolerances, the shared differentiation policy and convergence requirement.
Changing molecular clipping/jitter/orthogonalization or iterate-selection
policies is rejected; their inherited defaults do not add these operations to
periodic SCF. Excitation, orbital, XC-potential/kernel and response training
targets are not yet supported by this adapter and raise explicit errors.

As for molecular external functionals, unconverged updates are rejected by
default without advancing Adam. The existing deliberate
`scf['require_converged'] = False` opt-out is retained for finite-iterate explicit
training; it does not establish a converged SCF derivative. Best-iterate history
is not recorded by the periodic solver; its unavailable diagnostics are marked
with cycle `-1` and `NaN`, rather than inferred from the final state.

See [the periodic four-layer network example](../../../../../examples/training/periodic_xc.py).

## Inputs and loss

`Sample` is a constructor for the existing validated PyTree sample record,
not a second storage format. Common labels:

```python
training.Sample(reference, energy=energy_hartree, density=density_on_grid)
training.Sample(reference, excitation_energies=gaps_hartree,
                oscillator_strengths=strengths)
```

Other optional labels are `s1_energy`, `orbital_energies`,
`orbital_occupations`, `spectrum=(grid_ev, curve)`, `xc_potential`, `xc_kernel`,
and `weight`. The physical capabilities of the chosen functional still apply;
adding a label does not create an unsupported potential/response definition.

Loss is a mapping from target to metric weights. Supported target names are
`energy`, `density`, `orbital_energy`, `s1_energy`, `excitation`,
`oscillator_strength`, `spectrum`, `xc_potential`, `xc_kernel`, and `response`.
`energy`, `orbital_energy`, `s1_energy`, `excitation`, `oscillator_strength`, and `response`
support MSE and MAE; the other targets support MSE. Unknown keys fail before
training. Default loss is `{'energy': {'mse': 1.0}}`.

For a real molecular `dft.Functional`, train the static screened density response:

```python
sample = training.Sample(reference, response=(potential_derivative, density_derivative))
trainer.mode = 'implicit'  # or 'explicit'
trainer.loss = {'response': {'mse': 1., 'mae': .1}}
trainer.run(sample, steps=5)
```

Both labels are real `(nao,nao)` AO matrices; the density derivative is spin-summed.
The perturbation is `h(t)=h(0)+t*potential_derivative` at fixed geometry. MSE/MAE
are elementwise AO matrix averages, with no basis or perturbation normalization.
Keep the AO basis, ordering, units, and perturbation convention consistent with
the labels. Different directions can be supplied as separate samples.

This loss invokes `dfpt.DFPT` on the already relaxed state and retains its model
parameter dependence. It includes the derivative of the screened response as
well as the derivative of the SCF reference. It is distinct from `xc_kernel`,
which supervises an XC kernel rather than the self-consistent density response.
DFPT requires a stationary reference, so response loss rejects `fixed_density`.
All existing three-mode objectives retain their previous behavior. History adds
`response_mse`, `response_mae`, and `response_converged`. An invalid reference or
failed response solve rejects the update without advancing Adam state.
See `examples/training/dfpt_response.py` for a four-layer MLP example.

The new facade rejects density/orbital-energy supervision in fixed-density
mode, since those objectives otherwise request SCF through the low-level
training API. Select `explicit` or `implicit` deliberately for those targets.

## SCF controls and failure handling

```python
trainer.scf = dict(max_cycle=80, damping=.2, conv_tol_energy=1e-11,
                   conv_tol_density=1e-9, require_converged=True)
trainer.adjoint = dict(tolerance=1e-9, max_iter=40, regularization=0.)
```

Options are translated into the existing numerical configuration. For external
functionals, convergence is required by default. Use
`trainer.scf['require_converged'] = False` only when finite-iterate explicit
training is intended. NaN/inf loss or gradient rejects the whole update,
including Adam state. Learning rate must be a finite positive scalar.

## State, history and evaluation

- `run(data, steps=N)` returns the same trainer. `kernel(data, steps=N)` returns
  the resulting parameters. Repeated `run` calls preserve Adam state.
- `params` contains the final weights. Replacing it, or changing learning rate,
  starts a new optimizer and history on the next operation using trainer state.
- `history` contains step 0 and metrics after each attempted update. Running
  100 steps produces 101 rows, not 100 pre-update values.
- `history['update_accepted'][0]` is None; row k>0 records acceptance of the
  preceding update. `step` counts attempts; `optimizer_step` counts accepted
  updates. A rejection leaves parameters unchanged but still produces a row.
- `loss`, `energy_mse`, `energy_mae`, `density_mse` are scalar histories;
  `energy` retains one prediction per sample. Metrics respect sample weights.
- `scf_converged` is None and `scf_cycles` is zero when no SCF was performed.
  For multiple samples, convergence requires all SCF states and cycles reports
  the largest cycle count.
- `evaluate(data)` returns current metrics without optimizing.
  `evaluate(data, mode='implicit')` gives a separate self-consistent diagnostic.
- `predict(mf)` returns `(energy, electronic_state)`.
  `predict(mf, params=other_weights)` does not replace trainable weights.

Registered array PyTrees use JIT. Legacy opaque molecule-like test/workflow
objects retain the eager shared path; the mathematical loss is the same.

## Progress and training checkpoints

```python
def report(row):
    print(f"Step {row['step']}  loss={row['loss']:.8g}", flush=True)

trainer.callback = report
trainer.log_interval = 10
trainer.checkpoint_dir = "run"
trainer.checkpoint_interval = 50
trainer.run(data, steps=100)

resumed = training.Trainer(functional, params=params)
resumed.load_checkpoint("run/last.msgpack").run(data, steps=20)
```

The callback receives a host-side dictionary for step zero, each logging
interval, the final step and rejected updates. Consecutive calls omit the
duplicate boundary. The same records feed `verbose`, `output` and an active
`gradscf.io.record` context without an additional SCF or gradient evaluation.
The scalar `energy` is available for a single sample in Hartree. For a batch,
see `history['energy']` for individual predictions.

Row k reports the current `loss`. For k > 0, `gradient_step` is k − 1.
`gradient_loss`, `param_norm` and `grad_norm` describe that previous state,
and `param_update_norm` measures the applied change. The gradient norm uses
sanitized gradients. `nonfinite_grad_fraction` counts invalid components
before sanitizing them. Step zero has no preceding update.

Set `checkpoint_dir` to write `last.msgpack` atomically at the end of a run
and optionally every `checkpoint_interval` attempts. Use
`trainer.save_checkpoint(path)` to choose a file explicitly. These snapshots
preserve parameters, Adam moments, counters, history and numerical settings.
The functional and training data stay with the caller. Restore the same model
and samples for continuation. Supply a matching `params` template to check
shapes and dtypes or reconstruct custom parameter PyTrees. The checkpoint
checks the functional class and name but cannot verify callback code or data
identity. Output settings remain local. For weights alone, use
`training.save_params_checkpoint` and `training.load_params_checkpoint`.

## Migration and reuse

The old `NeuralXCTrainer` implementation and separate `TrainingResult` carrier
were removed. Use `Trainer` and its `params`, `history`, and `metrics` attributes.
There is no parallel old/new training loop. Low-level helpers such as
`molecular_loss` and `make_molecular_train_step`, and their detailed configuration
records, remain available to advanced workflows; simple examples need not
assemble them individually.

The H2/6-31G* FCI example now imports only the `training` namespace. Three
100-update runs reproduce every recorded old total loss and energy exactly;
MSE roundoff differences are below 3e-17. The `explicit.csv` series replaces
the old label. The four-layer network and scalar objective are unchanged.
See `examples/training/h2_fci_training.py` and its recorded results.

## Validation

2026-09-28, CPU float64: **106 passed, 3 skipped, 1 deselected**, 150.50 s.
The skipped tests require unavailable jax-xc. The deselected orbital-energy
fixture failure was reproduced on the unchanged base before this refactor.
Periodic complex-to-real AD emitted existing JAX warnings; the periodic
geometry derivatives still passed their finite-difference assertions.
No full-repository or GPU execution is claimed.

```bash
PYTHONPATH=src JAX_PLATFORMS=cpu python -m pytest -q \
  tests/test_training_facade.py tests/test_neural_xc_public_api.py \
  tests/test_external_neural_xc.py tests/test_molecular_training_api.py \
  tests/test_scf_autodiff.py tests/test_scf_implicit_and_xc_energy.py \
  tests/test_training.py tests/ofdft/test_response.py \
  tests/ofdft/test_representations.py tests/pbc/test_gradients.py \
  --deselect=tests/test_training.py::test_orbital_energy_loss_uses_explicit_target_and_weights
```

All three neural-XC examples were executed. The 100-step FCI comparison is
recorded in `examples/training/h2_fci_results/api_equivalence.json`, using
commit `a9f15f4` as its reference. Every total loss and total energy matches
exactly; the largest MSE roundoff difference is 2.78e-17.
