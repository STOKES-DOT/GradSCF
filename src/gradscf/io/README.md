# Calculation records and restart data

The ordinary GradSCF API is silent by default. Use `gradscf.io` on the host
around eager calculations. Install `python -m pip install '.[io]'` from this
checkout for HDF5 support. Text, JSONL and the derivative wrappers can run
without h5py when `save="none"` and checkpoints are disabled.

## One calculation

```python
from gradscf import gto, io, scf

mol = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", unit="Angstrom",
            verbose=4, output="h2.log")
mf = scf.RHF(mol, chkfile="h2.chk").run()
print(mf.history["energy"])
print(mf.summary())

again = scf.RHF(mol, init_guess="chkfile", chkfile="h2.chk").run()
state = io.load("h2.chk")
print(state.energy, state.mo_coeff.shape)
```

`output` accepts a path or a writable stream. The file is opened for append.
A method's output settings override molecule settings. A recording context
owns the streams and verbosity of its children. Level 0 mutes text, 1 enables
errors, 3 includes result summaries and 4 includes SCF and training progress.
SCF histories are opt-in and contain valid cycles only. Inspect
`mf.last_record.fields` for the captured summary and `mf.timings` for the
observed time. Existing stationarity diagnostics keep their original API.
The first displayed
energy difference is unavailable. Later differences are absolute. A failed
solve can have a returned best state different from the last attempted cycle.
The two Fock evaluation counters exclude the initial guess.

The native checkpoint carries a density warm start. The method, ordered atoms,
coordinates in Bohr, charge, spin, AO representation and basis must match.
A new solve is performed. No basis projection, DIIS history, Python executable
or derivative tape is loaded. For a different model, explicitly inspect and
select compatible data. An unconverged solution cannot overwrite a valid
standalone checkpoint. `mf.save(path)` and `io.save(path, obj)` also support
export after the calculation.

## Related methods

```python
from gradscf import cc, gto, io, mp, scf

mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", unit="Angstrom", basis="sto-3g")
with io.record("lih-run", verbose=4, save="restart", timings=True) as job:
    mf = scf.RHF(mol).run()
    perturbation = mp.MP3(mf).run()
    ground = cc.CCSD(mf).run()
    triples = ground.ccsd_t()

print([(r.key, r.method, r.parent_id) for r in job.records])
state = io.load("lih-run/results.h5", key="cc_triples_0001")
print(state.reference_energy, state.triples_correction, state.total_energy)
```

Use a fresh directory for each context. Files are `manifest.json`,
`calculation.log`, `events.jsonl` and, when requested, `results.h5`.
In schema 1, `methods/<key>` contains `fields`, `history` and `arrays`.
The record index retains summaries and histories only. Read named arrays
with `io.load(path, key=key, arrays=("t1",))`. Omit the key for the last
completed record. Use `arrays=()` to skip all tensor data. Use `variables()`
or the fields on the returned snapshot to inspect its contents. All reported
electronic energies and corrections are in Hartree. Nonfinite numerical
entries in JSONL become `null`. HDF5 preserves IEEE values and complex dtypes.

| Setting | Content |
| --- | --- |
| `save="none"` | Text and JSONL only |
| `save="summary"` (default) | Compact results and observed scalar histories |
| `save="restart"` | Also store existing method-specific orbital, amplitude or CI data |
| `save="full"` | Add selected existing tensors, including available Fock matrices, MP amplitudes or scGW frequency arrays |
| `checkpoint="restart"` | Also atomically write separate method files to `checkpoints/` |

No level requests ERIs, AO grids, RDMs, oscillator strengths or other lazy
observables. Full arrays can be large. The two storage settings are independent.
Large arrays are sliced across as many dimensions as necessary to bound each
host transfer to 16 MiB. A read materializes each selected array in full.

### Warm starts

Pass a checkpoint path or a loaded `Snapshot` to `run(restart=...)`. When
reading a multi-method archive, specify the record key at the time of reading.

```python
warm_cc = cc.CCSD(mf).run(restart="lih-run/results.h5", key="cc_0001")

from gradscf import mc

with io.record("lih-mc", save="restart") as job:
    model = mc.CASSCF(mf, 2, (1, 1), spin2=0, solver="dense").run()

state = io.load("lih-mc/results.h5", key="mc_0001")
warm_mc = mc.CASSCF(mf, 2, (1, 1), spin2=0, solver="dense").run(restart=state)
```

Use a matching orbital frame and frozen space for CC. The saved cluster
amplitudes seed a fresh DIIS solve. CASSCF restores both the orbital frame
and the CI vector and checks the active space, spin sector, orthogonality and
normalization. An already stationary CASSCF input can need zero macroiterations.
These are warm starts from converged states. They do not restore intermediate
DIIS rings, line searches or a running Davidson basis.

### Iteration histories

CC, CASSCF and self-consistent molecular GW expose `obj.iteration_history`
after a recorded run. Access the same columns as `io.load(path, key).history`.
The full columns are independent of the text and event `log_interval`.

| Method | Scalar columns |
| --- | --- |
| CC | Total and correlation energies, absolute energy change, packed residual infinity norm after each update. The first change compares to the initial guess. |
| CASSCF | Energy, signed change, maximum absolute orbital gradient, CI residual and acceptance flag |
| evGW0 / evGW | Maximum absolute Dyson residual, including recertification when requested |
| qsGW | Effective Fock residual, orbital energy and density changes |
| scGW | Unmixed self-consistency residual, chemical potential, signed particle-number error |

G0W0 has no outer iteration. When a self-consistent GW driver raises after
producing residuals, the event log retains its completed cycles and the error.
Failed attempts never replace a valid checkpoint.

For a low-level Davidson solver that accepts `workload_callback`, pass
the observer explicitly. Its host timings include callback overhead.

```python
from gradscf.solvers import EigenSolverConfig, solve_hermitian

with io.record("davidson-run") as job:
    with job.davidson(name="CI roots") as observe:
        roots = solve_hermitian(matrix, config=EigenSolverConfig(nroots=2),
                                workload_callback=observe)
```

The scope summarizes applications, nominal and effective column counts,
subspace dimensions, residuals and restarts. It never calls the operator.

### Reading energies

- MP reports `reference_energy`, `corrections`, `correlation_energy` and
  `total_energy`. The same-spin and opposite-spin fields partition E2.
  E2 and E3 also appear in the order vector. Count each contribution once.
- CCSD(T) archives the base CC energy, `triples_correction` and corrected
  totals in a distinct record linked to the ground state. The CCSD object
  retains its uncorrected energy. Lambda has its own solver diagnostics.
- CIS(D) reports CIS excitation energies, the applied correction and the
  corrected excitation energies. EOM-IP and EOM-EA use signed energy differences.
- FCI and MC report differences from an available HF reference. A bare
  Hamiltonian or KS reference does not define that HF correlation energy.
- TD and BSE carry the diagnostics supplied by the selected solver. Use
  `qp_computed_mask` together with `converged_mask` for GW. Unrequested
  orbitals can carry mean-field values. X-BSE keys use twice the total spin.

## Observing derivatives

```python
import jax.numpy as jnp
from gradscf import io

x = jnp.array([0.2, 0.3])
f = lambda t: jnp.sum(jnp.sin(t)**2)
with io.record("response", save="summary", ad_verbose=4) as job:
    energy, gradient = job.value_and_grad(f, x)
    _, tangent = job.jvp(f, (x,), (jnp.ones_like(x),))
    _, pullback = job.vjp(f, (x,), jnp.ones_like(energy))
    hv = job.hvp(f, x, jnp.ones_like(x))
```

Use `job.hessian(f, x)` only when a full Hessian is intended. The wrappers
measure the requested calculation once. `job.vjp` applies one supplied
cotangent. Its forward and pullback timings include dispatch and possible
compilation. The default timing mode synchronizes the observed results.
Set `timings=False` to remove explicit timing barriers. `memory=True` reports
the process high-water mark and available GPU allocator counters on method
records. They are not stage-specific peaks.

Use `profile="detailed"` to time existing host boundaries for molecular
SCF, CC and active-space preparation. The profile splits out applicable
basis planning, grid and AO preparation, one- and two-electron work, initial
guesses, CC orbital transformations and the remaining solve. Direct J/K
and streamed AO work remain in the solver time. Stage times include JAX
compilation and synchronization and exclude archive writes. These are wall
times, not individual GPU kernel measurements. `profile="basic"` reports the
whole method. `profile="off"` disables timing. An explicit profile overrides
the `timings` flag.

### Detailed implicit response

Set `ad_verbose=5` inside [a recorded derivative](../../../examples/io/adjoint.py)
or around `Trainer.run` to observe executed adjoints in the shared checked
linear solver. Each observation has the solver, size, right-hand side count,
tolerances, true residual norm and actual validity flag. The solver evaluates
the residual for its own acceptance decision. Recording reuses that value.
GMRES also reports the number of public GMRES calls and the trial residuals
in original units, ordered as the initial incremental probe, optional batched
retry and optional incremental recovery. A zero right-hand side can require
zero attempts. These counts do not measure inner Arnoldi iterations.

The derivative summary links its child solves via `parent_id`. The
`observed_adjoint_converged` field describes only callbacks received at
runtime. Other solvers and transformed programs may have unobserved responses.
The global `adjoint_converged` status remains unknown in that case. In training,
`gradient_step=k` refers to the parameters before attempted update `k+1`.
The final loss-only evaluation emits no fabricated gradient.

Detailed observation uses a separate JAX trace per recording, ordered scalar
callbacks and an effects barrier. It can add compilation and synchronization
cost. Use `ad_verbose=0` for ordinary timing. Only the host writes the files.

Calling arbitrary JAX transforms in a recording context does not instrument
the compiler. With `has_aux=True`, a dictionary returned as auxiliary data
can supply `primal_converged` and `response_valid`. When the response
solver's status is unavailable, the derivative
record reports `unknown`. For an explicit adjoint solve, pass its existing
`LinearResult` to `job.adjoint(result)`. Finite gradients alone cannot certify
convergence. Wrap transformed functions on the outside for reliable host I/O.

SCF histories normally reach the host after the compiled loop. Opt into
`log_mode="live"` for scalar progress previews on the console or a stream.
These previews use an ordered debug callback, which can require recompilation
and synchronization. Only the returned history supplies persistent records.
`log_interval` controls displayed cycle rows. A session `callback` receives
event dictionaries. The [training API](../model/neural_xc/training/README.md)
also supports per-step callbacks and full Adam continuation with a supplied
functional and matching data.
