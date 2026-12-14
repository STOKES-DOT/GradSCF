# Shared SCF/DIIS solver implementation and validation report

Updated 2026-11-04. Work branch `perf/bse-tddft-grid3-20261101` started at `709e4ea`. The implementation remained in an isolated worktree with no merge or push. The original release worktree and user edits were preserved.

**The shared solver, listed CPU/AD regressions and strict phenanthrene cases were complete. The formal 60-system matrix was still running.** Neutral phenanthrene had a single before/after timing on the same node. The legacy cation calculation failed to converge, precluding a valid speed ratio. Overall memory savings and GPU numerical correctness remained unverified. The atomic initial guess performance ablation had yet to start.

## 1. Methods and implementation

### 1.1 Versions, environment and scope of evidence

The frozen production candidate archive `/tmp/gradscf-scf-candidate-precision-20261102.tar.gz` had the following SHA256 digest.

```text
91fdbb6eefaac9048fda3132f504a4d85da9ab3e9d555b4f9f00c0a14b986516
```

The original remote directory was `jy_gpu_2:~/private/homefile/gradscf-scf-solver-20261102/candidate-precision/`. The formal matrix exposed a pre-existing GHF/GKS validation issue on 2026-11-04, prompting creation of `candidate-roundoff-20261104/`. A file-by-file comparison of `src/**/*.py` against the frozen directory found only one change, in `scf/gks.py`. Both source trees were retained. The new directory changed only the eager Hermiticity check, as described in Section 2.5. The independent harness in `harness/frozen-20261104/` still used the original frozen worker `runner-140f5dd1e3d1.py`. See `source-roundoff-20261104.json` for hashes.

The Linux native library had SHA256 `ce51d885d4b65e753b5f56863470f1f1bb9c41d4b0762e47df5128e0d0b8feb8`. Native C sources remained unchanged. The recorded environment used Python 3.11, JAX 0.10.0, NumPy 2.4.4 and PySCF 2.13.0. All quantitative tests ran under Slurm with explicit CPU affinity. The strict before/after comparisons used 64 logical CPUs on the same node, n006. The local handoff record did not identify the CPU model.

Resource limits allowed at most one concurrent allocation with 1 GPU, 64 logical CPUs and 256 GiB. The passing results reported here came from CPU runs. GPU allocation alone does not establish successful GPU execution.

### 1.2 Responsibilities of the numerical and physical layers

| File or module | Responsibility |
| --- | --- |
| `src/gradscf/solvers/scf/types.py` | Defines `SCFState`, `SCFConfig`, `SCFResult` and the metrics and history contracts. |
| `src/gradscf/solvers/scf/iterate.py` | Uses one bounded `lax.scan` for DIIS state, damping, freezing converged states, best-iterate selection and optional history. |
| `src/gradscf/solvers/scf/metrics.py` | Defines the occupation-weighted MO residual and shared convergence policy. |
| `src/gradscf/solvers/scf/orthogonalization.py` | Constructs a cutoff-protected orthogonalization factor for real spatial orbitals. |
| `src/gradscf/solvers/nonlinear/diis.py` | Reuses the existing canonical DIIS ring buffer and normalized Gram solve. |
| `src/gradscf/scf/iteration.py` | Adapts restricted and unrestricted densities, occupations, level shifts, history selection and J/K caching. |
| `src/gradscf/scf/{rks,uks,gks}.py` | Preserves each method's Fock, XC and integral construction and calls the shared iterator. RHF/UHF/GHF reuse the corresponding family implementations. |
| `src/gradscf/scf/differentiable.py` | Routes the existing fixed-density, explicit-scan and implicit differentiation workflows through the shared adapter. |
| `src/gradscf/scf/init_guess.py` | Provides an optional initial guess from superposed native atomic UHF densities within a limited domain. |
| `tools/scf_coefficient_gradients.py` | Uses the shared restricted adapter and preserves the per-step trajectory contract. |

The numerical layer imports no electronic structure modules. Fock and energy callbacks retain control of integrals, XC, exchange and their auxiliary data. ROHF/ROKS retain their common-orbital algorithms. Only imports in adjacent utilities changed for these methods.

### 1.3 Residuals, convergence and precision

For MO coefficients \(C\), the unmodified Fock matrix \(F\) and occupations \(n_i\), the shared residual is

\[
 F^{\rm MO}=C^\dagger FC,\qquad
 g=\frac{1}{\sqrt2}\left\|F^{\rm MO}_{ij}(n_j-n_i)\right\|_F.
\]

The norm includes all leading spin dimensions. It reduces to \(2\|F_{vo}\|\) for integer restricted occupations and to the combined norm of the occupied–virtual blocks of both spins for unrestricted occupations. Generalized single occupations follow the spinor convention. The residual retains rotations between orbitals with unequal fractional occupations and uses the conjugate transpose for complex arrays. DIIS still constructs errors from the AO metric commutator. Concatenating the real and imaginary parts of complex errors yields a real metric. The convergence check always uses the unmodified Fock matrix at the candidate density.

By default, the absolute energy change, AO density RMS and orbital gradient must all fall below their respective thresholds. D, C, MO energies, total energy, Fock matrix and metrics must all be finite. Convergence requires at least one previous cycle. `conv_tol=0` preserves fixed-cycle execution. A zero density threshold in strict residual mode also preserves fixed-cycle training. The optional energy-only mode retains all finiteness checks.

When incremental direct J/K passes the preliminary convergence check, the solver rebuilds J/K and the Fock matrix from the same density and checks convergence again. A failed check resumes the scan. The R/U/G families retain their original DIIS start cycles and the order of damping and level shifts. A shared rule handles nonfinite history entries, ensuring the returned state matches its cycle and RMS metadata and surfacing failure when the entire history is invalid.

Built-in real spatial R/U forward calculations use a new orbital factor. When \(S-\epsilon I\) is positive definite, \(S=LL^T\) and \(X=L^{-T}\), so \(X^TSX=I\). Otherwise, the original truncated symmetric inverse square root applies. The default is \(\epsilon=10^{-10}\). The global `inverse_sqrt` and the symmetric orbital frame in DifferentiableSCF remain unchanged. Away from truncation, the positive-definite transformation is equivalent to the generalized eigenproblem. The algorithm switches branches near the cutoff. Small derivative tests cannot establish smoothness across arbitrary crossings.

Energy changes still use differences between exact energy callback results. The shared API supports an optional `energy_change` callback. Production code retains the original opaque and neural XC energies without introducing a quadratic approximation.

### 1.4 AD, memory and the optional initial guess

Physical arrays, model parameters and auxiliary PyTrees remain dynamic JAX dependencies. The shared scan introduces no new `stop_gradient`. Fixed-density calculations, explicit reverse scans and the existing implicit reverse path remain available. Validation covers the listed JVP/VJP/HVP, mixed geometry and force-loss derivatives, and NNAO parameter and metric responses. Other combinations of methods, integral backends, geometries and models require separate verification.

Routine forward calculations retain only scalar histories. Training iterate selection and trajectory analysis can explicitly request D/C/ε histories. DIIS history, current and best states and auxiliary J/K data still require memory. Explicit reverse mode may also retain scan intermediates. These results cannot establish that AD memory is independent of iteration count. Preparation dominated total RSS in the strict large-system tests, with no evidence of an overall memory reduction.

`init_guess='atom'` superposes native isolated-atom UHF density blocks and scales them to the molecular charge and spin. This UHF superposition lacks the spherical averaging of PySCF SAD. The LRU cache holds up to 128 immutable NumPy constants keyed by the original basis shells and native SHA256. On a cold cache, concrete evaluation within the outer geometry JIT prevents caching tracers. The budget check includes resident molecular storage. Support covers H–Ar and six validated named all-electron basis families, STO-3G, 3-21G, 6-31G*, cc-pVDZ, def2-SVP and def2-TZVP. The implementation explicitly rejects ECPs, ghost or modified nuclear charges, raw or trainable bases and other unsupported inputs. The default hcore guess and existing model basis paths remain available. A separate ablation is still needed to measure the performance impact.

### 1.5 Formal comparison protocol and execution controls

The frozen [plan-v2](plan-v2/run_plan.json) includes 60 physical systems, with 12 assigned to each primary basis set across STO-3G, 6-31G*, def2-SVP, cc-pVDZ and def2-TZVP. It does not cover the full 60×5 Cartesian product. Systems range from 5 to 150 atoms and span 15 non-noble-gas elements from H–Ar. SVWN, PBE, PBE0 and CAM-B3LYP each have 15 primary systems. All use Cartesian AOs, CPU float64 and DFT grid level 3.

Five idealized hydrated cations cover Li/Be/Na/Mg/Al. The largest capacity test contains 150 atoms, combining the 144-atom RAP structure with two distant water molecules. These inputs use constructed benchmark geometries without experimental or optimization provenance. See the [fixture manifest](../../../benchmarks/probes/scf_solver/fixture_manifest.json) and [catalog](../../../benchmarks/probes/scf_solver/FIXTURE_CATALOG.md) for PubChem/RCSB CCD sources and file hashes of the other inputs.

The plan registers 858 unique workers (429 per engine), including 720 in the primary scope. Of these configurations, 684 request a single run and 174 request a cold run plus 3 repeats with new objects. Summing `repeats` gives a planned allowance of 1380 calls. Deduplication allows representative cross-basis and cross-XC controls to share configurations with primary cases. Workers classified as NA or unsupported or stopped by resource prechecks may use less than their allowance. Configuration inspection identifies 20 open-shell RHF/RKS workers expected to be NA and 17 GradSCF GKS-RSH workers expected to be unsupported. These are expected classifications only.

The standard matrix requires \(|\Delta E|<10^{-10}\) Ha, density RMS \(<10^{-8}\) and \(g<10^{-7}\). The PySCF callback checks the same three conditions, including its final extra cycle. The paired energy threshold is \(10^{-7}\) Ha. Small R/U cases (≤128 AOs) use conventional packed integrals, larger R/U cases use RI with an explicit weigend auxiliary basis, and RSH R/U cases are registered for direct evaluation. GHF/GKS retain the supported packed path and resource limits. RI comparisons check the physical approximation, AO dimension and Naux separately from calculations without auxiliary fitting.

PySCF may retain ordinary s8 ERIs and build long-range exchange directly. The runner records the actual strategy, such as `packed_plus_range_direct`, and the bytes of retained ERIs. Pairs with matched physical tasks, compatible dimensions/Naux and passing energies but different implementation strategies receive the label `matched_task_different_strategy`. These ratios compare end-to-end facade workflows. They cannot isolate SCF kernels or compare identical algorithms.

`scf_facade_seconds` includes construction of new molecular and method objects, integral and grid preparation, SCF/JIT and synchronization. Imports, preliminary basis sizing, final diagnostics and state file I/O fall outside this interval. The whole-worker wall time and RSS guard cover those additional tasks. Warm samples use new objects at the same geometry in the same process, allowing program reuse. Only pairs in which both workers request a single run qualify for whole-process ratios. The total process time of a four-run worker spans multiple SCF calculations.

Each worker uses `max_memory=180000` decimal MB and a 200 GiB RSS guard. Small and large cases use CPU8 and CPU64, respectively, with per-facade limits of 1800 s and 6000 s. The whole-worker limit is `repeats × per-run limit + 120 s`. The records identify which timeout applied. The controller runs configurations sequentially in the existing allocation and defers cases with insufficient time remaining. It requests no extra resources. On resumption, immutable guard and worker records reconstruct `.run.json`. Legacy logs without process records remain uncertain pending manual verification before any retry. Acceptance requires a successful guard, terminal status ok, all requested repeats and a scientific pass on every repeat. Earlier successes cannot mask later failures.

## 2. Results obtained

### 2.1 Required CPU regressions for the frozen production candidate

| Final test group | Reported passes | Time / s | Coverage |
| --- | ---: | ---: | --- |
| core / complex / AD / representation / adjacent RO | 99 | 84.36 | Shared numerical layer, six methods, precision and boundaries with related algorithms |
| optional atomic guess | 20 | 25.74 | Public entry points, caching and budgets, named basis restrictions and cold geometry JIT/FD |
| neural / force | 11 | 143.76 | Neural and custom XC, supported forces and mixed derivatives |
| NNAO | 8 | 64.26 | Supported parameter, RI metric and HVP fixtures |
| small MACE | 1 | 20.25 | Two-geometry update and checkpoint fixture |

Another 12 neural guard and streamed mixed-AD regressions passed in 47.78 s. The original harness metadata group passed 7 tests in 0.10 s. These counts exclude the earlier 83 baseline tests, 120 first-candidate tests and exploratory groups. They cover only subsets of the suite. For the 2026-11-04 patch, 23 GHF/GKS tests passed in 16.53 s, including previously counted tests. Counting all 23 as new passes would duplicate earlier results. The corrected record and summary metadata group passed 8 tests in 0.11 s.

An earlier combined neural process aborted with ABRT during compilation. The required cases later passed in separate groups in fresh processes. That result confirms the listed groups can run successfully, leaving the broader compilation issue unresolved. An exploratory legacy DifferentiableSCF run passed 42 tests before an old test incorrectly rejected the valid `explicit` setting. The same test failed on the baseline. Checking `unknown` instead resolved the failure while preserving the production API.

The GPU-only array group stopped during CUDA/NUMA initialization with `hwloc_set_cpubind Invalid argument` in the log. It never reached a valid GPU numerical check. No GPU pass or performance conclusion is available.

### 2.2 Strict same-node before/after comparison for the cation

The archived phenanthrene radical cation geometry had 24 atoms and 564 Cartesian def2-TZVP AOs. Both runs used UKS/PBE/grid3, weigend RI, CPU64 on n006, an hcore guess and at most 200 cycles. The original stricter thresholds were retained, with an energy change of \(10^{-12}\) Ha, density RMS of \(10^{-11}\) and orbital gradient of \(10^{-10}\).

| Implementation | Cycles | Facade time / s | Final physical MO residual | Solver convergence flag | Accepted for comparison |
| --- | ---: | ---: | ---: | --- | --- |
| clean legacy baseline | 200 | 1299.5693 | about \(3.45\times10^{-11}\) | false (legacy AO residual threshold failed) | No |
| frozen precision candidate | 69 | 468.2799 | \(2.130111161582478\times10^{-11}\) | true | Passed the convergence criteria for this case |

The candidate total energy was −538.755078177922 Ha. The baseline failed its own convergence criteria despite a small physical MO residual evaluated post hoc. This precludes a valid speed ratio, so none was calculated or reported. The benchmark residual checks provide legacy API compatibility only when `solver_api='legacy'` is explicit. Production integrals have no fallback backend.

Both runs used about 9.7 GB of total RSS, with about 9.696 GB recorded for the candidate. Preparation dominated memory use. This case supports resolving the legacy residual and precision bottleneck and reaching certified convergence in fewer cycles. It provides no evidence for lower overall memory use or for generalization to other systems, functionals, basis sets or backends.

Neutral phenanthrene was also measured on the same node with the same original thresholds.

| Implementation | Cycles | Facade time / s | Final MO gradient | Scientific checks passed |
| --- | ---: | ---: | ---: | --- |
| clean legacy baseline | 82 | 493.779866 | 3.627251784058428e-11 | Yes |
| frozen precision candidate | 51 | 256.654833 | 7.313091486604222e-11 | Yes |

The energy difference was 3.61e-11 Ha. Each of two independent fresh processes contributed a single observation. Without three warm samples, the report gives no formal statistical speed ratio. The original atom ablation script stopped with the previous allocation. Neither ablation had run.

### 2.3 Six harness smoke tests

All six RKS/UKS/GKS × GradSCF/PySCF workers passed the scientific checks for methane/STO-3G/PBE/grid3 with CPU8 and an hcore guess. Paired energy differences were about \(10^{-13}\) Ha. This smoke test verified three KS layouts, scheduling across both engines and the recording path. Multiple bases and functionals, large systems and the four-run controls still require separate validation.

### 2.4 Formal matrix status

**The 60-system, 858-worker formal plan-v2 was running under allocation 115757. The allowance of 1380 registered calls describes the plan only.** At 2026-11-04T14:52:37+08, 206 unique configurations had been attempted. Of these, 188 passed scientific checks, 8 were unsupported and 10 PySCF configurations failed the final shared criteria. At least one configuration had run for each of 18 systems, without establishing complete coverage of all 18 systems. Among 85 valid energy pairs, the maximum energy difference was 3.4618e-11 Ha. The main matrix had reached systems with 5–8 atoms. Large-system validation remained outstanding. See Section 2.2 for the strict 24-atom phenanthrene comparison. Live summaries could be rebuilt in the remote `results/summary-20261104/` directory. Static snapshots reflect their capture times. No full-matrix convergence rate, stratified timings or capacity curves were available. A null `ngrid` means the grid count was unavailable.

The original log recorded cancellation of allocation 114687 at 2026-11-02T14:04:11. Allocation 114720 had also left the queue. The earlier formal matrix never started. The recovery allocation 115757 began on 2026-11-04 with NV5090×1, 64 logical CPUs, 256 GiB and 48 h. Scientific computations ran exclusively in Slurm steps. The controller tested configurations sequentially, preserving complete outputs and resuming unfinished configurations.

### 2.5 Issues exposed by the formal matrix and targeted fixes

For chloromethane/def2-TZVP (96 AOs), the native hcore matrix was entirely finite, with a maximum element of 146.905123 Ha and maximum Hermiticity deviation of 1.100786e-13 Ha. The existing GHF/GKS input check used a fixed `100*eps=2.220446e-14` and rejected this integral before the shared solver ran. The same check existed at 709e4ea.

The new threshold is `100*eps*max(1,max(abs(A)))`. It leaves the input array untouched, performs no symmetrization and preserves the physical integrals and AD boundary. Before the fix, both tests for accepting roundoff failed and the other 5 tests for rejecting invalid inputs passed. Afterward, 23 tests passed, including existing complex spinor/GHF/GKS regressions. All five affected initial configurations converged on separate reruns, covering chloromethane GHF, fluoromethane GHF/PBE0-GKS and formic acid GHF/SVWN-GKS. The original logs remain in `final-matrix/` and corrected attempts in `roundoff-retries-20261104/`. The `--overlay` summary explicitly identifies the superseded records and source versions.

The 10 excluded PySCF configurations ran for about 14–17 steps. Their final extra-cycle gradients slightly exceeded the registered 1e-7 threshold, ranging from about 1.04e-7 to 2.26e-7. These results failed the benchmark's strict final-state checks. They establish neither a failure to converge within 200 steps nor a general PySCF defect. No speed ratios were computed for them.

Cross-node NFS visibility also lagged. After the guard wrote `.process.json` and exited, a login-node metadata refresh could temporarily miss the file and report `interrupted_or_running`. Once the raw record became readable, regenerating the metadata restored the status without rerunning scientific calculations or treating exit0 as a scientific pass. `refresh_results.py` and the metadata watcher running every 300 s handled this recovery.

Some of the first 43 configurations overlapped with small diagnostic runs. A conservative exclusion listed all of them in `timing-exclusions-20261104.json`. Their scientific results remain available, with no time ratios. Subsequent clean runs had no concurrent diagnostics. Physical matching, process completeness, scientific acceptance and timing eligibility are separate fields.

## 3. Supported scope and remaining criteria

RKS/UKS retain their existing neural/custom XC training and fixed_density/explicit/implicit capabilities. The shared numerical layer adds no neural or custom XC training for spinor GKS, no GKS support for DF/direct/RSH/MGGA and no RI geometry tracing. Convergence checks do not establish stability or uniqueness of the ground state.

Outstanding tasks include finishing the formal matrix, summarizing results by method, basis, XC, approximation and actual strategy, and releasing resources. The atomic initial guess performance ablation remained unrun. Unit tests alone provide no performance data. Records with NA, unsupported, resource_limited, timeout, error, nonconverged, deferred or uncertain status remain available and are excluded from scientific passes and time comparisons. Overall project acceptance remained incomplete.

## 4. Evidence and verification resources

| Content | Evidence |
| --- | --- |
| Implementation authorization, scope, groups and original strict thresholds | [SCF_SOLVER_PLAN.md](../../response_grid3/20261101-2043d7d/SCF_SOLVER_PLAN.md) |
| Archive and native hashes, environment, remote directories and execution procedure | [handoff.md](handoff.md) records queued/running baseline and smoke statuses that predate the results in this draft. |
| Frozen production groups and status | [state.json](state.json), [validation_summary.json](validation_summary.json) |
| Atom counts, sources, elements, bases and geometry limitations | [fixture_manifest.json](../../../benchmarks/probes/scf_solver/fixture_manifest.json), [systems.json](../../../benchmarks/probes/scf_solver/systems.json) |
| Registered configurations and allowances | [plan-v2/run_plan.json](plan-v2/run_plan.json) and the adjacent `configs/` directory. The superseded plan-v1 never ran. |
| Strict before/after inputs | [before-after-configs/](before-after-configs/). Raw results reside in the remote campaign's `results/before-after/`. |
| Six smoke test inputs and results | [smoke-configs/](smoke-configs/). Raw results reside in the remote campaign's `results/smoke/`. |
| Runner, controller, summary and metadata regressions | [scf_solver harness](../../../benchmarks/probes/scf_solver/), [test_scf_campaign_records.py](../../../tests/test_scf_campaign_records.py) |
| Four strict SCF observations on the same node | [before_after.json](before_after.json) |
| Local and remote source agreement and environment | [source-roundoff-20261104.json](source-roundoff-20261104.json), [environment.json](environment.json) |
| Snapshot of the ongoing matrix | [counts.json](closing-summary-20261104/counts.json), [summary.csv](closing-summary-20261104/summary.csv). Final acceptance was pending. |

Raw logs, JUnit, guard records and individual measurements were synchronized to the local Git-ignored `raw/` directory. The remote data remain authoritative. Structured acceptance summaries retain JUnit hashes. When resuming across allocations, determine provenance from the actual job and host in the worker's `runtime.json` and the original guard. The new lease name used to rebuild derived records cannot identify the original execution allocation. Static snapshots reflect capture times, while the remote watcher updates live results.
