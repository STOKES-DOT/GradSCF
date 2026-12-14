> **Final run accepted on 2026-11-12 at 22:28+08.** All 32 AD gradients, 66 modes,
> four FD directions, translation checks and optical area checks passed. The spectrum
> was generated and all four PNGs inspected. Job 122200 finished and resources
> were released. [FINAL_RESULTS.md](FINAL_RESULTS.md) records final acceptance.
> The descriptions of ongoing or incomplete work below are historical snapshots.

# Anthracene AD-HT — implementation and bounded acceptance report

Recorded on 2026-11-12 (Asia/Shanghai). Baseline `9b087fad`, branch
`examples/anthracene-ht-20261110`, worktree
`/Users/jiaoyuan/.codex/worktrees/bd0a/GradSCF`. This report documents archived implementation checks.
At the time of this snapshot, the anthracene S1–S8 AD-HT calculation remained incomplete. The controller confirmed that the production AD stage started at
`2026-11-12 10:58:55+08:00` in job `122119`. The records listed here did not yet establish completion of all 32 anthracene pullbacks,
the derivatives for 66 modes or the final physical spectrum.

## Methods — implementation and physical inputs

In `src/gradscf/tddft/casida.py`, explicitly selecting `tda_gradient_mode="implicit_eigenvector"` for restricted full TDDFT
invokes the shared `solve_rpa` solver. The TDHF `JH` action is converted to the coupled `H=[[A,B],[B,A]]` action.
One pass through the physical operator preserves X/Y coupling and the original microbatch.
The optional `h_operator` in `structured_rpa.py` lets the primal solve, stability checks and vector response share this action.
Closure conversion with a vector signature lifts the dynamic Fock matrix, orbitals, integrals and bound XC parameters out of the closure.
The default `eigenvalue_only` mode retains its previous behavior.

For a real, isolated root with positive metric norm, the internal normalization is `zᵀJz=1` and the eigenproblem is `Hz=ωJz`.
The first-order response uses `dω=zᵀ(dH)z` and solves an augmented linear system in the gauge `zᵀJ dz=0`.
The public amplitudes use `X,Y=z/√2`, giving `2(XᵀX−YᵀY)=I`. The transition dipole includes the joint response of X+Y and the
geometry-dependent AO dipole integrals. Validation here covers first derivatives for restricted, real systems with isolated roots.
Unrestricted, complex and higher-order TDDFT eigenvector AD remain unverified.
External guard-root and full physical residual checks are retained. The lowest Ritz value provides a stability check without proving stability in the entire space.
The shared solver defaults `gap_tol=1e-8` and `stability_tol=1e-10` serve different purposes from the TD facade's
`excitation_threshold=1e-3 Ha`. The checks are independent.

As the geometry changes, `examples/tdscf/anthracene_ht/05_ad_response.py` retains dependencies on native integrals,
overlap, AOs and grid weights, implicit SCF orbital response, full occupied and virtual Fock blocks, X/Y and transition dipoles.
Previously converged MO coefficients supply only the numerical reference point. Stationarity determines `dC/dR`.
A single `jax.vjp` linearization supports 32 scalar pullbacks for 8 gaps and 8×3 signed dipole components.
Each Cartesian gradient is saved and checked for finiteness separately. The public `TDDFTResult.converged`
flag describes only the primal solve. Each response component requires a separate check.

| Fixed input or convention | Value or boundary |
|---|---|
| Molecule and electronic space | Anthracene C14H10, 24 atoms, neutral closed shell. The baseline retains all 260 AOs and all 47 occupied and 213 virtual orbitals. |
| Electronic structure | B3LYP, Cartesian def2-SVP, grid level 3. SCF energy, density and gradient tolerances are `1e-11 Ha`, `1e-9` and `1e-8`, respectively. |
| Full TDDFT | 8 target singlets, driver tolerance `1e-8 Ha`, vector adjoint tolerance `1e-9`, up to 200 iterations. The shared solver also obtains a 9th guard root. |
| Physical action | Direct J/K with `direct_tol=0` and `integral_cache="none"` for AD response. No new native/C++ implementation. |
| Geometry and normal modes | Reuse the accepted ground-state geometry, all 72 Hessian columns and 66 positive-frequency modes without recomputing the ground-state Hessian. |
| Cartesian and Q units | Coordinates in bohr, Cartesian gap gradients in Ha/bohr and Cartesian dipole derivatives in e. Projection uses `Q=bohr·sqrt(electron mass)`. |
| Spectral model | 0 K, independent equal-curvature VG surfaces and linear HT per state. Electronic intensities add incoherently. Gaussian FWHM `100 cm⁻¹`. |

The 8 requested states and the 9th guard root define the output and root-isolation checks.
The adjoint equations still use the entire occupied × virtual response space without a nine-state truncation.
The earlier FD vertical anchor retains 12 candidate roots. Signed AO transition-density matching determines the target permutation and constant phases.

## Results — regression tests and scope

All tests below ran in one remote Slurm job, `122119`. No scientific tests ran locally.
Node `n006` had an AMD EPYC 9654 96-Core Processor. The allocation provided 64 logical CPUs,
256 GiB and 1× NVIDIA GeForce RTX 5090 (32607 MiB, driver `570.172.08`) with a 24 h limit.
The hardware snapshots are [allocation.txt](raw/allocation.txt), [lscpu.txt](raw/lscpu.txt) and [gpu.csv](raw/gpu.csv).
The startup snapshot `allocation.txt` gives no evidence of subsequent status or resource release.

The defaults were `JAX_PLATFORMS=cpu`, float64, the JAX compilation cache disabled,
`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` and `GRADSCF_NATIVE_THREADS=8`.
Each regression process used `srun -n1 -c8 --cpu-bind=cores`.
The two GPU tests set `JAX_PLATFORMS=cuda,cpu` separately. For the exact environment and sequence, see
[run.sbatch](raw/run.sbatch) and the [queue scripts](raw/queue).

| Check and evidence | RED | GREEN | Verified scope |
|---|---|---|---|
| [RSS](raw/rss-red.xml) / [combined GREEN](raw/array-green.xml) | 1 failed, 4 passed in 0.084 s | 5 of the 45 passing tests | Deterministic reproduction of ESRCH during lazy glob iteration. Per-PID ENOENT/ESRCH/EACCES handling, group filtering and RSS in bytes were preserved. |
| [full-TDDFT vector](raw/vector-red.xml) / [combined GREEN](raw/array-green.xml) | 5 failed, 2 passed in 18.159 s | All 7 then-current cases among the 45 passing tests | Independent X/Y JVP/VJP, dynamic Fock/XC, nested JIT, dense reference, metric and invalid response |
| [fused H](raw/fused-red.xml) / [combined GREEN](raw/array-green.xml) | 5 failed in 1.696 s | 5 of the 45 passing tests | Coupled action, shape validation and forwarding of existing initial-guess and matrix-epsilon parameters |
| [CPU geometry RED](raw/geometry-red.xml) / [GREEN](raw/geometry-green.xml) | 3 failed in 362.482 s | 3 passed in 431.983 s | Geometry derivatives of full-TDDFT gaps and signed dipoles through native moving integrals, grids and relaxed SCF |
| [Spectral provenance RED](raw/provenance-red.xml) / [GREEN](raw/provenance-green.xml) | 1 failed in 4.068 s | 5 passed in 7.569 s | Absolute areas on a common axis, status and signature checks and propagation of AD labels on fixtures |
| [custom-XC MLP](raw/neural-green.xml) | Additional focused check without a separate RED record | 1 passed in 20.794 s | X/Y response to MLP parameters of a nonlocal AO density-matrix Functional. Training completion was outside scope. |
| [Separate GPU array AD](raw/gpu-array.xml) | Focused backend check | 2 passed in 141.260 s | Nested-JIT JVP/VJP on fused-H and closed-over A/B arrays. Native geometry was outside scope. |

[array-green.xml](raw/array-green.xml) records **45 passed, 0 failed, 0 skipped in 282.139 s**,
including 5 RSS, 5 fused, the then-current 7 vector cases and existing matrix-free, lazy and configuration regressions.
Together with CPU geometry, MLP and spectral fixtures, this yields 54 distinct CPU tests. The two GPU runs repeated
two of these tests and do not increase the count of distinct CPU cases. All durations above are pytest suite wall times,
including compilation and checks. They cannot establish anthracene runtime or implementation speedup.

CPU geometry tests used `sto-3g`, grid level 0 and float64. SCF was reconverged independently at positive and negative displacements,
and AO transition-density overlap independently aligned the dipole signs. HF used heteronuclear HeH+ to test
occupied–virtual SCF mixing as well. PBE/B3LYP used H2. The directional step was `2e-4 bohr`.
The gap/dipole checks used `atol=4e-6, rtol=4e-4`, scalar gradients against FD used
`atol=5e-6, rtol=4e-4` and JVP/VJP duality checks used `atol=3e-8, rtol=2e-6`.

| Native CPU geometry case | Directional gap error (Ha/bohr) | Maximum directional dipole error (e) |
|---|---:|---:|
| HF/HeH+ | `5.02363573e-9` | `9.27461441e-10` |
| PBE/H2 | `9.84447607e-9` | `1.30046326e-9` |
| B3LYP/H2 | `8.52307147e-9` | `1.39540146e-9` |

Values come from the [geometry-green.xml properties](raw/geometry-green.xml). In all three RED geometry cases, the original
energy-only path retained the gap response but produced incorrect dipole responses. The tests can therefore detect an implementation
that reconnects only eigenvalues. The array eigenvector tests also used a parameter step of `1e-4`,
X/Y JVP tolerances `atol=2e-8, rtol=2e-6` and adjoint consistency tolerance `atol=2e-10`.
Primal and adjoint tolerances were `1e-10` and `1e-11`. All these checks cover first-order response only.
GradSCF's native path generated both values and derivatives for the geometry tests. Independently reconverged FD provided
internal validation. No external PySCF comparison was performed.

**Native CPU geometry AD and GPU array AD have separate evidence.** The production anthracene example explicitly selected CPU as the JAX default
device because the native integral and J/K geometry primitives lower on CPU.
The GPU-capable environment of queue 10 and the single-GPU allocation did not change this geometry path. The two GPU tests
covered array-operator response only. Native GPU integrals, GPU SCF geometry AD and an end-to-end GPU run of anthracene remain unverified.

The RSS fix replaced the recursive `Path("/proc").glob("[0-9]*/stat")` with enumeration of the `/proc` root and
filtering for numeric PIDs. Reading each `PID/stat` remains within the original exception handler. Top-level `/proc` enumeration failures still propagate.
Process-group filtering and `rss_pages×SC_PAGE_SIZE` are unchanged. This fix addresses a race in the monitoring wrapper and leaves the scientific solver unchanged.

## Anthracene production run and outstanding checks

The earlier job `119234` stopped at `2026-11-12 04:03:45+08:00` after the RSS glob raised
`ProcessLookupError(errno=3)`. It retained 39/132 primary FD points, comprising 19 complete positive/negative
mode pairs and the positive displacement of mode 20. Each point had 8 target states and 12 candidates.
These data provide an independent validation baseline for subsequent AD. Neither an AD-HT result nor a complete FD spectrum was available from that run.
The earlier acceptance of the ground state, 72-column Hessian and 66 positive-frequency modes remains valid for reuse.
The earlier snapshot's `ad_ht_implemented=false` flag describes the previous stopping point and predates the implementation in this report.

The production AD directory was
`/home/user_yuanjiao/private/homefile/gradscf-ad-ht-20261112`,
with isolated output under `reports/anthracene_ht/20261110-b3lyp-def2svp/ad_eight_states/raw`.
[Queue 10](raw/queue/10-anthracene-ad.sh) launched AD after successful completion of the combined CPU, geometry, spectral provenance and
MLP checks. It used 64 CPUs and 64 native threads, with guards of `72000 s` and
`236223201280 bytes` (220 GiB) RSS. Source, native library and input hashes guard against stale
checkpoints. The 32 components of one VJP may resume when their identities match. At this stage no successful production
process record was archived, so completion time, peak memory and speed were unavailable.

Acceptance still required all 32 `(24,3)` Cartesian pullbacks to pass individual checks for finiteness and translation invariance
with numerical thresholds of `1e-5 Ha/bohr` for gaps and `1e-5 e` for dipoles. Projection should yield `(8,66)` gap
gradients and `(8,3,66)` dipole derivatives. Four directions were to be selected from the earlier complete FD mode pairs,
including low-index modes and directions with strong gap or dipole responses. After mass-unit conversion of the
`0.01 bohr·sqrt(amu)` step, the checks against the current Q derivatives use `atol=3e-8, rtol=3e-3` for gaps
and `atol=3e-7, rtol=3e-3` for dipoles. FD arrays enter only the error assertions and never generate or overwrite spectral model derivatives.
Only after all checks pass does `mode_response_status.json` record `complete=true`.

[Queue 11](raw/queue/11-ad-spectrum.sh) generates the spectrum only after the production AD stage succeeds.
The final checks must verify 8 states and 66 modes, a common absolute energy axis, an optical area tolerance of `1e-5` for each state and the total,
the actual CSV/NPZ contents and PNG/PDF renderings, and the spectrum, status and process records.
Resource release by [queue 12](raw/queue/12-release.sh) also requires separate confirmation.
Passing the plotting fixture alone cannot confirm generation or inspection of the actual anthracene spectrum.

## Provenance — evidence for review

The implementation entry points are `src/gradscf/tddft/casida.py`,
`src/gradscf/solvers/eigen/structured_rpa.py`,
`examples/tdscf/anthracene_ht/05_ad_response.py`, `input_ad_eight_states.json`,
`04_spectrum.py` and `benchmarks/probes/tddft_perf/run.py`.
There were no native/C++ changes this round and no local scientific calculations. This report makes no claim of a commit or merge.

[raw/queue](raw/queue) contains the complete commands. The `.exit` files correspond to the respective XML records.
The combined GREEN run used `test_perf_rss_sampler.py`,
`solvers/test_rpa_fused_operator.py`, `test_full_tddft_vector_ad.py`,
`solvers/test_matrix_free_rpa.py`, `solvers/test_rpa_lazy_response.py` and
`solvers/test_rpa_response_config.py`, all relative to `tests/`.
The precise geometry, provenance, MLP and GPU selectors appear in queues 05, 07, 08 and 09, respectively.

This report covers the implementation and focused tests listed above. In this snapshot, the 32 actual anthracene pullbacks,
66-mode results, final spectrum, time and memory measurements and allocation closure remained outstanding in the [fixed plan](PLAN.md).

## Restart after the first reverse compilation memory failure

The first shared AD forward run completed in 2422.243 s. The original
`jit(lambda weight: pullback(weight)[0])` then captured 112.57 GB during lowering.
Sampled process-group RSS reached 236708753408 bytes, exceeding 220 GiB.
The process stopped at 11:43:58 and job 122119 released its resources at 11:58:59.
The logs showed no eigensolver convergence failure. The original logs and failed process
record remain in `raw/anthracene-ad.*`. No failed result was accepted.

The minimal repair uses `cartesian_pullback(pullback, weight)`. Saved residuals
enter JIT as dynamic PyTree inputs, remain available for all 32 adjoints and
are neither donated nor frozen. Integral, grid, SCF, XC, root and normal-mode precision
and physical dependencies are unchanged. `pullback_residual_bytes` sums logical
leaf sizes and may include aliases. RSS requires a separate measurement.

The B3LYP/H2 geometry JVP/VJP/FD check passed in job 122195 with the new
boundary. The separate diagnostic initially assumed constants appeared in
the outer ClosedJaxpr. That assumption failed for nested JIT. The corrected test uses
actual MLIR lowering warnings at 4096 bytes. It reproduces 24.60 KB captured in
the old closure, reports no large-constant warning for the dynamic path and finds
four vector residuals among the lowered dynamic inputs. Two numerical origins
and two cotangents agree to 2e-12. The same pullback reuses compilation for
different cotangents. Distinct pullbacks have different PyTree definitions.
The test records their additional compilation without claiming executable reuse across linearizations.
Both diagnostic assertion errors remain on record, separate from scientific failures.
Tolerances were unchanged. The corrected mechanism test passed in 2.001 s (job 122200).

The restart script verifies the exact production and B3LYP-test hashes before
reusing the passing XML test case. It does not repeat the four-minute geometry
check. The native SHA and all physical settings are unchanged. The run uses a
fresh output, reuses immutable ground/Hessian/FD archives through explicit
paths and rebuilds the in-memory VJP tape lost with the old process. Its
220 GiB RSS guard remains active. At restart, the final 32 pullbacks and spectrum remained
unverified. Preventing literal capture alone does not establish that the entire workspace
will fit. The runtime boundary, raw records and status are in `restart_122200.json`.
