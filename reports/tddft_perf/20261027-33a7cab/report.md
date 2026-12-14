# GradSCF TDA / TDDFT performance study at 33a7cab

## 1. Baseline, versions and scope

The study ran commit `33a7cab3473a123f027877e9e7e51a3d86f75fd8`. The tracked sources
in the original `release/v1.0.0` checkout had no uncommitted changes. The new worktree
was `/Users/jiaoyuan/.codex/worktrees/6583/GradSCF` on branch
`probe/tddft-perf-20261027`. Production files under `src/` remained unchanged.
All three experiments applied explicitly labeled monkeypatches in isolated
subprocesses only. The patches are available for review in `experiments/`.

The remote runs used node n005 on `jy_gpu_2` with Intel(R) Xeon(R) Gold 6430, one A800, 64 Slurm CPUs
and 512 GiB of memory. All 5090s were busy and the V100 nodes had less than 512 GiB
of total memory, so the study used the previously authorized A800. Job `110038`
respected the 8-hour limit on n005, finished with status COMPLETED and released its
resources. Heavy calculations ran serially. CPU1 was bound to one logical CPU and
CPU8 to `[0,1,2,3,64,65,66,67]`, or **8 logical CPUs on 4 physical cores**.
Describing this allocation as 8 physical cores would overstate the resources.
The node was shared. See the Slurm record `allocation-final.txt`, environment
details and per-process affinity records. After removing nonnumerical imports
from the final reference worker, CPU-only job 110135 (8 CPUs / 16 GiB) reran
water TDA and full TDDFT with both engines. It finished with status COMPLETED
after 126 seconds and used no additional GPU.

The environment used Python 3.11.15, JAX/jaxlib 0.10.0,
NumPy 2.4.4, SciPy 1.17.1,
PySCF 2.13.0 and jax-xc 0.0.9.
The libcint version was 6.1.3, pinned to c72d30662ba08048940c9000cc352a220c867712.
The new extension had SHA256 `c4756801f7cad8aa826760fb5d761ba7ea6f345606c17402401cc8f4ac6b384b`.
Imports came from the freshly synchronized `gradscf-tddft-probe-20261027/source/src/`.
All 1095 production source files matched individually. The existing Python
environment and editable install target remained unchanged. The independent build
returned exit=0 with Release, diagnostics=OFF, GCC 8.5, LP64 `/lib64/libblas.so.3`
and 8 build jobs. See `environment.json` and `build_configuration.json` for the
BLAS, libxc and shared library hashes and device details.

The formal validation window lasted about 5897.8 seconds
(98.3 minutes), within the preregistered 7200 seconds.
The build and initial smoke test were timed separately. Each process had a default
600-second timeout and a sampled 64 GiB RSS guard. The guard did not use RLIMIT_AS.
With Slurm accounting disabled, historical step MaxRSS values from sacct were
unavailable. The controller recorded the actual allocation and final status.
DerivedExitCode includes a deliberately stopped large-system step, so successful
job completion alone cannot establish that every scientific case passed.

## 2. Unmodified baseline and comparability

Closed-shell calculations used real Cartesian def2-SVP functions, all electrons,
no frozen orbitals, the lowest 5 singlets, float64 and grid level 2. PBE0 used
25% HF exchange + 75% PBE exchange + PBE correlation. DF used explicit 2c/3c RI
with the `weigend` auxiliary basis, without a spectral decomposition of 4c integrals.
SCF used an hcore guess, at most 100 cycles and thresholds of 1e−10 Ha for energy,
1e−8 for the gradient and 1e−9 for the GradSCF density. The response calculation
explicitly selected Davidson with a residual threshold of 1e−8 and at most
100 iterations. The software limit was max_memory=4096 MB (decimal). Checks
covered grid level and pruning rules, AO counts, actual grid sizes and energies.
Pointwise equality of all independently generated grids remains unverified.
Operator actions with identical orbitals and grids are reported separately
from end-to-end measurements.

Each end-to-end process ran 1 initial calculation and 3 warm calculations on new
objects, each including an independent SCF solve, response and oscillator strengths.
GradSCF never received PySCF orbitals. Warm runs did not reuse converged excited
states as initial guesses. Timing ended after JAX output synchronization.
`process.json` records process startup and imports separately, outside the cold
timing. Action benchmarks report lowering, compilation, first execution and at
least 10 warm executions separately. Detailed cProfile runs, debug callbacks and
correctness checks were isolated from clean timing runs.

| System / method | GradSCF warm / s | PySCF warm / s | Maximum energy difference / eV | time_ratio | Acceptance |
|---|---:|---:|---:|---:|---|
| ch2o-pbe0-full / CPU1 | 13.378573 | 8.101566 | 9.97e-09 | — | Reference residual failed |
| ch2o-pbe0-tda / CPU1 | 9.581361 | 7.150413 | 1.00e-08 | — | Reference residual failed |
| ch2o-pbe0-tda / CPU8 | 4.245403 | 10.836851 | 1.00e-08 | — | Reference residual failed |
| water-pbe-full / CPU1 | 6.848639 | 1.047865 | 1.22e-08 | 6.536 | Pass |
| water-pbe-tda / CPU1 | 7.628065 | 0.969845 | 1.22e-08 | 7.865 | Pass |


time_ratio is GradSCF/PySCF. The ratio requires matching independent end-to-end
tasks, hardware and thread counts, AO and grid dimensions, total energies within
1e−7 Ha, excitation energies within 1e−4 eV and passing convergence flags. See
`summary.csv` for MAD, all repeats, cold timings and peaks, and `measurements.jsonl`
for individual results.

Water had 25 AOs, 5 occupied and 20 virtual orbitals and 21952 grid points.
CH2O had 40 AOs, 8 occupied and 32 virtual orbitals, 146 auxiliary functions and
33160 grid points. Benzene had 120 AOs, 21 occupied and 99 virtual orbitals,
438 auxiliary functions and 99480 grid points. OH had 20 AOs, 5/4 occupied
alpha/beta orbitals and 139 transitions in total.

For benzene on CPU1, the first GradSCF SCF calculation took 33.154 s and the
first TDA solve exceeded 600 s. Peak RSS was
2839.6 MB, below the RSS guard.
Further solver tests at this size stopped. The partial PySCF records and reason
for stopping were retained. **No speed ratio is available.** After independent
preparation, the batch=5 action took about
3.374 s in GradSCF and
3.294 s in PySCF.
The two runs used independently generated orbitals, so these timings cannot
attribute the entire timeout to compilation.

GradSCF TDA converged for OH with a total warm time of
57.781 s.
PySCF SCF failed to converge with the same hcore guess, 100-cycle limit and
thresholds. The study retained the guess and thresholds and did not switch to
Newton iteration. The external U-TDA comparison remains incomplete. The GradSCF
operator action and spin/XC paths ran.

For CH2O, some PySCF TDA residuals ranged from 3.1e−8 to 6.8e−8, and one full
TDDFT root had a residual of about 2.38e−7. These runs were excluded from time
ratios despite close agreement in energies. Inspection of the installed source
confirmed that setting `td.max_space=40` in the diagnostic **has no effect in
PySCF 2.13**. The kernel passes only max_memory to `_lr_eig` for subspace
planning, and that routine chooses its own subspace. Two identical results
therefore say nothing about the effect of an actual subspace change. The
study made no further adjustments to lindep or tolerances to obtain a pass.

## 3. Confirmed bottlenecks

### 3.1 New objects trigger recompilation, with no evidence that AD itself is the cause

In the separate water/PBE-TDA profile, each warm run made **4 calls to backend_compile_and_load**.
The median cumulative compilation time was 5.496 s out of a median diagnostic
runtime of 8.213 s, or about 66.9%. The parent stack traced back
through response → solve_hermitian → solve_ritz → fori_loop/scan. The four calls
are consistent with newly created action and solver closures. The source of each
cache key remains unresolved. See `compile_counts.json` and
`runs/water-pbe-tda-profile-cpu1/profile-1.pstats`, among other profiles.
Compilation recurred within the same process at unchanged input shapes. FXC
numerical caching and compilation caching address separate concerns. Under
these profiling conditions alone, eliminating those compilations entirely
would yield an Amdahl upper bound of about 3.02×. Clean end-to-end
performance and other systems require separate measurements.

With strictly shared inputs, the prepared action could match or outperform
the reference implementation in the cases below.

| Shared orbitals and grid, batch=5 | GradSCF / s | PySCF / s | Maximum absolute action difference |
|---|---:|---:|---:|
| pbe-tda | 0.026318 | 0.048590 | 9.04e-13 |
| pbe0-tda | 0.028342 | 0.050234 | 6.45e-13 |
| pbe0-full | 0.025601 | 0.049799 | 1.22e-12 |


All three cases used identical GradSCF SCF orbitals, energies, density and
pointwise grid data. PySCF computed its own J/K/XC. Input generation and
conversion were timed separately. X/Y were independent random inputs with
nocc≠nvir, nonsymmetric transition densities and batch=5. GradSCF used a
precompiled action after preparation, while PySCF used its native gen_vind path.
These kernel timings compare the same mathematical action with different
preparation strategies. They exclude the workflow starting from geometry.
The final water end-to-end table uses the `final-clean` rerun, in which the
PySCF process imported neither JAX nor GradSCF. Earlier PySCF workers imported
provenance dependencies after timing, affecting whole-process RSS. Those raw
values remain on file but are excluded from PySCF-only memory comparisons.
The imports supplied no GradSCF orbitals or integrals and left the numerical
task unchanged.

### 3.2 Compiled evidence for an N^4 temporary in packed exchange

The private TD routine `_jk_from_eri_pair_matrix` duplicates the functionality of
the public `integrals.molecular.jk.build_jk_from_packed` with a vmap gather.
Both ran on dynamic s4 data with identical nonsymmetric densities.

| CPU1, 90 AOs, batch=5 | Original | Public blocked implementation |
|---|---:|---:|
| clean warm action / s | 0.367754 | 0.137308 |
| XLA temp estimate / bytes | 525043800 | 6160624 |
| sampled whole-process peak RSS / MB | 1229.7 | 727.4 |

The compiler's temporary storage estimate matches N^4×8, and independent
clean-memory RSS measurements support the observed workspace difference.
The synthetic integrals had valid s4 symmetry. The 25/60/90 AO cases used
the same construction. These sizes establish neither molecular scaling nor
an asymptotic fit.

On the A800 at 60 AOs, warm execution took 0.000559 s
for the original and 0.001317 s for the blocked version.
The latter took about 2.36×
as long. The allocator's lifetime peak bytes in use fell from 205809408 to
138558720, and the pool peak fell from 335544320 to 268435456. These allocator
metrics do not measure physical VRAM peaks through NVML. A plugin field of
reserved=0 cannot establish that the GPU as a whole reserved no memory.
GPU AD was untested.

### 3.3 Preparation and device boundaries

The independent CH2O microbenchmarks below synchronized each operation and
included Python bindings and JAX dispatch. **The measurements do not isolate
C kernels, and parent and child stages can overlap.**

| Independent microbenchmark | Warm median / s |
|---|---:|
| one_electron | 0.090172 |
| eri_s4 | 0.046195 |
| ri_2c3c | 0.077961 |
| ri_factors_complete | 0.083378 |
| xc_hessian_fresh_reference | 0.249482 |
| xc_hessian_same_reference | 0.000063 |
| ao_df_jk_warm | 0.002003 |


The XC Hessian cache worked for repeated use of the same reference. Preparing a
new reference took about 0.25 s, far less than recompilation for water.
These data provide little support for an immediate rewrite of the native driver.

The original GPU RI entry point raised `No FFI handler registered for gradscf_compact_cpu_v1 ... CUDA`.
Production sources were left unchanged. A separate test ran CPU integrals and
SCF followed by GPU response, including an independent reference state and
transfers. For CH2O, the CPU8 warm total was
4.245403 s and the hybrid total was
4.231800 s.
The hybrid batch=5 warm action took
0.001194 s.
For these small systems, fast warm actions did not imply a substantial
end-to-end gain. `cpu_reference_to_gpu` reports synchronization time and an
estimate of logical bytes transferred. PCIe bus counters were unavailable.
The libcint integrals ran on the CPU.

## 4. Three local experiments and numerical and AD checks

1. **packed-public** replaced only the private TD packed J/K routine. The CPU
   kernel improved substantially. For water/PBE0, the end-to-end time changed
   from 7.624062 to 7.588767 s and the
   batch=5 molecular action from 0.025122 to 0.022591 s.
   The total time difference was comparable to repeat variability, leaving no
   reliable evidence of an overall speedup for this small system.
   The maximum excitation energy difference was 6.11e-16 Ha and the
   maximum difference in shared-input X/Y VJPs was 2.28e−13. The H2/HF packed
   full-TD geometry derivative was −0.512850418869904 Ha/bohr before and after
   the change, with a difference of about 1e−16. Errors at two finite-difference
   steps were about 5.0e−9 / 1.3e−9 Ha/bohr.
2. **df-demand** prepared only J-VO, K-OO and K-VV for TDA. The test used
   nocc=11, nvir=49, naux=150 and deliberately nonsymmetric raw factors.
   Checks passed with distinct J/K factors, batched inputs and array VJPs.
   Dead-code elimination in the outer JIT already removed unused branches
   in the original implementation. The warm action improved very little,
   though eager preparation required less work. See `summary.csv` for CH2O
   before and after the change and all repeats. Milliseconds saved in
   preparation do not establish a gain of seconds in the solve.
3. **df-share** shared OV/VO transforms only for full TDDFT when J and K used
   the same source object, without assuming symmetric raw factors. Synthetic
   outer-JIT warm times were about 0.01075 vs 0.01076 s, and eager preparation
   changed from about 0.01194 to 0.00883 s. Compiler common subexpression
   elimination (CSE) already removed duplicate work in the tested outer graph.
   The final Qvv block still requires Qv² storage.

These experiments held the approximation, virtual orbital window, grid and
stopping thresholds fixed. Separate processes recorded original and experimental
runs. The initial microbenchmark ran the numerical reference check after timing,
affecting whole-process RSS. Four separate clean-memory processes addressed this
issue. Earlier RSS values remain on file and are excluded from claims of memory
savings. See `harness_corrections.md` and the separate diffs for all harness
corrections and early failures.

## 5. AD, neural XC and NNAO coverage

- The complete H2/STO-3G level-0 geometry calculation rebuilt the moving
  integrals, atom-centered grid and SCF orbitals for PBE TDA, PBE full TDDFT
  and full TDDFT with a four-layer global custom NN. Steps of 2e−4 / 1e−4 bohr
  gave finite-difference errors of about 1e−8 / 2.5e−9. JVP and VJP agreed.
  The target was dω/dR along the z coordinate of the second atom, including
  all physical dependencies. This test evaluated a directional derivative
  of the excitation energy gap. It computed neither the 3N Jacobian nor an
  absolute excited-state nuclear force.
- Warm value and value_and_grad times were about 0.0085 / 0.275 s for PBE
  and about 0.0021 / 0.0042 s for the global NN fixture. The objectives differ.
  Their ratios cannot establish general AD overhead or predict gradient costs
  for large molecules.
- All 16 existing focused regressions passed. Coverage included independent
  nonsymmetric X/Y inputs, parameter JVP/VJP, separate actions for opaque
  clipped XC, global HVP across grid points, streamed projection and parameter
  VJP for legacy neural_xc, and NNAO coefficient/log-exponent products at two
  H2 geometries.
- A small randomly initialized MACE model completed DF-RHF energy and optimizer
  steps, including trainable masks, parameter and exponent updates and checkpoint
  checks. `nnao-step.json` records four steps and their timings. Trained weights
  were unavailable, so these results cannot establish the accuracy of a trained
  NNAO model. The basis and SCF used float64. The model parameter dtype was not
  recorded separately, so float64 precision for all weights remains unverified.
- The study did not test NNAO excitation energy training, GPU AD, complete
  oscillator strength backpropagation, higher Gaussian exponent derivatives or
  mixed derivatives of an NNAO force loss. Explicit auxiliary basis assembly
  still rejected geometry tracing. Geometry checks used exact direct/packed
  integrals, and NNAO RI parameter products used fixed geometries. No
  stop_gradient or fallback to a legacy integrator bypassed these limitations.

## 6. Offline NTO study and ISDF/THC

The CH2O/PBE0/RI run captured 44 runtime operator calls,
including guards and checks. The call count differs in meaning from the Davidson
iteration count. The saved vectors included early, middle and late trial vectors,
true residuals, preconditioned directions and converged states. The maximum
residual for the five final roots under the original operator was
6.93e-09. Capture used debug.callback, so
the formal timing table excludes the associated solve time.

| Vector | Rank for ‖X−Xr‖/‖X‖≤1e−4 | Relative K-action error at rank=1 | SVD / μs |
|---|---:|---:|---:|
| trial-early | 8 | 0.8580 | 232.7 |
| trial-middle | 8 | 0.7980 | 130.5 |
| trial-late | 6 | 0.0366 | 83.4 |
| state-0 | 6 | 0.0149 | 96.3 |
| residual-0 | 8 | 0.6666 | 93.4 |
| preconditioned-0 | 8 | 0.8390 | 83.2 |
| state-3 | 7 | 0.7994 | 78.4 |
| residual-3 | 8 | 0.6718 | 85.1 |
| preconditioned-3 | 8 | 0.2985 | 77.0 |


Rank-1 K errors ranged from about 1.5% to 86%. Visual orbital localization alone
cannot justify this rank. Early and intermediate trials and several residual
directions required full rank=8. Converged states also varied in rank.
SVD took about 80–230 μs and exact K about 245–272 μs. Low-rank K-only timings
exclude SVD, conversion and compilation. No approximate eigensolve ran, leaving
solver speedups and exact refinement unverified. Input-dependent truncation
would make the action nonlinear, so the study kept it outside the standard
Hermitian LinearOperator.

Measured CH2O Qoo/Qov/Qvv sizes were 74752 / 299008 / 1196032 bytes.
For benzene, the corresponding distinct blocks would require about 43.2 MB,
the AO DF factors about 50.5 MB and the four-channel AO grid about 382 MB.
These estimates describe logical sizes only. RSS and compilation peaks are
separate measurements. At an illustrative THC rank of R=2*nao, MO factors
plus the R² metric would take 8[R(nocc+nvir)+R²] bytes, or 76800 bytes for
CH2O and 691200 bytes for benzene. **The accuracy at rank R, fitting cost,
derivatives and potential amortization remain untested.** These estimates
establish no measured storage or speed benefit. The small-system evidence
points primarily to compilation, the packed workspace and device boundaries.
It does not yet justify a full ISDF/THC implementation. Only the shared-layer
observations may inform GW/BSE and wavefunction methods, which were untested.

## 7. Review of hypotheses H1–H7

| Hypothesis | Status | Evidence and limits |
|---|---|---|
| H1 Private packed J/K gather | confirmed | Compiled temporaries at 25/60/90 AOs, clean CPU/GPU memory, nonsymmetric densities and VJP. This does not explain the benzene RI timeout. |
| H2 Full ERI bypasses shared exchange | source_only | response.py:749 still calls einsum directly. No full ERI with more than 2³¹ elements was allocated for indexing or throughput checks. |
| H3 Excess eager DF preparation | confirmed | The TDA need_b_terms flag did not reach the lower layer. Eager microbenchmarks and closure sizes showed redundant OV/VO and same-source J/K work. |
| H3 Repeated computation in outer JIT | disproved in tested graphs | Time and memory were similar after CSE/DCE for dynamic raw factors in the outer JIT. Other static closures and batch sizes remain untested. |
| H4 X/Y reuse | already_fixed (AO), source_only (remaining DF) | Restricted AO combines densities and linear XC. Unrestricted AO/XC also uses fusion. Full DF retains four orientation-specific actions. Opaque clipped callbacks stay separate. |
| H5 Sources of memory use | confirmed for measured points | Packed N⁴ temporary, Q blocks, grid, compiler temporaries and observed RSS/allocator metrics are reported separately. The inspected batch=1/5 actions showed no D×D response matrix. This finding applies only to those actions. |
| H6 Repeated preparation and compilation | confirmed, caching partially effective | New objects with the same signature triggered 4 compilations. The Hessian cache worked for the same reference. The full cache key for each compilation remains unresolved. |
| H7 Unified forward and backward budget | source_only gap | response_options plans forward batch and subspace sizes. The solve_hermitian calls in tda.py/unrestricted.py omit max_memory/reserved. RPA requires a separate check. Large-scale peak memory for property backpropagation was unmeasured. |

Relevant locations include `tddft/response.py:749,777,953,1322`, `lowrank_response.py:8`,
`_semilocal_response.py:35`, `response_options.py:172`, `tda.py:48`,
`unrestricted.py:1055`, `solvers/eigen/api.py:19` and `solvers/eigen/primal.py:22`.
The default eigenvalue-only output contract differs from the eigenvector and
oscillator strength response contract. The primal Ritz stop_gradient works
with explicit spectral response and leaves physical input dependencies intact.

## 8. MOLGW runs, partial alignment and failures

The study ran the existing reference executable with SHA256
`bedee25b4d99844d9a59cb834a9a509dc0d276b48103aaa5a71da0ab105075bf`.
It used no MOLGW_COMPARE_*, QP file, restart, comparison-specific executable or
source patch. Only the shared def2-SVP basis **data** were converted to MOLGW
input format. PySCF supplied no integral backend. The MOLGW directory lacked
.git and the program banner provided no usable git SHA. The source commit and
binary provenance therefore could not be fully verified independently.
`stock` is an inherited label with no independent verification of a clean
source tree in this study. The reference build reported version 3.4, Intel
Fortran 2021.10 and libxc 7.0.0.

Full TDDFT produced five finite roots on the very-high grid. Switching to
insane shifted the first few roots by about 3.3e−4 eV, so very-high failed the
1e−4 eV grid criterion. TDA with a few requested roots gave NaNs on both grids.
On the same small system, TDA with nexcitation=0 and dense full-spectrum
diagonalization returned finite roots. The result depends on the solver branch.
The specific Fortran cause remains unresolved, and the full spectrum represents
a different task from five roots. Some raw records labeled runs ok based on
exit=0 alone. The summary adds scientific_status to flag numerical failures.
The study reports no time ratios for these MOLGW data. All inputs, basis data,
YAML outputs and stdout were retained.

## 9. Three priorities for future work, ranked by evidence

The study did not implement these proposals.

| Priority | Evidence and share of cost | Minimum implementation and checks | Effort, accuracy, AD risks and potential gains |
|---|---|---|---|
| 1. Stabilize TD numerical functions and compilation boundaries | Warm water profile with 4 compilations totaling 5.50 s, about 67% of diagnostic runtime | Use stable action and solver callables with orbitals, integrals, grids and XC/NN parameters in a dynamic PyTree. Count compilations for new objects of the same shape. Verify energy and JVP/VJP agreement with the baseline after geometry or parameter changes. | Medium effort. Avoid making mutable self static or reusing stale physical arrays. No new approximation. The ideal upper bound of about 3.02× applies only to this diagnostic. Actual gains remain unknown. |
| 2. Share packed J/K and choose layouts by device and budget | Clean RSS at 90 AOs on CPU fell from about 1230 to 727 MB, and temporary storage from 525 to 6.16 MB. At 60 AOs on GPU, blocking took about 2.36× as long. | Reuse public support for nonsymmetric and batched densities. Choose CPU and GPU workspaces separately, test more sizes and budgets before selecting thresholds, and retain packed geometry and array AD checks. | Low to medium effort. Risks involve pair multiplicities, arbitrary and complex densities and derivative weights. No new approximation. The small water case shows no reliable end-to-end improvement and offers no basis for promising a 3× overall speedup. |
| 3. Define the shared CPU integral and GPU array boundary | The original RI/GPU entry failed at the FFI boundary. The explicit staged path worked, with similar total times on CPU8 and staged GPU for small systems. | Organize CPU-only 2c/3c integrals and a single device transfer explicitly. Record transfers, failures and parameter backpropagation. Reuse the existing libcint interface without adding a GPU integrator. | Medium effort. Risks involve placement, tracer and parameter dependencies and unsupported RI geometry tracing. No new approximation. The current gap concerns availability. A failed baseline cannot establish a speedup. |

Sharing DF preparation could simplify local code. Measured eager savings were
only milliseconds, so this change has lower priority. These data do not justify
ISDF/THC, a new solver, multiple GPUs or major changes to SCF/CC/GW.
Future work should incorporate the public forward and response workspace
contracts into the complete memory budget. H7 currently rests on source
inspection alone. The sources of peak backward memory for large systems have
yet to be measured.

## 10. Deliverables, reproduction and remaining gaps

- `manifest.json` / `environment.json` / `source-verification.json` record the baseline, actual paths, build and library hashes.
- `cases/` and `runs/*/input.json` contain effective settings and original registered inputs. Metadata corrections are listed separately.
- `measurements.jsonl` / `summary.csv` / `comparisons.json` / `compile_counts.json` contain individual measurements and summaries.
- `runs/` holds raw stdout, RSS timelines, NPZ files, optimized HLO, profiles and MOLGW inputs and outputs in the worktree.
- `experiments/` and `harness-*.patch` contain separate changes to the candidates and timing utilities.
- `commands.txt` lists rerun commands for smoke tests and the main results.

Untested areas include RSH, MGGA, complete solves for large molecules, GPU AD,
NNAO excitation energy training and force losses, full U-TDDFT geometry response,
peak memory for property backpropagation, trained checkpoints and ISDF/THC
accuracy and cost. Reliable timing ratios exclude timeouts, NaNs, unconverged
runs and cases with missing lowering.

The original workspace retained **byte-for-byte identical** tracked HEAD,
diff and index. Of 3772 pre-existing untracked files, the following
7 differed between the initial and final fingerprints.

- `graphify-out/.graphify_labels.json`
- `graphify-out/GRAPH_REPORT.md`
- `graphify-out/cache/stat-index.json`
- `graphify-out/graph.json`
- `graphify-out/manifest.json`
- `tests/comparisons/nnao_dimer_controls/protocols.py`
- `tests/nnao/test_dimer_controls.py`

This study did not write those files directly or include them in the baseline.
The differences prevent a claim of bytewise identity for all untracked files.
Their cause remains undetermined. The original workspace was preserved.
See `original_workspace_verification.json`. The study made no merge, push or
change to production numerical kernels.
