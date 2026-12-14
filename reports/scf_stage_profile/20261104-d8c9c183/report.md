# SCF performance by stage

2026-11-04. Production baseline `d8c9c183`, isolated branch `perf/bse-tddft-grid3-20261101`.
This round added diagnostic tools and reports only. The production numerical kernels, integral approximations, grids and formal test matrix were unchanged.

**The largest forward cost in this case was the conventional GKS exchange contraction K with packed integrals.**
For identical inputs, median warm times were 16.294 s for K, 2.557 s for J, 1.001 s for XC and 0.128 s for spinor diagonalization including the surrounding transformations.
Increasing the workspace for the isolated K probe from 64 MB to 2048 MB reduced the time to 9.812 s with a maximum numerical difference of 6.66e-16 Ha.
This gain applies to local scheduling. Production SCF was unchanged, and neither end-to-end speedup nor AD equivalence was established.

## 1. Resources, versions and execution

The original matrix paused after 521 original configurations finished. No orphaned logs or active calculation workers remained, and no case was interrupted.
Diagnostic job 115855 waited for the original job 115757 to finish. The successor 115856 waited for the diagnostic job. All three ran sequentially.
Only one allocation of 1 NV5090, 64 logical CPUs and 256 GiB was active at a time.

The diagnostic allocation ran from 17:30:04 to 17:58:35, about 28 min 31 s, with a 30 min limit.
The four subprocesses took 1710.332 s of wall time in total. An earlier smoke test within the same project allocation took 12.221 s, bringing the recorded total to 1722.554 s.
The original matrix resumed in 115856. All numerical work in this diagnostic ran on CPU. The GPU was reserved but unused, so no GPU performance is reported.

The environment on n006 used an AMD EPYC 9654, Python 3.11.15, JAX/jaxlib 0.10.0 and NumPy 2.4.4.
The production source came from `candidate-roundoff-20261104`. All four processes recorded identical hashes for the 86 relevant Python source files.
The loaded library was `src/gradscf/integrals/_native/lib/libgradscf_integrals.so` in that directory, with SHA256 digest

```text
ce51d885d4b65e753b5f56863470f1f1bb9c41d4b0762e47df5128e0d0b8feb8
```

The main 8-logical-CPU process was bound to CPUs 0..7 on 8 distinct physical cores. OMP/BLAS used 1 thread and libcint requested 8 workers.
The CPU8 step of the earlier formal matrix used CPUs 0..3 and 192..195, corresponding to 8 SMT threads on 4 physical cores.
The earlier 709.015 s and the current 559.886 s therefore reflect different resource topologies and cannot establish an optimization gain.
The CPU64 control used CPUs 0..31 and 192..223 and requested 64 native workers. Its SCF calculation did not return a complete result within 600 s.

All timings are in seconds with results synchronized. MB and GB are decimal. GiB is binary for allocations and RSS guard thresholds.
The RSS guard was 200 GiB, the reservation per step was 240 GiB and the software setting was `max_memory=180000` MB. These limits serve different purposes.

## 2. System and timing protocol

The main system was the p-benzoquinone anion C6H4O2−, with charge −1, spin 1, Cartesian def2-TZVP, PBE0 and grid_level 3.
It had 312 spatial AOs, a spinor dimension of 624, 57 electrons and 152104 grid points. The hcore initial guess was used with up to 200 cycles.
The thresholds for energy, density RMS and orbital gradient were 1e-10 Ha, 1e-8 and 1e-7 Ha, respectively.

| Stage | Work performed | Result |
|---|---|---|
| GKS8 clean | Full conventional SCF without instrumentation | Converged in 25 cycles, facade time 559.885869 s |
| GKS8 diagnostic | Fixed 5 cycles, cProfile, CPU trace, synchronized preparation hooks and microkernels | Facade time 161.748993 s, about 453.43 s for all diagnostics |
| UKS8 RI diagnostic | Full SCF with explicit weigend 2c/3c RI, synchronized hooks and cProfile | Converged in 25 cycles, facade time 85.826772 s |
| GKS64 clean | Original GKS task with only thread count and affinity changed | Wall-time limit reached at 600 s, no complete SCF result for acceptance |

The clean GKS energy was −381.2340642402313 Ha and the orbital gradient was 8.26933e-8, meeting the original thresholds.
The fixed5 run covered 5 effective advance steps. The initial Fock/XC evaluation and diagonalization preceded the scan, so the total exceeded 5 Fock evaluations.
Its energy of −378.9197030735884 Ha and gradient of 1.79496 indicated nonconvergence, with `scientific_pass=false`.
The original and effective inputs were saved separately. The formal configuration was unchanged, and this probe was excluded from convergence and speed comparisons.

Each facade time includes object construction, integral and grid preparation, first compilation and solution. It excludes imports, basis-dimension preflight, certificate I/O and status I/O.
The outer guard covers the entire process. Clean runs used no hooks, cProfile or trace.
Diagnostic synchronization can change scheduling, fusion or the attribution of waiting time, precluding direct ratios with clean runs.
Microkernels took the state returned after the fixed 5 cycles as input. Lowering, compilation, first execution and warm runs were measured separately with all arrays passed as dynamic arguments.

UKS used RI, separate real spin channels and a streamed grid. Conventional GKS used complex spinors and resident AOs.
Their energies were −381.2336077809417 and −381.2340642402313 Ha, respectively. The integral approximations differed.
Neither 85.8/559.9 nor the earlier 117/709 isolates the relative speed of the GKS and UKS implementations.

## 3. Integrals and preparation

These **synchronized inclusive intervals** from diagnostic runs include the relevant first compilation and binding costs. Parent and child rows overlap.
For example, auxiliary factors include 2c/3c integrals, and GKS input assembly includes ERIs and grid/AO preparation.

| Boundary | GKS conventional / s | UKS true RI / s |
|---|---:|---:|
| Total input assembly | 34.785332 | 8.257115 |
| `_build_common` | 34.404505 | 7.850294 |
| Basis preparation | 0.336718 | 0.340709 plus 0.149586 for the auxiliary basis |
| Grid/AO context | 2.612996 | 0.569073 |
| Of which molecular grid generation | 0.128298 | 0.120648 |
| Resident AO values and first derivatives | 2.032024 | Streamed, no full evaluation at this stage |
| overlap | 2.540375 | 2.514191 |
| kinetic | 0.332528 | 0.307127 |
| nuclear attraction | 0.460444 | 0.433773 |
| s4 four-center ERIs | 27.428933 | Unused |
| Auxiliary factor preparation | Unused | 2.391897 |
| Of which 2c/3c integrals | Unused | 1.619570 |
| RI factor unpack | Unused | 0.436179 |
| dipole | 0.383816 | 0.360293 |

Overlap is an early FFI/JIT entry point, so its 2.54 s includes costs beyond the integral arithmetic.
The instrumentation did not separately time native integral generation, allocation, layout and first compilation.
SCF performs no four-index AO→MO transformation here. That entry is explicitly marked not_applicable and has no measured duration of 0 s.

## 4. SCF and fixed-input contractions

| Synchronized boundary | GKS fixed5 / s | UKS RI, all 25 cycles / s |
|---|---:|---:|
| Total outer solver interval | 126.932679 | 77.548795 |
| Initial energy/Fock | 23.382934 | 5.323715 |
| Of which initial generalized JK | 19.433703 | Not measured through this interface |
| Of which initial J-only | 2.767500 | Not measured separately |
| Of which initial K for four spin blocks | 16.506863 | Not measured separately |
| Of which initial XC | 3.801381 | Fused with streamed evaluation |
| **Directly measured `solve_scf` interval** | **101.902090** | **67.708556** |
| Final raw Fock reevaluation | Not listed separately | 3.556829 |

The cycle counts and mathematical algorithms differ, so no speed ratio is computed across columns. Initial evaluations include first compilation.
The `solve_scf` interval was measured directly with synchronization, independently of facade timing. It includes compilation, iterations and waiting.

### 4.1 Microkernels after explicit compilation

Large operations used 3 warm runs and small matrices used 10. Each sample was fully synchronized. These independent timings overlap in the production scan.

| Fixed-input boundary | Warm median / s | Samples | Separate compile / s |
|---|---:|---:|---:|
| packed J-only | 2.556542 | 3 | 0.096207 |
| K for four spin blocks, production default schedule | **16.293958** | 3 | 0.068078 |
| K, 2048 MB and block_size capped at 16 | **9.812284** | 3 | 0.064467 |
| generalized JK | 18.831254 | 3 | 0.140095 |
| XC energy and potential | 1.000868 | 3 | 0.592599 |
| Spinor orthogonalization | 0.002415 | 10 | 0.099340 |
| Spinor diagonalization including surrounding transformations | 0.128255 | 10 | 0.036922 |
| AO DIIS commutator | 0.042497 | 10 | 0.026783 |
| Density projection | 0.007625 | 10 | 0.031710 |
| Occupation-weighted MO residual | 0.014921 | 10 | 0.047153 |
| Full energy/Fock | **19.751787** | 3 | 0.657524 |

All 11 microkernels completed their target warm runs and all 12 numerical consistency checks passed.
Relative to the state returned by fixed5, the full energy/Fock evaluation gave maximum differences of 0 for E, Exc and Fock. The Fock matrix reconstructed from individual contributions differed by at most 3.55e-15 Ha.
The returned state does not retain the DIIS ring history, so historical extrapolation was not measured separately. No synthetic history was substituted.
The error commutator was measured. Actual history extrapolation and the small matrix solve remain included in the scan interval.

### 4.2 Confirmed scheduling limits

[`generalized_jk`](../../../src/gradscf/scf/gks.py) did not pass the facade budget to the shared packed contraction routine.
[`build_jk_from_packed`](../../../src/gradscf/integrals/molecular/jk.py) therefore retained its default extra workspace of 64 MB.
This workspace excludes ERIs, density and other caller data. Passing through the full 180000 MB budget would ignore those allocations.

The s4 array here has shape 48828×48828 and contains 2,384,173,584 elements. Native CPU streaming currently accepts s8, while s4 uses portable(1).
The element count exceeds 2^31, so J switches from direct einsum on small buffers to a tiled gather.
The guard activates at 304 AOs. No adjacent 303/304 comparison was run to quantify a possible performance discontinuity.
Native s8 also checks dtype and workspace. The estimated native workspace for complex K with four spin blocks is about 62.3 MB,
exceeding the space available after reserving 20% of the default 64 MB budget. Switching to s8 alone therefore cannot guarantee native execution.

The default K schedule used `p=1,q=9`, about 10920 tiles. The 2048 MB control used `p=1,q=312`, about 312 tiles.
The 16-row setting was only an upper bound. The actual p did not increase to 16.
With identical ERIs, density, threads and precision, K fell from 16.293958 to 9.812284 s, a reduction of 6.481674 s or about 39.78%.
The time ratio for this microkernel alone was 0.602204 (1.6606× speedup). The maximum difference was 6.66e-16 Ha and the RMS difference was 9.44e-18 Ha.
The basis, integral approximation and orbital window were unchanged, and all spin blocks were retained.

## 5. Compilation, trace and memory

| Diagnostic | Exact Python call count for backend_compile_and_load | self / s | cumulative / s |
|---|---:|---:|---:|
| GKS fixed5 | 278 | 5.553344 | 5.553547 |
| UKS RI | 298 | 6.035976 | 6.036219 |

The counts refer to function calls. They neither count unique executables nor cover all tracing and lowering costs.
In the GKS cProfile output, about 121.98 s of self time in `synchronize` reflects waits for asynchronous work. This attribution does not establish a synchronization algorithm bottleneck.
The warm contraction still took 16 s while separate K compilation took about 0.07 s, supporting a focus on execution scheduling.

The Chrome trace contained 100,516 candidate runtime HLO records carrying module/op/run/device identifiers. There were exactly 1,000,000 X events.
New events stopped about 59.09 s into the trace. The SCF scan started at about 59.76 s, and neither a `solve_scf` annotation nor a
`jit_scan` HLO event appeared. The file parsed successfully, but a likely event limit prevented confirmation of HLO coverage for the entire 161.75 s.
The end of a long parent span does not establish that later events were captured. **The trace cannot establish JK/XC/DIIS runtime percentages within the scan.**
Raw operation statistics apply only to the covered preparation and initial evaluation stages. The xplane file was not decoded separately to check for further events.
Inclusive CPU thread times overlap across parents, children, threads and modules and cannot be summed to recover wall time.

| Object or metric | bytes | Interpretation |
|---|---:|---|
| GKS s4 ERI | 19,073,388,672 | Logical size of one integral array |
| Resident AO values | 379,651,584 | 152104×312 float64 |
| Resident AO deriv1 | 1,518,606,336 | 4×152104×312 float64, including the value component |
| UKS RI factors | 417,411,072 | 536×312×312 float64, a different approximation from conventional integrals |
| GKS clean process peak RSS | 25,458,413,568 | ru_maxrss, about 25.46 GB |
| GKS diagnostic peak RSS with all microkernels | 28,710,629,376 | Includes profiler, caches and extended input lifetimes |
| UKS RI diagnostic peak RSS | 3,481,735,168 | Specific to its algorithm and streaming layout |
| Default K compiler temporary | 14,020,104 | Compiler buffer accounting, distinct from RSS |
| Alternative K schedule compiler temporary | 485,961,352 | The faster schedule requires more workspace |
| XC compiler temporary | 2,658,777,944 | Kernel analysis only, no isolated process peak |

The UKS resident AO point dimension of 0 indicates grid streaming. The weights still cover 152104 grid points.
The diagnostic retained inputs for microkernel reuse, extending ERI lifetime without deep-copying or writing the 19 GB tensor to disk.
Each independent process used a 0.2 s RSS sampler and ru_maxrss. Sampling may miss short peaks. No isolated per-microkernel RSS peak is available.
CPU64 hit the wall-time guard at 600 s with a peak of about 26.34 GB and no recorded OOM. It provided no final state, cycle count or valid speed ratio.
The result cannot establish a general slowdown with more cores or predict that more threads will resolve this scheduling issue.

## 6. Follow-up optimizations ranked by evidence

| Priority | Minimal change | Evidence and validation requirements |
|---|---|---|
| 1 | Connect the consumer budget, resident data reservation and packed J/K workspace. Test bounded CPU scheduling. | K time fell by 39.78% on identical inputs. Compare fully converged SCF against the original operator first, then test asymmetric, batched and complex inputs, JVP/VJP and existing geometry/NN regressions. Reserve space for resident data and measure end-to-end speed separately. |
| 2 | Reuse native s8 support or consume s4 efficiently on CPU to avoid many small gathers. | Current s4 bypasses native streaming and K has 10920 tiles. Match ERIs and density, time conversion separately and preserve pair weights, spin off-diagonal blocks and higher-order AD for integrals and density. Keep the existing production integrator and conventional approximation. |
| 3 | Coordinate native, JAX and BLAS threads with AO count, tiling and physical core topology. | The 8-physical-core clean run completed. The 64-logical-CPU control exceeded 600 s. Start with fixed prepared inputs to isolate J/K thread scaling. Distinguish convergence trajectories, native threads and the JAX pool. Bound the tuning sweep. |
| 4 | Then address repeated preparation, fixed compilation costs and on-demand property construction. | About 5.55 s for cold compilation entry points and 0.38 s for dipole rank below 16.29 s for warm K. Invalidate cached data when dynamic inputs, geometry or model parameters change under the same signature. Never reuse stale converged states. |

Production gains remain unverified. The schedule comparison has not been repeated at convergence or checked for AD.
This round provides no performance conclusions for LDA/GGA/RSH, neural XC, GPU, nuclear gradients or training steps.
The forward measurements neither discredit AD nor establish that calling libcint alone would resolve all bottlenecks.

## 7. Files and reproduction

- [run_plan.json](run_plan.json) and [phase_results.json](phase_results.json) record budgets and actual status.
- [cases/](cases/) contains the complete geometries, bases, XC settings and thresholds.
- [stage_measurements.csv](stage_measurements.csv) and [kernel_measurements.csv](kernel_measurements.csv) summarize the original boundary and microkernel measurements.
- [compile_counts.json](compile_counts.json) and [environment.json](environment.json) document compilation call semantics, loaded paths and SHA256 hashes of source and raw files.
- The local Git-ignored `raw/` directory retains individual events, samples, pstats and the gzipped Chrome trace. The 155 MB xplane file remains on the remote host.
- The authoritative raw data reside at `jy_gpu_2:~/private/homefile/gradscf-scf-solver-20261102/results/stage-profile-115855/`.
- [commands.txt](commands.txt) lists standalone commands for clean runs, diagnostics and metadata-only analysis.

Three diagnostics or full SCF runs completed successfully. The conditional CPU64 test timed out. Acceptance across the 60 systems remains a separate requirement.
