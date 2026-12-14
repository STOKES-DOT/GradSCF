# CPU integral preparation and a GPU GKS trial

2026-11-04. Isolated worktree 1b2c, branch `perf/bse-tddft-grid3-20261101`, baseline 0d344b92.
The production source was unchanged. Only an explicit staging diagnostic and this report were added.

**Conventional GKS with 312 AOs completed on an RTX 5090 and passed the numerical agreement checks against CPU.**
The single run took 194.525 s from script entry to SCF acceptance. The earlier CPU observation took 561.443 s, giving a GPU/CPU time ratio of 0.34647.
These are single observations on the same node with the same configuration and main CPU affinity. No three-repeat performance statistics are available.

## 1. Execution and resources

The trial reused Slurm allocation 115856 on jy_gpu_2 with one NV5090, 64 logical CPUs and 256 GiB. No second GPU was requested and CPU usage remained within the allocation.
The controller for the large test matrix paused after the active worker finished. The primary GPU measurement used the allocation exclusively. SIGCONT automatically resumed the controller afterward.
Only a small CUDA health check overlapped with `phenanthrene-def2-tzvp-uks-pbe-gradscf`. A timing exclusion was appended for that CPU case.
Its scientific result was retained without a speed ratio. Original logs, configurations and measurements remained intact.

Site homefile rules rejected the first launcher submitted from the home directory before any numerical work began. After correcting the working directory, a separate r2 output was created.
The failed logs remain under the remote `results/gpu-profile-20261104/`, separate from the successful r2 records.

The actual device was an NVIDIA GeForce RTX 5090 exposed as CUDA0 by Slurm. The health-check PID and large-case preflight identified the same GPU UUID,
`GPU-aff7b45c-2ef8-cb7a-3c39-c899769851c3`. The health check executed float64 matmul and complex128 eigh,
verified output device, precision and values, and checked every TID for affinity violations. These checks confirmed actual execution in addition to GPU enumeration by nvidia-smi.

JAX/jaxlib and the CUDA 12 plugin/PJRT were all at 0.10.0, with NumPy 2.4.4, SciPy 1.17.1 and Python 3.11.15.
The main process used CPUs 0..7, corresponding to 8 distinct physical cores, with 8 native integral workers and OMP/BLAS set to 1.
The other reserved CPUs remained unused, so the run falls outside the CPU64 benchmark.
The settings were `JAX_PLATFORMS=cuda,cpu`, x64, PREALLOCATE=false and MEM_FRACTION=0.9.
The launcher set `HWLOC_THISSYSTEM=0` locally for the process to avoid a previously observed NUMA rebinding failure. System settings and Slurm limits were unchanged.

## 2. Data flow and physical consistency

```text
Generate libcint integrals and evaluate the grid and AOs on CPU
  → Synchronize prepared results and verify CPU residency
  → Explicitly upload seven input arrays once
  → Keep inputs on GPU and call the production run_gks_from_integrals
  → Return a few energy and gradient scalars to the host for acceptance, leaving matrices on GPU
```

The GPU did not recompute Gaussian integrals, and no CPU fallback was attributed to GPU execution. Preparation ran inside `jax.default_device(cpu)`.
Subsequent calculations ran inside `jax.default_device(gpu)`. The actual device and dtype of all matrix inputs and outputs were checked.
The trial introduced no stop_gradient, orbital truncation, float32 downcast or new SCF loop.

The main system was the p-benzoquinone anion C6H4O2− with charge −1, spin 1, Cartesian def2-TZVP, PBE0, grid3,
312 spatial AOs, 624 spinor MOs and 152104 grid points. It used conventional s4 integrals without auxiliary-basis RI.
The GPU configuration matched the CPU reference input field by field. All 86 relevant production Python files and the native library SHA were identical.
Both runs started from hcore. The GPU run loaded no converged orbitals. The native SHA256 digest was

```text
ce51d885d4b65e753b5f56863470f1f1bb9c41d4b0762e47df5128e0d0b8feb8
```

The limit was 200 cycles. Energy, density RMS and orbital-gradient thresholds were 1e-10 Ha, 1e-8 and 1e-7 Ha, respectively. The paired energy threshold against CPU was 1e-7 Ha.

| Metric | CPU reference | GPU trial |
|---|---:|---:|
| Effective SCF cycles | 25 | 25 |
| Total energy / Ha | −381.2340642402313 | −381.23406424024995 |
| Orbital gradient / Ha | 8.26933168e-8 | 8.26932459e-8 |
| Convergence acceptance | Passed | Passed |

The absolute energy difference of 1.86446e-11 Ha was well below the threshold. The CPU reference summary SHA was recomputed and checked against the saved local record.
The cycle counts happened to agree. GPU acceptance did not require this.

## 3. Timing boundaries

| Boundary | GPU trial time / s |
|---|---:|
| Startup, imports, device initialization and metadata before preparation | 51.282755 |
| CPU geometry, basis, integral and grid preparation | 31.655688 |
| Explicit upload of about 20.974 GB | 1.027559 |
| Production GPU SCF including first compilation and synchronization | 110.489307 |
| Start of CPU preparation through GPU result acceptance, including interstage overhead | **143.241947** |
| Script entry through SCF acceptance including startup | **194.524702** |

The CPU reference took 561.442629 s from script entry to SCF acceptance. The single cold GPU/CPU time ratio was 0.34647298,
with a reciprocal of about 2.886×. The CPU facade time of 559.885869 s covers construction, preparation and solution after device initialization.
**Dividing the CPU facade time of 559.9 s by the GPU solver time of 110.5 s would mix timing boundaries and misstate end-to-end speedup.**
The initial 51.28 s did not isolate GPU initialization and cannot be attributed entirely to CUDA.

The observations occurred at different times on a node shared with other users, with the process-local NUMA policy described above.
No repeated measurements were available on an exclusively reserved node. Both main processes used the same affinity of 0..7.
The earlier formal matrix time of 709 s with 4 physical cores and 8 SMT threads was excluded from the denominator.

### 3.1 GPU microkernels at the converged state

| Fixed-input GPU microkernel | lower / s | compile / s | First execution / s | Median of 3 warm runs / s |
|---|---:|---:|---:|---:|
| J-only | 0.016650 | 4.407605 | 0.832262 | **0.817913** |
| K-only for four spin blocks | 0.019115 | 0.168464 | 2.434141 | **2.429865** |
| XC energy and potential | 0.072609 | 1.338292 | 0.140376 | **0.139018** |
| eig and surrounding transformations | 0.008427 | 0.114278 | 0.026273 | **0.025653** |

Arrays were passed dynamically. Each measurement synchronized the complete output and checked for CUDA0 residency and finite values. The table reports absolute GPU times only.
The earlier CPU microkernels used an unconverged fixed5 snapshot. This trial used the converged GPU snapshot. **The inputs differ, precluding a matched CPU/GPU microkernel speed ratio.**
Independently compiled JIT intervals cannot be summed to partition a full SCF cycle exactly. Finiteness checks alone cannot establish elementwise agreement with a CPU reference.
Independent numerical evidence comes from the small-system and AD tests below and the full energy and residual checks on the large case.

## 4. Device memory, host memory and transfers

| Metric | bytes | Definition |
|---|---:|---|
| Inputs explicitly uploaded once | 20,974,420,936 | Logical size of seven arrays |
| Of which s4 ERIs | 19,073,388,672 | Input matrix of 48828×48828 float64 values |
| Peak active JAX allocations | 24,488,574,208 | Allocator `peak_bytes_in_use`, about 22.807 GiB |
| Peak JAX allocation pool | 30,311,998,208 | `peak_pool_bytes`, about 28.230 GiB |
| Active JAX allocations at completion | 21,002,466,816 | Inputs and returned state still live |
| Peak host process RSS | 24,649,781,248 | ru_maxrss, about 22.957 GiB |

Peak active JAX allocations exclude other physical GPU memory usage, including unused pool reservations and CUDA contexts.
A value of `bytes_reserved=0` does not imply the absence of a pool. No NVML time series of process GPU memory was collected for the large case, so the corresponding value is left missing instead of being filled with 0.
The raw JSONL retains JAX memory counters sampled every 0.5 s and process-wide RSS records.

Before upload, the preflight checked both available physical memory and remaining JAX pool capacity. The estimate of about 27.12 GB was below the approximately 30.31 GB available.
This conservative check cannot rule out OOM for arbitrary shapes. The preflight did not assume that CPU temporary storage estimates bound GPU memory usage.
The diagnostic retained CPU input references. Host and device allocations coexisted, precluding a claim of reduced overall memory.
The case already used substantial device memory. Larger bases with conventional integrals remain subject to O(N^4) storage.

## 5. Numerical and AD validation

- The CUDA health check passed actual float64 matrix multiplication and complex128 Hermitian eigh.
- Staged GKS for CH4/STO-3G/PBE/grid3 with 9 AOs passed the numerical checks. CPU and GPU each took 10 cycles, with an energy difference of 2.84217e-14 Ha.
- The 312-AO/PBE0 case passed full hybrid GKS energy, convergence and orbital-gradient checks as detailed in Section 2.
- All 8 parameterized GPU array AD cases passed with 0 skips and 0 failures in about 57.09 s.

The 8 cases covered GPU × s4/s8 × J+K/J-only/K-only/neither. Inputs used 5 AOs, seed 2781 and random asymmetric complex densities of shape (2,3,5,5).
An independent dense reference checked the values, joint ERI/density JVP and reverse gradients of a scalar loss with respect to both inputs.
Value and JVP checks used atol and rtol of 3e-11. Reverse checks used atol 3e-9 and rtol 3e-11.
**HVPs, geometry derivatives, higher derivatives, NN training, GKS/SCF backpropagation and large-index AD at 312 AOs were outside scope.**
CPU preparation served as forward staging only. Full GPU backpropagation for geometry or NNAO remains unverified.

## 6. Conclusions and next steps

This case supports further use of the GPU. The full target energy passed with unchanged precision, integral approximation and orbital space,
and the single cold trial completed faster than the earlier CPU run. Initialization and CPU integral preparation remain substantial costs. Libcint still generates the integrals on CPU.

The diagnostic used explicit CPU preparation followed by a GPU solve. High-level defaults and automatic device selection across facades were unchanged.
The next priority is to unify production CPU preparation, explicit transfers and device residency, while budgeting workspace against actual free device memory after reserving resident data.
Verify the backward operations needed for GKS geometry and NN workflows before extending coverage to other methods and systems. The 180 GB total CPU budget cannot be assigned directly as GPU workspace.
The GPU retained the default 64 MB packed workspace. The actual p1/q9 schedule for four-spin K with 312 AOs remained unchanged. Scheduling optimizations still require measurement.

The original 60-system matrix resumed in 115856. This trial leaves its full acceptance and the existing open-shell stationary-point energy discrepancies outstanding.

## 7. Evidence and reproduction

The authoritative raw directory is `jy_gpu_2:~/private/homefile/gradscf-scf-solver-20261102/results/gpu-profile-20261104-r2/`.
The local Git-ignored `raw/` contains stage logs, device memory records, Slurm guard data, JUnit and complete summary/runtime records.
[environment.json](environment.json) records source, native library, reference and raw file hashes.
[validation.json](validation.json) records the test nodes and small-case acceptance. [summary.json](summary.json) records full acceptance.
[gpu_kernel_measurements.csv](gpu_kernel_measurements.csv) records the sample range for each microkernel.
[cases/](cases/) and [commands.txt](commands.txt) provide inputs and commands.
