# LibintX integration plan for GradSCF

## Integration scope

GradSCF uses libcint by default. The proposed optional LibintX CUDA FP64 backend pins the upstream revision and puts GradSCF adaptations and extensions in a separate build target. Use `with gradscf.gpu():` to bind the backend and device to integral plans and SCF objects created within the context. Resolve the backend at object construction and cache JIT compilations by backend, basis topology, and operator. Raise explicit errors for missing operators or derivatives. [Pinned ValeevGroup LibintX revision](https://github.com/ValeevGroup/libintx/tree/098ffa5e5df425ae78e4ed1302e3b4ec2735fe45)

Integration starts at `integrals.make_plan`, `make_auxiliary_plan`, and SCF integral assembly. The six molecular solvers RHF, UHF, GHF, RKS, UKS, and GKS reuse their existing solution logic. The integral backend and `jk_backend` are independent choices. Nuclear coordinates, basis parameters, ERIs, densities, and Fock matrices follow the CUDA device and stream selected by JAX.

| J/K mode | Computation and storage |
| --- | --- |
| `full` | Generate symmetry-compressed four-center integrals in batches, then build J/K with JAX. Explicit ERI storage scales as O(N⁴). |
| `direct` | Screen shell quartets, evaluate blocks, and accumulate J/K directly. The forward pass retains O(N²) matrices and workspace bounded by the batch size. Measure peak reverse-mode memory separately. |
| RI/DF | Compute the two-center metric V and the pair-compressed three-center tensor A. Factor V = LLᵀ and use a triangular solve on the GPU to obtain L⁻¹A. Resident factors require about O(QN²) storage and the metric about O(Q²). |
| RI-J/direct-K | Use RI for J and exact direct exchange for K. RSH passes `omega` to the long-range exchange path. |

N counts orbital AOs and Q counts auxiliary AOs. Upstream MD3/MD4 returns spherical harmonics for higher angular momenta. GradSCF molecular SCF assembly uses Cartesian AOs. The upstream batched kernels can handle s/p after normalization and component reordering. The trace components of Cartesian d/f shells require a genuine Cartesian recurrence. The prototype implements this recurrence, one-electron overlap, kinetic energy, nuclear attraction, and long-range erf(ωr)/r in a GradSCF CUDA extension that shares the upstream Boys tables. Validate ordering, normalization, and AO slices separately for pure spherical and Cartesian functions.

JAX typed FFI submits integral evaluations to XLA's CUDA stream. The first-order JVP uses angular momentum raising and lowering recurrences and linear contractions to evaluate directional derivatives with respect to centers, exponents, and contraction coefficients. JAX transposes the linear contraction to obtain the VJP. RI derivatives must propagate through the two-center metric and whitening. Direct derivatives must include density and basis parameters. Validate differentiation of the complete SCF energy separately.

## Prototype validation results

The main test matrix on 2026-11-23 covered 19 distinct systems and 29 configurations across six solvers and LDA, GGA, meta-GGA, hybrid, and RSH functionals. Every baseline calculation converged on 24 CPU cores. On each of the V100 and RTX 5090, 24 configurations supported by the build converged. Of these, 22 configurations spanning 17 distinct systems passed the strict criteria for energy and the untransformed AO density, Fock, and overlap matrices. Axial rotations helped diagnose orientation differences in the degenerate states of OH and NO. Tests on physical GPUs covered orbital s–f shells and RI auxiliary g shells. A separate V100 run covered five auxiliary g-shell cases with a maximum energy error of 2.34 × 10⁻¹¹ Eh. CUDA numerical tests also covered one-electron integrals, two- through four-center integrals, long-range ERIs, direct J/K, and JVPs/VJPs for selected parameters.

| Synchronized timings for matched configurations on 24 EPYC 9654 cores and one GPU | V100-SXM2 | RTX 5090 |
| --- | ---: | ---: |
| Median CPU/GPU time ratio for the first SCF run | 0.206× | 0.248× |
| Median CPU/GPU time ratio for repeated SCF runs | 0.0774× | 0.1045× |
| Repeated SCF for hydrogen fluoride with cc-pVTZ RHF/direct (CPU time 0.301 s) | 24.97 s | 30.59 s |

These performance results apply to the GradSCF adaptation and cases tested. The hydrogen fluoride calculation used 50 AOs. NVML reported 82.8% mean GPU utilization during repeated SCF runs on the V100. The compiled fixed-density direct J/K calculation took a median 1.390 s. All 35 samples showed 100% utilization, and sampled device memory peaked at 1,712 MiB. NVML utilization measures the fraction of time spent executing kernels. SM occupancy, memory throughput, and FP64 throughput require separate measurements. The main comparison jobs were CPU24 `132574`, V100 `132580`, and 5090 `132571`. Supplemental jobs covered auxiliary g shells (`132615`) and V100 utilization (`132617`).

## Order of work when development resumes

1. **Fix the integral interface and numerical criteria first.** Match geometry, basis, initial guess, and FP64 settings. Compare one-electron integrals, 2c/3c/4c integrals, long-range exchange, J/K, and SCF energies against libcint/PySCF. Validate geometry, exponent, and coefficient derivatives with finite differences and the JVP/VJP inner-product identity. Distinguish build capabilities by angular momentum, Cartesian/spherical representation, operator, and AD order.
2. **Reduce repeated work in direct J/K first.** For hydrogen fluoride, the prototype enumerates 50⁴ = 6,250,000 ordered AO quartets per J/K build, of which 813,450 are unique under symmetry. Group quartets by shell signature, use permutation symmetry to evaluate only unique blocks, fuse J/K accumulation, and introduce Schwarz screening. Compare J/K, density increments, and geometry derivatives term by term against the CPU with screening disabled, then enable screening for acceptance tests.
3. **Reuse compiled programs and retest one system.** Tie batch scheduling for identical signatures and XLA compilation to static topology. Repeated full SCF runs on water on the V100 still recorded 28 XLA compilations taking about 2 s. Time synchronized fixed-density J/K and full SCF separately. Record device initialization, first and repeated runs, kernel utilization, and peak device memory. Rerun hydrogen fluoride first, then restore the multisystem matrix.
4. **Expand support after acceptance.** Cover s/p/d/f orbital shells, auxiliary bases with g shells, multiple contractions, open shells, and different XC classes. Complete capability checks for ordinary and long-range operators. Evaluate near-linear dependence in RI, gradients, and differentiation through the full SCF calculation. Use one source snapshot for comparisons across 24 CPU cores, the V100, and the 5090.
