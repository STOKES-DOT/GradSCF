# AO grid optimization and acceptance results

The source baseline was e1537173. The candidate changed only low-order integer powers of coordinates in `integrals/grids/ao.py`.
The existing direct J/K screening patch remained separate. The complete raw results have been synchronized to `raw/`.

## Change and rationale

The original compiled graph contained 9 large general-purpose coordinate power operations per main grid block. Integer powers from 0–4 now use exact multiplication. The original custom JVP and the paths for noninteger and higher powers remain in place. The basis, grid points and weights, normalization, dtype and screening thresholds are unchanged. Gradients remain active for every physical parameter.

The compiled graph gave no evidence of a full 31 GB cache copy on each iteration. This patch addresses the cost of generating AOs. A full copy remains an unconfirmed hypothesis. Final AO storage is still about 31.37 GB.

## Fixed-input kernel comparison

The system was 96-atom beta-carotene with Cartesian def2-SVP, 880 AOs, grid level 3, 1,113,968 points, PBE and float64. Both versions ran sequentially in job 116546, each with one first execution and three warm runs. The table reports warm medians in seconds. Extra workspace is a compiler estimate, separate from RSS.

| Device and stage | Original | Candidate | Change in compiler workspace |
|---|---:|---:|---|
| CPU AO cache preparation | 103.415 | 33.983 | 536.86 → 27.04 MB |
| CPU XC using cached AOs | 10.529 | 11.419 | 288.49 → 288.49 MB |
| GPU streamed XC | 3.151 | 2.280 | 547.96 → 490.32 MB |

CPU cache preparation time fell by about 67.1% and GPU streamed XC time by about 27.6%. The CPU kernel consuming the cache ran more slowly in this round. The data do not establish whether noise explains the slowdown. Its code and compiled buffer structure were unchanged and require separate investigation.

The materialization microbenchmark briefly held both old and new outputs while replacing the return value, producing a process peak of about 64 GB. Production SCF has different residency requirements. Actual full-SCF RSS is reported below.

## Full SCF with the completed original job

Job 116579 finished normally at 2026-11-06 15:18:25 +08:00 with ExitCode=0:0. No rerun was needed.
One cold and three warm calls on each of CPU and GPU passed all 8 checks. The run used a separate production build with diagnostics=OFF. The actual import and library paths and hashes were verified.

| Metric | CPU | GPU |
|---|---:|---:|
| Cold full call / s | 508.553 | 329.361 |
| Median warm full call / s | 459.674 | 232.254 |
| Median warm SCF / s | 455.109 | 227.598 |
| Iterations | 24 | 22 |
| Sampled peak process-group RSS / GB | 36.1138 | 4.05459 |

The raw CPU warm full-call times were [460.46692016907036, 459.67391793243587, 459.583183279261] s.

The raw GPU warm full-call times were [244.59273512475193, 232.25386779382825, 229.92481658793986] s.

Call timings include molecule and input preparation through synchronized SCF completion. They exclude process imports, device initialization and final checks. Process wall times for all four calls plus this additional work were 1892.792 s on CPU and 1216.298 s on GPU.

Fresh objects at the same geometry could reuse normal program and grid caches during warm runs. They did not reuse converged orbitals. Every call passed energy and orbital residual checks against the original operator with unchanged tolerances.

The previous round at 58b01bb3 recorded warm full calls of 645.25 s / 266.68 s. These provide context for overall progress only. This round included both direct J/K screening and AO changes, the CPU iteration count changed from 26 to 24, actual affinity differed and the original CPU control had only one warm sample. The full-call difference cannot be attributed entirely to the AO patch or interpreted as a controlled single-factor end-to-end speedup. The within-job kernel comparison above provides direct performance evidence for the AO change.

## Numerical and AD validation

In RED, 2 compiled-operation checks failed and 7 numerical checks passed. In GREEN, 47 CPU, 12 GPU, 6 method and 1 independent cache checks passed, for 66 passes and no skips.

Coverage included integer power values, first through third derivatives at zero, PySCF AO values and third spatial derivatives, s/p/d/f values and Laplacians across blocks and in tail blocks, center updates, focused JVP/VJP/HVP checks for coordinates, exponents, coefficients and model parameters, conventional and global neural XC, and small-system direct/dense agreement for six HF/KS methods.

On the large grid, the CPU XC energy difference was 2.84e-14 Ha, the maximum Vxc difference was 6.66e-16 Ha and the maximum AO/derivative difference on 257 actual grid points was 1.33e-15. The GPU energy difference was 0 and the maximum Vxc difference was 4.44e-16 Ha. All specified thresholds passed.

Validation of all named functionals, actual NNAO training, full molecular Hessians and every conventional/RI combination remains in the fixed plan.md.

## Evidence and reproduction

- `verification.json` contains individual check results, source and shared library hashes and raw full-SCF samples.
- `before_after.csv` contains the within-job kernel comparison.
- `raw/` contains original JSON, XML, HLO and logs excluded from the commit.
- `observed_summary.json` and `maintenance_checkpoint.md` are historical maintenance snapshots. The current acceptance results supersede them.
- The remote directory is `jy_gpu_2:/home/user_yuanjiao/private/homefile/gradscf-hfks-grid-20261106/`.
- The scripts in `benchmarks/probes/scf_100/grid/` support reproduction. Run them only within an approved Slurm allocation and select a new output directory.

The core regression command was `PYTHONPATH=src:tests JAX_ENABLE_X64=1 python -m pytest -q tests/test_ao_integer_power.py tests/test_grid_ao_jax.py tests/test_scf_grid_execution_budget.py tests/test_streamed_xc_grid.py tests/test_streamed_external_xc.py tests/xc/test_custom_xc.py tests/test_ao_cache_reference.py`.

Full SCF used the previously verified `gpu_warm.py`, one cold call and three warm calls, a 5400 s per-process timeout and a 200 GiB RSS guard. Nuclear coordinates, basis and model parameters remained dynamic. All raw full calls used the new production/src and the new uninstrumented .so.
