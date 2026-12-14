# Anthracene AD-HT — fixed execution and acceptance plan

Recorded on 2026-11-12 (Asia/Shanghai). The baseline commit was `9b087fad` on branch
`examples/anthracene-ht-20261110`, using the existing isolated worktree
`/Users/jiaoyuan/.codex/worktrees/bd0a/GradSCF`.

The target was AD-VG/linear-HT for anthracene S1–S8. One linearization covering native geometry, implicit SCF and full TDDFT X/Y
was to supply Cartesian derivatives of 8 excitation energies and 24 signed transition dipole components, followed by projection onto all 66 normal modes.
Small-system and array regressions alone could not establish acceptance for anthracene.
The plan retained B3LYP/Cartesian def2-SVP/grid level 3 and the validated ground-state geometry,
72 Hessian columns and 66 positive-frequency modes. The 39 archived FD points served only for independent validation.

- [x] **TODO 1 — Connect and validate full-TDDFT eigenvector AD.**
  - [x] Explicitly enable the shared structured RPA solver with `implicit_eigenvector` and preserve the default `eigenvalue_only` behavior.
  - [x] Retain dynamic dependencies on the complete occupied and virtual Fock blocks, integrals and XC parameters. Reuse the original physical action and microbatch for the fused H action without constructing the full physical matrix.
  - [x] Check independent X/Y, positive-metric normalization, agreement with a dense reference, nested JIT/JVP/VJP, MLP parameter gradients and rejection of invalid responses.
  - [x] Archive the RED and subsequent GREEN XML records. See [implementation_report.md](implementation_report.md) for scope and numerical tolerances.

- [x] **TODO 2 — Validate the implementation within one remote Slurm allocation.**
  - [x] On CPU, 45 combined array, shared solver and RSS tests passed, plus 1 custom-XC MLP test.
  - [x] For native CPU geometry, 3 tests passed comparing gap and signed dipole JVP/VJP against independently reconverged FD for HF/HeH+, PBE/H2 and B3LYP/H2.
  - [x] Separately, 2 GPU array AD tests and 5 spectral fixture/provenance tests passed. The GPU array results do not establish native GPU geometry AD.
  - [x] Reproduce and then fix the process-exit race in `/proc`. Preserve the conversion from pages to bytes for process-group RSS and archive commands, environments and exit codes.

- [x] **TODO 3 — Validate 32 pullbacks and derivatives for 66 modes in anthracene.**
  - [x] After the dynamic residual fix and focused validation, job `122200` restarted the production AD stage at `2026-11-12 13:19:20+08:00`. The shared VJP yielded all 32 finite Cartesian component checkpoints with a common signature and a successful process record.
  - [x] Check signed anchoring for the 8 target states, the full occupied and virtual spaces, the 9th guard root, the native library and ground/harmonic/input/source hashes. Check each response for finiteness.
  - [x] Pass Cartesian translation checks and save `(8,66)` gap gradients and `(8,3,66)` dipole derivatives for all 66 positive-frequency modes.
  - [x] Independently check gap and signed dipole derivatives along four directions with complete positive and negative displacements in the archived FD data. Never substitute FD values for model derivatives. Mark this item complete only after obtaining `mode_response_status.json: complete=true`.

- [x] **TODO 4 — Generate, inspect and deliver the physical spectrum.**
  - [x] After TODO 3 succeeds, assemble the FC, HT and signed interference contributions for S1–S8 and sum intensities incoherently. Use one absolute photon-energy axis without individual peak normalization or empirical energy shifts.
  - [x] Check that optical area errors for each state and the total are at most `1e-5`. Exclude guard roots from the 8-state spectrum and retain the upstream AD `derivative_method` and signature.
  - [x] Generate CSV/NPZ/PNG/PDF outputs. Inspect the total spectrum, 2×4 state spectra, 8×66 Huang–Rhys plot and stick spectrum for the 8 target vertical transitions. Record elapsed time and RSS.
  - [x] Obtain final spectrum, status and process records and update the final report. Record delivery only after confirming Slurm exit and resource release.

Completed job `122200` used `n006`, 64 logical CPUs, 256 GiB and 1 NV5090 with a 24 h allocation limit.
Steps ran sequentially within this allocation. The example explicitly selected CPU for geometry AD.
Reserving a GPU or setting `JAX_PLATFORMS=cuda,cpu` did not change the native geometry backend.
The production AD guards were 72000 s and 220 GiB RSS. The spectral stage required successful completion of the preceding step.
Local work covered only code, documentation and execution records. No scientific calculations or repeated tests ran locally.

The model assumed 0 K, independent equal-curvature VG surfaces and linear HT for each state.
It excluded Duschinsky rotation, full excited-state Hessians, thermal populations and interstate vibronic coupling.
Completion required evidence for the 32 anthracene pullbacks, derivatives for 66 modes and the final spectrum.

All four TODOs passed final acceptance on 2026-11-12 at 22:28+08. Both stages of job 122200
exited with code 0. All 32 components and 66 modes passed every check, the four result plots were inspected and resources were released.
See [FINAL_RESULTS.md](FINAL_RESULTS.md) for the full evidence and scope.
