# GradSCF `mc` v1 fixed TDD plan

The baseline is `a3555de5` (`release/v1.0.0`). Development takes place on `feat/mc-casscf`. This test contract was frozen before implementation. A RED test must fail because the expected behavior is missing. A GREEN run must include regressions for both the current stage and its upstream dependencies. Document the evidence and rationale for any change to reference values, tolerances, test systems, or method scope separately. Update this plan only after confirmation.

## 1. v1 deliverables and interfaces

Version 1 covers `gradscf.mc.CASCI` and `gradscf.mc.CASSCF` for single-state molecular calculations with real orbitals and fixed total spin. CASCI provides the fixed-orbital interface. For a given AO basis, CASSCF jointly optimizes the spatial MO coefficients \(C_{\mu p}\) and the active-space CSF coefficients \(c\). The scope includes RHF and ROHF references, with small-system tests for singlets (including open-shell singlets), doublets, and triplets. Users specify the active space by index. If they omit the indices, v1 partitions the orbitals into contiguous inactive, active, and external blocks. State averaging, automatic space selection, multiconfigurational self-consistent RAS/GAS treatments, point-group symmetry, and complex orbitals are separate extensions.

```python
from gradscf import mc

obj = mc.CASSCF(mf, ncas=2, nelecas=(1, 1), spin2=0, active=(1, 2))
obj.run()
result = obj.result
```

- `ncas` counts active orbitals. `nelecas=(nalpha, nbeta)` specifies the active electron counts, and `spin2=2S` specifies the target total spin. With \(2M_S=n_\alpha-n_\beta\), the input must satisfy \(|2M_S|\le 2S\), matching parity, and the occupation constraints of the finite space.
- Inactive orbitals remain doubly occupied and may rotate into the active or external space in CASSCF. Explicit orbital freezing will be a separate constraint. Preserve the declared order of noncontiguous `core` and `active` indices. Reject overlapping, duplicate, and out-of-range indices.
- Following the GradSCF facade convention, `run()` returns the solver object. The result stores the total energy, active-space root, `mo_coeff`, `ci_coeff`, partition, spin, CI residual, orbital gradient norm, and iteration count. `make_rdm12()` returns the spin-summed active-space 1- and 2-RDMs, and `make_rdm1s()` returns the spin-resolved active-space 1-RDMs. When postprocessing requires full-system RDMs, combine the inactive density with the active RDMs.
- The eager facade takes a single snapshot of the converged RHF/ROHF reference and validates its source. The numerical core accepts arrays and static space topology. The result owns its orbitals, CI coefficients, and RDMs. Reusing a reference across geometries requires explicit orbital-matching and root-selection rules in the input contract.

## 2. Reference implementations and architecture

| Layer | Main references and implementation |
| --- | --- |
| CSF graph, σ, and RDMs | Use the later OpenMolcas commit `fdcaaa2de76e99a956ac3b3620c8703df285dc31`. The `DoSGCI` dispatch in `proc_inp.F90` and `CI_Lib_Select` select direct SGUGA. `CSFG_Make` and `SG_Init` prepare arc weights, segments, and coupling tables. `ci_lib_core` interfaces with the graph-based σ, diagonal, and density routines. See [backend selection](https://github.com/Molcas/OpenMolcas/blob/fdcaaa2de76e99a956ac3b3620c8703df285dc31/src/rasscf/proc_inp.F90#L4136-L4222), [graph initialization](https://github.com/Molcas/OpenMolcas/blob/fdcaaa2de76e99a956ac3b3620c8703df285dc31/src/sguga_util/sguga_setup.F90#L30-L83), and [direct σ and RDMs](https://github.com/Molcas/OpenMolcas/blob/fdcaaa2de76e99a956ac3b3620c8703df285dc31/src/ci_lib_util/ci_lib_core.F90#L1939-L2033). |
| Orbital optimization | Follow the RASSCF macroiterations, Super-CI, and orbital rotations in OpenMolcas `v26.10` (`32a60dfd712fb951e66e775fd4a515b5b65a5ac3`). This release solves CI in CSF coordinates and uses Lucia's determinant interface for σ by default. The newer online manual identifies its version as `v26.10-1057-gfdcaaa2de`, corresponding to the direct SGUGA implementation above. See [v26.10 CI dispatch](https://github.com/Molcas/OpenMolcas/blob/v26.10/src/ci_interfaces_util/ci_interfaces.F90#L89-L151), [macroiterations](https://github.com/Molcas/OpenMolcas/blob/v26.10/src/rasscf/rasscf.F90#L919-L995), and [manual version](https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/rasscf.html). |
| Python organization and numerical comparisons | PySCF `v2.9.0` provides the model for the CASCI/CASSCF facade, initial orbital ordering, pluggable CI solver, and RDM interfaces, as well as independent numerical references. The main orbital step follows the OpenMolcas Super-CI design in this plan. See [CASCI](https://github.com/pyscf/pyscf/blob/v2.9.0/pyscf/mcscf/casci.py#L564) and [CASSCF facade and kernel](https://github.com/pyscf/pyscf/blob/v2.9.0/pyscf/mcscf/mc1step.py#L333). |
| Reuse of GradSCF components | `fold_core` and `_active_from_orbitals` in `src/gradscf/fci/reference.py` already provide a fixed-orbital CAS Hamiltonian. `ao2mo.blocks.transform_eri_blocks` accepts batches of selected MO block requests. `solvers.eigen.solve_hermitian`, `LinearOperator`, and `attach_root` are the eigensolver and response entry points. The existing determinant FCI provides an independent check in small spaces. |

### 2.1 Spin-adapted CI

1. Couple the spins of the active orbitals in sequence. Each DRT node stores the level, cumulative electron count, and intermediate spin. The arcs represent empty and doubly occupied orbitals and the two spin-coupling steps for single occupation. Each path satisfying the endpoint constraint defines one CSF. Compute the reachable path counts and arc weights at each node first to establish deterministic ranking and unranking. For large spaces, retain only the graph, necessary local couplings, and coefficient vectors.
2. Express the Hamiltonian using the spin-free generators
   \(E_{pq}=\sum_{\sigma}a^\dagger_{p\sigma}a_{q\sigma}\) and
   \(e_{pq,rs}=E_{pq}E_{rs}-\delta_{qr}E_{ps}\). Implement local actions using the split-graph segments and coupling rules in OpenMolcas as a reference. The CI solver obtains \(\sigma=H_Ac\) and a diagonal preconditioner through `matvec/matmat`. Reserve explicit small-space matrices for independent validation or an explicit dense solver selection.
3. Use the same spin-free generators and CI path conventions for the 1- and 2-RDMs and σ. Verify indexing through traces, partial traces, symmetries, and energy reconstruction. The energy uses chemists' notation and the spin-summed, **ordered** two-body RDM, with \(\mathrm{Tr}\,D=N\) and \(\sum_{pr}\Gamma_{pp,rr}=N(N-1)\).
4. The DRT fixes \(S\) exactly. Use the same graph procedure for closed-shell singlets, bond-breaking singlets, odd-electron doublets, and triplets. The number of CSFs and the length of each Davidson vector still grow combinatorially. Include multiple roots, the subspace, and RDM workspace in the memory budget.

### 2.2 AO→MO transformations and orbital–CI macroiterations

The inactive density \(D_c=2C_cC_c^\mathsf{T}\) gives the active one-electron matrix
\[
h^A=C_A^\mathsf{T}\bigl(h+J[D_c]-K[D_c]/2\bigr)C_A.
\]
Compute the inactive energy from the same \(D_c\). Add nuclear repulsion exactly once as an explicit scalar. Start with the existing fixed-space CAS core-folding path. When moving the shared logic into a method-independent `ao2mo` interface, the original `fci` callers must continue to pass their tests.

- After each rotation, construct the active `aaaa` block and the mixed blocks required by the orbital gradient and Super-CI. List the index requests for each contraction first, reusing permutations of blocks such as \(paaa\) as needed. Then batch the requests through the existing AO2MO implementation. Generate one- and two-body data from the same C and integral snapshot. Derive the budget from the active-space size, block outputs, and state held by the consuming routines. Use selected blocks for native-direct and DF. The full dense AO/MO transformation serves as a small-system reference.
- The nonredundant orbital angles connect inactive↔active, inactive↔external, and active↔external spaces. Use \(C'=C\exp(\kappa)\) with \(\kappa^\mathsf{T}=-\kappa\). Rotations within each group are gauge freedoms eliminated by the reduced coordinates. Check \(C^\mathsf{T}SC=I\) on input and output.
- Follow the OpenMolcas macroiteration sequence. Prepare the integrals at the current \(C\), solve for the CI root of the exact target spin and its RDMs, assemble the orbital gradient and Super-CI model, then compute and reevaluate a trial rotation before the next macroiteration. The Super-CI sequence is `SXHAM → DAVCRE →` normalize the rotation parameters by the reference component `→ ROTORB`. Retain an explicit model for small-space validation and solve for low roots using operator actions in large spaces. See [Super-CI construction and step calculation](https://github.com/Molcas/OpenMolcas/blob/v26.10/src/rasscf/sxctl.F90#L456-L577) and [exponential rotations](https://github.com/Molcas/OpenMolcas/blob/v26.10/src/rasscf/rotorb.F90#L266-L282).
- Super-CI provides the main step in v1. Level shifts, step limits, and optional `QUNE` acceleration follow a separate forward-solver policy. The `QUNE` reference uses a low-rank inverse Hessian history, a line search, and damping when the energy rises. Report the energy, CI residual, orbital gradient, and rotation magnitude at every macroiteration. Final convergence requires simultaneous checks on CI, orbital stationarity, and energy change. Use OpenMolcas numerical defaults and iteration counts for diagnostics. The specified physical error tolerances determine acceptance. [QUNE reference](https://github.com/Molcas/OpenMolcas/blob/v26.10/src/rasscf/qune.F90#L249-L308) · [Convergence checks](https://github.com/Molcas/OpenMolcas/blob/v26.10/src/rasscf/rasscf.F90#L1367-L1393)

### 2.3 AD contract

The explicit physical inputs include at least \(S,h,g,E_{\rm nn}\). The same density-fitting factors or native data may also supply the integrals. Express \(C^\mathsf{T}SC=I\) in an orbital frame that follows the metric so the derivatives include both \(\delta S\) and changes in the electronic integrals. On a local branch with fixed `(N, ncas, spin2, core, active, root)`, define
\[
R(z;p)=\left(
 \partial_{\kappa} E(C,c;p),\,
 (H_A(C;p)-\mathcal E)c,\,
 \tfrac12(c^\mathsf{T}c-1)
\right),\quad z=(\kappa,c,\mathcal E).
\]
Here \(\mathcal E\) is the eigenvalue of the active Hamiltonian. Add the inactive energy and nuclear repulsion to obtain the total energy. Use the graph-based σ for the CI part, retaining both the CI dependence of the orbital gradient and the orbital dependence of the CI equations. Construct the coupled products \(Jv,J^\mathsf{T}v\) with `jax.linearize` and transpose actions. Reuse the implicit JVP/VJP of `attach_root`. The forward solver controls Super-CI, trial steps, acceleration, and Davidson choices. The converged physical equations determine the derivatives.

- **Validate energy and state derivatives separately.** Energy derivatives may exploit stationarity. CI and 1-/2-RDM responses, as well as subsequent PT/PDFT responses, must include coupled orbital and CI changes. Fix the local phase by requiring positive overlap with a validated reference state. Eliminate within-group orbital gauge freedom when comparing physical RDMs or AO quantities.
- **Specify differentiation support for each backend.** Validate JVPs and VJPs with respect to \(S,h,g,E_{\rm nn}\) at the array interface. Test DF factors as differentiable input arrays. For the native path, validate at least MO coefficient and fixed-topology nuclear coordinate responses. Propagate nuclear and basis parameter gradients through existing differentiable AO array sources. Treat exponent and contraction coefficient response in native selected AO2MO as a separate capability check. Report unsupported perturbation directions explicitly. All delivered energy and RDM paths must preserve the responses within their stated capabilities.
- Implicit differentiation requires an isolated, converged root in a fixed space. Provide inspectable diagnostics for invalid electron or space counts, nonconvergence, changes of root space, and singular response. Validate the first version on a fixed single-state branch. Before adding state averaging, fix the root set, weights, and gauge, and handle isolated equally weighted subspaces and near-degeneracies.

## 3. Frozen references

### 3.1 Independent calculations performed for this plan

The all-electron calculations used PySCF `2.9.0`, `cart=False`, `symmetry=False`, charge 0, and coordinates in Å. Use RHF for `spin=0` and ROHF otherwise. The HF settings are `conv_tol=1e-13`, `conv_tol_grad=1e-9`, and `max_cycle=100`. The CASSCF settings are `conv_tol=1e-12`, `conv_tol_grad=1e-8`, and `max_cycle_macro=100`. First compute fixed-orbital CASCI from the same HF orbitals, then optimize CASSCF independently from that initial HF frame. MO indices start at 0. The default active columns are the `ncas` columns starting at `ncore`.

| ID | Exact input | Inactive / CAS / \(2S\) | \(E_{\rm CASCI}\) | \(E_{\rm CASSCF}\) |
|---|---|---|---:|---:|
| H2-S | H \((0,0,0)\), H \((0,0,0.74)\), STO-3G | 0 / (2e,2o) / 0, `nelecas=(1,1)` | −1.137283834488502 | −1.137283834488502 |
| H2-T | Same as H2-S, ROHF `spin=2` | 0 / (2e,2o) / 2, `nelecas=(2,0)` | −0.530773357001458 | −0.530773357001458 |
| H2-R | H \((0,0,0)\), H \((0,0,1.4)\), 6-31G | 0 / (2e,2o) / 0, `nelecas=(1,1)` | −1.051606680216211 | −1.065638305056641 |
| LiH-C | Li \((0,0,0)\), H \((0,0,1.6)\), STO-3G | 1 / (2e,2o) / 0, `nelecas=(1,1)` | −7.862128833372132 | −7.881045251314651 |
| H3-D | H \((0,0,0)\), H \((0,0,0.90)\), H \((0.85,0,0.31)\), 6-31G, ROHF `spin=1` | 0 / (3e,3o) / 1, `nelecas=(2,1)` | −1.510677772022706 | −1.524105411664464 |

Energies are in \(E_h\) and include nuclear repulsion. For H2-S, H2-T, and H3-D, \(\langle S^2\rangle\) is \(0,2,0.75\), respectively. Displacing the second H in H2-R along \(z\) gives a PySCF analytic CASSCF gradient of \(+0.067936230549270\,E_h/a_0\). Fully reconverged central differences at step sizes \(2\times10^{-3}\) and \(10^{-3}\,a_0\) give \(+0.067936320232942\) and \(+0.067936333740581\,E_h/a_0\), respectively. The reference conversion factor in Å/Bohr is `0.52917721092`.

The fixed PySCF analytic gradient for H3-D is
\[
\begin{pmatrix}
-0.015587542014807&0&-0.028379625416768\\
 0.094323792061573&0&-0.042777051454901\\
-0.078736250046767&0& 0.071156676871669
\end{pmatrix}E_h/a_0.
\]

### 3.2 Cross-check against the OpenMolcas release

The official [`test/standard/000.input`](https://github.com/Molcas/OpenMolcas/blob/v26.10/test/standard/000.input#L12-L34) specifies H₂ at \(x=\pm0.35\) Å with the `h.DZ....` basis, the original symmetry settings, and CAS(2,2). The [reference check](https://github.com/Molcas/OpenMolcas/blob/v26.10/test/standard/000.input#L70-L72) in the same input gives \(E_{\rm RASSCF}=-1.141134852262\,E_h\). Reproduce this case independently. Match the contracted basis exported by OpenMolcas and the initial active orbitals, then compare the GradSCF total energy for the same singlet within \(2\times10^{-7}\,E_h\). The evidence at this stage is the verified official record for the pinned release. For an actual cross-run, save the input, OpenMolcas log, and exchanged S/h/ERI data separately. Report this check independently of the PySCF comparisons in Section 3.1.

### 3.3 Existing GradSCF baseline

Running `tests/fci/test_response.py` from this worktree at `a3555de5` with local JAX 0.8.1 gave **5 passed, 2 failed**. Both existing `test_energy_and_density_jvp_vjp` variants (dense and Davidson) raised a `ValAccum` type error when transposing `lax.map` in the Hermitian eigenpair response. B00 records this as a preimplementation check. Retest in the existing JAX/JAXLIB 0.10.0 Linux CPU float64 environment. If the failure persists, resolve it separately as a shared eigenpair response defect before implementing the CASSCF state differentiation that depends on it. Validate energy and CI/RDM response separately.

## 4. Fixed acceptance matrix

All errors are absolute unless an entry specifies a relative measure. Use CPU float64 for derivative and reference tests and fixed deterministic inputs for ground-state roots. For each case, write the actual test first, observe RED, then implement the minimum needed to pass.

### G. CSF graph, σ, and CASCI

| ID | Fixed inputs and independent reference | GREEN criteria |
|---|---|---|
| G01 | Test the singlet/triplet of CAS(2,2), doublet/quartet of CAS(3,3), and singlet/triplet/quintet of CAS(4,4). Count independently using \(d_S=d(M_S=S)-d(M_S=S+1)\). | Require path counts of 3/1, 8/1, and 20/15/1, respectively. Exhaustively check the rank/unrank bijection in each small space. Include \(S=0\), \(S=N/2\), and forbidden parity or occupation combinations. |
| G02 | Use a fixed real symmetric synthetic model. Set \(p,q=0,\ldots,m-1\), \(P=0,\ldots,2m-1\), \(h_{pq}=\delta_{pq}(-1.2+0.43p)+0.11/(1+p+q)\), \(L_{P,pq}=0.07\cos[1+(P+1)(p+q+2)]+0.03/(1+\lvert p-q\rvert+P)\), and \(g_{pqrs}=\sum_P L_{P,pq}L_{P,rs}\). Use \(m=2,3,4\) from G01. Construct an independent test reference using \(S^2\) in determinant space and successive Clebsch–Gordan coupling, with explicit ordering and phases. | In the same spin coordinates, the maximum deviation from the reference for each σ column and the diagonal must be \(\le 2\times10^{-11}\,E_h\). The lowest root and complete small-space spectrum must agree within \(10^{-10}\,E_h\), with a Hermiticity defect of \(\le 2\times10^{-12}\,E_h\) in each spin block. |
| G03 | Compare the graph-based 1- and 2-RDMs of the converged G02 states with the determinant RDMs computed by the tests. | Require a maximum elementwise difference of \(\le10^{-10}\). Errors in the electron count from the trace, the 2-RDM contraction, the reconstructed energy, and \(\langle S^2\rangle=S(S+1)\) must each be \(\le10^{-10}\). |
| G04 | For the CAS(12,12) singlet, verify the DRT arc count \(d=226512\) and the 32 uniformly sampled indices \(0,\lfloor(d-1)/31\rfloor,\ldots,d-1\) given by \(i_k=\lfloor k(d-1)/31\rfloor\). For the CAS(8,8) singlet, use the same G02 model to check a σ action over all components with the normalized vector formed from \(\sin(1+i)\). | Report the static node and arc counts for large-space graph construction and ranking/unranking. Check JAX array shapes and workspace for the CAS(8,8) action. Only graph and coupling data, input/output vectors, and bounded blocks may be required. Reserve the full determinant space and the \(d_\mathrm{CSF}^2\) matrix for the independent numerical reference. Rerun the small spectra with an explicit `solver="davidson"` where applicable. Require a CI residual of \(\le10^{-9}\,E_h\). |
| G05 | Run CASCI for H2-S, H2-T, H2-R, and H3-D from Section 3.1 with the reference orbital partitions. | Require a total energy difference of \(\le2\times10^{-9}\,E_h\) and a difference in \(\langle S^2\rangle\) of \(\le10^{-9}\). Use the same \(S=0\) graph for singlet H₂ after stretching. |

### A. AO2MO, inactive core folding, and stationary orbitals

| ID | Fixed inputs and independent reference | GREEN criteria |
|---|---|---|
| A01 | Use the G02 synthetic integrals with \(m=7\), `core=(0,3)`, `active=(4,1,5)`, `external=(2,6)`, and `enuc=0.27`. Build equivalent ERI, packed, and DF representations from the columns of L. Set \(S=I+0.03uu^\mathsf{T}\) and \(u_p=1/(1+p)\). Use \(C=L_S^{-\mathsf T}\exp K\) with \(L_S=\operatorname{chol}(S)\) and \(K_{pq}=0.09\sin(1+p+q)\) for \(p>q\), completing K by antisymmetry. Use the full AO→MO transformation and existing `fold_core` as the reference. | Preserve the active column order. The maximum difference in \((h_A,g_{AAAA},E_c)\) between dense, s4, and DF with the same factors must be \(\le2\times10^{-11}\,E_h\). Check the nuclear repulsion count explicitly. |
| A02 | Use the LiH-C basis and coordinates from Section 3.1. Compare the exact MO transformation and native selected AO2MO on the same AO model. Compare DF against the ERIs reconstructed from its own factors. | Across exact/s4/direct, the maximum difference in active integrals, inactive energy, and mixed blocks paaa and pqaa (p and q span the current MOs) must be \(\le2\times10^{-10}\,E_h\). Audit array shapes in the native production path to confirm that it retains only the requested blocks and bounded work arrays. |
| A03 | For the physical arrays in A01 and MO coefficients in A02, take deterministic directions \(v_i=\sin(i+1)/\|v\|\), project onto the required symmetry, and normalize. Use \(w_i=\cos(i+1)/\|w\|\) as the scalar projection seed. Use FD steps \(2\times10^{-4},10^{-4}\). | For the array path, the JVP/VJP dot-product error for \(S,h,g,C,E_{\rm nn}\) and the DF factors must be \(\le 2\times10^{-9}\). The scalar directional derivative must differ from an independent two-sided FD by \(\le2\times10^{-6}\). For the native selected path, check responses to differentiable MO coefficients C and nuclear coordinates. Rebuild integrals for the coordinate comparison. |
| C01 | Start the H2-R macroiterations from the initial CASCI calculation in `3.1`. | Explicitly require a CI residual infinity norm of \(\le10^{-9}\,E_h\), a nonredundant orbital gradient infinity norm of \(\le10^{-7}\,E_h\), and a total energy difference of \(\le10^{-10}\,E_h\) between the last two accepted steps. The energy must differ from independent CASSCF by \(\le10^{-8}\,E_h\) and lie at least \(0.01\,E_h\) below fixed-orbital CASCI. |
| C02 | Treat Li \(1s\) in LiH-C as an inactive doubly occupied orbital and include it in nonredundant optimization. | Require a total energy difference of \(\le2\times10^{-8}\,E_h\) from the reference and the stationarity criteria of C01. The orbital orthogonality error must satisfy \(\|C^\mathsf{T}SC-I\|_\infty\le10^{-10}\). The initial CASCI must be independently reproducible. Preserve the original values and object ownership of `mf.mo_coeff/mo_occ/e_tot/scf_result`. |
| C03 | Use the H3-D ROHF doublet input. | Target \(\langle S^2\rangle=0.75\) with active electron counts (2,1), a total energy difference of \(\le2\times10^{-8}\,E_h\), and the CI and orbital convergence criteria of C01. |
| C04 | Apply a fixed internal rotation \(\exp K_b\) separately to each of the three A01 partitions for CAS(2e,3o), nelecas=(1,1), spin2=0. Construct the antisymmetric matrix \(K_b\) within each group as in A01 with the coefficient changed to 0.17. Solve again for the same isolated root. Separately, use the initial LiH-C orbitals and CASCI root to construct explicitly the small Super-CI subspace spanned by the reference and single orbital actions. | For the three internal rotations, require a total energy difference of \(\le2\times10^{-9}\,E_h\) and a maximum difference of \(\le2\times10^{-8}\) in the 1-RDM transformed back to the AO basis. Compare the Super-CI overlap, Hamiltonian action, and low roots against an explicit small-space projection in the same gauge. Require a maximum difference of \(\le2\times10^{-9}\) and check \(C^\mathsf{T}SC\) against the orthogonality criterion after the limited rotation step. |
| C05 | Test overlapping, duplicate, and out-of-range active indices, inconsistent \(2S/2M_S\), an artificially degenerate CAS(2,2) singlet (h=g=0), invalid `max_cycle=0`, and a `max_cycle=1` limit on LiH-C. | Input errors identify the specific field. Nonconvergence, inadequate root separation, and unsupported backend derivatives must produce distinguishable failure diagnostics on the corresponding outputs. |

### D. Physical response and cross-version regression

| ID | Fixed inputs and independent reference | GREEN criteria |
|---|---|---|
| B00 | Run the baseline `tests/fci/test_response.py` and record JAX/JAXLIB, platform, commit, and command. | Pass in the primary acceptance environment, JAX/JAXLIB 0.10.0 on Linux CPU with float64, including the existing dense and Davidson eigenpair/RDM JVPs and VJPs. This check addresses the local failures in Section 3.3. Energy-only tests cannot replace it. |
| D01 | Test end-to-end H2-R derivatives. Displace the z coordinate of the second H, rebuild integrals, and reoptimize at \(h=2\times10^{-3},10^{-3}\,a_0\). Compare with the analytic gradient and both central differences in Section 3.1. | The AD JVP and VJP must differ by \(\le2\times10^{-8}\,E_h/a_0\) and each must differ from the reference by \(\le3\times10^{-6}\,E_h/a_0\). The translational derivative corresponding to the sum of the two atomic forces must be \(\le2\times10^{-7}\,E_h/a_0\). |
| D02 | On the allowed H3-D branch, compare each atom's XYZ response with the analytic CASSCF gradient from the ROHF guess in Section 3.1. Use both D01 steps for reoptimized FD along the normalized direction defined by \(v_{I\alpha}=\sin(1+3I+\alpha)\). | Require a maximum componentwise error of \(\le10^{-5}\,E_h/a_0\). The directional derivative must differ from each FD by \(\le10^{-5}\,E_h/a_0\). Both displacement sizes must yield branches meeting the same spin and convergence conditions. |
| D03 | Test the H2-R state response of the AO 1-RDM and active 2-RDM along the same geometric direction. Align orbitals to the same reference frame at each displacement before comparing active RDMs, or use transformed physical quantities. Normalize the projection defined by \(w_i=\cos(i+1)\). | Require a VJP/JVP dot-product difference of \(\le2\times10^{-8}\) and a scalar directional difference of \(\le8\times10^{-6}\) from fully reoptimized FD. The first derivative of the electron count from the trace must be \(\le10^{-8}\). Include CI and MO relaxation regressions that energy-only tests would miss. |
| D04 | Run eager, `jit`, and `jit(value_and_grad)` with the explicit H2-R inputs `(S,h,g,E_nn)` and orbital seed. For each input, construct symmetric directions as in A03 and run fully reconverged FD at both step sizes. Reorthogonalize the seed with the changing metric before solving. Rerun the existing FCI and relevant AO2MO tests at every stage. | Require an eager/JIT energy difference of \(\le10^{-10}\,E_h\), an energy derivative difference of \(\le10^{-8}\) along the same direction, and a difference of \(\le3\times10^{-6}\) from reconverged FD for each normalized input direction. Repeated inputs must yield the same branch. Claim `vmap` or GPU coverage only on platforms where the same tests actually pass. |

## 5. Dynamic correlation roadmap and postprocessing contract

Downstream methods read a common CASSCF result snapshot containing the active-space definition, total spin, root, inactive and external orbitals, validated 1- and 2-RDMs, access to higher-order contractions on demand, and explicit derivative validity information. Section 4 defines acceptance for the first CASSCF release. Select one postprocessing method at a time and report its \(H_0\), frozen space, root, energy convention, and response coverage.

### 5.1 Survey of multireference perturbation theory

| Method family | Physics and implementation | Validation and extension sequence |
|---|---|---|
| **SC-/PC-NEVPT2, NEVPT3** | The central definitions are the Dyall \(H_0\) and the external excitation classes. Strong contraction aggregates contributions by class. Partial contraction retains more degrees of freedom. Supply higher-order active RDMs or equivalent direct contractions on demand. Freeze the SC, PC, and third-order working equations separately. | **The first MRPT target is SS SC-NEVPT2**. Match each excitation-class energy against PySCF and OpenMolcas before validating the total energy and response. Use OpenMolcas as the PC-NEVPT2 reference and handle third order in a separate stage. [Original SC/PC paper](https://doi.org/10.1063/1.1515317) · [PySCF reference](https://pyscf.org/user/mrpt.html) · [OpenMolcas NEVPT2](https://molcas.gitlab.io/OpenMolcas/sphinx/tutorials/tut_nevpt2.html) · [SC-NEVPT3](https://pubmed.ncbi.nlm.nih.gov/16468852/) · [PC-NEVPT3 equations and C₂ comparison](https://annali.unife.it/iuss/article/download/330/283) |
| **CASPT2 / CASPT3** | Record the generalized Fock zeroth-order partition, internal contraction metric, near-zero denominators, and level/imaginary/IPEA shifts separately. Extending SS to MS or XMS introduces an effective Hamiltonian, state weights, and rotations. Verify the CASPT3 equations and their reuse of CASPT2 amplitudes separately. | Compare SS CASPT2 with OpenMolcas at the same shift. Then compare CASPT3 with the published RS2→RS3 reference. Once conditions are fixed, test near-intruder diagnostics and fixed-branch JVPs/VJPs separately. [Original CASPT2 paper](https://doi.org/10.1063/1.462209) · [OpenMolcas CASPT2](https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/caspt2.html) · [Original CASPT3 paper](https://doi.org/10.1080/002689796173967) |
| **MRMP2 / MRMP3 and arbitrary orders** | Hirao-type MRMP2 and the distinct third-order partitioning schemes have their own definitions. Only after fixing a common \(H_0,W,Q\) should we evaluate extending the existing `mp.series` scheme, which uses an order-specific source term and the same zeroth-order resolvent. | Validate second-order amplitudes and energy components first. Proceed to higher orders for the selected partition once the DRT, external-space projection, RDM contractions, and root response are complete. [Hirao MRMP2](https://doi.org/10.1016/0009-2614%2892%2985354-D) · [Third-order partitioning reference](https://dspace.library.uu.nl/bitstream/handle/1874/727/chapter2.pdf) · [GradSCF series engine](src/gradscf/mp/series.py#L351) |
| **MRCI / MRCC** | MRCI builds external configurations or an internally contracted space from a CAS reference and reuses Hamiltonian actions and eigenpair response. Specify the MRCC reference state, parametrization, and root response separately for each method variant. | Fix the CAS reference snapshot interface and external-space conventions first. Then compare against OpenMolcas GUGACI and the selected MRCC scheme, respectively. [OpenMolcas GUGACI](https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/gugaci.html) |

### 5.2 MC-PDFT translation and AD

The local wiki entry `sources/Multiconfiguration Pair-Density Functional Theory.md` points to `.wiki/raw/Papers-exported-PDFs-4/J. Chem. Theory Comput.-2014.pdf`. The original file has SHA-256 `87113cb08cf6a2e82d9d1f0a14714dc549d727b923afa9f198f79fb1d826a27b`. The equations follow pages 2–4 of the original paper and its on-top translation. Check the erratum when using the paper's numerical results for nonsinglets. [Original paper](https://doi.org/10.1021/ct500483t) · [PySCF on-top implementation](https://pyscf.org/_modules/pyscf/mcpdft/otfnal.html) · [Original ft paper](https://doi.org/10.1021/acs.jctc.5b00609)

Pure MC-PDFT uses the full-system \(D\) to compute
\[
E_{\rm MC\text{-}PDFT}=E_{\rm nn}+\mathrm{Tr}(hD)
+\tfrac12\mathrm{Tr}(J[D]D)+E_{\rm ot}[\rho,\Pi],
\]
where \(\Pi\) is the **unordered** on-top pair density. Multiply the contraction of the ordered spin-summed \(\Gamma\) at coincident grid points by \(1/2\). The active cumulant plus the full-system \(\rho_\alpha\rho_\beta\) can reconstruct this density. The single-determinant closed-shell limit is \(\Pi=\rho^2/4\), and the one-electron limit is \(\Pi=0\). When the existing GradSCF pointwise XC kernel returns energy per unit volume, accumulate grid contributions as \(w_g e_g\).

- \(R=4\Pi/\rho^2\), \(\tilde\rho_\pm=\rho(1\pm\zeta)/2\).
- **t-GGA** uses \(\zeta=\sqrt{1-R}\) for \(R<1\) and zero elsewhere. Define the gradient features passed to the GGA as \((1\pm\zeta)\nabla\rho/2\). Omitting the \(\nabla\zeta\) term in the spatial gradient leaves the parameter derivative of \(\zeta(R)\) in the AD calculation.
- **ft-GGA** uses the square root for \(R<0.9\). For \(0.9\le R<1.15\), use the polynomial \(Ax^5+Bx^4+Cx^3\) with \(x=R-1.15\). Set the result to zero elsewhere. Use the fixed coefficients \(A=-475.60656009\), \(B=-379.47331922\), and \(C=-85.38149682\). Add \(\pm\rho\zeta'(R)\nabla R/2\) to the gradient features, where \(\nabla R=4\nabla\Pi/\rho^2-2R\nabla\rho/\rho\). Check the value and first and second derivatives at each join.
- Test `tPBE` and `ftPBE` first. Fix the same grid, AOs, and CAS RDMs and compare \(\rho,\Pi,R,\tilde\rho,\tilde g,E_{\rm ot}\) and the pure MC-PDFT total energy against PySCF. Follow the reference low-density branch for \(\rho<10^{-15}\). Set R=1 at low density and R=0 at points with \(\Pi=0\). Spatial derivatives vanish in the protected region. Check the physical zero-density limit. For t, check the value and one-sided convention at \(R=1\) and select inputs away from the join for numerical AD comparisons. For ft, check continuity and two-sided FD at the joins. Validate AO/grid, CI, and orbital responses together for postprocessing geometry derivatives.

## 6. RED → GREEN sequence

1. **Establish the baseline and test conventions.** Record B00 first and implement the G01–G04 tests and explicit references. The first GREEN requires a fixed-total-spin CSF graph, matrix-free σ, and RDMs.
2. **Connect the active Hamiltonian.** Observe RED for A01–A03 and G05, then connect CASCI using `ao2mo` and the existing core folding. Validate dtype, AO source, frozen indices, and budget separately.
3. **Implement orbital macroiterations.** Pass the C04 small-model and invariance tests first, then connect the C01–C03 Super-CI macroiterations and C05 diagnostics. Compare energies, stationarity, and orbital frames at this stage. Record the OpenMolcas cross-check separately.
4. **Implement coupled response.** Write D01–D04, then attach the implicit response to the same physical `R(z;p)`. Final GREEN includes energy and state/CAS RDM checks. Rerun the relevant numerical and response tests whenever the convergence algorithm, memory path, or compilation boundary changes.
5. **Add postprocessing.** After CASSCF passes acceptance, follow the method sequence in Sections 5.1 and 5.2 to establish separate numerical baselines and AD acceptance tests before enabling each interface.

The planned tests are `tests/mc/test_csf.py`, `test_casci.py`, `test_ao2mo.py`, `test_casscf.py`, and `test_response.py`. Use the following fixed regression command.

```bash
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 \
  PYTHONPATH=src python -m pytest -q tests/mc tests/fci/test_response.py tests/ao2mo
```

For the native stage, first build with the repository command `PYTHONPATH=src python -m gradscf.integrals._native.build` and then run the selected native cases. Record the source commit, JAX/JAXLIB, device, dtype, active space, solver, thresholds, and test exit status with the results.
