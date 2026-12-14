# Downstream numerical acceptance and derivative evidence

This audit, dated 2026-11-10, uses the queue08 JSONL, manifests, comparisons and JUnit XML already downloaded to this directory.

All three parent/candidate comparisons passed, covering 98 paired stage records. Six mean-field/TD methods on H2 contributed 48 pairs, four GW/BSE methods on H2 contributed 40 pairs and G0W0/BSE on water contributed 10 pairs. Every **recorded finite numerical value** differed by 0.0 Ha. The computed/converged/branch masks, stability and screening/response flags agreed. A missing diagnostic marked `null` does not imply a zero residual. These results establish numerical preservation for identical inputs and algorithms. They do not establish basis or frequency-grid convergence or accuracy against an external reference.

## Input and source evidence

- Slurm job `119123` ran on node `n006`, AMD EPYC 9654. All workflows used CPU float64 with affinity `[8]`. Parent steps 42/43/44 and candidate steps 45/46/47 ran sequentially. Every process reported returncode=0. Both environments used `OMP/OPENBLAS/MKL_NUM_THREADS=1`, `GRADSCF_NATIVE_THREADS=8` and JAX compilation cache=false.
- Both versions used JAX/JAXLIB 0.10.0, NumPy 2.4.4 and SciPy 1.17.1 with identical native SHA256 `9f8da65e0e55…` and probe SHA256 `98f7ee1f656d…`. The manifest field `git_head` contains a parent/candidate label. Source hashes confirm the lineage. All 559 comparable parent Python sources match the baseline `c5c8b28e8838132c30b6074c0690f029a87edabe` in `initial_manifest.json`.
- Only four production source files changed hash between parent and candidate, namely `tools/features.py`, `tddft/execution.py`, `tddft/response.py` and `tddft/casida.py`. **The GW/BSE production source was identical.** All existing Python files listed in the candidate manifest were checked against the current candidate.
- H2 used a separation of 0.74 Angstrom, Cartesian STO-3G, PBE/grid0 and GW `nw=16`. Water used O(0,0,0), H(0,±0.757,0.587) Angstrom, Cartesian def2-SVP (25 AOs), PBE0/grid3 and `nw=32`. Both used full SCF. GW used exact-pair spectral factors from the actual SCF solution (tol=1e-12) without supplied or frozen QP or screening poles.
- The SCF energy, density and orbital-gradient thresholds were 1e-11 Ha, 1e-10 and 1e-9. GW used outer tol=1e-7 Ha, max_cycle=80 and damp=.3. The scGW settings were beta=20 Ha^-1 and mixing=.5. BSE Davidson targeted 1 root with tol=1e-9. Each calculation comprised a first call and one warm repeat with a fresh object.

See the [SCF/TD comparison](comparison-scf-td.json), [H2 GW/BSE comparison](comparison-gw-bse.json), [water GW/BSE comparison](comparison-water-gw-bse.json), `raw/{parent,candidate}-*.manifest.json` and `*.process.json`.

## GW/BSE results with the strongest evidence

The table uses the candidate warm records. The corresponding parent and first-call values were identical. Energies and residuals are in Ha.

| System and method | Maximum recorded QP residual | Lowest BSE-TDA root | Lowest full BSE root | Maximum BSE residual |
| --- | ---: | ---: | ---: | ---: |
| H2/PBE → G0W0 | 1.5534e-12 | 0.9937300677584563 | 0.9561325943682494 | 1.5919e-16 |
| H2/PBE → evGW | 9.8253e-8 | 0.9847018473753023 | 0.9533415736028890 | 4.9648e-16 |
| H2/PBE → qsGW | Diagnostic unavailable | 0.9847018473753023 | 0.9533415736028890 | 4.9648e-16 |
| Water/PBE0 → G0W0 | 2.5843e-9 | 0.2799177651932867 | 0.2781340077459504 | 1.6109e-10 |

The computed/converged masks were true for all 2 H2 QPs in each of the first three GW methods and for all 25 water QPs. All available G0W0/evGW branch masks were also true. Every BSE root above had converged/stable/response_valid/screening_valid set to true. G0W0 recorded the actual KS screening spectrum. The evGW screening spectrum agreed with its updated QPs. No initial KS levels were reported as computed QPs.

The H2 Matsubara scGW forward calculation converged in 44 iterations with fixed-point residual=9.912610573939688e-8 Ha, particle-number error=0, total energy=-1.136829584446466 Ha and `mo_energy=null`. This verifies that the finite-temperature imaginary-axis solver remains operational. It provides no static QP/BSE spectrum.

All six H2 SCF calculations converged. The three HF total energies were approximately -1.116759307396426 Ha and the three PBE values approximately -1.151021650280414 Ha. TDA and full TD forward runs completed for RHF/UHF/RKS/UKS. The runner recorded null for every TD residual, so only energy and convergence agreement can be reported. TD operator residuals were unavailable.

## Derivative and training evidence

`raw/ad-families.xml` records **93 passed, 2 failed, 0 skipped**, with pytest taking 1191.107 s and process returncode=1. Both failures involved `test_neural_scf_force_training[implicit/explicit]`. The `runpy` call raised FileNotFoundError while reading `examples/training/train_neural_scf_forces.py`, before numerical validation began.

The following checks passed.

- `test_molecular_gw_hybrid.py` passed 18/18, including 8 full relaxed-KS/native-geometry/G/W JVP/VJP tests for PBE0 and wb97xd crossed with G0W0/evGW/qsGW/scGW. Each test solved again at displacements of 3e-4 and 1e-4 Bohr and checked finite differences (atol=3e-6, rtol=4e-5), JVP/VJP consistency and the translational sum rule. The scGW assertions included particle error<1e-9 and fixed-point residual<1e-8. The XML does not record the actual maximum derivative error. Assertion tolerances cannot substitute for measured errors.
- `test_response_external_memory.py` passed 23/23, covering three restricted training modes and two unrestricted occupations crossed with three modes (9 fixed_density/explicit/implicit training checks in total), the full four-layer AO/global-grid NN Hessian action and direct J/K consumer selection.
- `test_scf_orbital_native_geometry.py` passed 4/4 for UKS/GKS crossed with implicit/unrolled. Native geometry VJP was compared with a five-point difference at 1e-4 Bohr. The implicit branch also included second-order curvature checks.
- `raw/policy-green.xml` records 10/10, including auto+tol0, reuse of the direct program after a budget rejection of the packed cache, direct custom_xc parameter JVP/VJP/FD, dynamic updates and opaque fallback. Forward performance comparisons alone cannot validate these behaviors.
- The new `test_workflow_reuse_integration.py` module in `raw/integration.xml` passed 14/14, covering real GW/BSE sources, preservation of existing SCF state, screening and capability limits. The full batch recorded 51 passed and 2 failed. The other two cases failed older count assertions for streamed preparation.

The separate rerun in `raw/force-training.xml` recorded **5 passed / 52.02 s**.
`raw/force-training.process.json` recorded returncode=0 (2 force-training, 2 NNAO direct-energy and
1 methane basis-gradient test). This rerun covered both earlier missing-fixture failures. The original failure records are retained.
The earlier `raw/final-regressions.process.json` still records returncode=-11 and remains a failure.
Separate reruns in fresh processes passed 25 streamed, 14 real-workflow, 17 BSE/fusion and 20 SCF/GW/BSE reuse checks. An additional 2 shared direct coordinate AD tests passed. The cause of the original combined-process crash remains unknown.

## Support limits and interpretation of timings

- GHF/GKS completed only generalized SCF. Both TD calls explicitly rejected the request with `Generalized spinor response is not implemented`. The 8 paired capability rows record those checks separately from TD results.
- Static TDA and full BSE completed for G0W0/evGW/qsGW on the actual inputs above. Both scGW BSE calls rejected the request because validated analytic continuation and QP coverage were unavailable. The 4 paired capability rows do not count as successful BSE or full-spectrum calculations.
- Combined forward and derivative acceptance for the four GW methods covers only these small molecules, the specified exact-pair approximation and explicit frequency grids. This batch produced no new benzene GW/BSE, generalized spinor GW/TD or scGW→BSE results.
- Each condition had **one warm sample with a fresh object**. The first call combined compilation, execution and cache state inherited from preceding cases. Matching CPU and affinity cannot remove changes in load, frequency or runtime environment. Even unchanged GW stages often ran faster. Warm candidate/parent time ratios for H2 G0W0/evGW/qsGW were approximately .61/.60/.61. Those differences cannot be attributed to a GW algorithm change.
- The warm water G0W0→BSE workflow took 92.1797→80.3781 s and full BSE took .359623→.358476 s. With only one paired observation, **this report makes no GW/BSE speedup claim**. Cumulative process peak RSS changed from 2.76273→2.80269 GiB for water and from 1.43171→1.44313 GiB for H2 GW/BSE. These are whole-process peaks and do not isolate incremental memory by stage or show substantial memory savings.

The evidence supports numerical preservation. The missing-fixture rerun passed. See the main report for the independent reruns of the batch that crashed.
