# Molecular execution matrix

Run each mode in a fresh process with a matching native build and JAX float64.
Use the [CPU and CUDA build instructions](../src/gradscf/integrals/_native/README.md).
The GPU tests need a range-aware build, and the KS tests need a working
jax-xc installation. From the checkout root run the following shell commands.

```sh
export PYTHONPATH=src JAX_ENABLE_X64=1
for mode in cpu strict hybrid
do
  (
    export GRADSCF_MATRIX_MODE="$mode"
    if [ "$mode" = cpu ]; then
      export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
    else
      export JAX_PLATFORMS=cuda,cpu GRADSCF_TEST_GPU=1
    fi
    python -m pytest -vs --tb=short -rs --durations=0 \
      tests/test_execution_mean_field.py \
      tests/test_execution_correlated.py \
      tests/test_execution_gw_bse.py \
      tests/integrals/test_spdfg_execution.py \
      tests/integrals/test_cuda_range_jk.py \
      tests/integrals/test_device_rinv.py \
      tests/integrals/test_projected_direct.py
  )
done
```

Set `GRADSCF_MATRIX_STORAGE=packed` or `device` to compare triangular
and dense RI on the same orbital and auxiliary bases. Explicit storage
enables def2-universal-jkfit on the supported mean-field and TD cases.
ROHF and ROKS participate in the RI checks. CAM-B3LYP keeps its direct
reference. The small GW
examples use weigend. Set the variable to `auto` for automatic RI
selection or leave it unset for the original direct mean-field matrix.
The RI helper checks that each explicitly requested representation was
actually produced. Use `tests/test_packed_ri_response.py` and
`tests/integrals/test_ri_whitening.py` for dense-reference derivatives,
including metric response, empty spin channels and partial final panels.

For short allocations, run each file separately. Split the correlated file with
`-k 'test_mp or test_singles or test_truncated_ci'` and its complement.
Use `-s` to retain the JSON records marked `METHOD`, `SHELL`, `RANGE` and `RINV`.
Compare corresponding labels across modes, including all roots and both spin
blocks. Each test checks convergence, placement or an independent numerical
invariant as applicable. A host scalar diagnostic does not establish the
execution device of the calculation. The CPU run also uses the device-oriented
one-electron implementation on CPU against an independent libcint reference.

| Test group | Physical input and checks |
|---|---|
| Mean field | LiH and LiH⁺ at 3 bohr. HF and PBE across restricted, unrestricted, generalized and restricted open-shell spin formalisms. Additional closed-shell SVWN, B3LYP, r²SCAN and CAM-B3LYP. TDA and full TDHF/TDDFT on RHF/UHF/RKS/UKS with dipole oscillator strengths. |
| Correlation | Non-symmetric H₄ and doublet H₅ in STO-3G with explicit RI. MP2–4, CIS and CIS(D), truncated CI through quadruples, FCI, CASCI, CASSCF, restricted and unrestricted CC models, triples, EOM-EE/IP/EA and Lambda/RDM checks. A separate direct ROHF H₃/6-31G source exercises the common-orbital open-shell active space. |
| GW and BSE | H₂ and doublet H₃ in STO-3G/weigend. Restricted and unrestricted G₀W₀, evGW₀, evGW, plus restricted qsGW and Matsubara scGW. Singlet, triplet and unrestricted BSE, TDA and full. The scGW observable is the finite-temperature internal energy. |
| Angular momentum | Separate Cartesian and real spherical tests. For each representation validate 25 ordered shell pairs for S, T, nuclear attraction, dipole and the auxiliary metric. Reconstruct both orientations of 125 ordered 3c classes from packed pairs. For J and K, contract an independent density per shell pair against a full CPU ERI oracle and check 625 input/output angular classes each. Use a centered 1e−4 bohr difference for geometry JVPs. Separate long-range tests exercise screening, VJP and HVP with gggg weights. Water cc-pVQZ with def2-universal-jkfit adds real molecular s–g coverage in both AO conventions. |

Standalone point and Gaussian Rinv tests cover 25 ordered pairs, moving the
basis centers and potential origin together. CPU and hybrid exercise libcint.
Strict CUDA checks the device recurrence for both potentials. The dedicated
Rinv tests also exercise Hessian products and tiled partial AO views.
The projected J/K tests differentiate contraction coefficients at fixed
exponents and compare with CPU contracted derivatives and finite differences.
These device-specific unit tests run against the process's first JAX device,
independently of the molecular mode.

The 625 classes validate shell-resolved contractions. They do not exhaust
every individual ERI element, arbitrary basis set or every Cartesian product
of methods, layouts and angular momenta. The molecular placement switch
does not define a periodic or orbital-free execution policy. Run their own
reference tests under `tests/pbc`, `tests/gw/pbc`, `tests/ofdft`,
`tests/dfpt`, `tests/iks`, `tests/gw` and `tests/bse`.
