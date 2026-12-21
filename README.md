<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/gradscf-symbol-dark.svg">
    <img src="assets/brand/gradscf-symbol.svg" alt="" width="60" height="60" align="center">
  </picture>
  GradSCF
</h1>

<p align="center"><strong>Differentiable electronic structure with JAX</strong></p>

<p align="center">
  <a href="https://pypi.org/project/gradscf/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/gradscf?color=3164d9"></a>
  <a href="INSTALL.md#jax-requirements"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-167e80"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-7650b4"></a>
  <a href="https://stokes-dot.github.io/GradSCF_Tutorials/en/"><img alt="Tutorials" src="https://img.shields.io/badge/docs-tutorials-246498"></a>
</p>

<p align="center">
  <a href="https://stokes-dot.github.io/GradSCF_Tutorials/en/">Tutorials</a> ·
  <a href="https://stokes-dot.github.io/GradSCF_Tutorials/zh_CN/">中文教程</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="API.md">API</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#citation">Citation</a>
</p>

GradSCF is a Python package for molecular and periodic electronic structure.
With JAX, you can follow how a change in geometry, basis functions or model
parameters affects an observable. For example, you can calculate the force
along a bond or fit a density functional to measured excitation energies.

## Highlights

- **Differentiable solvers.** Compute the response of [converged states](src/gradscf/solvers/README.md) by implicit differentiation.
- **Molecules and materials.** Predict molecular vibrations and [electronic bands in crystals](examples/pbc/band_structures/).
- **Beyond mean field.** Build correlated wavefunctions or use [GW–BSE](src/gradscf/bse/) to predict optical spectra.
- **Machine learning.** Train [density functionals](examples/training/) and [Gaussian basis sets](src/gradscf/model/nnao/README.md) through self-consistent calculations.

![Geometry and basis feed integrals and grids, electronic states and observables. Reverse-mode gradients return through the same stages to geometry and model parameters.](assets/brand/gradscf-workflow.svg)

## Getting started

### Installation

```bash
python -m pip install gradscf
```

This installs the CPU package from source. See the [installation guide](INSTALL.md)
for build requirements, prebuilt wheels, JAX versions, NVIDIA GPUs, Apple
silicon and optional neural models.

### Differentiate the energy of H₂

How does the energy of H₂ change as its nuclei move apart? The restricted
Kohn–Sham solver with `xc_spec="hf"` computes the restricted Hartree–Fock
energy. JAX differentiates both the moving atomic basis and the SCF calculation.

```python
import jax
import jax.numpy as jnp
from gradscf.scf.inputs import build_rks_integral_inputs
from gradscf.scf.rks import RKSConfig, run_rks_from_integrals_traceable

jax.config.update("jax_enable_x64", True)
hf = RKSConfig(xc_spec="hf", max_cycle=30)

def energy(r):
    atoms = [("H", (0., 0., 0.)), ("H", (0., 0., r))]
    inputs = build_rks_integral_inputs(
        atom=atoms, unit="Bohr", basis="sto-3g", config=hf,
        include_dipole_integrals=False,
    )
    state = run_rks_from_integrals_traceable(**inputs.as_rks_kwargs(), config=hf)
    return jnp.where(state.converged, state.total_energy, jnp.nan)

value, slope = jax.value_and_grad(energy)(1.4)
print(value, slope)
```

At 1.4 bohr, the energy is **−1.11671433 Ha** and dE/dR is **+0.02845406 Ha/bohr**.
The positive slope means a small stretch raises the energy.
See [geometry examples](examples/geometry/) for Cartesian gradients and second derivatives.

## GradSCF in action · Herzberg–Teller coupling in BODIPY

Which vibration contributes most to the S₀ → S₁ transition dipole change?
Starting from B3LYP/def2-SVP, GradSCF differentiates the dipole through evGW
and the full Bethe–Salpeter equation (BSE). The squared projection onto each
of the 57 ground-state vibrations gives its linear Herzberg–Teller strength.

[![BODIPY mode 44 and the evGW–BSE Herzberg–Teller strengths](reproducibility/gw_bse/bodipy_ht/bodipy.svg)](examples/bse/bodipy_ht.py)

**Mode 44 at 1410.64 cm⁻¹ contributes 25.75%** of the total unbroadened
strength. To reproduce this number on CPU, run the following from the root of
a [source checkout](https://github.com/STOKES-DOT/GradSCF). It reads the
[saved dipole derivative](reproducibility/gw_bse/bodipy_ht/) and projects it
onto displacements that already include the zero-point amplitude.

```python
import jax.numpy as jnp
from examples.bse.bodipy_ht import response

cm, displacement, dmu_dR = response()
amplitude = jnp.einsum("cai,kai->kc", dmu_dR, displacement)
strength = jnp.sum(amplitude**2, axis=1)
k = int(jnp.argmax(strength))
share = 100 * strength[k] / strength.sum()
print(f"Mode {k + 1} at {cm[k]:.2f} cm⁻¹ contributes {share:.2f}%")
```

To recompute the electronic response, follow the [GPU instructions](reproducibility/gw_bse/bodipy_ht/#recompute-on-a-gpu).
This requires the current CUDA source build and JAX-XC.

## Supported methods

| Family | Selected methods |
| --- | --- |
| [Mean field](API.md#how-the-molecular-scf-paths-compare) | RHF, UHF, ROHF, GHF, RKS, UKS, ROKS, GKS, [orbital-free DFT](src/gradscf/ofdft/) |
| Correlated wavefunctions | [MP2–MPn](src/gradscf/mp/), [CI](src/gradscf/ci/), [FCI](src/gradscf/fci/), [CCSD(T), UCCSD](src/gradscf/cc/), [CASCI, CASSCF](src/gradscf/mc/facade.py) |
| Excited states | [TDA, TDHF, TDDFT](examples/tdscf/), [EOM-EE/IP/EA-CCSD](src/gradscf/cc/eom/) |
| [Many-body perturbation theory](src/gradscf/gw/api.md) | G₀W₀, evGW₀, evGW, qsGW, scGW, [BSE](src/gradscf/bse/), experimental [RO-GW/X-BSE](src/gradscf/bse/XBSE.md) |
| [Periodic systems](src/gradscf/pbc/) and response | k-point sampling, bands, [DFPT](src/gradscf/dfpt/), [phonons](src/gradscf/pbc/VIBRATIONS.md), [electron–phonon coupling](src/gradscf/gw/ep_coupling/) |
| [Machine learning](src/gradscf/model/) and inverse DFT | [Custom XC](src/gradscf/dft/FUNCTIONAL.md), neural XC and kinetic energy, NNAO, [inverse KS references](src/gradscf/dft/iks/) |

Reference states, derivative orders and device support vary by method. See
the [API guide](API.md), [numerical checks](reproducibility/ad_showcase/)
and [changelog](CHANGELOG.md) for details.

## Citation

Cite the [GradSCF release](https://github.com/STOKES-DOT/GradSCF/releases) or
commit used in your work, together with the relevant methods. The BODIPY
example uses [GW](src/gradscf/gw/__init__.py) and [BSE](src/gradscf/bse/REFERENCES.md).

<a id="code-origins"></a>

## Contributing and license

[Report an issue](https://github.com/STOKES-DOT/GradSCF/issues) with a minimal
example, version, device and numerical settings. Please include a focused
regression test with code changes.

GradSCF builds on [GradTDDFT](https://github.com/STOKES-DOT/GradTDDFT).
Original code is [MIT licensed](LICENSE). See notices for
[PySCF](src/gradscf/cc/NOTICE.md), [native integrals](src/gradscf/integrals/_native/README.md),
[libKEDF](src/gradscf/ofdft/LICENSE.libKEDF) and [MACE-JAX](src/gradscf/model/nnao/vendor/mace-jax/UPSTREAM.json).
