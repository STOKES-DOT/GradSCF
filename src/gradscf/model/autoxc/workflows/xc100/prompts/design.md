# Design Prompt · XC100 potential search

## Campaign and evaluation

Use the active mode attached to this brief. `standalone_potential`,
`open_xc`, and `frozen_hybrid` take a complete potential.
The evaluator compatibility mode `open` takes a correction added once to
the fixed PBE/PW92 potential.
PBE/PW92 is a scoring control. The default swarm founder is Slater exchange
in `x_local`, with the other five genes inactive.

For each closed-shell XC100 molecule, GradSCF uses the archived cc-pVTZ
target density matrix $D_{\mathrm t}$. It evaluates the candidate on this
fixed input and obtains $D_{\mathrm{out}}$ from one Aufbau diagonalization
per score evaluation. The AO operators are in the same basis.

$$
F_\theta=T+V_{\mathrm{ext}}+J[D_{\mathrm t}]
        +V_{\mathrm{xc},\theta}[D_{\mathrm t}],
\qquad
W_m=\sum_i f_i\varepsilon_i(F_\theta)
     -\operatorname{Tr}[(F_\theta-T)D_{\mathrm t}].
$$

A trial can require many such diagonalizations during coefficient fitting.
The density stays fixed as an input throughout the fit. Density L1 and L2
compare the output and target densities on the molecular grid, relative to
the corresponding target norm. Treat these as frozen-reference diagnostics.
Independent self-consistency, transfer to new molecules, and orbital response
require separate tests.

## Fields and gene slots

| Gene slots | Inputs and operators |
| --- | --- |
| `x_local`, `c_local` | `n` |
| `x_semilocal`, `c_semilocal` | `n`, `grad`, `sigma`, `s`, `u`, `lap`, `q`, `z` |
| `x_nonlocal` | Density fields plus `tau` and `alpha`. In `frozen_hybrid`, also `hf_exchange`. |
| `c_nonlocal` | Density fields plus `tau` and `alpha`. In `frozen_hybrid`, also `pt2_oep` and `pt2_energy`. |

An active nonlocal gene must use `tau`, `alpha`, or a declared orbital term.
`tau` and `alpha` are pointwise orbital-dependent descriptors. The HF term
provides an explicitly nonlocal AO operator, and PT2 uses occupied and
virtual orbitals internally. The active registry exposes scalar fields and
the listed orbital channels. Occupied and virtual orbital arrays, eigenvalues,
and arbitrary two-point kernels have no slots in the expression language.

At each grid point, `n` is the regularized spin-summed density
$\sqrt{\rho^2+\rho_0^2}$ with $\rho_0=10^{-12}$ in atomic units.
`grad` is $|\nabla\rho|$, `sigma` is its square, and `lap` is
$\nabla^2\rho$. With $k_F=(3\pi^2 n)^{1/3}$,

$$
s=\frac{\mathrm{grad}}{2k_F n},\qquad u=\frac{s^2}{1+s^2},
\qquad q=\frac{\mathrm{lap}}{4k_F^2n},\qquad z=\frac{q}{\sqrt{1+q^2}}.
$$

$$
\tau=\tfrac12\sum_{\mu\nu}(D_{\mathrm t})_{\mu\nu}
        \nabla\chi_\mu\cdot\nabla\chi_\nu,
\qquad
\alpha=\frac{\tau-\sigma/(8n)}{3k_F^2 n/10}.
$$

Design derived features with `+`, `-`, `*`, `/`, `**`, `sqrt`, `exp`,
`log`, `log1p`, and `tanh`. A small neural component can be written as
named affine combinations and `tanh` activations using the same allowed
inputs and fitted parameters. For example, a bounded gradient network
can use `n**(1/3)*u*a*tanh(w*u+b)`, with `a`, `w`, and `b` declared.
Express each layer with scalar definitions. The interface accepts these
expressions as the model representation. Literal exponent magnitude is at
most eight. Across the formula and definitions there are at most 16,000
characters and 2,048 expression nodes, with a depth of 64 per expression.

## Frozen orbital channels

In `frozen_hybrid`, each molecule's own qualified iKS archive supplies the
occupied and virtual orbitals and orbital energies. The campaign prepares
orbital contributions at this fixed reference and reuses them across
coefficient evaluations for the same kernel, range, and scale.

| Term | Enters the AO operator in Wu–Yang | Enters reconstructed XC energy |
| --- | --- | --- |
| `hf_exchange` | Frozen restricted exchange $-K[D_{\mathrm{iKS}}]/2$ | Matched HF exchange energy |
| `pt2_oep` | Finite-basis multiplicative PT2-OEP projected into AO space | Matched frozen doubles PT2 energy |
| `pt2_energy` | — | Frozen doubles PT2 energy |

`pt2_oep` obtains its source exclusively by AD of the frozen PT2 Lagrangian,
including orbital and denominator response. The evaluator builds the source
in bounded blocks. A failed build invalidates the evaluation.

Declare one `orbital_terms` item per component with `kind`, `kernel`,
`range`, and `coefficient` naming a declared parameter. With
`kernel="coulomb"`, use `range="full"` and `scale=null`. For `erf`
and `yukawa`, supply a positive fixed `scale` in bohr$^{-1}$ and use
`short` or `long`. The short-range numerators are
$\operatorname{erfc}(\omega r)$ and $e^{-\omega r}$, respectively. The
long-range numerators are their complements to one. Both PT2 kinds also
accept `cross`, the full result minus the short- and long-range results.
This is the mixed term from squaring the sum of the two interactions.
PT2 channel coefficients weight the resulting operators and energies
linearly. A physically tied quadratic mixture requires consistent
coefficients for both pure terms and the cross term. HF and PT2 channel
choices are independent in the evaluator.

### Search the HF control function

For an HF structural proposal, design $g(r_{12})$ in the interaction
$g(r_{12})/r_{12}$. Each HF declaration supplies one basis function
$b_k(r)$ from the full, short-, or long-range numerators above. Their
AO exchange matrices and energies add, so the evaluator implements
$g(r)=\sum_k a_k b_k(r)$ with the declared coefficients $a_k$. Reuse a
coefficient name within the gene to tie amplitudes. Choose kernel families,
ranges, and fixed length scales in the outer search. Let the inner fit
determine the amplitudes. Express new shapes as sums of supported kernels.

Use constant-fraction hybrid exchange and the conventional single-scale
erf switch as controls. Compare at matched endpoints and specify each
comparison width separately. Reserve HF discovery proposals for new radial
shapes, such as two-stage onset or enhanced exchange at intermediate
separation. Give $g(0)$ and $g(\infty)$, explain
the proposed intermediate-distance behavior, and check that the chosen
bounds keep the mixture physically meaningful. Identify the accompanying
density-dependent exchange, including inherited terms. A matched RSH
reference can isolate the effect of the new radial shape.

For example, the following `x_nonlocal` gene implements
$g(r)=a[\operatorname{erf}(0.8r)+\operatorname{erfc}(0.2r)]$.
It has equal short- and long-distance fractions $a$ and an enhanced
intermediate range. The declared bounds ensure $0\le g(r)\le1$.

```json
{
  "kind": "potential",
  "formula": "0",
  "definitions": [],
  "parameters": [{"name": "a", "value": 0.15, "lower": 0.0, "upper": 0.5}],
  "orbital_terms": [
    {"kind": "hf_exchange", "kernel": "erf", "range": "long", "scale": 0.8, "coefficient": "a"},
    {"kind": "hf_exchange", "kernel": "erf", "range": "short", "scale": 0.2, "coefficient": "a"}
  ],
  "hypothesis": "In the assigned exchange gene, test enhanced intermediate-distance HF exchange. Compare with the parent and with a constant fraction a at matched endpoints. Keep the inherited density exchange fixed for the matched control and check for double counting."
}
```

A zero scalar formula plus an orbital term is an active gene. Keep at least
one scalar field in the assembled potential, as in the Slater founder.
Include any scalar complement that belongs to the assigned gene. A `pt2_oep` term
already includes its matched energy. Declare a separate `pt2_energy` term
only when it has a distinct role in the total correlation weight.

## Fit and rank

The inner fit uses AD and bounded optimization over all shared operator
coefficients of the assembled potential. It maximizes the mean Wu–Yang
improvement per electron over PBE. Use the worker's projected-gradient
convergence setting. The packaged swarm configuration uses an infinity
norm threshold of $10^{-6}$. After that fit, `frozen_hybrid` can fit one
distinct coefficient used exclusively by `pt2_energy` across the batch
against the energy component of the score.

- **`standalone_potential` and `open`** use the mean of
  $(W_m-W_m^{\mathrm{PBE}})/(N_{e,m}\,10^{-3}\mathrm{Ha})$.
  Use density errors as separate diagnostics and follow the controller's
  selection policy for any near tie.
- **`open_xc`** gives equal weight to $(W_m-W_m^{\mathrm{PBE}})/(N_e s_W)$
  and $1-|E_{\mathrm{xc}}-\mathrm{Exc\_TZ}|/(N_e s_E)$. Here $s_W$ is the
  batch mean PBE variational gap per electron and $s_E$ is the batch mean
  PBE absolute XC energy error per electron. Reconstruct the energy at
  $D_{\mathrm{out}}$.
- **`frozen_hybrid`** uses an independently converged and qualified iKS
  value $W_m^*$ per molecule. Compute the per-electron deficit
  $e_W=\max(0,W_m^*-W_m)/N_e$ and absolute energy error
  $e_E=|E_{\mathrm{xc}}-\mathrm{Exc\_TZ}|/N_e$ at the target.
  The four components are $w/(1+e/s)$ with weights
  $(40,30,15,15)$ for Wu–Yang, energy, relative L1 and relative L2,
  respectively, and scales $(10^{-3}\,\mathrm{Ha}/e^-,10^{-3}\,\mathrm{Ha}/e^-,
  0.01,0.01)$. Average the molecular scores. An excess of more than
  $10^{-8}\,\mathrm{Ha}/e^-$ above $W_m^*$ invalidates the result.

In the modes that score energy, the scalar potential is integrated along
the linear density-matrix path from zero to the designated endpoint $D$.

$$
E_Q[D]=\int d\mathbf r\,\rho_D(\mathbf r)
             \int_0^1 v_{\mathrm{xc}}[tD](\mathbf r)\,dt .
$$

Density, its derivatives, and $\tau$ scale together before recomputing the
derived fields. The evaluator uses 96 quadrature nodes. Frozen HF and PT2
energies are added separately with their declared coefficients. This
reconstruction defines the energy used for scoring. Generalization to other
paths and integrability of the designed potential require independent checks.

## Use feedback for the next proposal

In single-agent mode, submit the complete expression or correction according
to the active mode. In a swarm activation or replacement, return only the
assigned gene with its own definitions and parameters. Read the parent
genome, allowed inputs, recent trials, and parent metrics. The controller
handles removals, crossover when GA is enabled, and the coefficient fit of
the assembled candidate.

Compare against a matched parent under the same mode and data. For example,
test whether adding AD-derived PT2-OEP changes Wu–Yang and density beyond a
PT2 energy-only control, while comparing the energy contribution consistently.
Distinguish improvements in the four components where available. A lower
energy error alone leaves the Wu–Yang result of an energy-only term
unchanged. Use failures, active bounds, and diminishing score gains to
choose a new mechanism or simplify the current one. Record the proposed
form in the JSON and the physical motivation and matched control in
`hypothesis`. Treat measured reward, component scores, and fitted parameter
values as evaluator outputs.
