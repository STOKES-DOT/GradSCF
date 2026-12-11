# Molecular RI-GW scaling standard

## Systems and methods

Use exactly 12, 120, 228, 336, 444, 552, 660, 768, 876, 984, 1092, and
1200 spherical AOs. The numerical series is 12 + 108i for i = 0 through 11.
The benchmark family is finite neutral clusters of 1, 10, 19, 28, 37, 46,
55, 64, 73, 82, 91, and 100 hydrogen molecules with def2-TZVP. Each
hydrogen molecule has 12 AOs and 36 def2-universal-jkfit auxiliary functions.
Use a 0.7414 angstrom bond and a 3.6 angstrom simple-cubic center spacing.
Choose sites from a fixed 5 by 5 by 4 grid in order of increasing squared
distance from the origin, breaking ties lexicographically. For site
coordinates (i,j,k), orient the bond along axis (i+2j+k) modulo 3.
Use the molecular, isolated boundary condition. The family is nested.

Measure molecular G0W0 and full evGW separately with a PBE starting
point. Full evGW updates the energies in both G and W. Retain the complete
occupied and virtual windows for screening and internal Green's functions.
Report energy corrections for the HOMO and LUMO and specify which energies
are updated during evGW. A comparison of two target-only updates requires
that both codes freeze the other energies. An all-orbital evGW solver
requires its own matched comparison. Record the orbital and auxiliary
basis definitions and their ranks. For codes implementing the same RI
representation, match the auxiliary metric, threshold, and orbital windows.

Use the alkane series and separate water, ammonia, methane, nitrogen,
ethylene, CO, and BeO cases for additional convergence coverage. Varying
the basis of water is a separate numerical check.

## Accuracy acceptance

- Use the same frozen mean-field inputs for a before/after GradSCF comparison.
  In particular, use the same RI factors and the same starting potential.
- Compare the QP energies and weights on the same selected branch. The
  optimized and reference GradSCF results must agree to 1e-8 hartree in QP
  energy, with matching computed/converged and branch masks.
- A GradSCF direct CD point requires a maximum QP Dyson residual below
  1e-6 hartree and a finite positive weight. Full evGW must satisfy its
  coupled iteration criterion. Preserve failed roots, spectral branches,
  and iteration counts in the results.
- At each point, refine the frequency/time grid until the largest HOMO/LUMO
  change between successive resolutions is no more than 1e-4 hartree.
  Continue refinement when the comparison fails. Record both resolutions
  and the actual energy difference.
- For a cross-code speed claim, stabilize geometry, basis, RI accuracy,
  frequency evaluation and branch selection first. Require agreement with
  the chosen converged single-point reference to 10 meV for both frontier
  energies. Use the reported convergence criterion of each code and
  capture the final diagnostic. A completed run alone does not qualify.
  Analytic continuation, contour deformation, and spatially truncated RI
  are numerical choices whose accuracy is checked at each size.

## Timing and memory

Record the exact source version, command, node, CPU and BLAS settings,
method, AO count, auxiliary count, occupied/virtual counts, transition
count, target count, frequency/time grids and residual or convergence
data. Report SCF and RI preparation separately from GW. Include compilation
and setup in the first-call time. For warm time, synchronize each solve
and take the median of at least three repeats after the first call with
the same numerical state. Use an analogous repeated execution definition
for compiled external codes and list any start-up differences.

Run the comparison on fixed hardware and CPU affinity. Measure peak
memory in each isolated process or job step. Use the same memory scope
across compared codes. Whole-process peak RSS and additional GW workspace
can be published as different measurements. Preserve timeouts, budget
rejections, failed branches, and unvalidated points in the raw results.

## Fitting and performance criterion

Fit log(time) = a + p log(AO) and log(memory) = b + q log(AO) using the
same 12 accuracy-qualified points for every pair of compared methods.
Report p, q, 95% confidence intervals, R², and the fitted interval. A
separate tail fit can show whether the large-size regime differs. Exclude
incomplete or uncertified points from the fit and disclose each of them.
Treat a fit over a smaller completed interval as a pilot and give its
actual interval and sample count.

The performance target is a time and memory exponent at least as good as
the reference under the matched accuracy conditions. Report the absolute
time, peak memory and crossover as well as the slopes. No performance
claim follows from a low measured exponent by itself.
