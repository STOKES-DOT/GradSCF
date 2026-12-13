# AO-to-MO transformations

`gradscf.ao2mo` owns the shared molecular transformations used by MP, CI, CC,
FCI and response methods. Integral generation and native coordinate products
remain in `gradscf.integrals`.

| Module | Responsibility |
| --- | --- |
| `provider` | Named requests, a shared memory budget and per-frame result reuse |
| `blocks` | Requested dense, packed, DF or native-direct MO blocks |
| `df` | Three-index selected DF factors with auxiliary-axis workspaces |
| `native` | Bounded shell slabs and two-stage half transformations |
| `reference` | Explicit full MO reference tensors and validation |
| `frame` | Pure-JAX occupied/virtual projector frame for fixed orbital selections |
| `spin` | Frozen orbital selections and reference spin conversion |
| `response` | Existing occupied/virtual response slices |

The package exports functions directly:

```python
from gradscf import ao2mo

c_occ = mo_coeff[:, :nocc]
c_vir = mo_coeff[:, nocc:]
ovov = ao2mo.transform_eri_block(
    (c_occ, c_vir, c_occ, c_vir),
    eri_pair_matrix=eri_pair_matrix,
    max_memory=60000,
)
```

Supply exactly one of `eri`, `eri_pair_matrix`, `df_factors` or `direct_basis`.
Four different real coefficient spaces are supported. `transform_integrals`
and `transform_unrestricted_integrals` explicitly return complete MO tensors;
their required output storage remains quartic in the MO dimension.

`max_memory` is a forward-array planning budget in decimal MB, default 60000.
Known inputs, output versions and live transformation buffers share the budget
after a runtime reserve. DF uses auxiliary tiles; native-direct transforms use
whole-shell tiles with compact JAX loops and recomputation during AD. Native
projections and dtype promotion are budgeted before allocating their matrices.
Caller-owned solver/AD histories and process RSS need separate accounting.
For DF batches, each tile projects a shared ordered pair of space IDs
once. The transforms for (occupied, virtual) and (virtual, occupied) stay
distinct for general nonsymmetric inputs. If the live pair intermediates
cannot fit even one auxiliary row, each request is preflighted separately
with space reserved for the other outputs.

`transform_df_factors(B, C_occ, C_vir)` keeps the required complete Qia output
and tiles only its auxiliary workspace; it does not form a four-index tensor
or assume symmetric raw factors. Other live owners use `reserved_bytes`.

Native integrals use float64. MO-coefficient and first/second coordinate products
remain live; unsupported primitive basis-parameter and third coordinate products
raise explicitly.

## Named integral requests

Bind one real orbital frame and one AO source. The space labels are
user-defined single characters. Four labels select a chemists' ERI block.
A leading `Q` followed by two labels selects a three-index MO panel
from metric-whitened dense or packed DF factors.

```python
from gradscf import ao2mo

provider = ao2mo.MOIntegralProvider(
    {"o": c_occ, "v": c_vir},
    df_factors=factors,
    max_memory=4096,
)
qov, ovov = provider.request_many("Qov", "ovov")
qoo = provider.request("Qoo")
provider.clear()
```

For four-index requests the other source options are `eri`,
`eri_pair_matrix` and `direct_basis`. The existing integer-ID batch
API remains available. Both routes share the DF tile executor. It
unpacks each auxiliary tile once per joint group, projects each ordered
pair once and shares matching first contractions with compatible dtypes.
Dense factors can be nonsymmetric. Reversing a pair therefore keeps its
own coefficient order.

Use one provider for one fixed snapshot. In eager mode the provider
retains only outputs explicitly requested by the caller. Subsequent
requests charge these live results to the budget and reuse any applicable
DF panels. Use `clear()` to release retained results. Construct a new
provider after an orbital rotation or a change of source. Inside JIT or
AD, build the provider from the live arguments and group requests in one
`request_many` call. No traced results enter the cache. A provider never
holds a process-wide numerical cache.

## Direct projection of auxiliary integrals

For a fixed basis, `plan.project_three_center(p, aux, left)` gives the
unwhitened half transform `H[P,a,j] = sum_i (P|ij) left[i,a]` for real
MO coefficients. Finish the right projection with
`jnp.einsum("Paj,jb->Pab", H, right)`. Whitening acts on the first
axis after both projections. For large auxiliary spaces iterate over
`plan.three_center_blocks(p, aux, max_rows=64, left=left)` or get both
the metric factor and stream from `plan.metric_and_blocks` with the
same arguments. Apply the complete metric to the collected MO panels.

The CUDA kernel visits each lower triangular pair once and accumulates
both off-diagonal contributions. A tile of R auxiliary rows holds
`R * nleft * nao` output elements. For MO coefficient AD,
`plan.project_three_center(p, aux, left, ad_cache_bytes=64 << 20)`
retains the lower triangle when its FP64 size fits the limit. The
backward pass expands short row tiles by a symmetric gather, with
a 4 MiB target for each dense tile and a minimum of one row. The
limit applies to the packed residual only. Other temporary arrays,
outputs and outer AD storage need separate space. With a zero limit
or an oversized residual, the CUDA transpose regenerates integrals.
Value-only calls keep the fused projection. The streamed helper always
uses recomputation to avoid retaining an entire sequence of tiles.
Both routes support coefficient JVPs, VJPs and Hessian products.
CPU execution of the fixed-basis helper contracts the packed values
of each tile.

## Geometry-dependent MO factors

`plan.geometry_mo_factors(p, aux, left, right, lindep=1e-12)` returns
`(naux, nleft, nright)` with live orbital and auxiliary shell centers and
both real MO coefficient matrices. This interface projects the smaller
space first, finishes the other leg in JAX and whitens the resulting
MO panels using the full moving metric. Its numerical reference is
`transform_df_factors(plan.geometry_factors(p, aux), left, right)`.
Use the existing AO-level factors if the caller already has them or
needs to reuse them across many other spaces.

The CUDA implementation contracts 3c values and derivatives as it
generates them. In a joint pullback the kernel accumulates center and
MO weights in one traversal. CPU contracts geometric derivatives in
the shell loop and uses packed 3c values for the coefficient-only term.
Both routes differentiate the Cholesky solve and support joint Hessian
products. See the [rank and derivative limits](../integrals/_native/README.md#ri-coordinate-products).

## Early contraction of small MO pairs

For ordinary Coulomb blocks, the CUDA planner checks whether all nonempty
requests share two MO spaces after ERI symmetry permutations. For each
pair of columns it forms a rank-one density `D = C_i[:, a] ⊗ C_j[:, b]`.
Contracting legs on the same electron uses direct J. Contracting across
electrons uses direct K. A single batch can supply both channels. JAX
projects the remaining two legs and restores the requested axis order.

The batch uses AO matrices of size `O(B * ncart**2)` for `B` pairs, plus
the shared J/K workspace, MO intermediates and requested outputs. This
avoids materializing a four-index AO tile for these requests. The current
heuristic requires the CUDA v4 J/K kernel, s through g shells and 24 to
65535 Cartesian AOs. For fewer than 96 Cartesian AOs the limit stays
at 25 ordered pairs. Larger bases admit up to 64 independent pairs.
The planner splits them into at most three batches of at most 40 rows
each under the remaining workspace budget. It drops padding before
restoring the original axes. Disjoint or oversized requests use slabs.

When the two contracted legs have the same space ID, J needs only
the lower triangle. For K, the free MO legs must also have equal IDs,
so that exchanging the contracted columns transposes the final matrix.
Distinct IDs retain independent derivatives even for equal-valued
arrays. The thresholds are based on V100 measurements.

The public block API is unchanged. Coefficient, projection and coordinate
products through second order follow the same conventions as the slab
path. Primitive basis coefficients and exponents remain fixed here.

## CUDA native-direct blocks

The [optional LibintX build](../integrals/_native/README.md#cuda-direct-jk)
also provides the Cartesian ERI slab primitive, its JVP and VJP, and their
second coordinate products for ordinary Coulomb integrals through g.
Rebuild the library to enable the new kernel. The public block API and
the four MO coefficient derivatives are unchanged.

The device consumer writes each distinct image of a canonical quartet
inside the selected window. Its transpose sums the weights of exactly
those images. Tails are zero-padded. JAX contracts the resulting tile
with the requested MO spaces and shares partial transforms across requests.
For real spherical MOs, the planner tries lifting the coefficient matrices
once with `C_cart = T @ C_sph` before the AO loops. This can increase tile
storage, especially for higher angular momenta.

The device plan uses the existing staging allowance for the pair metadata
and optional primitive table. The latter is limited to one padded slab
and 256 MiB. Larger tables use on-demand pair expansions. To bound repeated
quartet scans, a padded slab must cover at least 1/16 of the Cartesian
tensor's element count and hold the pair metadata within one slab of bytes.
Narrower tiles, unsupported shells, unavailable CUDA kernels and nonzero
range parameters retain the bounded host path. A spherical lift that
does not fit the declared budget also uses the physical-basis host path.
Set a concrete `jax.default_device(device)` when tracing for an accelerator
so the memory planner can account for device capacity.

`frame.project_frame(C, A0, S, nocc)` projects each fixed initial occupied and
virtual anchor block into the current stationary subspace, then orthonormalizes
it with Cholesky. It defines a local, differentiable frame for the new molecular
CI/FCI frozen/core/active geometry adapter. It preserves the occupied density,
without differentiating arbitrary optimizer recentering rotations. This chosen
gauge need not equal that arbitrary frame away from the anchor geometry; a
rank-losing projection remains nonfinite instead of switching gauges. No SCF,
eigenvalue or orbital-optimization solver is added by this utility.
Selected orbitals follow this anchor convention, not an automatically
recanonicalized core or virtual energy window.
