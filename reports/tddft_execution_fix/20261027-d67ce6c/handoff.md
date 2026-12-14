# Handoff

The implementation used `/Users/jiaoyuan/.codex/worktrees/9515/GradSCF` on branch
`perf/td-response-execution-20261027`. Starting from d67ce6c, five production commits addressed
compilation entry points, grid MO fields, shared packed J/K, the CPU RI→GPU boundary and optional solver counters.
No merge or push had occurred at handoff. The original workspace HEAD, index and 4096 untracked files were unchanged.

With the final source on CPU1, warm end-to-end times fell from 9.308 to 2.369 s for water/PBE TDA,
7.821 to 1.448 s for full TDDFT, 12.743 to 6.177 s for CH₂O/PBE0 and 70.636 to 14.841 s for OH/UKS.
Benzene on CPU8 (4 physical cores, 8 logical CPUs) went from 145.625 to 64.804 s. Each case comprised one first call
and three warm runs with fresh objects. Every root passed the original-operator residual check. Keep the intermediate `final`
data separate from `final-verified`. CPU1 results do not support direct speed ratios with GPU or CPU8.

For fresh water objects, warm compilations fell to zero from four distinct TDA programs and three full-response programs.
The four TDA compilations corresponded to different programs. Benzene used 6/12 actual columns.
The planned batch32 did not pad those actions to 32. All solver safeguards remain in place.
Full diagnostics also include a five-column spectral observation outside the solver.

The passing regressions covered 55 CPU, 13 GPU and 8 solver/status cases plus 6 full geometry/NNAO checks.
MACE used a small random model fixture. Trained weights and force supervision remain unverified.
Explicit RI geometry tracing is still rejected. Opaque/global NN callbacks remain nonlocal and dynamic.

For CPU90, estimated packed temporaries fell from 525 MB to 6 MB and action time from 0.475 to 0.160 s.
The GPU60 default ran about 24% slower than the earlier private TD path while reducing temporaries from 108 MB to 16 MB.
It ran faster than the earlier shared row-wise path. This trade-off precludes a general claim of GPU speedup.
Measured RSS and XLA estimates are reported separately.

See `report.md` for the full conclusions, `before_after.csv` for matched performance and `acceptance.json`
for numerical thresholds. Three JSONL files contain the raw repeat, compilation and action records.
Complete logs, HLO, NPZ and XML reside in the Git-ignored `raw/evidence/`, with hashes in `raw_artifacts.json`.
See `commands.txt` and the harness README for reproduction. All calculations ran on n002/V100 in Slurm allocation
110155 on jy_gpu_2. The allocation was cancelled after completion. Do not reuse the old job ID.
