# Source index

The [main Julia program](bloqade/r3g_sge_integrated.jl) is the integrated Bloqade solver. Its full filename includes `sge`. Use the source links below to read or propose changes. The ZIP files under [data](../data/) contain numerical records.

| Task | Start with |
| --- | --- |
| Inspect piecewise-constant propagation | [Segment selection and duration handling](bloqade/r3g_sge_integrated.jl#L516-L529) |
| Inspect weighted MaxCut and warm starts | [Weighted objective](bloqade/r3g_sge_integrated.jl#L4599) · [Warm-start loss](bloqade/r3g_sge_integrated.jl#L4701) · [Terminal state](bloqade/r3g_sge_integrated.jl#L4856) |
| Check an implementation against independent propagation | [Sparse reference](correction/segment12.jl) · [Julia tests](../tests/segments.jl) |
| Trace the numerical experiments | [Study code](studies/) · [Data and code map](../docs/STUDIES.md) |
| Compute sector changes and the cost of copying a wait | [Reuse analysis](analysis/reuse.py) · [Shared-wait policies](analysis/decisions.py) · [Numerical audit](analysis/audit.py) |
| Reproduce the six figures | [Plotting code](plotting/draw.py) · [Reproduction commands](../README.md#reproduce-the-current-analysis) |

The integrated script can launch distributed calculations. For a small first test, run `julia --project=ChenQAOA tests/segments.jl` from the repository root after installing the [Julia environment](../README.md#julia-regression-tests).

See the [contribution guide](../CONTRIBUTING.md) to submit a change.
