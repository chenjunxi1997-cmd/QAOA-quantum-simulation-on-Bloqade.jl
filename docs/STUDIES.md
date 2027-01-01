# Study map and data conventions

The numbered directories follow the corrected three-dimensional Rydberg study. Earlier exploratory and control samples keep their own identifiers. Some studies reuse layouts and fields, so stacking all files as independent experiments would overcount observations.

| Phase | Question or role | Data | Source |
| --- | --- | --- | --- |
| 1 | Corrected optimization, controls, sweeps and noise | [Corrected](../data/01_corrected/) | [Correction](../src/correction/) |
| 1, follow-up | Geometry, replay, magnetization and paired comparisons | [Data](../data/01_reassessment/) | [Code](../src/studies/01_reassessment/) |
| 2 | Branch formation and geometric perturbations | [Data](../data/02_branch_geometry/) | [Code](../src/studies/02_branch_geometry/) |
| 3 | Transfer and pair controls | [Data](../data/03_transfer/) | [Code](../src/studies/03_transfer/) |
| 4 | Topology, matching and phase dependence | [Data](../data/04_topology/) | [Code](../src/studies/04_topology/) |
| 5 | Branch controls, exposure and pulse delays | [Data](../data/05_branch_controls/) | [Code](../src/studies/05_branch_controls/) |
| 6 | Multilayer continuation and sensitivity | [Data](../data/06_multilayer/) | [Code](../src/studies/06_multilayer/) |
| 7 | Parity, dense scans and held-out comparisons | [Data](../data/07_parity/) | [Code](../src/studies/07_parity/) |
| 8 | Independent geometry model | [Data](../data/08_geometry/) | [Code](../src/studies/08_geometry/) |
| 9 | One-step calibration and timing transfer | [Data](../data/09_calibration/) | [Code](../src/studies/09_calibration/) |
| 10 | Replication and earlier panels | [Data](../data/10_replication/) | [Code](../src/studies/10_replication/) |
| 11 | Timing, shaped controls and equal-call search | [Data](../data/11_timing_search/) | [Code](../src/studies/11_timing_search/) |
| 12 | Cross-check of phases 10 and 11 | [Data](../data/12_cross_checks/) | [Code](../src/studies/12_cross_checks/) |
| 13 | Response at finite duration | [Data](../data/13_duration_response/) | [Code](../src/studies/13_duration_response/) |
| 14 | Waveform and calibration controls | [Data](../data/14_waveforms/) | [Code](../src/studies/14_waveforms/) |
| 15 | Site selection, position sensing and holdout | [Data](../data/15_position_sensing/) | [Code](../src/studies/15_position_sensing/) |
| 16–25 | Partial calibration, nonlinear response, scaling and resource checks | [Data](../data/16_25_partial_calibration/) | [Code](../src/studies/16_25_partial_calibration/) |
| 26 | Reuse cost and common-wait decisions | [Tables](../results/tables/) | [Code](../src/analysis/) |
| 27 | Compact arrays and six vector plots | [Data](../data/pulse_reuse/) | [Code](../src/plotting/) |

## Using a study folder

The [inventory](file_index.csv) records original relative names, sizes in bytes and SHA-256 digests for files in the numbered study data and source directories. The [root manifest](../SHA256SUMS) covers all tracked files except itself. The uncompressed CSV previews in 01_corrected are also included in its ZIP. Count them only once. The phase 15 packs separate main data, predictions and holdout data. Each ZIP can be opened independently.

From the repository root, use the exact numbered directory name. The unpack command verifies each data member before combining the data with that study's code under build. It refuses to overwrite an existing destination.

~~~bash
python reproduce.py unpack 12_cross_checks
(cd build/12_cross_checks && python verify.py)
python reproduce.py unpack 16_25_partial_calibration
~~~

For the calibration study the original quick workflow is available in the unpacked folder as `bash replay.sh quick` with that study's Python dependencies. Use a fresh directory for each replay. A full numerical run is much more expensive and may require GNU utilities, Bash, Linux x86-64, a recent C++17 compiler and machine-specific vector instructions. CPU runtimes are provenance measurements on the original machine. They are not portable benchmarks. For earlier studies, study scripts preserve their original relative directory conventions and may need outputs from prior stages. Historical presentation and internal review files were removed from the executable replay scripts. The root analysis is the supported entry point for the current numerical claims.

## Pulse labels in 01_corrected

The label column of [pulses.csv](../data/01_corrected/pulses.csv) determines the preparation and mixer. The other settings columns do not: free and plus share the same method, epsilon and sign.

| Label | Preparation and mixer | epsilon | sign | Repetitions | Depths | Gamma bound (µs) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| cold | Uniform, p = 1/2 | 0 | +1 | 1 | 1–20 | 1 |
| free | Uniform, p = 1/2 | 0 | +1 | 1 | 1–10 | 3π |
| warm | GNN probabilities | 0.2 | −1 | 3 | 1–10 | 3π |
| e1 | GNN probabilities | 0.1 | −1 | 1 | 1–10 | 3π |
| e3 | GNN probabilities | 0.3 | −1 | 1 | 1–10 | 3π |
| zero | GNN probabilities | 0 | −1 | 1 | 1–10 | 3π |
| plus | GNN probabilities | 0 | +1 | 1 | 1–10 | 3π |
| plus02 | GNN probabilities | 0.2 | +1 | 1 | 1–10 | 3π |

The GNN probabilities are the PGNN rows of the [instance file](../data/inputs/instances_n12_inst20_16efd892.txt), clipped to [epsilon, 1 − epsilon]. The sign multiplies the detuning Ω(2p − 1) added during each mixer. It has no effect for uniform probabilities. The settings are defined in [refit.jl](../src/correction/refit.jl).

## Current array axes

In data/pulse_reuse/observations.npz, truth and predict have shape (50, 8, 8, 8). The axes are layout, displacement field, condition and wait. Reshape each into (50, 8, 2, 2, 2, 8) in NumPy C order to separate the condition into spacing u, clock α and sign s. Signs are ordered positive then negative. The first wait is x = m/4 µs for one-based m from 1 to 8. The short sector ends at m = 4. In the fixed-time comparison α = 1. Outer gaps vanish at u = 0 and all three gaps are equal at u = 1. The graphs span five families within each size. The paired resampling seed for the retrospective comparison is 260031.

- Fig. 1 uses the pulse definition and the first displacement of layout 241010001.
- Figs. 2 and 3 use the 25,600 raw candidate scores in the main panel. The display of peak scores covers all 50 layouts.
- Fig. 4 uses the rectangular-pulse coefficients and direct evaluations in phase 13.
- Figs. 5 and 6 use the curvature, predictor errors, site-budget bands and common-wait decisions in the calibration sample.
- The full calibration data include 75 layouts, 535 fields and 34,240 candidate scores. The 50-layout sample is a subset. See reuse.csv for the seven sector boundaries, reuse_contrast.csv for paired intervals and choice.csv for shared-wait decisions.

The plotted score is a fraction of total target weight. The comparison between exact waits is independent of where the grid is divided. The sector component changes with that boundary. The figures keep the negative controls and numerical comparisons separate from the main result.
