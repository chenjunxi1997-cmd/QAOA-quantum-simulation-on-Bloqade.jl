# Weighted MaxCut on three-dimensional Rydberg arrays

**[Main Julia source · r3g_sge_integrated.jl](src/bloqade/r3g_sge_integrated.jl)** · [Source index](src/README.md) · [Contributing](CONTRIBUTING.md) · [Open a pull request](https://github.com/chenjunxi1997-cmd/QAOA-quantum-simulation-on-Bloqade.jl/compare)

This repository contains the corrected Bloqade.jl implementation, simulation data and analysis for weighted MaxCut on three-dimensional Rydberg arrays. The current study asks how much cut weight is lost when a wait optimized for one drive phase is reused after reversing the last four mixers. All results are **classical simulations**.

**Correction notice.** The previous implementation could evaluate a pulse on the wrong side of a floating-point boundary. Use the corrected pulse tables below for the original optimization experiments. The earlier console logs and saved notebook outputs have been retired. See [what changed and why](docs/CORRECTION.md).

[Julia 主程序](src/bloqade/r3g_sge_integrated.jl) · [中文复现指南](docs/GUIDE_zh.md) · [如何提交代码修改](CONTRIBUTING.md#中文指南)

原始论文的更正数据和最新脉冲复用结果采用不同的归一化方式。

## Start here

| Task | Files |
| --- | --- |
| Inspect the current results | [Six vector figures](results/figures/) · [Tables](results/tables/) · [Paired contrasts](results/tables/reuse_contrast.csv) |
| Reproduce the pulse-reuse analysis | [Analysis](src/analysis/) · [Plotting](src/plotting/) · [Compact arrays](data/pulse_reuse/) |
| Check the corrected original study | [2,200 pulse records](data/01_corrected/pulses.csv) · [Depth curves](data/01_corrected/depth.csv) · [Complete numerical tables](data/01_corrected/results.zip) |
| Inspect position, pulse and noise inputs | [20 weighted layouts](data/inputs/) · [Individual noise trajectories](data/noise/) |
| Run or inspect the solvers | [Julia and Bloqade](src/bloqade/r3g_sge_integrated.jl) · [Correction and independent propagation](src/correction/) · [Julia environment](ChenQAOA/) |
| Find earlier experiments | [Study index](docs/STUDIES.md) · [Data by study](data/) · [Code by study](src/studies/) · [File-level inventory](docs/file_index.csv) |

## Reproduce the current analysis

Use a normal Git checkout and Python 3.12. Run the following in a POSIX shell. The analysis uses the supplied candidate scores. It does not rerun optimizers or time evolution.

~~~bash
git clone https://github.com/chenjunxi1997-cmd/QAOA-quantum-simulation-on-Bloqade.jl.git
cd QAOA-quantum-simulation-on-Bloqade.jl
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py all
~~~

The three steps can also be run separately.

| Command | What it checks or produces |
| --- | --- |
| `python reproduce.py verify` | Checks [SHA-256 digests](SHA256SUMS), archived files, pulse hashes, reference scores, noise means and standard errors. NumPy is sufficient. |
| `python reproduce.py analysis` | Rebuilds the paired comparisons and policy tables under a fresh `build/analysis-*` directory. Checks 552 matched search trajectories, calibration results, the study tables and compact arrays. Requires NumPy and pandas. |
| `python reproduce.py figures` | Writes six PDFs under `build/figures/` using NumPy and Matplotlib. Checks the phase identities and seven paired contrasts with 20,000 stratified bootstrap draws. |

On Windows, use Git Bash with `python` in place of `python3`, and activate the environment with `source .venv/Scripts/activate`. The digests cover raw bytes, so `.gitattributes` turns off line-ending conversion. Clone again if your checkout predates that file.

Run these commands with assertions enabled. Committed tables and figures remain unchanged. Tiny changes in PDF bytes can arise from fonts or library versions. For the numerical definitions, array ordering and units, see [the data guide](docs/STUDIES.md).

## Main comparison

At a fixed duration of 3.47 µs, we keep the pulse area unchanged and redistribute the three waits between the last four pulses. Each sign selects one of eight first waits. A sector is one half of that grid. The main sample contains 30 ten-atom and 20 twelve-atom layouts, each with eight static displacement fields. Fields are paired within a layout and the two sizes carry equal weight.

| Observable | Zero outer gaps | Equal gaps |
| --- | ---: | ---: |
| Sector changes after reversal | 10.52% | 10.21% |
| Exact grid index changes | 26.25% | 46.67% |
| Mean loss after reselection in the copied sector | 0.001607 | 0.001588 |
| Mean loss from copying the exact wait | 0.003221 | 0.006659 |
| Mean of the separately optimized peak scores | 0.56399 | 0.54050 |

The mean cost of copying a wait increases by 0.003438 of total target weight. The descriptive paired 95% interval is [0.001652, 0.005235]. Nearly all the increase is recoverable by scanning the copied sector. The switch-rate interval does not establish equivalence. The ordering can reverse under other timing and error models. The comparison of reuse costs is retrospective. The calibration experiment met three of its four planned criteria. The upper endpoint for sector error exceeded 5%.

## Julia regression tests

The pinned environment was recorded with Julia 1.10.12. The test loads the physics definitions without starting the distributed optimizer.

~~~bash
julia --project=ChenQAOA -e 'using Pkg; Pkg.instantiate()'
julia --project=ChenQAOA tests/segments.jl
~~~

The tests cover zero and tiny intervals, the consistency of weighted objectives and terminal states, and five corrected schedules on 12-atom arrays checked against independent sparse propagation. Full simulations require additional software and computing time. Study-specific dependencies and historical inputs are documented in the [study index](docs/STUDIES.md).

## Scope

The original study is described in [Chen and Beterov, arXiv:2611.13796](https://arxiv.org/abs/2611.13796). Use the [correction record](docs/CORRECTION.md) when interpreting earlier optimization results. The present analysis concerns finite pulse libraries and accepted embeddings. It provides no hardware benchmark or general advantage over classical algorithms.

This distribution contains research code and numerical data. The manuscript, editorial correspondence, private reviews and machine-specific caches are excluded.
