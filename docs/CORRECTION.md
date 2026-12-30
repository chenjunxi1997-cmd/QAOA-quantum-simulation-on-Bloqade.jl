# Correction to piecewise-constant propagation

The last repository snapshot before this correction is [0a5312b](https://github.com/chenjunxi1997-cmd/QAOA-quantum-simulation-on-Bloqade.jl/tree/0a5312bb14762ae1679219ea92875b30db9038ef). It is retained for provenance. Its output logs are unsuitable as corrected reference data.

## What failed

The old interface converted waveform boundaries to differences and advanced an accumulated clock. Reconstructing the left endpoint could place it just before a boundary. Evaluating a discontinuous drive there selected the previous Hamiltonian for an entire segment. The appropriate remedy for a piecewise-constant waveform is to select the intended segment by its index and an interior sample, evolve for its actual duration, and skip zero-length segments. The fix is specific to constant segments. Finite ramps use separate propagators.

Independent replay of the original 20-instance main experiment found discrepancies above 5 × 10⁻⁷ in 26 of 600 warm-start records and 0 of 400 cold-start records. The affected warm-start chains were instance 20, repetition 1, depths 4–10, and instances 2, 12 and 13, repetition 3, at depths 5–10, 5–10 and 4–10 respectively. These counts refer to the main chains before refitting. They are distinct from the number of schedules in the corrected release.

## What to use

- [Production implementation](../src/bloqade/r3g_sge_integrated.jl) and [independent segment model](../src/correction/segment12.jl).
- [Corrected pulse table](../data/01_corrected/pulses.csv). Join on label, instance i, repetition r and depth p. Read exactly p alternating gamma and beta pairs in microseconds. The SHA-256 field is the digest of the little-endian Float64 sequence. The preparation adds 0.1 µs to T.
- [Corrected results](../data/01_corrected/results.zip). The original pulse replay comparisons primary.csv, other.csv, changed.csv and fusion.csv contain superseded values, so they are excluded. The corrected fusion_fixed.csv remains. The legacy notebook's commands survive as [examples](../examples/legacy_recipes.md) without stored outputs.
- [Trajectory arrays](../data/noise/) follow the row order of noise_cold.csv and noise_warm.csv inside the corrected archive. Each record has 300 trajectories. The arrays ra and raro hold values before and after the readout model. Instance, depth, model, scale and pulse_sha256 identify each row.

## Boundaries of reproducibility

The main verification, analysis, plotting and Julia regression commands need no old optimization checkpoint. The scripts under src/correction also preserve the historical investigation. The legacy replay harness expects the authors' original checkpoint tree, ancillary source files and previous manuscript data. It is an archival procedure rather than the public verification entry point. Its frozen helper reads selected definitions from the pinned Git object and verifies the source digest. A shallow clone may lack that object. Never load serialized checkpoints from an untrusted source.

The earlier optimization metric ra divides by the enumerated target optimum. The current reuse metric Q divides by the total target edge weight. These quantities have different denominators. A choice between two controls made after learning their exact expectations is an upper bound for selection under limited information.
