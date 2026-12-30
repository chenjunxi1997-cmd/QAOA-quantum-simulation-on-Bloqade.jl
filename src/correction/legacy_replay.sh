#!/usr/bin/env bash
# Run from the repository root with the archived data and ../QAOA/data present.
# Serial order between programs avoids simultaneous compiler/cache writes.
set -euo pipefail
d=out_quantum_fix_v1
a=src/correction
mkdir -p "$d/depot"
export JULIA_DEPOT_PATH="$PWD/$d/depot:" JULIA_CONDAPKG_BACKEND=Null
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
threads=${PHASE1_THREADS:-4}
# Reject unexpected inputs before any reuse of run-specific checkpoints.
printf '%s  %s\n' \
  87a782ead75788bdda0c53a3f9514c636688a5a22339db4fc3e8f469a1d634a9 data/inputs/instances_n12_inst20_16efd892.txt \
  bbc3f320be1c77907adaf64db61ca6b65c5815cefa942857b5e575f3cf4a2347 ../QAOA/data/series.npz | shasum -a 256 -c -
julia_audit() {
    local script="$1"
    shift
    julia -t "$threads" --project=ChenQAOA "$a/$script" "$@"
}
# Keep old simulation binaries loaded by a concurrent Julia session intact.
clang++ -O3 -std=c++17 -fPIC -shared "$a/mixer.cpp" -o "$d/mix12.so.tmp"
mv "$d/mix12.so.tmp" "$d/mix12.so"
cp "$d/mix12.so" "$d/nojump.so.tmp"
mv "$d/nojump.so.tmp" "$d/nojump.so"
julia_audit units.jl
julia_audit probe.jl > "$d/probe.log"
julia_audit replay.jl > "$d/primary.csv"
julia_audit other.jl > "$d/other.csv"
# The historical checker must reject the frozen pre-fix data.
status=0
python3 "$a/check.py" "$d/primary.csv" --other "$d/other.csv" > "$d/audit.log" || status=$?
test "$status" -eq 1
grep -qx 'mismatches 26' "$d/audit.log"
julia_audit baseline.jl > "$d/baseline.log"
julia_audit controls.jl
labels=(warm plus plus02 zero e1 e3 cold free)
julia_audit refit.jl "${labels[@]}"
julia_audit verify_refit.jl "${labels[@]}"
julia_audit export_pulses.jl
julia_audit live_check.jl warm cold
julia_audit observables.jl warm cold
julia_audit tracking.jl base cold
julia_audit landscape.jl warm shallow cold
python3 "$a/grids.py"
julia_audit fusion.jl > "$d/fusion.csv"
julia_audit extras.jl 8 9 5 7 1 2 3 4 6 fig9
julia_audit supp_sources.jl
julia_audit noise.jl check check_cold warm cold
julia_audit noise_export.jl warm cold
python3 "$a/report.py" | tee "$d/report.log"
python3 "$a/package_results.py"
