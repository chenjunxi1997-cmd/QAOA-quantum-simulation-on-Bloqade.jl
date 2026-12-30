#!/usr/bin/env bash
# Verify release, then work only in a new directory.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
base=$PWD
dst=$(mktemp -d "$base/run.XXXXXX")
echo "Run directory $dst"
cp *.py *.sh *.cpp *.sha256 past.csv "$dst"
cd "$dst"
mkdir -p data fig summary holdout/data holdout/summary
mode=${1:-quick}
case "$mode" in
 quick|checks)
    cp "$base"/data/* data/
    cp "$base"/holdout/data/* holdout/data/
    cp "$base"/holdout/*.sha256 holdout/
    if [[ "$mode" == checks ]]; then python3 independent.py >ode.log; fi ;;
 full)
    bash build.sh
    python3 design.py >generate.log
    python3 engine.py grad 7 >grad.log
    python3 policies.py choose
    python3 policies.py classify >predict.log
    python3 engine.py truth 7 >truth.log
    python3 independent.py >ode.log
    python3 nonlinear.py 5 >secondary.log
    (cd holdout
     ln -s ../sim.so sim.so
     export PYTHONPATH=..
     python3 ../extend.py >extend.log
     python3 ../replica.py 8 >replica.log) ;;
 *) echo 'Usage: bash replay.sh [quick|checks|full]' >&2; exit 2 ;;
esac
python3 evaluate.py >eval.log
python3 extra_stats.py >extra.log
python3 replica_analysis.py >hold.log
python3 adaptive.py >adaptive.log
python3 check.py >check.log
python3 audit.py
python3 figures.py
