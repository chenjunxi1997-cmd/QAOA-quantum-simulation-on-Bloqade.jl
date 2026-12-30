#!/usr/bin/env bash
# Run from the extracted archive. All derived files go to a fresh directory.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
mode=${1:-quick}
base=$PWD
dest=$(mktemp -d "$base/run.XXXXXX")
echo "Output directory $dest"
cp *.py *.cpp *.sha256 previous.csv "$dest"
cd "$dest"
mkdir -p data summary
case "$mode" in
 quick|checks) cp "$base"/data/*.csv data/; cp "$base"/summary/{short,both,symmetry,boundary_checks}.csv summary/ ;;
 full) python3 design.py 6 >generate.log ;;
 *) echo 'Usage: bash replay.sh [quick|checks|full]' >&2; exit 2 ;;
esac
if [[ "$mode" != quick ]]; then
 for name in respond short reference; do
  g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fno-math-errno -shared -fPIC "$name.cpp" -o "$name.so"
 done
 if [[ "$mode" == full ]]; then
  python3 predict.py 7 >predict.log
  python3 reference.py 6 >reference.log
 fi
 python3 independent.py >independent.log
fi
python3 analyze.py >analysis.log
python3 continuous.py >continuous.log
python3 slopes.py >slopes.log
python3 check.py >check.log
if [[ "$mode" != quick ]]; then
 python3 brackets.py >brackets.log
 python3 follow.py >follow.log
 python3 shortcheck.py >shortcheck.log
fi
python3 audit.py
python3 figures.py
