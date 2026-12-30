#!/usr/bin/env bash
# Verify the archive. Work only in a fresh run directory.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
base=$PWD
dst=$(mktemp -d "$base/run.XXXXXX")
echo "Run directory $dst"
cp *.py *.sh *.cpp *.sha256 past.csv "$dst"
cd "$dst"
mkdir data fig summary
mode=${1:-quick}
case "$mode" in
 quick|checks) cp "$base"/data/*.csv data/ ;;
 full) python3 design.py >generate.log ;;
 *) echo 'Usage: bash replay.sh [quick|checks|full]' >&2; exit 2 ;;
esac
if [[ "$mode" != quick ]]; then
 bash build.sh
 if [[ "$mode" == full ]]; then
   for k in M L; do
     python3 engine.py "$k" coef 5 >"${k}coef.log"
     python3 engine.py "$k" ref 5 >"${k}ref.log"
   done
   python3 extra.py coef 5 >Ecoef.log
   python3 extra.py ref 5 >Eref.log
   bash buildbench.sh
   python3 budget.py 3 >budget.log
   bash buildsingle.sh
   python3 single.py 1 >single.log
 fi
 python3 independent.py >independent.log
 python3 calibrate.py >calibration.log
fi
python3 prior.py >prior.log
python3 analyze.py M L >analysis.log
python3 secondary.py >secondary.log
python3 budget_analysis.py >performance.log
python3 single_analysis.py >single_analysis.log
python3 audit.py
python3 figures.py
