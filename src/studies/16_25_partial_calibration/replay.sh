#!/usr/bin/env bash
# Verify all archived files and use a new directory for every replay.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"
sha256sum --quiet -c SHA256SUMS
base=$PWD
dst=$(mktemp -d "$base/run.XXXXXX")
echo "Run directory $dst"
cp *.py *.sh *.cpp *.sha256 *.txt past.csv "$dst"
cd "$dst"
mkdir data fig summary logs
mode=${1:-quick}
case "$mode" in
 quick|checks)
    cp "$base"/data/* data/
    if [[ "$mode" == checks ]];then python3 ode.py 2 >logs/ode.log; fi ;;
 full)
    bash build.sh
    bash split.sh
    bash stress.sh
    python3 design.py >logs/generation.log
    python3 prepare.py LS 2
    python3 prepare.py M 6 >logs/grad.log
    for g in M LS;do
       python3 predict.py "$g" 6 >"logs/pred$g.log"
       python3 direct.py "$g" 7 >"logs/exact$g.log"
    done
    python3 ode.py 2 >logs/ode.log
    python3 benchmark.py >logs/benchmark.log ;;
 *) echo 'Usage: bash replay.sh [quick|checks|full]' >&2; exit 2 ;;
esac
python3 precision.py >logs/precision.log
python3 followup.py >logs/follow.log
python3 main_check.py >logs/main_check.log
python3 analyze.py >logs/main.log
python3 audit.py >logs/audit.log
python3 decompose.py >logs/decompose.log
tail -1 logs/audit.log
python3 figures.py
