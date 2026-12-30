#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c SHA256SUMS
sha256sum --quiet -c *.sha256
(cd secondary && sha256sum --quiet -c *.sha256)
sh build.sh
if [ "$#" -gt 0 ] && [ "$1" = full ]; then
    mkdir -p original/secondary
    cp *.sha256 original/
    cp secondary/*.sha256 original/secondary/
    python3 design.py >design.log
    sha256sum --quiet -c original/input.sha256
    python3 engine.py 7 >run.log
    python3 search.py 6 >opt.log
    python3 more.py >more.log
    python3 low.py >low.log
    python3 prep.py >prep.log
    python3 mix.py >mix.log
    sha256sum --quiet -c original/*.sha256
    (cd secondary && sha256sum --quiet -c ../original/secondary/*.sha256)
fi
python3 analysis.py >analysis.log
python3 additional.py >additional.log
python3 validate.py >validate.log
python3 factors.py >factors.log
python3 audit.py >audit.log
cat audit.log
grep ' data/.*\.csv$\| secondary/data/.*\.csv$' SHA256SUMS | sha256sum --quiet -c -
echo 'CSV checks OK'
python3 figures.py
