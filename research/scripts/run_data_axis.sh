#!/bin/bash
# Data axis on sep_only: two workers, each capped at 9 GiB address space (<= 18 GiB total).
cd ~/sep-pilot
export PILOT_THREADS=3 PILOT_EPOCHS=15 PILOT_SEEDS=2
PY=~/aes-think-test/.venv/bin/python
( ulimit -v 9437184; exec $PY -I sep_pilot.py ~/sep-pilot/root cv sep_only sep_only:d1 sep_only:d2 sep_only:d3a ) > cv_e.log 2>&1 < /dev/null &
( ulimit -v 9437184; exec $PY -I sep_pilot.py ~/sep-pilot/root cv sep_only:d3b sep_only:d4r sep_only:d4s ) > cv_f.log 2>&1 < /dev/null &
wait
