#!/bin/bash
# Round 2: two workers, each capped at 9 GiB address space (<= 18 GiB total).
cd ~/sep-pilot
export PILOT_THREADS=3 PILOT_EPOCHS=30 PILOT_SEEDS=2
PY=~/aes-think-test/.venv/bin/python
( ulimit -v 9437184; exec $PY -I sep_pilot.py ~/sep-pilot/root cv mse sep_only ) > cv_c.log 2>&1 < /dev/null &
( ulimit -v 9437184; exec $PY -I sep_pilot.py ~/sep-pilot/root cv dipiq_only sep_mse01 ) > cv_d.log 2>&1 < /dev/null &
wait
