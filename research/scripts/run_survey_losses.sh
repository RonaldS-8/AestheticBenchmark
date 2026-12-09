#!/bin/bash
# Survey losses on top of sep_only + rater debiasing (d1).
# Three workers x 6 GiB address space (<= 18 GiB total), 6 threads each.
cd ~/sep-pilot
export PILOT_THREADS=6 PILOT_EPOCHS=15 PILOT_SEEDS=2
PY=~/aes-think-test/.venv/bin/python
( ulimit -v 6291456; exec $PY -I sep_pilot.py ~/sep-pilot/root cv sep_only:d1 ranklist:d1 ) > cv_g.log 2>&1 < /dev/null &
( ulimit -v 6291456; exec $PY -I sep_pilot.py ~/sep-pilot/root cv fidelity_only:d1 ranknet_plain:d1 sep_t02:d1 ) > cv_h.log 2>&1 < /dev/null &
( ulimit -v 6291456; exec $PY -I sep_pilot.py ~/sep-pilot/root cv sep_mse01:d1 sep_mse01_t02:d1 ) > cv_i.log 2>&1 < /dev/null &
wait
