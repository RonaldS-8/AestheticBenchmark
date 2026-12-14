#!/bin/bash
PY=~/aes-think-test/.venv/bin/python
R=/home/dev-songshuaizhen/sep-pilot/root
export PILOT_SEEDS=1 PILOT_FOLDS=1 PILOT_THREADS=4 OMP_NUM_THREADS=4
ulimit -v 5242880
( $PY -I noisy_pilot.py $R 5 d1 lin mse wd05 ep5 > smoke_b2_head.log 2>&1; echo "exit $?" >> smoke_b2_head.log ) &
( PILOT_NOISE=bias $PY -I noisy_pilot.py $R 5 d1 t_eb > smoke_b2_bias.log 2>&1; echo "exit $?" >> smoke_b2_bias.log ) &
( PILOT_NOISE=careless $PY -I noisy_pilot.py $R 5 d1 rsr > smoke_b2_care.log 2>&1; echo "exit $?" >> smoke_b2_care.log ) &
wait
