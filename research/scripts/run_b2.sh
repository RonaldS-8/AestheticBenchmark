#!/bin/bash
# batch 2: A = head variants (no corruption), B = corrupted raters
PY=~/aes-think-test/.venv/bin/python
R=/home/dev-songshuaizhen/sep-pilot/root
export PILOT_THREADS=3 OMP_NUM_THREADS=3
ulimit -v 5242880
HEAD="lin mse wd05 ep3 ep5 ep8"
RATER="base d1 rsr t_eb ridge all"
for K in 3 5 all; do
  ( $PY -I noisy_pilot.py $R $K $HEAD > b2_head_K$K.log 2>&1; echo "exit $?" >> b2_head_K$K.log ) &
done
for N in bias careless; do for K in 5 all; do
  ( PILOT_NOISE=$N $PY -I noisy_pilot.py $R $K $RATER > b2_${N}_K$K.log 2>&1; echo "exit $?" >> b2_${N}_K$K.log ) &
done; done
wait
