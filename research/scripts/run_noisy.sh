#!/bin/bash
# Noisy-label stress test, batch 1: one process per K, 4 threads each,
# 5 GiB address-space cap each (4 x 5 = 20 GiB total).
cd ~/sep-pilot
PY=~/aes-think-test/.venv/bin/python
ALL="ridge t_10 t_05 base d1 se rs rsr rsr_se t_fix t_eb all"
run() {
  local k=$1; shift
  ( ulimit -v 5242880; PILOT_THREADS=4 OMP_NUM_THREADS=4 exec $PY -I noisy_pilot.py ~/sep-pilot/root "$k" "$@" ) > noisy_K$k.log 2>&1 < /dev/null
  echo "exit $?" >> noisy_K$k.log
}
run 3 $ALL &
run 5 $ALL &
run 10 $ALL &
run all ridge d1 rsr t_fix t_eb t_10 all &
wait
