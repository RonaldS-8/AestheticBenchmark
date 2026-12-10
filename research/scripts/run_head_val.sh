#!/bin/bash
# Head on the official split: train 3,256 -> predict 407 val (6 GiB cap, 4 threads).
cd ~/sep-pilot
( ulimit -v 6291456; PILOT_THREADS=4 OMP_NUM_THREADS=4 exec ~/aes-think-test/.venv/bin/python -I attn_pilot.py ~/sep-pilot/root ~/sep-pilot/grid val mean ) > attn_val.log 2>&1 < /dev/null
echo "exit $?" >> attn_val.log
