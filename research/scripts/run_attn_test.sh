#!/bin/bash
# After the CV run and the full grid extraction finish, train on all 3,663
# and evaluate once on the 407 test images (saves predictions for ensembling).
cd ~/sep-pilot
until grep -q "^exit" attn_cv.log 2>/dev/null && grep -q "^done" grid_extract.log; do sleep 60; done
( ulimit -v 16777216; PILOT_THREADS=12 OMP_NUM_THREADS=12 exec ~/aes-think-test/.venv/bin/python -I attn_pilot.py ~/sep-pilot/root ~/sep-pilot/grid test mean attn attn_mean ) > attn_test.log 2>&1 < /dev/null
echo "exit $?" >> attn_test.log
