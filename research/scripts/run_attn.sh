#!/bin/bash
# Wait for grid shard 14 (covers all 3,663 train+val ids), then run the
# attention-vs-mean CV under a 12 GiB address-space cap (grid job holds 7 GiB).
cd ~/sep-pilot
until grep -q "^shard 14:" grid_extract.log || grep -q "^done" grid_extract.log; do sleep 60; done
( ulimit -v 12582912; PILOT_THREADS=8 OMP_NUM_THREADS=8 exec ~/aes-think-test/.venv/bin/python -I attn_pilot.py ~/sep-pilot/root ~/sep-pilot/grid cv mean attn attn_mean ) > attn_cv.log 2>&1 < /dev/null
echo "exit $?" >> attn_cv.log
