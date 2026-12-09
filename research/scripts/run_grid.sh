#!/bin/bash
# Grid-feature extraction, 7 GiB address-space cap, 10 threads.
cd ~/sep-pilot
( ulimit -v 7340032; VISUAL_PT=~/sep-pilot/visual_bf16.pt THREADS=10 exec ~/aes-think-test/.venv/bin/python -I grid_extract.py ~/aes-think-test/model ~/sep-pilot/root ~/sep-pilot/grid ) > grid_extract.log 2>&1 < /dev/null
