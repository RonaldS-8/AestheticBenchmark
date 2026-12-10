#!/bin/bash
# Synthetic sharpness pilot: extraction (8 GiB cap, 16 threads).
cd ~/sep-pilot
( ulimit -v 8388608; VISUAL_PT=~/sep-pilot/visual_bf16.pt THREADS=16 exec ~/aes-think-test/.venv/bin/python -I sharp_extract.py ~/aes-think-test/model ~/sep-pilot/album ~/sep-pilot/sharp ) > sharp_extract.log 2>&1 < /dev/null
echo "exit $?" >> sharp_extract.log
