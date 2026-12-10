#!/bin/bash
# After extraction exits, evaluate all parts (6 GiB cap).
cd ~/sep-pilot
until grep -q "^exit" sharp_extract.log; do sleep 120; done
mkdir -p sharp_eval_out; cd sharp_eval_out
( ulimit -v 6291456; THREADS=12 exec ~/aes-think-test/.venv/bin/python -I ../sharp_eval.py ~/sep-pilot/sharp ~/sep-pilot/root ) > ../sharp_eval.log 2>&1 < /dev/null
echo "exit $?" >> ../sharp_eval.log
