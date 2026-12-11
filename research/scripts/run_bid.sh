cd ~/sep-pilot
( ulimit -v 8388608; VISUAL_PT=~/sep-pilot/visual_bf16.pt THREADS=16 exec ~/aes-think-test/.venv/bin/python -I bid_extract.py ~/aes-think-test/model bid_list.json bid_feats.pt ) > bid_extract.log 2>&1 < /dev/null
echo "exit $?" >> bid_extract.log
mkdir -p bid_eval_out && cd bid_eval_out
( ulimit -v 6291456; THREADS=12 exec ~/aes-think-test/.venv/bin/python -I ../bid_eval.py ../bid_feats.pt ../sharp ../root ) > ../bid_eval.log 2>&1 < /dev/null
echo "exit $?" >> ../bid_eval.log
