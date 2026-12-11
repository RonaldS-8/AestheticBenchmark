cd ~/sep-pilot
( ulimit -v 4194304; OMP_NUM_THREADS=8 exec ~/subj/venv/bin/python -I subj_faces.py ~/subj/dl/yunet_2023mar.onnx bid_list.json bid_faces.json ) > bid_subj.log 2>&1 < /dev/null
( ulimit -v 8388608; VISUAL_PT=~/sep-pilot/visual_bf16.pt TOWER=1 THREADS=16 exec ~/aes-think-test/.venv/bin/python -I -W ignore subj_crops.py ~/aes-think-test/model ~/subj/dl bid_list.json bid_faces.json bid_subj.pt bid_sheets ) >> bid_subj.log 2>&1 < /dev/null
echo "exit $?" >> bid_subj.log
