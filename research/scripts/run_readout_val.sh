#!/bin/bash
# LoRA readout on the 407 val images: llama-server (12 GiB cap) + client (1 GiB cap).
cd ~/sep-pilot
L=~/aes-think-test/llama.cpp/build/bin/llama-server
G=~/aes-think-test/gguf
( ulimit -v 12582912; exec $L -m $G/Qwen3.5-4B-BF16.gguf --mmproj $G/mmproj-Qwen3.5-4B-f16.gguf \
    --lora ~/sep-pilot/readout/lora-r16-f16.gguf --host 127.0.0.1 --port 8092 \
    -t 16 -tb 16 -c 4096 -np 1 --jinja --image-min-tokens 64 --image-max-tokens 1024 \
    --cache-ram 0 ) > readout/server_val.log 2>&1 < /dev/null &
SERVER=$!
for _ in $(seq 1 120); do
    curl -s --max-time 5 127.0.0.1:8092/health | grep -q "\"ok\"" && break
    sleep 5
done
( ulimit -v 1048576; exec ~/aes-think-test/.venv/bin/python -I lora_readout.py \
    http://127.0.0.1:8092/v1/chat/completions ~/sep-pilot/valroot ~/sep-pilot/readout/readout_val.jsonl ) \
    > readout/client_val.log 2>&1 < /dev/null
kill $SERVER
