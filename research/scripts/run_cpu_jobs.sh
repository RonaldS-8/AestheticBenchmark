#!/bin/bash
# Grid extraction (7 GiB) + LoRA->GGUF conversion (3 GiB); memory caps sum <= 20 GiB with other sep-pilot jobs.
cd ~/sep-pilot
PY=~/aes-think-test/.venv/bin/python
( ulimit -v 3145728; PYTHONPATH=~/aes-think-test/llama.cpp/gguf-py exec $PY ~/aes-think-test/llama.cpp/convert_lora_to_gguf.py --base ~/aes-think-test/model --outtype f16 --outfile ~/sep-pilot/readout/lora-r16-f16.gguf ~/album-lora/lora/prerun-eva-qwen35-4b-lora-r16/adapter ) > convert_lora.log 2>&1 < /dev/null &
( ulimit -v 7340032; THREADS=10 exec $PY -I grid_extract.py ~/aes-think-test/model ~/sep-pilot/root ~/sep-pilot/grid ) > grid_extract.log 2>&1 < /dev/null &
wait
