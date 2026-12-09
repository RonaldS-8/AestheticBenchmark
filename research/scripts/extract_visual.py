"""One-off: copy the vision tower's tensors (model.visual.*, prefix removed) into one file.

usage: python -I extract_visual.py MODEL_DIR OUT_PT
"""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

model, out = Path(sys.argv[1]), Path(sys.argv[2])
weight_map = json.load(open(model / "model.safetensors.index.json"))["weight_map"]
state = {}
for shard in sorted({f for k, f in weight_map.items() if k.startswith("model.visual.")}):
    with safe_open(model / shard, framework="pt") as handle:
        for key in handle.keys():
            if key.startswith("model.visual."):
                state[key[len("model.visual."):]] = handle.get_tensor(key).clone()
torch.save(state, out)
print(len(state), "tensors,", sum(t.numel() for t in state.values()) / 1e6, "M params ->", out)
