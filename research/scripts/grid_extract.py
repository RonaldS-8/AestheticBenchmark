"""Extract Qwen3.5-4B vision-tower features with a coarse spatial grid (CPU, fp32).

Mirrors tower_head/qv_head/tower.py: same taps (blocks 6/12/18/24), same
image processor and pixel budget (65,536 .. 1,048,576), merger output as the
5th level. Besides the exact per-level means (the repo's features), each
level is pooled to a 6x6 grid so an attention-pooling head can see layout.

Block outputs come in 2x2 merge windows (4 consecutive tokens per merger
token, windows in row-major order); they are averaged per window first so
every level shares the merger's (h/2, w/2) layout.

usage: python -I grid_extract.py MODEL_DIR ROOT OUT_DIR
  ROOT holds data/images/eva/*.jpg, features.pt (train+val ids) and
  eval.jsonl (test ids). Writes OUT_DIR/shard_XXX.pt every 250 images and
  resumes from existing shards.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoConfig, AutoImageProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

torch.set_num_threads(int(os.environ.get("THREADS", "10")))
MODEL, ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TAPS = (5, 11, 17, 23)
GRID = 6
SHARD = 250
OUT.mkdir(parents=True, exist_ok=True)

# ---- items: train+val order of the repo cache, then the eval split
saved = torch.load(ROOT / "features.pt", map_location="cpu", weights_only=True)
items = [(i, f"data/images/eva/{int(i.split('_')[1])}.jpg") for i in saved["image_ids"]]
del saved
for line in open(ROOT / "eval.jsonl", encoding="utf-8"):
    o = json.loads(line)
    items.append((o["image_id"], "data/" + o["image_path"]))
print(f"{len(items)} images", flush=True)

# ---- tower, as in qv_head/weights.py + tower.py
config = AutoConfig.from_pretrained(MODEL)
# vision-only weights pre-extracted by extract_visual.py (avoids mapping the 9 GB shards)
state = {k: v.float() for k, v in torch.load(os.environ["VISUAL_PT"], map_location="cpu",
                                             weights_only=True).items()}
model = Qwen3_5VisionModel._from_config(config.vision_config, attn_implementation="sdpa")
model.load_state_dict(state, strict=True)
model = model.float().eval()
del state
processor = AutoImageProcessor.from_pretrained(MODEL)

captured: dict[int, torch.Tensor] = {}


def hook(index):
    def store(_m, _a, output):
        captured[index] = output.float()
    return store


for t in TAPS:
    model.blocks[t].register_forward_hook(hook(t))


def to_grid(tokens: torch.Tensor, h2: int, w2: int) -> torch.Tensor:
    """[h2*w2, C] in row-major -> [GRID*GRID, C] adaptive-average-pooled."""
    x = tokens.reshape(h2, w2, -1).permute(2, 0, 1).unsqueeze(0)
    g = torch.nn.functional.adaptive_avg_pool2d(x, (GRID, GRID))
    return g.squeeze(0).permute(1, 2, 0).reshape(GRID * GRID, -1)


done = {int(p.stem.split("_")[1]) for p in OUT.glob("shard_*.pt")}
started = time.time()
for s in range(0, len(items), SHARD):
    k = s // SHARD
    if k in done:
        continue
    ids, means, grids, thws = [], [], [], []
    for image_id, rel in items[s:s + SHARD]:
        with Image.open(ROOT / rel) as opened:
            image = opened.convert("RGB")
        enc = processor(images=[image], size={"shortest_edge": 65536, "longest_edge": 1048576},
                        return_tensors="pt")
        thw = enc["image_grid_thw"][0].tolist()
        h2, w2 = thw[1] // 2, thw[2] // 2
        captured.clear()
        with torch.inference_mode():
            out = model(enc["pixel_values"].float(), grid_thw=enc["image_grid_thw"])
        merger = out.pooler_output.float()
        levels = []
        for t in TAPS:
            blk = captured[t]
            levels.append((blk.mean(0), blk.reshape(-1, 4, blk.shape[-1]).mean(1)))
        levels.append((merger.mean(0), merger))
        means.append(torch.cat([m for m, _ in levels]))
        grids.append(torch.cat([to_grid(w, h2, w2) for _, w in levels], dim=1).half())
        ids.append(image_id); thws.append(thw)
        if len(ids) in (1, 5, 20) and not done and k == 0:
            print(f"  {len(ids)} images, {(time.time() - started):.0f}s, last thw {thw}", flush=True)
    torch.save({"image_ids": ids, "means": torch.stack(means), "grids": torch.stack(grids),
                "thw": thws}, OUT / f"shard_{k:03d}.pt")
    n_done = min(s + SHARD, len(items))
    el = (time.time() - started) / 60
    print(f"shard {k}: {n_done}/{len(items)} images, {el:.1f} min", flush=True)
print("done", flush=True)
