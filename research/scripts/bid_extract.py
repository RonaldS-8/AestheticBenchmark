"""Features and classical sharpness metrics for BID (real blurred photos).

Same features as sharp_extract.py, on each image at its native resolution
(no 12 MP normalisation, no synthetic degradation):
  global  tower means of the image resized to <= 1 MP
  crops   tower means of K = 4 native 448 x 448 windows with most gradient energy
  metrics full_* (tile 256), 1mp_* (tile 64), crop_* as in sharp_extract.py

usage: VISUAL_PT=... python -I bid_extract.py MODEL_DIR LIST_JSON OUT_PT
  LIST_JSON: [{"name": str, "path": str, "mos": float}, ...]
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL, LIST, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

# reuse the tower / metric / crop helpers without running sharp_extract's main loop
src = open(os.path.join(HERE, "sharp_extract.py"), encoding="utf-8").read()
src = src.split("# ---------------------------------------------------------------- main loop")[0]
sys.argv = ["sharp_extract.py", str(MODEL), "/nonexistent", str(OUT.parent / "_unused")]
ns: dict = {"__name__": "sharp_helpers", "__file__": os.path.join(HERE, "sharp_extract.py")}
exec(compile(src, "sharp_extract.py", "exec"), ns)
tower_means, gray, tile_stats, hf_ratio, pick_crops = (
    ns["tower_means"], ns["gray"], ns["tile_stats"], ns["hf_ratio"], ns["pick_crops"])
CROP = ns["CROP"]

items = json.load(open(LIST, encoding="utf-8"))
recs = torch.load(OUT, weights_only=False) if OUT.exists() else []
done = {r["name"] for r in recs}
t0 = time.time()
for n, it in enumerate(items):
    if it["name"] in done:
        continue
    with Image.open(it["path"]) as im:
        pil = ImageOps.exif_transpose(im).convert("RGB")
    img = torch.from_numpy(np.asarray(pil, dtype=np.uint8).copy()).permute(2, 0, 1).float()
    y = gray(img)
    boxes = pick_crops(y)
    if not boxes:
        raise RuntimeError(f"no crop fits {it['name']} {pil.size}")
    crops = [pil.crop((x0, y0, x0 + CROP, y0 + CROP)) for y0, x0 in boxes]
    g = tower_means([pil], 1048576)[0]
    c = tower_means(crops, 1048576)
    met = {f"full_{a}": b for a, b in tile_stats(y, 256).items()}
    f1 = min(1.0, math.sqrt(1048576 / (pil.width * pil.height)))
    small = pil.resize((round(pil.width * f1), round(pil.height * f1)), Image.BICUBIC)
    ys = gray(torch.from_numpy(np.asarray(small, dtype=np.uint8).copy()).permute(2, 0, 1).float())
    met.update({f"1mp_{a}": b for a, b in tile_stats(ys, 64).items()})
    cst = [tile_stats(y[..., y0:y0 + CROP, x0:x0 + CROP], 64) for y0, x0 in boxes]
    for a in ("lapvar", "ten", "lapn_p90"):
        met[f"crop_{a}"] = float(np.mean([d[a] for d in cst]))
    met["crop_hf"] = float(np.mean([hf_ratio(y[..., y0:y0 + CROP, x0:x0 + CROP]) for y0, x0 in boxes]))
    recs.append({"name": it["name"], "mos": it["mos"], "size": pil.size, "boxes": boxes,
                 "global": g.half(), "crops": c.half(), "metrics": met})
    if len(recs) % 20 == 0:
        torch.save(recs, OUT)
        print(f"{len(recs)}/{len(items)}, {(time.time() - t0) / 60:.1f} min", flush=True)
torch.save(recs, OUT)
print("done", len(recs), flush=True)
