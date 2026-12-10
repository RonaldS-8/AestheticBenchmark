"""Synthetic sharpness pilot: features and classical metrics per degraded variant.

For each album photo (>= 4 MP), normalised to ~12 MP (iPhone default output),
apply controlled degradations at that full resolution, then record:

  global  Qwen3.5-4B vision-tower means of the whole image resized to <= 1 MP
          (the current scorer's view; same taps / pixel budget as the repo)
  crops   tower means of K = 4 native-resolution 448 x 448 crops, chosen on the
          degraded image itself as the windows with most gradient energy
          (what a crop-based scorer would see; no reference needed)
  metrics classical no-reference sharpness measures (Laplacian variance,
          Tenengrad, tile percentiles, normalised Laplacian, FFT high-frequency
          ratio) on the 12 MP image, on the crops and on the 1 MP view

Degradations (seeded per image): Gaussian defocus sigma 0.7/1.0/1.5/2.0/3.0 px,
linear motion blur 5/9 px at a random angle, Gaussian noise 4/8 (of 255) on
the sharp image, and defocus 1.5 + noise 4.

usage: VISUAL_PT=... python -I sharp_extract.py MODEL_DIR ALBUM_DIR OUT_DIR
  ALBUM_DIR holds manifest.json and originals/. Writes OUT_DIR/part_XXX.pt
  every 10 photos and resumes from existing parts.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoConfig, AutoImageProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

Image.MAX_IMAGE_PIXELS = None
torch.set_num_threads(int(os.environ.get("THREADS", "10")))
MODEL, ALBUM, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
TAPS = (5, 11, 17, 23)
TARGET_PX = 4032 * 3024
MIN_PX = 4_000_000
CROP, K = 448, 4
PART = 10
VARIANTS = [  # name, kind, parameter, blur label (equivalent Gaussian sigma, px), noise label
    ("orig", "none", 0.0, 0.0, 0.0),
    ("g0.7", "gauss", 0.7, 0.7, 0.0),
    ("g1.0", "gauss", 1.0, 1.0, 0.0),
    ("g1.5", "gauss", 1.5, 1.5, 0.0),
    ("g2.0", "gauss", 2.0, 2.0, 0.0),
    ("g3.0", "gauss", 3.0, 3.0, 0.0),
    ("m5", "motion", 5, 5 / math.sqrt(12), 0.0),
    ("m9", "motion", 9, 9 / math.sqrt(12), 0.0),
    ("n4", "noise", 4.0, 0.0, 4.0),
    ("n8", "noise", 8.0, 0.0, 8.0),
    ("g1.5n4", "gauss+noise", 1.5, 1.5, 4.0),
]

# ---------------------------------------------------------------- tower
config = AutoConfig.from_pretrained(MODEL)
state = {k: v.float() for k, v in torch.load(os.environ["VISUAL_PT"], map_location="cpu",
                                             weights_only=True).items()}
tower = Qwen3_5VisionModel._from_config(config.vision_config, attn_implementation="sdpa")
tower.load_state_dict(state, strict=True)
tower = tower.float().eval()
del state
processor = AutoImageProcessor.from_pretrained(MODEL)
captured: dict[int, torch.Tensor] = {}
for t in TAPS:
    tower.blocks[t].register_forward_hook(
        (lambda i: (lambda _m, _a, o: captured.__setitem__(i, o.float())))(t))


def tower_means(images: list[Image.Image], max_px: int) -> torch.Tensor:
    """[len(images), 6656] per-image means of blocks 6/12/18/24 and the merger."""
    enc = processor(images=images, size={"shortest_edge": 65536, "longest_edge": max_px},
                    return_tensors="pt")
    thw = enc["image_grid_thw"]
    captured.clear()
    with torch.inference_mode():
        out = tower(enc["pixel_values"].float(), grid_thw=thw)
    n_tok = (thw[:, 1] * thw[:, 2]).tolist()
    n_mrg = [n // 4 for n in n_tok]
    parts = [captured[t].split(n_tok) for t in TAPS] + [out.pooler_output.float().split(n_mrg)]
    return torch.stack([torch.cat([lvl[i].mean(0) for lvl in parts]) for i in range(len(images))])


# ---------------------------------------------------------------- degradations
def gauss_kernel(sigma: float) -> torch.Tensor:
    r = max(1, math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def conv_sep(img: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """img [3, H, W] float; separable blur with reflect padding."""
    r = (len(k) - 1) // 2
    x = F.pad(img.unsqueeze(0), (r, r, 0, 0), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    x = F.pad(x, (0, 0, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
    return x.squeeze(0)


def motion_kernel(length: int, angle: float) -> torch.Tensor:
    k = torch.zeros(length, length)
    c = (length - 1) / 2
    for s in np.linspace(-c, c, 4 * length):
        x, y = c + s * math.cos(angle), c + s * math.sin(angle)
        k[int(round(y)), int(round(x))] = 1.0
    return k / k.sum()


def degrade(img: torch.Tensor, kind: str, p: float, rng: random.Random) -> torch.Tensor:
    if kind == "none":
        out = img
    elif kind in ("gauss", "gauss+noise"):
        out = conv_sep(img, gauss_kernel(p))
    elif kind == "motion":
        k = motion_kernel(int(p), rng.uniform(0, math.pi))
        r = (k.shape[0] - 1) // 2
        x = F.pad(img.unsqueeze(0), (r, r, r, r), mode="reflect")
        out = F.conv2d(x, k.view(1, 1, *k.shape).repeat(3, 1, 1, 1), groups=3).squeeze(0)
    elif kind == "noise":
        out = img
    else:
        raise ValueError(kind)
    if kind in ("noise", "gauss+noise"):
        sigma = p if kind == "noise" else 4.0
        g = torch.Generator().manual_seed(rng.randrange(2 ** 31))
        out = out + torch.randn(out.shape, generator=g) * sigma
    return out.clamp(0, 255).round()


# ---------------------------------------------------------------- metrics
LAP = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3)
SX = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)


def gray(img: torch.Tensor) -> torch.Tensor:
    return (0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]).unsqueeze(0).unsqueeze(0)


def tile_stats(y: torch.Tensor, tile: int) -> dict[str, float]:
    """y [1,1,H,W] gray. Laplacian / Tenengrad globally and per tile."""
    lap = F.conv2d(y, LAP)
    gx = F.conv2d(y, SX); gy = F.conv2d(y, SX.transpose(2, 3))
    ten = gx ** 2 + gy ** 2
    out = {"lapvar": float(lap.var()), "ten": float(ten.mean())}
    h, w = lap.shape[-2] // tile * tile, lap.shape[-1] // tile * tile
    if h and w:
        lt = lap[..., :h, :w].reshape(h // tile, tile, w // tile, tile).permute(0, 2, 1, 3).reshape(-1, tile * tile)
        yt = y[..., 1:h + 1, 1:w + 1].reshape(h // tile, tile, w // tile, tile).permute(0, 2, 1, 3).reshape(-1, tile * tile)
        lv, iv = lt.var(1), yt.var(1)
        norm = lv / (iv + 25.0)
        for q in (50, 90):
            out[f"lap_p{q}"] = float(torch.quantile(lv, q / 100))
            out[f"lapn_p{q}"] = float(torch.quantile(norm, q / 100))
        out["lap_max"] = float(lv.max())
    return out


def hf_ratio(y: torch.Tensor) -> float:
    """Share of spectral energy above 1/4 Nyquist (DC removed, Hann window)."""
    y = y[0, 0]
    n = y.shape[0]
    win = torch.hann_window(n).view(-1, 1) * torch.hann_window(y.shape[1]).view(1, -1)
    s = torch.fft.fftshift(torch.fft.fft2((y - y.mean()) * win)).abs() ** 2
    fy = torch.linspace(-1, 1, y.shape[0]).view(-1, 1); fx = torch.linspace(-1, 1, y.shape[1]).view(1, -1)
    r = torch.sqrt(fx ** 2 + fy ** 2)
    return float(s[r > 0.25].sum() / (s.sum() + 1e-9))


def pick_crops(y: torch.Tensor) -> list[tuple[int, int]]:
    """Top-K non-overlapping CROP windows by gradient energy (on a 1/4 map)."""
    gx = F.conv2d(y, SX); gy = F.conv2d(y, SX.transpose(2, 3))
    e = F.avg_pool2d(torch.sqrt(gx ** 2 + gy ** 2), 4)
    c4 = CROP // 4
    score = F.avg_pool2d(e, c4, stride=c4 // 4)
    flat = score.flatten().clone()
    stride = c4 // 4
    ncol = score.shape[-1]
    boxes = []
    while len(boxes) < K and flat.max() > -1:
        i = int(flat.argmax())
        y0, x0 = (i // ncol) * stride * 4, (i % ncol) * stride * 4
        if all(abs(y0 - b[0]) >= CROP or abs(x0 - b[1]) >= CROP for b in boxes):
            boxes.append((y0, x0))
        flat[i] = -2
    return boxes


# ---------------------------------------------------------------- main loop
manifest = json.load(open(ALBUM / "manifest.json", encoding="utf-8"))
photos = [m for m in manifest if m["width"] * m["height"] >= MIN_PX]
print(f"{len(photos)} of {len(manifest)} photos >= {MIN_PX / 1e6:.0f} MP", flush=True)
done = {int(p.stem.split("_")[1]) for p in OUT.glob("part_*.pt")}
t0 = time.time()
for s in range(0, len(photos), PART):
    k = s // PART
    if k in done:
        continue
    recs = []
    for m in photos[s:s + PART]:
        with Image.open(ALBUM / "originals" / m["file"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            px = im.width * im.height
            if px > TARGET_PX * 1.04:
                f = math.sqrt(TARGET_PX / px)
                im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
            base = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float()
        rng = random.Random(m["idx"])
        for name, kind, p, blur, noise in VARIANTS:
            img = degrade(base, kind, p, rng)
            y = gray(img)
            pil = Image.fromarray(img.permute(1, 2, 0).to(torch.uint8).numpy())
            boxes = pick_crops(y)
            crops = [pil.crop((x0, y0, x0 + CROP, y0 + CROP)) for y0, x0 in boxes]
            g = tower_means([pil], 1048576)[0]
            c = tower_means(crops, 1048576)
            met = {f"full_{a}": b for a, b in tile_stats(y, 256).items()}
            f1 =math.sqrt(1048576 / (pil.width * pil.height))
            small = pil.resize((round(pil.width * f1), round(pil.height * f1)), Image.BICUBIC)
            ys = gray(torch.from_numpy(np.asarray(small, dtype=np.uint8).copy()).permute(2, 0, 1).float())
            met.update({f"1mp_{a}": b for a, b in tile_stats(ys, 64).items()})
            cy = [y[..., y0:y0 + CROP, x0:x0 + CROP] for y0, x0 in boxes]
            cst = [tile_stats(t, 64) for t in cy]
            for a in ("lapvar", "ten", "lapn_p90"):
                met[f"crop_{a}"] = float(np.mean([d[a] for d in cst]))
            met["crop_hf"] = float(np.mean([hf_ratio(t) for t in cy]))
            recs.append({"idx": m["idx"], "variant": name, "blur": blur, "noise": noise,
                         "size": (pil.width, pil.height), "boxes": boxes,
                         "global": g.half(), "crops": c.half(), "metrics": met})
    torch.save(recs, OUT / f"part_{k:03d}.pt")
    n = min(s + PART, len(photos))
    print(f"part {k}: {n}/{len(photos)} photos, {(time.time() - t0) / 60:.1f} min", flush=True)
print("done", flush=True)
