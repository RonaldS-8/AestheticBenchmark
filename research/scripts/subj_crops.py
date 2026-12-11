"""Locate the main subject and choose native-resolution 448 x 448 crops inside it.

Subject cascade (first that applies):
  face      YuNet faces (from subj_faces.py), width >= 3 % of the short side;
            keep faces >= 25 % of the largest face's area; region = boxes x1.2
  salient   U^2-Net-p saliency (320 x 320), mask >= 0.5, connected components
            >= 20 % of the largest; used if 0.5 % <= mask area <= 90 %
  exif      EXIF SubjectArea rectangle / circle / point when its centre is
            > 5 % off the frame centre (iPhone default AF area is central)
  none      no subject: crops chosen on the whole frame (as before)

Crops: windows of CROP px; valid if the share of the window inside the subject
>= min(0.5, 0.8 * subject_area / window_area); ranked by mean gradient energy
over subject pixels inside the window; greedy non-overlapping, up to
K = clamp(round(subject_area / window_area), 1, 4).

usage (aes venv, torch):
  python -I subj_crops.py MODEL_DIR U2NETP_DIR LIST_JSON FACES_JSON OUT_PT [SHEET_DIR]
  env NORM12=1 resizes to <= 12 MP first (album); TOWER=1 adds tower features
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL, U2DIR, LIST, FACES, OUT = (Path(a) for a in sys.argv[1:6])
SHEETS = Path(sys.argv[6]) if len(sys.argv) > 6 else None
TOWER = os.environ.get("TOWER") == "1"
NORM12 = os.environ.get("NORM12") == "1"
TARGET_PX = 4032 * 3024
CROP, KMAX = 448, 4
torch.set_num_threads(int(os.environ.get("THREADS", "8")))

sys.path.insert(0, str(U2DIR))
from u2net import U2NETP  # noqa: E402

u2 = U2NETP(3, 1)
u2.load_state_dict(torch.load(U2DIR / "u2netp.pth", map_location="cpu", weights_only=True))
u2.eval()

if TOWER:
    src = open(os.path.join(HERE, "sharp_extract.py"), encoding="utf-8").read()
    src = src.split("# ---------------------------------------------------------------- main loop")[0]
    sys.argv = ["sharp_extract.py", str(MODEL), "/nonexistent", str(OUT.parent / "_unused")]
    ns: dict = {"__name__": "sharp_helpers", "__file__": os.path.join(HERE, "sharp_extract.py")}
    exec(compile(src, "sharp_extract.py", "exec"), ns)
    tower_means = ns["tower_means"]

SX = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)


def saliency(im: Image.Image) -> np.ndarray:
    """U^2-Net-p map at 320 x 320, min-max normalised (repo's ToTensorLab flag 0)."""
    x = np.asarray(im.resize((320, 320), Image.BILINEAR), np.float32)
    x = x / max(float(x.max()), 1e-6)
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    with torch.inference_mode():
        d = u2(torch.from_numpy(x.transpose(2, 0, 1).copy())[None])[0][0, 0].numpy()
    return (d - d.min()) / (d.max() - d.min() + 1e-9)


def components(mask: np.ndarray) -> list[np.ndarray]:
    seen = np.zeros_like(mask, bool)
    h, w = mask.shape
    comps = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        q = deque([(y0, x0)]); seen[y0, x0] = True; pts = []
        while q:
            y, x = q.popleft(); pts.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True; q.append((yy, xx))
        c = np.zeros_like(mask, bool)
        ys, xs = zip(*pts); c[list(ys), list(xs)] = True
        comps.append(c)
    return comps


def exif_area(im_raw: Image.Image) -> list[float] | None:
    """SubjectArea as a relative box in the transposed frame, if off-centre."""
    ex = im_raw.getexif(); ifd = ex.get_ifd(0x8769); sa = ifd.get(0x9214)
    if sa is None:
        return None
    W, H = im_raw.size  # coordinates are before rotation
    cx, cy = sa[0] / W, sa[1] / H
    if len(sa) == 4:
        hw, hh = sa[2] / W / 2, sa[3] / H / 2
    elif len(sa) == 3:
        hw, hh = sa[2] / W / 2, sa[2] / H / 2
    else:
        hw, hh = 0.05, 0.05
    if abs(cx - 0.5) <= 0.05 and abs(cy - 0.5) <= 0.05:
        return None
    o = ex.get(0x0112, 1)
    box = [cx - hw, cy - hh, cx + hw, cy + hh]
    x0, y0, x1, y1 = box
    if o == 6:      # rotate 90 CW
        box = [1 - y1, x0, 1 - y0, x1]
    elif o == 8:    # rotate 90 CCW
        box = [y0, 1 - x1, y1, 1 - x0]
    elif o == 3:
        box = [1 - x1, 1 - y1, 1 - x0, 1 - y0]
    elif o != 1:
        return None
    return [min(max(v, 0.0), 1.0) for v in box]


def locate(im: Image.Image, im_raw: Image.Image, faces: list[dict]) -> tuple[str, np.ndarray]:
    """Return (source, mask at 1/4 resolution, bool)."""
    w, h = im.size
    mh, mw = h // 4, w // 4
    short = min(w, h)
    big = [f for f in faces if (f["box"][2] - f["box"][0]) * w >= 0.03 * short]
    if big:
        areas = [(f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]) for f in big]
        m = np.zeros((mh, mw), bool)
        for f, a in zip(big, areas):
            if a < 0.25 * max(areas):
                continue
            x0, y0, x1, y1 = f["box"]
            cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 0.6, (y1 - y0) * 0.6
            m[max(0, int((cy - hh) * mh)):int(math.ceil((cy + hh) * mh)),
              max(0, int((cx - hw) * mw)):int(math.ceil((cx + hw) * mw))] = True
        return "face", m
    sal = saliency(im)
    mask = sal >= 0.5
    frac = float(mask.mean())
    if 0.005 <= frac <= 0.9:
        comps = components(mask)
        sizes = [int(c.sum()) for c in comps]
        keep = np.zeros_like(mask)
        for c, s in zip(comps, sizes):
            if s >= 0.2 * max(sizes):
                keep |= c
        m = np.asarray(Image.fromarray(keep.astype(np.uint8) * 255).resize((mw, mh), Image.NEAREST)) > 0
        return "salient", m
    box = exif_area(im_raw)
    if box is not None:
        m = np.zeros((mh, mw), bool)
        m[int(box[1] * mh):int(math.ceil(box[3] * mh)), int(box[0] * mw):int(math.ceil(box[2] * mw))] = True
        if m.any():
            return "exif", m
    return "none", np.ones((mh, mw), bool)


def pick(y: torch.Tensor, mask: np.ndarray, cs: int) -> list[tuple[int, int]]:
    """Top windows by gradient energy over subject pixels (1/4-res maps)."""
    gx = F.conv2d(y, SX); gy = F.conv2d(y, SX.transpose(2, 3))
    e = F.avg_pool2d(torch.sqrt(gx ** 2 + gy ** 2), 4)
    mh, mw = e.shape[-2:]
    m = torch.zeros(1, 1, mh, mw)
    mm = torch.from_numpy(mask[:mh, :mw].astype(np.float32))
    m[..., : mm.shape[0], : mm.shape[1]] = mm
    c4 = cs // 4; stride = max(1, c4 // 4)
    inside = F.avg_pool2d(m, c4, stride=stride)
    energy = F.avg_pool2d(e * m, c4, stride=stride) / inside.clamp_min(1e-6)
    sub_area = float(m.sum()); win_area = c4 * c4
    # thin or scattered subjects never fill a window: require 80 % of the best coverage
    need = max(min(0.5, 0.8 * float(inside.max())), 1e-4)
    k = int(min(KMAX, max(1, round(sub_area / win_area))))
    score = torch.where(inside >= need - 1e-6, energy, torch.full_like(energy, -1.0)).flatten().clone()
    ncol = energy.shape[-1]
    boxes: list[tuple[int, int]] = []
    while len(boxes) < k and score.max() > -0.5:
        i = int(score.argmax())
        y0, x0 = (i // ncol) * stride * 4, (i % ncol) * stride * 4
        if all(abs(y0 - b[0]) >= cs or abs(x0 - b[1]) >= cs for b in boxes):
            boxes.append((y0, x0))
        score[i] = -2
    return boxes


COL = {"face": (0, 220, 0), "salient": (0, 160, 255), "exif": (255, 0, 255), "none": (160, 160, 160)}
items = json.load(open(LIST, encoding="utf-8"))
faces_all = json.load(open(FACES, encoding="utf-8"))
recs, thumbs = [], []
t0 = time.time()
for n, it in enumerate(items):
    with Image.open(it["path"]) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        if NORM12 and im.width * im.height > TARGET_PX * 1.04:
            f = math.sqrt(TARGET_PX / (im.width * im.height))
            im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
        source, mask = locate(im, raw, faces_all.get(it["name"], []))
    arr = torch.from_numpy(np.asarray(im, np.uint8).copy()).permute(2, 0, 1).float()
    y = (0.299 * arr[0] + 0.587 * arr[1] + 0.114 * arr[2])[None, None]
    cs = min(CROP, (im.width - 8) // 16 * 16, (im.height - 8) // 16 * 16)  # tiny images: one smaller window
    boxes = pick(y, mask, cs)
    rec = {"name": it["name"], "mos": it.get("mos"), "size": im.size, "source": source, "cs": cs,
           "subject_frac": float(mask.mean()), "boxes": boxes}
    if TOWER:
        rec["crops"] = tower_means([im.crop((x0, y0, x0 + cs, y0 + cs)) for y0, x0 in boxes],
                                   1048576).half()
    recs.append(rec)
    if SHEETS is not None:
        f = 480 / max(im.size)
        th = im.resize((round(im.width * f), round(im.height * f)), Image.BILINEAR)
        ov = Image.new("RGB", th.size, COL[source])
        mk = Image.fromarray((mask * 90).astype(np.uint8)).resize(th.size, Image.NEAREST)
        th = Image.composite(ov, th, mk)
        d = ImageDraw.Draw(th)
        for fc in faces_all.get(it["name"], []):
            x0, y0, x1, y1 = fc["box"]
            d.rectangle([x0 * th.width, y0 * th.height, x1 * th.width, y1 * th.height], outline=(0, 255, 0), width=1)
        for y0, x0 in boxes:
            d.rectangle([x0 * f, y0 * f, (x0 + cs) * f, (y0 + cs) * f], outline=(255, 230, 0), width=3)
        d.rectangle([0, 0, 200, 16], fill=(0, 0, 0))
        d.text((3, 2), f"{n} {source} k={len(boxes)}", fill=(255, 255, 255))
        thumbs.append(th)
    if (n + 1) % 20 == 0:
        print(f"{n + 1}/{len(items)}, {(time.time() - t0) / 60:.1f} min", flush=True)
        if TOWER:
            torch.save(recs, OUT)
torch.save(recs, OUT)
src_count: dict[str, int] = {}
for r in recs:
    src_count[r["source"]] = src_count.get(r["source"], 0) + 1
print("sources:", src_count, flush=True)
if SHEETS is not None:
    SHEETS.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(thumbs), 12):
        sheet = Image.new("RGB", (4 * 484, 3 * 484), (255, 255, 255))
        for j, th in enumerate(thumbs[s:s + 12]):
            sheet.paste(th, ((j % 4) * 484 + 2, (j // 4) * 484 + 2))
        sheet.save(SHEETS / f"sheet_{s // 12:02d}.jpg", quality=85)
    print("sheets:", math.ceil(len(thumbs) / 12), flush=True)
