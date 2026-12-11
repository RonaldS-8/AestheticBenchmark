"""Face detection with YuNet (OpenCV Zoo, 2023mar ONNX, fixed 640 x 640 input).

Decoding follows OpenCV FaceDetectorYN: per stride s in (8, 16, 32),
score = sqrt(clamp(cls) * clamp(obj)), cx = (col + dx) * s, cy = (row + dy) * s,
w = exp(dw) * s, h = exp(dh) * s, landmarks (col + kx) * s. The image is
letterboxed (long side 640, zero pad right / bottom), BGR, 0..255 float.

Output: {name: [{"box": [x0, y0, x1, y1] (relative 0..1), "score": float,
"kps": [[x, y] * 5] (relative)}]} after NMS.

usage: python -I subj_faces.py YUNET_ONNX LIST_JSON OUT_JSON
"""

from __future__ import annotations

import json
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
ONNX, LIST, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SIZE, CONF, NMS_IOU = 640, 0.8, 0.3
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x0 = np.maximum(a[0], b[:, 0]); y0 = np.maximum(a[1], b[:, 1])
    x1 = np.minimum(a[2], b[:, 2]); y1 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])  # noqa: E731
    return inter / (area(a) + area(b) - inter + 1e-9)


def detect(im: Image.Image) -> list[dict]:
    w0, h0 = im.size
    f = SIZE / max(w0, h0)
    small = im.resize((max(1, round(w0 * f)), max(1, round(h0 * f))), Image.BILINEAR)
    canvas = np.zeros((SIZE, SIZE, 3), np.float32)
    arr = np.asarray(small, np.float32)[:, :, ::-1]  # RGB -> BGR
    canvas[: arr.shape[0], : arr.shape[1]] = arr
    out = dict(zip([o.name for o in sess.get_outputs()],
                   sess.run(None, {"input": canvas.transpose(2, 0, 1)[None]})))
    boxes, scores, kps = [], [], []
    for s in (8, 16, 32):
        cols = SIZE // s
        cls = np.clip(out[f"cls_{s}"][0, :, 0], 0, 1); obj = np.clip(out[f"obj_{s}"][0, :, 0], 0, 1)
        sc = np.sqrt(cls * obj)
        keep = np.nonzero(sc >= CONF)[0]
        if not len(keep):
            continue
        r, c = keep // cols, keep % cols
        bb = out[f"bbox_{s}"][0, keep]; kp = out[f"kps_{s}"][0, keep]
        cx, cy = (c + bb[:, 0]) * s, (r + bb[:, 1]) * s
        w, h = np.exp(bb[:, 2]) * s, np.exp(bb[:, 3]) * s
        boxes.append(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1))
        kx = (kp[:, 0::2] + c[:, None]) * s; ky = (kp[:, 1::2] + r[:, None]) * s
        kps.append(np.stack([kx, ky], 2)); scores.append(sc[keep])
    if not boxes:
        return []
    boxes = np.concatenate(boxes); scores = np.concatenate(scores); kps = np.concatenate(kps)
    order = scores.argsort()[::-1]
    kept = []
    while len(order):
        i = order[0]; kept.append(i)
        order = order[1:][iou(boxes[i], boxes[order[1:]]) < NMS_IOU]
    res = []
    sw, sh = small.size
    for i in kept:
        b = boxes[i] / np.array([sw, sh, sw, sh])
        res.append({"box": [float(v) for v in np.clip(b, 0, 1)], "score": float(scores[i]),
                    "kps": [[float(x / sw), float(y / sh)] for x, y in kps[i]]})
    return res


items = json.load(open(LIST, encoding="utf-8"))
result = {}
for n, it in enumerate(items):
    with Image.open(it["path"]) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        result[it["name"]] = detect(im)
    if (n + 1) % 50 == 0:
        print(f"{n + 1}/{len(items)}", flush=True)
json.dump(result, open(OUT, "w"), indent=0)
print("images with faces:", sum(1 for v in result.values() if v), "of", len(result))
