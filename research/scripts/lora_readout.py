"""Expectation readout of the EVA LoRA checkpoint through llama-server (CPU).

For each eval image, send the SFT prompt (image first, thinking off) and ask
for greedy decoding with the top-20 token log-probs. At each score's
integer digit, E_int = sum p(d) * d over digits 1..5 (renormalized); at the
decimal digit, E_dec = sum p(d) * d over 0..9 (conditional on the greedy
integer). Expectation = E_int + 0.1 * E_dec. Greedy scores are kept too.

usage: python -I lora_readout.py URL ROOT OUT_JSONL
  ROOT holds eval.jsonl and data/images/eva/. Resumes: skips ids in OUT.
"""

from __future__ import annotations

import base64
import io
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

URL, ROOT, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
FACTOR, MIN_PIX, MAX_PIX = 32, 65536, 1048576


def smart_resize(h: int, w: int) -> tuple[int, int]:
    """Qwen2-VL resize rule (factor = patch 16 x merge 2)."""
    hb, wb = round(h / FACTOR) * FACTOR, round(w / FACTOR) * FACTOR
    if hb * wb > MAX_PIX:
        beta = math.sqrt(h * w / MAX_PIX)
        hb, wb = math.floor(h / beta / FACTOR) * FACTOR, math.floor(w / beta / FACTOR) * FACTOR
    elif hb * wb < MIN_PIX:
        beta = math.sqrt(MIN_PIX / (h * w))
        hb, wb = math.ceil(h * beta / FACTOR) * FACTOR, math.ceil(w * beta / FACTOR) * FACTOR
    return max(FACTOR, hb), max(FACTOR, wb)


def data_uri(path: Path) -> str:
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    h, w = smart_resize(image.height, image.width)
    if (h, w) != (image.height, image.width):
        image = image.resize((w, h), Image.BICUBIC)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def post(body: dict) -> dict:
    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.loads(resp.read())


def digit_dist(top: list[dict], allowed: str) -> dict[str, float]:
    probs = {}
    for t in top:
        tok = t["token"].strip()
        if len(tok) == 1 and tok in allowed:
            probs[tok] = probs.get(tok, 0.0) + math.exp(t["logprob"])
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items()} if total > 0 else {}


def read_scores(content: list[dict]) -> dict:
    """Walk generated tokens; find int and decimal digit after each key."""
    text, out = "", {}
    pending = None  # (key, stage)
    for tok in content:
        piece = tok["token"]
        for key in ("aesthetic", "technical"):
            if text.endswith(f'"{key}":') or text.endswith(f'"{key}": '):
                if key not in out and piece.strip().isdigit():
                    d = digit_dist(tok["top_logprobs"], "12345")
                    out[key] = {"int_greedy": int(piece.strip()), "p_int": d}
                    pending = (key, "dot")
        if pending and pending[1] == "dec" and piece.strip().isdigit():
            key = pending[0]
            out[key]["dec_greedy"] = int(piece.strip())
            out[key]["p_dec"] = digit_dist(tok["top_logprobs"], "0123456789")
            pending = None
        elif pending and pending[1] == "dot" and piece == ".":
            pending = (pending[0], "dec")
        text += piece
    for key, v in out.items():
        e_int = sum(int(k) * p for k, p in v["p_int"].items())
        pd = v.get("p_dec", {})
        e_dec = sum(int(k) * p for k, p in pd.items()) if pd else v.get("dec_greedy", 0)
        v["greedy"] = v["int_greedy"] + 0.1 * v.get("dec_greedy", 0)
        v["expect"] = e_int + 0.1 * e_dec
    return out


rows = [json.loads(l) for l in open(ROOT / "eval.jsonl", encoding="utf-8")]
done = set()
if OUT.exists():
    done = {json.loads(l)["image_id"] for l in open(OUT, encoding="utf-8")}
print(f"{len(rows)} eval images, {len(done)} already done", flush=True)
with open(OUT, "a", encoding="utf-8") as fh:
    for n, row in enumerate(rows, 1):
        if row["image_id"] in done:
            continue
        prompt = row["messages"][0]["content"][1]["text"]
        body = {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_uri(ROOT / "data" / row["image_path"])}},
                {"type": "text", "text": prompt}]}],
            "temperature": 0, "seed": 0, "max_tokens": 40,
            "logprobs": True, "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.time()
        reply = post(body)
        choice = reply["choices"][0]
        rec = {"image_id": row["image_id"], "raw": choice["message"]["content"],
               "scores": read_scores(choice["logprobs"]["content"]),
               "seconds": round(time.time() - t0, 1)}
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
        print(f"{n}/{len(rows)} {row['image_id']} {rec['raw'].strip()} "
              + " ".join(f"{k}={v['expect']:.3f}" for k, v in rec["scores"].items())
              + f" {rec['seconds']}s", flush=True)
print("done", flush=True)
