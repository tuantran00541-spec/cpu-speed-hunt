"""Variant (f): dump per-sample prob maps at scale 1.0 and 0.5 for one
ONNX model, for the learnable scale-adaptive gate. Saves float16 maps
(p1, p05 upsampled to crop size) + ink mask + meta to an .npz.
Usage: dump_prob_maps.py --onnx PATH --out maps.npz
Env: CTD_TEST, CTD_WORK (same layout as eval_raw.py).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

TEST = Path(os.environ.get("CTD_TEST", "/home/hatch/workspace/weight-inspection/work/ctd/test"))
WORK = Path(os.environ.get("CTD_WORK", "/home/hatch/workspace/model-tuning-apply/work/ctd"))


def load_samples():
    out = []
    man = json.loads((TEST / "data/manifest.json").read_text())
    for e in man["entries"]:
        out.append({"id": e["id"], "type": e["type"], "set": "orig54",
                    "crop": TEST / e["crop_path"], "mask": TEST / e["mask_path"]})
    me = json.loads((WORK / "manifest_ext.json").read_text())
    for e in me["entries"]:
        out.append({"id": e["id"], "type": e["type"], "set": "ext11",
                    "crop": WORK / e["crop_path"], "mask": WORK / e["mask_path"]})
    return out


def prob_scale(sess, img_rgb, scale):
    h, w = img_rgb.shape[:2]
    if scale != 1.0:
        small = cv2.resize(img_rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = img_rgb
    hs, ws = small.shape[:2]
    ph = (64 - hs % 64) % 64
    pw = (64 - ws % 64) % 64
    padded = np.pad(small, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    x = (padded.transpose(2, 0, 1)[None] / 255).astype(np.float32)
    p = sess.run(None, {"images": x})[0][0, 0, :hs, :ws]
    if scale != 1.0:
        p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, opts, providers=["CPUExecutionProvider"])
    samples = load_samples()
    store = {"meta": json.dumps([{"id": s["id"], "type": s["type"], "set": s["set"]}
                                 for s in samples])}
    for i, s in enumerate(samples):
        crop = cv2.cvtColor(cv2.imread(str(s["crop"])), cv2.COLOR_BGR2RGB)
        ink = cv2.imread(str(s["mask"]), cv2.IMREAD_GRAYSCALE) > 0
        p1 = prob_scale(sess, crop, 1.0)
        p05 = prob_scale(sess, crop, 0.5)
        store[f"{s['id']}__p1"] = p1.astype(np.float16)
        store[f"{s['id']}__p05"] = p05.astype(np.float16)
        store[f"{s['id']}__ink"] = ink.astype(np.uint8)
        print(f"[{i+1}/{len(samples)}] {s['id']}", flush=True)
    np.savez_compressed(args.out, **store)
    print("wrote", args.out, Path(args.out).stat().st_size, flush=True)


if __name__ == "__main__":
    main()
