"""Synth-val eval: all variants on the 100 held-out synthetic samples
(scale 1.0 only, 256x256, cov p>0.3 / FP for negatives). Gives the
V1/V2 baseline on synth that train.py's val_cov never measured.
Usage: eval_synth.py --variants V1=path ... --out eval/synth_s0.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

BDIR = Path("/home/hatch/workspace/ctd-deep-weights/work/b-intervention")
SYNTH = Path(os.environ.get("CTD_SYNTH", str(BDIR / "data" / "synth")))


def make_session(p):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    variants = []
    for spec in args.variants:
        name, path = spec.split("=", 1)
        variants.append((name, Path(path)))
    man = json.loads((SYNTH / "manifest.json").read_text())
    val = [e for e in man["entries"] if e["split"] == "val"]
    sessions = {n: make_session(p) for n, p in variants}
    rows = []
    for i, e in enumerate(val):
        img = cv2.imread(str(SYNTH / f"{e['id']}_crop.png"), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(SYNTH / f"{e['id']}_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
        x = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255).astype(np.float32)
        rec = {"id": e["id"], "type": e["type"], "ink_px": int(msk.sum()), "variants": {}}
        for name, _ in variants:
            p = sessions[name].run(None, {"images": x})[0][0, 0]
            if msk.any():
                rec["variants"][name] = round(float(((p > 0.3) & msk).sum() / msk.sum()), 4)
            else:
                rec["variants"][name] = round(-float((p > 0.3).mean()), 4)
        rows.append(rec)
        if (i + 1) % 25 == 0:
            print(f"  ... {i+1}/{len(val)}", flush=True)
    out = {"n": len(rows), "results": rows}
    Path(args.out).write_text(json.dumps(out, indent=1))
    import collections
    for name, _ in variants:
        by = collections.defaultdict(list)
        for r in rows:
            by[r["type"]].append(r["variants"][name])
        print(name, {t: round(sum(v) / len(v), 3) for t, v in sorted(by.items())}, flush=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
