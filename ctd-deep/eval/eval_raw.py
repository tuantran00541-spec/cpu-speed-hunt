"""Raw eval (generic): direct ONNX runs of CTD variants on the 65-sample
set (orig54 + ext11), round-robin per sample. Same method as
weight-inspection/work/ctd/test/raw/run_raw.py: _prob replica, pad to 64,
scales 1.0 + 0.5 max, threshold 0.3, coverage on manifest ink / FP area.

Usage: eval_raw.py --variants V1=path V2=path A_FT=path --out eval/raw_<tag>.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

TEST = Path(os.environ.get("CTD_TEST", "/home/hatch/workspace/weight-inspection/work/ctd/test"))
WORK = Path(os.environ.get("CTD_WORK", "/home/hatch/workspace/model-tuning-apply/work/ctd"))
THRESHOLD = 0.3
STRIDE = 64
SCALES = (1.0, 0.5)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_session(model_path, threads=2):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])


def prob_scale(session, img, scale):
    h, w = img.shape[:2]
    im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img
    ih, iw = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, (-ih) % STRIDE, 0, (-iw) % STRIDE, cv2.BORDER_REFLECT)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255).astype(np.float32)
    t0 = time.perf_counter()
    p = session.run(None, {"images": x})[0][0, 0][:ih, :iw]
    dt = time.perf_counter() - t0
    return (cv2.resize(p, (w, h)) if scale != 1 else p), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True, help="NAME=path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    variants = []
    for spec in args.variants:
        name, path = spec.split("=", 1)
        variants.append((name, Path(path)))
    for name, p in variants:
        assert p.is_file(), p
        print(f"{name}: {p} md5={md5(p)}", flush=True)

    entries = []
    for e in json.loads((TEST / "data/manifest.json").read_text())["entries"]:
        e = dict(e); e["base"] = TEST; e["set"] = "orig54"; entries.append(e)
    for e in json.loads((WORK / "manifest_ext.json").read_text())["entries"]:
        e = dict(e); e["base"] = WORK; e["set"] = "ext11"; entries.append(e)
    print(f"n_samples={len(entries)}", flush=True)

    sessions = {name: make_session(p, args.threads) for name, p in variants}
    results, t_start = [], time.perf_counter()
    for i, e in enumerate(entries):
        crop = cv2.imread(str(e["base"] / e["crop_path"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(e["base"] / e["mask_path"]), cv2.IMREAD_GRAYSCALE)
        ink = mask > 0
        n_ink = int(ink.sum())
        rec = {"id": e["id"], "type": e["type"], "set": e["set"], "ink_px": n_ink, "variants": {}}
        for name, _ in variants:
            probs, vrec = {}, {}
            for scale in SCALES:
                p, dt = prob_scale(sessions[name], crop, scale)
                probs[scale] = p
                vrec[f"t_scale_{scale}"] = round(dt, 3)
                if n_ink > 0:
                    vrec[f"cov_p03_scale_{scale}"] = round(float(((p > THRESHOLD) & ink).sum() / n_ink), 4)
                else:
                    vrec[f"fp_area_scale_{scale}"] = round(float((p > THRESHOLD).mean()), 4)
            pmax = np.maximum(probs[1.0], probs[0.5])
            if n_ink > 0:
                vrec["cov_p03_max"] = round(float(((pmax > THRESHOLD) & ink).sum() / n_ink), 4)
                vrec["cov_p08_max"] = round(float(((pmax > 0.8) & ink).sum() / n_ink), 4)
            else:
                vrec["fp_area_max"] = round(float((pmax > THRESHOLD).mean()), 4)
            rec["variants"][name] = vrec
        results.append(rec)
        v1 = rec["variants"][variants[0][0]]
        print(f"[{i+1:2d}/{len(entries)}] {e['id']:26s} {e['type']:13s} "
              f"{variants[0][0]}={v1.get('cov_p03_max', v1.get('fp_area_max'))}", flush=True)
        Path(args.out).write_text(json.dumps({"variants": [n for n, _ in variants],
                                              "threshold": THRESHOLD, "scales": list(SCALES),
                                              "results": results}, indent=1))
    out = {"variants": {n: md5(str(p)) for n, p in variants}, "threshold": THRESHOLD,
           "scales": list(SCALES), "total_wall_s": round(time.perf_counter() - t_start, 1),
           "n_samples": len(results), "results": results}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"DONE {args.out} wall={out['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
