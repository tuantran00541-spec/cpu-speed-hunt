"""App eval (generic): CTD variants through the REAL app path
app.detector.ctd_mask.letter_mask() with DEFAULT policy
(SCALES=(1.0,0.5), REACH_ROUNDS=3), 65 samples, round-robin per sample.

Same rect->crop mapping fix as model-tuning-apply run_app_apply.py
(correct when the rect expands left/up of the crop). Weight swapped
in-process only; no app file, no model file touched.

Usage: eval_app.py --variants V1=path V2=path A_FT=path --out eval/app_<tag>.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

TEST = Path(os.environ.get("CTD_TEST", "/home/hatch/workspace/weight-inspection/work/ctd/test"))
WORK = Path(os.environ.get("CTD_WORK", "/home/hatch/workspace/model-tuning-apply/work/ctd"))
PAGE_DIR = os.environ.get("CTD_PAGE_DIR")  # if set, source pages are remapped here by basename
MANGA_MAIN = os.environ.get("MANGA_MAIN", "/home/hatch/workspace/manga-main")
sys.path.insert(0, MANGA_MAIN)
import app.config as app_config
import app.detector.ctd_mask as cm


def first_rect(box, shape):
    x1, y1, x2, y2 = box
    h, w = shape[:2]
    pad = max(8, int((y2 - y1) * 0.25))
    return (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", required=True, help="NAME=path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    variants = []
    for spec in args.variants:
        name, path = spec.split("=", 1)
        variants.append((name, Path(path)))
    for name, p in variants:
        assert p.is_file(), p

    entries = []
    for e in json.loads((TEST / "data/manifest.json").read_text())["entries"]:
        e = dict(e); e["base"] = TEST; e["set"] = "orig54"; entries.append(e)
    for e in json.loads((WORK / "manifest_ext.json").read_text())["entries"]:
        e = dict(e); e["base"] = WORK; e["set"] = "ext11"; entries.append(e)

    n_prob = {"n": 0}
    orig_prob_fn = cm._prob

    def counting_prob(img, scale):
        n_prob["n"] += 1
        return orig_prob_fn(img, scale)

    cm._prob = counting_prob
    page_cache = {}
    results = {name: [] for name, _ in variants}
    t0_all = time.perf_counter()
    for i, e in enumerate(entries):
        crop_rect = tuple(e["crop_rect"])
        ink = cv2.imread(str(e["base"] / e["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0
        ink_px = int(ink.sum())
        if e["source"].get("gt_box"):
            box = tuple(e["source"]["gt_box"])
            src = e["source"]["file"]
            if PAGE_DIR:
                src = str(Path(PAGE_DIR) / Path(src).name)
            if src not in page_cache:
                page_cache[src] = cv2.imread(src)
            image = page_cache[src]
            first = first_rect(box, image.shape)
        else:
            image = cv2.imread(str(e["base"] / e["crop_path"]))
            box = (0, 0, image.shape[1], image.shape[0])
            first = (0, 0, image.shape[1], image.shape[0])
        for name, wfile in variants:
            if cm.CTD_MODEL != wfile:
                app_config.CTD_MODEL = wfile
                cm.CTD_MODEL = wfile
                cm._session = None
            cm.SCALES = (1.0, 0.5)
            cm.REACH_ROUNDS = 3
            n_prob["n"] = 0
            t0 = time.perf_counter()
            rect, grown, seed = cm.letter_mask(image, box, with_letters=True)
            dt = time.perf_counter() - t0
            n_calls = n_prob["n"]
            ref = crop_rect if e["source"].get("gt_box") else (0, 0, image.shape[1], image.shape[0])
            oy, ox = rect[1] - ref[1], rect[0] - ref[0]
            H, W = ink.shape
            grown_c = np.zeros((H, W), bool)
            seed_c = np.zeros((H, W), bool)
            cx0, cx1 = max(0, ox), min(W, seed.shape[1] + ox)
            cy0, cy1 = max(0, oy), min(H, seed.shape[0] + oy)
            if cy1 > cy0 and cx1 > cx0:
                grown_c[cy0:cy1, cx0:cx1] = grown[cy0 - oy:cy1 - oy, cx0 - ox:cx1 - ox]
                seed_c[cy0:cy1, cx0:cx1] = seed[cy0 - oy:cy1 - oy, cx0 - ox:cx1 - ox]
            if ink_px > 0:
                seed_cov = float((seed_c & ink).sum() / ink_px)
                grown_cov = float((grown_c & ink).sum() / ink_px)
                tone_fp = None
            else:
                seed_cov, grown_cov = None, None
                tone_fp = float(grown_c.mean())
            results[name].append({"id": e["id"], "type": e["type"], "set": e["set"],
                                  "seed_cov": seed_cov, "grown_cov": grown_cov,
                                  "tone_fp_grown": tone_fp,
                                  "seed_px": int(seed.sum()), "grown_px": int(grown.sum()),
                                  "ink_px": ink_px, "seconds": round(dt, 3),
                                  "n_prob_calls": n_calls})
        if (i + 1) % 10 == 0:
            print(f"  ... {i+1}/{len(entries)} done", flush=True)
        Path(args.out).write_text(json.dumps(
            {"variants": [n for n, _ in variants], "policy": "default app (SCALES 1.0+0.5, RR3)",
             "results": results}, indent=1))
    out = {"variants": [n for n, _ in variants], "policy": "default app (SCALES 1.0+0.5, RR3)",
           "total_wall_s": round(time.perf_counter() - t0_all, 1), "results": results}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"DONE {args.out} wall={out['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
