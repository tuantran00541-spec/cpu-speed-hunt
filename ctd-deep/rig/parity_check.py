"""Parity check (STEP 0 GATE): PyTorch CTDSeg loaded from ONNX weights must
match the ONNX model output within tolerance on the 54-sample test set.

Method: for each sample crop, run the app _prob replica at scale 1.0 and 0.5
(pad to multiple of 64, RGB/255) through (a) ORT on the original ONNX and
(b) the PyTorch model, and record max abs diff per scale + per-sample cov
difference at p>0.3. GATE: max abs diff over all samples/scales <= 1e-4
(fp32 ORT vs torch CPU conv; if the gate fails, NO training may start).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

import os

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("CTD_EVAL_BASE", "/home/hatch/workspace/weight-inspection/work/ctd/test"))
DATA = BASE / "data"
ONNX_PATH = os.environ.get("CTD_ONNX", "/home/hatch/workspace/ctd-deep-weights/work/b-intervention/models/v1_baseline_copy.onnx")
OUT = Path(os.environ.get("CTD_OUT", str(HERE.parent / "eval" / "parity.json")))

sys.path.insert(0, str(HERE))
from model import CTDSeg, load_onnx_weights  # noqa: E402


def prob_ort(sess, img, scale):
    h, w = img.shape[:2]
    im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img
    ih, iw = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, (-ih) % 64, 0, (-iw) % 64, cv2.BORDER_REFLECT)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255).astype(np.float32)
    p = sess.run(None, {"images": x})[0][0, 0][:ih, :iw]
    return cv2.resize(p, (w, h)) if scale != 1 else p


def prob_torch(model, img, scale):
    h, w = img.shape[:2]
    im = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img
    ih, iw = im.shape[:2]
    im = cv2.copyMakeBorder(im, 0, (-ih) % 64, 0, (-iw) % 64, cv2.BORDER_REFLECT)
    x = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255).astype(np.float32)
    with torch.no_grad():
        p = model(torch.from_numpy(x)).numpy()[0, 0][:ih, :iw]
    return cv2.resize(p, (w, h)) if scale != 1 else p


def main():
    torch.set_num_threads(2)
    model = CTDSeg()
    loaded, missing, skipped = load_onnx_weights(model, ONNX_PATH)
    print(f"loaded {len(loaded)} tensors, missing={missing}, skipped={skipped}", flush=True)
    model.eval()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(ONNX_PATH, opts, providers=["CPUExecutionProvider"])

    manifest = json.loads((DATA / "manifest.json").read_text())
    rows = []
    t0 = time.perf_counter()
    for i, e in enumerate(manifest["entries"]):
        crop = cv2.imread(str(BASE / e["crop_path"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(BASE / e["mask_path"]), cv2.IMREAD_GRAYSCALE)
        ink = mask > 0
        rec = {"id": e["id"], "type": e["type"], "scales": {}}
        for scale in (1.0, 0.5):
            po = prob_ort(sess, crop, scale)
            pt = prob_torch(model, crop, scale)
            d = np.abs(po.astype(np.float64) - pt.astype(np.float64))
            srec = {"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}
            if ink.any():
                srec["cov_ort"] = float(((po > 0.3) & ink).sum() / ink.sum())
                srec["cov_torch"] = float(((pt > 0.3) & ink).sum() / ink.sum())
            else:
                srec["fp_ort"] = float((po > 0.3).mean())
                srec["fp_torch"] = float((pt > 0.3).mean())
            rec["scales"][str(scale)] = srec
        rows.append(rec)
        print(f"[{i+1:2d}/54] {e['id']:26s} s1.0 max|d|={rec['scales']['1.0']['max_abs_diff']:.2e} "
              f"s0.5 max|d|={rec['scales']['0.5']['max_abs_diff']:.2e}", flush=True)
    worst1 = max(r["scales"]["1.0"]["max_abs_diff"] for r in rows)
    worst05 = max(r["scales"]["0.5"]["max_abs_diff"] for r in rows)
    worst_cov = max(abs(r["scales"]["1.0"].get("cov_ort", 0) - r["scales"]["1.0"].get("cov_torch", 0))
                    for r in rows if "cov_ort" in r["scales"]["1.0"])
    out = {"onnx_md5": "aaa8af9ae07709082f54794b3d7a9918",
           "n_samples": len(rows), "torch": torch.__version__,
           "worst_max_abs_diff_scale_1.0": worst1, "worst_max_abs_diff_scale_0.5": worst05,
           "worst_cov_diff_scale_1.0": worst_cov,
           "gate": "PASS" if max(worst1, worst05) <= 1e-4 else "FAIL",
           "wall_s": round(time.perf_counter() - t0, 1), "rows": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"PARITY {out['gate']}: worst s1.0={worst1:.3e} s0.5={worst05:.3e} "
          f"worst cov diff={worst_cov:.4f} wall={out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
