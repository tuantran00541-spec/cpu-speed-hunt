"""Export a trained CTDSeg checkpoint to ONNX + verify it.

Usage:
  export_onnx.py --ckpt runs/a/a_step600.pt --out models/a_ft.onnx
Builds CTDSeg per the checkpoint config (d4res / e1_gate), loads the
state_dict, exports opset 17 with dynamic H/W, then verifies with ORT:
max abs diff vs the PyTorch model on a fixed 256x256 random input must be
<= 1e-4. Writes <out>.json sidecar (md5, node count, verify diff).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import CTDSeg  # noqa: E402


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(2)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {"d4res": True, "e1_gate": False})
    model = CTDSeg(d4res=cfg.get("d4res", True), e1_gate=cfg.get("e1_gate", False),
                   up_widths=tuple(cfg.get("up_widths", (256, 256, 256))))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    x = torch.from_numpy(rng.rand(1, 3, 256, 256).astype(np.float32))
    with torch.no_grad():
        ref = model(x).numpy()
    # Legacy TorchScript exporter (dynamo=False): the dynamo path needs
    # onnxscript, which is not installed on the GH runner.
    torch.onnx.export(model, x, str(out), input_names=["images"],
                      output_names=["seg"], opset_version=17, dynamo=False,
                      dynamic_axes={"images": {2: "h", 3: "w"}, "seg": {2: "h", 3: "w"}})
    import onnx
    import onnxruntime as ort
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"images": x.numpy()})[0]
    diff = float(np.abs(got - ref).max())
    side = {"ckpt": args.ckpt, "variant": ck.get("variant"), "seed": ck.get("seed"),
            "step": ck.get("step"), "config": cfg, "md5": md5(str(out)),
            "bytes": out.stat().st_size, "nodes": len(m.graph.node),
            "verify_max_abs_diff_256": diff,
            "verify": "PASS" if diff <= 1e-4 else "FAIL"}
    (out.with_suffix(".json")).write_text(json.dumps(side, indent=1))
    print(json.dumps(side, indent=1), flush=True)
    assert diff <= 1e-4, "export verify FAILED"


if __name__ == "__main__":
    main()
