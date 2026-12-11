"""CTD targeted fine-tune (worker B, pha 2).

Trains the PyTorch reimplementation (rig/model.py) on synthetic 256x256
pairs + real 256x256 windows. Encoder forward runs in no-grad eval mode
every step (BN stats frozen); only the chosen trainable params get grads.

Variants:
  a   targeted FT from V1: freeze stem+E1 (c0..c20), train neck+decoder+head.
  b   D4res structurally removed (d4res=False) + retrain, same freeze as (a).
  c   re-init dead decoder paths + retrain: dead output channels
      (max|w| < 1e-3) of upconvs 379/395/411/427, dead columns of the
      upsampled slice of merge convs 383/399/415/431, dead output channels
      of D1res/D2res (385/387, 401/403); BN gamma of re-init channels set
      to the live-channel median. Then train like (a).
  c2  re-init E4res (c90/c93) dead output channels + FULL-model low-LR FT.
  d   E1res rework: learnable per-channel gate on the E1res bottleneck
      (e1_gate=True, init 1.0); train gate + neck + decoder, freeze rest.

Loss: BCEWithLogits (pos_weight=3) + Dice. Per-sample type weights:
glow/credits x3, sfx x2.5, narration x2, small/single x1.5, rest x1.
Real samples repeat x4. LR 1e-4 cosine -> 1e-5 (c2: 3e-5 -> 5e-6).
Threads fixed to 2 (Hayai pattern: 4 threads thrash on this workload).

Outputs: checkpoints <out>/<variant>_step<N>.pt (full state_dict + config)
and <out>/train_log.jsonl. Export to ONNX via rig/export_onnx.py.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BDIR = HERE.parent
import sys
sys.path.insert(0, str(HERE))
from model import CTDSeg, load_onnx_weights  # noqa: E402

V1 = str(BDIR / "models/v1_baseline_copy.onnx")
SYNTH = BDIR / "data" / "synth"
REAL_MAN = BDIR / "data" / "real_manifest.json"

TYPE_W = {"glow": 3.0, "credits": 3.0, "sfx": 2.5, "narration": 2.0,
          "small": 1.5, "single": 1.5, "dialogue": 1.0, "dialogue_edge": 1.0,
          "other": 1.0, "flatwhite": 1.0, "negative": 1.0, "screentone": 1.0}
FREEZE_SHALLOW = ["c0", "c3", "c6", "c9", "c12", "c16", "c20"]


def dice_loss(logits, target):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2, 3))
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-6
    return (1 - num / den).mean()


def load_image_pair(crop_path, mask_path):
    img = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
    msk = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    assert img is not None and msk is not None, (crop_path, mask_path)
    return img, (msk > 0)


def random_window(img, msk, rng, size=256):
    """Random 256x256 window biased to contain ink; reflect-pad if smaller."""
    h, w = img.shape[:2]
    if h < size or w < size:
        ph, pw = max(0, size - h), max(0, size - w)
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        msk = cv2.copyMakeBorder(msk.astype(np.uint8), 0, ph, 0, pw,
                                 cv2.BORDER_REFLECT).astype(bool)
        h, w = img.shape[:2]
    best = None
    for _ in range(12):
        y = rng.randint(0, h - size)
        x = rng.randint(0, w - size)
        frac = msk[y:y + size, x:x + size].mean()
        if 0.02 <= frac <= 0.6:
            return img[y:y + size, x:x + size], msk[y:y + size, x:x + size]
        if best is None or abs(frac - 0.15) < abs(best[2] - 0.15):
            best = (y, x, frac)
    y, x, _ = best
    return img[y:y + size, x:x + size], msk[y:y + size, x:x + size]


class TrainSet:
    def __init__(self, seed=0, real_repeat=4):
        self.rng = random.Random(1234 + seed)
        self.items = []  # (crop_path, mask_path, type, weight, is_real)
        man = json.loads((SYNTH / "manifest.json").read_text())
        for e in man["entries"]:
            if e["split"] != "train":
                continue
            self.items.append((SYNTH / f"{e['id']}_crop.png",
                               SYNTH / f"{e['id']}_mask.png",
                               e["type"], TYPE_W[e["type"]], False))
        rman = json.loads(REAL_MAN.read_text())
        for e in rman["entries"]:
            if not e["train_include"]:
                continue
            base = Path(e["base"])
            if not base.is_absolute():
                base = BDIR / base
            for _ in range(real_repeat):
                self.items.append((base / e["crop_path"], base / e["mask_path"],
                                   e["type"], TYPE_W.get(e["type"], 1.0), True))
        print(f"train items: {len(self.items)} "
              f"(synth {sum(1 for i in self.items if not i[4])}, "
              f"real-windows {sum(1 for i in self.items if i[4])})", flush=True)

    def batch(self, n):
        xs, ys, ws = [], [], []
        for _ in range(n):
            cp, mp, typ, w, is_real = self.rng.choice(self.items)
            img, msk = load_image_pair(cp, mp)
            if is_real:
                img, msk = random_window(img, msk, self.rng)
            else:
                assert img.shape[:2] == (256, 256), img.shape
            if self.rng.random() < 0.5:
                img = cv2.flip(img, 1)
                msk = np.fliplr(msk)
            x = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255.0).astype(np.float32)
            xs.append(torch.from_numpy(x))
            ys.append(torch.from_numpy(msk[None, None].astype(np.float32)))
            ws.append(w)
        return torch.cat(xs), torch.cat(ys), torch.tensor(ws, dtype=torch.float32)


def val_cov(model, seed=0, n_per_type=10):
    """Quick val: synth val split, scale 1.0 only, cov p>0.3 per type."""
    man = json.loads((SYNTH / "manifest.json").read_text())
    by_type = {}
    for e in man["entries"]:
        if e["split"] == "val":
            by_type.setdefault(e["type"], []).append(e)
    model.eval()
    out = {}
    with torch.no_grad():
        for typ, es in by_type.items():
            covs = []
            for e in es[:n_per_type]:
                img, msk = load_image_pair(SYNTH / f"{e['id']}_crop.png",
                                           SYNTH / f"{e['id']}_mask.png")
                x = torch.from_numpy((cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None] / 255.0).astype(np.float32))
                p = model(x).numpy()[0, 0]
                if msk.any():
                    covs.append(float(((p > 0.3) & msk).sum() / msk.sum()))
                else:
                    covs.append(-float((p > 0.3).mean()))  # negative = FP
            out[typ] = round(float(np.mean(covs)), 4) if covs else None
    model.train()
    return out


def reinit_dead_channels(model, verbose=True):
    """Variant (c): re-init dead channels of decoder paths, keep live ones.
    Dead = output channel with max|w| < 1e-3 (conv) / column norm < 1e-3
    (merge-conv upsampled slice). Kaiming-uniform fan-in; BN gamma of
    re-init upconv channels set to live median."""
    import torch.nn as nn
    stats = {}
    with torch.no_grad():
        for up in ("up1", "up2", "up3", "up4"):
            mod = getattr(model, up)
            w = mod.conv.weight  # [4*C, Cin, 3, 3]
            chmax = w.detach().abs().amax(dim=(1, 2, 3))
            dead = chmax < 1e-3
            if dead.any():
                nn.init.kaiming_uniform_(w[dead], a=math.sqrt(5))
                # BN gamma for the post-shuffle channels touched by re-init
                post = torch.zeros(mod.bn.weight.shape[0], dtype=torch.bool)
                idx = torch.nonzero(dead).flatten()
                post[(idx // 4)] = True
                live = mod.bn.weight.detach()[~post]
                med = float(live.median()) if len(live) else 1.0
                mod.bn.weight[post] = med
                mod.bn.bias[post] = 0.0
                mod.bn.running_mean[post] = 0.0
                mod.bn.running_var[post] = 1.0
            stats[up] = {"dead_out_ch": int(dead.sum()), "total": int(dead.numel())}
        # merge convs: re-init dead COLUMNS of the upsampled slice
        for name, n_skip in (("c383", 512), ("c399", 256), ("c415", 128), ("c431", 64)):
            mod = getattr(model, name)
            w = mod.conv.weight  # [Cout, Cin, 1, 1]
            up_slice = w[:, n_skip:, 0, 0]
            colnorm = up_slice.detach().abs().amax(dim=0)
            dead = colnorm < 1e-3
            if dead.any():
                fan = w.shape[1]
                bound = 1.0 / math.sqrt(fan)
                w[:, n_skip:, 0, 0][:, dead].uniform_(-bound, bound)
            stats[name] = {"dead_up_cols": int(dead.sum()), "up_cols": int(dead.numel())}
        # D1res / D2res dead output channels
        for name in ("c385", "c387", "c401", "c403"):
            mod = getattr(model, name)
            w = mod.conv.weight
            chmax = w.detach().abs().amax(dim=(1, 2, 3))
            dead = chmax < 1e-3
            if dead.any():
                nn.init.kaiming_uniform_(w[dead], a=math.sqrt(5))
                mod.conv.bias[dead] = 0.0
            stats[name] = {"dead_out_ch": int(dead.sum()), "total": int(dead.numel())}
    if verbose:
        print("reinit (c):", json.dumps(stats), flush=True)
    return stats


def reinit_e4res(model):
    """Variant (c2): re-init dead output channels of E4res c90/c93."""
    import torch.nn as nn
    stats = {}
    with torch.no_grad():
        for name in ("c90", "c93"):
            mod = getattr(model, name)
            w = mod.conv.weight
            chmax = w.detach().abs().amax(dim=(1, 2, 3))
            dead = chmax < 1e-3
            if dead.any():
                nn.init.kaiming_uniform_(w[dead], a=math.sqrt(5))
                mod.conv.bias[dead] = 0.0
            stats[name] = {"dead_out_ch": int(dead.sum()), "total": int(dead.numel())}
    print("reinit E4res (c2):", json.dumps(stats), flush=True)
    return stats


def build_model(variant, init_onnx=V1):
    if variant == "e":
        from prune import build_pruned
        model, info = build_pruned(init_onnx)
        print("prune widths:", info["widths"], flush=True)
        return model
    if variant == "b":
        model = CTDSeg(d4res=False)
    elif variant == "d":
        model = CTDSeg(e1_gate=True)
    else:
        model = CTDSeg()
    load_onnx_weights(model, init_onnx)
    if variant == "c":
        reinit_dead_channels(model)
    elif variant == "c2":
        reinit_e4res(model)
    return model


def set_trainable(model, variant):
    if variant == "c2":
        for p in model.parameters():
            p.requires_grad = True
        return "full"
    frozen = set()
    for name in FREEZE_SHALLOW:
        mod = getattr(model, name)
        for p in mod.parameters():
            p.requires_grad = False
            frozen.add(name)
    return f"frozen stem+E1 {sorted(frozen)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["a", "b", "c", "c2", "d", "e"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=V1)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=200)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(args.variant, args.init)
    print("trainable:", set_trainable(model, args.variant), flush=True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"trainable params {n_train}/{n_total}", flush=True)
    model.train()
    # BN frozen in eval mode semantics: keep BN in eval (stats frozen) while
    # the rest trains — use model.eval() + enable grad only on trainables.
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr_min)
    ds = TrainSet(seed=args.seed)
    log_path = out / "train_log.jsonl"
    t0 = time.perf_counter()
    with open(log_path, "w") as lf:
        for step in range(1, args.steps + 1):
            x, y, w = ds.batch(args.batch)
            logits = model(x, return_logits=True)
            bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.tensor(3.0), reduction="none")
            bce = (bce.mean(dim=(1, 2, 3)) * w).mean()
            loss = bce + dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step % args.log_every == 0 or step == 1:
                rec = {"step": step, "loss": round(float(loss.detach()), 4),
                       "bce": round(float(bce.detach()), 4), "lr": opt.param_groups[0]["lr"],
                       "elapsed_s": round(time.perf_counter() - t0, 1)}
                lf.write(json.dumps(rec) + "\n"); lf.flush()
                print(rec, flush=True)
            if step % args.val_every == 0:
                vc = val_cov(model)
                print(f"step {step} val:", vc, flush=True)
                lf.write(json.dumps({"step": step, "val": vc}) + "\n"); lf.flush()
            if step % args.save_every == 0 or step == args.steps:
                ck = out / f"{args.variant}_step{step}.pt"
                torch.save({"state_dict": model.state_dict(), "variant": args.variant,
                            "seed": args.seed, "step": step,
                            "config": {"d4res": args.variant != "b",
                                       "e1_gate": args.variant == "d",
                                       "up_widths": list(model.up_widths)}},
                           ck)
                print("saved", ck, flush=True)
    print(f"DONE variant {args.variant} steps={args.steps} wall={time.perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
