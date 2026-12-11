"""Variant (e): channel prune of the three big decoder upconvs + retrain.

up1/up2/up3 are 512->1024 3x3 convs (4.72M params each, 57% of the model)
but only 6/13/17 of their 256 post-pixel-shuffle channels are live in V1
(max|w| over the 4 pre-shuffle rows >= 1e-3). Prune to live channels only:
- slice up conv rows (4 per kept channel) and BN params,
- slice merge-conv input columns (concat order [skip, up] -> up slice last),
- fold each dead channel's constant output ReLU(BN(0)) through the merge
  conv columns into the merge bias, so the pruned init is ~equivalent to V1.
Then retrain with the variant-a recipe (freeze stem+E1).
"""
from __future__ import annotations

import torch

from model import CTDSeg, load_onnx_weights

# (up module, merge modules, skip width)
STAGES = [("up1", ["c383", "c390"], 512),
          ("up2", ["c399", "c406"], 256),
          ("up3", ["c415", "c422"], 128)]


def live_channels(full: CTDSeg, thresh=1e-3):
    out = {}
    for up_name, _, _ in STAGES:
        w = getattr(full, up_name).conv.weight.data  # (1024,512,3,3)
        post = w.abs().reshape(256, 4, -1).amax(dim=(1, 2))
        out[up_name] = torch.nonzero(post >= thresh).flatten()
    return out


def build_pruned(init_onnx, thresh=1e-3):
    """Returns (pruned model with V1-equivalent init, info dict)."""
    full = CTDSeg()
    load_onnx_weights(full, init_onnx)
    full.eval()
    live = live_channels(full, thresh)
    widths = tuple(len(live[u]) for u, _, _ in STAGES)
    pruned = CTDSeg(up_widths=widths)
    # copy everything that is shape-compatible; sliced modules handled below
    sliced = {"up1", "up2", "up3", "c383", "c390", "c399", "c406", "c415", "c422"}
    fsd, psd = full.state_dict(), pruned.state_dict()
    for k in psd:
        if k.split(".")[0] not in sliced:
            psd[k].copy_(fsd[k])
    info = {"widths": widths}
    with torch.no_grad():
        for up_name, merges, skip_w in STAGES:
            keep = live[up_name]
            rows = torch.cat([torch.arange(4 * j, 4 * j + 4) for j in keep.tolist()])
            f_up, p_up = getattr(full, up_name), getattr(pruned, up_name)
            p_up.conv.weight.data.copy_(f_up.conv.weight.data[rows])
            for attr in ("weight", "bias", "running_mean", "running_var"):
                getattr(p_up.bn, attr).data.copy_(getattr(f_up.bn, attr).data[keep])
            # dead-channel constant outputs
            bn = f_up.bn
            const = torch.relu(bn.bias.data - bn.weight.data * bn.running_mean.data
                               / torch.sqrt(bn.running_var.data + bn.eps))
            dead = torch.tensor([j for j in range(256) if j not in set(keep.tolist())])
            for m_name in merges:
                f_m, p_m = getattr(full, m_name), getattr(pruned, m_name)
                W = f_m.conv.weight.data  # (cout, skip+256, 1, 1)
                cols = torch.cat([torch.arange(skip_w),
                                  skip_w + keep])
                p_m.conv.weight.data.copy_(W[:, cols])
                fold = (W[:, skip_w + dead, 0, 0] * const[dead]).sum(1)
                p_m.conv.bias.data.copy_(f_m.conv.bias.data + fold)
            info[up_name] = {"kept": keep.tolist(), "dead_const_max": float(const[dead].max())}
    pruned.eval()
    return pruned, info


if __name__ == "__main__":
    import sys
    pruned, info = build_pruned(sys.argv[1] if len(sys.argv) > 1 else "models/v1_baseline_copy.onnx")
    full = CTDSeg()
    load_onnx_weights(full, sys.argv[1] if len(sys.argv) > 1 else "models/v1_baseline_copy.onnx")
    full.eval()
    torch.manual_seed(0)
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        d = (full(x) - pruned(x)).abs().max().item()
    n_full = sum(p.numel() for p in full.parameters())
    n_pruned = sum(p.numel() for p in pruned.parameters())
    print("widths", info["widths"], "params full", n_full, "pruned", n_pruned)
    print("prune-init max|diff| vs V1 on random input:", d)
