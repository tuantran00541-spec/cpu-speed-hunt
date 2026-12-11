"""Variant (f): learnable scale-adaptive gate.
Fits p = sigmoid(w1*logit(p1) + w05*logit(p05) + b) on prob maps dumped by
dump_prob_maps.py, vs the current max-rule and a V6-fixed-style rule.
Inverted-polarity samples (narration/credits + cha-000_3_glow,
cha-006_6_glow) are EXCLUDED from training and from the headline means
(their ink mask measures dark ground, not letters); they are reported
separately for transparency.
Usage: gate_train.py --maps maps.npz --out gate_result.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

INVERTED = {"narration", "credits"}
INVERTED_IDS = {"cha-000_3_glow", "cha-006_6_glow"}


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cov_fp(pred, ink):
    if ink.any():
        return float((pred & ink).sum() / ink.sum())
    return -float(pred.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    z = np.load(args.maps)
    meta = json.loads(str(z["meta"]))
    data = []
    for m in meta:
        p1 = z[f"{m['id']}__p1"].astype(np.float32)
        p05 = z[f"{m['id']}__p05"].astype(np.float32)
        ink = z[f"{m['id']}__ink"] > 0
        inv = m["type"] in INVERTED or m["id"] in INVERTED_IDS
        data.append({**m, "p1": p1, "p05": p05, "ink": ink, "inverted": inv})
    train = [d for d in data if not d["inverted"]]
    # build training set: all ink pixels + subsampled background
    rng = np.random.default_rng(0)
    X, y = [], []
    for d in train:
        l1, l05 = logit(d["p1"]), logit(d["p05"])
        pos = np.stack([l1[d["ink"]], l05[d["ink"]]], 1)
        bg = ~d["ink"]
        idx = np.flatnonzero(bg)
        if len(idx) > 4000:
            idx = rng.choice(idx, 4000, replace=False)
        neg = np.stack([l1.ravel()[idx], l05.ravel()[idx]], 1)
        X.append(pos); X.append(neg)
        y.append(np.ones(len(pos))); y.append(np.zeros(len(neg)))
    X = np.concatenate(X); y = np.concatenate(y)
    # logistic regression, plain GD with pos weight 3
    w = np.array([1.0, 1.0, 0.0])
    Xb = np.concatenate([X, np.ones((len(X), 1))], 1)
    pw = np.where(y > 0.5, 3.0, 1.0)
    for step in range(300):
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (pw * (p - y)) / pw.sum() + 1e-4 * np.array([w[0], w[1], 0.0])
        w -= 0.5 * g
    print("gate weights w1,w05,b =", w.round(4).tolist())
    rules = {
        "max_rule": lambda d: np.maximum(d["p1"], d["p05"]) > 0.3,
        "scale1_only": lambda d: d["p1"] > 0.3,
        "scale05_only": lambda d: d["p05"] > 0.3,
        "learned_gate": lambda d: (1 / (1 + np.exp(
            -(w[0] * logit(d["p1"]) + w[1] * logit(d["p05"]) + w[2])))) > 0.3,
    }
    out = {"weights": w.round(4).tolist(), "n_train_samples": len(train),
           "per_type": {}, "per_sample": []}
    import collections
    for name, fn in rules.items():
        by = collections.defaultdict(list)
        for d in train:
            by[d["type"]].append(cov_fp(fn(d), d["ink"]))
        text_vals = [v for t, vs in by.items() if t != "screentone" for v in vs]
        out["per_type"][name] = {t: round(float(np.mean(v)), 4) for t, v in sorted(by.items())}
        out["per_type"][name]["ALL_text"] = round(float(np.mean(text_vals)), 4)
        print(name, out["per_type"][name])
    for d in data:
        rec = {"id": d["id"], "type": d["type"], "inverted": d["inverted"]}
        for name, fn in rules.items():
            rec[name] = round(cov_fp(fn(d), d["ink"]), 4)
        out["per_sample"].append(rec)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
