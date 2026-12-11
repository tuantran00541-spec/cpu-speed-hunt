"""Aggregate raw + app eval JSONs into per-type tables (mean cov / FP) for
all variants, with V1/V2 deltas. Reads eval/raw_*.json + eval/app_*.json.

Usage: aggregate.py --raw eval/raw_a.json --app eval/app_a.json --out eval/summary_a.md
Prints a Markdown table to stdout and writes it to --out.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

# types whose ink mask is inverted (white text on dark bg): numbers measure
# response on dark ground, NOT letter coverage — flag, don't read as gain.
INVERTED = {"narration", "credits"}
# glow samples with inverted polarity (per REPORT-CTD-TEST §1)
INVERTED_IDS = {"cha-000_3_glow", "cha-006_6_glow"}


def agg_raw(path):
    d = json.loads(Path(path).read_text())
    by_var = defaultdict(lambda: defaultdict(list))
    for r in d["results"]:
        for name, v in r["variants"].items():
            key = "fp_area_max" if r["ink_px"] == 0 else "cov_p03_max"
            by_var[name][r["type"]].append(v[key])
    return {v: {t: sum(x) / len(x) for t, x in ts.items()} for v, ts in by_var.items()}


def agg_app(path):
    d = json.loads(Path(path).read_text())
    by_var = defaultdict(lambda: defaultdict(list))
    tone = defaultdict(list)
    for name, rows in d["results"].items():
        for r in rows:
            if r["ink_px"] == 0:
                tone[name].append(r["tone_fp_grown"])
            else:
                by_var[name][r["type"]].append(r["grown_cov"])
    grown = {v: {t: sum(x) / len(x) for t, x in ts.items()} for v, ts in by_var.items()}
    tone = {v: (sum(x) / len(x) if x else None) for v, x in tone.items()}
    return grown, tone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None)
    ap.add_argument("--app", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    lines = []
    if args.raw:
        raw = agg_raw(args.raw)
        variants = list(raw)
        types = sorted({t for v in raw.values() for t in v})
        lines.append("## RAW (mean cov p>0.3 max, 2 scales; screentone = FP area)")
        lines.append("| type | " + " | ".join(variants) + " |")
        lines.append("|---|" + "---|" * len(variants))
        for t in types:
            flag = " ⚠inverted" if t in INVERTED else ""
            lines.append(f"| {t}{flag} | " + " | ".join(
                f"{raw[v].get(t, float('nan')):.3f}" for v in variants) + " |")
    if args.app:
        grown, tone = agg_app(args.app)
        variants = list(grown)
        types = sorted({t for v in grown.values() for t in v})
        lines.append("")
        lines.append("## APP (mean grown coverage via letter_mask(), default policy; tone FP = grown frac)")
        lines.append("| type | " + " | ".join(variants) + " |")
        lines.append("|---|" + "---|" * len(variants))
        for t in types:
            flag = " ⚠inverted" if t in INVERTED else ""
            lines.append(f"| {t}{flag} | " + " | ".join(
                f"{grown[v].get(t, float('nan')):.3f}" for v in variants) + " |")
        lines.append("")
        lines.append("| tone FP grown | " + " | ".join(
            f"{tone[v]:.4f}" if tone.get(v) is not None else "—" for v in variants) + " |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
